# Owner(s): ["oncall: pt2"]
import ast
import contextlib
import copy
import errno
import functools
import hashlib
import importlib
import inspect
import io
import json
import operator
import os
import pathlib
import pickle
import re
import runpy
import shutil
import stat
import struct
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import threading
import types
import typing
import unittest
import uuid
import warnings
import weakref
from unittest import mock

import torch
import torch.utils._pytree as _pytree
from torch._dynamo.aot_compile_types import (
    BundledAOTAutogradSerializableCallable,
    GraphModuleSerializableCallable,
)
from torch._dynamo.decorators import mark_dynamic, mark_unbacked
from torch._dynamo.exc import BackendCompilerFailed, InvalidBackend
from torch._dynamo.symbolic_convert import UNNAMED_SCOPE_PREFIX
from torch._inductor.compile_fx import compile_fx
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._precompile import _parse_artifact_metadata, _write_artifact, PrecompileError
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.compiler._cache import CacheArtifactManager
from torch.compiler.precompile import (
    capture,
    DynamoTracer,
    load,
    MakeFxTracer,
    PrecompiledRunnable,
)
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing import make_tensor
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    expectedIfCppFakeTensor,
    instantiate_parametrized_tests,
    IS_FBCODE,
    IS_MACOS,
    IS_WINDOWS,
    parametrize,
    run_tests,
    skipIfCppFakeTensor,
    skipIfCrossRef,
    skipIfTorchDynamo,
    TEST_WITH_CROSSREF,
    TestCase,
)
from torch.testing._internal.inductor_utils import HAS_TRITON, IS_BIG_GPU
from torch.utils._triton import has_triton_package


# A module-level (global) model + a function referencing it, to exercise the
# constant-tensor guard against a baked global.
_GLOBAL_TENSOR = torch.randn(3)


# A custom pytree node whose context (a set) is not JSON-dumpable and which has no
# to_dumpable_context serializer, so treespec_dumps raises TypeError (distinct from the
# unregistered-namedtuple NotImplementedError path). Registered once at module load and
# used by test_unserializable_context_in_spec_still_compiles.
class _UnserializableCtxInput:
    def __init__(self, a, b):
        self.a = a
        self.b = b


_pytree.register_pytree_node(
    _UnserializableCtxInput,
    lambda n: ([n.a, n.b], {"ctx"}),
    lambda children, _ctx: _UnserializableCtxInput(children[0], children[1]),
    serialized_type_name="test_precompile._UnserializableCtxInput",
)

_PRECOMPILE_PUBLIC_MEMBERS = [
    name
    for name in dir(torch.compiler.precompile)
    if not name.startswith("_") and callable(getattr(torch.compiler.precompile, name))
]


def _precompile_pair(fn, *args, **kwargs):
    """Render an in-memory (python_code, cache) pair for ``fn`` traced on ``args``."""
    from torch._precompile import PrecompiledModule

    compiled = PrecompiledModule(fn, **kwargs)
    compiled._compile(args)
    python_code = compiled.to_python_code()
    return python_code, compiled.to_cache_bytes(python_code)


def _build_multigraph_artifact(*args):
    # For a capture that calls no custom op.
    no_ops = dict.fromkeys(("custom_op_modules", "custom_ops", "custom_op_keys"), ())
    return torch._precompile._build_multigraph_artifact(*args, **no_ops)


def _load_pair(python_code, cache):
    """Reconstruct a runnable from an in-memory (python_code, cache) pair."""
    return torch._precompile._runnable_from_pair(python_code, cache)


def _strip_artifact(cache: bytes) -> bytes:
    """Return the cache envelope with its compiled artifact removed, forcing load()
    onto the inlined (no-cache) path that JIT-compiles from python_code. Many tests
    reload the same artifact both cache-primed and stripped to check they agree."""
    blob = torch.load(io.BytesIO(cache), weights_only=True)
    blob["artifact"] = None
    buf = io.BytesIO()
    torch.save(blob, buf)
    return buf.getvalue()


def _default_and_inlined_loaders(code: str, cache: bytes, backend: str):
    """Yield (label, loaded_fn) for the load paths a backend exposes: the default
    (cache-primed) path always, plus -- on inductor only -- the inlined path that
    strips the artifact to force JIT from python_code. The eager backend has a single
    driver, so it yields the default path alone."""
    yield "default", _load_pair(code, cache)
    if backend == "inductor":
        yield "inlined", _load_pair(code, _strip_artifact(cache))


# A module-level global the multi-graph driver test's captured function reads,
# so its EQUALS_MATCH guard is rooted at this module's live dict.
_MULTIGRAPH_SCALE = 2


def _closure_step(model, x):
    # Module-level so Dynamo can name the nested lambda's code. The lambda is
    # made after the break: in the entry, its code would be serialized with the
    # module's globals.
    loss = (model(x) * _MULTIGRAPH_SCALE).sum()
    loss.backward()
    get = lambda: loss  # noqa: E731
    return get()


def _identity(loss):
    return loss


def _callback_step(model, x, cb):
    loss = (model(x) * _MULTIGRAPH_SCALE).sum()
    loss.backward()
    return cb(loss)


# Module-level so the guards on it serialize and the entry is not bypassed.
class _GraphBreakingChild(torch.nn.Module):
    def forward(self, x):
        y = x.sin()
        torch._dynamo.graph_break()
        return y.cos()


# precompile drives make_fx internally, which cannot symbolically trace a
# dynamo-optimized function; the whole suite is therefore incompatible with
# PYTORCH_TEST_WITH_DYNAMO (dynamo_wrapped CI), so skip it there.
@skipIfTorchDynamo("precompile's make_fx capture is incompatible with dynamo wrapping")
@instantiate_parametrized_tests
class TestPrecompile(TestCase):
    def test_guard_fact_pickle_and_hash(self):
        from torch.compiler._precompile_types import GuardFact

        # A fact is a value: pickle round-trips it and equal facts hash equal.
        fact = GuardFact(
            guard_type="ID_MATCH",
            source="G['fn']",
            code=("___check_obj_id(G['fn'], <id>), type=<class 'function'>",),
            value="is @m.py:3#abc mod.fn",
            enforced=False,
        )
        clone = pickle.loads(pickle.dumps(fact))
        self.assertEqual(clone, fact)
        self.assertEqual(hash(clone), hash(fact))
        # Keyword-only: three str fields in a row would otherwise transpose silently.
        with self.assertRaisesRegex(TypeError, "takes 1 positional argument"):
            GuardFact("ID_MATCH", "G['fn']", (), "is @m.py:3#abc mod.fn", False)

    def test_summary_pickle_and_hash(self):
        from torch.compiler._precompile_types import PrecompileSummary

        # A fully populated summary round-trips through pickle (which resolves
        # the class through its __module__) and hashes equal to its copy.
        risky = (("ID_MATCH", "self.act"),)
        policy = ("BUILTIN_MATCH", "G['__builtins_dict___<n>']['len']")
        summary = PrecompileSummary(
            frames=3,
            resume_functions=1,
            guarded_codes=4,
            backend_graphs=3,
            bypassed=("gen",),
            truncated=("loop (m.py:12)",),
            uncovered_frames=("helper",),
            eager_fallbacks=("dispatch (m.py:30)",),
            wont_generalize=("n",),
            dropped_guards=(("HASATTR", "m"),) + risky,
            kept_guards=(("EQUALS_MATCH", "n"), ("TENSOR_MATCH", "x")),
            risky_dropped_guards=risky,
            policy_dropped_guards=(policy,),
            dropped_guard_code=(("HASATTR", "m", "hasattr(L['m'], 'act')"),),
            capture_errors=("RuntimeError: boom",),
        )
        clone = pickle.loads(pickle.dumps(summary))
        self.assertEqual(clone, summary)
        self.assertEqual(hash(clone), hash(summary))
        # Every clause at once: the notes come first and the shouted frame
        # failures last, so a failure never sits between two notes.
        self.assertExpectedInline(
            str(summary),
            """3 frames (1 from graph breaks), 4 guarded codes, 3 backend graphs, dropped guards {'HASATTR': 1, 'ID_MATCH': 1} (2 kept), RISKY drops ['ID_MATCH self.act'], 1 policy-dropped guard, 1 value-pinned source, 1 eager fallback: ['dispatch (m.py:30)'], 1 UNCOVERED: ['helper'], >=1 TRUNCATED: ['loop (m.py:12)'], 1 BYPASSED: ['gen'], 1 CAPTURE ERROR: 'RuntimeError: boom'""",
        )
        # Keyword-only: four leading ints would otherwise transpose silently.
        with self.assertRaisesRegex(TypeError, "takes 1 positional argument"):
            PrecompileSummary(3, 1, 4, 3)

    def test_summary_guard_lists_aggregate_over_frames(self):
        from torch.compiler._precompile_types import PrecompileSummary

        # Two frames' guards on the builtin len are one slot (the producer
        # normalizes the per-compile counter out of the builtins-dict key). One
        # frame's caller filter rejected it and the drop told that frame's
        # variants apart, so it is risky (the risky-drop lint waives a builtin
        # read the ordinary way); the other frame's invariance policy dropped
        # it, which the policy may do to a BUILTIN_MATCH: the slot sits in all
        # three lists.
        # The relations hold per frame and the type checks nothing, so the
        # report still constructs and counts the slot once.
        act = ("BUILTIN_MATCH", "G['__builtins_dict___<n>']['len']")
        check = "___check_obj_id(G['__builtins_dict___<n>']['len'], <id>), type=<class 'builtin_function_or_method'>"
        summary = PrecompileSummary(
            frames=2,
            resume_functions=0,
            guarded_codes=2,
            backend_graphs=2,
            dropped_guards=(act,),
            risky_dropped_guards=(act,),
            policy_dropped_guards=(act,),
            dropped_guard_code=(act + (check,),),
        )
        self.assertEqual(summary.dropped_guard_types, {"BUILTIN_MATCH": 1})
        self.assertExpectedInline(
            str(summary),
            """2 frames (0 from graph breaks), 2 guarded codes, 2 backend graphs, dropped guards {'BUILTIN_MATCH': 1} (0 kept), RISKY drops ["BUILTIN_MATCH G['__builtins_dict___<n>']['len']"], 1 policy-dropped guard""",
        )

    def test_summary_complete_requires_every_term(self):
        from torch.compiler._precompile_types import PrecompileSummary

        def summary(**kw):
            base = dict(frames=1, resume_functions=0, guarded_codes=1, backend_graphs=1)
            base.update(kw)
            return PrecompileSummary(**base)

        self.assertTrue(summary().complete)
        self.assertFalse(summary(backend_graphs=0).complete)
        self.assertFalse(summary(guarded_codes=0).complete)
        self.assertFalse(summary(capture_errors=("boom",)).complete)
        self.assertFalse(summary(bypassed=("f",)).complete)
        self.assertFalse(summary(truncated=("f",)).complete)
        self.assertFalse(summary(uncovered_frames=("f",)).complete)
        self.assertTrue(summary(eager_fallbacks=("f (m.py:1)",)).complete)
        # Coverage only: the guard fields never make a capture incomplete.
        risky = (("ID_MATCH", "self.act"),)
        flagged = summary(dropped_guards=risky, risky_dropped_guards=risky)
        self.assertTrue(flagged.complete)
        pinned = summary(wont_generalize=("n",), kept_guards=(("EQUALS_MATCH", "n"),))
        self.assertTrue(pinned.complete)

    def test_summary_digest_and_guard_type_counts(self):
        from torch.compiler._precompile_types import PrecompileSummary

        # The fixtures list slots sorted; the tallies render in first-appearance
        # order. A value-pinned source is one a kept value-equality guard
        # on a bare name pins, so each such fixture keeps that guard too.
        policy = ("BUILTIN_MATCH", "G['__builtins_dict___<n>']['len']")
        plain = PrecompileSummary(
            frames=2,
            resume_functions=1,
            guarded_codes=3,
            backend_graphs=2,
            dropped_guards=(
                ("HASATTR", "m"),
                ("ID_MATCH", "G['fn']"),
                ("ID_MATCH", "G['g']"),
            ),
            kept_guards=(
                ("EQUALS_MATCH", "scale"),
                ("TENSOR_MATCH", "x"),
                ("TYPE_MATCH", "x"),
            ),
            policy_dropped_guards=(policy,),
            # For programmatic consumers: the digest below does not mention it.
            dropped_guard_code=(("HASATTR", "m", "hasattr(L['m'], 'act')"),),
            wont_generalize=("scale",),
        )
        self.assertEqual(plain.dropped_guard_types, {"HASATTR": 1, "ID_MATCH": 2})
        kept = {"EQUALS_MATCH": 1, "TENSOR_MATCH": 1, "TYPE_MATCH": 1}
        self.assertEqual(plain.kept_guard_types, kept)
        self.assertExpectedInline(
            str(plain),
            """2 frames (1 from graph breaks), 3 guarded codes, 2 backend graphs, dropped guards {'HASATTR': 1, 'ID_MATCH': 2} (3 kept), 1 policy-dropped guard, 1 value-pinned source""",
        )
        # No optional clause: kept guards show up only beside the drops.
        clean = PrecompileSummary(
            frames=1,
            resume_functions=0,
            guarded_codes=1,
            backend_graphs=1,
            kept_guards=(("TENSOR_MATCH", "x"),),
        )
        self.assertExpectedInline(
            str(clean),
            """1 frame (0 from graph breaks), 1 guarded code, 1 backend graph""",
        )
        # The risky slots are dropped slots too; the digest names them whole,
        # since a dropped ID_MATCH and its HASATTR companion share a source.
        # Only the first non-empty line of the first capture error is shown.
        risky = (("HASATTR", "self.act"), ("ID_MATCH", "self.act"))
        bad = PrecompileSummary(
            frames=3,
            resume_functions=0,
            guarded_codes=1,
            backend_graphs=1,
            bypassed=("gen",),
            truncated=("loop (m.py:12)",),
            uncovered_frames=("helper",),
            dropped_guards=risky,
            risky_dropped_guards=risky,
            capture_errors=("\nRuntimeError: boom\nHint: do not.",),
        )
        self.assertExpectedInline(
            str(bad),
            """3 frames (0 from graph breaks), 1 guarded code, 1 backend graph, dropped guards {'HASATTR': 1, 'ID_MATCH': 1} (0 kept), RISKY drops ['HASATTR self.act', 'ID_MATCH self.act'], 1 UNCOVERED: ['helper'], >=1 TRUNCATED: ['loop (m.py:12)'], 1 BYPASSED: ['gen'], 1 CAPTURE ERROR: 'RuntimeError: boom'""",
        )
        # The list clauses stop at five entries and count the rest, so the
        # digest stays one line however many frames a model has.
        wide = PrecompileSummary(
            frames=8,
            resume_functions=0,
            guarded_codes=1,
            backend_graphs=1,
            uncovered_frames=tuple(f"f{i}" for i in range(7)),
            dropped_guards=risky,
            risky_dropped_guards=risky,
            capture_errors=("RuntimeError: boom", "TypeError: bad", "ValueError: no"),
        )
        self.assertExpectedInline(
            str(wide),
            """8 frames (0 from graph breaks), 1 guarded code, 1 backend graph, dropped guards {'HASATTR': 1, 'ID_MATCH': 1} (0 kept), RISKY drops ['HASATTR self.act', 'ID_MATCH self.act'], 7 UNCOVERED: ['f0', 'f1', 'f2', 'f3', 'f4'] +2 more, 3 CAPTURE ERRORS: 'RuntimeError: boom' +2 more""",
        )

    @parametrize("mode", ["make_fx", "other", "dynamo", "installed"])
    def test_parse_artifact_metadata_required_set_follows_tracer(self, mode):
        # TRACER picks which calling-convention constants an artifact must carry
        # (absent or anything but "dynamo" means make_fx), and an installed dynamo
        # artifact swaps the per-frame blobs for the package blob.
        from torch._precompile import _parse_artifact_metadata

        make_fx = (
            ["BUFFER_NAMES", "OUT_SPEC", "USER_INPUT_BOUNDS"],
            ["TRACER", "_FRAMES", "_ENTRY_BINDING"],
        )
        src, required, not_required = {
            "make_fx": ("BACKEND = 'inductor'\n", *make_fx),
            "other": ("TRACER = 'other'\n", *make_fx),
            "dynamo": (
                "TRACER = 'dynamo'\n",
                ["FN_NAME", "_FRAMES", "_BACKENDS", "_ENTRY_BINDING", "TORCH_VERSION"],
                ["OUT_SPEC", "TRACER", "SERVING_MODE", "_PACKAGE"],
            ),
            "installed": (
                "TRACER = 'dynamo'\nSERVING_MODE = 'installed'\n",
                ["_PACKAGE", "UNREACHABLE_WITHOUT_INSTALL", "TORCH_VERSION"],
                ["OUT_SPEC", "_FRAMES", "_BACKENDS", "_ENTRY_BINDING"],
            ),
        }[mode]
        with self.assertRaises(PrecompileError) as cm:
            _parse_artifact_metadata(src)
        msg = str(cm.exception)
        self.assertIn("missing calling-convention metadata", msg)
        for name in required:
            self.assertIn(repr(name), msg)
        for name in not_required:
            self.assertNotIn(repr(name), msg)

    def test_parse_artifact_metadata_literals(self):
        from torch._precompile import _parse_artifact_metadata

        fields = [
            ("BACKEND", "eager"),
            ("TRACER", "dynamo"),
            ("FN_NAME", "step"),
            ("FRAMES", [{"is_entry": True, "variants": []}]),
            ("DROPPED_GUARDS", []),
            ("RISKY_DROPPED_GUARDS", []),
            ("WONT_GENERALIZE", ()),
            ("_FRAMES", "blob"),
            ("_BACKENDS", "blob"),
            ("_DYNAMO_PYTHON_VERSION", "3.12"),
            ("_ENTRY_BINDING", "step"),
            ("TORCH_VERSION", "2.0"),
        ]
        src = "".join(f"{name} = {value!r}\n" for name, value in fields)
        meta = _parse_artifact_metadata(src)
        self.assertEqual(meta["FRAMES"], [{"is_entry": True, "variants": []}])
        # Reported but never required: the serving mode defaults for artifacts
        # predating it, and the guard-audit sections come back as data.
        self.assertEqual(meta["SERVING_MODE"], "standalone")
        self.assertNotIn("POLICY_DROPPED_GUARDS", meta)
        audit = "POLICY_DROPPED_GUARDS = ['g']\nDROPPED_GUARD_CODE = {'g': 'code'}\n"
        meta = _parse_artifact_metadata(src + audit)
        self.assertEqual(meta["POLICY_DROPPED_GUARDS"], ["g"])
        self.assertEqual(meta["DROPPED_GUARD_CODE"], {"g": "code"})
        # An installed artifact parses without the per-frame blobs.
        blobs = "_FRAMES = 'blob'\n_BACKENDS = 'blob'\n"
        package = "SERVING_MODE = 'installed'\n_PACKAGE = 'pkg'\n"
        installed = src.replace(blobs, package) + "UNREACHABLE_WITHOUT_INSTALL = []\n"
        meta = _parse_artifact_metadata(installed)
        self.assertEqual((meta["SERVING_MODE"], meta["_PACKAGE"]), ("installed", "pkg"))
        # The last top-level assignment wins for the set selection and the
        # reported value alike, as it would under exec.
        shadowed = src.replace("TRACER = 'dynamo'", "TRACER = 'other'")
        meta = _parse_artifact_metadata(shadowed + "TRACER = 'dynamo'\n")
        self.assertEqual(meta["TRACER"], "dynamo")
        # A consumed name whose value is not a literal (a call, or a set with an
        # unhashable member) is named, including the ones that select the required
        # set; an unconsumed one is skipped.
        for bad, name in (
            ("TRACER = object()\n", "TRACER"),
            ("TRACER = 'dynamo'\nSERVING_MODE = {[]}\n", "SERVING_MODE"),
        ):
            with self.assertRaisesRegex(PrecompileError, f"{name!r} .* is malformed"):
                _parse_artifact_metadata(bad)
        meta = _parse_artifact_metadata(src + "_x = f()\n")
        self.assertEqual(meta["TRACER"], "dynamo")

    @parametrize("backend", ["eager", "inductor"])
    def test_artifact_neutralizes_ambient_autocast(self, backend):
        # The casts a capture ran under are baked into the artifact, but the graph
        # still re-dispatches at serve time, so the driver runs it with autocast
        # excluded and leaves the caller's autocast state as it found it. addbmm is
        # AutocastCPU-registered and an inductor fallback with no decomposition, so
        # both artifacts re-dispatch through aten.addbmm.default and each backend's
        # guard is load-bearing (without it inductor's assert_tensor_metadata trips).
        from torch._precompile import PrecompiledModule

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.randn(3, 3))

            def forward(self, x):
                return torch.addbmm(self.bias, x, x.transpose(1, 2))

        model = Model()
        x = torch.randn(2, 3, 4)
        expected = model(x)
        compiled = PrecompiledModule(lambda m, x: m(x), backend=backend)
        compiled._compile((model, x))
        ns: dict[str, object] = {"__name__": "precompile_test_artifact"}
        exec(compile(compiled.to_python_code(), "<artifact>", "exec"), ns)
        forward = ns["forward"]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = forward(model, x)
            self.assertEqual(model(x).dtype, torch.bfloat16)
        self.assertFalse(torch.is_autocast_enabled("cpu"))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out, expected)

    def test_precompiled_module_is_a_standalone_runnable(self):
        # A loaded make_fx artifact is the standalone PrecompiledRunnable: it
        # installs nothing, so entering and unloading it are no-ops, and it hands
        # positional and keyword arguments alike to the loaded forward.
        from torch._precompile import PrecompiledModule, PrecompiledRunnable

        f = PrecompiledModule._from_loaded(lambda *a, **k: (a, k), backend="eager")
        self.assertIsInstance(f, PrecompiledRunnable)
        self.assertFalse(f.installed)
        with f as entered:
            self.assertIs(entered, f)
            self.assertEqual(f(1, k=2), ((1,), {"k": 2}))
        f.unload()
        self.assertEqual(f(3), ((3,), {}))
        with self.assertRaisesRegex(PrecompileError, "not runnable"):
            PrecompiledModule(lambda x: x)(1)

    def test_inlined_forward_warns_unless_told_not_to(self):
        # exec of an artifact is untrusted input on the load path and warns on
        # every load; only the capture-time self-load of source this process just
        # rendered turns the warning off.
        from torch._precompile import _make_inlined_forward

        code = "def forward(x):\n    return x + 1\n"
        with self.assertLogs("torch._precompile", level="WARNING") as cm:
            self.assertEqual(_make_inlined_forward(code)(1), 2)
        self.assertEqual(len(cm.output), 1)
        self.assertIn("about to EXEC python_code", cm.output[0])
        with self.assertNoLogs("torch._precompile", level="WARNING"):
            self.assertEqual(_make_inlined_forward(code, warn=False)(1), 2)

    def test_multigraph_frames_record_every_dynamo_frame(self):
        # The entry is codes[0], where CompilePackage records the captured
        # callable and reads it back from, so neither a bypassed entry nor a
        # same-named helper frame moves it. A bypassed code keeps its record
        # without variants: the frame ahead of a bypassed continuation still
        # LOAD_GLOBALs its resume name, and its guarded codes are dead.
        from torch._dynamo.package import (
            _DynamoCacheEntry,
            _DynamoCodeCacheEntry,
            _GuardedCodeCacheEntry,
            SerializedCode,
            SourceInfo,
        )
        from torch._precompile import _multigraph_frames

        def forward(x):
            return x

        def helper(x):
            return x

        def code_entry(fn, resume_name=None, variants=(), bypassed=False, **kw):
            return _DynamoCodeCacheEntry(
                python_code=SerializedCode.from_code_object(fn.__code__),
                python_module=__name__,
                function_names=[resume_name] if resume_name else [],
                guarded_codes=list(variants),
                import_sources={"__import_torch": "torch"},
                backend_ids=[],
                code_source=None,
                install_to_global=resume_name is not None,
                bypassed=bypassed,
                **kw,
            )

        variant = _GuardedCodeCacheEntry(
            guards_state=b"",
            dynamo_code=SerializedCode.from_code_object(helper.__code__),
        )
        fallback = {"variants": [variant], "eager_fallback": True}
        entry = _DynamoCacheEntry(
            codes=[
                code_entry(forward, variants=[variant], bypassed=True),
                code_entry(forward),  # a submodule's forward: same co_name
                code_entry(helper, "__resume_at_12_3", **fallback),
                code_entry(helper, "__resume_at_40_7", bypassed=True, **fallback),
            ],
            source_info=SourceInfo(inlined_sources=set()),
            device_type="cpu",
            fn_name="Model.forward",
        )
        frames = _multigraph_frames(entry)
        self.assertEqual([f["is_entry"] for f in frames], [True, False, False, False])
        self.assertEqual([f["bypassed"] for f in frames], [True, False, False, True])
        # A bypassed code serves nothing, so it is never an eager fallback.
        self.assertEqual(
            [f["eager_fallback"] for f in frames], [False, False, True, False]
        )
        self.assertEqual(
            [f["resume_names"] for f in frames],
            [[], [], ["__resume_at_12_3"], ["__resume_at_40_7"]],
        )
        self.assertEqual([len(f["variants"]) for f in frames], [0, 0, 1, 0])
        self.assertEqual(frames[2]["variants"][0]["dynamo_code"], variant.dynamo_code)
        self.assertEqual(frames[0]["code"].co_name, "forward")
        self.assertEqual(frames[0]["import_sources"], {"__import_torch": "torch"})

    def test_served_modules_skip_dead_records(self):
        from torch._precompile import _served_modules

        def frame(module, entry=False, variants=(), trivial=False, resume=()):
            keys = ("python_module", "is_entry", "variants", "trivial", "resume_names")
            return dict(
                zip(keys, (module, entry, list(variants), trivial, list(resume)))
            )

        frames = [
            frame("entry", entry=True),
            frame("graph", variants=[{}]),
            frame("plain_continuation", trivial=True, resume=["__resume_at_8_1"]),
            frame("callback", trivial=True),
            frame("bypassed", resume=["__resume_at_8_2"]),
        ]
        self.assertEqual(
            _served_modules(frames), {"entry", "graph", "plain_continuation"}
        )

    def test_reachable_frames_follow_resume_names(self):
        # A continuation is reachable only through a reachable parent's bytecode
        # (nested code objects included), so carrying a resume name is not
        # enough: one named only by an unreachable helper is just as dead.
        from torch._dynamo.package import SerializedCode
        from torch._precompile import _reachable_frames, _unreachable_frames

        ns = {}
        exec(
            "def entry(x): return __resume_at_12_3(x)\n"
            "def cont_a(x): return (lambda: __resume_at_40_7(x))()\n"
            "def cont_b(x): return x\n"
            "def helper(x): return __resume_at_99_1(x)\n",
            ns,
        )

        def frame(name, resume_names=(), is_entry=False, nvariants=1):
            code = SerializedCode.from_code_object(ns[name].__code__)
            return {
                "is_entry": is_entry,
                "bypassed": nvariants == 0,
                "trivial": False,
                "code": code,
                "python_module": "m",
                "import_sources": {},
                "resume_names": list(resume_names),
                "variants": [{"guards_state": b"", "dynamo_code": code}] * nvariants,
            }

        entry = frame("entry", is_entry=True)
        cont_a = frame("cont_a", ["__resume_at_12_3"])
        cont_b = frame("cont_b", ["__resume_at_40_7"])
        helper = frame("helper")
        # orphan is named only by the unreachable helper; nothing names stray.
        orphan = frame("cont_b", ["__resume_at_99_1"])
        stray = frame("cont_b", ["__resume_at_7_7"])
        frames = [entry, cont_a, cont_b, helper, orphan, stray]
        self.assertEqual(_reachable_frames(frames), {0, 1, 2})
        dead = ["m.cont_b", "m.cont_b", "m.helper"]
        self.assertEqual(_unreachable_frames(frames), dead)
        self.assertEqual(_unreachable_frames([entry, cont_a, cont_b]), [])
        # A reachable continuation with no variant (bypassed) keeps the capture
        # standalone: the driver refuses it when a call reaches it.
        bypassed = frame("cont_a", ["__resume_at_12_3"], nvariants=0)
        self.assertEqual(_reachable_frames([entry, bypassed, cont_b]), {0, 1})
        self.assertEqual(_unreachable_frames([entry, bypassed]), [])

    def test_no_dispatchable_graph_names_the_cause(self):
        # An entry frame with no variants has two very different causes. If
        # Dynamo BYPASSED the frame, saying so beats the thin-wrapper advice,
        # which in that case is simply wrong; a bypassed helper or continuation
        # says nothing about the entry.
        from torch._dynamo.package import (
            _DynamoCacheEntry,
            _DynamoCodeCacheEntry,
            _GuardedCodeCacheEntry,
            SerializedCode,
            SourceInfo,
        )
        from torch._precompile import _multigraph_frames, _reject_uninstallable_entry

        def fwd_loss_bwd(x):
            return x

        def helper(x):
            return x

        scale = 2

        def step(x):
            return x * scale

        def code_entry(fn, resume_name=None, variants=(), bypassed=False, **kw):
            return _DynamoCodeCacheEntry(
                python_code=SerializedCode.from_code_object(fn.__code__),
                python_module=__name__,
                function_names=[resume_name] if resume_name else [],
                guarded_codes=list(variants),
                import_sources={},
                backend_ids=[],
                code_source=None,
                install_to_global=resume_name is not None,
                bypassed=bypassed,
                **kw,
            )

        def reject(fn_name, codes):
            entry = _DynamoCacheEntry(
                codes=codes,
                source_info=SourceInfo(inlined_sources=set()),
                device_type="cpu",
                fn_name=fn_name,
            )
            _reject_uninstallable_entry(_multigraph_frames(entry), entry)

        variant = _GuardedCodeCacheEntry(
            guards_state=b"",
            dynamo_code=SerializedCode.from_code_object(helper.__code__),
        )
        healthy = code_entry(fwd_loss_bwd, variants=[variant])
        bypassed = code_entry(fwd_loss_bwd, variants=[variant], bypassed=True)
        thin = code_entry(fwd_loss_bwd)
        dead_helper = code_entry(helper, bypassed=True)
        dead_cont = code_entry(helper, "__resume_at_12_3", bypassed=True)
        msg = "entry frame was BYPASSED during capture.*precompile_cache_bypass"
        with self.assertRaisesRegex(PrecompileError, msg):
            reject("fwd_loss_bwd", [bypassed])
        # A bypassed HELPER beside a variant-less entry is the thin-wrapper case.
        with self.assertRaisesRegex(PrecompileError, "thin wrapper"):
            reject("fwd_loss_bwd", [thin, dead_helper])
        # An entry Dynamo gave up on at its first call is not a thin wrapper.
        fallback = code_entry(fwd_loss_bwd, eager_fallback=True)
        with self.assertRaisesRegex(PrecompileError, "gave up on the entry frame"):
            reject("fwd_loss_bwd", [fallback])
        # A healthy entry beside a bypassed continuation has nothing to refuse,
        # and neither has an empty capture.
        reject("fwd_loss_bwd", [healthy, dead_cont])
        reject("fwd_loss_bwd", [])
        with self.assertRaisesRegex(PrecompileError, r"closes over \['scale'\]"):
            reject("step", [code_entry(step, variants=[variant])])

    def _scrub_minted(self, scope):
        # A serving process never traced, so the names Dynamo minted into the
        # captured module must not be what makes the guards pass; the driver
        # binds the same names, so the cleanup drops those too.
        minted = ("__compiled_fn", "__resume_at", "__builtins_dict__", "__import_")

        def scrub():
            return {n: scope.pop(n) for n in list(scope) if n.startswith(minted)}

        removed = scrub()
        self.addCleanup(lambda: (scrub(), scope.update(removed)))
        return scrub

    def _multigraph_driver(self, frames, backends, binding, **namespace):
        # Returns _build_multigraph_forward exec'd in an artifact namespace. The
        # records name this module, which is __main__ under a script run and the
        # driver refuses that; serve them from an importable alias of it.
        import inspect
        from unittest import mock

        from torch import _precompile_driver as driver
        from torch._precompile import _b64

        module = "precompile_test_captured_module"
        alias = mock.patch.dict(sys.modules, {module: sys.modules[__name__]})
        self.addCleanup(alias.stop)
        alias.start()
        for frame in frames:
            frame["python_module"] = module
            # A resume name bound in the root frame's module moves with it.
            frame["resume_scopes"] = dict.fromkeys(frame["resume_scopes"], module)
        ns = {
            "__name__": "precompile_test_artifact",
            **namespace,
            "_FRAMES": _b64(frames),
            "_BACKENDS": _b64(backends),
            "_ENTRY_BINDING": _b64(binding),
            "CUDAGRAPH_CONFIG": {},
            "_DYNAMO_PYTHON_VERSION": tuple(sys.version_info[:2]),
            "TORCH_VERSION": torch.__version__,
        }
        exec(inspect.getsource(driver._build_multigraph_forward), ns)
        return ns["_build_multigraph_forward"]

    def test_multigraph_driver_runs_an_eager_fallback_miss_eagerly(self):
        # A frame the capture flagged eager_fallback: a miss of its variant runs
        # it as plain Python and warns once for the frame, not once per miss.
        from torch._dynamo.package import CompilePackage
        from torch._dynamo.precompile_context import EagerCacheArtifact
        from torch._dynamo.precompile_package import default_guard_filter_fn
        from torch._precompile import _multigraph_frames

        def step(x, scale=2.0):
            return x.sin() * scale + int(torch.compiler.is_compiling())

        x = torch.randn(3)
        package = CompilePackage(step)
        compiled = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(step)
        expected = compiled(x)
        frames = _multigraph_frames(package.cache_entry())
        frames[0]["eager_fallback"] = True
        backends = {
            backend_id: EagerCacheArtifact(key=backend_id, content=backend)
            for backend_id, backend in package.cached_backends.items()
        }
        torch._dynamo.reset()
        self._scrub_minted(step.__globals__)
        binding = {"defaults": step.__defaults__, "kwdefaults": step.__kwdefaults__}
        forward = self._multigraph_driver(frames, backends, binding)()
        torch._logging._internal.warning_once.cache_clear()
        with self.assertLogs("torch._dynamo.eval_frame", "WARNING") as logs:
            self.assertEqual(forward(x, 3.0), x.sin() * 3.0)
            self.assertEqual(forward(x, 4.0), x.sin() * 4.0)
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("no captured variant of step", logs.output[0])
        self.assertEqual(forward(x), expected)

    def test_multigraph_driver_dispatches_entry_frame(self):
        # The driver rebuilds the entry frame's f_locals (a keyword-only default
        # the call omits, *args) and guards them against this module's LIVE dict.
        from unittest import mock

        from torch._dynamo.output_graph import get_builtins_dict
        from torch._dynamo.package import (
            CompilePackage,
            load_guards_state,
            SerializedCode,
        )
        from torch._dynamo.precompile_context import EagerCacheArtifact
        from torch._dynamo.precompile_package import default_guard_filter_fn
        from torch._precompile import _b64, _multigraph_frames, _unreachable_frames

        def step(model, x, *rest, scale=2.0):
            return model(x) * scale * _MULTIGRAPH_SCALE + len(rest)

        model = torch.nn.Linear(4, 4)
        x = torch.randn(3, 4)
        package = CompilePackage(step)
        compiled = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(step)
        # len(rest) is a constant in the graph, so the second call recompiles the
        # entry: two variants whose outputs differ by one, and dispatch has to pick.
        expected = compiled(model, x)
        expected_rest = compiled(model, x, torch.ones(1))
        self.assertNotEqual(expected, expected_rest)
        frames = _multigraph_frames(package.cache_entry())
        self.assertEqual(_unreachable_frames(frames), [])
        self.assertEqual([len(f["variants"]) for f in frames], [2])
        backends = {
            backend_id: EagerCacheArtifact(key=backend_id, content=backend)
            for backend_id, backend in package.cached_backends.items()
        }
        torch._dynamo.reset()
        scope = step.__globals__
        self._scrub_minted(scope)
        binding = {"defaults": step.__defaults__, "kwdefaults": step.__kwdefaults__}
        build = self._multigraph_driver(frames, backends, binding)
        ns = build.__globals__
        forward = build()
        self.assertEqual(forward(model, x), expected)
        self.assertEqual(forward(model, x, torch.ones(1)), expected_rest)
        # Rebinding a global the graph baked in has to fail its guard and refuse,
        # not serve the stale graph (restored, it serves again); a call neither
        # variant covers refuses the same way: no compiler backs the artifact.
        entry_miss = "no captured variant of 'step'"
        with mock.patch.dict(scope, {"_MULTIGRAPH_SCALE": 3}):
            with self.assertRaisesRegex(PrecompileError, entry_miss):
                forward(model, x)
        self.assertEqual(forward(model, x), expected)
        with self.assertRaisesRegex(PrecompileError, entry_miss):
            forward(model, x, scale=3.0)
        # The builtins dict Dynamo guards through is re-minted into the captured
        # module, not the artifact's namespace, and a key bound to anything
        # else is refused.
        guards_state = load_guards_state(frames[0]["variants"][0]["guards_state"])
        key = guards_state.output_graph.name_of_builtins_dict_key_in_fglobals
        self.assertNotIn(key, ns)
        self.assertIs(scope[key], get_builtins_dict(scope))
        with mock.patch.dict(scope, {key: {}}):
            with self.assertRaisesRegex(PrecompileError, "other than the module's"):
                build()
        # Every other refusal is diagnosed by its cause at build: the two version
        # locks, a __main__ or unimportable module, an entry with no variant
        # (BYPASSED, or trivial and run eager), a closure entry, no entry at all.

        def record(**edits):
            return _b64([{**frames[0], **edits}])

        def closes_over_model():
            return model

        closure = SerializedCode.from_code_object(closes_over_model.__code__)
        refused = (
            ("_DYNAMO_PYTHON_VERSION", (3, 9), "produced on Python 3.9"),
            ("TORCH_VERSION", "0.0", "produced by torch 0.0"),
            ("_FRAMES", record(python_module="__main__"), "__main__ module"),
            ("_FRAMES", record(python_module="test_missing_module"), "not importable"),
            ("_FRAMES", record(bypassed=True, variants=[]), "'step' was BYPASSED"),
            ("_FRAMES", record(variants=[]), "produced no guarded code"),
            ("_FRAMES", record(code=closure), "closes over"),
            ("_FRAMES", record(is_entry=False), "no entry frame"),
        )
        for name, value, message in refused:
            with mock.patch.dict(ns, {name: value}):
                with self.assertRaisesRegex(PrecompileError, message):
                    build()

    def test_multigraph_driver_dispatches_captured_frames(self):
        # The standalone driver rebuilds each frame's f_locals for the guard
        # check, so the shapes it has to bind are all here: a keyword-only
        # default the call omits, *args, a continuation closing over a cell of
        # the entry frame (y, which rows() captures), and a module global the
        # entry reads (_MULTIGRAPH_SCALE, guarded by EQUALS_MATCH).
        from unittest import mock

        from torch._dynamo.package import CompilePackage
        from torch._dynamo.precompile_context import EagerCacheArtifact
        from torch._dynamo.precompile_package import default_guard_filter_fn
        from torch._precompile import _b64, _multigraph_frames, _unreachable_frames

        def step(model, x, *rest, scale=2.0):
            y = model(x) * scale * _MULTIGRAPH_SCALE
            torch._dynamo.graph_break()

            def rows():
                # Not x: a captured argument keeps a fast-local slot beside the
                # continuation's free var, and on 3.13+ the LOAD_FAST closure
                # load reads that slot, which Dynamo dropped, skipping the frame.
                return y.shape[0]

            return y + rows() + len(rest)

        model = torch.nn.Linear(4, 4)
        x = torch.randn(3, 4)
        package = CompilePackage(step)
        compiled = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(step)
        # The second call recompiles both frames (rest is an entry local guarded
        # at length 0; len(rest) is a constant in the continuation's graph), so
        # the continuation carries two variants whose outputs differ by one:
        # dispatch has to pick, not just run.
        expected = compiled(model, x)
        expected_rest = compiled(model, x, torch.ones(1))
        self.assertNotEqual(expected, expected_rest)
        frames = _multigraph_frames(package.cache_entry())
        shape = [(f["bypassed"], len(f["variants"])) for f in frames]
        self.assertEqual(_unreachable_frames(frames), [], shape)
        self.assertGreater(len(frames[1]["variants"]), 1)
        backends = {
            backend_id: EagerCacheArtifact(key=backend_id, content=backend)
            for backend_id, backend in package.cached_backends.items()
        }
        binding = {"defaults": step.__defaults__, "kwdefaults": step.__kwdefaults__}
        # torch: an artifact-namespace name the captured module also binds; the
        # module's binding is the one the rebuilt bytecode must LOAD_GLOBAL.
        build = self._multigraph_driver(frames, backends, binding, torch=None)
        ns = build.__globals__
        # In the process that captured, the live compile of step still holds the
        # continuation's resume name: the load refuses, before seeding anything,
        # and sends the user to a fresh process (which the scrub below stands for).
        with self.assertRaisesRegex(PrecompileError, "fresh process"):
            build()
        torch._dynamo.reset()
        scope = step.__globals__
        scrub = self._scrub_minted(scope)
        forward = build()
        self.assertEqual(forward(model, x), expected)
        self.assertEqual(forward(model, x, scale=2.0), expected)
        self.assertEqual(forward(model, x, torch.ones(1)), expected_rest)
        # The guards check the captured module's LIVE globals: the graph baked
        # _MULTIGRAPH_SCALE in as a constant, so rebinding it after load has to
        # fail the guard and refuse, not serve the stale graph; the original
        # binding serves again once restored.
        entry_miss = "no captured variant of 'step'"
        with mock.patch.dict(scope, {"_MULTIGRAPH_SCALE": 3}):
            with self.assertRaisesRegex(PrecompileError, entry_miss):
                forward(model, x)
        self.assertEqual(forward(model, x), expected)
        # Neither call was captured: the entry frame refuses the first, the
        # continuation (guarding len(rest)) the second. There is no compiler
        # behind the artifact, so both are coverage gaps rather than recompiles.
        with self.assertRaisesRegex(PrecompileError, entry_miss):
            forward(model, x, scale=3.0)
        resume_miss = "no captured variant of 'torch_dynamo_resume_in_step"
        with self.assertRaisesRegex(PrecompileError, resume_miss):
            forward(model, x, torch.ones(1), torch.ones(1))
        # Rebuilding the same artifact rebinds its names. Another capture of this
        # module mints the same resume names (backend ids carry a uuid, resume
        # names only the per-process counter), so loading it beside a live one is
        # refused on the resume name and the live one keeps serving; the rows
        # below scrub the live artifact first.
        self.assertEqual(build()(model, x), expected)
        # An untagged holder (a user binding, a live compile) refuses: rebinding
        # would repoint its LOAD_GLOBAL.
        resume_name = frames[1]["resume_names"][0]
        with mock.patch.dict(scope, {resume_name: lambda *args: None}):
            with self.assertRaisesRegex(PrecompileError, resume_name):
                build()
        # Two artifacts of one capture keep the backend ids and differ only in
        # _BACKENDS (here: the subgraphs rotated across the ids): the tag covers
        # both, and the refusal precedes any seeding, so the live artifact's
        # subgraph bindings are untouched and it still serves its own answer.
        subgraphs = list(backends.values())
        twin = _b64(dict(zip(backends, subgraphs[1:] + subgraphs[:1])))
        with mock.patch.dict(ns, {"_BACKENDS": twin}):
            with self.assertRaisesRegex(PrecompileError, "only one standalone"):
                build()
        self.assertEqual(forward(model, x), expected)
        other = _b64({f"{k}_other": v for k, v in backends.items()})
        trivial = [frames[0], {**frames[1], "variants": []}]
        with mock.patch.dict(ns, {"_FRAMES": _b64(trivial)}):
            with mock.patch.dict(ns, {"_BACKENDS": other}):
                with self.assertRaisesRegex(PrecompileError, "'__resume_at_"):
                    build()
            self.assertEqual(forward(model, x), expected)
            # A zero-variant continuation is diagnosed by cause (trivial or
            # BYPASSED), not as a coverage gap, at the call that reaches it; the
            # build succeeds where the entry would refuse.
            scrub()
            with self.assertRaisesRegex(PrecompileError, "produced no guarded code"):
                build()(model, x)
        bypassed = [frames[0], {**frames[1], "bypassed": True, "variants": []}]
        with mock.patch.dict(ns, {"_FRAMES": _b64(bypassed)}):
            scrub()
            forward_bypassed = build()
        with self.assertRaisesRegex(PrecompileError, "was BYPASSED"):
            forward_bypassed(model, x)
        # A dead record from a module this process cannot import is not what the
        # artifact dispatches, so it neither refuses the load nor binds anything.
        dead = {**frames[1], "variants": [], "bypassed": True}
        dead["python_module"] = "precompile_test_no_such_module"
        dead["resume_names"] = ["__resume_at_dead"]
        with mock.patch.dict(ns, {"_FRAMES": _b64(frames + [dead])}):
            scrub()
            self.assertEqual(build()(model, x), expected)
        self.assertNotIn("__resume_at_dead", scope)

    def test_entry_binding_records_defaults(self):
        from torch._precompile import _entry_binding

        def step(model, x, scale=2.0, *, mode="sum"):
            return model(x) * scale

        def plain(model, x):
            return model(x)

        self.assertEqual(
            _entry_binding(step), {"defaults": (2.0,), "kwdefaults": {"mode": "sum"}}
        )
        self.assertEqual(_entry_binding(plain), {"defaults": None, "kwdefaults": None})

    def test_emit_multigraph_driver_source_is_a_complete_section(self):
        import ast

        from torch._precompile import _DRIVER_MAIN, _emit_multigraph_driver_source

        source = _emit_multigraph_driver_source("_build_multigraph_forward")
        self.assertTrue(source.endswith(_DRIVER_MAIN))
        body = ast.parse(source).body
        kinds = [type(node).__name__ for node in body]
        self.assertEqual(kinds, ["FunctionDef", "Assign", "If"])
        self.assertEqual(body[0].name, "_build_multigraph_forward")
        self.assertEqual(ast.unparse(body[1]), "forward = _build_multigraph_forward()")

    def test_decompositions_kwarg(self):
        # The decompositions table is threaded into make_fx during capture; a
        # custom decomposition is invoked and the result still matches eager.
        called = []

        def my_relu_decomp(x):
            called.append(True)
            return (x > 0) * x

        decomps = {torch.ops.aten.relu.default: my_relu_decomp}
        m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU()).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(
            lambda model, x: model(x), m, x, decompositions=decomps
        )
        self.assertTrue(called)  # the table was used during capture

        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, x), m(x))

    def test_constant_tensor_is_rejected(self):
        captured = torch.randn(3)
        with self.assertRaisesRegex(PrecompileError, "hard-coded"):
            _precompile_pair(lambda x: x + captured, torch.randn(3))

    def test_global_tensor_rejected_unlike_make_fx(self):
        # Vanilla make_fx silently bakes a referenced global tensor into the
        # GraphModule as a get_attr constant; precompile must instead error.
        from torch.fx.experimental.proxy_tensor import make_fx

        def f(x):
            return x + _GLOBAL_TENSOR

        gm = make_fx(f)(torch.randn(3))
        baked = [
            n.target
            for n in gm.graph.nodes
            if n.op == "get_attr"
            and isinstance(getattr(gm, n.target, None), torch.Tensor)
        ]
        self.assertTrue(baked, "expected vanilla make_fx to bake a tensor constant")

        with self.assertRaisesRegex(PrecompileError, "hard-coded"):
            _precompile_pair(f, torch.randn(3))

    def test_unregistered_module_tensor_attr_is_rejected(self):
        # A plain tensor attribute (not a registered parameter/buffer) is not
        # lifted, so referencing it would bake it in -- this must error.
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 4))
                self.scale = torch.randn(4)  # plain attr, NOT a buffer/parameter

            def forward(self, x):
                return (x @ self.weight) * self.scale

        m = M().eval()
        with self.assertRaisesRegex(PrecompileError, "hard-coded"):
            _precompile_pair(lambda model, x: model(x), m, torch.randn(2, 4))

    def test_export_and_reload_roundtrip(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 3)
                self.register_buffer("b2", torch.randn(3))

            def forward(self, x):
                return torch.relu(self.lin(x)) + self.b2

        m = M().eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)

        self.assertIn("Inductor output code", code)
        self.assertIn("def forward(", code)
        self.assertIn("PARAM_NAMES = ['lin.weight', 'lin.bias']", code)

        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, x), m(x))

    def test_self_contained_exec_needs_no_cache(self):
        # python_code runs standalone with NO cache: exec it and call forward().
        # The default eager backend has no kernels; the captured graph is
        # interpreted directly from the inlined source and the cache is always
        # empty (artifact=None), so python_code is fully self-contained.
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, _cache = _precompile_pair(lambda model, x: model(x), m, x)

        ns = {"__name__": "_artifact"}
        exec(compile(code, "<artifact>", "exec"), ns)
        self.assertEqual(ns["forward"](m, x), m(x))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + Triton")
    def test_artifact_with_module_level_kernels_runs_from_its_file(self):
        # A module-level Triton kernel reads its source back from the module's file,
        # which both the header's runpy.run_path recipe and the inlined load provide.
        m = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.ReLU()).eval().cuda()
        x = torch.randn(3, 8, device="cuda")
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        self.assertRegex(code, r"(?m)^def triton_\w+\(")
        self.assertIn(
            '#     import runpy\n#     ns = runpy.run_path("this_file.py")', code
        )
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "artifact.py")
            with open(path, "w") as f:
                f.write(code)
            self.assertEqual(runpy.run_path(path)["forward"](m, x), m(x))
        for _, f_c in _default_and_inlined_loaders(code, cache, "inductor"):
            self.assertEqual(f_c(m, x), m(x))

    @unittest.skipUnless(
        torch.cuda.is_available(), "needs CUDA + Triton for the kernel cache"
    )
    @torch._inductor.config.patch({"compile_threads": 1})
    def test_cache_reload_without_eager_static_launcher_rehydration(self):
        # A cold load should use JIT instead of eagerly rehydrating the static launcher.
        import torch._inductor.config as ind_config

        if ind_config.force_disable_caches or not ind_config.fx_graph_cache:
            self.skipTest("requires inductor FxGraphCache enabled")
        if not ind_config.use_static_cuda_launcher:
            self.skipTest("requires the static CUDA launcher")
        from torch._dynamo.utils import counters
        from torch._inductor.utils import fresh_cache

        m = (
            torch.nn.Sequential(
                torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)
            )
            .eval()
            .cuda()
        )
        x = torch.randn(3, 8, device="cuda")
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        self.assertIsInstance(cache, bytes)

        with fresh_cache():
            counters.clear()
            f_c = _load_pair(code, cache)
            self.assertEqual(f_c(m, x), m(x))
            self.assertEqual(
                counters["inductor"]["triton_bundler_load_static_autotuner"], 0
            )

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA for Triton autotuning")
    def test_cache_bundles_autotune_artifacts(self):
        from torch._inductor.utils import fresh_cache

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = torch.nn.Linear(512, 512)
                self.l2 = torch.nn.Linear(512, 512)

            def forward(self, x):
                return torch.softmax(self.l2(torch.relu(self.l1(x))), dim=-1)

        m = M().cuda().eval()
        x = torch.randn(128, 512, device="cuda")
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        with fresh_cache():
            f_c = _load_pair(code, cache)
            self.assertEqual(f_c(m, x), m(x))

    def test_dtensor_subclass(self):
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("gloo not available")

        from torch.distributed.tensor import DeviceMesh, distribute_tensor, Replicate
        from torch.testing._internal.common_utils import find_free_port

        # Use a free port (a hardcoded one flakes on shared CI) and restore the
        # env afterwards so we do not leak MASTER_ADDR/MASTER_PORT to later tests.
        saved_env = {k: os.environ.get(k) for k in ("MASTER_ADDR", "MASTER_PORT")}
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(find_free_port())
        dist.init_process_group("gloo", rank=0, world_size=1)
        try:
            mesh = DeviceMesh("cpu", list(range(1)))
            m = torch.nn.Linear(4, 3).eval()
            for name, p in list(m.named_parameters()):
                setattr(
                    m,
                    name,
                    torch.nn.Parameter(
                        distribute_tensor(p.detach(), mesh, [Replicate()])
                    ),
                )
            x = distribute_tensor(torch.randn(5, 4), mesh, [Replicate()])
            ref = m(x)

            code, cache = _precompile_pair(lambda model, x: model(x), m, x)
            # Subclass handling is via our own protocol-based driver, not embedded
            # AOTAutograd wrapper source.
            self.assertIn("__tensor_unflatten__", code)
            self.assertNotIn("subclass_wrapper", code)

            # load() takes the bundled-artifact path (real AOTAutograd runtime).
            f_c = _load_pair(code, cache)
            self.assertEqual(f_c(m, x).to_local(), ref.to_local())

            # Also exercise the standalone driver (the generated python, no cache):
            # subclass inputs/outputs handled by the inlined recipes via
            # __tensor_flatten__/__tensor_unflatten__.
            ns = {"__name__": "_dt"}
            exec(compile(code, "<dt>", "exec"), ns)
            self.assertEqual(ns["forward"](m, x).to_local(), ref.to_local())
        finally:
            dist.destroy_process_group()
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_cache_holds_only_artifact(self):
        # The cache is purely an acceleration: the only COMPILED blob it carries is the
        # ``artifact`` (no weights, no calling-convention metadata -- that lives in
        # python_code, the single source of truth, and load() parses it back from
        # there). The envelope additionally carries a lightweight format/version/backend
        # integrity tag (plain str/int), which load() verifies.
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)

        from torch._precompile import _CACHE_FORMAT, _CACHE_VERSION

        blob = torch.load(io.BytesIO(cache), weights_only=False)
        # The artifact is the only compiled blob; the rest is the integrity tag (the
        # format/version/backend tag plus a code_hash binding the cache to its python_code).
        self.assertEqual(
            set(blob),
            {"artifact", "format", "version", "backend", "tracer", "code_hash"},
        )
        self.assertEqual(blob["format"], _CACHE_FORMAT)
        self.assertEqual(blob["version"], _CACHE_VERSION)
        self.assertEqual(blob["backend"], "inductor")
        self.assertIsInstance(blob["artifact"], bytes)
        # The calling convention is recoverable from python_code alone.
        from torch._precompile import _parse_artifact_metadata

        meta = _parse_artifact_metadata(code)
        self.assertEqual(meta["BACKEND"], "inductor")
        self.assertEqual(meta["MODULE_POSITIONS"], [0])

        # load() works using metadata from python_code + artifact from the cache.
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, x), m(x))

    def test_inlined_fallback_when_artifact_absent(self):
        # When the cache holds no serialized artifact, load() falls back to
        # executing the inlined python (recompiling kernels). Force that branch by
        # stripping the artifact and check it still matches eager; this also
        # exercises the self-contained inlined path (JIT from inlined source).
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)

        blob = torch.load(io.BytesIO(cache), weights_only=False)
        self.assertIsNotNone(blob["artifact"])

        f_c = _load_pair(code, _strip_artifact(cache))
        self.assertEqual(f_c(m, x), m(x))

    def test_cache_envelope_is_weights_only_safe(self):
        # The cache is a plain {"artifact": bytes, "format"/"version"/"backend": ...}
        # envelope of only str/int/bytes: it loads with the safe unpickler
        # (weights_only=True). The executable part is the inner artifact bytes, fed to
        # load_cache_artifacts inside load() to prime the inductor cache -- that (plus the
        # subsequent exec of python_code) is the code-execution step, not this outer load.
        # The integrity tag is present and correct (and itself weights_only-safe).
        from torch._precompile import _CACHE_FORMAT, _CACHE_VERSION

        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        _code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        blob = torch.load(io.BytesIO(cache), weights_only=True)  # must not raise
        self.assertEqual(
            set(blob),
            {"artifact", "format", "version", "backend", "tracer", "code_hash"},
        )
        self.assertEqual(blob["format"], _CACHE_FORMAT)
        self.assertEqual(blob["version"], _CACHE_VERSION)
        self.assertEqual(blob["backend"], "inductor")
        # code_hash is a plain str (sha256 hexdigest), so the envelope stays
        # weights_only-safe even with this added key.
        self.assertIsInstance(blob["code_hash"], str)

    def test_wrong_param_count_model_rejected(self):
        # Invariant 2: a runtime model whose param/buffer count differs from the
        # traced model is rejected with a clear error rather than an opaque inner
        # failure. This exercises the default eager load path, which execs
        # python_code (the eager cache carries no artifact).
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        f_c = _load_pair(code, cache)

        bigger = torch.nn.Sequential(
            torch.nn.Linear(4, 4), torch.nn.Linear(4, 3)
        ).eval()
        with self.assertRaisesRegex(PrecompileError, "structurally identical"):
            f_c(bigger, x)

    def test_wrong_param_count_rejected_inlined(self):
        # The same guard fires on the inlined (no-cache) path with the same exception
        # type as the cached path (PrecompileError): strip the artifact so load()
        # execs python_code, then call with a structurally different model.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        f_c = _load_pair(code, _strip_artifact(cache))

        bigger = torch.nn.Sequential(
            torch.nn.Linear(4, 4), torch.nn.Linear(4, 3)
        ).eval()
        with self.assertRaisesRegex(PrecompileError, "structurally identical"):
            f_c(bigger, x)

    def test_runtime_input_structure_mismatch_rejected(self):
        # Invariant 3: a runtime input whose pytree structure differs from the traced
        # example (here a list where a bare tensor was traced) is rejected via the
        # IN_SPEC check, rather than silently flattening to the wrong leaves.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "different structure"):
            f_c(m, [x, x])

    def test_unserializable_in_spec_still_compiles(self):
        # A runtime input whose pytree TreeSpec is not JSON-serializable (an unregistered
        # collections.namedtuple) must still compile/run on the default eager backend:
        # IN_SPEC degrades to None and the structure check is skipped rather than
        # hard-failing.
        import collections

        P = collections.namedtuple("P", ["x", "y"])
        m = torch.nn.Linear(4, 3).eval()
        inp = P(torch.randn(5, 4), torch.randn(5, 4))
        code, cache = _precompile_pair(lambda model, p: model(p.x + p.y), m, inp)
        self.assertIn("IN_SPEC = None", code)
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, inp), m(inp.x + inp.y))

    def test_unserializable_context_in_spec_still_compiles(self):
        # A registered pytree node whose context is not JSON-dumpable makes
        # treespec_dumps raise TypeError (not NotImplementedError); IN_SPEC must still
        # degrade to None rather than crashing precompile.
        m = torch.nn.Linear(4, 3).eval()
        inp = _UnserializableCtxInput(torch.randn(5, 4), torch.randn(5, 4))
        code, cache = _precompile_pair(lambda model, h: model(h.a + h.b), m, inp)
        self.assertIn("IN_SPEC = None", code)
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, inp), m(inp.a + inp.b))

    def test_unserializable_out_spec_hard_fails(self):
        # OUT_SPEC is load-bearing (the driver rebuilds fn's output via tree_unflatten),
        # so unlike IN_SPEC it CANNOT degrade to None. An fn that RETURNS an unregistered
        # collections.namedtuple has a non-JSON-serializable output TreeSpec and must
        # raise a clear PrecompileError rather than leaking a raw pytree error.
        import collections

        Out = collections.namedtuple("Out", ["a", "b"])
        with self.assertRaisesRegex(
            PrecompileError, "cannot serialize the output structure"
        ):
            _precompile_pair(lambda x: Out(x + 1, x + 2), torch.randn(4))

    def test_input_leaf_count_mismatch_rejected_when_spec_unserializable(self):
        # When IN_SPEC degrades to None the structural in_spec check is skipped; a runtime
        # input flattening to a DIFFERENT leaf count must still raise a clean
        # PrecompileError (not a raw zip/unpack error) on the live and eager-inlined paths.
        m = torch.nn.Linear(4, 3).eval()
        inp = _UnserializableCtxInput(torch.randn(5, 4), torch.randn(5, 4))
        for backend in ("inductor", "eager"):
            code, cache = _precompile_pair(
                lambda model, h: model(h.a + h.b), m, inp, backend=backend
            )
            self.assertIn("IN_SPEC = None", code)
            f = _load_pair(code, cache)
            with self.assertRaisesRegex(PrecompileError, "flattened to"):
                f(m, torch.randn(5, 4))  # one leaf vs the traced two

    def test_user_input_error_precedes_structural_error(self):
        # All three load paths run the user-input checks BEFORE the structural model-name
        # check, so a call violating BOTH (wrong dtype and a different model) reports the
        # user-input (dtype) error, keeping the first-reported error consistent.
        m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)

        class B(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l0 = torch.nn.Linear(4, 4)
                self.l1 = torch.nn.Linear(4, 3)

            def forward(self, t):
                return self.l1(self.l0(t))

        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
        f_c = _load_pair(code, cache)
        f_i = _load_pair(code, _strip_artifact(cache))
        code_e, cache_e = _precompile_pair(lambda mm, t: mm(t), m, x, backend="eager")
        f_e = _load_pair(code_e, cache_e)
        for f in (f_c, f_i, f_e):
            with self.assertRaisesRegex(PrecompileError, "dtype"):
                f(
                    B(), x.double()
                )  # wrong model AND wrong dtype -> dtype reported first

    def test_unserializable_out_spec_rejected(self):
        # OUT_SPEC is load-bearing (the driver rebuilds fn's output via tree_unflatten),
        # so unlike IN_SPEC it cannot degrade to None: a fn returning an unregistered
        # namedtuple must fail with a clear PrecompileError, not a raw pytree error, on
        # both backends. A registered namedtuple output round-trips fine.
        import collections

        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        NT = collections.namedtuple("NT", ["p", "q"])
        for backend in ("inductor", "eager"):
            with self.assertRaisesRegex(PrecompileError, "output structure"):
                _precompile_pair(
                    lambda model, xx: NT(model(xx), model(xx) + 1),
                    m,
                    x,
                    backend=backend,
                )
        # A registered namedtuple output serializes and round-trips on both backends.
        # Registration mutates the process-global pytree registry, so deregister it on
        # cleanup rather than leaking the node into later tests.
        RNT = collections.namedtuple("RNT", ["p", "q"])
        _pytree._register_namedtuple(RNT, serialized_type_name="test_precompile.RNT")
        self.addCleanup(_pytree._deregister_pytree_node, RNT)
        ref = (m(x), m(x) + 1)
        for backend in ("inductor", "eager"):
            code, cache = _precompile_pair(
                lambda model, xx: RNT(model(xx), model(xx) + 1), m, x, backend=backend
            )
            out = _load_pair(code, cache)(m, x)
            self.assertEqual((out.p, out.q), ref)

    def test_cached_and_inlined_paths_agree(self):
        # Both load paths exec the SAME inlined driver in python_code; the only difference
        # is whether the cache primed the kernels first (warm) or not (cold JIT). They must
        # produce identical results -- cross-check via identical scattered grads from a
        # cache-primed load and a cache-stripped (artifact=None) load of the SAME artifact,
        # with multiple modules AND a tied weight across two of them (the case where an
        # ordering divergence in the embedded _extract_param_buffers would show).
        torch.manual_seed(0)
        a = torch.nn.Linear(4, 4, bias=False)
        b = torch.nn.Linear(4, 4, bias=False)
        b.weight = a.weight  # tie across two distinct module args
        c = torch.nn.Linear(4, 3)
        loss_fn = torch.nn.MSELoss()
        x = torch.randn(2, 4)
        target = torch.randn(2, 3)

        def step(ma, mb, mc, x, target):
            loss_fn(mc(mb(torch.relu(ma(x)))), target).backward()

        code, cache = _precompile_pair(step, a, b, c, x, target)

        def grads(ms):
            return [p.grad for m in ms for p in m.parameters()]

        # deepcopy the three together so the a/b weight tie is preserved.
        ca, cb, cc = copy.deepcopy((a, b, c))
        _load_pair(code, cache)(ca, cb, cc, x, target)  # cached path

        ia, ib, ic = copy.deepcopy((a, b, c))
        _load_pair(code, _strip_artifact(cache))(ia, ib, ic, x, target)  # inlined

        for cg, ig in zip(grads((ca, cb, cc)), grads((ia, ib, ic))):
            self.assertEqual(cg, ig)

    def test_eager_param_ordering_agrees_with_inductor(self):
        # Both backends now emit the same _extract_param_buffers (from
        # torch._precompile_driver), which must stay in sync with
        # torch._precompile._intern_param_buffers. The test above cross-checks only the
        # cached vs inductor-inlined paths; cross-check the EAGER backend too, on the same
        # multi-module + tied-weight + backward step, so an ordering divergence in the
        # shared driver shows as a scattered-grad mismatch against the inductor cached path.
        torch.manual_seed(0)
        a = torch.nn.Linear(4, 4, bias=False)
        b = torch.nn.Linear(4, 4, bias=False)
        b.weight = a.weight  # tie across two distinct module args
        c = torch.nn.Linear(4, 3)
        loss_fn = torch.nn.MSELoss()
        x = torch.randn(2, 4)
        target = torch.randn(2, 3)

        def step(ma, mb, mc, x, target):
            loss_fn(mc(mb(torch.relu(ma(x)))), target).backward()

        def grads(ms):
            return [p.grad for m in ms for p in m.parameters()]

        # deepcopy the three together so the a/b weight tie is preserved.
        icode, icache = _precompile_pair(step, a, b, c, x, target)
        ia, ib, ic = copy.deepcopy((a, b, c))
        _load_pair(icode, icache)(ia, ib, ic, x, target)  # inductor cached path

        ecode, ecache = _precompile_pair(step, a, b, c, x, target, backend="eager")
        ea, eb, ec = copy.deepcopy((a, b, c))
        _load_pair(ecode, ecache)(ea, eb, ec, x, target)  # eager path

        ind_grads = grads((ia, ib, ic))
        eager_grads = grads((ea, eb, ec))
        self.assertEqual(len(ind_grads), len(eager_grads))
        for ig, eg in zip(ind_grads, eager_grads):
            self.assertEqual(ig, eg)

    def test_non_module_at_module_position_rejected(self):
        # Passing a non-nn.Module where the traced fn took a module yields a clear
        # PrecompileError citing invariant 2, not a bare AttributeError.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "must be the nn.Module"):
            f_c(x, x)  # tensor at the module slot

    def test_wrong_arg_count_rejected(self):
        # A runtime call with the wrong number of positional args raises a clear
        # PrecompileError (invariant 2) -- not a raw IndexError -- on all three load
        # paths, including when a module is at a non-zero position (where args[i] would
        # otherwise index past the short args tuple).
        m = torch.nn.Linear(4, 3)
        x = torch.randn(2, 4)
        # Module at position 1 (so a missing trailing arg would index past args).
        code, cache = _precompile_pair(lambda xx, model: model(xx), x, m)
        inlined_cache = _strip_artifact(cache)  # force the inlined path
        ecode, ecache = _precompile_pair(
            lambda xx, model: model(xx), x, m, backend="eager"
        )
        loaders = {
            "cached": _load_pair(code, cache),
            "inlined": _load_pair(code, inlined_cache),
            "eager": _load_pair(ecode, ecache),
        }
        for label, f_c in loaders.items():
            with self.subTest(path=label):
                with self.assertRaisesRegex(PrecompileError, "expected 2 positional"):
                    f_c(x)  # too few (omits the module arg)
                with self.assertRaisesRegex(PrecompileError, "expected 2 positional"):
                    f_c(x, m, x)  # too many
                self.assertEqual(f_c(x, m), m(x))  # correct arity still works

    def test_buffer_requiring_grad_rejected(self):
        # A registered buffer with requires_grad=True that receives a gradient is not
        # harvested (only params are), so precompile rejects it rather than silently
        # dropping the grad.
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("b", torch.randn(4, requires_grad=True))

            def forward(self, x):
                return (x * self.b).sum()

        m = M()
        x = torch.randn(4)
        with self.assertRaisesRegex(PrecompileError, "buffer received a gradient"):
            _precompile_pair(lambda model, x: model(x).backward(), m, x)

    def test_user_input_requiring_grad_rejected(self):
        # Sibling of the buffer guard: a requires_grad USER INPUT (not a param) that
        # receives a gradient during the traced backward is not harvested (only params
        # are), so precompile rejects it rather than silently dropping the grad.
        x = torch.randn(4, requires_grad=True)
        with self.assertRaisesRegex(PrecompileError, "user input received a gradient"):
            _precompile_pair(lambda t: (t * t).sum().backward(), x)

    def test_control_flow_subgraph_rejected(self):
        # torch.cond captures as a HOP with get_attr subgraph submodules, which the
        # standalone artifact cannot inline; reject it at capture with a clear message.
        def f(x):
            return torch.cond(x.sum() > 0, lambda t: t + 1, lambda t: t - 1, (x,))

        with self.assertRaisesRegex(PrecompileError, "control-flow subgraph"):
            _precompile_pair(f, torch.randn(4))

    def test_load_falls_back_when_cache_unreconstructable(self):
        # The cache is only an acceleration; python_code always runs standalone. A
        # corrupt / stale cache must degrade to the inlined JIT path, not crash.
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        blob = torch.load(io.BytesIO(cache), weights_only=True)
        self.assertIsNotNone(blob["artifact"])
        blob["artifact"] = b"corrupt-not-a-real-artifact"
        buf = io.BytesIO()
        torch.save(blob, buf)

        f_c = _load_pair(code, buf.getvalue())  # must not raise
        self.assertEqual(f_c(m, x), m(x))

    def test_load_falls_back_on_corrupt_cache_envelope(self):
        # Not just a bad inner artifact -- a corrupt/truncated cache ENVELOPE (not even
        # a valid torch.save blob) must also degrade to the inlined python_code path,
        # since the cache is purely an acceleration.
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, _cache = _precompile_pair(lambda model, x: model(x), m, x)
        f_c = _load_pair(code, b"not-a-torch-save-blob")  # must not raise
        self.assertEqual(f_c(m, x), m(x))

    def test_load_invalid_python_code_rejected(self):
        # load() surfaces a clear PrecompileError (not a raw SyntaxError) when
        # python_code is not valid Python.
        buf = io.BytesIO()
        torch.save({"artifact": None}, buf)
        with self.assertRaisesRegex(PrecompileError, "not valid Python"):
            _load_pair("def (:::", buf.getvalue())

    def test_untrusted_input_warning_fires_per_load(self):
        # The trust warning is emitted PER load (not warning_once) via log.warning on the
        # torch._precompile logger: load() always execs python_code (through
        # _make_inlined_forward), which warns before the exec, whether or not the cache
        # primed the kernels first. Calling load() TWICE must fire the untrusted-input
        # warning on BOTH calls, locking in per-load behavior rather than once-per-process.
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        # Cached path (inductor): the exec of python_code warns about untrusted input.
        code, cache = _precompile_pair(lambda model, t: model(t), m, x)
        for _ in range(2):
            with self.assertLogs("torch._precompile", level="WARNING") as cm:
                _load_pair(code, cache)
            self.assertTrue(
                any("untrusted" in line.lower() for line in cm.output),
                f"cached load did not warn about untrusted input: {cm.output}",
            )
        # Eager backend (empty cache, nothing to prime): load() still EXECs python_code
        # via _make_inlined_forward, which warns about exec'ing untrusted code every load.
        ecode, ecache = _precompile_pair(
            lambda model, t: model(t), m, x, backend="eager"
        )
        for _ in range(2):
            with self.assertLogs("torch._precompile", level="WARNING") as cm:
                _load_pair(ecode, ecache)
            self.assertTrue(
                any("untrusted" in line.lower() for line in cm.output),
                f"inlined load did not warn about untrusted input: {cm.output}",
            )
            self.assertTrue(
                any("EXEC" in line for line in cm.output),
                f"inlined load did not warn about exec'ing python_code: {cm.output}",
            )

    def test_no_compute_graph_rejected_inductor(self):
        # The inductor backend produces no runnable module for a graph with no compute
        # to lower -- one that returns inputs or Python constants unchanged (a constant,
        # a bare passthrough, or an alias like .detach()). Reject with a clear
        # PrecompileError rather than a raw "found 0 runnable modules" RuntimeError. The
        # eager backend handles these (the contract is otherwise identical).
        x = torch.randn(4)
        for fn in (lambda xx: 7, lambda xx: xx, lambda xx: xx.detach()):
            with self.assertRaisesRegex(PrecompileError, "no compute"):
                _precompile_pair(fn, x)
        # The eager backend handles a passthrough and a constant fn.
        code, cache = _precompile_pair(lambda xx: xx, x, backend="eager")
        self.assertEqual(_load_pair(code, cache)(x), x)
        code, cache = _precompile_pair(lambda xx: 7, x, backend="eager")
        self.assertEqual(_load_pair(code, cache)(x), 7)

    def test_same_count_different_structure_rejected(self):
        # Invariant 2: the structural check now compares the baked PARAM_NAMES /
        # BUFFER_NAMES against the runtime model's extracted param/buffer names, so a
        # same-count-but-different-structure (here, differently-NAMED submodules) model
        # is REJECTED rather than silently running the traced graph with the wrong
        # weights. Both the cached and the inlined (artifact-stripped) load paths fire.
        a = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)).eval()
        x = torch.randn(2, 4)
        code, cache = _precompile_pair(lambda m, x: m(x), a, x)
        # The traced names come from the Sequential (``0.weight``, ``1.weight`` ...).
        self.assertIn(
            "PARAM_NAMES = ['0.weight', '0.bias', '1.weight', '1.bias']", code
        )

        class B(torch.nn.Module):  # same 4 params (same count/shapes), different names
            def __init__(self):
                super().__init__()
                self.l0 = torch.nn.Linear(4, 4)
                self.l1 = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.l0(x) + self.l1(x)

        b = B().eval()
        loaders = {
            "cached": _load_pair(code, cache),
            "inlined": _load_pair(code, _strip_artifact(cache)),
        }
        for label, f_c in loaders.items():
            with self.subTest(path=label):
                with self.assertRaisesRegex(
                    PrecompileError, "do not match the traced model"
                ):
                    f_c(b, x)

    def test_same_count_different_structure_rejected_eager(self):
        # The eager driver's _check_structure rejects a same-param-COUNT but
        # different-NAME model (here differently-named submodules) rather than
        # silently running the traced graph with the wrong weights (invariant 2).
        # What's distinct from test_wrong_param_count_model_rejected above is the
        # INPUT -- same count / different name, not a count mismatch.
        a = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)).eval()
        x = torch.randn(2, 4)
        code, cache = _precompile_pair(lambda m, x: m(x), a, x, backend="eager")
        self.assertIn(
            "PARAM_NAMES = ['0.weight', '0.bias', '1.weight', '1.bias']", code
        )

        class B(torch.nn.Module):  # same 4 params (same count/shapes), different names
            def __init__(self):
                super().__init__()
                self.l0 = torch.nn.Linear(4, 4)
                self.l1 = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.l0(x) + self.l1(x)

        b = B().eval()
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "do not match the traced model"):
            f_c(b, x)

    # Input mutation, output aliasing, tensor subclasses, and functionalized RNG are
    # SUPPORTED: the inductor backend lowers through aot_autograd.compile_to_python,
    # which composes AOTAutograd's own codegen'd prelude/epilogue into the artifact.
    # Only effectful ops are rejected up front (see test_effectful_op_unsupported).

    def test_effectful_op_unsupported(self):
        # Effectful custom ops are rejected up front by _assert_supported, which
        # detects the with_effects HOP in the captured graph -- the effect cannot
        # be lowered to standalone source, so capture fails cleanly.
        from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
        from torch.library import _scoped_library

        with _scoped_library("mlprecompile", "FRAGMENT") as lib:
            lib.define("eff(Tensor x) -> Tensor")
            lib.impl("eff", lambda x: x + 1.0, "CompositeExplicitAutograd")
            lib.impl("eff", lambda x: torch.empty_like(x), "Meta")
            op = torch.ops.mlprecompile.eff.default
            _register_effectful_op(op, _EffectType.ORDERED)
            try:
                with self.assertRaisesRegex(
                    PrecompileError, "effectful op.*not supported yet"
                ):
                    _precompile_pair(
                        lambda a: torch.ops.mlprecompile.eff(a), torch.randn(4)
                    )
            finally:
                _register_effectful_op(op, None)

    def test_tracer_default_and_explicit_make_fx(self):
        # tracer defaults to "make_fx"; passing it explicitly is equivalent and works.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        for kwargs in ({}, {"tracer": "make_fx"}):
            code, cache = _precompile_pair(lambda model, xx: model(xx), m, x, **kwargs)
            self.assertEqual(_load_pair(code, cache)(m, x), m(x))

    def test_tracer_dynamo_not_implemented(self):
        # "dynamo" is a valid (planned) tracer value but is not implemented yet; it must
        # raise NotImplementedError, not silently fall back to make_fx.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        with self.assertRaisesRegex(NotImplementedError, "tracer='dynamo'"):
            _precompile_pair(lambda model, xx: model(xx), m, x, tracer="dynamo")

    def test_backend_invalid_raises(self):
        a, b = torch.randn(4, 4), torch.randn(4, 4)
        with self.assertRaisesRegex(
            ValueError, "backend must be 'inductor' or 'eager'"
        ):
            _precompile_pair(lambda x, y: x + y, a, b, backend="nope")

    def test_tracer_invalid_raises(self):
        a, b = torch.randn(4, 4), torch.randn(4, 4)
        with self.assertRaisesRegex(ValueError, "tracer must be 'make_fx' or 'dynamo'"):
            _precompile_pair(lambda x, y: x + y, a, b, tracer="nope")

    def test_artifact_backend_value_is_validated_before_exec(self):
        # A source whose BACKEND tag names an unknown backend is refused as a
        # malformed artifact, with the loader's own error type and before any
        # exec: the source is parsed before the cache is read.
        from torch._precompile import _parse_artifact_metadata

        m, x = torch.nn.Linear(4, 3).eval(), torch.randn(2, 4)
        code, cache = _precompile_pair(
            lambda model, xx: model(xx), m, x, backend="eager"
        )
        bad_code = code.replace("BACKEND = 'eager'", "BACKEND = 'nope'")
        self.assertNotEqual(bad_code, code)
        with self.assertRaisesRegex(PrecompileError, "unknown backend 'nope'"):
            _parse_artifact_metadata(bad_code)
        with self.assertRaisesRegex(PrecompileError, "unknown backend 'nope'"):
            _load_pair(bad_code, cache)

    def test_backend_default_is_inductor(self):
        # The default lowers through Inductor: the generated code inlines the Inductor
        # output module. Use a graph_partition-agnostic marker (the ``call = runner.call``
        # form is only emitted when config.graph_partition is on, which is off in fbcode).
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, _ = _precompile_pair(lambda model, x: model(x), m, x)
        self.assertIn("Inductor output code", code)

    def test_inductor_graph_partition_off(self):
        # graph_partition defaults off in fbcode; the Inductor output module then exposes
        # a top-level ``def call(args):`` instead of ``call = runner.call``. The source
        # extractor must still find it (regression: it previously matched only the
        # runner.call form, so torch.compiler.precompile crashed in fbcode).
        import torch._inductor.config as ind_config

        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        with ind_config.patch(graph_partition=False):
            code, cache = _precompile_pair(lambda model, xx: model(xx), m, x)
            self.assertNotIn("call = runner.call", code)  # non-partition form
            f_c = _load_pair(code, cache)
            self.assertEqual(f_c(m, x), m(x))

    def test_inductor_caches_disabled(self):
        # Source is captured off codegen (GraphLowering.save_output_code), not the cache
        # bundle, so precompile must work even when caching is disabled -- producing a
        # runnable python_code with an empty cache, not a misleading "non-cacheable HOP"
        # error. Covers force_disable_caches and fx_graph_cache=False.
        import torch._inductor.config as ind_config

        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        for patch in (
            {"force_disable_caches": True},
            {"fx_graph_cache": False},
        ):
            with ind_config.patch(**patch):
                code, cache = _precompile_pair(lambda model, xx: model(xx), m, x)
                # No saveable artifact when caches are off; the cache is empty.
                blob = torch.load(io.BytesIO(cache), weights_only=True)
                self.assertIsNone(blob["artifact"], patch)
                # python_code still runs standalone (JITs from inlined source).
                ns = {"__name__": "_a"}
                exec(compile(code, "<a>", "exec"), ns)
                self.assertEqual(ns["forward"](m, x), m(x), patch)
                # ...and load() falls back to the inlined path.
                self.assertEqual(_load_pair(code, cache)(m, x), m(x), patch)

    def test_inductor_cpp_wrapper_pinned_off(self):
        # cpp_wrapper would make Inductor emit a C++ ``call`` (no python module); a
        # python artifact cannot come from it, so compile_to_python pins it off. With
        # cpp_wrapper=True ambient, precompile must still produce a working python artifact.
        import torch._inductor.config as ind_config

        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        with ind_config.patch(cpp_wrapper=True):
            code, cache = _precompile_pair(lambda model, xx: model(xx), m, x)
            f_c = _load_pair(code, cache)
            self.assertEqual(f_c(m, x), m(x))

    def test_example_grad_restored_when_fn_raises(self):
        # If fn runs a backward then raises during the make_fx trace, the example
        # model's .grad must be restored (the snapshot/restore is in a finally), not
        # left clobbered -- precompile does not mutate the example model's grads.
        torch.manual_seed(0)
        m = torch.nn.Linear(4, 3)
        x = torch.randn(5, 4)
        for p in m.parameters():
            self.assertIsNone(p.grad)

        def boom(model, xx):
            model(xx).sum().backward()  # populates .grad on the lifted example params
            raise ValueError("boom")

        with self.assertRaisesRegex(ValueError, "boom"):
            _precompile_pair(boom, m, x)
        for n, p in m.named_parameters():
            self.assertIsNone(p.grad, f"{n}: example .grad must be restored on failure")

    def test_unbacked_capture_with_preexisting_grad(self):
        # Regression: in the mark_unbacked path the example params are fakeified BEFORE
        # the grad clear. A model with a pre-existing .grad (the warmup-step-then-
        # precompile flow) plus a backward in fn must still capture -- the clear must
        # precede fakeify so the fakes inherit no grad -- and the real .grad is restored.
        from torch._dynamo.decorators import mark_unbacked

        torch.manual_seed(0)
        m = torch.nn.Linear(4, 3)
        x = torch.randn(8, 4)
        m(x).sum().backward()  # warmup: populate .grad before precompile
        saved = {n: p.grad.clone() for n, p in m.named_parameters()}
        mark_unbacked(x, 0)
        code, _ = _precompile_pair(lambda mm, t: mm(t).sum().backward(), m, x)
        self.assertIn("USER_INPUT_SHAPES = [(None, 4)]", code)  # dim 0 is dynamic
        for n, p in m.named_parameters():
            self.assertEqual(p.grad, saved[n])  # warmup grad restored, not clobbered

    def test_backend_eager_no_inductor_lowering(self):
        # backend="eager" skips Inductor: the generated code has no inductor ``call``
        # entry point, and instead embeds the readable captured ATen graph and the
        # eager driver. The eager backend has no kernels to accelerate, so the cache
        # is empty -- python_code is the whole artifact.
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x, backend="eager")
        self.assertIn('backend="eager"', code)
        self.assertNotIn("call = runner.call", code)
        self.assertIn("torch.ops.aten", code)  # readable captured graph

        # The cache holds no artifact (eager caches nothing); the backend tag lives in
        # python_code (the single source of truth). The envelope still carries the
        # integrity tag, with backend='eager' to match python_code.
        self.assertIn("BACKEND = 'eager'", code)
        from torch._precompile import _CACHE_FORMAT, _CACHE_VERSION

        blob = torch.load(io.BytesIO(cache), weights_only=False)
        self.assertEqual(
            set(blob),
            {"artifact", "format", "version", "backend", "tracer", "code_hash"},
        )
        self.assertIsNone(blob["artifact"])  # eager has no compiled blob to bundle
        self.assertEqual(blob["format"], _CACHE_FORMAT)
        self.assertEqual(blob["version"], _CACHE_VERSION)
        self.assertEqual(blob["backend"], "eager")

    def test_backend_eager_self_contained_exec(self):
        # The eager python_code execs standalone with NO cache (the captured graph
        # is inlined) and runs, matching eager.
        m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU()).eval()
        x = torch.randn(5, 4)
        code, _cache = _precompile_pair(
            lambda model, x: model(x), m, x, backend="eager"
        )

        ns = {"__name__": "_eager"}
        exec(compile(code, "<eager>", "exec"), ns)
        self.assertEqual(ns["forward"](m, x), m(x))

    def test_preexisting_param_grad_capture_succeeds(self):
        # Precompiling a backward fn on a model whose params already carry a .grad (the
        # common warmup-step-then-precompile flow) must capture cleanly: the pre-existing
        # grad must be cleared before tracing, not baked as a constant (invariant 1).
        # Eager simply accumulates a second backward, so precompile must too.
        torch.manual_seed(0)
        m = torch.nn.Linear(4, 3)
        x = torch.randn(5, 4)
        m(x).sum().backward()  # warmup: params now carry a .grad
        self.assertIsNotNone(m.weight.grad)
        grad_before = m.weight.grad.clone()

        code, cache = _precompile_pair(
            lambda model, xx: model(xx).sum().backward(), m, x
        )
        # Capture must not mutate the example model's pre-existing grad (restored).
        self.assertEqual(m.weight.grad, grad_before)

        run = torch.nn.Linear(4, 3)
        run.load_state_dict(m.state_dict())
        _load_pair(code, cache)(run, x)  # run.grad starts None
        ref = torch.nn.Linear(4, 3)
        ref.load_state_dict(m.state_dict())
        ref(x).sum().backward()
        for (n, p), (_, rp) in zip(run.named_parameters(), ref.named_parameters()):
            self.assertEqual(p.grad, rp.grad, n)

    def test_nontensor_output_inductor_clean_error(self):
        # A non-tensor python value (float, complex, str, ...) in fn's output trips the
        # inductor backend's codegen assert; surface a clear PrecompileError (not a raw
        # InductorError) pointing to backend="eager". int / None outputs lower fine, and
        # eager handles the non-tensor value.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(2, 4)
        for bad in (3.14, 2 + 3j, "hi"):
            with self.assertRaisesRegex(PrecompileError, "non-tensor Python value"):
                _precompile_pair(lambda model, t, b=bad: (model(t), b), m, x)
        for extra in (7, None):
            code, cache = _precompile_pair(
                lambda model, t, e=extra: (model(t), e), m, x
            )
            self.assertEqual(_load_pair(code, cache)(m, x)[1], extra)
        ecode, ecache = _precompile_pair(
            lambda model, t: (model(t), 3.14), m, x, backend="eager"
        )
        self.assertEqual(_load_pair(ecode, ecache)(m, x)[1], 3.14)

    def test_input_layout_mismatch_inductor_clean_error(self):
        # The inductor backend bakes each input's stride / memory format (invariant 6);
        # a same-shape input with a different layout must raise a clear PrecompileError
        # (not a raw assert_size_stride AssertionError) on BOTH the cached and inlined
        # paths. The eager backend is layout-flexible and accepts it.
        m = torch.nn.Linear(8, 5).eval()
        xex = torch.randn(
            8, 6
        ).t()  # example: shape (6, 8), non-contiguous stride (1, 6)
        self.assertFalse(xex.is_contiguous())
        code, cache = _precompile_pair(lambda model, t: model(t), m, xex)
        self.assertIn("assert_size_stride", code)  # the layout guard we convert
        xrt = torch.randn(6, 8)  # same shape, contiguous -> different layout
        with self.assertRaisesRegex(PrecompileError, "memory format"):
            _load_pair(code, cache)(m, xrt)  # cached path
        with self.assertRaisesRegex(PrecompileError, "memory format"):
            _load_pair(code, _strip_artifact(cache))(m, xrt)  # inlined path
        # A matching (same-stride) input still works on inductor.
        xmatch = torch.randn(8, 6).t()
        self.assertEqual(_load_pair(code, cache)(m, xmatch), m(xmatch))
        # The eager backend accepts the differently-strided input.
        ecode, ecache = _precompile_pair(
            lambda model, t: model(t), m, xex, backend="eager"
        )
        self.assertEqual(_load_pair(ecode, ecache)(m, xrt), m(xrt))

    def test_input_layout_mismatch_enforced_without_size_asserts(self):
        # The layout guard must be a PROACTIVE driver check, not a reliance on inductor's
        # assert_size_stride: with size_asserts=False the assert is elided, so a naive
        # try/except would silently read wrong strides. Both load paths must still raise.
        import torch._inductor.config as ind_config

        m = torch.nn.Linear(8, 5).eval()
        xex = torch.randn(8, 6).t()  # non-contiguous example, shape (6, 8)
        xrt = torch.randn(6, 8)  # same shape, contiguous -> different layout
        with ind_config.patch(size_asserts=False):
            code, cache = _precompile_pair(lambda model, t: model(t), m, xex)
            with self.assertRaisesRegex(PrecompileError, "memory format"):
                _load_pair(code, cache)(m, xrt)  # cached path
            with self.assertRaisesRegex(PrecompileError, "memory format"):
                _load_pair(code, _strip_artifact(cache))(m, xrt)  # inlined

    def test_input_shape_mismatch_clean_error(self):
        # A same-structure but wrong-SHAPE input is an invariant-3 (shape) mismatch, NOT
        # an invariant-6 layout one: the driver must say "shape" / invariant 3 and not
        # misadvise a no-op .contiguous() (both inputs here are already contiguous).
        m = torch.nn.Linear(8, 5).eval()
        xex = torch.randn(6, 8)  # contiguous example
        xrt = torch.randn(7, 8)  # contiguous, different shape (same pytree structure)
        code, cache = _precompile_pair(lambda model, t: model(t), m, xex)
        with self.assertRaisesRegex(PrecompileError, "shape"):
            _load_pair(code, cache)(m, xrt)  # cached path
        with self.assertRaisesRegex(PrecompileError, "shape"):
            _load_pair(code, _strip_artifact(cache))(m, xrt)  # inlined path
        # The error must NOT mislabel a pure shape mismatch as a memory-format one.
        try:
            _load_pair(code, cache)(m, xrt)
        except PrecompileError as e:
            self.assertNotIn("memory format", str(e))

    def test_size1_dim_stride_exempt_like_inductor(self):
        # A size-1 dim's stride is irrelevant (one element); inductor's assert_size_stride
        # ignores it (guards.cpp), so the proactive layout check must too -- a kept-dim
        # slice x[i:i+1] (size-1 dim with a wider stride) must RUN, not raise.
        m = torch.nn.Linear(4, 3).eval()
        xex = torch.randn(1, 4)  # contiguous, stride (4, 1)
        code, cache = _precompile_pair(lambda model, t: model(t), m, xex)
        row = torch.randn(2, 8)[
            0:1, :4
        ]  # shape (1, 4), stride (8, 1): size-1 dim differs
        self.assertEqual(tuple(row.shape), (1, 4))
        self.assertNotEqual(row.stride(), xex.stride())
        self.assertEqual(_load_pair(code, cache)(m, row), m(row))
        self.assertEqual(_load_pair(code, _strip_artifact(cache))(m, row), m(row))

    def test_empty_input_shape_is_still_checked(self):
        # The numel==0 exemption must relax ONLY the (meaningless) stride check, not the
        # shape check: an empty runtime input whose shape differs from the example must
        # still raise invariant 3, not silently return the traced-shape output.
        code, cache = _precompile_pair(lambda t: t.sum(0), torch.randn(0, 4))
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "shape"):
            f_c(torch.randn(0, 6))
        # A matching empty input runs (shape matches; stride is not checked).
        self.assertEqual(f_c(torch.randn(0, 4)), torch.randn(0, 4).sum(0))

    def test_shape_only_input_is_layout_flexible(self):
        # An input used only for its .shape (not its data) is not stride-consumed by the
        # kernel, so inductor emits no assert_size_stride for it; a transposed version
        # (same shape) must RUN, not be wrongly rejected as a memory-format mismatch.
        class M(torch.nn.Module):
            def forward(self, x, y):
                return y * x.shape[0]

        m = M().eval()
        x = torch.randn(4, 4)  # square so .t() keeps shape (4, 4)
        y = torch.randn(4, 4)
        code, cache = _precompile_pair(lambda mm, a, b: mm(a, b), m, x, y)
        f_c = _load_pair(code, cache)
        xt = x.t()  # same shape, different stride; only x.shape is consumed
        self.assertNotEqual(xt.stride(), x.stride())
        self.assertEqual(f_c(m, xt, y), m(xt, y))
        # A different x SHAPE is still rejected (x.shape[0] is baked).
        with self.assertRaisesRegex(PrecompileError, "shape"):
            f_c(m, torch.randn(5, 4), y)

    def test_dynamic_shapes_static_dim_still_checked(self):
        # The non-marked (feature) dim stays specialized: a mismatch on it is rejected,
        # while the marked (batch) dim is free.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(8, 4)
        mark_unbacked(x, 0)
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, torch.randn(16, 4)).shape, (16, 3))  # dynamic dim free
        with self.assertRaisesRegex(PrecompileError, "dynamic dim"):
            f_c(m, torch.randn(16, 5))  # static feature dim mismatched

    def test_dynamic_shapes_guard_required_rejected(self):
        # A graph that must guard on the dynamic dim fails LOUDLY at capture (the unbacked
        # dim cannot be guarded), as a clear PrecompileError rather than a silent artifact.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(8, 4)
        mark_unbacked(x, 0)

        def needs_guard(mm, t):
            if t.shape[0] > 4:
                return mm(t)
            return mm(t) + 1

        with self.assertRaisesRegex(PrecompileError, "guard on a dim marked with"):
            _precompile_pair(needs_guard, m, x)

    def test_dynamic_shapes_eager_rejected(self):
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(8, 4)
        mark_unbacked(x, 0)
        with self.assertRaisesRegex(
            NotImplementedError, "only supported with backend='inductor'"
        ):
            _precompile_pair(lambda mm, t: mm(t), m, x, backend="eager")

    @parametrize("path", ("cached", "inlined"))
    def test_dtype_mismatch_rejected(self, path):
        # Each dense input's dtype is baked at capture (invariant 6); a runtime input of
        # a different dtype is rejected up front on BOTH the cached and inlined paths.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)  # float32 example
        code, cache = _precompile_pair(lambda model, t: model(t), m, x)
        if path == "inlined":
            cache = _strip_artifact(cache)
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "dtype"):
            f_c(m, x.double())

    @unittest.skipUnless(TEST_CUDA, "needs CUDA for a cpu-vs-cuda device mismatch")
    @parametrize("path", ("cached", "inlined"))
    def test_device_mismatch_rejected(self, path):
        # Each dense input's device is baked at capture (invariant 6); a cpu-traced
        # artifact rejects a cuda input up front on BOTH load paths.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)  # cpu example
        code, cache = _precompile_pair(lambda model, t: model(t), m, x)
        if path == "inlined":
            cache = _strip_artifact(cache)
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "device"):
            f_c(m, x.cuda())

    def test_mark_dynamic_backed_rejected(self):
        # Backed dynamic marks (mark_dynamic) have no analogue in the static/unbacked
        # capture path; precompile rejects them loudly rather than silently dropping
        # them and baking a wrong artifact (invariant 3).
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(8, 4)
        mark_dynamic(x, 0)
        with self.assertRaisesRegex(PrecompileError, "mark_dynamic"):
            _precompile_pair(lambda mm, t: mm(t), m, x)

    def test_mark_unbacked_hint_override_honored(self):
        # A mark_unbacked hint_override is a perf-only autotuning size hint (never a
        # guard), so precompile does NOT reject it; the single artifact is valid for any
        # runtime size and the hint is threaded onto the capture ShapeEnv's symbol.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(8, 4)
        mark_unbacked(x, 0, hint_override=16)
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, x), m(x))
        x2 = torch.randn(32, 4)
        self.assertEqual(f_c(m, x2), m(x2))

    def test_mark_unbacked_specialize_on_rejected(self):
        # A mark_unbacked specialize_on list cannot be honored (precompile produces a
        # single artifact, not per-value specializations); it is rejected at capture.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(8, 4)
        mark_unbacked(x, 0, specialize_on=[lambda t: t.shape[0] == 8])
        with self.assertRaisesRegex(PrecompileError, "specialize_on"):
            _precompile_pair(lambda mm, t: mm(t), m, x)

    def test_mark_unbacked_subclass_rejected(self):
        # A mark_unbacked dim on a tensor subclass (DTensor) cannot be honored: the
        # dynamic capture refakes a marked leaf via torch.empty, which drops the subclass
        # and would trace on a plain dense tensor. mark_unbacked stamps its marks on the
        # OUTER DTensor too (the decorator's DTensor branch falls through), so precompile
        # sees the mark and must reject it LOUDLY rather than silently tracing a
        # subclass-stripped tensor (invariant 3).
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("gloo not available")

        from torch.distributed.tensor import DeviceMesh, distribute_tensor, Replicate
        from torch.testing._internal.common_utils import find_free_port

        saved_env = {k: os.environ.get(k) for k in ("MASTER_ADDR", "MASTER_PORT")}
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(find_free_port())
        dist.init_process_group("gloo", rank=0, world_size=1)
        try:
            mesh = DeviceMesh("cpu", list(range(1)))
            m = torch.nn.Linear(4, 3).eval()
            x = distribute_tensor(torch.randn(8, 4), mesh, [Replicate()])
            mark_unbacked(x, 0)
            with self.assertRaisesRegex(PrecompileError, "tensor subclass"):
                _precompile_pair(lambda mm, t: mm(t), m, x)
        finally:
            dist.destroy_process_group()
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    @parametrize("path", ("cached", "inlined"))
    def test_shape_id_mismatched_sizes_rejected(self, path):
        # Two inputs sharing a shape_id reuse ONE unbacked symbol, so their marked dims
        # are equal by construction. A runtime call passing MISMATCHED sizes for those
        # dims violates the baked equality and is rejected with a clear PrecompileError.
        # The cached path catches it via the reconstructed artifact's assert_size_stride;
        # the inlined (artifact-stripped) path catches it via the inlined driver's own
        # assert_size_stride relabel -- exercise both so the inlined driver copy is covered.
        m = torch.nn.Linear(4, 4).eval()
        x = torch.randn(8, 4)
        y = torch.randn(8, 4)
        mark_unbacked(x, 0, shape_id="b")
        mark_unbacked(y, 0, shape_id="b")
        code, cache = _precompile_pair(lambda mm, a, b: mm(a) + b, m, x, y)
        if path == "inlined":
            blob = torch.load(io.BytesIO(cache), weights_only=True)
            blob["artifact"] = None
            buf = io.BytesIO()
            torch.save(blob, buf)
            cache = buf.getvalue()
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "shape or memory format"):
            f_c(m, torch.randn(8, 4), torch.randn(16, 4))

    @parametrize("path", ("cached", "inlined"))
    def test_shape_id_bounds_from_both_occurrences_enforced(self, path):
        # Bounds from BOTH occurrences of a shared shape_id are applied to the single
        # shared symbol at capture: a min on one input and a max on the other are each
        # threaded onto the same unbacked symbol (see _fakeify_with_unbacked) AND baked as
        # a runtime USER_INPUT_BOUNDS guard. mark_unbacked's docstring promises a runtime
        # min/max check; this asserts it actually fires. An OUT-OF-BOUNDS size (< 2 or
        # > 64) is rejected with a PrecompileError naming the bound, while in-bounds sizes
        # (including the boundaries 2 and 64) still run and match eager. Both load paths.
        m = torch.nn.Linear(4, 4).eval()
        x = torch.randn(8, 4)
        y = torch.randn(8, 4)
        mark_unbacked(x, 0, shape_id="b", min=2)
        mark_unbacked(y, 0, shape_id="b", max=64)
        code, cache = _precompile_pair(lambda mm, a, b: mm(a) + b, m, x, y)
        if path == "inlined":
            blob = torch.load(io.BytesIO(cache), weights_only=True)
            blob["artifact"] = None
            buf = io.BytesIO()
            torch.save(blob, buf)
            cache = buf.getvalue()
        f_c = _load_pair(code, cache)
        for bs in (2, 8, 64):  # min boundary, an interior size, max boundary
            xt = torch.randn(bs, 4)
            yt = torch.randn(bs, 4)
            self.assertEqual(f_c(m, xt, yt), m(xt) + yt)
        # Below the declared min on the first occurrence's dim is rejected.
        with self.assertRaisesRegex(PrecompileError, "min=2"):
            f_c(m, torch.randn(1, 4), torch.randn(1, 4))
        # Above the declared max (from the second occurrence) is rejected.
        with self.assertRaisesRegex(PrecompileError, "max=64"):
            f_c(m, torch.randn(65, 4), torch.randn(65, 4))

    @parametrize("path", ("cached", "inlined"))
    def test_mark_unbacked_min_enforced_at_runtime(self, path):
        # mark_unbacked(x, 0, min=4) promises (in its docstring) a runtime check that the
        # dim is >= min. The capture-time torch._check on the unbacked symint never becomes
        # a runtime guard, so precompile bakes USER_INPUT_BOUNDS and the driver enforces it:
        # running the artifact at batch 2 raises a PrecompileError naming the bound on BOTH
        # load paths, while batch 8 runs and matches eager.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(8, 4)
        mark_unbacked(x, 0, min=4)
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
        self.assertIn("USER_INPUT_BOUNDS = [{0: (4, None)}]", code)
        if path == "inlined":
            blob = torch.load(io.BytesIO(cache), weights_only=True)
            blob["artifact"] = None
            buf = io.BytesIO()
            torch.save(blob, buf)
            cache = buf.getvalue()
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "size 2.*min=4"):
            f_c(m, torch.randn(2, 4))
        xt = torch.randn(8, 4)
        self.assertEqual(f_c(m, xt), m(xt))

    def test_eager_backend_wrong_static_shape_rejected(self):
        # The eager driver now checks USER_INPUT_SHAPES too: a wrong static shape is
        # rejected (invariant 3).
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t), m, x, backend="eager")
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "shape"):
            f_c(m, torch.randn(7, 4))

    def test_eager_backend_dtype_mismatch_rejected(self):
        # The eager driver checks USER_INPUT_DTYPES too: a dtype mismatch is rejected
        # (invariant 6).
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t), m, x, backend="eager")
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "dtype"):
            f_c(m, x.double())

    def test_cache_integrity_tampered_backend_rejected(self):
        # The cache envelope's backend tag is an integrity check: a tampered backend
        # (here flipped to a value that does not match python_code's BACKEND) makes
        # load() raise a clear PrecompileError rather than reconstruct a foreign cache.
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t), m, x)
        blob = torch.load(io.BytesIO(cache), weights_only=True)
        blob["backend"] = "eager"  # python_code says inductor
        buf = io.BytesIO()
        torch.save(blob, buf)
        with self.assertRaisesRegex(PrecompileError, "backend"):
            _load_pair(code, buf.getvalue())

    @parametrize("tag", ("format", "version"))
    def test_cache_format_version_mismatch_degrades(self, tag):
        # The cache is acceleration-only, so a FORMAT or VERSION mismatch (a foreign or
        # different-build envelope) is NOT fatal: load() DEGRADES to JIT'ing from
        # python_code rather than hard-failing. The reloaded callable must still run and
        # match eager, and load() must emit a degrade WARNING on the torch._precompile
        # logger. (A BACKEND or CODE_HASH mismatch still hard-fails -- see
        # test_cache_integrity_tampered_backend_rejected and
        # test_load_rejects_mismatched_code_cache_pair.)
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t), m, x)
        blob = torch.load(io.BytesIO(cache), weights_only=True)
        # Tamper either the format string or bump the version to a foreign value.
        blob[tag] = "not-a-precompile-cache" if tag == "format" else 999
        buf = io.BytesIO()
        torch.save(blob, buf)
        with self.assertLogs("torch._precompile", level="WARNING") as cm:
            f_c = _load_pair(code, buf.getvalue())  # must not raise
        self.assertTrue(
            any("different torch build" in line for line in cm.output),
            f"expected a format/version degrade warning, got: {cm.output}",
        )
        self.assertEqual(f_c(m, x), m(x))  # JIT fallback runs and is correct

    def test_missing_calling_convention_metadata_rejected(self):
        # Syntactically valid python_code that lacks a required metadata global is not a
        # precompile artifact; load() raises a clear PrecompileError naming the gap.
        buf = io.BytesIO()
        torch.save(
            {
                "format": "torch.compiler.precompile",
                "version": 1,
                "backend": "inductor",
                "artifact": None,
            },
            buf,
        )
        with self.assertRaisesRegex(
            PrecompileError, "missing calling-convention metadata"
        ):
            _load_pair("x = 1\n", buf.getvalue())

    def test_standalone_runtime_artifact_execs_in_fresh_process(self):
        # A generated artifact that imports a standalone_runtime helper (here output-
        # aliasing, which emits ``from ...standalone_runtime import gen_alias_from_base``)
        # must EXEC in a FRESH process whose only prior import is ``torch`` -- a
        # regression for the runtime_wrappers <-> _dynamo circular import that a cold
        # exec used to hit. We write python_code to a temp file and exec it in a
        # subprocess that imports only torch, then runs forward().
        x = torch.randn(3, 4)
        code, _cache = _precompile_pair(lambda a: a.t(), x)
        self.assertIn("standalone_runtime import gen_alias_from_base", code)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", delete=False
        ) as artifact_file:
            artifact_file.write(code)
            artifact_path = artifact_file.name
        driver = textwrap.dedent(
            f"""
            import torch  # the ONLY pre-import; the artifact must self-bootstrap
            ns = {{"__name__": "_fresh_artifact"}}
            with open({artifact_path!r}) as fh:
                exec(compile(fh.read(), {artifact_path!r}, "exec"), ns)
            x = torch.randn(3, 4)
            out = ns["forward"](x)
            assert torch.equal(out, x.t()), "fresh-process artifact output mismatch"
            print("FRESH_OK")
            """
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", driver],
                capture_output=True,
                text=True,
                timeout=300,
            )
        finally:
            if os.path.exists(artifact_path):
                os.remove(artifact_path)
        self.assertEqual(
            proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        self.assertIn("FRESH_OK", proc.stdout)

    def test_load_rejects_mismatched_code_cache_pair(self):
        # The cache envelope's code_hash (sha256 of python_code) binds a cache to the
        # EXACT python_code it accelerates. Two artifacts from the SAME backend but
        # DIFFERENT fn produce different python_code (hence different code_hash), so
        # pairing one's code with the other's cache must fail loudly rather than
        # silently run the cache's compiled graph under foreign metadata (the core
        # silent-wrong-result guard). The MATCHED pair still runs and is correct.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        codeA, cacheA = _precompile_pair(lambda mm, t: mm(t) * 2, m, x)
        codeB, cacheB = _precompile_pair(lambda mm, t: mm(t) + 100, m, x)
        self.assertNotEqual(codeA, codeB)
        with self.assertRaisesRegex(PrecompileError, "code_hash|does not match"):
            _load_pair(codeA, cacheB)
        f_a = _load_pair(codeA, cacheA)
        self.assertEqual(f_a(m, x), m(x) * 2)

    def test_non_size_stride_assertion_propagates_unchanged(self):
        # The inductor driver's forward() wraps the inlined ``call`` in a try/except
        # AssertionError that relabels ONLY inductor's own assert_size_stride failure
        # (a layout/shape mismatch) as a "shape or memory format" PrecompileError. A
        # NON-size-stride AssertionError (e.g. a user torch._assert or an internal
        # invariant) must propagate with its ORIGINAL message, not be mislabeled. A
        # call() that raises a non-layout AssertionError is hard to trigger from a real
        # compiled artifact, so doctor a real artifact's call() to raise a custom
        # assertion and re-pair its code_hash, exercising the inlined relabel guard.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
        head = code[: code.index("\ndef call(")]
        banner = code.rindex(
            "# " + "=" * 70, 0, code.index("# 2. Calling-convention metadata")
        )
        new_call = (
            '\n\ndef call(args):\n    assert False, "my custom user assertion"\n\n\n'
        )
        new_code = head + new_call + code[banner:]
        blob = torch.load(io.BytesIO(cache), weights_only=True)
        blob["artifact"] = None  # force the inlined path so the doctored call() runs
        import hashlib

        blob["code_hash"] = hashlib.sha256(new_code.encode()).hexdigest()
        buf = io.BytesIO()
        torch.save(blob, buf)
        f = _load_pair(new_code, buf.getvalue())
        with self.assertRaisesRegex(AssertionError, "my custom user assertion"):
            f(m, x)
        # The original assertion must NOT be relabeled as a layout error.
        try:
            f(m, x)
        except AssertionError as e:
            self.assertNotIn("shape or memory format", str(e))

    @parametrize("backend", ("inductor", "eager"))
    def test_renamed_buffer_structural_mismatch_rejected(self, backend):
        # The BUFFER_NAMES half of the structural check (invariant 2): a runtime model
        # whose PARAM names match exactly but a BUFFER is renamed (same count and shape)
        # must be rejected, since the buffer name list is part of the baked structure.
        # The cached/inlined inductor driver and the eager driver each have their own
        # _check_structure, so cover both backends.
        class WithBuf(torch.nn.Module):
            def __init__(self, bufname):
                super().__init__()
                self.lin = torch.nn.Linear(4, 3)
                self.register_buffer(bufname, torch.randn(3))
                self._bn = bufname

            def forward(self, x):
                return self.lin(x) + getattr(self, self._bn)

        m = WithBuf("buf").eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x, backend=backend)
        self.assertIn("BUFFER_NAMES = ['buf']", code)
        renamed = WithBuf("buf2").eval()  # same params, buffer renamed (same shape)
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "do not match the traced model"):
            f_c(renamed, x)

    def test_example_input_inplace_mutation_not_restored(self):
        # Capture EXECUTES fn once on the example inputs (invariant 3), so an in-place
        # mutation fn performs on its example user input happens at capture time and is
        # NOT restored -- only .grad is snapshotted/restored. Pin this surprising contract
        # so it stays covered: the example tensor reflects the mutation afterward.
        scratch = torch.zeros(4)
        _precompile_pair(lambda a: a.add_(1.0), scratch)
        self.assertEqual(scratch, torch.ones(4))

    @parametrize("path", ("cached", "inlined", "eager"))
    def test_wrong_dtype_rejected_across_all_paths(self, path):
        # The same wrong-dtype input is rejected on ALL load paths -- cached (artifact),
        # inlined (artifact stripped), and eager -- each with its own driver copy of the
        # dtype check (invariant 6). Loading the SAME inductor artifact via cached and
        # inlined, plus a separate eager artifact, keeps the three drivers in agreement.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        if path == "eager":
            code, cache = _precompile_pair(lambda mm, t: mm(t), m, x, backend="eager")
        else:
            code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
            if path == "inlined":
                cache = _strip_artifact(cache)
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "dtype"):
            f_c(m, x.double())

    @unittest.skipUnless(TEST_CUDA, "needs CUDA for a cpu-vs-cuda device mismatch")
    def test_eager_device_mismatch_rejected(self):
        # The eager driver bakes each input's device (invariant 6): a cpu-traced eager
        # artifact rejects a cuda input up front, like the inductor backend.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)  # cpu example
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x, backend="eager")
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "device"):
            f_c(m, x.cuda())

    def test_unserializable_in_spec_accepts_distinct_structures(self):
        # When IN_SPEC degrades to None (the input pytree spec was not serializable) the
        # structural in_spec check is SKIPPED -- a documented best-effort limit. Two
        # SAME-leaf-count, same-per-leaf-shape but STRUCTURALLY DISTINCT runtime inputs
        # are therefore both accepted without error (the only check left is leaf count /
        # per-leaf shape). Make that best-effort gap explicit.
        m = torch.nn.Linear(4, 3).eval()
        inp = _UnserializableCtxInput(torch.randn(5, 4), torch.randn(5, 4))
        code, cache = _precompile_pair(lambda model, h: model(h.a + h.b), m, inp)
        self.assertIn("IN_SPEC = None", code)
        f_c = _load_pair(code, cache)
        t = torch.randn(5, 4)
        # The traced structure (the custom node) and a plain list of the same two leaves
        # have distinct pytree structures but the same flattened leaves/shapes; both run.
        out_node = f_c(m, _UnserializableCtxInput(t, t))
        out_list = f_c(m, [t, t])
        self.assertEqual(out_node, m(t + t))
        self.assertEqual(out_list, m(t + t))

    @parametrize("path", ("cached", "inlined"))
    def test_mark_unbacked_max_enforced_at_runtime(self, path):
        # The max-only mirror of test_mark_unbacked_min_enforced_at_runtime:
        # mark_unbacked(x, 0, max=16) records USER_INPUT_BOUNDS = [{0: (None, 16)}] and
        # the driver rejects an ABOVE-max runtime size on BOTH load paths (the capture-time
        # torch._check never becomes a runtime guard on an unbacked symint), while an
        # in-bounds size runs and matches eager.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(8, 4)
        mark_unbacked(x, 0, max=16)
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
        self.assertIn("USER_INPUT_BOUNDS = [{0: (None, 16)}]", code)
        if path == "inlined":
            blob = torch.load(io.BytesIO(cache), weights_only=True)
            blob["artifact"] = None
            buf = io.BytesIO()
            torch.save(blob, buf)
            cache = buf.getvalue()
        f_c = _load_pair(code, cache)
        with self.assertRaisesRegex(PrecompileError, "max"):
            f_c(m, torch.randn(32, 4))
        xt = torch.randn(8, 4)
        self.assertEqual(f_c(m, xt), m(xt))

    @unittest.skipUnless(TEST_CUDA, "functionalize_rng_ops seeds via CUDA rng state")
    def test_functionalized_rng_matches_eager_cpu(self):
        # Under functionalized RNG the dropout draw is seeded from the global generator,
        # so seeding torch.manual_seed identically before the artifact run and before eager
        # makes both draw the SAME dropout mask: the artifact output is numerically EQUAL
        # to eager (a stronger check than structure-only). This runs on CPU tensors, but
        # functionalize_rng_ops still seeds via CUDARngStateHelper.get_torch_state_as_tuple,
        # which raises unless CUDA is available, so the whole test is gated on TEST_CUDA
        # (mirroring test_functionalized_rng_supported). The CUDA functionalized path uses
        # different Philox offset bookkeeping than eager, so this numeric equivalence is
        # CPU-tensor-only (see test_functionalized_rng_supported for the device-generic
        # structural check).
        import torch._functorch.config as functorch_config

        x = torch.randn(64)
        with functorch_config.patch(functionalize_rng_ops=True):
            code, cache = _precompile_pair(
                lambda a: torch.nn.functional.dropout(a, 0.5, training=True), x
            )
            f_c = _load_pair(code, cache)
            torch.manual_seed(0)
            out = f_c(x)
        torch.manual_seed(0)
        ref = torch.nn.functional.dropout(x, 0.5, training=True)
        self.assertTrue((out == 0).any())  # dropout zeroed some elements
        self.assertEqual(out, ref)  # same mask under the same seed

    @parametrize("backend", ("inductor", "eager"))
    def test_param_shape_mismatch_rejected(self, backend):
        # The headline silent-wrong-result fix: the structural check (invariant 2) now
        # compares each runtime param's SHAPE against the baked example, not just its
        # name/count. A runtime model with the SAME param names but a different param
        # SHAPE (here Linear(4, K) for the traced Linear(4, M), K != M) is rejected with a
        # PrecompileError naming the offending param -- on BOTH backends, and on the
        # inductor backend's cached AND inlined load paths. Before the fix the eager
        # backend (no assert_size_stride backstop) silently returned a wrong-shaped tensor.
        m = torch.nn.Linear(4, 3).eval()  # M = 3
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t), m, x, backend=backend)
        bad = torch.nn.Linear(4, 7).eval()  # K = 7 != 3, same param names

        for label, f_c in _default_and_inlined_loaders(code, cache, backend):
            with self.subTest(path=label):
                with self.assertRaisesRegex(PrecompileError, "weight.*shape"):
                    f_c(bad, x)

    @parametrize("backend", ("inductor", "eager"))
    def test_param_dtype_mismatch_rejected(self, backend):
        # The dtype half of the structural shape/dtype check (invariant 2): a runtime
        # model with the SAME param names and shapes but a different param DTYPE (a
        # .half() copy of the traced float32 model) is rejected with a PrecompileError
        # naming the param, on both backends, AND -- on the inductor backend -- on the
        # cached (artifact) AND inlined (artifact-stripped) load paths. The inlined
        # inductor driver has its own _check_structure dtype branch, so cover it the
        # same way test_param_shape_mismatch_rejected covers the shape branch.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t), m, x, backend=backend)
        bad = torch.nn.Linear(4, 3).eval().half()  # same shape, different dtype

        for label, f_c in _default_and_inlined_loaders(code, cache, backend):
            with self.subTest(path=label):
                with self.assertRaisesRegex(PrecompileError, "weight.*dtype"):
                    f_c(bad, x)

    @parametrize("backend", ("inductor", "eager"))
    def test_buffer_shape_dtype_mismatch_rejected(self, backend):
        # The BUFFER half of the structural SHAPE/DTYPE check (invariant 2): the
        # structural loop iterates PARAM_NAMES then BUFFER_NAMES, but only the param
        # branch was exercised elsewhere. A runtime model whose PARAMS match exactly but
        # whose registered BUFFER (same name, same count) has a different SHAPE or DTYPE
        # must be rejected naming that buffer. Cover both backends, and -- on inductor --
        # the cached AND inlined driver copies (each has its own _check_structure).
        class WithBuf(torch.nn.Module):
            def __init__(self, size, dtype):
                super().__init__()
                self.lin = torch.nn.Linear(4, 3)
                # A plain buffer the graph READS, so it is lifted to a graph input and
                # survives to the structural check (a buffer never read might be elided).
                self.register_buffer("b", torch.randn(size).to(dtype))

            def forward(self, x):
                return self.lin(x) + self.b.sum()

        m = WithBuf(3, torch.float32).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t), m, x, backend=backend)
        self.assertIn("BUFFER_NAMES = ['b']", code)
        # Same buffer name and count, but a different SHAPE / DTYPE.
        bad_shape = WithBuf(5, torch.float32).eval()
        bad_dtype = WithBuf(3, torch.float64).eval()

        for label, f_c in _default_and_inlined_loaders(code, cache, backend):
            with self.subTest(path=label):
                with self.assertRaisesRegex(PrecompileError, r"'b'.*shape"):
                    f_c(bad_shape, x)
                with self.assertRaisesRegex(PrecompileError, r"'b'.*dtype"):
                    f_c(bad_dtype, x)

    def test_param_layout_specialization_rejected_inductor(self):
        # MAJOR2 (invariant 2 inductor caveat / invariant 6): the inductor backend bakes
        # each param/buffer's LAYOUT (memory format) too, since it emits assert_size_stride
        # on every weight the graph reads. A runtime model whose weight has the SAME
        # shape+dtype but a DIFFERENT memory format (a non-contiguous view) is rejected,
        # with the broadened relabel that names a model PARAMETER/BUFFER layout. The eager
        # backend is layout-flexible and ACCEPTS the same non-contiguous weight.
        m = torch.nn.Linear(8, 5).eval()
        x = torch.randn(4, 8)
        code, cache = _precompile_pair(lambda model, t: model(t), m, x)

        def with_noncontig_weight():
            run = torch.nn.Linear(8, 5).eval()
            run.load_state_dict(m.state_dict())
            # A non-contiguous view of the same data: same shape+dtype, different layout.
            nc = run.weight.data.t().contiguous().t()
            self.assertFalse(nc.is_contiguous())
            self.assertEqual(tuple(nc.shape), tuple(m.weight.shape))
            run.weight = torch.nn.Parameter(nc)
            return run

        def loaders():
            yield "cached", _load_pair(code, cache)
            yield "inlined", _load_pair(code, _strip_artifact(cache))

        for label, f_c in loaders():
            with self.subTest(path=label):
                with self.assertRaisesRegex(
                    PrecompileError, r"memory format.*PARAMETER/BUFFER.*layout"
                ):
                    f_c(with_noncontig_weight(), x)
        # The eager backend accepts the same non-contiguous weight (layout-flexible).
        ecode, ecache = _precompile_pair(
            lambda model, t: model(t), m, x, backend="eager"
        )
        run = with_noncontig_weight()
        self.assertEqual(_load_pair(ecode, ecache)(run, x), run(x))

    def test_unbacked_equality_shared_vs_independent_shape_id(self):
        # MAJOR1 (invariant 3, shared shape_id): two mark_unbacked dims that the graph requires
        # to be EQUAL behave differently depending on shape_id. (a) A SHARED shape_id binds
        # them to ONE symbol, so they are equal by construction AND a runtime size mismatch
        # is LOUDLY rejected. (b) Two INDEPENDENTLY marked dims (no shared shape_id)
        # combined elementwise bake a SILENT equal-size assumption: unlike eager, a runtime
        # mismatch is NOT loudly rejected -- NOT because the constraint is unrecoverable, but
        # because precompile does not harvest it: the capture ShapeEnv DOES record the
        # equality as a deferred runtime assert (Eq(u0, u1)), yet only the decorator's
        # min/max feed USER_INPUT_BOUNDS, so the driver never enforces the relational assert.
        # The artifact runs and returns the FIRST input's shape. This documents the "give
        # equal-must-be-equal dims a shared shape_id" limitation (and would flip to a loud
        # failure if that harvesting gap is later closed) rather than asserting silent-wrong
        # is correct.
        m = torch.nn.Linear(4, 4).eval()
        # (a) shared shape_id -> equality enforced.
        xs = torch.randn(8, 4)
        ys = torch.randn(8, 4)
        mark_unbacked(xs, 0, shape_id="b")
        mark_unbacked(ys, 0, shape_id="b")
        code_s, cache_s = _precompile_pair(lambda mm, a, b: mm(a) + b, m, xs, ys)
        f_s = _load_pair(code_s, cache_s)
        xt, yt = torch.randn(8, 4), torch.randn(8, 4)
        self.assertEqual(f_s(m, xt, yt), m(xt) + yt)  # matched sizes work
        with self.assertRaisesRegex(PrecompileError, "shape or memory format"):
            f_s(m, torch.randn(8, 4), torch.randn(16, 4))  # mismatch rejected
        # (b) independent marks -> the documented silent equal-size limitation. A matched
        # call works; a mismatched call does NOT raise and returns the first input's shape.
        xi = torch.randn(8, 4)
        yi = torch.randn(8, 4)
        mark_unbacked(xi, 0)
        mark_unbacked(yi, 0)
        code_i, cache_i = _precompile_pair(lambda mm, a, b: mm(a) + b, m, xi, yi)
        f_i = _load_pair(code_i, cache_i)
        xm, ym = torch.randn(10, 4), torch.randn(10, 4)
        self.assertEqual(f_i(m, xm, ym), m(xm) + ym)  # matched sizes work
        out = f_i(m, torch.randn(10, 4), torch.randn(12, 4))  # mismatch NOT rejected
        self.assertEqual(tuple(out.shape), (10, 4))  # broadcasts to the first input

    def test_grad_identity_preserved_across_precompile(self):
        # Capture snapshots and restores the example model's .grad by the SAME object (no
        # clone), so a caller holding a prior p.grad reference -- or optimizer state keyed
        # on grad identity -- is not invalidated. Warm up a backward to populate .grad,
        # snapshot the object identity, precompile a backward step on the same model, and
        # assert p.grad is still the SAME object afterward.
        torch.manual_seed(0)
        m = torch.nn.Linear(4, 3)
        x = torch.randn(5, 4)
        m(x).sum().backward()  # warmup populates .grad
        g = m.weight.grad
        self.assertIsNotNone(g)
        _precompile_pair(lambda mm, t: mm(t).sum().backward(), m, x)
        self.assertIs(m.weight.grad, g)  # same object, not a clone

    def test_precompile_error_public_binding(self):
        # PrecompileError is a single public type reachable two ways
        # (torch.compiler.PrecompileError and torch.compiler.precompile.PrecompileError),
        # is a real exception type, is advertised in torch.compiler.__all__, and a raised
        # instance is catchable via the public torch.compiler.PrecompileError alias.
        self.assertIs(
            torch.compiler.PrecompileError, torch.compiler.precompile.PrecompileError
        )
        self.assertIsInstance(torch.compiler.PrecompileError, type)
        self.assertIn("PrecompileError", torch.compiler.__all__)
        # A real PrecompileError (here the invariant-1 constant-tensor guard) is catchable
        # via the public torch.compiler.PrecompileError alias.
        captured = torch.randn(3)
        with self.assertRaisesRegex(torch.compiler.PrecompileError, "hard-coded"):
            _precompile_pair(lambda x: x + captured, torch.randn(3))

    def test_single_trust_warning_on_inlined_load(self):
        # On the inlined load path (an eager artifact has an empty cache, so there is
        # nothing to prime and load() just EXECs python_code) the untrusted-input / EXEC
        # warning must fire EXACTLY ONCE -- only _make_inlined_forward warns. Asserting
        # "exactly once" guards against the EXEC warning being duplicated on this load.
        m = torch.nn.Sequential(torch.nn.Linear(4, 3)).eval()
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t), m, x, backend="eager")
        with self.assertLogs("torch._precompile", level="WARNING") as cm:
            _load_pair(code, cache)
        exec_warnings = [line for line in cm.output if "EXEC" in line]
        self.assertEqual(
            len(exec_warnings), 1, f"expected one EXEC warning, got: {cm.output}"
        )
        self.assertTrue(any("untrusted" in line.lower() for line in cm.output))

    def test_tied_weights_single_input_single_grad(self):
        # Invariants 1/2/5: a weight tied across two layers is interned by identity to a
        # SINGLE graph input (PARAM_NAMES lists the first name once) and accumulates ONE
        # grad -- the sum of both uses -- matching an eager backward, not one grad per name.
        class Tied(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = torch.nn.Linear(4, 4, bias=False)
                self.l2 = torch.nn.Linear(4, 4, bias=False)
                self.l2.weight = self.l1.weight  # tie: same tensor, two names

            def forward(self, x):
                return self.l2(self.l1(x))

        m = Tied()
        t = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t).sum().backward(), m, t)
        self.assertIn("PARAM_NAMES = ['l1.weight']", code)  # tie collapsed to one

        ref = copy.deepcopy(m)  # deepcopy preserves the tie within the object graph
        ref(t).sum().backward()

        _load_pair(code, cache)(m, t)  # one call: tied grad
        self.assertEqual(m.l1.weight.grad, ref.l1.weight.grad)
        self.assertIs(m.l1.weight, m.l2.weight)  # still one tensor at runtime

    def test_multiple_module_args_all_lifted(self):
        # The multi=True naming branch: two DIFFERENT nn.Module args are BOTH lifted, their
        # positions recorded in MODULE_POSITIONS, and their params disambiguated as m0.* /
        # m1.* (per-module prefixes). Loaded artifact matches eager m2(m1(t)).
        torch.manual_seed(0)
        m1 = torch.nn.Linear(4, 4)
        m2 = torch.nn.Linear(4, 3)
        t = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda a, b, t: b(a(t)), m1, m2, t)
        self.assertIn("MODULE_POSITIONS = [0, 1]", code)
        self.assertIn("m0.weight", code)  # first module's params prefixed m0.*
        self.assertIn("m1.weight", code)  # second module's params prefixed m1.*
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m1, m2, t), m2(m1(t)))

    def test_frozen_param_keeps_none_grad(self):
        # Invariant 5 with a mix: only params that received a gradient are harvested
        # (recorded in GRAD_PARAM_INDICES), so a frozen (requires_grad=False) param keeps
        # .grad is None while a trainable param gets a grad matching an eager backward.
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.frozen = torch.nn.Linear(4, 4)
                self.trainable = torch.nn.Linear(4, 4)
                for p in self.frozen.parameters():
                    p.requires_grad_(False)

            def forward(self, x):
                return self.trainable(self.frozen(x))

        m = M()
        t = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda model, t: model(t).sum().backward(), m, t)

        ref = copy.deepcopy(m)
        ref(t).sum().backward()

        _load_pair(code, cache)(m, t)
        for p in m.frozen.parameters():
            self.assertIsNone(p.grad)  # frozen: never harvested
        for p in m.trainable.parameters():
            self.assertIsNotNone(p.grad)
        for (n, p), (_, rp) in zip(
            m.trainable.named_parameters(), ref.trainable.named_parameters()
        ):
            self.assertEqual(p.grad, rp.grad, n)

    def test_requires_grad_flip_is_noop(self):
        # Which params get a scattered grad is fixed at CAPTURE time from the example
        # model's requires_grad (invariant 5); flipping a runtime param's requires_grad
        # does NOT change what the artifact computes. Capture with params requiring grad,
        # set requires_grad=False on the runtime model, and assert the grad is STILL
        # scattered (and matches eager) -- locking the documented contract.
        torch.manual_seed(0)
        m = torch.nn.Linear(4, 3)  # params require grad at capture
        x = torch.randn(5, 4)
        code, cache = _precompile_pair(lambda mm, t: mm(t).sum().backward(), m, x)
        run = torch.nn.Linear(4, 3)
        run.load_state_dict(m.state_dict())
        for p in run.parameters():
            p.requires_grad_(False)  # flip OFF at runtime -- must be a no-op
        _load_pair(code, cache)(run, x)
        self.assertIsNotNone(run.weight.grad)  # still scattered despite the flip
        ref = torch.nn.Linear(4, 3)
        ref.load_state_dict(m.state_dict())
        ref(x).sum().backward()
        self.assertEqual(run.weight.grad, ref.weight.grad)

    def test_precompile_public_members_are_the_exported_types(self):
        # Pins the list the parametrized tests below iterate over: an emptied
        # export list would otherwise generate no cases and pass vacuously.
        exported = {
            "capture",
            "load",
            "Capture",
            "DynamoTracer",
            "MakeFxTracer",
            "no_compilation",
            "PrecompiledRunnable",
            "PrecompileSummary",
        }
        members = set(_PRECOMPILE_PUBLIC_MEMBERS)
        self.assertEqual(set(torch.compiler.precompile.__all__), exported)
        self.assertEqual(members, exported | {"PrecompileError"})
        self.assertIn("precompile", torch.compiler.__all__)

    def test_torch_precompile_is_torch_compiler_precompile(self):
        # One module under two names, not a copy. It is a namespace like
        # torch.compiler, so it stays out of torch.__all__.
        self.assertIs(torch.precompile, torch.compiler.precompile)
        self.assertNotIn("precompile", torch.__all__)
        # "import torch.precompile" and "from torch.precompile import ..." go
        # through sys.modules, which the attribute alone does not fill.
        imported = importlib.import_module("torch.precompile")
        self.assertIs(imported, torch.compiler.precompile)

    def test_torch_precompile_stub_matches_the_module(self):
        # Type checkers resolve "import torch.precompile" through this stub,
        # because no precompile.py exists; it has to keep up with the module.
        stub = pathlib.Path(torch.__file__).with_name("precompile.pyi")
        if IS_FBCODE and not stub.exists():
            self.skipTest("this build does not package type stubs")
        # Only re-exports and __all__: the stub declares nothing of its own.
        *imports, exported = ast.parse(stub.read_text()).body
        self.assertEqual({type(node) for node in imports}, {ast.ImportFrom})
        # PrecompileError comes from torch.compiler, which exports it by name.
        public = torch.compiler.precompile.__all__
        expected = {(name, name, "torch.compiler.precompile") for name in public}
        expected.add(("PrecompileError", "PrecompileError", "torch.compiler"))
        found = {(a.name, a.asname, n.module) for n in imports for a in n.names}
        self.assertEqual(found, expected)
        # PrecompileError stays out of __all__, as it does at runtime.
        self.assertEqual(ast.unparse(exported), f"__all__ = {public!r}")

    @parametrize("name", _PRECOMPILE_PUBLIC_MEMBERS)
    def test_precompile_public_members_resolve(self, name):
        # The re-homing to torch.compiler.precompile must leave every annotation
        # resolvable (get_type_hints looks names up through __module__) and resolved.
        member = getattr(torch.compiler.precompile, name)
        hints = typing.get_type_hints(member)
        self.assertEqual(set(hints), set(inspect.get_annotations(member)))
        for hint in hints.values():
            self.assertNotIsInstance(hint, str)

    def test_precompile_module_identity(self):
        # torch.compiler.precompile is a submodule: re-importing it resolves to the
        # SAME module object, and its name is the stable public path.
        p = torch.compiler.precompile
        self.assertIs(importlib.import_module("torch.compiler.precompile"), p)
        self.assertIs(sys.modules["torch.compiler.precompile"], p)
        self.assertEqual(p.__name__, "torch.compiler.precompile")

    @parametrize("name", _PRECOMPILE_PUBLIC_MEMBERS)
    def test_precompile_member_module_and_qualname_resolve_to_it(self, name):
        # Each member's __module__/__qualname__ walk back to the object itself,
        # so pickle and test_public_bindings resolve it at the public path. The
        # re-homing costs inspect.getsource, which reads the file of
        # sys.modules[cls.__module__] and finds no class there; torch.onnx makes
        # the same trade for its public types.
        member = getattr(torch.compiler.precompile, name)
        target = sys.modules[member.__module__]
        for part in member.__qualname__.split("."):
            target = getattr(target, part)
        self.assertIs(target, getattr(member, "__func__", member))

    @parametrize("shape", ["no_tensor", "no_ops", "closure"])
    def test_trivial_continuation_is_served_as_plain_python(self, shape):
        # Dynamo compiles nothing of the continuation after a trailing
        # .backward(): it skips it when no tensor reaches it ("no_tensor") and
        # traces no ops when one does ("no_ops"), so it runs as plain Python
        # during capture. Its record says so, a standalone artifact counts it as
        # covered, and the driver rebuilds it as the plain function it was, over
        # the frame ahead's cells when it has free variables ("closure").
        from unittest import mock

        from torch._dynamo.package import CompilePackage
        from torch._dynamo.precompile_context import EagerCacheArtifact
        from torch._dynamo.precompile_package import default_guard_filter_fn
        from torch._precompile import _b64, _multigraph_frames, _unreachable_frames

        def no_tensor(model, x):
            (model(x) * _MULTIGRAPH_SCALE).sum().backward()

        def no_ops(model, x):
            loss = (model(x) * _MULTIGRAPH_SCALE).sum()
            loss.backward()
            return loss

        steps = {"no_tensor": no_tensor, "no_ops": no_ops, "closure": _closure_step}
        step = steps[shape]
        model = torch.nn.Linear(4, 4)
        x = torch.randn(3, 4)
        package = CompilePackage(step)
        compiled = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(step)
        compiled(model, x)
        expected = torch.nn.Linear(4, 4)
        expected.load_state_dict(model.state_dict())
        expected_out = step(expected, x)
        frames = _multigraph_frames(package.cache_entry())
        # The closure's lambda is recorded too, unreachable and harmless.
        self.assertEqual([f["trivial"] for f in frames[:2]], [False, True])
        self.assertTrue(all(f["trivial"] for f in frames[1:]))
        self.assertEqual([len(f["variants"]) for f in frames[:2]], [1, 0])
        self.assertEqual(_unreachable_frames(frames), [])
        backends = {
            backend_id: EagerCacheArtifact(key=backend_id, content=backend)
            for backend_id, backend in package.cached_backends.items()
        }
        # Dynamo records a callback the continuation calls while it runs eager,
        # trivial and with no resume names. Defined in the capturing script, its
        # record names __main__; nothing names it, so that module is never
        # imported and the load does not refuse. Captured before the scrub, so
        # the scrub also removes the globals this capture mints.
        cb_package = CompilePackage(_callback_step)
        torch._dynamo.optimize(
            backend="eager", package=cb_package, guard_filter_fn=default_guard_filter_fn
        )(_callback_step)(torch.nn.Linear(4, 4), x, _identity)
        *_, recorded = _multigraph_frames(cb_package.cache_entry())
        self.assertEqual((recorded["trivial"], recorded["resume_names"]), (True, []))
        callback = {**recorded, "python_module": "__main__"}
        torch._dynamo.reset()
        self._scrub_minted(step.__globals__)
        binding = {"defaults": None, "kwdefaults": None}
        build = self._multigraph_driver(frames, backends, binding)
        with mock.patch.dict(build.__globals__, {"_FRAMES": _b64([*frames, callback])}):
            forward = build()
        served = torch.nn.Linear(4, 4)
        served.load_state_dict(model.state_dict())
        self.assertEqual(forward(served, x), expected_out)
        self.assertEqual(served.weight.grad, expected.weight.grad)
        self.assertEqual(served.bias.grad, expected.bias.grad)

    def test_multigraph_artifact_round_trips_a_hand_built_package(self):
        # The renderer turns a package Dynamo filled into the (python_code, cache)
        # pair load reads: readable metadata beside the opaque blobs, the tracer
        # tag pairing the two halves, and a driver that serves the captured
        # variants and refuses the rest.
        from unittest import mock

        from torch._dynamo.package import CompilePackage
        from torch._dynamo.precompile_context import EagerCacheArtifact
        from torch._dynamo.precompile_package import default_guard_filter_fn
        from torch._precompile import _parse_artifact_metadata, _runnable_from_pair
        from torch.compiler.precompile import PrecompileSummary

        def step(model, x, *, scale=2.0):
            y = model(x) * scale * _MULTIGRAPH_SCALE
            torch._dynamo.graph_break()
            return y + y.shape[0]

        model = torch.nn.Linear(4, 4)
        x2, x3 = torch.randn(2, 4), torch.randn(3, 4)
        package = CompilePackage(step)
        compiled = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(step)
        expected2, expected3 = compiled(model, x2), compiled(model, x3)
        entry = package.cache_entry()
        backends = {
            backend_id: EagerCacheArtifact(key=backend_id, content=backend)
            for backend_id, backend in package.cached_backends.items()
        }
        summary = PrecompileSummary(
            frames=len(entry.codes),
            resume_functions=1,
            guarded_codes=sum(len(c.guarded_codes) for c in entry.codes),
            backend_graphs=len(backends),
            dropped_guards=(("MODULE_MATCH", "model"),),
            policy_dropped_guards=(("ID_MATCH", "act"),),
            dropped_guard_code=(("ID_MATCH", "act", "___check_obj_id(act, 1)"),),
        )
        # The records name this module, which is __main__ under a script run and
        # the driver refuses that; serve them from an importable alias of it.
        module = "precompile_test_captured_module"
        alias = mock.patch.dict(sys.modules, {module: sys.modules[__name__]})
        self.addCleanup(alias.stop)
        alias.start()
        for code in entry.codes:
            code.python_module = module
        python_code, cache = _build_multigraph_artifact(
            entry, backends, summary, "eager", step
        )
        meta = _parse_artifact_metadata(python_code)
        self.assertEqual(meta["TRACER"], "dynamo")
        self.assertEqual(meta["SERVING_MODE"], "standalone")
        self.assertEqual(meta["BACKEND"], "eager")
        self.assertEqual(meta["FN_NAME"], step.__qualname__)
        self.assertEqual(
            [name for name, _ in meta["FRAMES"]],
            [c.python_code.co_name for c in entry.codes],
        )
        self.assertEqual(meta["DROPPED_GUARDS"], [["MODULE_MATCH", "model"]])
        # Every slot DROPPED_GUARD_CODE names is listed above it, policy drops too.
        self.assertEqual(meta["POLICY_DROPPED_GUARDS"], [["ID_MATCH", "act"]])
        named = meta["DROPPED_GUARDS"] + meta["POLICY_DROPPED_GUARDS"]
        self.assertTrue(all(g[:2] in named for g in meta["DROPPED_GUARD_CODE"]))
        blob = torch.load(io.BytesIO(cache), weights_only=True)
        self.assertEqual(blob["tracer"], "dynamo")
        self.assertIsNone(blob["artifact"])
        torch._dynamo.reset()
        self._scrub_minted(step.__globals__)
        f = _runnable_from_pair(python_code, cache, _trusted=True)
        self.assertFalse(f.installed)
        self.assertEqual(f(model, x2), expected2)
        self.assertEqual(f(model, x3), expected3)
        with self.assertRaisesRegex(PrecompileError, "no captured variant"):
            f(model, x2.double())
        # The two halves pair on the tracer tag: a make_fx cache is refused.
        _, fx_cache = _precompile_pair(_files_fn, _FilesModel(), x2, backend="eager")
        with self.assertRaisesRegex(PrecompileError, "tracer"):
            _runnable_from_pair(python_code, fx_cache)
        # Defaults ride in the artifact, so one that does not pickle is refused.
        with mock.patch.object(step, "__kwdefaults__", {"scale": lambda: 2.0}):
            with self.assertRaisesRegex(PrecompileError, "defaults must be picklable"):
                _build_multigraph_artifact(entry, backends, summary, "eager", step)
        # A bypassed entry reaches no continuation; it is refused as bypassed,
        # not as a capture whose continuation is unreachable.
        entry.codes[0].bypassed, entry.codes[0].guarded_codes = True, []
        with self.assertRaisesRegex(PrecompileError, "entry frame was BYPASSED"):
            _build_multigraph_artifact(entry, backends, summary, "eager", step)

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_multigraph_artifact_installs_a_frame_the_entry_cannot_reach(self):
        # A graph break inside a child module's forward compiles that forward as
        # its own frame, entered by an ordinary call the standalone dispatcher
        # cannot intercept, so the capture is served by installing instead.
        from torch._dynamo.package import CompilePackage
        from torch._dynamo.precompile_package import default_guard_filter_fn
        from torch.compiler.precompile import PrecompileSummary

        def step(child, x):
            return child(x * 2) + 1

        package = CompilePackage(step)
        torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(step)(_GraphBreakingChild(), torch.randn(3))
        entry = package.cache_entry()
        summary = PrecompileSummary(
            frames=len(entry.codes),
            resume_functions=1,
            guarded_codes=0,
            backend_graphs=0,
        )
        python_code, _ = _build_multigraph_artifact(entry, {}, summary, "eager", step)
        self.assertIn('SERVING_MODE = "installed"', python_code)
        self.assertIn("UNREACHABLE_WITHOUT_INSTALL = [", python_code)
        self.assertIn("forward = _build_installed_forward()", python_code)
        self.assertNotIn("_FRAMES = ", python_code)

    @skipIfCppFakeTensor("no nested tensor support")
    def test_nested_input_refused(self):
        # A nested example input is refused up front with a named PrecompileError rather
        # than the raw internal error one produces further down (a static capture has no
        # ShapeEnv to mint the jagged ragged dim's symbolic nested int, and nothing below
        # the trace has a nested representation on either path). The refusal runs
        # ahead of the recorded-shape reads, so the strided layout (whose .shape read
        # raises inside NestedTensorImpl) takes the same path. It is capture-WIDE, so the
        # unbacked path -- whose ShapeEnv could fakeify a jagged input, but which has no
        # nested representation downstream either -- gets the same refusal, and its
        # message claims a restriction rather than that the tensor is unfakeifiable.
        model = torch.nn.Linear(3, 3)
        parts = [torch.randn(2, 3), torch.randn(4, 3)]
        for layout in (torch.jagged, torch.strided):
            nt = torch.nested.nested_tensor(parts, layout=layout)
            with (
                self.subTest(layout=layout),
                self.assertRaisesRegex(
                    PrecompileError, "user input 0 is a nested tensor"
                ),
            ):
                _precompile_pair(lambda m, t: m(t), model, nt, backend="eager")
        # Unbacked capture is inductor-only, so this case takes the default backend; the
        # marked input is the dense one, the nested one is refused before any tracing.
        x = torch.randn(4, 3)
        mark_unbacked(x, 0)
        nt = torch.nested.nested_tensor(parts, layout=torch.jagged)
        with self.assertRaisesRegex(PrecompileError, "user input 1 is a nested tensor"):
            _precompile_pair(lambda m, t, u: m(t), model, x, nt)

        # A nested BUFFER is refused by name too, which is what pins the refusal ahead of
        # the recorded param/buffer shape reads: those read t.shape, so a STRIDED nested
        # buffer would otherwise escape as the raw NestedTensorImpl error.
        class HasNestedBuffer(torch.nn.Module):
            def __init__(self, nt):
                super().__init__()
                self.lin = torch.nn.Linear(3, 3)
                self.register_buffer("nt", nt)

            def forward(self, t):
                return self.lin(t)

        for layout in (torch.jagged, torch.strided):
            mod = HasNestedBuffer(torch.nested.nested_tensor(parts, layout=layout))
            with (
                self.subTest(buffer_layout=layout),
                self.assertRaisesRegex(PrecompileError, "buffer nt is a nested tensor"),
            ):
                _precompile_pair(
                    lambda m, t: m(t), mod, torch.randn(2, 3), backend="eager"
                )

        # ... and a nested PARAMETER of either layout, the other half of input_labels'
        # model side: param_shapes reads t.shape just as buffer_shapes does, so the
        # strided one is the case that escaped before the refusal moved ahead of it.
        class HasNestedParam(torch.nn.Module):
            def __init__(self, nt):
                super().__init__()
                self.p = torch.nn.Parameter(nt)

            def forward(self, t):
                return t

        for layout in (torch.jagged, torch.strided):
            mod = HasNestedParam(torch.nested.nested_tensor(parts, layout=layout))
            with (
                self.subTest(param_layout=layout),
                self.assertRaisesRegex(
                    PrecompileError, "parameter p is a nested tensor"
                ),
            ):
                _precompile_pair(
                    lambda m, t: m(t), mod, torch.randn(2, 3), backend="eager"
                )

    def test_capture_inside_another_trace_refused(self):
        # An ambient fake mode outranks the one the UNBACKED path builds, and no foreign mode
        # passes allow_fallback_kernels=False, so a meta-less op would be run for real again;
        # one built under DEFAULT config (as here, and as an AOTAutograd / inductor trace
        # builds its own) also lacks the unsafe-data-ptr-access snapshot, so a .data_ptr()
        # read bakes 0 instead of raising. So an unbacked capture refuses up front, on a fn
        # that captures cleanly on its own, rather than tracing under a foreign contract.
        model = torch.nn.Linear(4, 4)
        x = torch.randn(3, 4)
        marked = torch.randn(3, 4)
        mark_unbacked(marked, 0)
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        with torch._guards.tracing(torch._guards.TracingContext(fake_mode)):
            with self.assertRaisesRegex(
                PrecompileError, "unbacked capture cannot run inside another trace"
            ):
                _precompile_pair(lambda m, t: m(t), model, marked)
            # The STATIC path traces on the real example tensors (make_fx's "real" mode
            # resolves no fake mode at all), so it has no mode of its own to lose to the
            # ambient one and is NOT refused.
            _precompile_pair(lambda m, t: m(t), model, x, backend="eager")
        # detect_fake_mode also ranks the dispatch-mode stack, so an enclosing
        # `with FakeTensorMode()` -- no TracingContext at all -- gets the same named refusal
        # rather than the mode-mismatch AssertionError inside detect_fake_mode.
        with FakeTensorMode():
            with self.assertRaisesRegex(
                PrecompileError, "unbacked capture cannot run inside another trace"
            ):
                _precompile_pair(lambda m, t: m(t), model, marked)
        _precompile_pair(lambda m, t: m(t), model, marked)

    def test_unbacked_capture_refuses_a_data_ptr_read(self):
        # The unbacked mode is built inside the
        # fake_tensor_allow_unsafe_data_ptr_access patch, so a .data_ptr() read in fn is
        # refused instead of returning a meaningless value. The refusal comes out of the
        # trace RAW here; the commit above relabels it as a PrecompileError.
        m = torch.nn.Linear(4, 3).eval()
        x = torch.randn(8, 4)
        mark_unbacked(x, 0)

        def reads_pointer(mm, t):
            t.data_ptr()
            return mm(t)

        with self.assertRaisesRegex(RuntimeError, "Cannot access data pointer") as cm:
            _precompile_pair(reads_pointer, m, x)
        self.assertNotIsInstance(cm.exception, PrecompileError)

    def test_unbacked_capture_refuses_a_meta_less_op_in_an_allowlisted_namespace(self):
        # The other unbacked-mode hardening: allow_fallback_kernels=False. An op with no
        # meta/fake kernel in an ALLOWLISTED namespace (aten, prims, quantized, ...) would
        # otherwise have FakeTensorMode's unsafe fallback run its real kernel on
        # zero-filled substitutes and bake whatever shape that produced. The op is called
        # on the UNMARKED input on purpose: the fallback declines symbolic-sized arguments
        # by itself, so only a static one exercises the flag. Raw out of the trace here too.
        from torch._subclasses.fake_tensor import UnsupportedOperatorException
        from torch.library import _scoped_library

        m = torch.nn.Linear(4, 3).eval()
        x, y = torch.randn(8, 4), torch.randn(2, 3)
        mark_unbacked(x, 0)
        with _scoped_library("quantized", "FRAGMENT") as qlib:
            qlib.define("mlprecompile_unbacked_no_meta(Tensor x) -> Tensor")
            qlib.impl("mlprecompile_unbacked_no_meta", lambda t: t * 2, "CPU")
            op = torch.ops.quantized.mlprecompile_unbacked_no_meta
            exc = expectedIfCppFakeTensor(RuntimeError, UnsupportedOperatorException)
            with self.assertRaisesRegex(exc, "mlprecompile_unbacked_no_meta"):
                _precompile_pair(lambda mm, t, u: mm(t) + op(u).sum(), m, x, y)


class _FilesModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, x):
        return torch.relu(self.lin(x))


def _files_fn(model, x):
    return model(x)


@skipIfTorchDynamo("precompile's make_fx capture is incompatible with dynamo wrapping")
@instantiate_parametrized_tests
class TestPrecompileCaptureFiles(TestCase):
    """The on-disk artifact pair writer, through its failure shapes."""

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.artifact = os.path.join(self.dir, "m.py")
        self.cache = os.path.join(self.dir, "m.cache")
        self.model = _FilesModel()
        self.x = torch.randn(2, 4)

    def _leftovers(self):
        return sorted(n for n in os.listdir(self.dir) if n not in ("m.py", "m.cache"))

    def _read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def _rewrite_raises(self, exc_type, regex, backend="inductor"):
        # Rewrite the same paths from a freshly rendered pair, expecting the write to fail
        # with the patched-in exception.
        python_code, cache = _precompile_pair(
            _files_fn, self.model, self.x, backend=backend
        )
        with self.assertRaisesRegex(exc_type, regex):
            _write_artifact(self.artifact, self.cache, python_code, cache)

    def _write_pair(self):
        # The "previous artifact" the recovery tests want on disk, with both halves' bytes.
        python_code, cache = _precompile_pair(
            _files_fn, self.model, self.x, backend="eager"
        )
        _write_artifact(self.artifact, self.cache, python_code, cache)
        return self._read(self.artifact), self._read(self.cache)

    def _assert_serves(self):
        # Both halves of what a writer test wants: no scratch file or backup left behind,
        # and the named pair reading back and serving.
        self.assertEqual(self._leftovers(), [])
        python_code, cache = torch._precompile._read_artifact(self.artifact, self.cache)
        f = _load_pair(python_code, cache)
        self.assertEqual(f(self.model, self.x), self.model(self.x))

    def _assert_kept_backup(self, before, logs):
        # The previous source survived as the only leftover, a .bak the warning names.
        leftovers = self._leftovers()
        self.assertEqual(len(leftovers), 1, leftovers)
        self.assertTrue(leftovers[0].endswith(".bak"), leftovers)
        self.assertEqual(self._read(os.path.join(self.dir, leftovers[0])), before)
        # The warning names that file and the one rename that recovers from either shape.
        joined = "\n".join(logs.output)
        self.assertIn(leftovers[0], joined)
        self.assertIn("moved back over the first path", joined)

    def _replacing(self, *names, exc, after=False, once=True, by_src=False):
        """Patch os.replace so a rename INTO one of ``names`` (or OUT of one, with
        ``by_src``) raises ``exc``: before performing it, or (``after``) once it has,
        which is where a KeyboardInterrupt lands. ``once`` fails only the first one."""
        real, fired = os.replace, []

        def replace(src, dst):
            if (src if by_src else dst) not in names or (once and fired):
                return real(src, dst)
            fired.append(dst)
            if after:
                real(src, dst)
            raise exc

        return mock.patch("os.replace", replace)

    def test_a_failed_cache_rename_restores_the_previous_pair(self):
        # The first rename landed, so the undo renames the backup back over the new source,
        # which consumes the .bak and leaves the trailing unlink a no-op. The other shape, a
        # failing FIRST rename with the artifact still the hard-linked previous source, is
        # the read-only-first-rename test below.
        before = self._write_pair()
        with self._replacing(self.cache, exc=OSError("disk full")):
            self._rewrite_raises(OSError, "disk full")
        self.assertEqual((self._read(self.artifact), self._read(self.cache)), before)
        self._assert_serves()

    @parametrize("half", ("artifact", "cache"))
    def test_a_failed_rename_on_a_first_write_leaves_nothing_named(self, half):
        # No previous pair to restore, so the undo takes the new artifact back out from under
        # its name: a first write cannot leave a named source with no cache beside it.
        no_space = OSError(errno.ENOSPC, "no space left")
        with self._replacing(getattr(self, half), exc=no_space):
            with self.assertNoLogs("torch._precompile", level="WARNING"):
                self._rewrite_raises(OSError, "no space left", backend="eager")
        self.assertEqual(os.listdir(self.dir), [])

    def test_double_failure_without_hard_links_keeps_the_previous_source(self):
        # No hard links, so the previous source was MOVED to the backup; the rename into place
        # then fails AND so does the undo, so the backup holds its only copy.
        before = self._write_pair()[0]
        with mock.patch("os.link", side_effect=OSError(errno.EXDEV, "no hard links")):
            with self._replacing(self.artifact, exc=OSError("disk full"), once=False):
                with self.assertLogs("torch._precompile", level="WARNING") as logs:
                    self._rewrite_raises(OSError, "disk full")
        self.assertFalse(os.path.exists(self.artifact))
        self._assert_kept_backup(before, logs)

    def test_a_zero_inode_double_failure_keeps_the_previous_source(self):
        # st_ino is a file identifier only when NON-zero, and it is 0 on a FAT/exFAT mount, a
        # CIFS mount with noserverino, or Windows without FILE_ID_INFO -- the filesystems the
        # move-aside fallback exists for. Every name here is in one directory, so st_dev alone
        # called the old cache the new one: the undo read that as a completed write, restored
        # nothing, reported nothing, and unlinked the .bak holding the previous source's only
        # copy. The shape: no hard links, so the source is moved aside, the artifact rename
        # lands, the CACHE rename fails, and the restore rename fails too.
        before = self._write_pair()[0]
        real_stat, real_replace, installs = os.stat, os.replace, []

        def no_ino(path, **kwargs):
            st = real_stat(path, **kwargs)
            return os.stat_result((st.st_mode, 0) + tuple(st)[2:])

        def replace(src, dst):
            if dst == self.cache or (dst == self.artifact and installs):
                raise OSError("disk full")
            if dst == self.artifact:
                installs.append(dst)
            return real_replace(src, dst)

        no_links = OSError(errno.EXDEV, "no hard links")
        with mock.patch("os.stat", no_ino), mock.patch("os.link", side_effect=no_links):
            with mock.patch("os.replace", replace):
                with self.assertLogs("torch._precompile", level="WARNING") as logs:
                    with self.assertRaisesRegex(OSError, "disk full"):
                        _write_artifact(self.artifact, self.cache, "new", b"new-cache")
        # The first rename did land, so the new source is under the name and the previous one
        # is recoverable only from the .bak the report names.
        self.assertEqual(self._read(self.artifact), b"new")
        self._assert_kept_backup(before, logs)

    def test_an_eperm_moves_aside_a_source_the_caller_owns(self):
        # EPERM is the errno the fallback sees most in practice (fs.protected_hardlinks), so
        # an owned source on a filesystem without hard links rewrites like any other.
        self._write_pair()
        with mock.patch("os.link", side_effect=OSError(errno.EPERM, "not permitted")):
            self._write_pair()
        self._assert_serves()

    def test_an_eperm_on_a_source_the_caller_does_not_own_propagates(self):
        # The same errno is what fs.protected_hardlinks=1 (a Linux default) raises for a
        # source the caller does not own, and chattr +i for one it cannot write, on a
        # filesystem that DOES have hard links: moving that file aside would take it out from
        # under its name. st_uid is never -1, so this euid owns nothing (create=True because
        # Windows has no geteuid, where the ownership test does not run).
        before = self._write_pair()
        with mock.patch("os.link", side_effect=OSError(errno.EPERM, "not permitted")):
            with mock.patch.object(os, "geteuid", return_value=-1, create=True):
                with self.assertRaisesRegex(OSError, "not permitted"):
                    _write_artifact(self.artifact, self.cache, "new", b"new-cache")
        self.assertEqual((self._read(self.artifact), self._read(self.cache)), before)
        self.assertEqual(self._leftovers(), [])

    def test_a_link_error_outside_the_set_propagates(self):
        # An os.link failure that is not about hard-link support says nothing about a move
        # being safe, so it propagates with the previous pair untouched.
        before = self._write_pair()
        with mock.patch("os.link", side_effect=OSError(errno.EIO, "io error")):
            with self.assertRaisesRegex(OSError, "io error"):
                _write_artifact(self.artifact, self.cache, "new", b"new-cache")
        self.assertEqual((self._read(self.artifact), self._read(self.cache)), before)
        self._assert_serves()

    def test_a_read_only_first_rename_leaves_the_previous_pair_intact(self):
        # A read-only remount: the artifact rename fails, and so would the undo. The backup is
        # a hard LINK, so the name still IS the previous source: nothing to undo, no report.
        before = self._write_pair()
        read_only = OSError(errno.EROFS, "read-only file system")
        with self._replacing(self.artifact, self.cache, exc=read_only, once=False):
            with self.assertNoLogs("torch._precompile", level="WARNING"):
                self._rewrite_raises(OSError, "read-only file system")
        self.assertEqual((self._read(self.artifact), self._read(self.cache)), before)
        self._assert_serves()

    def test_a_first_write_that_cannot_be_undone_warns_about_the_orphan(self):
        # A FIRST write whose cache rename failed and whose undo then failed leaves a named
        # artifact with no matching cache beside it, the state the report exists to announce.
        real_unlink = os.unlink
        no_space = OSError(errno.ENOSPC, "no space left")

        def unlink(path):
            if path == self.artifact:
                raise OSError(errno.EPERM, "cannot unlink")
            return real_unlink(path)

        with self._replacing(self.cache, exc=no_space), mock.patch("os.unlink", unlink):
            with self.assertLogs("torch._precompile", level="WARNING") as logs:
                self._rewrite_raises(OSError, "no space left", backend="eager")
        self.assertTrue(os.path.exists(self.artifact))
        self.assertFalse(os.path.exists(self.cache))
        self.assertTrue(
            any("no cache beside it matches" in m for m in logs.output), logs.output
        )
        self.assertEqual(self._leftovers(), [])

    def test_an_interrupted_undo_keeps_the_previous_source(self):
        # The undo can be cut short by a KeyboardInterrupt rather than an OSError, and the
        # rename is then just as undone; without hard links the backup is the only source.
        before = self._write_pair()[0]
        real_replace = os.replace
        installs = []

        def replace(src, dst):
            if dst != self.artifact:
                return real_replace(src, dst)
            installs.append(src)
            if len(installs) == 1:
                raise OSError("disk full")
            raise KeyboardInterrupt("interrupted during the undo")

        with mock.patch("os.link", side_effect=OSError(errno.EXDEV, "no hard links")):
            with mock.patch("os.replace", replace):
                with self.assertLogs("torch._precompile", level="WARNING") as logs:
                    self._rewrite_raises(KeyboardInterrupt, "interrupted")
        self.assertFalse(os.path.exists(self.artifact))
        self._assert_kept_backup(before, logs)

    def test_an_interrupt_after_the_move_aside_restores_the_name(self):
        # Taking the backup has that window too: without hard links the previous source is
        # MOVED aside, so an interrupt after os.replace returned leaves the artifact NAME
        # gone -- a flag set after that call left the caller's path empty, silently.
        before = self._write_pair()
        cut = KeyboardInterrupt("interrupted after the move aside")
        with mock.patch("os.link", side_effect=OSError(errno.EXDEV, "no hard links")):
            with self._replacing(self.artifact, exc=cut, after=True, by_src=True):
                with self.assertNoLogs("torch._precompile", level="WARNING"):
                    self._rewrite_raises(KeyboardInterrupt, "interrupted")
        self.assertEqual((self._read(self.artifact), self._read(self.cache)), before)
        self.assertEqual(self._leftovers(), [])

    def test_an_interrupt_after_the_hard_link_drops_the_backup(self):
        # The same window on the hard-link path: the .bak is already a link to the previous
        # source, and a flag that read "no backup" skipped the cleanup and left it pinning
        # that inode forever. The named pair is untouched, so it just goes.
        before = self._write_pair()
        real_link = os.link

        def link(src, dst):
            real_link(src, dst)
            raise KeyboardInterrupt("interrupted after the hard link")

        with mock.patch("os.link", link):
            with self.assertNoLogs("torch._precompile", level="WARNING"):
                self._rewrite_raises(KeyboardInterrupt, "interrupted")
        self.assertEqual((self._read(self.artifact), self._read(self.cache)), before)
        self.assertEqual(self._leftovers(), [])

    def test_an_interrupt_after_the_first_rename_restores_the_previous_source(self):
        # A KeyboardInterrupt is raised at the bytecode after os.replace RETURNED, so the
        # first rename can have landed with a flag that records it still unset. Reading that
        # flag called this a write that never started and unlinked the backup -- with hard
        # links, the previous source's last link.
        before = self._write_pair()
        before_ino = os.stat(self.artifact).st_ino
        cut = KeyboardInterrupt("interrupted after the first rename")
        with self._replacing(self.artifact, exc=cut, after=True):
            with self.assertNoLogs("torch._precompile", level="WARNING"):
                self._rewrite_raises(KeyboardInterrupt, "interrupted")
        self.assertEqual((self._read(self.artifact), self._read(self.cache)), before)
        self.assertEqual(os.stat(self.artifact).st_ino, before_ino)
        self._assert_serves()

    def test_an_interrupt_after_the_second_rename_keeps_the_new_pair(self):
        # The same window one rename later: both halves are already under their names, so the
        # write SUCCEEDED and there is nothing to undo -- undoing anyway puts the previous
        # source back beside the new cache, an unloadable pair.
        before = self._write_pair()
        cut = KeyboardInterrupt("interrupted after the second rename")
        with self._replacing(self.cache, exc=cut, after=True):
            with self.assertNoLogs("torch._precompile", level="WARNING"):
                self._rewrite_raises(KeyboardInterrupt, "interrupted")
        self.assertNotEqual((self._read(self.artifact), self._read(self.cache)), before)
        self._assert_serves()

    def test_a_zero_inode_cache_half_in_that_window_keeps_the_new_pair(self):
        # Blindness is a property of each NAME's filesystem, and the two are independent
        # arguments: here the artifact has inodes and the cache does not. Reading one flag
        # off the artifact half left the cache half with neither read -- no inode match,
        # and no temp fallback either -- so the same window called a finished write
        # incomplete and restored the previous source beside the new cache, a pair ``load``
        # refuses on the sha256 with the previous cache already overwritten.
        before = self._write_pair()
        real_stat = os.stat

        def no_cache_ino(path, **kwargs):
            st = real_stat(path, **kwargs)
            if not str(path).startswith(self.cache):
                return st
            return os.stat_result((st.st_mode, 0) + tuple(st)[2:])

        cut = KeyboardInterrupt("interrupted after the second rename")
        with mock.patch("os.stat", no_cache_ino):
            with self._replacing(self.cache, exc=cut, after=True):
                with self.assertNoLogs("torch._precompile", level="WARNING"):
                    self._rewrite_raises(KeyboardInterrupt, "interrupted")
        self.assertNotEqual((self._read(self.artifact), self._read(self.cache)), before)
        self._assert_serves()

    def test_an_interrupt_among_the_probes_keeps_the_previous_source(self):
        # The undo's own reads have that window: an interrupt between the backup read (the
        # True below) and the flag saying the reads RAN dropped the previous source's .bak.
        before = self._write_pair()[0]
        cut = mock.patch("os.path.lexists", side_effect=[True, KeyboardInterrupt()])
        with self._replacing(self.cache, exc=OSError(errno.ENOSPC, "no space")), cut:
            with self.assertNoLogs("torch._precompile", level="WARNING"):
                with self.assertRaises(KeyboardInterrupt):
                    _write_artifact(self.artifact, self.cache, "new", b"new-cache")
        kept = [self._read(os.path.join(self.dir, n)) for n in self._leftovers()]
        self.assertEqual(kept, [before])

    def test_an_interrupt_after_the_undos_rename_reports_nothing(self):
        # The undo's OWN os.replace has that window too: the previous source is back under
        # its name and the .bak it came from is consumed, while the flag that records the
        # undo still reads False. Reporting off that flag named a gone .bak.
        before = self._write_pair()
        before_ino = os.stat(self.artifact).st_ino
        real_replace = os.replace
        installs = []

        def replace(src, dst):
            if dst == self.cache:
                raise OSError(errno.ENOSPC, "no space left")
            real_replace(src, dst)
            if installs:
                raise KeyboardInterrupt("interrupted after the undo's rename")
            installs.append(dst)

        with mock.patch("os.replace", replace):
            with self.assertNoLogs("torch._precompile", level="WARNING"):
                self._rewrite_raises(KeyboardInterrupt, "interrupted")
        self.assertEqual((self._read(self.artifact), self._read(self.cache)), before)
        self.assertEqual(os.stat(self.artifact).st_ino, before_ino)
        self._assert_serves()

    def test_an_interrupt_after_the_undos_unlink_reports_nothing(self):
        # The same window on a FIRST write, whose undo unlinks the orphan artifact instead:
        # the file the report would name is already gone, so there is nothing to announce.
        real_unlink = os.unlink
        no_space = OSError(errno.ENOSPC, "no space left")

        def unlink(path):
            real_unlink(path)
            if path == self.artifact:
                raise KeyboardInterrupt("interrupted after the undo's unlink")

        with self._replacing(self.cache, exc=no_space), mock.patch("os.unlink", unlink):
            with self.assertNoLogs("torch._precompile", level="WARNING"):
                self._rewrite_raises(KeyboardInterrupt, "interrupted", backend="eager")
        self.assertFalse(os.path.exists(self.artifact))
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_failed_temp_fsync_leaves_no_scratch_files(self):
        # The fsync of a scratch file is NOT best effort: unflushed bytes would be renamed
        # into place, so it propagates -- with every scratch file removed and both named
        # halves untouched, which is why this one rewrites a previous pair.
        before = self._write_pair()
        real_fsync = os.fsync

        def fsync(fd):
            if not stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(errno.EIO, "fsync failed")
            return real_fsync(fd)

        with mock.patch("os.fsync", fsync):
            self._rewrite_raises(OSError, "fsync failed", backend="eager")
        self.assertEqual((self._read(self.artifact), self._read(self.cache)), before)
        self.assertEqual(self._leftovers(), [])

    def test_an_unreadable_or_undecodable_half_is_a_precompile_error(self):
        # Both of the reader's failures: a half that will not open, and a readable half that
        # is not the source (the two paths passed the wrong way round).
        self._write_pair()
        read = torch._precompile._read_artifact
        missing = os.path.join(self.dir, "gone.py")
        with self.assertRaises(PrecompileError) as cm:
            read(missing, self.cache)
        self.assertIn("could not read the artifact pair", str(cm.exception))
        # The message renders both paths with !r, and a Windows path's repr doubles its
        # backslashes, so compare against the repr rather than the raw string.
        self.assertIn(repr(missing), str(cm.exception))
        self.assertIsInstance(cm.exception.__cause__, FileNotFoundError)
        with self.assertRaises(PrecompileError) as cm:
            read(self.cache, self.artifact)
        self.assertIsInstance(cm.exception.__cause__, UnicodeDecodeError)


def _precompile_pointwise(x):
    return x.sin() * 2 + 1


@skipIfTorchDynamo("precompile's make_fx capture is incompatible with dynamo wrapping")
class TestPrecompileNumerics(TestCase):
    # Numeric-correctness tests run device-generically so the same coverage
    # exercises the CUDA lowering, not just CPU.

    def test_plain_function(self, device):
        def f(x, y):
            return (x @ y).sin(), x + y

        a = make_tensor((4, 4), device=device, dtype=torch.float32)
        b = make_tensor((4, 4), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(f, a, b)
        self.assertIsInstance(code, str)
        self.assertIsInstance(cache, bytes)

        f_c = _load_pair(code, cache)
        out = f_c(a, b)
        ref = f(a, b)
        self.assertEqual(out[0], ref[0])
        self.assertEqual(out[1], ref[1])

    def test_module_params_and_buffers_are_lifted(self, device):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 3)
                self.register_buffer("b2", torch.randn(3))

            def forward(self, x):
                return torch.relu(self.lin(x)) + self.b2

        m = M().to(device).eval()
        x = make_tensor((5, 4), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, x), m(x))

    def test_multiple_module_args(self, device):
        # More than one nn.Module arg: each module's params are lifted with
        # m{i}.-prefixed names. Both modules are passed again at runtime.
        a = torch.nn.Linear(4, 4).to(device).eval()
        b = torch.nn.Linear(4, 3).to(device).eval()
        x = make_tensor((2, 4), device=device, dtype=torch.float32)
        ref = b(torch.relu(a(x)))

        code, cache = _precompile_pair(lambda ma, mb, x: mb(torch.relu(ma(x))), a, b, x)
        self.assertIn(
            "PARAM_NAMES = ['m0.weight', 'm0.bias', 'm1.weight', 'm1.bias']", code
        )

        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(a, b, x), ref)

    def test_inplace_on_intermediate_is_allowed(self, device):
        # In-place ops on intermediates (e.g. nn.ReLU(inplace=True)) are fine -- they
        # do not touch any input -- and must NOT be rejected as input mutation.
        m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(inplace=True))
        m.to(device).eval()
        x = make_tensor((5, 4), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, x), m(x))

    def test_training_backward_harvest_matches_eager(self, device):
        # A training step that calls loss.backward(): precompile scatters the
        # parameter grads onto the runtime model's .grad fields (mirroring eager
        # .backward()) and returns fn's own result (None here).
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)
        ).to(device)
        loss_fn = torch.nn.MSELoss()
        # Keep magnitudes small (make_tensor defaults to a wide range) so the SGD
        # loop below converges rather than diverges.
        x = make_tensor((5, 4), device=device, dtype=torch.float32, low=-1, high=1)
        target = make_tensor((5, 3), device=device, dtype=torch.float32, low=-1, high=1)

        ref = copy.deepcopy(model)
        loss_fn(ref(x), target).backward()
        ref_grads = [p.grad.clone() for p in ref.parameters()]

        def train_step(model, x, target):
            loss_fn(model(x), target).backward()

        code, cache = _precompile_pair(train_step, model, x, target)
        f_c = _load_pair(code, cache)

        # The model is passed at runtime (no weights baked); the artifact mutates
        # model.parameters().grad in place, returning fn's result (None).
        out = f_c(model, x, target)
        self.assertIsNone(out)
        for p, rg in zip(model.parameters(), ref_grads):
            self.assertEqual(p.grad, rg)

        # Grads accumulate like eager: a second call without zeroing doubles them.
        f_c(model, x, target)
        for p, rg in zip(model.parameters(), ref_grads):
            self.assertEqual(p.grad, rg * 2)

        # A standard zero_grad / step loop reduces loss.
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        losses = []
        for _ in range(5):
            opt.zero_grad()
            f_c(model, x, target)
            losses.append(loss_fn(model(x), target).item())
            opt.step()
        self.assertLess(losses[-1], losses[0])

    def test_frozen_params_grad_matches_eager(self, device):
        # Params that do not receive a gradient -- a frozen (requires_grad=False)
        # backbone, or a param that does not contribute to the loss -- must keep
        # .grad = None after the step, exactly like eager .backward(). precompile must
        # NOT zero-fill them (regression test for the old all-params zero-fill).
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)
        ).to(device)
        for p in model[0].parameters():
            p.requires_grad_(False)  # freeze the first linear
        loss_fn = torch.nn.MSELoss()
        x = make_tensor((5, 4), device=device, dtype=torch.float32, low=-1, high=1)
        target = make_tensor((5, 3), device=device, dtype=torch.float32, low=-1, high=1)

        ref = copy.deepcopy(model)
        loss_fn(ref(x), target).backward()

        def train_step(model, x, target):
            loss_fn(model(x), target).backward()

        code, cache = _precompile_pair(train_step, model, x, target)
        f_c = _load_pair(code, cache)
        f_c(model, x, target)
        for (n, p), (_, rp) in zip(model.named_parameters(), ref.named_parameters()):
            if rp.grad is None:
                self.assertIsNone(p.grad, f"{n}: expected no grad, matching eager")
            else:
                self.assertEqual(p.grad, rp.grad)

    def test_multiple_modules_backward_grad_scatter(self, device):
        # Two distinct module args + a backward: grads must scatter onto the correct
        # module's params via the cross-module GRAD_PARAM_INDICES mapping. One module
        # is partly frozen so the test also pins the index shift across modules.
        torch.manual_seed(0)
        a = torch.nn.Linear(4, 4).to(device)
        b = torch.nn.Linear(4, 3).to(device)
        a.bias.requires_grad_(False)  # a frozen param shifts later indices
        loss_fn = torch.nn.MSELoss()
        x = make_tensor((5, 4), device=device, dtype=torch.float32, low=-1, high=1)
        target = make_tensor((5, 3), device=device, dtype=torch.float32, low=-1, high=1)

        ref_a, ref_b = copy.deepcopy(a), copy.deepcopy(b)
        loss_fn(ref_b(torch.relu(ref_a(x))), target).backward()

        def train_step(ma, mb, x, target):
            loss_fn(mb(torch.relu(ma(x))), target).backward()

        code, cache = _precompile_pair(train_step, a, b, x, target)
        f_c = _load_pair(code, cache)
        f_c(a, b, x, target)
        for (n, p), (_, rp) in zip(a.named_parameters(), ref_a.named_parameters()):
            if rp.grad is None:
                self.assertIsNone(p.grad, f"a.{n}: expected no grad")
            else:
                self.assertEqual(p.grad, rp.grad, f"a.{n}")
        for (n, p), (_, rp) in zip(b.named_parameters(), ref_b.named_parameters()):
            self.assertEqual(p.grad, rp.grad, f"b.{n}")

    def test_tied_weights_lifted_once(self, device):
        # A tied weight (same tensor under multiple names) must become a single
        # lifted input: otherwise it is double-counted (double optimizer step) and
        # gradients are split rather than accumulated.
        class Tied(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(4, 4, bias=False)
                self.b = torch.nn.Linear(4, 4, bias=False)
                self.b.weight = self.a.weight  # tie

            def forward(self, x):
                return self.b(torch.relu(self.a(x)))

        torch.manual_seed(0)
        m = Tied().to(device)
        x = make_tensor((3, 4), device=device, dtype=torch.float32)

        code, cache = _precompile_pair(lambda model, x: model(x), m, x)
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, x), m(x))
        # The tied weight is lifted once (single name), so it is one graph input.
        self.assertIn("PARAM_NAMES = ['a.weight']", code)

        # Training scatters a single grad onto the shared weight, matching eager's
        # accumulation into the tied parameter.
        ref = copy.deepcopy(m)
        ref(x).sum().backward()
        ref_grad = ref.a.weight.grad

        code, cache = _precompile_pair(lambda model, x: model(x).sum().backward(), m, x)
        f_c = _load_pair(code, cache)
        f_c(m, x)
        self.assertEqual(m.a.weight.grad, ref_grad)
        # The tie means a.weight and b.weight are the same object, so b sees it too.
        self.assertIs(m.a.weight.grad, m.b.weight.grad)

    def test_backend_eager_plain_function(self, device):
        # backend="eager" runs the captured graph as-is and matches eager.
        def f(x, y):
            return (x @ y).sin(), x + y

        a = make_tensor((4, 4), device=device, dtype=torch.float32)
        b = make_tensor((4, 4), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(f, a, b, backend="eager")
        f_c = _load_pair(code, cache)
        out = f_c(a, b)
        ref = f(a, b)
        self.assertEqual(out[0], ref[0])
        self.assertEqual(out[1], ref[1])

    def test_backend_eager_module(self, device):
        m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU())
        m.to(device).eval()
        x = make_tensor((5, 4), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(lambda model, x: model(x), m, x, backend="eager")
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(m, x), m(x))

    def test_backend_eager_training_harvest(self, device):
        # The backward-harvest contract holds for the eager backend too.
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)
        ).to(device)
        loss_fn = torch.nn.MSELoss()
        x = make_tensor((5, 4), device=device, dtype=torch.float32, low=-1, high=1)
        target = make_tensor((5, 3), device=device, dtype=torch.float32, low=-1, high=1)

        ref = copy.deepcopy(model)
        loss_fn(ref(x), target).backward()
        ref_grads = [p.grad.clone() for p in ref.parameters()]

        def train_step(model, x, target):
            loss_fn(model(x), target).backward()

        code, cache = _precompile_pair(train_step, model, x, target, backend="eager")
        f_c = _load_pair(code, cache)
        out = f_c(model, x, target)
        self.assertIsNone(out)
        for p, rg in zip(model.parameters(), ref_grads):
            self.assertEqual(p.grad, rg)

    def test_backend_eager_batchnorm(self, device):
        # The captured graph bakes a ``device`` constant (BatchNorm's
        # num_batches_tracked path), one of fx's custom builtins. The eager
        # standalone source must inject the full custom-builtin set, else this
        # raises NameError: name 'device' is not defined.
        def fresh():
            torch.manual_seed(0)
            m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
            m.train()
            return m.to(device)

        x = make_tensor((8, 4), device=device, dtype=torch.float32)
        ref = fresh()
        ref_out = ref(x)
        ref_rm = ref[1].running_mean.clone()

        code, cache = _precompile_pair(lambda m, xx: m(xx), fresh(), x, backend="eager")
        f_c = _load_pair(code, cache)
        run = fresh()
        self.assertEqual(f_c(run, x), ref_out)
        self.assertEqual(run[1].running_mean, ref_rm)

    def test_backend_eager_inf_constant(self, device):
        # masked_fill to -inf bakes a bare ``inf`` token into gm.code (another fx
        # custom builtin); the eager standalone source must provide it.
        def f(x):
            return torch.relu(x).masked_fill(x < 0, float("-inf"))

        x = make_tensor((8,), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(f, x, backend="eager")
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(x), f(x))

    def test_batchnorm_train_with_backward(self, device):
        # Training a model containing BatchNorm exercises buffer mutation (running
        # stats) and grad harvest together; grads and running stats must match eager.
        # Inductor fuses the BN backward, so rely on assertEqual's tolerance.
        def fresh():
            torch.manual_seed(0)
            m = torch.nn.Sequential(
                torch.nn.Linear(4, 8), torch.nn.BatchNorm1d(8), torch.nn.Linear(8, 3)
            )
            m.train()
            return m.to(device)

        loss_fn = torch.nn.MSELoss()
        x = make_tensor((16, 4), device=device, dtype=torch.float32, low=-1, high=1)
        target = make_tensor(
            (16, 3), device=device, dtype=torch.float32, low=-1, high=1
        )

        ref = fresh()
        loss_fn(ref(x), target).backward()
        ref_grads = [p.grad.clone() for p in ref.parameters()]
        ref_rm = ref[1].running_mean.clone()

        def train_step(model, x, target):
            loss_fn(model(x), target).backward()

        code, cache = _precompile_pair(train_step, fresh(), x, target)
        f_c = _load_pair(code, cache)
        run = fresh()
        f_c(run, x, target)
        for p, rg in zip(run.parameters(), ref_grads):
            self.assertEqual(p.grad, rg)
        self.assertEqual(run[1].running_mean, ref_rm)

    def test_output_alias_supported(self, device):
        # An output that is a view of an input goes through AOTAutograd's output-
        # alias epilogue; precompile reproduces it.
        x = make_tensor((2, 3), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(lambda a: a.t(), x)
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(x), x.t())

    def test_input_mutation_supported(self, device):
        # In-place input mutation is reflected on the passed tensor (and matches
        # eager), via AOTAutograd's mutation handling composed into the artifact.
        scratch = make_tensor((4,), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(lambda a: a.add_(1.0), scratch)
        f_c = _load_pair(code, cache)
        x = torch.zeros(4, device=device)
        out = f_c(x)
        self.assertEqual(x, torch.ones(4, device=device))
        self.assertEqual(out, torch.ones(4, device=device))

    @unittest.skipUnless(TEST_CUDA, "functionalize_rng_ops seeds via CUDA rng state")
    def test_functionalized_rng_supported(self, device):
        # Functionalized RNG (dropout) threads seed/offset; the AOT backend composes
        # the RNG wrapper in. The artifact runs and produces a valid dropout mask. Even
        # for a CPU tensor the wrapper seeds from CUDARngStateHelper.get_torch_state_as_tuple,
        # which raises unless CUDA is available, so the whole test is gated on TEST_CUDA
        # rather than on the tensor's device.
        import torch._functorch.config as functorch_config

        x = make_tensor((64,), device=device, dtype=torch.float32)
        with functorch_config.patch(functionalize_rng_ops=True):
            code, cache = _precompile_pair(
                lambda a: torch.nn.functional.dropout(a, 0.5, training=True), x
            )
            f_c = _load_pair(code, cache)
            out = f_c(x)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue((out == 0).any())

    def test_batchnorm_train_buffer_mutation(self, device):
        # A stateful module (BatchNorm in training mode) mutates its running stats.
        # precompile reflects that onto the runtime model's buffers and matches eager
        # -- the mutation handling comes from AOTAutograd's codegen.
        def fresh():
            torch.manual_seed(0)
            m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
            m.train()
            return m.to(device)

        x = make_tensor((8, 4), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(lambda model, xx: model(xx), fresh(), x)

        ref = fresh()
        ref_out = ref(x)
        ref_rm = ref[1].running_mean.clone()
        ref_rv = ref[1].running_var.clone()
        ref_nbt = ref[1].num_batches_tracked.clone()

        f_c = _load_pair(code, cache)
        run = fresh()
        out = f_c(run, x)
        self.assertEqual(out, ref_out)
        self.assertEqual(run[1].running_mean, ref_rm)
        self.assertEqual(run[1].running_var, ref_rv)
        self.assertEqual(run[1].num_batches_tracked, ref_nbt)

    def test_mutated_duplicate_input(self, device):
        # The same tensor passed twice with a mutation: make_fx resolves the aliasing
        # at trace time (the graph mutates one input and reuses the result), so the
        # artifact reproduces eager when run with the same aliasing. Storage-aliased
        # mutated inputs go through AOTAutograd's now-codegen'd synthetic-base wrapper.
        fn = lambda a, b: (a.mul_(2.0), a + b)[1]  # noqa: E731
        t = make_tensor((4,), device=device, dtype=torch.float32)
        # Clone references BEFORE precompile: capture runs fn once, mutating t.
        ref = t.clone()
        ref_out = fn(ref, ref)
        run = t.clone()

        code, cache = _precompile_pair(fn, t, t)
        f_c = _load_pair(code, cache)
        out = f_c(run, run)
        self.assertEqual(out, ref_out)

    def test_dynamic_shapes_runs_across_sizes(self, device):
        # An UNBACKED-dynamic batch dim (opted in via mark_unbacked on the input): one
        # artifact runs on many runtime batch sizes (cached AND inlined paths), matching
        # eager. Device-generic so the CUDA unbacked-symint lowering is exercised.
        m = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)
        )
        m.to(device).eval()
        x = make_tensor((8, 4), device=device, dtype=torch.float32)
        mark_unbacked(x, 0)
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
        self.assertIn("USER_INPUT_SHAPES = [(None, 4)]", code)  # dim 0 dynamic
        f_c = _load_pair(code, cache)
        blob = torch.load(io.BytesIO(cache), weights_only=True)
        blob["artifact"] = None
        buf = io.BytesIO()
        torch.save(blob, buf)
        f_i = _load_pair(code, buf.getvalue())
        for bs in (8, 16, 1):
            xt = make_tensor((bs, 4), device=device, dtype=torch.float32)
            self.assertEqual(f_c(m, xt), m(xt))  # cached path
            self.assertEqual(f_i(m, xt), m(xt))  # inlined path

    def test_dynamic_shapes_training_across_sizes(self, device):
        # Training (backward) with a dynamic batch; harvested grads match eager across
        # sizes (loss is output.sum() so no cross-input dim-equality guard is needed).
        # Device-generic so the CUDA unbacked-symint backward lowering is exercised.
        torch.manual_seed(0)
        m = torch.nn.Linear(4, 3).to(device)
        x = make_tensor((8, 4), device=device, dtype=torch.float32)
        mark_unbacked(x, 0)
        code, cache = _precompile_pair(lambda model, t: model(t).sum().backward(), m, x)
        f_c = _load_pair(code, cache)
        for bs in (8, 16, 5):
            run = torch.nn.Linear(4, 3).to(device)
            run.load_state_dict(m.state_dict())
            ref = torch.nn.Linear(4, 3).to(device)
            ref.load_state_dict(m.state_dict())
            xt = make_tensor((bs, 4), device=device, dtype=torch.float32)
            f_c(run, xt)
            ref(xt).sum().backward()
            self.assertEqual(run.weight.grad, ref.weight.grad)

    def test_dynamic_shapes_shared_shape_id(self, device):
        # Two inputs whose batch dims share a shape_id reuse ONE unbacked symbol, so a
        # cross-input matched-batch op (here an add) traces with no dim-equality guard and
        # runs across sizes. Device-generic so the CUDA lowering is exercised.
        m = torch.nn.Linear(4, 4).to(device).eval()
        x = make_tensor((8, 4), device=device, dtype=torch.float32)
        y = make_tensor((8, 4), device=device, dtype=torch.float32)
        mark_unbacked(x, 0, shape_id="b")
        mark_unbacked(y, 0, shape_id="b")
        code, cache = _precompile_pair(lambda mm, a, b: mm(a) + b, m, x, y)
        f_c = _load_pair(code, cache)
        for bs in (8, 16, 3):
            xt = make_tensor((bs, 4), device=device, dtype=torch.float32)
            yt = make_tensor((bs, 4), device=device, dtype=torch.float32)
            self.assertEqual(f_c(m, xt, yt), m(xt) + yt)

    def test_mark_unbacked_strict_honored(self, device):
        # mark_unbacked(x, 0, strict=True) is HONORED: the dim is captured as an unbacked
        # symint, so USER_INPUT_SHAPES records None for it and the single artifact runs
        # across runtime sizes, matching eager (device-generic for CUDA coverage).
        m = torch.nn.Linear(4, 3).to(device).eval()
        x = make_tensor((8, 4), device=device, dtype=torch.float32)
        mark_unbacked(x, 0, strict=True)
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
        self.assertIn("USER_INPUT_SHAPES = [(None, 4)]", code)
        f_c = _load_pair(code, cache)
        for bs in (8, 16, 2):
            xt = make_tensor((bs, 4), device=device, dtype=torch.float32)
            self.assertEqual(f_c(m, xt), m(xt))

    def test_unbacked_zero_batch_runs(self, device):
        # bs=0 on an unbacked dynamic dim is a valid runtime size (the symbol is >= 0);
        # the artifact runs on an empty batch and matches eager.
        m = torch.nn.Linear(4, 3).to(device).eval()
        x = make_tensor((8, 4), device=device, dtype=torch.float32)
        mark_unbacked(x, 0)
        code, cache = _precompile_pair(lambda mm, t: mm(t), m, x)
        f_c = _load_pair(code, cache)
        xt = make_tensor((0, 4), device=device, dtype=torch.float32)
        self.assertEqual(f_c(m, xt), m(xt))

    def test_channels_last_marked_input_roundtrips(self, device):
        # A channels_last-marked dynamic input round-trips at the SAME layout for a
        # LAYOUT-PRESERVING (pointwise) op: _detect_memory_format records channels_last so
        # the refaked leaf preserves it, and the artifact accepts a channels_last runtime
        # input (matching eager). (conv output has a separate inductor layout limitation,
        # so this uses a pointwise op.)
        x = make_tensor((2, 3, 4, 4), device=device, dtype=torch.float32)
        x = x.to(memory_format=torch.channels_last)
        self.assertTrue(x.is_contiguous(memory_format=torch.channels_last))
        mark_unbacked(x, 0)
        code, cache = _precompile_pair(lambda t: torch.relu(t) * 2.0, x)
        f_c = _load_pair(code, cache)
        xt = make_tensor((5, 3, 4, 4), device=device, dtype=torch.float32)
        xt = xt.to(memory_format=torch.channels_last)
        out = f_c(xt)
        self.assertEqual(out, torch.relu(xt) * 2.0)

    def test_marked_exotic_layout_rejected(self, device):
        # _detect_memory_format cannot preserve a layout that is neither contiguous nor
        # channels_last(_3d) through the refake, so a mark_unbacked input in such a layout
        # (here a transposed, non-contiguous 2D tensor) is rejected LOUDLY at capture rather
        # than silently forced contiguous (which would bake a wrong assert_size_stride).
        # Transpose makes a non-contiguous (8, 4) tensor in neither channels_last format.
        x = make_tensor((4, 8), device=device, dtype=torch.float32).t()
        self.assertFalse(x.is_contiguous())
        mark_unbacked(x, 0)
        with self.assertRaisesRegex(PrecompileError, "memory format"):
            _precompile_pair(lambda t: t.contiguous() * 2.0, x)

    def test_eager_backend_input_mutation(self, device):
        # The eager backend replays the raw ATen graph, so input mutation is reflected on
        # the passed tensor and matches eager, like the inductor backend.
        scratch = make_tensor((4,), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(lambda a: a.add_(1.0), scratch, backend="eager")
        f_c = _load_pair(code, cache)
        x = torch.zeros(4, device=device)
        out = f_c(x)
        self.assertEqual(x, torch.ones(4, device=device))
        self.assertEqual(out, torch.ones(4, device=device))

    def test_eager_backend_output_alias(self, device):
        # The eager backend reproduces an output that aliases an input (a view), matching
        # eager, via the raw ATen replay.
        x = make_tensor((2, 3), device=device, dtype=torch.float32)
        code, cache = _precompile_pair(lambda a: a.t(), x, backend="eager")
        f_c = _load_pair(code, cache)
        self.assertEqual(f_c(x), x.t())

    @onlyCUDA
    def test_runtime_serves_incremental_autotune_without_compilation(self, device):
        try:
            from torch._inductor.runtime.fb.incremental._plugin import (
                _shared_autotuner_registry,
            )
        except ImportError:
            self.skipTest("requires the incremental autotuner")
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch._inductor.utils import fresh_cache
        from torch.compiler import _runtime_cache

        # A rerun in this process must compile again, not reuse a tuned kernel.
        torch._dynamo.reset()
        x = make_tensor((1 << 22,), device=device, dtype=torch.float32)
        expected = _precompile_pointwise(x)
        launches = []
        run = CachingAutotuner.run

        def record(kernel, *args, **kwargs):
            launches.append((kernel, args, kwargs))
            return run(kernel, *args, **kwargs)

        with (
            fresh_cache(),
            mock.patch.object(_runtime_cache, "_frozen_triton_kernels", {}),
            mock.patch.object(_runtime_cache, "_loaded_triton_kernels", {}),
            torch._inductor.config.patch(
                {
                    "incremental_autotune": True,
                    "max_autotune_pointwise": True,
                    "use_static_triton_launcher": True,
                    "compile_threads": 1,
                    "triton.cudagraphs": False,
                    "fx_graph_remote_cache": False,
                    "autotune_remote_cache": False,
                    "bundled_autotune_remote_cache": False,
                }
            ),
        ):
            with (
                mock.patch.dict(_shared_autotuner_registry, clear=True),
                mock.patch.object(CachingAutotuner, "run", record),
            ):
                compiled = torch.compile(_precompile_pointwise, backend="inductor")
                for _ in range(2):
                    self.assertEqual(compiled(x), expected)
            # A short capture leaves the kernel mid incremental tuning.
            kernel, args, kwargs = launches[0]
            self.assertEqual(kernel.launchers, [])
            self.assertGreater(len(kernel.compile_results), 1)
            out = next(
                arg for arg in args if isinstance(arg, torch.Tensor) and arg is not x
            )
            frozen = _runtime_cache._freeze_triton_kernel("source", [kernel])
            payload, tuning, _ = frozen
            self.assertTrue(tuning)
            _runtime_cache._frozen_triton_kernels["source"] = payload
            with (
                mock.patch.dict(_shared_autotuner_registry, clear=True),
                torch.compiler.precompile.no_compilation(),
                mock.patch.object(
                    CachingAutotuner,
                    "precompile",
                    side_effect=AssertionError("precompiled kernel"),
                ),
                mock.patch.object(
                    CachingAutotuner,
                    "autotune_to_one_config",
                    side_effect=AssertionError("benchmarked kernel"),
                ),
                mock.patch.object(
                    CachingAutotuner,
                    "bench",
                    side_effect=AssertionError("benchmarked kernel"),
                ),
            ):
                loaded = _runtime_cache.load_triton_kernel("source")
                self.assertEqual(len(loaded.launchers), len(kernel.compile_results))
                for step in range(5000):
                    loaded.run(*args, **kwargs)
                    if step % 100 == 99:
                        torch.cuda.synchronize()
                        if len(loaded.launchers) == 1:
                            break
                self.assertEqual(len(loaded.launchers), 1)
                out.zero_()
                loaded.run(*args, **kwargs)
                self.assertEqual(out, expected)


instantiate_device_type_tests(TestPrecompileNumerics, globals())


_FRESH_PROCESS_LOADER = """
import sys
import torch

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, x):
        return torch.relu(self.lin(x))

artifact, cache, state = sys.argv[1:4]
saved = torch.load(state)
model = M()
model.load_state_dict(saved["state_dict"])
f = torch.compiler.precompile.load(artifact, cache)
torch.testing.assert_close(f(model, saved["x"]), saved["expected"])
print("served")
"""


@skipIfTorchDynamo("precompile's make_fx capture is incompatible with dynamo wrapping")
@instantiate_parametrized_tests
class TestPrecompileLoad(TestCase):
    """load() over the on-disk pair a capture writes."""

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.artifact = os.path.join(self.dir, "m.py")
        self.cache = os.path.join(self.dir, "m.cache")
        self.model = _FilesModel()
        self.x = torch.randn(2, 4)

    def _write(self, artifact, cache, backend="eager", x=None):
        pair = _precompile_pair(
            _files_fn, self.model, self.x if x is None else x, backend=backend
        )
        _write_artifact(artifact, cache, *pair)
        return pair

    @parametrize("backend", ["inductor", "eager"])
    def test_load_round_trips_the_pair(self, backend):
        self._write(self.artifact, self.cache, backend=backend)
        f = load(self.artifact, self.cache)
        self.assertIsInstance(f, PrecompiledRunnable)
        self.assertFalse(f.installed)
        self.assertEqual(f(self.model, self.x), self.model(self.x))
        # No weights are baked in: a structurally identical model with other
        # weights serves its own answer.
        other = _FilesModel()
        self.assertEqual(f(other, self.x), other(self.x))
        # A standalone artifact installs nothing, so the handle's context
        # manager and unload() are no-ops.
        with f as entered:
            self.assertIs(entered, f)
        f.unload()
        self.assertEqual(f(self.model, self.x), self.model(self.x))

    @parametrize("backend", ["inductor", "eager"])
    def test_load_in_a_fresh_process(self, backend):
        state = os.path.join(self.dir, "state.pt")
        self._write(self.artifact, self.cache, backend=backend)
        expected = self.model(self.x)
        torch.save(
            {"state_dict": self.model.state_dict(), "x": self.x, "expected": expected},
            state,
        )
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                _FRESH_PROCESS_LOADER,
                self.artifact,
                self.cache,
                state,
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("served", out.stdout)
        # load degrades to JIT with a warning rather than failing; the fresh
        # process must have served from the cache.
        self.assertNotIn("Falling back to JIT", out.stderr)

    def test_load_pairs_the_cache_on_its_tracer_tag(self):
        # The envelope names the tracer that produced it; a tag that differs from
        # the python_code's is a wrong pairing, and a pair written before the tag
        # (absent on both sides) still reads as make_fx.
        python_code, cache = self._write(self.artifact, self.cache)
        blob = torch.load(io.BytesIO(cache), weights_only=True)
        self.assertEqual(blob["tracer"], "make_fx")
        blob["tracer"] = "dynamo"
        buf = io.BytesIO()
        torch.save(blob, buf)
        _write_artifact(self.artifact, self.cache, python_code, buf.getvalue())
        with self.assertRaisesRegex(PrecompileError, "tracer"):
            load(self.artifact, self.cache)
        del blob["tracer"]
        buf = io.BytesIO()
        torch.save(blob, buf)
        _write_artifact(self.artifact, self.cache, python_code, buf.getvalue())
        self.assertEqual(
            load(self.artifact, self.cache)(self.model, self.x), self.model(self.x)
        )

    def test_load_refuses_a_pair_from_two_captures_or_a_missing_cache(self):
        self._write(self.artifact, self.cache)
        other_artifact = os.path.join(self.dir, "other.py")
        other_cache = os.path.join(self.dir, "other.cache")
        self._write(other_artifact, other_cache, x=torch.randn(3, 4))
        with self.assertRaisesRegex(PrecompileError, "its code_hash"):
            load(self.artifact, other_cache)
        with self.assertRaisesRegex(PrecompileError, "could not read"):
            load(self.artifact, os.path.join(self.dir, "missing.cache"))


@skipIfTorchDynamo("precompile's make_fx capture is incompatible with dynamo wrapping")
@instantiate_parametrized_tests
class TestPrecompileCapture(TestCase):
    """capture() and load() over the on-disk pair, with the MakeFxTracer."""

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.artifact = os.path.join(self.dir, "m.py")
        self.cache = os.path.join(self.dir, "m.cache")
        self.model = _FilesModel()
        self.x = torch.randn(2, 4)

    def _capture(self, fn=_files_fn, **kwargs):
        kwargs.setdefault("tracer", MakeFxTracer())
        return capture(fn, artifact_path=self.artifact, cache_path=self.cache, **kwargs)

    def test_a_make_fx_capture_has_no_summary(self):
        with self._capture(backend="eager") as cap:
            cap(self.model, self.x)
            with self.assertRaisesRegex(PrecompileError, "only a DynamoTracer"):
                cap.summary()

    @parametrize("backend", ["inductor", "eager"])
    def test_capture_and_load_round_trip(self, backend):
        # The call is served through the artifact, without the exec warning a load
        # of untrusted source emits, and returns what fn returns.
        with self._capture(backend=backend) as cap:
            with self.assertNoLogs("torch._precompile", level="WARNING"):
                y = cap(self.model, self.x)
        self.assertEqual(y, self.model(self.x))
        self.assertTrue(os.path.exists(self.artifact))
        self.assertTrue(os.path.exists(self.cache))
        f = load(self.artifact, self.cache)
        self.assertIsInstance(f, PrecompiledRunnable)
        self.assertFalse(f.installed)
        self.assertEqual(f(self.model, self.x), self.model(self.x))
        # No weights are baked in: a structurally identical model with other
        # weights serves its own answer.
        other = _FilesModel()
        self.assertEqual(f(other, self.x), other(self.x))
        # A standalone artifact installs nothing, so the handle's context
        # manager and unload() are no-ops.
        with f as entered:
            self.assertIs(entered, f)
        f.unload()
        self.assertEqual(f(self.model, self.x), self.model(self.x))

    def test_a_make_fx_capture_takes_exactly_one_positional_call(self):
        with self._capture(backend="eager") as cap:
            with self.assertRaisesRegex(ValueError, "positional arguments only"):
                cap(self.model, x=self.x)
            cap(self.model, self.x)
            with self.assertRaisesRegex(PrecompileError, "single call"):
                cap(self.model, self.x)
        self.assertEqual(
            load(self.artifact, self.cache)(self.model, self.x), self.model(self.x)
        )

    def test_a_capture_must_be_entered_before_it_is_called(self):
        # Outside the block nothing would be written at exit, so the call is
        # refused rather than running the whole trace for a missing artifact.
        cap = self._capture(backend="eager")
        with self.assertRaisesRegex(PrecompileError, "before calling it"):
            cap(self.model, self.x)
        with self.assertRaisesRegex(PrecompileError, "before calling save"):
            cap.save()
        self.assertFalse(os.path.exists(self.artifact))

    def test_decompositions_forward_through_the_tracer(self):
        called = []

        def my_relu_decomp(x):
            called.append(True)
            return (x > 0) * x

        tracer = MakeFxTracer(
            decompositions={torch.ops.aten.relu.default: my_relu_decomp}
        )
        with self._capture(backend="eager", tracer=tracer) as cap:
            y = cap(self.model, self.x)
        self.assertTrue(called)
        self.assertEqual(y, self.model(self.x))

    def test_a_capture_is_over_once_its_block_exits(self):
        # After the block, a call would trace and serve with nothing left to
        # write it; it is refused the same way as a call before the block, on
        # both a clean and a raising exit.
        cap = self._capture(backend="eager")
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with cap:
                raise RuntimeError("boom")
        with self.assertRaisesRegex(PrecompileError, "already exited"):
            cap(self.model, self.x)
        self.assertFalse(os.path.exists(self.artifact))
        with self._capture(backend="eager") as cap:
            cap(self.model, self.x)
        with self.assertRaisesRegex(PrecompileError, "already exited"):
            cap(self.model, self.x)

    def test_a_serve_that_raises_leaves_the_capture_retryable(self):
        # The pair is recorded only once the serve has returned: a call whose
        # serve raised writes nothing at exit and can be made again.
        with self._capture(backend="eager") as cap:
            with mock.patch(
                "torch._precompile._runnable_from_pair",
                side_effect=RuntimeError("serve failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "serve failed"):
                    cap(self.model, self.x)
            self.assertFalse(os.path.exists(self.artifact))
            self.assertEqual(cap(self.model, self.x), self.model(self.x))
        self.assertTrue(os.path.exists(self.artifact))

    def test_a_swallowed_serve_failure_is_named_at_exit(self):
        serve = RuntimeError("serve failed")
        patch = mock.patch("torch._precompile._runnable_from_pair", side_effect=serve)
        with self.assertRaisesRegex(PrecompileError, "capture's call raised"):
            with self._capture(backend="eager") as cap:
                with patch, self.assertRaisesRegex(RuntimeError, "serve failed"):
                    cap(self.model, self.x)
        self.assertFalse(os.path.exists(self.artifact))

    def test_capture_takes_pathlike_paths(self):
        import pathlib

        artifact = pathlib.Path(self.dir) / "sub" / "m.py"
        cache = pathlib.Path(self.dir) / "sub" / "m.cache"
        with capture(
            _files_fn,
            artifact_path=artifact,
            cache_path=cache,
            backend="eager",
            tracer=MakeFxTracer(),
        ) as cap:
            cap(self.model, self.x)
        self.assertEqual(load(artifact, cache)(self.model, self.x), self.model(self.x))
        backend = inspect.signature(capture).parameters["backend"].default
        self.assertEqual(backend, "inductor")

    def test_a_block_without_a_call_or_that_raises_writes_nothing(self):
        with self.assertRaisesRegex(PrecompileError, "call the capture with"):
            with self._capture(backend="eager"):
                pass
        self.assertFalse(os.path.exists(self.artifact))
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with self._capture(backend="eager") as cap:
                cap(self.model, self.x)
                raise RuntimeError("boom")
        self.assertFalse(os.path.exists(self.artifact))
        self.assertFalse(os.path.exists(self.cache))

    def test_save_checkpoints_the_pair_exit_rewrites(self):
        with self._capture(backend="eager") as cap:
            with self.assertRaisesRegex(PrecompileError, "nothing was captured"):
                cap.save()
            cap(self.model, self.x)
            cap.save()
            with open(self.artifact, "rb") as f:
                saved = f.read()
            self.assertEqual(
                load(self.artifact, self.cache)(self.model, self.x), self.model(self.x)
            )
            os.unlink(self.artifact)
        with open(self.artifact, "rb") as f:
            self.assertEqual(f.read(), saved)

    def test_save_after_a_raising_block_is_refused(self):
        cap = self._capture(backend="eager")
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with cap:
                cap(self.model, self.x)
                raise RuntimeError("boom")
        with self.assertRaisesRegex(PrecompileError, "already exited"):
            cap.save()
        self.assertFalse(os.path.exists(self.artifact))

    def test_a_capture_is_single_use(self):
        cap = self._capture(backend="eager")
        with cap:
            with self.assertRaisesRegex(PrecompileError, "already been entered"):
                with cap:
                    pass
            cap(self.model, self.x)
        with self.assertRaisesRegex(PrecompileError, "already exited"):
            with cap:
                pass

    def test_an_exit_time_write_failure_raises_precompile_error(self):
        disk_full = OSError("disk full")
        with mock.patch("torch._precompile._write_artifact", side_effect=disk_full):
            with self.assertRaisesRegex(PrecompileError, "could not write"):
                with self._capture(backend="eager") as cap:
                    cap(self.model, self.x)

    def test_capture_validates_backend_and_tracer(self):
        with self.assertRaisesRegex(ValueError, "backend must be"):
            self._capture(backend="nope")
        with self.assertRaisesRegex(TypeError, "MakeFxTracer"):
            self._capture(tracer="make_fx")
        with self.assertRaisesRegex(TypeError, "partial"):
            self._capture(functools.partial(_files_fn, self.model))

    @parametrize("backend", ["inductor", "eager"])
    def test_a_backward_step_scatters_grads_onto_the_runtime_model(self, backend):
        def train_step(model, x):
            model(x).sum().backward()

        expected = _FilesModel()
        expected.load_state_dict(self.model.state_dict())
        expected(self.x).sum().backward()
        with self._capture(train_step, backend=backend) as cap:
            self.assertIsNone(cap(self.model, self.x))
        self.assertEqual(self.model.lin.weight.grad, expected.lin.weight.grad)
        runtime = _FilesModel()
        runtime.load_state_dict(self.model.state_dict())
        load(self.artifact, self.cache)(runtime, self.x)
        self.assertEqual(runtime.lin.weight.grad, expected.lin.weight.grad)
        self.assertEqual(runtime.lin.bias.grad, expected.lin.bias.grad)

    @parametrize("backend", ["inductor", "eager"])
    def test_a_capture_applies_in_place_updates_once(self, backend):
        # The trace and the serve both run fn; only the serve's updates may land.
        def step(model, x):
            y = model(x)
            x.add_(1)
            return y.sum()

        model, expected = torch.nn.BatchNorm1d(4).train(), torch.nn.BatchNorm1d(4)
        x = torch.randn(3, 4)
        expected_x = x.clone()
        expected_out = step(expected.train(), expected_x)
        with self._capture(step, backend=backend) as cap:
            self.assertEqual(cap(model, x), expected_out)
        self.assertEqual(model.num_batches_tracked, 1)
        self.assertEqual(model.running_mean, expected.running_mean)
        self.assertEqual(x, expected_x)

    @parametrize("backend", ["eager", "inductor"])
    def test_a_parameter_passed_as_an_argument_is_updated_once(self, backend):
        def step(model, w, x):
            with torch.no_grad():
                w.add_(1)
            return model(x)

        expected = self.model.lin.weight + 1
        with self._capture(step, backend=backend) as cap:
            cap(self.model, self.model.lin.weight, self.x)
        self.assertEqual(self.model.lin.weight, expected)

    @parametrize("backend", ["eager", "inductor"])
    @parametrize("write", ["direct", "data", "chunk", "unbind", "foreach"])
    def test_a_capture_refuses_an_in_place_parameter_update(self, backend, write):
        # A write through ``.data`` bumps no version counter the parameter shares.
        def step(model, x):
            with torch.no_grad():
                w = model.lin.weight
                if write == "foreach":
                    torch._foreach_add_(list(model.parameters()), 1)
                elif write == "chunk":
                    w.chunk(2)[0].add_(1)
                elif write == "unbind":
                    for row in w.unbind(0):
                        row.mul_(0.9)
                else:
                    (w.data if write == "data" else w).add_(1)
            return model(x)

        with self.assertRaisesRegex(PrecompileError, "updates a parameter in place"):
            with self._capture(step, backend=backend) as cap:
                cap(self.model, self.x)
        self.assertFalse(os.path.exists(self.artifact))

    def test_a_trace_that_raises_leaves_buffers_and_inputs_as_they_were(self):
        def step(model, x):
            model(x)
            x.add_(1)
            raise RuntimeError("fn failed after its in-place updates")

        model, x = torch.nn.BatchNorm1d(4).train(), torch.randn(3, 4)
        running_mean, expected_x = model.running_mean.clone(), x.clone()
        with self.assertRaisesRegex(RuntimeError, "fn failed after"):
            with self._capture(step, backend="eager") as cap:
                cap(model, x)
        self.assertEqual(model.num_batches_tracked, 0)
        self.assertEqual(model.running_mean, running_mean)
        self.assertEqual(x, expected_x)
        self.assertFalse(os.path.exists(self.artifact))


_GOLDEN_MODULE = """
import collections
import functools
import types
from itertools import count

import torch
from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.backends.debugging import AOTEagerOutputCode
from torch._functorch.aot_autograd import aot_module_simplified
from torch.fx.graph import _BoxedCodeGen

SCALE = 2
# Never registered in sys.modules, so no process can unpickle it by reference.
unregistered = types.ModuleType("unregistered")
unregistered.SCALE = 3


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, x):
        return torch.relu(self.lin(x))


def step(model, x, *, scale=1.0):
    y = model(x) * scale * SCALE
    torch._dynamo.graph_break()
    if y.shape[0] > 2:
        y = y + 1
    return y.sum(dim=0)


def single(model, x):
    return model(x).sum(dim=0)


def is_two(size):
    return size == 2


def scaled(model, x, scale):
    return model(x).sin() * scale


def writes_into_zeros(model, x):
    padded = torch.zeros(2, 4)
    padded[:, :3] = x[:, :3]
    return model(padded.flip(1))


def reads_version(model, x):
    # Dynamo records the _version read as prims::_tensor_version.
    y = model(x) + 0
    y.add_(1)
    return y * y._version


def reads_unregistered(model, x):
    return model(x).sum(dim=0) * unregistered.SCALE


def train_step(model, x):
    model(x).sum().backward()


def breaking_helper(y):
    y = y.sin()
    torch._dynamo.graph_break()
    return y.cos()


def calls_breaking_helper(model, x):
    return breaking_helper(model(x)) + 1


Record = collections.namedtuple("Record", ("value", "weight"))


def record_helper(y):
    record = Record(y.sin(), 2)
    z = record.value * record.weight
    torch._dynamo.graph_break()
    return z.cos()


def calls_record_helper(model, x):
    return record_helper(model(x)) + 1


RAISE = []


@torch._dynamo.disable
def maybe_raise():
    if RAISE:
        raise RuntimeError("raised by the served model")


def raises_on_request(model, x):
    y = breaking_helper(model(x))
    maybe_raise()
    return y + 1


STANCES = []


@torch._dynamo.disable
def record_stance():
    # A plain torch.compile mid-call, like another thread's, must still compile.
    torch.compile(lambda t: t + 1, backend="eager")(torch.ones(1))
    STANCES.append(torch._dynamo.eval_frame._stance.stance)


def records_stance(model, x):
    y = breaking_helper(model(x))
    record_stance()
    return y + 1


def tags_compiled(model, x):
    # Adds 1 only in a compiled frame, so a result shows how the call was served.
    return breaking_helper(model(x)) + int(torch.compiler.is_compiling())


@torch._dynamo.disable
def opaque(y):
    return y + 0


def dispatch(y, opaque_layers):
    # Traces whole for opaque_layers=0. For more, the graph break inside the loop
    # is one Dynamo cannot resume from, so it runs every later call of this code
    # object eagerly. Adds 1 only when compiled, like tags_compiled.
    for _ in range(opaque_layers):
        y = opaque(y)
    return y.sin() + int(torch.compiler.is_compiling())


@torch._dynamo.disable(recursive=False)
def call_dispatch(y, opaque_layers):
    # An eager caller, so dispatch is always a frame of its own.
    return dispatch(y, opaque_layers)


def falls_back_on_a_branch(model, x, opaque_layers=0):
    return call_dispatch(model(x), opaque_layers) + 1


def falls_back_after_a_break(model, x, opaque_layers=0):
    # The continuation is reachable from the entry, so the artifact stays
    # standalone, and its recompile for opaque_layers=1 falls back like dispatch.
    y = model(x)
    torch._dynamo.graph_break()
    for _ in range(opaque_layers):
        y = opaque(y)
    return y.sin() + int(torch.compiler.is_compiling())


def falls_back_in_the_entry(model, x, opaque_layers=0, scale=1):
    # The graph break gives the entry a continuation, so the artifact is
    # standalone; the entry's recompile for opaque_layers=1 falls back before
    # reaching it. model is unused: its forward would be a frame of its own
    # once the entry runs eagerly. scale is a default only the eager run reads.
    y = x * 2
    for _ in range(opaque_layers):
        y = opaque(y)
    torch._dynamo.graph_break()
    return y.sin() * scale + int(torch.compiler.is_compiling())


def tagged_helper(y):
    y = y.sin()
    torch._dynamo.graph_break()
    return y.cos() + int(torch.compiler.is_compiling())


def falls_back_around_a_helper(model, x, opaque_layers=0):
    # Under nested_graph_breaks=False, tagged_helper is a frame the entry cannot
    # reach, so the artifact is installed. The entry's recompile for
    # opaque_layers=1 falls back; its eager run still calls tagged_helper.
    y = x * 2
    for _ in range(opaque_layers):
        y = opaque(y)
    return tagged_helper(y) + int(torch.compiler.is_compiling())


def range_iterator_across_a_break(model, x):
    steps = iter(range(1, 4))
    y = model(x)
    torch._dynamo.graph_break()
    return y + next(steps)


def count_across_a_break(model, x):
    steps = count(1)
    y = model(x)
    torch._dynamo.graph_break()
    return y + next(steps)


def calls_range_iterator_across_a_break(model, x):
    # Under nested_graph_breaks=False the callee is a frame the entry cannot
    # reach, so the artifact is installed.
    return range_iterator_across_a_break(model, x) + 1


BACKEND_EVENTS = []


class RecordingOutputCode(AOTEagerOutputCode):
    def __call__(self, inputs):
        BACKEND_EVENTS.append("ran")
        return super().__call__(inputs)


def output_code_compiler(gm, example_inputs):
    BACKEND_EVENTS.append("compiled")
    gm.graph.set_codegen(_BoxedCodeGen())
    gm.recompile()
    code = RecordingOutputCode(gm=gm)
    code._boxed_call = True
    return code


def wrapped_output_code_compiler(gm, example_inputs):
    code = output_code_compiler(gm, example_inputs)
    return functools.wraps(code)(lambda args: code(args))


output_code_backend = aot_autograd(fw_compiler=output_code_compiler)
bare_callable_aot_backend = aot_autograd(fw_compiler=lambda gm, inputs: gm.forward)
wrapped_fw_backend = aot_autograd(fw_compiler=wrapped_output_code_compiler)
wrapped_bw_backend = aot_autograd(
    fw_compiler=output_code_compiler, bw_compiler=wrapped_output_code_compiler
)


class RecordingCallable(GraphModuleSerializableCallable):
    def __call__(self, *args):
        BACKEND_EVENTS.append("ran callable")
        return super().__call__(*args)


def self_serializing_backend(gm, example_inputs):
    BACKEND_EVENTS.append("compiled")
    return RecordingCallable(gm)


def self_serializing_aot_backend(gm, example_inputs):
    output_code_backend(gm, example_inputs)
    return RecordingCallable(gm)


def options_backend(gm, example_inputs, *, options=None):
    BACKEND_EVENTS.append(options)
    return output_code_backend(gm, example_inputs)


def bare_callable_backend(gm, example_inputs):
    return gm.forward


def wrapping_backend(gm, example_inputs):
    compiled = output_code_backend(gm, example_inputs)
    return lambda *args: compiled(*args)


def aot_module_backend(gm, example_inputs):
    return aot_module_simplified(gm, example_inputs, fw_compiler=output_code_compiler)


def functools_wraps_backend(gm, example_inputs):
    compiled = output_code_backend(gm, example_inputs)
    return functools.wraps(compiled)(lambda *args: compiled(*args))


def disabled_wraps_backend(gm, example_inputs):
    return torch._dynamo.disable(functools_wraps_backend(gm, example_inputs))
"""

_GOLDEN_LOADER = """
import sys
import torch

tmp, module, artifact, cache, state, mode = sys.argv[1:7]
sys.path.insert(0, tmp)
mod = __import__(module)
saved = torch.load(state)
model = mod.Model()
model.load_state_dict(saved["state_dict"])
f = torch.compiler.precompile.load(artifact, cache)
assert f.installed == (mode == "installed"), (f.installed, mode)
for args, kwargs, expected in saved["calls"]:
    torch.testing.assert_close(f(model, *args, **kwargs), expected)
for name, grad in saved["grads"].items():
    torch.testing.assert_close(model.get_parameter(name).grad, grad)
miss = saved["calls"][0][0][0].double()
if saved["eager_miss"] is not None:
    torch.testing.assert_close(f(model, miss), saved["eager_miss"])
else:
    try:
        f(model, miss)
    except torch.compiler.PrecompileError as e:
        assert "no captured variant" in str(e), e
        refused = saved.get("refused_frame")
        assert refused is None or repr(refused) in str(e), e
    else:
        raise AssertionError("an uncovered call was served")
print("served", mod.STANCES)
print("backend events", mod.BACKEND_EVENTS)
"""


# A second module whose functions inline breaking_helper from the golden module.
_CROSS_MODULE_ENTRY = """
from {} import breaking_helper


def calls_helper(model, x):
    return breaking_helper(model(x)) + 1


def loops(model, x):
    out = 0
    for _ in range(2):
        out = out + calls_helper(model, x)
    return out


def calls_loops(model, x):
    return loops(model, x)
"""


class _NoOpPostGradPass(CustomGraphPass):
    def __call__(self, graph):
        pass

    def uuid(self):
        return "no-op"


@skipIfTorchDynamo("precompile captures cannot run under dynamo wrapping")
@instantiate_parametrized_tests
class TestPrecompileDynamoCapture(TestCase):
    """capture() with the DynamoTracer: the multi-graph standalone artifact."""

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.artifact = os.path.join(self.dir, "m.py")
        self.cache = os.path.join(self.dir, "m.cache")
        # A fresh module per test: Dynamo caches compiled code on the code
        # objects, and the artifact names the module it was compiled in.
        self.module_name = f"precompile_golden_{uuid.uuid4().hex}"
        with open(os.path.join(self.dir, self.module_name + ".py"), "w") as f:
            f.write(_GOLDEN_MODULE)
        sys.path.insert(0, self.dir)
        self.addCleanup(sys.path.remove, self.dir)
        self.mod = importlib.import_module(self.module_name)
        self.addCleanup(sys.modules.pop, self.module_name, None)
        self.model = self.mod.Model()
        self.x2 = torch.randn(2, 4)
        self.x3 = torch.randn(3, 4)

    def _capture(self, fn, **kwargs):
        return capture(fn, artifact_path=self.artifact, cache_path=self.cache, **kwargs)

    def _serve_in_fresh_process(
        self, calls, grads=None, mode="standalone", eager_miss=None, refused_frame=None
    ):
        # eager_miss: the result of an uncovered call that the entry runs
        # eagerly; by default the loader expects that call refused, by
        # refused_frame if given.
        state = os.path.join(self.dir, "state.pt")
        saved = {
            "state_dict": self.model.state_dict(),
            "calls": calls,
            "grads": grads or {},
            "eager_miss": eager_miss,
            "refused_frame": refused_frame,
        }
        torch.save(saved, state)
        argv = [self.dir, self.module_name, self.artifact, self.cache, state, mode]
        out = subprocess.run(
            [sys.executable, "-c", _GOLDEN_LOADER, *argv],
            capture_output=True,
            text=True,
            timeout=900,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("served", out.stdout)
        return out.stdout

    def _capture_and_serve(self, fn_name, mode="standalone"):
        fn = getattr(self.mod, fn_name)
        with self._capture(fn, backend="eager") as cap:
            y = cap(self.model, self.x2)
        self.assertEqual(y, fn(self.model, self.x2))
        self._serve_in_fresh_process([((self.x2,), {}, y)], mode=mode)

    def test_capture_takes_pathlike_paths(self):
        import pathlib

        artifact = pathlib.Path(self.dir) / "sub" / "m.py"
        cache = pathlib.Path(self.dir) / "sub" / "m.cache"
        single = self.mod.single
        with capture(
            single, artifact_path=artifact, cache_path=cache, backend="eager"
        ) as cap:
            cap(self.model, self.x2)
        self.assertEqual(
            load(artifact, cache)(self.model, self.x2), single(self.model, self.x2)
        )

    def test_mode_and_options_are_checked_like_torch_compile(self):
        single = self.mod.single
        options = {"size_asserts": True}
        with self.assertRaisesRegex(RuntimeError, "Either mode or options"):
            self._capture(single, mode="reduce-overhead", options=options)
        with self.assertRaisesRegex(ValueError, "backend='eager' takes neither"):
            self._capture(single, backend="eager", mode="reduce-overhead")
        with self.assertRaisesRegex(RuntimeError, "Unexpected optimization option"):
            self._capture(single, options={"no_such_option": True})
        with self.assertRaisesRegex(RuntimeError, "Unrecognized mode"):
            self._capture(single, mode="no-such-mode")
        with self.assertRaisesRegex(TypeError, "tracer must be"):
            self._capture(single, tracer=object(), mode="reduce-overhead")
        make_fx = MakeFxTracer()
        reason = "outside Inductor's CUDA graph wrapper"
        with self.assertRaisesRegex(PrecompileError, f"{reason}.*or use mode="):
            self._capture(single, tracer=make_fx, mode="reduce-overhead")
        with self.assertRaisesRegex(PrecompileError, f"{reason}.*or drop triton"):
            self._capture(single, tracer=make_fx, options={"triton.cudagraphs": True})
        with self.assertRaisesRegex(ValueError, "backend='eager' takes neither"):
            self._capture(single, backend="eager", tracer=make_fx, options=options)
        for key in ("freezing", "force_disable_caches", "fx_wrapper"):
            with self.assertRaisesRegex(PrecompileError, f"'{key}'.*no cache entry"):
                self._capture(single, options={key: True})
        remote = {"bundled_autotune_remote_cache": True}
        with self.assertRaisesRegex(PrecompileError, "remote autotune cache miss"):
            self._capture(single, options=remote)
        # The session itself refuses, so a direct caller passing a wrapper does too.
        from torch._dynamo.exc import PackageError
        from torch._dynamo.precompile_package import precompile_capture

        wrapper = torch._TorchCompileInductorWrapper(None, remote, None)
        with self.assertRaisesRegex(PackageError, "remote autotune cache miss"):
            precompile_capture(single, backend=wrapper)
        pinned = {
            "size_asserts": False,
            "scalar_asserts": False,
            "cpp_wrapper": True,
            "fx_wrapper": True,
            "benchmark-harness": True,
            "freezing": True,
            "triton.autotune_at_compile_time": False,
        }
        for key, value in pinned.items():
            with self.assertRaisesRegex(PrecompileError, "always compiles with"):
                self._capture(single, tracer=make_fx, options={key: value})

    @parametrize("ambient", (True, False))
    @parametrize("option", (True, False, None))
    @parametrize("plugin", (True, False))
    def test_incremental_autotune_leaves_kernel_tuning_to_replay(
        self, ambient, option, plugin
    ):
        from torch._dynamo import _capture_patches
        from torch._dynamo.exc import PackageError
        from torch._dynamo.precompile_package import precompile_capture
        from torch._inductor.runtime import triton_heuristics

        config = torch._inductor.config
        untuned = {"triton.autotune_at_compile_time": False}
        options = {} if option is None else {"incremental_autotune": option}
        check = _capture_patches._check_capture_options
        cls = triton_heuristics.CachingAutotunerPlugin if plugin else None
        # The capture's option decides over the ambient setting, and only a
        # build with the plugin can tune at replay.
        replay_tunes = (ambient if option is None else option) and plugin
        seen = []
        with (
            config.patch({"incremental_autotune": ambient, **untuned}),
            torch.compiler.config.patch(force_disable_caches=False),
            mock.patch.object(
                triton_heuristics, "incremental_autotune_plugin", return_value=cls
            ),
        ):
            wrapper = torch._TorchCompileInductorWrapper(None, options, None)
            session = precompile_capture(self.mod.single, backend=wrapper)
            with session as call:
                session._compiled = lambda: seen.append(
                    (
                        config.triton.autotune_at_compile_time,
                        config.incremental_autotune,
                    )
                )
                # The session decided when it was created.
                with config.patch(incremental_autotune=not ambient):
                    call()
            if replay_tunes:
                check({**options, **untuned})
            else:
                with self.assertRaisesRegex(PackageError, "always compiles with"):
                    check({**options, **untuned})
            # A multi-kernel is refused either way.
            with self.assertRaisesRegex(PackageError, "always compiles with"):
                check({**options, "triton.multi_kernel": 1})
        # An ambient incremental_autotune is held. One given as an option is not:
        # the compile applies it.
        held = ambient if option is None else not ambient
        self.assertEqual(seen, [(not replay_tunes, held)])

    @parametrize("how", ["options", "mode"])
    @parametrize("tracer", ["make_fx", "dynamo"])
    def test_options_reach_the_inductor_compile(self, tracer, how):
        from torch._functorch import aot_autograd
        from torch._inductor import compile_fx, list_mode_options

        mode = "max-autotune-no-cudagraphs"
        options = {"max_autotune_gemm_backends": "ATEN"}
        expected = options if how == "options" else list_mode_options(mode)
        kwargs = {"options": options} if how == "options" else {"mode": mode}
        if tracer == "make_fx":
            target, name, kwarg = aot_autograd, "compile_to_python", "options"
        else:
            target, name, kwarg = compile_fx, "compile_fx", "config_patches"
        # A make_fx capture compiles one graph; step graph-breaks into two.
        fn = self.mod.single if tracer == "make_fx" else self.mod.step
        tracer_obj = MakeFxTracer() if tracer == "make_fx" else DynamoTracer()
        # compile_to_python first runs compile_fx for the passes before lowering
        # (pre-grad, joint-graph), which must see the options too.
        held = []
        real_compile_fx = compile_fx.compile_fx

        def outer_compile(*args, **kwargs):
            config = torch._inductor.config.get_config_copy()
            held.append(all(config[k] == v for k, v in expected.items()))
            return real_compile_fx(*args, **kwargs)

        first_step = contextlib.nullcontext()
        if tracer == "make_fx":
            first_step = mock.patch.object(compile_fx, "compile_fx", outer_compile)
        with (
            first_step,
            mock.patch.object(target, name, wraps=getattr(target, name)) as spy,
        ):
            with self._capture(fn, tracer=tracer_obj, **kwargs) as cap:
                y = cap(self.model, self.x2)
                graphs = cap.summary().backend_graphs if tracer == "dynamo" else 1
        if tracer == "make_fx":
            self.assertGreater(len(held), 0)
            self.assertNotIn(False, held)
        # compile_fx re-enters itself without config_patches once it has applied
        # them, so each graph is one call that carries them.
        seen = [c.kwargs[kwarg] for c in spy.call_args_list if kwarg in c.kwargs]
        self.assertEqual(len(seen), graphs)
        self.assertGreaterEqual(len(seen), 2 if tracer == "dynamo" else 1)
        for patches in seen:
            self.assertLessEqual(expected.items(), patches.items())
        # A graph-breaking capture mints resume names this process already holds,
        # and under crossref its guards hold only inside the harness's mode.
        if tracer == "dynamo":
            if not TEST_WITH_CROSSREF:
                self._serve_in_fresh_process([((self.x2,), {}, y)])
        else:
            self.assertEqual(load(self.artifact, self.cache)(self.model, self.x2), y)

    # The crossref harness keeps a dispatch mode active while the capture runs,
    # and Dynamo guards on that state; a fresh process has no such mode, so
    # every variant would miss there.
    @skipIfCrossRef
    @parametrize("backend", ["inductor", "eager"])
    def test_graph_breaks_and_recompiles_round_trip_in_a_fresh_process(self, backend):
        step = self.mod.step
        with self._capture(step, backend=backend) as cap:
            # Two shapes: the branch after the graph break recompiles the
            # continuation, and the keyword argument is a second entry variant.
            y2 = cap(self.model, self.x2)
            y3 = cap(self.model, self.x3, scale=0.5)
            summary = cap.summary()
        self.assertEqual(y2, step(self.model, self.x2))
        self.assertEqual(y3, step(self.model, self.x3, scale=0.5))
        # The entry and its graph-break continuation, each with a variant per
        # call the guards told apart.
        self.assertTrue(summary.complete, str(summary))
        self.assertEqual(summary.frames, 2)
        self.assertEqual(summary.resume_functions, 1)
        self.assertGreaterEqual(summary.guarded_codes, 3)
        with open(self.artifact) as f:
            python_code = f.read()
        self.assertIn('TRACER = "dynamo"', python_code)
        self.assertIn('SERVING_MODE = "standalone"', python_code)
        self.assertIn(f"FN_NAME = {step.__qualname__!r}", python_code)
        # A capture that graph-broke cannot load beside the live compile that
        # captured it: the continuation names collide, and load says so.
        with self.assertRaisesRegex(PrecompileError, "fresh process"):
            load(self.artifact, self.cache)
        self._serve_in_fresh_process(
            [((self.x2,), {}, y2), ((self.x3,), {"scale": 0.5}, y3)]
        )

    @skipIfCrossRef
    @parametrize(
        "fn_name,mode",
        [
            ("range_iterator_across_a_break", "standalone"),
            ("count_across_a_break", "standalone"),
            ("calls_range_iterator_across_a_break", "installed"),
        ],
    )
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_iterator_rebuilt_at_a_graph_break_is_served(self, fn_name, mode):
        # Rebuilding the iterator calls a builtin or a module attribute, loaded
        # through a global the serving process has to bind as well.
        self._capture_and_serve(fn_name, mode)

    @skipIfCrossRef
    def test_an_eager_graph_is_served_as_traced(self):
        # Retracing the graph's source at load would run torch.zeros there, and
        # flip would read that constant instead of what x is written into.
        self._capture_and_serve("writes_into_zeros")

    @skipIfCrossRef
    def test_a_frame_of_the_scripts_main_module_is_served_installed(self):
        # Only the entry's frame cannot be __main__: Model.forward's installs onto the
        # serving script's own __main__.Model, and section 0 imports that __main__
        # for the custom op it registers.
        script = os.path.join(self.dir, "app.py")
        with open(script, "w") as f:
            f.write(
                "import sys, torch\nfrom torch.compiler.precompile import capture, load\n"
                "sys.path.insert(0, sys.argv[1])\nx, (a, c, save) = torch.ones(2), sys.argv[3:]\n"
                "single = __import__(sys.argv[2]).single\n"
                "@torch.library.custom_op('precompile_app::cos', mutates_args=())\n"
                "def cos(x: torch.Tensor) -> torch.Tensor:\n    return x.cos()\n"
                "cos.register_fake(torch.empty_like)\nclass Model(torch.nn.Module):\n"
                "    def forward(self, x):\n        torch._dynamo.graph_break()\n        return cos(x)\n"
                "if save:\n    with torch._dynamo.config.patch(nested_graph_breaks=False):\n"
                "        with capture(single, artifact_path=a, cache_path=c, backend='eager') as cap:\n"
                "            cap(Model(), x)\nelse:\n    f = load(a, c)\n"
                "    assert f.installed and f(Model(), x).equal(x.cos().sum(dim=0))\n"
            )
        for save in ("1", ""):
            argv = [self.dir, self.module_name, self.artifact, self.cache, save]
            cmd = [sys.executable, script, *argv]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            self.assertEqual(out.returncode, 0, out.stderr)
            if save:
                with open(self.artifact) as f:
                    python_code = f.read()
                self.assertIn(
                    "CUSTOM_OPS = (('precompile_app::cos', ''),)", python_code
                )
                self.assertRegex(python_code, r"\nSERVED_MODULES = \(.*'__main__'")

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_inlined_breaking_helper_is_served_standalone(self):
        # NGB resumes the inlined helper without making it an unreachable frame.
        fn = self.mod.calls_breaking_helper
        with self._capture(fn, backend="eager") as cap:
            y2 = cap(self.model, self.x2)
            y3 = cap(self.model, self.x3)
            summary = cap.summary()
        self.assertEqual(y2, fn(self.model, self.x2))
        self.assertEqual(y3, fn(self.model, self.x3))
        self.assertTrue(summary.complete, str(summary))
        with open(self.artifact) as f:
            self.assertIn('SERVING_MODE = "standalone"', f.read())
        calls = [((self.x2,), {}, y2), ((self.x3,), {}, y3)]
        self._serve_in_fresh_process(calls + calls[:1])

    @skipIfCrossRef
    @parametrize(
        "fn_name,mode", [("calls_helper", "standalone"), ("calls_loops", "installed")]
    )
    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_break_in_a_helper_inlined_from_another_module_is_served(
        self, fn_name, mode
    ):
        # calls_helper loads the continuation of the inlined helper from its own
        # module, so a load has to bind the name there and not in the helper's.
        # The loop keeps calls_helper from being inlined, so it is served installed.
        name = "entry_" + self.module_name
        with open(os.path.join(self.dir, name + ".py"), "w") as f:
            f.write(_CROSS_MODULE_ENTRY.format(self.module_name))
        self.addCleanup(sys.modules.pop, name, None)
        # setUp imported from this directory, and its listing is cached.
        importlib.invalidate_caches()
        fn = getattr(importlib.import_module(name), fn_name)
        with self._capture(fn, backend="eager") as cap:
            y = cap(self.model, self.x2)
        self.assertEqual(y, fn(self.model, self.x2))
        self._serve_in_fresh_process([((self.x2,), {}, y)], mode=mode)

    @skipIfCrossRef
    @parametrize("backend", ["inductor", "eager"])
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_a_frame_the_entry_cannot_reach_is_served_installed(self, backend):
        # With NGB off, breaking_helper compiles as its own unreachable frame,
        # entered by an ordinary call rather than by a continuation name.
        fn = self.mod.calls_breaking_helper
        with self._capture(fn, backend=backend) as cap:
            y2 = cap(self.model, self.x2)
            y3 = cap(self.model, self.x3)
        self.assertEqual(y2, fn(self.model, self.x2))
        with open(self.artifact) as f:
            python_code = f.read()
        self.assertIn('SERVING_MODE = "installed"', python_code)
        # The helper and its own graph-break continuation, named at the break.
        line = self.mod.breaking_helper.__code__.co_firstlineno + 2
        helper = f"{self.module_name}.breaking_helper"
        cont = f"{self.module_name}.torch_dynamo_resume_in_breaking_helper_at_{line}"
        unreachable = f"\nUNREACHABLE_WITHOUT_INSTALL = {[helper, cont]!r}\n"
        self.assertIn(unreachable, python_code)
        # The capture's live cache entries would serve any call the installed
        # ones miss, so load refuses this process.
        with self.assertRaisesRegex(PrecompileError, "fresh process"):
            load(self.artifact, self.cache)
        calls = [((self.x2,), {}, y2), ((self.x3,), {}, y3)]
        self._serve_in_fresh_process(calls, mode="installed")

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_seeds_unnamed_scope_globals(self):
        # Inlining namedtuple's exec-generated __new__ roots record_helper's
        # guards at the ___unnamed_scope_<id>_c<n> key Dynamo mints for globals
        # no module owns. The key embeds an id() from the capturing process, so
        # nothing binds it in the serving process unless the install does.
        fn = self.mod.calls_record_helper
        tracer = DynamoTracer(require_no_risky_drops=False)
        with self._capture(fn, backend="eager", tracer=tracer) as cap:
            y = cap(self.model, self.x2)
            # The capture's compile guarded through a minted key, or there is
            # nothing for the install to seed.
            self.assertTrue(
                any(name.startswith(UNNAMED_SCOPE_PREFIX) for name in vars(self.mod))
            )
        with open(self.artifact) as f:
            self.assertIn('SERVING_MODE = "installed"', f.read())
        self._serve_in_fresh_process([((self.x2,), {}, y)], mode="installed")

    @skipIfCrossRef
    @parametrize("compiled", ["calls_breaking_helper", "breaking_helper"])
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_refuses_frames_compiled_before_load(self, compiled):
        # A fresh process that torch.compile'd the entry, or only a frame the
        # entry calls, holds live entries that would serve uncovered calls.
        fn = self.mod.calls_breaking_helper
        with self._capture(fn, backend="eager") as cap:
            cap(self.model, self.x2)
        script = (
            "import sys, torch\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "mod = __import__(sys.argv[4])\n"
            "x = torch.randn(2, 4)\n"
            "if sys.argv[5] == 'breaking_helper':\n"
            "    torch.compile(mod.breaking_helper, backend='eager')(x)\n"
            "else:\n"
            "    torch.compile(mod.calls_breaking_helper, backend='eager')(mod.Model(), x)\n"
            "try:\n"
            "    torch.compiler.precompile.load(sys.argv[2], sys.argv[3])\n"
            "except torch.compiler.PrecompileError as e:\n"
            "    assert 'fresh process' in str(e), e\n"
            "    print('refused', e)\n"
        )
        argv = [self.dir, self.artifact, self.cache, self.module_name, compiled]
        cmd = [sys.executable, "-c", script, *argv]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("refused", out.stdout)
        # \b keeps "breaking_helper" from matching inside "calls_breaking_helper".
        self.assertRegex(out.stdout, rf"onto \([^)]*\b{compiled}\b")

    @skipIfCrossRef
    def test_an_installed_artifact_runs_a_frames_eager_fallback_eagerly(self):
        # dispatch compiles for opaque_layers=0. Its recompile for 1 graph-breaks
        # inside a loop, so the capturing process runs every later call of it
        # eagerly. A load serves the compiled variant and runs the call it
        # misses eagerly too, rather than refusing it.
        fn = self.mod.falls_back_on_a_branch
        with self._capture(fn, backend="eager") as cap:
            compiled = cap(self.model, self.x2)
            eager = cap(self.model, self.x2, 1)
            summary = cap.summary()
        base = torch.relu(self.model.lin(self.x2)).sin().detach()
        self.assertEqual(compiled, base + 2)
        self.assertEqual(eager, base + 1)
        self.assertEqual(len(summary.eager_fallbacks), 1, summary)
        self.assertTrue(summary.eager_fallbacks[0].startswith("dispatch ("), summary)
        self.assertIn("1 eager fallback: ", str(summary))
        self.assertTrue(summary.complete, summary)
        with open(self.artifact) as f:
            self.assertIn("('dispatch', 1),  # eager fallback", f.read())
        # The capture skipped every call after the fallback; a load still serves
        # the variant after the miss.
        calls = [((self.x2,), {}, compiled), ((self.x2, 1), {}, eager)]
        self._serve_in_fresh_process(calls + calls[:1], mode="installed")

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_runs_an_entrys_eager_fallback_eagerly(self):
        # The entry compiles for opaque_layers=0 and falls back for 1. A load
        # serves its variant, runs its miss eagerly, and the eager run's callee
        # still dispatches to its own variant and refuses a miss of its own (the
        # loader's dtype miss reaches tagged_helper with a float64 input).
        fn = self.mod.falls_back_around_a_helper
        with self._capture(fn, backend="eager") as cap:
            compiled = cap(self.model, self.x2)
            eager = cap(self.model, self.x2, 1)
            summary = cap.summary()
        base = (self.x2 * 2).sin().cos()
        self.assertEqual(compiled, base + 2)
        # The entry ran eagerly; only tagged_helper's served variant adds 1.
        self.assertEqual(eager, base + 1)
        self.assertEqual(len(summary.eager_fallbacks), 1, summary)
        self.assertTrue(
            summary.eager_fallbacks[0].startswith("falls_back_around_a_helper ("),
            summary,
        )
        self.assertTrue(summary.complete, summary)
        with open(self.artifact) as f:
            code = f.read()
        self.assertIn('SERVING_MODE = "installed"', code)
        self.assertIn("('falls_back_around_a_helper', 1),  # eager fallback", code)
        calls = [((self.x2,), {}, compiled), ((self.x2, 1), {}, eager)]
        self._serve_in_fresh_process(
            calls + calls[:1], mode="installed", refused_frame="tagged_helper"
        )

    @skipIfCrossRef
    def test_a_standalone_artifact_runs_a_continuations_eager_fallback_eagerly(self):
        fn = self.mod.falls_back_after_a_break
        with self._capture(fn, backend="eager") as cap:
            compiled = cap(self.model, self.x2)
            eager = cap(self.model, self.x2, 1)
            summary = cap.summary()
        base = torch.relu(self.model.lin(self.x2)).sin().detach()
        self.assertEqual(compiled, base + 1)
        self.assertEqual(eager, base)
        self.assertEqual(len(summary.eager_fallbacks), 1, summary)
        self.assertTrue(summary.complete, summary)
        calls = [((self.x2,), {}, compiled), ((self.x2, 1), {}, eager)]
        self._serve_in_fresh_process(calls + calls[:1])

    @skipIfCrossRef
    def test_a_standalone_artifact_runs_an_entrys_eager_fallback_eagerly(self):
        # The driver rebuilds the entry with its recorded defaults to run a miss
        # eagerly, so the missed call that leaves scale to its default works.
        fn = self.mod.falls_back_in_the_entry
        with self._capture(fn, backend="eager") as cap:
            compiled = cap(self.model, self.x2)
            eager = cap(self.model, self.x2, 1)
            summary = cap.summary()
        base = (self.x2 * 2).sin()
        self.assertEqual(compiled, base + 1)
        self.assertEqual(eager, base)
        self.assertEqual(len(summary.eager_fallbacks), 1, summary)
        self.assertTrue(
            summary.eager_fallbacks[0].startswith("falls_back_in_the_entry ("), summary
        )
        self.assertTrue(summary.complete, summary)
        calls = [((self.x2,), {}, compiled), ((self.x2, 1), {}, eager)]
        # A dtype miss of the entry runs eagerly too, with both defaults.
        miss = (self.x2.double() * 2).sin()
        self._serve_in_fresh_process(calls + calls[:1], eager_miss=miss)

    @skipIfCrossRef
    def test_an_entry_dynamo_gave_up_on_at_its_first_call_is_uncovered(self):
        # Unlike a callee, it has no variant to dispatch to, so it is a coverage
        # gap: the capture is not complete. Its callee, model.forward, compiles.
        opaque = torch._dynamo.disable(lambda y: y + 0)

        def entry(model, x):
            for _ in range(1):
                x = opaque(x)
            return model(x)

        # The capture refuses it, naming the cause, before the build would.
        with self.assertRaisesRegex(
            PrecompileError, r"'entry': Dynamo gave up.*whatever require_complete"
        ):
            with self._capture(entry, backend="eager") as cap:
                cap(self.model, self.x2)
                summary = cap.summary()
        self.assertEqual(summary.uncovered_frames, ("entry",), summary)
        self.assertEqual(summary.eager_fallbacks, (), summary)
        self.assertFalse(summary.complete, summary)
        # require_complete=False does not get past it.
        tracer = DynamoTracer(require_complete=False)
        with self.assertRaisesRegex(
            PrecompileError, r"'entry': Dynamo gave up.*whatever require_complete"
        ):
            with self._capture(entry, tracer=tracer, backend="eager") as cap:
                cap(self.model, self.x2)

    def test_a_lone_entry_dynamo_gave_up_on_names_the_cause(self):
        # Nothing compiles, but the entry did run: the refusal says why rather
        # than "the callable must actually be run".
        opaque = torch._dynamo.disable(lambda y: y + 0)

        def lone(x, fail=False):
            for _ in range(1):
                x = opaque(x)
            if fail:
                raise ValueError("boom")
            return x.sin()

        with self.assertRaisesRegex(
            PrecompileError, r"'lone': Dynamo gave up.*whatever require_complete"
        ):
            with self._capture(lone, backend="eager") as cap:
                cap(self.x2)
        # Ahead of a raised call too, whose message suggests require_complete=False.
        with self.assertRaisesRegex(
            PrecompileError, r"'lone': Dynamo gave up.*whatever require_complete"
        ):
            with self._capture(lone, backend="eager") as cap:
                cap(self.x2)
                with self.assertRaisesRegex(ValueError, "boom"):
                    cap(self.x2, fail=True)
                self.assertTrue(cap.summary().capture_errors)

    @unittest.skipIf(
        sys.version_info < (3, 11),
        "a 3.10 generator frame first runs at next(), outside the capture",
    )
    def test_a_generator_entry_is_refused_naming_the_cause(self):
        # Dynamo refuses to trace a generator frame and suppresses that, so the
        # entry is flagged rather than left a plain uncovered frame.
        def gen(model, x):
            yield model(x)

        with self.assertRaisesRegex(
            PrecompileError, r"'gen': Dynamo gave up.*whatever require_complete"
        ):
            with self._capture(gen, backend="eager") as cap:
                next(cap(self.model, self.x2))
                summary = cap.summary()
        # Flagged before _compile, it still counts as a gap.
        self.assertEqual(summary.uncovered_frames, ("gen",), summary)
        self.assertFalse(summary.complete, summary)
        tracer = DynamoTracer(require_complete=False)
        with self.assertRaisesRegex(
            PrecompileError, r"'gen': Dynamo gave up.*whatever require_complete"
        ):
            with self._capture(gen, tracer=tracer, backend="eager") as cap:
                next(cap(self.model, self.x2))

    @skipIfCrossRef
    def test_a_frame_dynamo_gave_up_on_is_not_a_coverage_gap(self):
        # dispatch falls back to eager on its first call and never compiles, so
        # it holds no variant. It ran eager during capture and a load runs it
        # eager too, so it is an eager fallback rather than an uncovered frame.
        fn = self.mod.falls_back_on_a_branch
        with self._capture(fn, backend="eager") as cap:
            eager = cap(self.model, self.x2, 1)
            summary = cap.summary()
        self.assertEqual(eager, torch.relu(self.model.lin(self.x2)).sin() + 1)
        self.assertTrue(summary.complete, summary)
        self.assertNotIn("dispatch", summary.uncovered_frames)
        self.assertTrue(
            any(f.startswith("dispatch (") for f in summary.eager_fallbacks), summary
        )
        # Nothing of dispatch needs installing: it runs as plain Python.
        self._serve_in_fresh_process([((self.x2, 1), {}, eager)])

    @skipIfCrossRef
    @parametrize("backend", ["inductor", "eager"])
    def test_a_graph_calling_a_prim_imports_and_checks_it_in_a_fresh_process(
        self, backend
    ):
        fn = self.mod.reads_version
        with self._capture(fn, backend=backend) as cap:
            y = cap(self.model, self.x2)
        self.assertEqual(y, fn(self.model, self.x2))
        with open(self.artifact) as f:
            python_code = f.read()
        self.assertIn("CUSTOM_OPS = (('prims::_tensor_version', ''),)", python_code)
        self.assertIn(
            "CUSTOM_OP_MODULES = ('torch._dynamo.tensor_version_op',)", python_code
        )
        self._serve_in_fresh_process([((self.x2,), {}, y)])

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_leaves_the_global_stance_alone(self):
        # Another thread's torch.compile reads the process-global stance, so a
        # served call must refuse recompiles without setting it.
        fn = self.mod.records_stance
        with self._capture(fn, backend="eager") as cap:
            y = cap(self.model, self.x2)
        stdout = self._serve_in_fresh_process([((self.x2,), {}, y)], mode="installed")
        self.assertIn("served ['default']", stdout)

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_under_a_process_wide_stance(self):
        # Captured on x2 only; x3 is uncovered. A served call adds 1.
        fn = self.mod.tags_compiled
        with self._capture(fn, backend="eager") as cap:
            cap(self.model, self.x2)
        state = os.path.join(self.dir, "state.pt")
        saved = {
            "state_dict": self.model.state_dict(),
            "x2": self.x2,
            "x3": self.x3,
            "y2": fn(self.model, self.x2),
            "y3": fn(self.model, self.x3),
        }
        torch.save(saved, state)
        script = (
            "import sys, torch\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "mod = __import__(sys.argv[4])\n"
            "saved = torch.load(sys.argv[5])\n"
            "model = mod.Model()\n"
            "model.load_state_dict(saved['state_dict'])\n"
            "f = torch.compiler.precompile.load(sys.argv[2], sys.argv[3])\n"
            "x2, x3, y2, y3 = saved['x2'], saved['x3'], saved['y2'], saved['y3']\n"
            "refusing = [('default', {'force_backend': 'eager'}),\n"
            "            ('eager_then_compile', {}), ('aot_eager_then_compile', {}),\n"
            "            ('fail_on_recompile', {})]\n"
            "for stance, kwargs in refusing:\n"
            "    with torch.compiler.set_stance(stance, **kwargs):\n"
            "        for _ in range(2):\n"
            "            torch.testing.assert_close(f(model, x2), y2 + 1)\n"
            "            try:\n"
            "                f(model, x3)\n"
            "            except torch.compiler.PrecompileError as e:\n"
            "                assert 'no captured variant' in str(e), e\n"
            "                assert 'stance' not in str(e), e\n"
            "            else:\n"
            "                raise AssertionError(f'compiled under {stance}')\n"
            "with torch.compiler.set_stance('force_eager'):\n"
            "    torch.testing.assert_close(f(model, x2), y2)\n"
            "    torch.testing.assert_close(f(model, x3), y3)\n"
            "with torch.compiler.set_stance('eager_on_recompile'):\n"
            "    torch.testing.assert_close(f(model, x2), y2 + 1)\n"
            "    torch.testing.assert_close(f(model, x3), y3)\n"
            "print('stances ok')\n"
        )
        argv = [self.dir, self.artifact, self.cache, self.module_name, state]
        cmd = [sys.executable, "-c", script, *argv]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("stances ok", out.stdout)

    @skipIfCrossRef
    @parametrize("installed", [False, True])
    def test_frames_that_trace_no_ops_are_served_eagerly(self, installed):
        # The disabled scale() leaves its callees to Dynamo, so the registry
        # lookup reaches WeakKeyDictionary.__contains__ and __getitem__ as
        # frames of their own. They trace no ops, so Dynamo skips them, as
        # under torch.compile, and their guards on the registry's weakrefs,
        # which cannot be serialized, never reach the package.
        registry = f"{self.module_name}_registry"
        callee = "CHILD" if installed else f"{registry}.scale"
        entry = f"{self.module_name}_entry"
        sources = {
            registry: (
                "import weakref\n"
                "import torch\n\n"
                "REGISTRY = weakref.WeakKeyDictionary()\n\n"
                "class Key(torch.nn.Module):\n"
                "    pass\n\n"
                "@torch._dynamo.disable(recursive=False)\n"
                "def scale(key, x):\n"
                "    if key in REGISTRY:\n"
                "        return x * REGISTRY[key]\n"
                "    return x\n"
            ),
            entry: (
                f"import torch, {registry}\n\n"
                "class Child(torch.nn.Module):\n"
                "    def forward(self, key, x):\n"
                f"        return {registry}.scale(key, x + 0)\n\n"
                "CHILD = Child()\n\n"
                "def step(key, x):\n"
                f"    return {callee}(key, x.sin()).cos()\n"
            ),
        }
        for name, source in sources.items():
            with open(os.path.join(self.dir, name + ".py"), "w") as f:
                f.write(source)
            self.addCleanup(sys.modules.pop, name, None)
        # The directory's mtime may not move between setUp's import and these
        # writes, which would leave the import system's listing of it stale.
        importlib.invalidate_caches()
        reg = importlib.import_module(registry)
        step = importlib.import_module(entry).step
        key = reg.Key()
        reg.REGISTRY[key] = 3.0
        x = torch.randn(4)
        build = mock.patch(
            "torch._precompile._build_multigraph_artifact",
            wraps=torch._precompile._build_multigraph_artifact,
        )
        # NGB can inline Child.forward; installed capture needs it as a separate frame.
        ngb = (
            torch._dynamo.config.patch(nested_graph_breaks=False)
            if installed
            else contextlib.nullcontext()
        )
        with (
            ngb,
            build as built,
            self._capture(step, backend="eager") as cap,
        ):
            self.assertEqual(cap(key, x), x.sin().mul(3.0).cos())
            summary = cap.summary()
        self.assertTrue(summary.complete, str(summary))
        self.assertEqual(summary.bypassed, ())
        self.assertEqual(summary.risky_dropped_guards, ())
        self.assertNotIn("G['ref']", [name for _, name in summary.dropped_guards])
        # Rendered with no variants and not bypassed, so they run as plain Python.
        lookups = [
            code
            for code in built.call_args.args[0].codes
            if code.python_code.co_name in ("__contains__", "__getitem__")
        ]
        self.assertEqual(len(lookups), 2)
        for code in lookups:
            self.assertEqual((code.guarded_codes, code.bypassed), ([], False))
        with open(self.artifact) as f:
            mode = "installed" if installed else "standalone"
            self.assertIn(f'SERVING_MODE = "{mode}"', f.read())
        script = (
            "import importlib, sys, torch\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "reg = importlib.import_module(sys.argv[4])\n"
            "importlib.import_module(sys.argv[5])\n"
            "x = torch.load(sys.argv[6])\n"
            "f = torch.compiler.precompile.load(sys.argv[2], sys.argv[3])\n"
            "key = reg.Key()\n"
            "for scale in (3.0, 5.0, None):\n"
            "    if scale is None:\n"
            "        del reg.REGISTRY[key]\n"
            "        expected = x.sin().cos()\n"
            "    else:\n"
            "        reg.REGISTRY[key] = scale\n"
            "        expected = x.sin().mul(scale).cos()\n"
            "    torch.testing.assert_close(f(key, x), expected)\n"
            "print('served')\n"
        )
        x_path = os.path.join(self.dir, "x.pt")
        torch.save(x, x_path)
        argv = [self.dir, self.artifact, self.cache, registry, entry, x_path]
        cmd = [sys.executable, "-c", script, *argv]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("served", out.stdout)

    @skipIfCrossRef
    def test_only_graphless_callees_that_lose_a_guard_are_served_eagerly(self):
        # The filter drops every guard on FACTOR. factor() traces no ops and
        # is not bypassed, so the drop alone empties it; mul() traces an op and
        # the entry is what the artifact serves, so both keep their variants.
        # Dynamo skips a frame that traces no ops, under a capture as under
        # torch.compile, unless its locals hold an nn.Module class, which is
        # why factor() binds one.
        from torch._dynamo.precompile_package import default_guard_filter_fn

        def drop_factor(entries):
            keep = default_guard_filter_fn(entries)
            return [k and "FACTOR" not in e.name for k, e in zip(keep, entries)]

        name = f"{self.module_name}_factor"
        with open(os.path.join(self.dir, name + ".py"), "w") as f:
            f.write(
                "import torch\n\nFACTOR = 2\n\n"
                "def factor(module, n):\n"
                "    kind = torch.nn.Module\n"
                "    return FACTOR * n\n\n"
                "def mul(x):\n    return x * FACTOR\n\n"
                "@torch._dynamo.disable(recursive=False)\n"
                "def scale(x):\n    return mul(x) * factor(torch.nn.Module(), 3)\n\n"
                "def step(x):\n    return scale(x.sin())\n"
            )
        self.addCleanup(sys.modules.pop, name, None)
        importlib.invalidate_caches()
        mod = importlib.import_module(name)
        tracer = DynamoTracer(
            guard_filter_fn=drop_factor,
            require_complete=False,
            require_no_risky_drops=False,
        )
        build = mock.patch(
            "torch._precompile._build_multigraph_artifact",
            wraps=torch._precompile._build_multigraph_artifact,
        )
        rendered = {}
        for fn, args in (
            (mod.step, (torch.randn(4),)),
            (mod.factor, (torch.nn.Module(), 3)),
        ):
            self.artifact = os.path.join(self.dir, f"{fn.__name__}.py")
            with build as built:
                with self._capture(fn, tracer=tracer, backend="eager") as cap:
                    cap(*args)
                    summary = cap.summary()
            codes = built.call_args.args[0].codes
            rendered[fn.__name__] = {c.python_code.co_name: c for c in codes}
            self.assertIn(
                ("CONSTANT_MATCH", "G['FACTOR']"), summary.risky_dropped_guards
            )
            kept_n = ("CONSTANT_MATCH", "n") in summary.kept_guards
            self.assertEqual(kept_n, fn is mod.factor)
        factor, mul = rendered["step"]["factor"], rendered["step"]["mul"]
        self.assertEqual((factor.guarded_codes, factor.bypassed), ([], False))
        self.assertTrue(mul.guarded_codes)
        self.assertTrue(rendered["factor"]["factor"].guarded_codes)

    @skipIfCrossRef
    @torch._dynamo.config.patch(install_free_tensors=True)
    def test_a_callee_whose_graph_holds_parameters_stays_bypassed(self):
        # install_free_tensors makes apply()'s graph hold LIN's parameter as an
        # attribute, so output_graph bypasses it before it registers a backend
        # graph. It traced ops, so it must stay bypassed, not run eagerly.
        name = f"{self.module_name}_params"
        with open(os.path.join(self.dir, name + ".py"), "w") as f:
            f.write(
                "import torch\n\n"
                "class Scale(torch.nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.w = torch.nn.Parameter(torch.ones(4))\n\n"
                "    def forward(self, x):\n        return x * self.w\n\n"
                "LIN = Scale()\n\n"
                "def apply(x):\n    return LIN(x)\n\n"
                "@torch._dynamo.disable(recursive=False)\n"
                "def scale(x):\n    return apply(x)\n\n"
                "def step(x):\n    return scale(x.sin())\n"
            )
        self.addCleanup(sys.modules.pop, name, None)
        importlib.invalidate_caches()
        mod = importlib.import_module(name)
        tracer = DynamoTracer(require_complete=False)
        with self._capture(mod.step, tracer=tracer, backend="eager") as cap:
            cap(torch.randn(4))
            summary = cap.summary()
        self.assertEqual(summary.bypassed, ("apply",))
        self.assertFalse(summary.complete)

    @skipIfCrossRef
    def test_a_risky_drop_only_in_an_eager_frame_is_not_reported(self):
        # Both frames drop G['op'], a function whose globals no importable
        # module owns, so its CLOSURE_MATCH cannot be saved. The graphless
        # lookup() reads an aliased op, a risky drop, but is served eagerly;
        # step() reads a def of that name from its own file, a harmless drop.
        from torch._dynamo.eval_frame import _RefuseRecompileCallback
        from torch._dynamo.package import CompilePackage
        from torch._dynamo.utils import counters

        names = [f"{self.module_name}_{n}" for n in ("lookup", "step")]
        sources = (
            "import torch\n\n"
            "def _double(module, n):\n    return 2 * n\n\n"
            "op = type(_double)(_double.__code__, {'__builtins__': __builtins__})\n\n"
            "def lookup(module, n):\n    return op(module, n)\n\n"
            "@torch._dynamo.disable(recursive=False)\n"
            "def scale(x):\n    return x * lookup(torch.nn.Module(), 3)\n",
            f"import {names[0]}\n\n"
            "def op(x):\n    return x + 1\n\n"
            "op = type(op)(op.__code__, {'__builtins__': __builtins__})\n\n"
            f"def step(x):\n    return {names[0]}.scale(op(x.sin()))\n",
        )
        for name, source in zip(names, sources):
            with open(os.path.join(self.dir, name + ".py"), "w") as f:
                f.write(source)
            self.addCleanup(sys.modules.pop, name, None)
        importlib.invalidate_caches()
        step = importlib.import_module(names[1]).step
        tracer = DynamoTracer(require_no_risky_drops=True)
        build = mock.patch(
            "torch._precompile._build_multigraph_artifact",
            wraps=torch._precompile._build_multigraph_artifact,
        )
        with build as built, self._capture(step, tracer=tracer, backend="eager") as cap:
            cap(torch.randn(4))
            summary = cap.summary()
        codes = {c.python_code.co_name: c for c in built.call_args.args[0].codes}
        lookup = codes["lookup"]
        self.assertEqual((lookup.guarded_codes, lookup.bypassed), ([], False))
        self.assertIn(("CLOSURE_MATCH", "G['op']"), summary.dropped_guards)
        self.assertEqual(summary.risky_dropped_guards, ())
        # Installed with a refusing callback, as an installed artifact is,
        # lookup() runs its inlined callee _double() as plain Python too: that
        # frame takes a module and has no entry, so the callback would refuse it.
        torch._dynamo.reset()
        package = CompilePackage(step, built.call_args.args[0])
        package.install(built.call_args.args[1])
        self.addCleanup(package.uninstall)
        context = torch._dynamo.optimize("eager")
        context.callback = _RefuseRecompileCallback(context.callback)
        served = context(sys.modules[names[0]].lookup)
        self.assertEqual(served(torch.nn.Module(), 3), 6)
        # The skip is process-global and shared: while either of two packages
        # that skip lookup() is installed, an unrelated compile reaching it as
        # a frame never enters Dynamo, and after both uninstall it does.
        other = CompilePackage(step, built.call_args.args[0])
        other.install(built.call_args.args[1])
        self.addCleanup(other.uninstall)
        lookup_fn = torch.compile(sys.modules[names[0]].lookup, backend="eager")
        for uninstall, compiles in ((None, False), (package, False), (other, True)):
            if uninstall is not None:
                uninstall.uninstall()
            counters.clear()
            self.assertEqual(lookup_fn(torch.nn.Module(), 3), 6)
            self.assertEqual(counters["frames"]["total"] > 0, compiles)

    @skipIfCrossRef
    def test_a_lossy_graphless_frame_that_falls_back_is_not_an_eager_fallback(self):
        # lookup() holds no graph and drops G['op'], so the capture serves it as
        # plain Python. Its recompile for k=1 then graph-breaks in a loop, which
        # flags it, but a frame served as plain Python has no variant to miss.
        # It binds an nn.Module class so that Dynamo compiles it at all: a
        # frame that traces no ops is skipped otherwise, as under torch.compile.
        name = f"{self.module_name}_lossy_fallback"
        with open(os.path.join(self.dir, name + ".py"), "w") as f:
            f.write(
                "import torch\n\n"
                "def _double(module, n):\n    return 2 * n\n\n"
                "op = type(_double)(_double.__code__, {'__builtins__': __builtins__})\n\n"
                "@torch._dynamo.disable\n"
                "def opaque():\n    pass\n\n"
                "def lookup(module, n, k):\n"
                "    kind = torch.nn.Module\n"
                "    for _ in range(k):\n        opaque()\n"
                "    return op(module, n)\n\n"
                "@torch._dynamo.disable(recursive=False)\n"
                "def scale(x, k):\n    return x * lookup(torch.nn.Module(), 3, k)\n\n"
                "def step(x, k=0):\n    return scale(x.sin(), k)\n"
            )
        self.addCleanup(sys.modules.pop, name, None)
        importlib.invalidate_caches()
        mod = importlib.import_module(name)
        tracer = DynamoTracer(require_no_risky_drops=False)
        build = mock.patch(
            "torch._precompile._build_multigraph_artifact",
            wraps=torch._precompile._build_multigraph_artifact,
        )
        x = torch.randn(4)
        capturing = self._capture(mod.step, tracer=tracer, backend="eager")
        with build as built, capturing as cap:
            self.assertEqual(cap(x, 0), x.sin() * 6)
            self.assertEqual(cap(x, 1), x.sin() * 6)
            summary = cap.summary()
        # lookup() is not reported. The op it calls runs as a frame of its own
        # once lookup() has fallen back; it traces no ops, so Dynamo skips it.
        self.assertEqual(len(summary.eager_fallbacks), 1, summary)
        self.assertTrue(summary.eager_fallbacks[0].startswith("_double ("), summary)
        self.assertNotIn("lookup", summary.uncovered_frames, summary)
        codes = {c.python_code.co_name: c for c in built.call_args.args[0].codes}
        lookup = codes["lookup"]
        self.assertEqual((lookup.guarded_codes, lookup.skip_recursive), ([], True))
        self.assertFalse(lookup.eager_fallback)

    @skipIfCrossRef
    @parametrize("caching_precompile", [False, True])
    @parametrize("backend", ["eager", "aot_eager"])
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_can_opt_into_serve_time_compiles(
        self, caching_precompile, backend
    ):
        # Captured on x2 only; x3 is uncovered. A compiled call adds 1.
        fn = self.mod.tags_compiled
        with self._capture(fn, backend=backend) as cap:
            cap(self.model, self.x2)
        state = os.path.join(self.dir, "state.pt")
        saved = {
            "state_dict": self.model.state_dict(),
            "x2": self.x2,
            "x3": self.x3,
            "y2": fn(self.model, self.x2),
            "y3": fn(self.model, self.x3),
        }
        torch.save(saved, state)
        script = (
            "import sys, torch\n"
            "from torch._dynamo.utils import _compilation_metrics as metrics\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "mod = __import__(sys.argv[4])\n"
            "saved = torch.load(sys.argv[5])\n"
            "model = mod.Model()\n"
            "model.load_state_dict(saved['state_dict'])\n"
            "from torch._dynamo.package import DynamoCache\n"
            "touched = []\n"
            "DynamoCache.load = DynamoCache.record_package = touched.append\n"
            "f = torch.compiler.precompile.load(\n"
            "    sys.argv[2], sys.argv[3], allow_serve_time_compiles=True\n"
            ")\n"
            "assert f.installed\n"
            "x2, x3, y2, y3 = saved['x2'], saved['x3'], saved['y2'], saved['y3']\n"
            "torch.testing.assert_close(f(model, x2), y2 + 1)\n"
            "assert not metrics, 'a covered call compiled'\n"
            "torch.testing.assert_close(f(model, x3), y3 + 1)\n"
            "compiled = {m.co_name for m in metrics}\n"
            "# The graph-break child frame missed its captured variant too.\n"
            "assert {'tags_compiled', 'breaking_helper'} <= compiled, compiled\n"
            "aot = torch._dynamo.utils.counters['aot_autograd']['total']\n"
            "assert (aot > 0) == (sys.argv[6] == 'aot_eager'), aot\n"
            "compiles = len(metrics)\n"
            "torch.testing.assert_close(f(model, x3), y3 + 1)\n"
            "assert len(metrics) == compiles, 'the serve-time compile was not reused'\n"
            "assert not touched, f'the Dynamo cache was used: {touched}'\n"
            "with torch.compiler.set_stance('force_eager'):\n"
            "    x4 = torch.randn(4, 4)\n"
            "    torch.testing.assert_close(f(model, x4), mod.tags_compiled(model, x4))\n"
            "assert len(metrics) == compiles, 'compiled under force_eager'\n"
            "with torch.compiler.set_stance('fail_on_recompile'):\n"
            "    try:\n"
            "        f(model, torch.randn(5, 4))\n"
            "    except RuntimeError as e:\n"
            "        assert 'Failed on the following precompiled guards' in str(e), e\n"
            "    else:\n"
            "        raise AssertionError('compiled under fail_on_recompile')\n"
            "print('compiled at serve time')\n"
        )
        script = (
            "import torch\n"
            "with torch._dynamo.config.patch(nested_graph_breaks=False):\n"
        ) + textwrap.indent(script, "    ")
        argv = [self.dir, self.artifact, self.cache, self.module_name, state, backend]
        cmd = [sys.executable, "-c", script, *argv]
        env = {**os.environ, "TORCH_CACHING_PRECOMPILE": str(int(caching_precompile))}
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("compiled at serve time", out.stdout)

    @skipIfCrossRef
    @parametrize("given", ["options", "mode"])
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_serve_time_compiles_take_the_capture_options(self, given):
        from torch._inductor import list_mode_options
        from torch._precompile import _parse_artifact_metadata

        if given == "options":
            kwargs = {"options": {"max_autotune_gemm_backends": "ATEN"}}
            expected = kwargs["options"]
        else:
            # The artifact records the mode's expansion, not the mode's name.
            kwargs = {"mode": "max-autotune-no-cudagraphs"}
            expected = list_mode_options(kwargs["mode"])
        # The CUDA graph settings the capture's compiles ran under are recorded
        # beside its options. Here they come from the ambient config, and
        # cudagraph_trees is not the loading process's default.
        settings = {"triton.cudagraphs": False, "triton.cudagraph_trees": False}
        expected = {**settings, **expected}
        with (
            torch.no_grad(),
            torch._inductor.config.patch(settings),
            self._capture(self.mod.tags_compiled, **kwargs) as cap,
        ):
            cap(self.model, self.x2)
        with open(self.artifact) as f:
            recorded = _parse_artifact_metadata(f.read())["BACKEND_OPTIONS"]
        self.assertEqual(recorded, expected)
        script = (
            "import ast, sys, torch\n"
            "from torch._inductor import compile_fx\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "mod = __import__(sys.argv[4])\n"
            "patches = []\n"
            "real_compile_fx = compile_fx.compile_fx\n"
            "def spy(*args, **kwargs):\n"
            "    patches.append(kwargs.get('config_patches') or {})\n"
            "    return real_compile_fx(*args, **kwargs)\n"
            "compile_fx.compile_fx = spy\n"
            "f = torch.compiler.precompile.load(\n"
            "    sys.argv[2], sys.argv[3], allow_serve_time_compiles=True\n"
            ")\n"
            "with torch.no_grad():\n"
            "    f(mod.Model(), torch.randn(2, 4))\n"
            "    assert not patches, patches\n"
            "    f(mod.Model(), torch.randn(3, 4))\n"
            "options = ast.literal_eval(sys.argv[5])\n"
            "assert any(p.items() >= options.items() for p in patches), patches\n"
            "print('compiled with the capture options')\n"
        )
        argv = [self.dir, self.artifact, self.cache, self.module_name, repr(expected)]
        cmd = [sys.executable, "-c", script, *argv]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("compiled with the capture options", out.stdout)

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_serve_time_compiles_refuse_options_without_a_literal_form(self):
        from torch._precompile import _parse_artifact_metadata

        options = {"post_grad_custom_post_pass": _NoOpPostGradPass()}
        with self._capture(self.mod.tags_compiled, options=options) as cap:
            y = cap(self.model, self.x2)
        with open(self.artifact) as f:
            self.assertIsNone(_parse_artifact_metadata(f.read())["BACKEND_OPTIONS"])
        with self.assertRaisesRegex(PrecompileError, "not all Python literals"):
            load(self.artifact, self.cache, allow_serve_time_compiles=True)
        # The remedy the error names: without the flag the artifact still serves.
        self._serve_in_fresh_process([((self.x2,), {}, y)], mode="installed")

    def test_a_standalone_artifact_refuses_serve_time_compiles(self):
        with self._capture(self.mod.single, backend="eager") as cap:
            cap(self.model, self.x2)
        with self.assertRaisesRegex(PrecompileError, "only to an installed artifact"):
            load(self.artifact, self.cache, allow_serve_time_compiles=True)

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_without_the_flag_default_refuses_it(self):
        with self._capture(self.mod.calls_breaking_helper, backend="eager") as cap:
            cap(self.model, self.x2)
        with open(self.artifact, newline="") as f:
            python_code = f.read()
        default = "\n_ALLOW_SERVE_TIME_COMPILES = False\n"
        self.assertIn(default, python_code)
        python_code = python_code.replace(default, "\n")
        with open(self.artifact, "w", newline="") as f:
            f.write(python_code)
        cache = torch.load(self.cache, weights_only=True)
        cache["code_hash"] = hashlib.sha256(python_code.encode()).hexdigest()
        torch.save(cache, self.cache)
        with self.assertRaisesRegex(PrecompileError, "predates the flag"):
            load(self.artifact, self.cache, allow_serve_time_compiles=True)

    @parametrize(
        "line,allow,msg",
        [
            ("_ALLOW_SERVE_TIME_COMPILES = True", False, "something other than False"),
            ("_ALLOW_SERVE_TIME_COMPILES = False  # edited", True, "not in the form"),
        ],
    )
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_with_an_edited_flag_line_refuses_to_load(
        self, line, allow, msg
    ):
        with self._capture(self.mod.calls_breaking_helper, backend="eager") as cap:
            cap(self.model, self.x2)
        with open(self.artifact, newline="") as f:
            python_code = f.read()
        default = "\n_ALLOW_SERVE_TIME_COMPILES = False\n"
        self.assertIn(default, python_code)
        python_code = python_code.replace(default, f"\n{line}\n")
        with open(self.artifact, "w", newline="") as f:
            f.write(python_code)
        cache = torch.load(self.cache, weights_only=True)
        cache["code_hash"] = hashlib.sha256(python_code.encode()).hexdigest()
        torch.save(cache, self.cache)
        with self.assertRaisesRegex(PrecompileError, msg):
            load(self.artifact, self.cache, allow_serve_time_compiles=allow)

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_refuses_to_load_with_dynamo_disabled(self):
        fn = self.mod.calls_breaking_helper
        with self._capture(fn, backend="eager") as cap:
            cap(self.model, self.x2)
        script = (
            "import sys, torch\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "try:\n"
            "    torch.compiler.precompile.load(sys.argv[2], sys.argv[3])\n"
            "except torch.compiler.PrecompileError as e:\n"
            "    assert 'disabled in this process' in str(e), e\n"
            "    assert 'source' not in str(e), e\n"
            "    print('refused')\n"
        )
        argv = [self.dir, self.artifact, self.cache]
        env = {**os.environ, "TORCHDYNAMO_DISABLE": "1"}
        cmd = [sys.executable, "-c", script, *argv]
        out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("refused", out.stdout)

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_refuses_to_load_with_compiled_autograd(self):
        fn = self.mod.calls_breaking_helper
        with self._capture(fn, backend="eager") as cap:
            cap(self.model, self.x2)
        script = (
            "import sys, torch\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "torch._dynamo.config.compiled_autograd = True\n"
            "try:\n"
            "    torch.compiler.precompile.load(sys.argv[2], sys.argv[3])\n"
            "except torch.compiler.PrecompileError as e:\n"
            "    assert 'compiled_autograd enabled' in str(e), e\n"
            "    print('refused')\n"
        )
        cmd = [sys.executable, "-c", script, self.dir, self.artifact, self.cache]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("refused", out.stdout)

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_refuses_changed_source_at_load(self):
        fn = self.mod.calls_breaking_helper
        with self._capture(fn, backend="eager") as cap:
            cap(self.model, self.x2)
        path = os.path.join(self.dir, self.module_name + ".py")
        with open(path, "w") as f:
            f.write(_GOLDEN_MODULE.replace("y.sin()", "y.sin() * 1"))
        script = (
            "import sys, torch\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "try:\n"
            "    torch.compiler.precompile.load(sys.argv[2], sys.argv[3])\n"
            "except torch.compiler.PrecompileError as e:\n"
            "    assert 'Source code changes detected' in str(e), e\n"
            "    print('refused')\n"
        )
        argv = [self.dir, self.artifact, self.cache]
        out = subprocess.run(
            [sys.executable, "-c", script, *argv],
            capture_output=True,
            text=True,
            timeout=900,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("refused", out.stdout)

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_artifact_passes_the_models_own_errors_through(self):
        # Only Dynamo's fail_on_recompile refusal becomes a PrecompileError; a
        # RuntimeError the served model raises on a covered call is its own.
        fn = self.mod.raises_on_request
        with self._capture(fn, backend="eager") as cap:
            cap(self.model, self.x2)
        script = (
            "import sys, torch\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "mod = __import__(sys.argv[4])\n"
            "f = torch.compiler.precompile.load(sys.argv[2], sys.argv[3])\n"
            "assert f.installed\n"
            "mod.RAISE.append(True)\n"
            "try:\n"
            "    f(mod.Model(), torch.randn(2, 4))\n"
            "except torch.compiler.PrecompileError as e:\n"
            "    raise AssertionError(e) from None\n"
            "except RuntimeError as e:\n"
            "    assert str(e) == 'raised by the served model', e\n"
            "    print('passed through')\n"
        )
        argv = [self.dir, self.artifact, self.cache, self.module_name]
        out = subprocess.run(
            [sys.executable, "-c", script, *argv],
            capture_output=True,
            text=True,
            timeout=900,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("passed through", out.stdout)

    def _compiles_see(self, key):
        # Appends torch._inductor.config's key as each Dynamo compile starts.
        from torch._dynamo import callback

        seen = []

        def record(args):
            if args.callback_trigger == callback.CallbackTrigger.DYNAMO:
                seen.append(operator.attrgetter(key)(torch._inductor.config))

        callback.on_compile_start(record)
        self.addCleanup(callback.callback_handler.remove_start_callback, record)
        return seen

    @parametrize("setting", ["cudagraph_trees", "cudagraphs"])
    def test_a_capture_holds_a_cudagraph_setting_to_the_value_it_records(self, setting):
        key = f"triton.{setting}"
        seen = self._compiles_see(key)
        # Read when capture() is called, here from the ambient config: nothing
        # but the session holds the captured calls to it.
        with torch._inductor.config.patch({key: False}):
            session = self._capture(self.mod.single)
        with session as cap:
            with torch._inductor.config.patch({key: True}):
                cap(self.model, self.x2)
        self.assertEqual(seen, [False])
        with open(self.artifact) as artifact:
            meta = _parse_artifact_metadata(artifact.read())
        records = meta["CUDAGRAPH_CONFIG"].values()
        self.assertEqual([r[key] for r in records], [False])

    @parametrize("partition,capturable", [(True, True), (False, True), (False, False)])
    def test_a_float_argument_stays_dynamic_unless_graph_partition_is_off(
        self, partition, capturable
    ):
        traced = self._compiles_see("triton.cudagraphs")
        options = {"triton.cudagraphs": True, "graph_partition": partition}
        # capture() asks once whether this process can run CUDA graphs at all.
        available = "torch._dynamo.precompile_package._graph_capture_available"
        with mock.patch(available, return_value=capturable):
            session = self._capture(self.mod.scaled, options=options)
        with session as cap:
            for scale in (1.0, 2.0, 3.0):
                cap(self.model, self.x2, scale)
        # Dynamo traces under the ambient config (CUDA graphs off), as under
        # torch.compile, unless the graphs are unpartitioned and could run as
        # CUDA graphs here.
        specialized = capturable and not partition
        self.assertEqual(set(traced), {specialized})
        # The second value recompiles with scale as a dynamic input, which covers
        # the third; specialized, each value is its own variant.
        self.assertEqual(len(traced), 3 if specialized else 2)

    def test_a_graph_compiled_without_cudagraphs_loads_with_the_flag_on(self):
        # Load post-compiles the graphs under the artifact's CUDAGRAPH_CONFIG,
        # not the loading process's triton.cudagraphs, so nothing is skipped.
        from torch._dynamo.utils import counters

        single = self.mod.single
        with torch._inductor.config.patch({"triton.cudagraphs": False}):
            with self._capture(single) as cap:
                y = cap(self.model, self.x2)
        counters.clear()
        flags = {"triton.cudagraphs": True, "triton.cudagraph_or_error": True}
        with torch._inductor.config.patch(flags):
            f = load(self.artifact, self.cache)
            self.assertEqual(f(self.model, self.x2), y)
        self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

    @parametrize("backend", ["inductor", "eager"])
    def test_a_single_graph_serves_in_process(self, backend):
        single = self.mod.single
        with self._capture(single, backend=backend) as cap:
            y = cap(self.model, self.x2)
        self.assertEqual(y, single(self.model, self.x2))
        # The graph did not compile for CUDA graphs; an eager capture has none to
        # wrap.
        trees = torch._inductor.config.triton.cudagraph_trees
        record = {"triton.cudagraphs": False, "triton.cudagraph_trees": trees}
        records = [] if backend == "eager" else [record]
        with open(self.artifact) as artifact:
            meta = _parse_artifact_metadata(artifact.read())
        self.assertEqual(list(meta["CUDAGRAPH_CONFIG"].values()), records)
        f = load(self.artifact, self.cache)
        self.assertIsInstance(f, PrecompiledRunnable)
        self.assertFalse(f.installed)
        self.assertEqual(f(self.model, self.x2), y)
        other = self.mod.Model()
        self.assertEqual(f(other, self.x2), single(other, self.x2))
        with f:
            pass
        f.unload()
        # No compiler behind a standalone artifact: an uncovered call raises.
        with self.assertRaisesRegex(PrecompileError, "no captured variant"):
            f(self.model, self.x3)

    @skipIfCrossRef
    @parametrize("backend", ["inductor", "eager"])
    def test_training_step_grads_match_eager_in_a_fresh_process(self, backend):
        expected = self.mod.Model()
        expected.load_state_dict(self.model.state_dict())
        expected(self.x2).sum().backward()
        grads = {n: p.grad for n, p in expected.named_parameters()}
        state = {k: v.clone() for k, v in self.model.state_dict().items()}
        with self._capture(self.mod.train_step, backend=backend) as cap:
            self.assertIsNone(cap(self.model, self.x2))
        self.assertEqual(self.model.lin.weight.grad, grads["lin.weight"])
        self.model.load_state_dict(state)
        self._serve_in_fresh_process([((self.x2,), {}, None)], grads)

    _CUSTOM_BACKENDS = [
        "aot_eager",
        "output_code_backend",
        "aot_module_backend",
        "self_serializing_backend",
        "self_serializing_aot_backend",
    ]

    @skipIfCrossRef
    @parametrize("backend", _CUSTOM_BACKENDS)
    def test_a_custom_backend_is_served_in_a_fresh_process(self, backend):
        # A registered name, AOTAutograd backends whose compiler returns an
        # OutputCode (aot_autograd(...) and a function calling
        # aot_module_simplified), and backends that return a SerializableCallable,
        # the last after compiling the graph through AOTAutograd too.
        step = self.mod.step
        with self._capture(step, backend=getattr(self.mod, backend, backend)) as cap:
            y2 = cap(self.model, self.x2, scale=2.0)
            y3 = cap(self.model, self.x3)
        self.assertEqual(y2, step(self.model, self.x2, scale=2.0))
        self.assertEqual(y3, step(self.model, self.x3))
        # A function is recorded under its qualified name and another callable
        # under its type's.
        recorded = {
            "aot_eager": "aot_eager",
            "output_code_backend": "torch._dynamo.backends.common.AotAutograd",
        }
        name = recorded.get(backend, f"{self.module_name}.{backend}")
        with open(self.artifact) as f:
            self.assertIn(f"\nBACKEND = {name!r}\n", f.read())
        # python_code holds the graphs. Only an "inductor" capture also ships
        # them in the cache bundle, where load() would unpack them to disk.
        bundle = torch.load(self.cache, weights_only=True)["artifact"]
        self.assertNotIn("aot_autograd", CacheArtifactManager.deserialize(bundle))
        calls = [((self.x2,), {"scale": 2.0}, y2), ((self.x3,), {}, y3)]
        stdout = self._serve_in_fresh_process(calls)
        if backend != "aot_eager":
            # The serving process ran what the backend returned, each call's
            # two graphs, and compiled nothing.
            ran = "ran callable" if "self_serializing" in backend else "ran"
            self.assertIn(f"backend events {[ran] * 4}", stdout)

    @skipIfCrossRef
    @parametrize("backend", ["aot_eager", "output_code_backend"])
    def test_a_custom_backend_captures_a_specialize_on_recompile(self, backend):
        # A call that meets a specialize_on check compiles its graph a second
        # time under the same backend id.
        single = self.mod.single
        calls = []
        with self._capture(single, backend=getattr(self.mod, backend, backend)) as cap:
            for x in (self.x3, self.x2):
                marked = x.clone()
                mark_dynamic(marked, 0, specialize_on=[self.mod.is_two])
                calls.append(((x,), {}, cap(self.model, marked)))
                self.assertEqual(calls[-1][2], single(self.model, x))
        self._serve_in_fresh_process(calls)

    @skipIfCrossRef
    @parametrize("backend", ["aot_eager", "output_code_backend"])
    def test_a_custom_aot_backend_serves_its_backward(self, backend):
        expected = self.mod.Model()
        expected.load_state_dict(self.model.state_dict())
        expected(self.x2).sum().backward()
        grads = {n: p.grad for n, p in expected.named_parameters()}
        train_step = self.mod.train_step
        with self._capture(
            train_step, backend=getattr(self.mod, backend, backend)
        ) as cap:
            self.assertIsNone(cap(self.model, self.x2))
        self.assertEqual(self.model.lin.weight.grad, grads["lin.weight"])
        stdout = self._serve_in_fresh_process([((self.x2,), {}, None)], grads)
        if backend != "aot_eager":
            # The saved forward and backward ran, and nothing compiled.
            self.assertIn(f"backend events {['ran'] * 2}", stdout)

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_a_custom_backend_serves_installed_and_refuses_serve_time_compiles(self):
        fn = self.mod.calls_breaking_helper
        with self._capture(fn, backend=self.mod.output_code_backend) as cap:
            y = cap(self.model, self.x2)
        with open(self.artifact) as f:
            self.assertIn('SERVING_MODE = "installed"', f.read())
        # Only a registered name tells the loading process what to compile with.
        with self.assertRaisesRegex(PrecompileError, "AotAutograd' is not registered"):
            load(self.artifact, self.cache, allow_serve_time_compiles=True)
        stdout = self._serve_in_fresh_process([((self.x2,), {}, y)], mode="installed")
        # The entry and the helper, each up to its break and after it.
        self.assertIn(f"backend events {['ran'] * 4}", stdout)

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_a_custom_backend_takes_options_like_torch_compile(self):
        from torch._dynamo.backends import registry
        from torch._precompile import _parse_artifact_metadata

        name = f"options_backend_{self.module_name}"
        registry.register_backend(self.mod.options_backend, name=name)
        tables = (registry._BACKENDS, registry._COMPILER_FNS, registry._BACKEND_TAGS)
        for table in tables:
            self.addCleanup(table.pop, name)
        options = {"acme.level": 3}
        fn = self.mod.calls_breaking_helper
        with self._capture(fn, backend=name, options=options) as cap:
            cap(self.model, self.x2)
        self.assertIn(options, self.mod.BACKEND_EVENTS)
        with open(self.artifact) as f:
            recorded = _parse_artifact_metadata(f.read())["BACKEND_OPTIONS"]
        self.assertEqual(recorded, options)
        # A covered call runs what was saved; an uncovered one compiles with the
        # backend, which is given the capture's options again.
        script = (
            "import ast, sys, torch\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "mod = __import__(sys.argv[4])\n"
            "torch._dynamo.register_backend(mod.options_backend, name=sys.argv[5])\n"
            "f = torch.compiler.precompile.load(\n"
            "    sys.argv[2], sys.argv[3], allow_serve_time_compiles=True\n"
            ")\n"
            "f(mod.Model(), torch.randn(2, 4))\n"
            "assert mod.BACKEND_EVENTS == ['ran'] * 4, mod.BACKEND_EVENTS\n"
            "f(mod.Model(), torch.randn(3, 4))\n"
            "options = ast.literal_eval(sys.argv[6])\n"
            "assert options in mod.BACKEND_EVENTS, mod.BACKEND_EVENTS\n"
            "print('compiled with the capture options')\n"
        )
        argv = [self.dir, self.artifact, self.cache, self.module_name, name]
        cmd = [sys.executable, "-c", script, *argv, repr(options)]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("compiled with the capture options", out.stdout)

    def test_a_custom_backend_that_cannot_be_saved_is_refused(self):
        single = self.mod.single
        with self.assertRaisesRegex(
            PrecompileError, "has to compile through AOTAutograd"
        ):
            with self._capture(single, backend=self.mod.bare_callable_backend) as cap:
                cap(self.model, self.x2)
        self.assertFalse(os.path.exists(self.artifact))
        # The cache saves the OutputCode a compiler returns, not a wrapper of it.
        for name in ("bare_callable_aot", "wrapped_fw", "wrapped_bw"):
            fn = self.mod.train_step if name == "wrapped_bw" else single
            backend = getattr(self.mod, f"{name}_backend")
            with self.assertRaisesRegex(BackendCompilerFailed, "return an OutputCode"):
                with self._capture(fn, backend=backend) as cap:
                    cap(self.model, self.x2)
            self.assertFalse(os.path.exists(self.artifact))
        # The AOTAutograd graph alone is not what a wrapping backend compiled.
        for name in ("wrapping", "functools_wraps", "disabled_wraps"):
            backend = getattr(self.mod, f"{name}_backend")
            with self.assertRaisesRegex(PrecompileError, "returned another callable"):
                with self._capture(single, backend=backend) as cap:
                    cap(self.model, self.x2)
            self.assertFalse(os.path.exists(self.artifact))

    def test_inductor_graphs_are_saved_only_for_the_inductor_backend(self):
        single = self.mod.single
        bundled = BundledAOTAutogradSerializableCallable

        def returns_another(gm, xs):
            compile_fx(gm, xs)
            return GraphModuleSerializableCallable(gm)

        # Backends that lower with Inductor after work of their own. The last
        # three return a SerializableCallable: Inductor's graph, the same over
        # a copy of the graph that AOTAutograd files under no backend id, and
        # another callable.
        for backend in (
            lambda gm, xs: compile_fx(gm, xs),
            lambda gm, xs: bundled(compile_fx(gm, xs)),
            lambda gm, xs: bundled(compile_fx(torch.fx.GraphModule(gm, gm.graph), xs)),
            returns_another,
        ):
            with self.assertRaisesRegex(
                PrecompileError, "with Inductor, which precompile"
            ):
                with self._capture(single, backend=backend) as cap:
                    cap(self.model, self.x2)
            self.assertFalse(os.path.exists(self.artifact))

    def test_a_dynamo_capture_validates_backend_like_torch_compile(self):
        single = self.mod.single
        with self.assertRaisesRegex(InvalidBackend, "Invalid backend: 'nope'"):
            self._capture(single, backend="nope")
        with self.assertRaisesRegex(TypeError, "registered backend name or a callable"):
            self._capture(single, backend=3)
        with self.assertRaisesRegex(ValueError, "backend='aot_eager' takes neither"):
            self._capture(single, backend="aot_eager", mode="reduce-overhead")
        # One trace has no backend to hand its graph to.
        make_fx = MakeFxTracer()
        for backend in ("aot_eager", self.mod.output_code_backend):
            with self.assertRaisesRegex(ValueError, "must be 'inductor' or 'eager'"):
                self._capture(single, backend=backend, tracer=make_fx)

    @contextlib.contextmanager
    def _cold_bundled_autotune_cache(self):
        from torch._inductor.runtime.autotune_cache import (
            _AutotuneCacheBundlerImpl as Bundler,
        )
        from torch._inductor.utils import fresh_cache

        cold = mock.Mock()
        cold.get.return_value = None
        # Without Triton the bundler has no backend hash and fails before it
        # reaches the one-bundle check.
        with (
            fresh_cache(),
            torch._inductor.config.patch(bundled_autotune_remote_cache=True),
            mock.patch(
                "torch._inductor.runtime.autotune_cache.create_cache",
                return_value=cold,
            ),
            mock.patch.object(Bundler, "_get_backend_hash", return_value="backend"),
        ):
            yield

    def test_a_cold_bundled_autotune_cache_does_not_break_a_training_capture(self):
        # The bundled autotune remote cache opens one bundle per compile context
        # and closes it on the first compiled call; the capture lowers the
        # backward with the forward, before either runs.
        single = self.mod.single
        reference = copy.deepcopy(self.model)
        expected = single(reference, self.x2)
        expected.sum().backward()
        with self._cold_bundled_autotune_cache():
            with self._capture(single, backend="inductor") as cap:
                y = cap(self.model, self.x2)
                y.sum().backward()
                self.assertTrue(cap.summary().complete)
            self.assertEqual(y, expected)
            for p, ref in zip(self.model.parameters(), reference.parameters()):
                self.assertEqual(p.grad, ref.grad)
            self.model.zero_grad()
            served = load(self.artifact, self.cache)(self.model, self.x2)
            served.sum().backward()
        self.assertEqual(served, expected)
        for p, ref in zip(self.model.parameters(), reference.parameters()):
            self.assertEqual(p.grad, ref.grad)

    @skipIfCrossRef
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_a_cold_bundled_autotune_cache_does_not_break_an_installed_load(self):
        # An installed artifact's load post-compiles the forward and the
        # backward in install()'s one compile context, the one-bundle limit
        # the capture hits; CompilePackage.install() turns the flag off.
        fn = self.mod.calls_breaking_helper
        reference = copy.deepcopy(self.model)
        fn(reference, self.x2).sum().backward()
        grads = {n: p.grad for n, p in reference.named_parameters()}
        with self._cold_bundled_autotune_cache():
            with self._capture(fn, backend="inductor") as cap:
                y = cap(self.model, self.x2)
                y.sum().backward()
        with open(self.artifact) as f:
            self.assertIn('SERVING_MODE = "installed"', f.read())
        self.model.zero_grad()
        state = os.path.join(self.dir, "state.pt")
        torch.save({"state_dict": self.model.state_dict(), "x": self.x2}, state)
        loader = textwrap.dedent(
            """
            import sys
            from unittest import mock
            import torch
            from torch._inductor.runtime.autotune_cache import (
                _AutotuneCacheBundlerImpl as Bundler,
            )
            from torch._inductor.utils import fresh_cache

            tmp, module, artifact, cache, state = sys.argv[1:6]
            sys.path.insert(0, tmp)
            saved = torch.load(state)
            model = __import__(module).Model()
            model.load_state_dict(saved["state_dict"])
            cold = mock.Mock()
            cold.get.return_value = None
            with (
                fresh_cache(),
                torch._inductor.config.patch(bundled_autotune_remote_cache=True),
                mock.patch(
                    "torch._inductor.runtime.autotune_cache.create_cache",
                    return_value=cold,
                ),
                mock.patch.object(Bundler, "_get_backend_hash", return_value="backend"),
            ):
                f = torch.compiler.precompile.load(artifact, cache)
                assert f.installed
                f(model, saved["x"]).sum().backward()
            torch.save({n: p.grad for n, p in model.named_parameters()}, state)
            """
        )
        argv = [self.dir, self.module_name, self.artifact, self.cache, state]
        out = subprocess.run(
            [sys.executable, "-c", loader, *argv],
            capture_output=True,
            text=True,
            timeout=900,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(torch.load(state), grads)

    def test_save_checkpoints_mid_block(self):
        single = self.mod.single
        writes = mock.patch("torch._precompile._write_artifact", wraps=_write_artifact)

        class SavesFromFn(torch.nn.Module):
            def forward(self, x):
                return torch._dynamo.disable(cap.save)()

        # The mock is entered first so it still counts the writes cap's exit makes.
        with writes as write, self._capture(single, backend="eager") as cap:
            with self.assertRaisesRegex(PrecompileError, "nothing was captured"):
                cap.save()
            cap(self.model, self.x2)
            cap.save()
            with open(self.artifact, "rb") as f:
                checkpoint = f.read()
            # The checkpoint is a loadable pair on its own.
            self.assertEqual(
                load(self.artifact, self.cache)(self.model, self.x2),
                single(self.model, self.x2),
            )
            cap(self.model, self.x3)
            cap.save()
            self.assertEqual(write.call_count, 2)
            with open(self.artifact, "rb") as f:
                last = f.read()
            self.assertNotEqual(last, checkpoint)
        # The last save() covered every call, so exit writes nothing more.
        self.assertEqual(write.call_count, 2)
        with self.assertRaisesRegex(PrecompileError, "already exited"):
            cap.save()
        self.assertTrue(cap.summary().complete)
        # The refused save() is a raised call; raising out of the block writes
        # nothing rather than an artifact that fails the gate.
        with self.assertRaisesRegex(KeyError, "the block's own"):
            with self._capture(single, backend="eager") as cap:
                with self.assertRaisesRegex(PrecompileError, "from inside fn"):
                    cap(SavesFromFn(), self.x2)
                raise KeyError("the block's own")
        with open(self.artifact, "rb") as f:
            self.assertEqual(f.read(), last)

    def test_a_raised_call_is_refused_at_exit_and_writes_nothing(self):
        # A call that raised inside the block is a coverage gap: the default gate
        # refuses at exit, after the block ran to completion, and writes nothing;
        # the summary stays readable and says why.
        with self.assertRaisesRegex(PrecompileError, "captured call raised"):
            with self._capture(self.mod.step, backend="eager") as cap:
                cap(self.model, self.x2)
                with self.assertRaises(RuntimeError):
                    cap(self.model, torch.randn(2, 5))
                self.assertFalse(cap.summary().complete)
        self.assertFalse(cap.summary().complete)
        self.assertFalse(os.path.exists(self.artifact))
        self.assertFalse(os.path.exists(self.cache))
        # A call that raised after the last save() still reaches that gate.
        with self.assertRaisesRegex(PrecompileError, "captured call raised"):
            with self._capture(self.mod.step, backend="eager") as cap:
                cap(self.model, self.x2)
                cap.save()
                with self.assertRaises(RuntimeError):
                    cap(self.model, torch.randn(2, 5))
        os.remove(self.artifact)
        os.remove(self.cache)
        # A call that raised on every attempt still reaches that gate.
        with self.assertRaisesRegex(PrecompileError, "captured call raised"):
            with self._capture(self.mod.step, backend="eager") as cap:
                with self.assertRaises(RuntimeError):
                    cap(self.model, torch.randn(2, 5))
        # require_complete=False writes the partial artifact instead.
        partial = DynamoTracer(require_complete=False)
        with self._capture(self.mod.step, backend="eager", tracer=partial) as cap:
            cap(self.model, self.x2)
            with self.assertRaises(RuntimeError):
                cap(self.model, torch.randn(2, 5))
        self.assertTrue(os.path.exists(self.artifact))

    def test_misuse_is_refused(self):
        with self.assertRaisesRegex(TypeError, "tracer must be"):
            self._capture(self.mod.single, tracer=object())
        cap = self._capture(self.mod.single, backend="eager")
        with self.assertRaisesRegex(PrecompileError, "before calling it"):
            cap(self.model, self.x2)
        with self.assertRaisesRegex(PrecompileError, "nothing was captured"):
            with cap:
                with self.assertRaisesRegex(PrecompileError, "already been entered"):
                    with cap:
                        pass
        # Once its block exits the capture is spent, with the same message as a
        # MakeFxTracer capture's.
        with self.assertRaisesRegex(PrecompileError, "already exited"):
            with cap:
                pass
        with self.assertRaisesRegex(PrecompileError, "already exited"):
            cap(self.model, self.x2)

        class Reentrant(torch.nn.Module):
            def forward(self, x):
                return torch._dynamo.disable(lambda: cap(self, x))()

        with self.assertRaisesRegex(PrecompileError, "re-entered recursively"):
            with self._capture(self.mod.single, backend="eager") as cap:
                cap(Reentrant(), self.x2)
        # The block's own exception propagates unchanged and nothing is written.
        with self.assertRaisesRegex(KeyError, "the block's own"):
            with self._capture(self.mod.single, backend="eager") as cap:
                cap(self.model, self.x2)
                raise KeyError("the block's own")
        self.assertFalse(os.path.exists(self.artifact))
        disk_full = OSError("disk full")
        with mock.patch("torch._precompile._write_artifact", side_effect=disk_full):
            with self.assertRaisesRegex(PrecompileError, "could not write"):
                with self._capture(self.mod.single, backend="eager") as cap:
                    cap(self.model, self.x2)

    def test_calls_from_several_threads_are_serialized(self):
        # Unserialized, a call that finds another thread's call in flight is
        # refused as a recursive re-entry.
        errors = []

        def call(x):
            try:
                self.assertEqual(cap(self.model, x), self.mod.step(self.model, x))
            except Exception as e:
                errors.append(e)

        with self._capture(self.mod.step, backend="eager") as cap:
            threads = [
                threading.Thread(target=call, args=(x,))
                for x in (self.x2, self.x3)
                for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        self.assertTrue(os.path.exists(self.artifact))

    def test_the_tracer_knobs_reach_the_session(self):
        from torch._dynamo.precompile_package import default_guard_filter_fn

        dynamic = DynamoTracer(dynamic=True)
        with self._capture(self.mod.single, backend="eager", tracer=dynamic) as cap:
            cap(self.model, self.x2)
        f = load(self.artifact, self.cache)
        self.assertEqual(f(self.model, self.x3), self.mod.single(self.model, self.x3))

        # Dropping the guard on x drops what tells the shapes apart.
        def drop_x(entries):
            keep = default_guard_filter_fn(entries)
            return [k and e.name != "x" for k, e in zip(keep, entries)]

        risky = DynamoTracer(guard_filter_fn=drop_x)
        with self.assertRaisesRegex(PrecompileError, "can affect dispatch"):
            with self._capture(self.mod.single, backend="eager", tracer=risky) as cap:
                cap(self.model, self.x2)
        accept = DynamoTracer(guard_filter_fn=drop_x, require_no_risky_drops=False)
        os.remove(self.artifact)
        with self._capture(self.mod.single, backend="eager", tracer=accept) as cap:
            cap(self.model, self.x2)
        load(self.artifact, self.cache)

        # Without automatic dynamic the second shape recompiles, which the limit
        # stops: the artifact holds only the first shape's variant.
        limited = DynamoTracer(dynamic=False, recompile_limit=1)
        with self._capture(self.mod.single, backend="eager", tracer=limited) as cap:
            cap(self.model, self.x2)
            cap(self.model, self.x3)
        with self.assertRaisesRegex(PrecompileError, "no captured variant"):
            load(self.artifact, self.cache)(self.model, self.x3)

    def test_dropped_guards_are_reported_in_the_summary_and_the_artifact(self):
        # The default filter drops the identity guards that cannot be
        # serialized (the MODULE_MATCH on the unregistered module) and keeps the
        # ones a load rebuilds by reference (the MODULE_MATCH on torch); the
        # summary reports the drops and the artifact lists the same slots.
        with self._capture(self.mod.reads_unregistered, backend="eager") as cap:
            cap(self.model, self.x2)
            summary = cap.summary()
        self.assertTrue(summary.complete)
        self.assertEqual(
            summary.dropped_guards, (("MODULE_MATCH", "G['unregistered']"),)
        )
        self.assertIn(("MODULE_MATCH", "G['torch']"), summary.kept_guards)
        self.assertEqual(summary.risky_dropped_guards, ())
        with open(self.artifact) as f:
            python_code = f.read()
        for guard_type, source in summary.dropped_guards:
            self.assertIn(f"[{guard_type!r}, {source!r}]", python_code)

    def test_entries_a_standalone_artifact_cannot_rebuild_are_refused(self):
        # A bare nn.Module compiles Dynamo's wrapper frame, whose graphs close
        # over the module; a closure entry cannot be rebuilt from a code object.
        with self.assertRaisesRegex(PrecompileError, "CALLS the model"):
            self._capture(self.model, backend="eager")
        k = 3

        def closure(model, x):
            return model(x) * k

        with self.assertRaisesRegex(PrecompileError, "closes over"):
            with self._capture(closure, backend="eager") as cap:
                cap(self.model, self.x2)
        with self.assertRaisesRegex(TypeError, "partial"):
            self._capture(functools.partial(self.mod.single, self.model))

    def test_a_dynamo_pair_does_not_mix_with_a_make_fx_pair(self):
        with self._capture(self.mod.single, backend="eager") as cap:
            cap(self.model, self.x2)
        other_artifact = os.path.join(self.dir, "fx.py")
        other_cache = os.path.join(self.dir, "fx.cache")
        with capture(
            self.mod.single,
            artifact_path=other_artifact,
            cache_path=other_cache,
            tracer=MakeFxTracer(),
            backend="eager",
        ) as cap:
            cap(self.model, self.x2)
        with self.assertRaisesRegex(PrecompileError, "tracer"):
            load(self.artifact, other_cache)
        with self.assertRaisesRegex(PrecompileError, "tracer|does not match"):
            load(other_artifact, self.cache)


_CUDAGRAPH_MODULE = """
import torch


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 8)
        # Only bumps_a_buffer writes it.
        self.register_buffer("calls", torch.zeros(8))

    def forward(self, x):
        return torch.relu(self.lin(x))


def step(model, x):
    return (model(x).sin() * 2).cos()


def breaking_helper(y):
    y = y.sin()
    torch._dynamo.graph_break()
    return y.cos()


def calls_breaking_helper(model, x):
    return breaking_helper(model(x)) + 1


def scaled(model, x, scale):
    return model(x).sin() * scale


def turns_cudagraphs_on(model, x):
    with torch._dynamo.override_cudagraphs(fwd=True):
        return step(model, x)


def turns_one_graph_on(model, x):
    with torch._dynamo.override_cudagraphs(fwd=True):
        y = model(x).sin()
    torch._dynamo.graph_break()
    return y.cos()


def turns_one_installed_graph_on(model, x):
    with torch._dynamo.override_cudagraphs(fwd=True):
        y = model(x)
    return breaking_helper(y) + 1


def branches(model, x):
    y = model(x)
    return torch.cond(y.sum() > 0, lambda t: t.sin(), lambda t: t.cos(), (y,))


def keeps_one_graph_out(model, x):
    with torch._dynamo.override_cudagraphs(fwd=False):
        y = model(x).sin()
    torch._dynamo.graph_break()
    return y.cos()


def keeps_the_backward_out(model, x):
    with torch._dynamo.override_cudagraphs(bwd=False):
        return step(model, x)


def breaks_inline(model, x):
    y = model(x).sin()
    torch._dynamo.graph_break()
    return y.cos()


def bumps_a_buffer(model, x):
    model.calls.add_(1)
    return model(x).sin()


def kernelless_backward(model, x):
    return x.sin().sum() + model.lin.weight.sum()


def recorded_cudagraphs():
    # The number of nodes in this process's CUDA graph tree.
    from torch._inductor import cudagraph_trees

    manager = cudagraph_trees.get_manager(0, create_if_none_exists=False)
    nodes = [] if manager is None else [n for ns in manager.roots.values() for n in ns]
    for node in nodes:
        nodes.extend(child for children in node.children.values() for child in children)
    return len(nodes)
"""

_CUDAGRAPH_LOADER = """
import contextlib
import json
import sys
import torch
from torch._dynamo.utils import counters
from torch._inductor import cudagraph_trees

tmp, module, artifact, cache, state = sys.argv[1:6]
sys.path.insert(0, tmp)
mod = __import__(module)
saved = torch.load(state)
model = mod.Model().cuda()
model.load_state_dict(saved["state_dict"])
captured = 0
capture_begin = torch.cuda.CUDAGraph.capture_begin


def counting_capture_begin(self, *args, **kwargs):
    global captured
    captured += 1
    return capture_begin(self, *args, **kwargs)


def cudagraph_config():
    triton = torch._inductor.config.triton
    return triton.cudagraphs, triton.cudagraph_trees


torch.cuda.CUDAGraph.capture_begin = counting_capture_begin
for key, value in saved["config"].items():
    setattr(torch._inductor.config, key, value)
ambient = cudagraph_config()
allow = saved["serve_time"]
f = torch.compiler.precompile.load(artifact, cache, allow_serve_time_compiles=allow)
# load() patches the artifact's config around the post-compile, and sets nothing.
assert cudagraph_config() == ambient
training = saved["expected_grad"] is not None
calls = model.calls.clone()
with contextlib.nullcontext() if training else torch.no_grad():
    for i in range(3):
        if saved["mark_step"]:
            torch.compiler.cudagraph_mark_step_begin()
        model.zero_grad(set_to_none=True)
        args, expected = saved["calls"][i % len(saved["calls"])]
        # y stays alive into the next call, as in a loop that uses its output.
        y = f(model, *args)
        torch.testing.assert_close(y, expected)
        if training:
            y.sum().backward()
            grad, want = model.lin.weight.grad, saved["expected_grad"]
            torch.testing.assert_close(grad, want, msg=lambda m: f"wrong grad: {m}")
manager = cudagraph_trees.get_manager(0, create_if_none_exists=False)
served = {
    "recorded": mod.recorded_cudagraphs(),
    "captured": captured,
    "trees": manager is not None,
    "skips": counters["inductor"]["cudagraph_skips"],
    "compiles": counters["frames"]["ok"],
    "bumps": int((model.calls - calls).max()),
}
print(json.dumps(served))
"""


@skipIfTorchDynamo("precompile captures cannot run under dynamo wrapping")
@unittest.skipUnless(TEST_CUDA and HAS_TRITON, "needs CUDA + Triton for CUDA graphs")
@instantiate_parametrized_tests
class TestPrecompileCudagraphs(TestCase):
    """A DynamoTracer artifact serves each graph's CUDA graphs as it compiled."""

    def setUp(self):
        super().setUp()
        self.dir = self.enterContext(tempfile.TemporaryDirectory())
        self.artifact = os.path.join(self.dir, "m.py")
        self.cache = os.path.join(self.dir, "m.cache")
        self.module_name = f"precompile_cudagraph_{uuid.uuid4().hex}"
        with open(os.path.join(self.dir, self.module_name + ".py"), "w") as f:
            f.write(_CUDAGRAPH_MODULE)
        self.enterContext(mock.patch.object(sys, "path", [self.dir, *sys.path]))
        self.mod = importlib.import_module(self.module_name)
        self.addCleanup(sys.modules.pop, self.module_name, None)
        self.model = self.mod.Model().cuda()
        self.x = torch.randn(4, 8, device="cuda")
        from torch._inductor.utils import fresh_cache

        # Some CUDA graph decisions (force_disable_cudagraph_TESTING_ONLY) are made
        # only by a fresh compile and are not in the cache key.
        self.enterContext(fresh_cache())
        # Captures with CUDA graphs on leave cudagraph trees, which this clears.
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)

    def _capture_step(self, fn, grad=False, **kwargs):
        with torch.set_grad_enabled(grad):
            with capture(
                fn, artifact_path=self.artifact, cache_path=self.cache, **kwargs
            ) as cap:
                y = cap(self.model, self.x).detach().clone()
        with open(self.artifact) as f:
            return y, _parse_artifact_metadata(f.read())

    def _records(self, meta):
        # Per backend, whether its graphs compiled with CUDA graphs asked for.
        records = meta["CUDAGRAPH_CONFIG"].values()
        return sorted(record["triton.cudagraphs"] for record in records)

    def _eager_grad(self, fn):
        self.model.zero_grad(set_to_none=True)
        fn(self.model, self.x).sum().backward()
        return self.model.lin.weight.grad.clone()

    def _serve_in_fresh_process(
        self,
        expected=None,
        env=None,
        mark_step=False,
        expected_grad=None,
        calls=None,
        serve_time=False,
        config=None,
    ):
        # Calls the loaded artifact three times, on the model and self.x (or on
        # each of calls' (args, expected) in turn), in a fresh process whose
        # triton.cudagraphs is off unless env turns it on, and returns what that
        # process counted:
        #   recorded: the nodes in its CUDA graph tree
        #   captured: every CUDA graph captured, a tree manager's pool graph too
        #   trees: whether it made a CUDA graph tree manager
        #   skips: its cudagraph skips
        #   bumps: how much the calls raised model.calls
        # With expected_grad, each call also runs the backward.
        # serve_time loads with allow_serve_time_compiles.
        # config is the Inductor config the process sets before load().
        state = os.path.join(self.dir, "state.pt")
        saved = {
            "calls": calls or [((self.x,), expected)],
            "expected_grad": expected_grad,
            "mark_step": mark_step,
            "serve_time": serve_time,
            "config": config or {},
        }
        torch.save({"state_dict": self.model.state_dict(), **saved}, state)
        argv = [self.dir, self.module_name, self.artifact, self.cache, state]
        out = subprocess.run(
            [sys.executable, "-c", _CUDAGRAPH_LOADER, *argv],
            capture_output=True,
            text=True,
            timeout=900,
            env={**os.environ, "TORCHINDUCTOR_CUDAGRAPHS": "0", **(env or {})},
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        served = json.loads(out.stdout.splitlines()[-1])
        # The loading process compiles only what it may.
        self.assertEqual(served.pop("compiles") > 0, serve_time)
        return served

    @parametrize("serving", ["standalone", "installed"])
    @parametrize("mark_step", [False, True])
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_a_served_artifact_records_its_cudagraphs(self, serving, mark_step):
        # Each call starts a new CUDA graph tree generation, as under
        # torch.compile, so warmup ends without cudagraph_mark_step_begin() too.
        mod = self.mod
        fn = mod.step if serving == "standalone" else mod.calls_breaking_helper
        # As under torch.compile, the global flag turns CUDA graphs on too.
        with torch._inductor.config.patch({"triton.cudagraphs": True}):
            y, meta = self._capture_step(fn)
        self.assertEqual(meta["SERVING_MODE"], serving)
        self.assertNotIn(False, self._records(meta))
        served = self._serve_in_fresh_process(y, mark_step=mark_step)
        self.assertGreater(served["recorded"], 0)
        self.assertEqual(served["skips"], 0)

    @parametrize("how", ["mode", "options"])
    def test_mode_and_options_turn_cudagraphs_on(self, how):
        if how == "mode":
            kwargs = {"mode": "reduce-overhead"}
        else:
            kwargs = {"options": {"triton.cudagraphs": True}}
        y, meta = self._capture_step(self.mod.step, **kwargs)
        record = {"triton.cudagraphs": True, "triton.cudagraph_trees": True}
        self.assertEqual(list(meta["CUDAGRAPH_CONFIG"].values()), [record])
        self.assertGreater(self._serve_in_fresh_process(y)["recorded"], 0)

    def test_a_float_that_changed_during_capture_serves_values_it_never_saw(self):
        # Dynamo traces the calls under the ambient config, so the float becomes
        # one dynamic input, which the partitioned graph copies to the device
        # outside its CUDA graph.
        fn = self.mod.scaled
        options = {"triton.cudagraphs": True, "graph_partition": True}
        with torch.no_grad():
            with capture(
                fn, artifact_path=self.artifact, cache_path=self.cache, options=options
            ) as cap:
                cap(self.model, self.x, 1.0)
                cap(self.model, self.x, 2.0)
            # A value per call: a replay must not bake in the one it recorded.
            args = [(self.x, scale) for scale in (3.0, 4.0, 5.0)]
            calls = [(a, fn(self.model, *a)) for a in args]
        served = self._serve_in_fresh_process(calls=calls)
        self.assertGreater(served["recorded"], 0)
        self.assertEqual(served["skips"], 0)
        # A new value replays the CUDA graphs: no more are recorded than for one
        # value served three times.
        one_value = self._serve_in_fresh_process(calls=calls[:1])
        self.assertEqual(served["recorded"], one_value["recorded"])

    def test_an_unpartitioned_capture_serves_each_float_it_saw_as_a_cudagraph(self):
        # Traced under triton.cudagraphs, so each float is specialized into its
        # own variant and no CPU scalar input keeps a graph out of CUDA graphs.
        fn = self.mod.scaled
        options = {"triton.cudagraphs": True, "graph_partition": False}
        args = [(self.x, scale) for scale in (1.0, 2.0)]
        with torch.no_grad():
            with capture(
                fn, artifact_path=self.artifact, cache_path=self.cache, options=options
            ) as cap:
                for a in args:
                    cap(self.model, *a)
            calls = [(a, fn(self.model, *a)) for a in args]
        # The first value is served twice, which records its CUDA graph.
        served = self._serve_in_fresh_process(calls=calls)
        self.assertGreater(served["recorded"], 0)
        self.assertEqual(served["skips"], 0)

    def test_a_training_artifact_serves_its_forward_and_backward_as_cudagraphs(self):
        step = self.mod.step
        y, _ = self._capture_step(step, grad=True, mode="reduce-overhead")
        grad = self._eager_grad(step)
        served = self._serve_in_fresh_process(y, expected_grad=grad)
        # One graph for the forward, one for the backward.
        self.assertEqual(served["recorded"], 2)

    def test_an_artifact_serves_cudagraphs_without_trees_as_captured(self):
        config = {"triton.cudagraphs": True, "triton.cudagraph_trees": False}
        y, meta = self._capture_step(self.mod.step, options=config)
        self.assertEqual(list(meta["CUDAGRAPH_CONFIG"].values()), [config])
        # The loading process leaves triton.cudagraph_trees at its default (on).
        served = self._serve_in_fresh_process(y)
        self.assertFalse(served["trees"])
        self.assertGreater(served["captured"], 0)
        self.assertEqual(served["skips"], 0)

    # With donated buffers, the first backward of a CUDA graph without trees is
    # wrong, under torch.compile and so in an artifact served as it was captured:
    # https://github.com/pytorch/pytorch/issues/203535
    # Once that is fixed the gradients match: drop the assertRaisesRegex.
    def test_a_training_artifact_without_cudagraph_trees_gets_wrong_gradients(self):
        step = self.mod.step
        config = {"triton.cudagraphs": True, "triton.cudagraph_trees": False}
        y, _ = self._capture_step(step, grad=True, options=config)
        with self.assertRaisesRegex(AssertionError, "wrong grad"):
            self._serve_in_fresh_process(y, expected_grad=self._eager_grad(step))

    @parametrize("how", ["ambient", "options"])
    def test_an_artifact_captured_without_cudagraphs_serves_none(self, how):
        if how == "ambient":
            with torch._inductor.config.patch({"triton.cudagraphs": False}):
                y, meta = self._capture_step(self.mod.step)
        else:
            # The options win over the global flag, as under torch.compile.
            off = {"triton.cudagraphs": False}
            with torch._inductor.config.patch({"triton.cudagraphs": True}):
                y, meta = self._capture_step(self.mod.step, options=off)
        self.assertEqual(self._records(meta), [False])
        # Post-compiled under the loading process's flag instead, each graph
        # would be counted as a skipped CUDA graph.
        served = self._serve_in_fresh_process(y, {"TORCHINDUCTOR_CUDAGRAPHS": "1"})
        self.assertEqual((served["captured"], served["skips"]), (0, 0))

    def test_a_graph_an_override_turned_on_serves_as_a_cudagraph(self):
        # The capture's own config has CUDA graphs off.
        y, meta = self._capture_step(self.mod.turns_cudagraphs_on)
        self.assertEqual(self._records(meta), [True])
        self.assertGreater(self._serve_in_fresh_process(y)["recorded"], 0)

    @parametrize(
        "fn,serving",
        [
            ("turns_one_graph_on", "standalone"),
            ("turns_one_installed_graph_on", "installed"),
            ("keeps_one_graph_out", "standalone"),
        ],
    )
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_a_graph_is_post_compiled_as_it_compiled_whatever_the_others_did(
        self, fn, serving
    ):
        # One graph compiles for CUDA graphs and the others without: an override
        # turns it on in a capture that has them off, or keeps another out of a
        # capture that has them on. Load post-compiles each under its own record,
        # so none is counted as a skipped CUDA graph, which
        # triton.cudagraph_or_error would turn into a failed load.
        kwargs = {"mode": "reduce-overhead"} if fn == "keeps_one_graph_out" else {}
        y, meta = self._capture_step(getattr(self.mod, fn), **kwargs)
        self.assertEqual(meta["SERVING_MODE"], serving)
        self.assertEqual(set(self._records(meta)), {False, True})
        env = {"TORCHINDUCTOR_CUDAGRAPH_OR_ERROR": "1"}
        served = self._serve_in_fresh_process(y, env)
        self.assertEqual((served["recorded"], served["skips"]), (1, 0))

    def test_a_graph_lowering_kept_out_of_cudagraphs_is_skipped_again_at_load(self):
        # The graph asked for CUDA graphs and lowering refused (torch.cond), which
        # the capture reports. Load post-compiles it with them on and so reports
        # the same skip, which triton.cudagraph_or_error turns into an error.
        y, meta = self._capture_step(self.mod.branches, mode="reduce-overhead")
        self.assertEqual(self._records(meta), [True])
        served = self._serve_in_fresh_process(y)
        self.assertEqual((served["captured"], served["skips"]), (0, 1))
        or_error = torch._inductor.config.patch({"triton.cudagraph_or_error": True})
        with or_error, self.assertRaisesRegex(RuntimeError, "torch.cond"):
            load(self.artifact, self.cache)

    def test_a_graph_options_kept_out_of_cudagraphs_serves_without_one(self):
        # Whether a graph can run as a CUDA graph is decided when it compiles
        # and ships with it: load skips it again.
        force_off = {"force_disable_cudagraph_TESTING_ONLY": True}
        # Unpartitioned, so the loading process's skip is counted.
        options = {"triton.cudagraphs": True, "graph_partition": False, **force_off}
        y, meta = self._capture_step(self.mod.step, options=options)
        self.assertEqual(self._records(meta), [True])
        served = self._serve_in_fresh_process(y)
        self.assertEqual((served["captured"], served["skips"]), (0, 1))

    @parametrize("cudagraphs", [False, True])
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_a_serve_time_compile_takes_the_capture_cudagraph_settings(
        self, cudagraphs
    ):
        fn = self.mod.calls_breaking_helper
        # The capture takes both from the ambient config, not from options.
        settings = {"triton.cudagraphs": cudagraphs, "triton.cudagraph_trees": True}
        with torch._inductor.config.patch(settings):
            _, meta = self._capture_step(fn)
        self.assertEqual(meta["BACKEND_OPTIONS"], settings)
        # A shape no captured variant covers, so every graph serving it is
        # compiled in the loading process, whose own flag says the opposite.
        miss = torch.randn(6, 8, device="cuda")
        with torch.no_grad():
            calls = [((miss,), fn(self.model, miss))]
        env = {"TORCHINDUCTOR_CUDAGRAPHS": "0" if cudagraphs else "1"}
        served = self._serve_in_fresh_process(env=env, calls=calls, serve_time=True)
        # recorded says the miss ran as a CUDA graph: captured also counts the
        # pool graph a tree manager captures before any graph records.
        self.assertEqual(served["recorded"] > 0, cudagraphs)
        self.assertEqual(served["captured"] > 0, cudagraphs)
        self.assertEqual(served["skips"], 0)

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_an_installed_training_artifact_serves_its_graphs_as_cudagraphs(self):
        fn = self.mod.calls_breaking_helper
        y, meta = self._capture_step(fn, grad=True, mode="reduce-overhead")
        self.assertEqual(meta["SERVING_MODE"], "installed")
        grad = self._eager_grad(fn)
        served = self._serve_in_fresh_process(y, mark_step=True, expected_grad=grad)
        self.assertEqual(served["skips"], 0)
        # As many as torch.compile(mode="reduce-overhead") records for the step.
        torch._dynamo.reset()
        compiled = torch.compile(fn, mode="reduce-overhead")
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            self.model.zero_grad(set_to_none=True)
            compiled(self.model, self.x).sum().backward()
        baseline = self.mod.recorded_cudagraphs()
        self.assertGreater(baseline, 0)
        self.assertEqual(served["recorded"], baseline)

    def test_a_standalone_artifact_with_a_continuation_records_its_cudagraphs(self):
        # The entry's graph and its continuation's run in the generation the
        # entry's call started, so both record.
        fn = self.mod.breaks_inline
        y, meta = self._capture_step(fn, mode="reduce-overhead")
        self.assertEqual(meta["SERVING_MODE"], "standalone")
        served = self._serve_in_fresh_process(y)
        self.assertEqual((served["recorded"], served["skips"]), (2, 0))

    def test_a_backward_an_override_kept_out_runs_without_a_cudagraph(self):
        fn = self.mod.keeps_the_backward_out
        y, _ = self._capture_step(fn, grad=True, mode="reduce-overhead")
        grad = self._eager_grad(fn)
        # Such a backward does not tell the tree manager it ran, so, as under
        # torch.compile, a generation starts only at cudagraph_mark_step_begin().
        served = self._serve_in_fresh_process(y, mark_step=True, expected_grad=grad)
        # The forward's graph only; the load reports the backward as a skip.
        self.assertEqual((served["recorded"], served["skips"]), (1, 1))

    def test_a_training_artifact_whose_backward_runs_without_a_cudagraph_serves(self):
        # The weight's backward is an expand with no kernel, so it runs without a
        # CUDA graph, and it is lowered before the forward's first call creates the
        # CUDA graph tree manager. That is the partitioned post-compile's path, so
        # graph_partition is on here whatever its default (off in fbcode).
        fn = self.mod.kernelless_backward
        options = {"triton.cudagraphs": True, "graph_partition": True}
        y, _ = self._capture_step(fn, grad=True, options=options)
        served = self._serve_in_fresh_process(y, expected_grad=self._eager_grad(fn))
        # The forward's graph only. Unlike a backward that an override kept out,
        # this one is not reported as a skip.
        self.assertEqual((served["recorded"], served["skips"]), (1, 0))

    def test_a_tree_artifact_mutating_a_buffer_serves_cudagraphs_without_trees(self):
        # A buffer is a static input, whose mutation CUDA graph trees allow; the
        # tree manager the artifact is served by must not re-read cudagraph_trees.
        fn = self.mod.bumps_a_buffer
        y, _ = self._capture_step(fn, mode="reduce-overhead")
        no_trees = {"triton.cudagraph_trees": False}
        served = self._serve_in_fresh_process(y, config=no_trees)
        self.assertEqual(served["bumps"], 3)
        self.assertTrue(served["trees"])
        self.assertEqual((served["recorded"], served["skips"]), (1, 0))


def _exception_chain(exc: BaseException | None) -> str:
    parts = []
    while exc is not None:
        parts.append(str(exc))
        exc = exc.__cause__ or exc.__context__
    return "\n".join(parts)


def _capture_files(
    test, fn, example_inputs, backend, dynamic=None, tracer=None, paths=None, then=None
):
    """Capture ``fn`` (Dynamo tracer by default) and return (artifact_path, cache_path).

    ``paths`` reuses an existing pair's paths; ``then`` runs in the capture block
    after the example calls.
    """
    if paths is None:
        temp_dir = tempfile.TemporaryDirectory()
        test.addCleanup(temp_dir.cleanup)
        directory = temp_dir.name
        paths = (
            os.path.join(directory, "artifact.py"),
            os.path.join(directory, "artifact.cache"),
        )
    artifact_path, cache_path = paths
    renamed = contextlib.nullcontext()
    if tracer is None:
        tracer = DynamoTracer(dynamic=dynamic, require_no_risky_drops=False)
        if fn.__module__ == "__main__":
            # The records name fn's module, which is __main__ under a script run
            # and the driver refuses that; capture it from an importable alias.
            module = "precompile_test_captured_module"
            sys.modules[module] = sys.modules["__main__"]
            test.addCleanup(sys.modules.pop, module, None)
            renamed = mock.patch.object(fn, "__module__", module)
    with (
        renamed,
        torch.no_grad(),
        capture(
            fn,
            artifact_path=artifact_path,
            cache_path=cache_path,
            tracer=tracer,
            backend=backend,
        ) as cap,
    ):
        for args in example_inputs:
            cap(*args)
        if then is not None:
            then()
    return artifact_path, cache_path


def _rewrite_envelope(cache_path, **fields):
    with open(cache_path, "rb") as f:
        blob = torch.load(io.BytesIO(f.read()), weights_only=True)
    blob.update(fields)
    torch.save(blob, cache_path)


def _no_compilation_single_graph(x):
    return x.sin() + 1


def _no_compilation_inductor_graph(x):
    return x * 2 + 1


def _dual_index_dtype_pointwise_graph(x):
    return x * 2 + 1


@contextlib.contextmanager
def _triton_cache_namespace(directory):
    import triton

    with (
        triton.knobs.cache.scope(),
        mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": str(directory)}),
    ):
        triton.knobs.cache.dir = str(directory)
        triton.knobs.cache.manager_class = None
        yield


def _write_triton_runtime_entries():
    # The three kinds of entry Triton's FileCacheManager commits at runtime.
    from triton.runtime.cache import get_cache_manager

    cache = get_cache_manager("ab" * 32)
    native = "launcher" + sysconfig.get_config_var("EXT_SUFFIX")
    files = {
        "kernel.json": cache.put(b'{"name":"kernel"}', "kernel.json"),
        "kernel.cubin": cache.put(b"kernel binary", "kernel.cubin"),
    }
    cache.put_group("kernel.json", files)
    cache.put(b"native binary", native)
    choice = {"key": [32], "configs_timings": [[{"kwargs": {"BLOCK": 32}}, [1.0]]]}
    cache.put(json.dumps(choice), "kernel.autotune.json", binary=False)
    return cache.key, native


def _bundle_header(bundle):
    from torch.compiler._triton_runtime_cache import _MAGIC

    start = len(_MAGIC) + 8
    (size,) = struct.unpack("!Q", bundle[len(_MAGIC) : start])
    return json.loads(bundle[start : start + size]), bundle[start + size :]


def _replace_bundle_header(bundle, edit):
    from torch.compiler._triton_runtime_cache import _MAGIC

    header, payload = _bundle_header(bundle)
    edit(header)
    encoded = json.dumps(header).encode()
    return _MAGIC + struct.pack("!Q", len(encoded)) + encoded + payload


_TRITON_TRANSPORT_KERNEL = """
import triton
import triton.language as tl


@triton.autotune(
    configs=[triton.Config({"BLOCK": 64}), triton.Config({"BLOCK": 128})],
    key=["n"],
)
@triton.jit
def scale(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) * 3, mask=mask)
"""


_TRITON_TRANSPORT_DRIVER = """
import os
import pathlib
import sys

phase, directory, module = sys.argv[1:4]
cache = pathlib.Path(directory, phase)
bundle = pathlib.Path(directory, "bundle")
os.environ["TRITON_CACHE_DIR"] = str(cache)
os.environ["TRITON_CACHE_AUTOTUNING"] = "1"

import torch
from torch.compiler._triton_runtime_cache import (
    export_runtime_cache,
    import_runtime_cache,
)


def snapshot():
    # Triton commits with os.replace, so a rewrite changes the inode.
    return {
        path: (path.stat().st_ino, path.stat().st_mtime_ns)
        for path in cache.rglob("*")
    }


if phase == "consume":
    import_runtime_cache(bundle.read_bytes())
    before = snapshot()

import triton

sys.path.insert(0, directory)
scale = __import__(module).scale
x = torch.arange(1000, device="cuda", dtype=torch.float32)
out = torch.empty_like(x)
scale[lambda meta: (triton.cdiv(x.numel(), meta["BLOCK"]),)](x, out, x.numel())
torch.testing.assert_close(out, x * 3)
if phase == "produce":
    bundle.write_bytes(export_runtime_cache())
else:
    # A compile or an autotuning benchmark would have written to the cache.
    after = snapshot()
    assert after == before, sorted(p for p in after if after[p] != before.get(p))
print("transport phase ok:", phase)
"""


@skipIfTorchDynamo("exports a Triton cache directory, not a traced program")
@unittest.skipUnless(has_triton_package(), "requires Triton")
@instantiate_parametrized_tests
class TestTritonRuntimeCacheTransport(TestCase):
    CONTEXT = {"build": "test"}

    def _bundle(self, directory, **kwargs):
        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with _triton_cache_namespace(directory):
            key, native = _write_triton_runtime_entries()
            return export_runtime_cache(context=self.CONTEXT, **kwargs), key, native

    @parametrize("consumer_exists", (False, True))
    def test_roundtrip_hydrates_a_fresh_cache(self, consumer_exists):
        self._check_roundtrip(consumer_exists=consumer_exists, group_format="native")

    @parametrize("group_format", ("filenames", "legacy"))
    def test_roundtrip_preserves_group_format(self, group_format):
        self._check_roundtrip(consumer_exists=False, group_format=group_format)

    def _check_roundtrip(self, *, consumer_exists, group_format):
        from triton.runtime.cache import get_cache_manager

        from torch.compiler._triton_runtime_cache import (
            export_runtime_cache,
            import_runtime_cache,
        )

        with tempfile.TemporaryDirectory() as tmp:
            producer = pathlib.Path(tmp, "producer")
            consumer = pathlib.Path(tmp, "consumer")
            if consumer_exists:
                consumer.mkdir()
                consumer.chmod(0o750)
                mode = stat.S_IMODE(consumer.stat().st_mode)
            else:
                probe = pathlib.Path(tmp, "probe")
                probe.mkdir()
                mode = stat.S_IMODE(probe.stat().st_mode)
            # Triton writes group paths with the directory as spelled.
            spelled = f"{tmp}//producer"
            members = ["kernel.json", "kernel.cubin"]  # Intentionally unsorted.
            group = "__grp__kernel.json"
            with _triton_cache_namespace(spelled):
                key, native = _write_triton_runtime_entries()
                manifest = producer / key / group
                entry = producer / ".." / producer.name / key
                paths = {name: str(entry / name) for name in members}
                if group_format != "native":
                    children = members if group_format == "filenames" else paths
                    manifest.write_text(json.dumps({"child_paths": children}))
                original = manifest.read_bytes()
                bundle = export_runtime_cache(context=self.CONTEXT)
                import_runtime_cache(bundle, context=self.CONTEXT)
            if group_format == "legacy":

                def omit_format(header):
                    next(r for r in header["records"] if r["kind"] == "kernel").pop(
                        "group_format"
                    )

                bundle = _replace_bundle_header(bundle, omit_format)
            inode = consumer.stat().st_ino if consumer_exists else None
            with _triton_cache_namespace(consumer):
                import_runtime_cache(bundle, context=self.CONTEXT)
                import_runtime_cache(bundle, context=self.CONTEXT)
                self.assertEqual(stat.S_IMODE(consumer.stat().st_mode), mode)
                if consumer_exists:
                    self.assertEqual(consumer.stat().st_ino, inode)
                for name in (native, "kernel.cubin", "kernel.autotune.json"):
                    self.assertEqual(
                        (consumer / key / name).read_bytes(),
                        (producer / key / name).read_bytes(),
                    )
                restored = consumer / key / group
                if isinstance(json.loads(original)["child_paths"], list):
                    self.assertEqual(restored.read_bytes(), original)
                else:
                    self.assertEqual(
                        json.loads(restored.read_text())["child_paths"],
                        {name: str(consumer / key / name) for name in members},
                    )
                # Only ask Triton to read the format it wrote itself.
                if group_format == "native":
                    files = get_cache_manager("ab" * 32).get_group("kernel.json")
                    self.assertEqual(set(files), set(members))
                    for name, path in files.items():
                        self.assertTrue(os.path.samefile(path, consumer / key / name))
                else:
                    changed = members[::-1] if group_format == "filenames" else paths
                    restored.write_text(json.dumps({"child_paths": changed}))
                    with self.assertRaisesRegex(
                        RuntimeError, "Incomplete or incompatible"
                    ):
                        import_runtime_cache(bundle, context=self.CONTEXT)

    def test_export_leaves_out_excluded_keys(self):
        from triton.runtime.cache import get_cache_manager

        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with tempfile.TemporaryDirectory() as tmp, _triton_cache_namespace(tmp):
            key, native = _write_triton_runtime_entries()
            shipped = get_cache_manager("cd" * 32)
            files = {
                "other.json": shipped.put(b"{}", "other.json"),
                "other.cubin": shipped.put(b"other binary", "other.cubin"),
            }
            shipped.put_group("other.json", files)
            header, payload = _bundle_header(
                export_runtime_cache(context=self.CONTEXT, exclude=[shipped.key])
            )
            with self.assertRaisesRegex(RuntimeError, "Invalid .* key"):
                export_runtime_cache(context=self.CONTEXT, exclude=["../escape"])
            self.assertEqual(
                sorted((record["kind"], record["key"]) for record in header["records"]),
                [("autotune", key), ("kernel", key), ("native", key)],
            )
            self.assertEqual(
                sorted(file["name"] for file in header["files"]),
                sorted((native, "kernel.autotune.json", "kernel.cubin", "kernel.json")),
            )
            for file in header["files"]:
                self.assertEqual(
                    payload[file["offset"] : file["offset"] + file["size"]],
                    pathlib.Path(tmp, file["key"], file["name"]).read_bytes(),
                )

    @parametrize(
        "damage",
        (
            "checksum",
            "truncated",
            "trailing",
            "malformed",
            "context",
            "occupied",
            "extent",
            "duplicate_file",
            "duplicate_record",
            "member_path",
            "group_member",
            "group_format",
            "group_members_mapping",
            "native_suffix",
            "no_binary",
            "incomplete_group",
        ),
    )
    def test_import_rejects_a_damaged_bundle_without_writing(self, damage):
        error = {
            "checksum": "Corrupt Triton runtime-cache member",
            "truncated": "Truncated Triton runtime-cache bundle",
            "trailing": "Unexpected trailing",
            "malformed": "Malformed Triton runtime-cache bundle",
            "context": "Incompatible Triton runtime-cache ABI",
            "occupied": "does not hold this runtime cache",
            "extent": "Invalid Triton runtime-cache payload extent",
            "duplicate_file": "Duplicate Triton runtime-cache member",
            "duplicate_record": "Duplicate Triton runtime-cache record",
            "member_path": "Invalid Triton runtime-cache member name",
            "group_member": "Invalid Triton runtime-cache member name",
            "group_format": "Invalid Triton runtime-cache group format",
            "group_members_mapping": "Incomplete Triton runtime-cache kernel group",
            "native_suffix": "Invalid Triton runtime-cache native member",
            "no_binary": "has no binary",
            "incomplete_group": "Incomplete or unreferenced",
        }[damage]
        from torch.compiler._triton_runtime_cache import _MAGIC, import_runtime_cache

        def kernel(header):
            return next(r for r in header["records"] if r["kind"] == "kernel")

        def rename(header, old, new):
            for entry in header["records"] + header["files"]:
                if entry.get("name") == old:
                    entry["name"] = new

        def shift(header):
            header["files"][1]["offset"] += 1

        def duplicate_file(header):
            last = header["files"][-1]
            header["files"].append(dict(last, offset=last["offset"] + last["size"]))

        with tempfile.TemporaryDirectory() as tmp:
            bundle, _, native = self._bundle(pathlib.Path(tmp, "producer"))
            consumer = pathlib.Path(tmp, "consumer")
            consumer.mkdir()
            context = self.CONTEXT
            edits = {
                "extent": shift,
                "duplicate_file": duplicate_file,
                "duplicate_record": lambda h: h["records"].append(h["records"][-1]),
                "member_path": lambda h: h["files"][0].update(name="../escape"),
                "group_member": lambda h: rename(
                    h, "kernel.autotune.json", "__grp__kernel.autotune.json"
                ),
                "group_format": lambda h: kernel(h).update(group_format="unknown"),
                "group_members_mapping": lambda h: kernel(h).update(
                    group_format="filenames",
                    members=dict.fromkeys(kernel(h)["members"]),
                ),
                "native_suffix": lambda h: rename(h, native, "launcher.txt"),
                "no_binary": lambda h: kernel(h)["members"].remove("kernel.cubin"),
                "incomplete_group": lambda h: kernel(h)["members"].append("kernel.ptx"),
            }
            if damage in edits:
                header, payload = _bundle_header(bundle)
                last = header["files"][-1]["offset"]
                bundle = _replace_bundle_header(bundle, edits[damage])
                if damage == "duplicate_file":
                    bundle += payload[last:]
            elif damage == "checksum":
                bundle = bundle[:-1] + bytes([bundle[-1] ^ 1])
            elif damage == "truncated":
                bundle = bundle[: len(_MAGIC) + 8 + 10]
            elif damage == "trailing":
                bundle += b"\0"
            elif damage == "malformed":
                bundle = _MAGIC + struct.pack("!Q", 2) + b"[]"
            elif damage == "context":
                context = {"build": "other"}
            else:
                (consumer / "partial").write_bytes(b"partial")
            before = sorted(os.listdir(tmp)), sorted(consumer.iterdir())
            with (
                _triton_cache_namespace(consumer),
                self.assertRaisesRegex(RuntimeError, error),
            ):
                import_runtime_cache(bundle, context=context)
            self.assertEqual(
                (sorted(os.listdir(tmp)), sorted(consumer.iterdir())), before
            )

    @parametrize("kind", ("native", "kernel", "group", "autotune"))
    @parametrize("damage", ("missing", "corrupt"))
    def test_import_verifies_an_already_hydrated_cache(self, kind, damage):
        from torch.compiler._triton_runtime_cache import import_runtime_cache

        with tempfile.TemporaryDirectory() as tmp:
            bundle, key, native = self._bundle(pathlib.Path(tmp, "producer"))
            consumer = pathlib.Path(tmp, "consumer")
            with _triton_cache_namespace(consumer):
                import_runtime_cache(bundle, context=self.CONTEXT)
                name = {
                    "native": native,
                    "kernel": "kernel.cubin",
                    "group": "__grp__kernel.json",
                    "autotune": "kernel.autotune.json",
                }[kind]
                member = consumer / key / name
                if damage == "missing":
                    member.unlink()
                else:
                    member.write_bytes(b"corrupt")
                with self.assertRaisesRegex(
                    RuntimeError, "Incomplete or incompatible|Unreadable"
                ):
                    import_runtime_cache(bundle, context=self.CONTEXT)

    @parametrize("winner", ("same", "different", "subset"))
    def test_import_that_loses_the_rename_checks_the_winner(self, winner):
        import hashlib

        from triton.runtime.cache import get_cache_manager

        from torch.compiler._triton_runtime_cache import (
            export_runtime_cache,
            import_runtime_cache,
        )

        with tempfile.TemporaryDirectory() as tmp:
            bundle, _, _ = self._bundle(pathlib.Path(tmp, "producer"))
            other = bundle
            if winner != "same":
                with _triton_cache_namespace(pathlib.Path(tmp, "other")):
                    _write_triton_runtime_entries()
                    get_cache_manager("cd" * 32).put(
                        b"other native",
                        "other" + sysconfig.get_config_var("EXT_SUFFIX"),
                    )
                    other = export_runtime_cache(context=self.CONTEXT)
            if winner == "subset":
                # This import places the extra entry and finds the winner's marker.
                bundle, other = other, bundle
            consumer = pathlib.Path(tmp, "consumer")
            rename = os.rename

            def race(source, destination):
                patched.side_effect = rename
                import_runtime_cache(other, context=self.CONTEXT)
                return rename(source, destination)

            with (
                _triton_cache_namespace(consumer),
                mock.patch("os.rename", side_effect=race) as patched,
            ):
                if winner == "same":
                    import_runtime_cache(bundle, context=self.CONTEXT)
                else:
                    with self.assertRaisesRegex(RuntimeError, "its own empty"):
                        import_runtime_cache(bundle, context=self.CONTEXT)
            # One rename per key, ours and the winner's.
            self.assertEqual(patched.call_count, 2 if winner == "same" else 3)
            self.assertEqual(
                (consumer / ".runtime_cache_bundle").read_text(),
                hashlib.sha256(other).hexdigest(),
            )
            self.assertEqual([p for p in os.listdir(consumer) if ".hydrate-" in p], [])

    @parametrize("consumer_exists", (False, True))
    def test_import_reports_a_failed_rename(self, consumer_exists):
        from torch.compiler._triton_runtime_cache import import_runtime_cache

        with tempfile.TemporaryDirectory() as tmp:
            bundle, _, _ = self._bundle(pathlib.Path(tmp, "producer"))
            consumer = pathlib.Path(tmp, "consumer")
            if consumer_exists:
                consumer.mkdir()
            with (
                _triton_cache_namespace(consumer),
                mock.patch("os.rename", side_effect=PermissionError("read-only")),
                self.assertRaisesRegex(PermissionError, "read-only"),
            ):
                import_runtime_cache(bundle, context=self.CONTEXT)
            self.assertEqual(list(consumer.iterdir()), [])

    @parametrize("code", ("EPERM", "EIO"))
    def test_import_without_hard_links(self, code):
        import hashlib

        from torch.compiler._triton_runtime_cache import import_runtime_cache

        with tempfile.TemporaryDirectory() as tmp:
            bundle, _, _ = self._bundle(pathlib.Path(tmp, "producer"))
            consumer = pathlib.Path(tmp, "consumer")
            marker = consumer / ".runtime_cache_bundle"
            error = OSError(getattr(errno, code), "no link")
            with (
                _triton_cache_namespace(consumer),
                mock.patch("os.link", side_effect=error),
            ):
                if code == "EPERM":
                    import_runtime_cache(bundle, context=self.CONTEXT)
                    digest = hashlib.sha256(bundle).hexdigest()
                    self.assertEqual(marker.read_text(), digest)
                else:
                    with self.assertRaisesRegex(OSError, "no link"):
                        import_runtime_cache(bundle, context=self.CONTEXT)
                    self.assertFalse(marker.exists())
            self.assertFalse(any(".hydrate-" in p.name for p in consumer.iterdir()))

    @parametrize("leftover", ("none", "foreign"))
    def test_import_completes_an_interrupted_import(self, leftover):
        from torch.compiler._triton_runtime_cache import import_runtime_cache

        with tempfile.TemporaryDirectory() as tmp:
            bundle, key, native = self._bundle(pathlib.Path(tmp, "producer"))
            consumer = pathlib.Path(tmp, "consumer")
            with _triton_cache_namespace(consumer):
                import_runtime_cache(bundle, context=self.CONTEXT)
                # An import killed after its first rename, before the marker.
                marker = consumer / ".runtime_cache_bundle"
                marker.unlink()
                shutil.rmtree(consumer / key)
                pathlib.Path(consumer, ".runtime_cache_bundle.hydrate-1-0").mkdir()
                if leftover == "foreign":
                    pathlib.Path(consumer, "cd" * 32).mkdir()
                    with self.assertRaisesRegex(RuntimeError, "its own empty"):
                        import_runtime_cache(bundle, context=self.CONTEXT)
                    return
                import_runtime_cache(bundle, context=self.CONTEXT)
                self.assertTrue(marker.is_file())
                self.assertTrue((consumer / key / native).is_file())
                # A hydrated cache still imports after Triton adds entries to it.
                pathlib.Path(consumer, "cd" * 32).mkdir()
                import_runtime_cache(bundle, context=self.CONTEXT)

    def test_import_into_a_file(self):
        from torch.compiler._triton_runtime_cache import import_runtime_cache

        with tempfile.TemporaryDirectory() as tmp:
            bundle, _, _ = self._bundle(pathlib.Path(tmp, "producer"))
            consumer = pathlib.Path(tmp, "consumer")
            consumer.write_text("not a directory")
            with (
                _triton_cache_namespace(consumer),
                self.assertRaisesRegex(RuntimeError, "not a directory"),
            ):
                import_runtime_cache(bundle, context=self.CONTEXT)

    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires CUDA and Triton")
    def test_imported_cache_launches_without_compiling(self):
        with tempfile.TemporaryDirectory() as directory:
            module = f"triton_transport_{uuid.uuid4().hex}"
            pathlib.Path(directory, module + ".py").write_text(_TRITON_TRANSPORT_KERNEL)
            for phase in ("produce", "consume"):
                out = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        _TRITON_TRANSPORT_DRIVER,
                        phase,
                        directory,
                        module,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=900,
                )
                self.assertEqual(out.returncode, 0, out.stderr)
                self.assertIn(f"transport phase ok: {phase}", out.stdout)

    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires CUDA and Triton")
    def test_export_holds_every_entry_triton_commits(self):
        import triton
        import triton.language as tl

        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with (
            # On Windows a loaded DLL can't be deleted; Triton's hip_utils .pyd in this
            # Triton cache stays loaded (CPython never unloads extension modules).
            tempfile.TemporaryDirectory(ignore_cleanup_errors=IS_WINDOWS) as tmp,
            _triton_cache_namespace(tmp),
            triton.knobs.autotuning.scope(),
        ):
            # Autotuners read this knob when they are created.
            triton.knobs.autotuning.cache = True

            @triton.autotune(
                configs=[triton.Config({"BLOCK": 64}), triton.Config({"BLOCK": 128})],
                key=["n"],
            )
            @triton.jit
            def add(x, y, out, n, BLOCK: tl.constexpr):
                offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                mask = offsets < n
                total = tl.load(x + offsets, mask=mask) + tl.load(
                    y + offsets, mask=mask
                )
                tl.store(out + offsets, total, mask=mask)

            x = torch.randn(1000, device="cuda")
            out = torch.empty_like(x)
            add[lambda meta: (triton.cdiv(x.numel(), meta["BLOCK"]),)](
                x, x, out, x.numel()
            )
            torch.cuda.synchronize()
            header, _ = _bundle_header(export_runtime_cache(context=self.CONTEXT))
            kinds = [record["kind"] for record in header["records"]]
            self.assertEqual(kinds.count("kernel"), 2)
            self.assertEqual(kinds.count("autotune"), 1)
            # Groups are rebuilt on import, so every other committed file ships.
            self.assertEqual(
                {(file["key"], file["name"]) for file in header["files"]},
                {
                    (path.parent.name, path.name)
                    for path in pathlib.Path(tmp).glob("*/*")
                    if not path.name.startswith("__grp__")
                },
            )

    @parametrize(
        "damage",
        (
            "missing_binary",
            "symlinked_binary",
            "unrecognized_autotune",
            "unreadable_autotune",
            "unreadable_group",
            "foreign_group",
            "group_outside_entry",
            "group_without_binary",
            "group_missing_metadata",
            "group_duplicate_member",
            "group_invalid_member",
            "unrecognized_file",
            "foreign_native",
            "invalid_key",
        ),
    )
    def test_export_rejects_an_incomplete_cache(self, damage):
        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with tempfile.TemporaryDirectory() as tmp, _triton_cache_namespace(tmp):
            key, _ = _write_triton_runtime_entries()
            entry = pathlib.Path(tmp, key)
            group = entry / "__grp__kernel.json"
            children = json.loads(group.read_text())["child_paths"]
            if damage == "missing_binary":
                (entry / "kernel.cubin").unlink()
                error = "Incomplete Triton runtime-cache entry"
            elif damage == "symlinked_binary":
                (entry / "kernel.cubin").rename(entry / "elsewhere")
                (entry / "kernel.cubin").symlink_to(entry / "elsewhere")
                error = "Incomplete Triton runtime-cache entry"
            elif damage == "unrecognized_autotune":
                (entry / "kernel.autotune.json").write_text("{}")
                error = "Unrecognized Triton autotuning cache entry"
            elif damage == "unreadable_autotune":
                (entry / "kernel.autotune.json").write_text('{"key"')
                error = "Unreadable Triton runtime-cache entry"
            elif damage == "unreadable_group":
                group.write_text('{"child_paths"')
                error = "Unreadable Triton runtime-cache entry"
            elif damage == "foreign_group":
                group.write_text("[]")
                error = "Incomplete Triton runtime-cache group"
            elif damage == "group_outside_entry":
                paths = {name: str(entry / name) for name in children}
                paths["kernel.cubin"] = str(pathlib.Path(tmp, "kernel.cubin"))
                group.write_text(json.dumps({"child_paths": paths}))
                error = "points outside its entry"
            elif damage == "group_without_binary":
                if isinstance(children, list):
                    children.remove("kernel.cubin")
                else:
                    del children["kernel.cubin"]
                group.write_text(json.dumps({"child_paths": children}))
                error = "no compiled binary"
            elif damage == "group_missing_metadata":
                group.write_text(json.dumps({"child_paths": ["kernel.cubin"]}))
                error = "Incomplete Triton runtime-cache group"
            elif damage == "group_duplicate_member":
                members = list(children)
                group.write_text(json.dumps({"child_paths": [*members, members[0]]}))
                error = "Incomplete Triton runtime-cache group"
            elif damage == "group_invalid_member":
                group.write_text(json.dumps({"child_paths": [[], *children]}))
                error = "Invalid Triton runtime-cache member name"
            elif damage == "unrecognized_file":
                (entry / "kernel.new_format").write_bytes(b"")
                error = "Unrecognized Triton runtime-cache files"
            elif damage == "foreign_native":
                pathlib.Path(tmp, "EF" * 26).mkdir()
                pathlib.Path(tmp, "EF" * 26, "launcher.so").write_bytes(b"")
                error = "Unrecognized Triton runtime-cache files"
            else:
                pathlib.Path(tmp, "not-a-key").mkdir()
                error = "Invalid Triton runtime-cache key"
            with self.assertRaisesRegex(RuntimeError, error):
                export_runtime_cache(context=self.CONTEXT)

    def test_export_skips_what_triton_never_reads(self):
        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with tempfile.TemporaryDirectory() as tmp, _triton_cache_namespace(tmp):
            key, _ = _write_triton_runtime_entries()
            expected, _ = _bundle_header(export_runtime_cache(context=self.CONTEXT))
            pathlib.Path(tmp, key, "lock").write_bytes(b"")
            pathlib.Path(tmp, key, "tmp.pid_1_2").mkdir()
            # The stage files of a compile ptxas rejected, with no group.
            failed = pathlib.Path(tmp, "GH" * 26)
            failed.mkdir()
            (failed / "kernel.ttir").write_text("ir")
            (failed / "kernel.ptx").write_text("ptx")
            header, _ = _bundle_header(export_runtime_cache(context=self.CONTEXT))
            self.assertEqual(header, expected)

    def test_export_accepts_an_unnormalized_cache_dir(self):
        import triton

        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with tempfile.TemporaryDirectory() as tmp, _triton_cache_namespace(tmp):
            triton.knobs.cache.dir = os.path.join(tmp, "..", os.path.basename(tmp))
            _write_triton_runtime_entries()
            header, _ = _bundle_header(export_runtime_cache(context=self.CONTEXT))
            self.assertEqual(len(header["records"]), 3)

    def test_export_succeeds_after_a_failed_export(self):
        import hashlib

        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with tempfile.TemporaryDirectory() as tmp, _triton_cache_namespace(tmp):
            _write_triton_runtime_entries()
            with (
                mock.patch("os.replace", side_effect=OSError("disk full")),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                export_runtime_cache(context=self.CONTEXT)
            marker = pathlib.Path(tmp, ".runtime_cache_bundle")
            leftover = pathlib.Path(tmp, ".runtime_cache_bundle.tmp")
            self.assertFalse(marker.exists())
            self.assertFalse(leftover.exists())
            leftover.write_text("partial")
            bundle = export_runtime_cache(context=self.CONTEXT)
            header, _ = _bundle_header(bundle)
            self.assertEqual(len(header["records"]), 3)
            self.assertEqual(marker.read_text(), hashlib.sha256(bundle).hexdigest())
            self.assertFalse(leftover.exists())

    def test_export_requires_a_private_file_cache(self):
        import triton
        from triton.runtime.cache import FileCacheManager

        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with tempfile.TemporaryDirectory() as tmp, _triton_cache_namespace(tmp):
            with mock.patch.dict(os.environ):
                del os.environ["TRITON_CACHE_DIR"]
                with self.assertRaisesRegex(RuntimeError, "explicit absolute"):
                    export_runtime_cache(context=self.CONTEXT)
            with mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": "relative"}):
                with self.assertRaisesRegex(RuntimeError, "explicit absolute"):
                    export_runtime_cache(context=self.CONTEXT)
            with mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": f"{tmp}-other"}):
                with self.assertRaisesRegex(RuntimeError, "Triton to use"):
                    export_runtime_cache(context=self.CONTEXT)
            link = pathlib.Path(f"{tmp}-link")
            link.symlink_to(tmp)
            self.addCleanup(link.unlink)
            with mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": str(link)}):
                triton.knobs.cache.dir = str(link)
                with self.assertRaisesRegex(RuntimeError, "not a symlink"):
                    export_runtime_cache(context=self.CONTEXT)
            triton.knobs.cache.dir = tmp
            triton.knobs.cache.manager_class = type("Custom", (FileCacheManager,), {})
            with self.assertRaisesRegex(RuntimeError, "custom cache manager"):
                export_runtime_cache(context=self.CONTEXT)

    def test_export_of_a_cache_triton_never_created(self):
        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp, "triton")
            with _triton_cache_namespace(root):
                header, payload = _bundle_header(
                    export_runtime_cache(context=self.CONTEXT)
                )
            self.assertEqual(
                (header["records"], header["files"], payload), ([], [], b"")
            )
            self.assertTrue(root.is_dir())
            occupied = pathlib.Path(tmp, "file")
            occupied.write_text("not a directory")
            with (
                _triton_cache_namespace(occupied),
                self.assertRaisesRegex(RuntimeError, "not a directory"),
            ):
                export_runtime_cache(context=self.CONTEXT)
            with (
                _triton_cache_namespace(occupied / "triton"),
                self.assertRaisesRegex(RuntimeError, "Cannot create"),
            ):
                export_runtime_cache(context=self.CONTEXT)

    def test_export_records_context_as_json(self):
        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with tempfile.TemporaryDirectory() as tmp, _triton_cache_namespace(tmp):
            _write_triton_runtime_entries()
            header, _ = _bundle_header(export_runtime_cache(context={"cuda": (12, 4)}))
            self.assertEqual(header["compatibility"]["context"], {"cuda": [12, 4]})
            for context in (object(), {"x": float("nan")}):
                with self.assertRaisesRegex(RuntimeError, "JSON-serializable"):
                    export_runtime_cache(context=context)


@skipIfTorchDynamo("precompile captures cannot run under dynamo wrapping")
@instantiate_parametrized_tests
class TestPrecompileNoCompilation(TestCase):
    @parametrize("damage", ("corrupt", "format", "version"))
    def test_strict_load_rejects_bad_envelope_before_execution(self, damage):
        artifact, cache = _capture_files(
            self, lambda x: x.sin(), [(torch.ones(4),)], backend="eager"
        )
        if damage == "corrupt":
            with open(cache, "r+b") as f:
                f.truncate(20)
        else:
            _rewrite_envelope(cache, **{damage: "incompatible"})
        with (
            mock.patch("torch._precompile._make_inlined_forward") as execute,
            self.assertRaisesRegex(PrecompileError, "strict precompile.load"),
            torch.compiler.precompile.no_compilation(),
        ):
            load(artifact, cache)
        execute.assert_not_called()

    @parametrize("failure", ("missing", "none", "empty", "exception"))
    def test_strict_load_requires_successful_cache_hydration(self, failure):
        from torch.compiler._cache import CacheInfo

        artifact, cache = _capture_files(
            self, _no_compilation_inductor_graph, [(torch.ones(4),)], backend="inductor"
        )
        if failure == "missing":
            _rewrite_envelope(cache, artifact=None)
        with (
            mock.patch(
                "torch.compiler.load_cache_artifacts",
                return_value=CacheInfo() if failure == "empty" else None,
                side_effect=(
                    RuntimeError("corrupt cache") if failure == "exception" else None
                ),
            ),
            mock.patch("torch._precompile._make_inlined_forward") as execute,
            self.assertRaisesRegex(PrecompileError, "strict precompile.load"),
            torch.compiler.precompile.no_compilation(),
        ):
            load(artifact, cache)
        execute.assert_not_called()

    @parametrize("tracer", ("make_fx", "dynamo"))
    def test_strict_load_runs_inductor_artifact_on_warm_disk_cache(self, tracer):
        from torch._inductor.utils import clear_caches, fresh_cache

        x = torch.ones(2, 8)
        with fresh_cache():
            artifact, cache = _capture_files(
                self,
                _no_compilation_inductor_graph,
                [(x,)],
                backend="inductor",
                dynamic=False,
                tracer=MakeFxTracer() if tracer == "make_fx" else None,
            )
            # A new process on the capture host: kernel binaries on disk, none in
            # memory. A cold host needs the frozen kernels a capture writes.
            clear_caches()
            with torch.compiler.precompile.no_compilation(), torch.no_grad():
                self.assertEqual(
                    load(artifact, cache)(x), _no_compilation_inductor_graph(x)
                )

    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires CUDA and Triton")
    def test_strict_load_emits_and_rechecks_triton_bundle_from_cold_cache(self):
        import torch._inductor.config as ind_config
        from torch._inductor import triton_bundler
        from torch._inductor.utils import fresh_cache

        x = torch.ones(2, 8, device="cuda")
        # Capture records no runtime autotuning decision, so a kernel with more
        # than one config (ROCm's pointwise default) would autotune at strict load.
        with fresh_cache(), ind_config.patch({"triton.autotune_pointwise": False}):
            artifact, cache = _capture_files(
                self,
                _no_compilation_inductor_graph,
                [(x,)],
                backend="inductor",
                dynamic=False,
            )
        check = triton_bundler.TritonBundler._check_existing_kernel
        with (
            fresh_cache(),
            mock.patch.object(
                triton_bundler.TritonBundler, "_check_existing_kernel", wraps=check
            ) as checked,
            torch.compiler.precompile.no_compilation(),
            torch.no_grad(),
        ):
            # The second load finds the kernel directories the first one emitted.
            for _ in range(2):
                self.assertEqual(
                    load(artifact, cache)(x), _no_compilation_inductor_graph(x)
                )
        self.assertTrue(checked.called)
        self.assertTrue(
            any(
                a.filename.endswith(".json")
                for call in checked.call_args_list
                for a in call.args[1].artifacts
            )
        )

    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires CUDA and Triton")
    def test_strict_load_runs_dual_index_dtype_int64_version_tuned_at_replay(self):
        """A DynamoTracer capture that leaves tuning to the replay (incremental
        autotuning: _tunes_at_replay) does not pin triton.autotune_at_compile_time on,
        so with dual_index_dtype_kernels it builds an int32 and an int64 version of a
        kernel. The int64 version is compiled during the capture, not on its first
        launch, so the artifact holds it: served under no_compilation(), an input past
        int32 runs it without compiling. The int32 limit is lowered to 64K elements so
        that a small input passes it. The kernel is pointwise with one config, so the
        int64 version, which no captured call launches, needs no tuning at replay:
        this build has no incremental autotuner to tune it there."""
        import sympy

        import torch._dynamo._capture_patches as capture_patches
        import torch._dynamo.precompile_package as precompile_package
        import torch._inductor.config as ind_config
        from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch._inductor.utils import fresh_cache

        int32_index_conditions = SIMDKernelFeatures.int32_index_conditions

        def lowered(self):
            conds = int32_index_conditions(self)
            return conds and [sympy.Le(cond.lhs, 64 * 1024) for cond in conds]

        x = torch.ones(64, 512, device="cuda")
        with (
            fresh_cache(),
            ind_config.patch(
                {"triton.autotune_pointwise": False, "dual_index_dtype_kernels": True}
            ),
            mock.patch.object(SIMDKernelFeatures, "int32_index_conditions", lowered),
            # Without an incremental autotuner in this build, act as if the capture
            # tuned at replay.
            mock.patch.object(
                capture_patches, "_tunes_at_replay", lambda options: True
            ),
            mock.patch.object(
                precompile_package, "_tunes_at_replay", lambda options: True
            ),
        ):
            artifact, cache = _capture_files(
                self,
                _dual_index_dtype_pointwise_graph,
                [(x,)],
                backend="inductor",
                dynamic=True,
            )
        launched = []
        run = CachingAutotuner.run

        def record(kernel, *args, **kwargs):
            launched.append(kernel.inductor_meta["kernel_name"])
            return run(kernel, *args, **kwargs)

        with (
            fresh_cache(),
            mock.patch.object(CachingAutotuner, "run", record),
            torch.compiler.precompile.no_compilation(),
            torch.no_grad(),
        ):
            loaded = load(artifact, cache)
            # 64 rows fit the lowered limit; 256 * 512 elements pass it.
            for rows, version in ((64, "_i32_"), (256, "_i64_")):
                launched.clear()
                y = torch.ones(rows, 512, device="cuda")
                self.assertEqual(loaded(y), _dual_index_dtype_pointwise_graph(y))
                self.assertEqual(len(launched), 1)
                self.assertIn(version, launched[0])

    def test_strict_loaded_artifact_rejects_shape_miss(self):
        expected = _no_compilation_single_graph(torch.ones(2, 8))
        artifact, cache = _capture_files(
            self,
            _no_compilation_single_graph,
            [(torch.ones(2, 8),)],
            backend="eager",
            dynamic=False,
        )
        with torch.compiler.precompile.no_compilation(), torch.no_grad():
            loaded = load(artifact, cache)
            self.assertEqual(loaded(torch.ones(2, 8)), expected)
            with self.assertRaisesRegex(RuntimeError, "no captured variant"):
                loaded(torch.ones(3, 8))

    def _emit_triton_bundle(self, existing_payload, cache_dir=None):
        from torch._inductor import config, triton_bundler

        if cache_dir is None:
            temp_dir = tempfile.TemporaryDirectory()
            self.addCleanup(temp_dir.cleanup)
            cache_dir = temp_dir.name
        directory = os.path.join(cache_dir, "kernel_hash")
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "kernel.cubin"), "wb") as f:
            f.write(existing_payload)
        # The bundle stores the kernel directory in .json files as [REPLACE].
        with open(os.path.join(directory, "kernel.json"), "wb") as f:
            f.write(
                b'{"path": "'
                + json.dumps(directory)[1:-1].encode()
                + b'/kernel.cubin"}'
            )
        bundle = triton_bundler.TritonBundle(
            kernel_artifacts=[
                triton_bundler.TritonKernelArtifacts(
                    kernel_hash="kernel_hash",
                    device=0,
                    artifacts=[
                        triton_bundler.TritonKernelArtifact("kernel.cubin", b"binary"),
                        triton_bundler.TritonKernelArtifact(
                            "kernel.json", b'{"path": "[REPLACE]/kernel.cubin"}'
                        ),
                    ],
                )
            ],
            static_autotuners=[],
        )
        with (
            config.patch(
                bundle_triton_into_fx_graph_cache=True,
                use_static_triton_launcher=False,
            ),
            mock.patch.object(
                triton_bundler, "triton_cache_dir", return_value=cache_dir
            ),
        ):
            return triton_bundler.TritonBundler.read_and_emit(bundle)

    def test_strict_triton_bundle_compares_group_filenames(self):
        from torch._inductor.triton_bundler import (
            TritonBundler,
            TritonKernelArtifact,
            TritonKernelArtifacts,
        )

        name = "__grp__kernel.json"
        members = ["kernel.cubin", "kernel.json"]
        captured = json.dumps({"child_paths": members}, indent=1).encode()
        artifacts = TritonKernelArtifacts(
            "kernel_hash", 0, [TritonKernelArtifact(name, captured)]
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            torch.compiler.precompile.no_compilation(),
        ):
            group = pathlib.Path(directory, name)
            group.write_text(json.dumps({"child_paths": members}))
            TritonBundler._check_existing_kernel(directory, artifacts)
            paths = {member: os.path.join(directory, member) for member in members}
            for children in (members[:1], members[::-1], paths):
                group.write_text(json.dumps({"child_paths": children}))
                with self.assertRaisesRegex(PrecompileError, "incompatible"):
                    TritonBundler._check_existing_kernel(directory, artifacts)

    def test_strict_triton_bundle_accepts_matching_kernel_dir(self):
        with torch.compiler.precompile.no_compilation():
            self.assertIsNotNone(self._emit_triton_bundle(b"binary"))

    @unittest.skipIf(sys.platform == "win32", "os.replace race is POSIX only")
    @parametrize("race", (False, True))
    def test_strict_triton_bundle_rejects_mismatched_kernel_dir(self, race):
        from torch._inductor import triton_bundler

        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        cache_dir = temp_dir.name
        with (
            # The directory looks empty at the check, then another process fills
            # it before os.replace.
            mock.patch.object(triton_bundler.os, "listdir", return_value=[])
            if race
            else contextlib.nullcontext(),
            torch.compiler.precompile.no_compilation(),
            self.assertRaisesRegex(PrecompileError, "kernel.cubin"),
        ):
            self._emit_triton_bundle(b"stale", cache_dir)
        self.assertEqual(os.listdir(cache_dir), ["kernel_hash"])
        self.assertIsNotNone(self._emit_triton_bundle(b"stale", cache_dir))

    def test_strict_static_autotuner_load_raises_on_missing_cubin(self):
        from torch._inductor import triton_bundler

        compile_result = mock.Mock()
        compile_result.reload_cubin_path.side_effect = RuntimeError("missing cubin")
        autotuner = mock.Mock(kernel_name="kernel")
        autotuner.kernel.compile_results = [compile_result]
        self.assertEqual(triton_bundler.TritonBundler.load_autotuners([autotuner]), [])
        with (
            torch.compiler.precompile.no_compilation(),
            self.assertRaisesRegex(PrecompileError, "cubin for kernel") as raised,
        ):
            triton_bundler.TritonBundler.load_autotuners([autotuner])
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    def test_no_compilation_covers_background_threads_and_restores(self):
        from concurrent.futures import ThreadPoolExecutor

        from torch.compiler._no_compile import is_compilation_forbidden

        env = "TORCH_PRECOMPILE_NO_COMPILATION"
        previous = os.environ.get(env)
        compiled = torch.compile(lambda x: x.sin(), backend="eager")
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = torch.compiler.precompile.no_compilation()
            second = torch.compiler.precompile.no_compilation()
            first.__enter__()
            second.__enter__()
            try:
                first.__exit__(None, None, None)
                self.assertTrue(is_compilation_forbidden())
                self.assertEqual(os.environ.get(env), "1")
                future = pool.submit(compiled, torch.ones(4))
                with self.assertRaisesRegex(
                    PrecompileError, "forbids Dynamo graph compilation"
                ):
                    future.result()
            finally:
                second.__exit__(None, None, None)
            self.assertFalse(is_compilation_forbidden())
            self.assertEqual(os.environ.get(env), previous)
            self.assertEqual(
                pool.submit(compiled, torch.ones(4)).result(), torch.ones(4).sin()
            )

    def test_no_compilation_is_not_suppressed(self):
        compiled = torch.compile(lambda x: x.cos(), backend="eager")
        with (
            torch._dynamo.config.patch(suppress_errors=True),
            torch.compiler.precompile.no_compilation(),
            self.assertRaisesRegex(PrecompileError, "forbids Dynamo graph compilation"),
        ):
            compiled(torch.ones(4))

    def test_backend_no_compilation_error_is_not_suppressed(self):
        # Another thread can enter no_compilation() after this frame passed
        # Dynamo's check, so Inductor raises from inside the backend.
        def backend(gm, example_inputs):
            raise PrecompileError(
                "precompile.no_compilation() forbids Inductor graph compilation"
            )

        compiled = torch.compile(lambda x: x.cos(), backend=backend)
        with (
            torch._dynamo.config.patch(suppress_errors=True),
            self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed,
                "forbids Inductor graph compilation",
            ),
        ):
            compiled(torch.ones(4))

    def test_no_compilation_rejects_inductor_graph_compilation(self):
        from torch._inductor.compile_fx import compile_fx

        gm = torch.fx.symbolic_trace(lambda x: x.sin())
        with (
            torch.compiler.precompile.no_compilation(),
            self.assertRaisesRegex(PrecompileError, "Inductor graph compilation"),
        ):
            compile_fx(gm, [torch.ones(4)])

    def test_no_compilation_does_not_disable_triton(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("TRITON_DISABLE_COMPILATION", None)
            with torch.compiler.precompile.no_compilation():
                self.assertNotIn("TRITON_DISABLE_COMPILATION", os.environ)

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_no_compilation_rejects_late_triton_cache_miss_before_dispatch(self):
        from torch._inductor.async_compile import AsyncCompile, CompiledTritonKernels

        with (
            torch.compiler.precompile.no_compilation(),
            mock.patch.object(CompiledTritonKernels, "get", return_value=None),
            mock.patch.object(AsyncCompile, "use_process_pool") as readiness,
            mock.patch.object(AsyncCompile, "process_pool") as pool,
            self.assertRaisesRegex(PrecompileError, "Triton kernel cache miss"),
        ):
            AsyncCompile().triton("missing_kernel", "missing bundled kernel")
        readiness.assert_not_called()
        pool.assert_not_called()

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_no_compilation_loads_cached_kernel_without_compile_pool(self):
        from torch._inductor.async_compile import AsyncCompile, CompiledTritonKernels
        from torch._inductor.codecache import CodeCacheFuture

        future = mock.Mock(spec=CodeCacheFuture)
        with (
            torch.compiler.precompile.no_compilation(),
            mock.patch.object(CompiledTritonKernels, "get", return_value=future),
            mock.patch.object(AsyncCompile, "use_process_pool") as readiness,
            mock.patch.object(AsyncCompile, "process_pool") as pool,
        ):
            self.assertIs(
                AsyncCompile().triton("cached_kernel", "bundled kernel"),
                future.result.return_value,
            )
        future.result.assert_called_once_with()
        readiness.assert_not_called()
        pool.assert_not_called()

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_no_compilation_rejects_kernel_compile_and_autotune(self):
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        autotuner = mock.Mock(spec=CachingAutotuner)
        with torch.compiler.precompile.no_compilation():
            with self.assertRaisesRegex(PrecompileError, "Triton kernel compilation"):
                CachingAutotuner._precompile_config(autotuner, mock.Mock())
            with self.assertRaisesRegex(PrecompileError, "Triton kernel benchmarking"):
                CachingAutotuner.bench(autotuner, mock.Mock())
            with self.assertRaisesRegex(PrecompileError, "Triton kernel autotuning"):
                CachingAutotuner.autotune_to_one_config(autotuner)
        self.assertEqual(autotuner.mock_calls, [])


def _static_runtime_kernel(block):
    """A CachingAutotuner whose only launcher statically launches XBLOCK=block."""
    import triton

    from torch._inductor.runtime.triton_heuristics import (
        _ConstRepr,
        CachingAutotuner,
        StaticTritonCompileResult,
    )

    config = triton.Config({"XBLOCK": block})
    result = StaticTritonCompileResult(
        types.SimpleNamespace(cubin_raw=b"binary", name="runtime_kernel"),
        config,
        {"selected_block": block},
        {"kernel_name": "runtime_kernel"},
    )
    kernel = CachingAutotuner.__new__(CachingAutotuner)
    kernel.fn = types.SimpleNamespace(
        fn=_no_compilation_single_graph,
        __globals__={},
        used_global_vals={},
        repr=_ConstRepr("runtime_kernel"),
        _hash_lock=threading.RLock(),
    )
    kernel.inductor_meta = {"kernel_name": "runtime_kernel"}
    kernel.lock = threading.Lock()
    kernel.compile_results = [result]
    kernel.launchers = [types.SimpleNamespace(config=config, _compile_result=result)]
    kernel._cached_launcher = kernel.launchers[0]
    kernel.benchmark_failure_reasons = {}
    kernel._plugins = []
    kernel._reload_kernel = None
    return kernel


@contextlib.contextmanager
def _producer_triton_cache(directory):
    if not HAS_TRITON:
        yield
        return
    import triton

    with (
        triton.knobs.cache.scope(),
        triton.knobs.autotuning.scope(),
        mock.patch.dict(
            os.environ,
            {"TRITON_CACHE_AUTOTUNING": "1", "TRITON_CACHE_DIR": str(directory)},
        ),
    ):
        # knobs.cache.dir reads TRITON_CACHE_DIR unless assigned, so later env
        # patches (fresh_cache, a test's own directory) still take effect.
        triton.knobs.cache.manager_class = None
        triton.knobs.autotuning.cache = True
        yield


@contextlib.contextmanager
def _triton_settings_unchanged(test):
    # A warm TRITON_CACHE_DIR no import could use, so repointing it is visible.
    import triton

    knobs = triton.knobs
    with (
        tempfile.TemporaryDirectory() as warm,
        mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": warm}),
        knobs.cache.scope(),
        knobs.autotuning.scope(),
    ):
        pathlib.Path(warm, "kernel").mkdir()
        knobs.autotuning.cache = False
        yield
        test.assertEqual(os.environ.get("TRITON_CACHE_DIR"), warm)
        test.assertEqual(knobs.cache.dir, warm)
        test.assertFalse(knobs.autotuning.cache)


class _FakeTritonRuntimeCache:
    """Stands in for a triton.runtime.cache that can export its runtime cache."""

    def __init__(self, root):
        self.root = root
        self.imports = []

    def runtime_cache_root(self):
        return self.root

    def export_runtime_cache(self, *, context):
        return f"runtime cache from {self.root}".encode()

    def _decode(self, bundle, context):
        return [], {}

    def import_runtime_cache(self, payload, *, context):
        self.imports.append((payload, self.root))


@contextlib.contextmanager
def _replace_module(name, module):
    # mock.patch.dict(sys.modules) restores the whole dict on exit, dropping modules
    # first imported inside it; re-importing those can re-run registrations.
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


@contextlib.contextmanager
def _fake_triton_runtime_cache(root):
    import triton

    from torch.compiler import _runtime_cache

    fake = _FakeTritonRuntimeCache(root)
    with (
        triton.knobs.autotuning.scope(),
        mock.patch.object(_runtime_cache, "_triton_runtime_cache", return_value=fake),
        # A capture ships whatever root the fake has when it starts.
        mock.patch.object(
            _runtime_cache, "_own_triton_cache", lambda settings: str(fake.root)
        ),
        mock.patch.object(_runtime_cache, "_imported_triton_runtime", set()),
    ):
        triton.knobs.autotuning.cache = True
        yield fake


_RUNTIME_CACHE_MODULE = """
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[triton.Config({"BLOCK": 64}), triton.Config({"BLOCK": 128})],
    key=["n"],
)
@triton.jit
def _scale_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) * 3, mask=mask)


@torch.library.custom_op("precompile_runtime_test::scale", mutates_args=())
def scale(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    _scale_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](x, out, n)
    return out


@scale.register_fake
def _(x):
    return torch.empty_like(x)


def fn(x, w):
    y = (x.sin() * 2 + x.cos()).relu()
    return torch.ops.precompile_runtime_test.scale.default((y @ w).softmax(-1))
"""


_FRESH_REPLAY_PRELUDE = """
import os
import sys

phase, directory, module = sys.argv[1:4]
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(directory, phase, "inductor")
# Neither phase sets TRITON_CACHE_DIR or TRITON_CACHE_AUTOTUNING: capture and
# load pick Triton's cache directory and autotuning cache themselves.
os.environ.pop("TRITON_CACHE_DIR", None)
os.environ.pop("TRITON_CACHE_AUTOTUNING", None)
if phase == "replay":
    os.environ["TORCH_PRECOMPILE_NO_COMPILATION"] = "1"

import torch
from triton.runtime.cache import FileCacheManager

sys.path.insert(0, directory)
fn = __import__(module).fn
pc = torch.compiler.precompile
artifact = os.path.join(directory, "artifact.py")
cache = os.path.join(directory, "artifact.cache")
torch._inductor.config.use_static_cuda_launcher = True


def inputs(seed, requires_grad=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(64, 128, device="cuda", generator=g, requires_grad=requires_grad)
    w = torch.randn(128, 32, device="cuda", generator=g, requires_grad=requires_grad)
    return x, w


# A Triton JIT compile writes through the cache manager; replaying from the
# imported runtime cache writes nothing. The runtime-cache transport refuses a
# custom manager_class, so record in place.
writes = []
put = FileCacheManager.put


def recording_put(self, data, filename, binary=True):
    writes.append(filename)
    return put(self, data, filename, binary=binary)
"""


_RUNTIME_CACHE_DRIVER = (
    _FRESH_REPLAY_PRELUDE
    + """
expected_path = os.path.join(directory, "expected.pt")
if phase == "capture":
    tracer = pc.DynamoTracer(require_no_risky_drops=False)
    # Tunes _scale_kernel before the capture: the capture tunes it again.
    torch.save([fn(*inputs(seed)) for seed in range(2, 4)], expected_path)
    with pc.capture(fn, artifact_path=artifact, cache_path=cache, tracer=tracer) as cap:
        for seed in range(2):
            cap(*inputs(seed))
else:
    expected = torch.load(expected_path)
    FileCacheManager.put = recording_put
    with pc.no_compilation():
        loaded = pc.load(artifact, cache)
        for seed, reference in zip(range(2, 4), expected):
            torch.testing.assert_close(loaded(*inputs(seed)), reference)
    assert not writes, writes
print("runtime cache phase ok:", phase)
"""
)


_NEVER_RUN_BACKWARD_MODULE = """
def fn(x, w):
    return (x @ w).softmax(-1)
"""


_NEVER_RUN_BACKWARD_DRIVER = (
    _FRESH_REPLAY_PRELUDE
    + """
from torch._inductor.runtime.triton_heuristics import CachingAutotuner

# The runtime-cache export refuses a kernel whose coordinate descent has not
# run, so compile-time tuning must finish it for the never-run backward too.
torch._inductor.config.coordinate_descent_tuning = True
# Both config autotuning and coordinate descent benchmark through bench.
benchmarked = []
bench = CachingAutotuner.bench


def recording_bench(self, *args, **kwargs):
    benchmarked.append((self.is_backward, len(self.launchers)))
    return bench(self, *args, **kwargs)


CachingAutotuner.bench = recording_bench
if phase == "capture":
    tracer = pc.DynamoTracer(require_no_risky_drops=False)
    with pc.capture(fn, artifact_path=artifact, cache_path=cache, tracer=tracer) as cap:
        # Lowers the backward too, but no call runs it.
        cap(*inputs(0, requires_grad=True))
    # The backward was tuned across its configs while it lowered.
    assert any(bw and n > 1 for bw, n in benchmarked), benchmarked
else:
    x, w = inputs(0, requires_grad=True)
    expected = fn(x, w)
    expected.sum().backward()
    FileCacheManager.put = recording_put
    x2, w2 = inputs(0, requires_grad=True)
    with pc.no_compilation():
        loaded = pc.load(artifact, cache)
        out = loaded(x2, w2)
        out.sum().backward()
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(x2.grad, x.grad)
    torch.testing.assert_close(w2.grad, w.grad)
    # Neither a Triton compile nor a tuning benchmark ran for the backward.
    assert not writes, writes
    assert not benchmarked, benchmarked
print("never-run backward phase ok:", phase)
"""
)


_MULTI_KERNEL_MODULE = """
def fn(x, w):
    return x.softmax(-1) + x.sum(-1, keepdim=True)
"""


_MULTI_KERNEL_DRIVER = (
    _FRESH_REPLAY_PRELUDE
    + """
from torch._inductor.codegen.multi_kernel import MultiKernelCall
from torch._inductor.runtime.triton_heuristics import CachingAutotuner

torch._inductor.config.triton.multi_kernel = 1
# The positive control's picked sub-kernel must not satisfy the capture's check.
os.environ["TORCHINDUCTOR_DISABLE_MULTI_KERNEL_CACHE"] = "1"
benchmarked = []
bench = CachingAutotuner.bench
benchmark_sub_kernels = MultiKernelCall.benchmark_sub_kernels


def recording_bench(self, *args, **kwargs):
    benchmarked.append("config")
    return bench(self, *args, **kwargs)


def recording_benchmark_sub_kernels(self, *args, **kwargs):
    benchmarked.append("sub-kernel")
    return benchmark_sub_kernels(self, *args, **kwargs)


CachingAutotuner.bench = recording_bench
MultiKernelCall.benchmark_sub_kernels = recording_benchmark_sub_kernels
x, w = inputs(0)
make_fx = sys.argv[4] == "make_fx"
if phase == "capture":
    # Positive control: outside a capture this fn does build a multi-kernel.
    with torch._inductor.config.patch({"triton.autotune_at_compile_time": False}):
        torch.compile(fn)(x, w)
    assert "sub-kernel" in benchmarked, benchmarked
    benchmarked.clear()
    torch._dynamo.reset()
    if make_fx:
        tracer = pc.MakeFxTracer()
    else:
        tracer = pc.DynamoTracer(require_no_risky_drops=False)
    with pc.capture(fn, artifact_path=artifact, cache_path=cache, tracer=tracer) as cap:
        cap(x, w)
    assert "sub-kernel" not in benchmarked, benchmarked
elif make_fx:
    # A MakeFxTracer artifact freezes no runtime cache: its kernels compile on load.
    os.environ.pop("TORCH_PRECOMPILE_NO_COMPILATION")
    torch.testing.assert_close(pc.load(artifact, cache)(x, w), fn(x, w))
    assert "sub-kernel" not in benchmarked, benchmarked
else:
    FileCacheManager.put = recording_put
    with pc.no_compilation():
        out = pc.load(artifact, cache)(x, w)
    torch.testing.assert_close(out, fn(x, w))
    assert not writes, writes
    assert not benchmarked, benchmarked
print("multi-kernel phase ok:", phase)
"""
)


def _multi_kernel_hints_gemm(a, b):
    return (a @ b).relu()


def _user_stream_fn(x):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        y = x * 3
    torch.cuda.current_stream().wait_stream(s)
    return x * 2 + y


@skipIfTorchDynamo("precompile captures cannot run under dynamo wrapping")
@instantiate_parametrized_tests
class TestPrecompileRuntimeCache(TestCase):
    def setUp(self):
        super().setUp()
        # Restores the Triton settings a serving-side import turns on for the
        # process, and gives it a cache directory to import into.
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(_producer_triton_cache(pathlib.Path(directory, "triton")))

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    @parametrize("tuning", ("rblock", "coordesc", "combo"))
    def test_static_export_preserves_late_winner(self, tuning):
        from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult
        from torch.compiler._runtime_cache import _freeze_triton_kernel

        original = _static_runtime_kernel(32)
        kernel = _static_runtime_kernel(64)
        kernel.compile_results = original.compile_results
        launcher = kernel.launchers[0]
        if tuning == "coordesc":
            kernel.inductor_meta["coordinate_descent_tuning"] = True
            kernel._should_coordesc_tune = True
            launcher.config.found_by_coordesc = True
        elif tuning == "combo":
            kernel.inductor_meta["combo_tuning_groups"] = [{"group": 0}]
            launcher.config.found_by_combo_autotune = True
        unexecuted = _static_runtime_kernel(128)
        unexecuted.launchers = []
        unexecuted._cached_launcher = None
        original_results = kernel.compile_results
        original_launchers = kernel.launchers
        original_fn = kernel.fn.fn
        with mock.patch.object(StaticTritonCompileResult, "reload_cubin_path"):
            payload, *_ = _freeze_triton_kernel("source", [unexecuted, kernel])
        saved = pickle.loads(payload)
        self.assertEqual(saved.cache_key, "source")
        self.assertEqual(saved.kernel.compile_results[0].config.kwargs, {"XBLOCK": 64})
        self.assertEqual(
            saved.kernel.compile_results[0].compile_meta, {"selected_block": 64}
        )
        self.assertEqual(saved.kernel.launchers, [])
        self.assertIsNone(saved.kernel._cached_launcher)
        self.assertIsNone(saved.kernel.fn.fn)
        self.assertIs(kernel.compile_results, original_results)
        self.assertIs(kernel.launchers, original_launchers)
        self.assertIs(kernel._cached_launcher, launcher)
        self.assertIs(kernel.fn.fn, original_fn)

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_static_export_failure_leaves_live_kernel(self):
        from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult
        from torch.compiler._runtime_cache import (
            _freeze_triton_kernel,
            _UnresolvedTritonExport,
        )

        kernel = _static_runtime_kernel(64)
        kernel.compile_results[0].kernel.cubin_raw = None
        evicted = _static_runtime_kernel(32)
        evicted.compile_results[0].kernel.cubin_raw = None
        original_results = kernel.compile_results
        original_launchers = kernel.launchers
        original_fn = kernel.fn.fn
        with (
            mock.patch.object(
                StaticTritonCompileResult,
                "reload_cubin_path",
                side_effect=RuntimeError("missing selected binary"),
            ),
            self.assertRaises(_UnresolvedTritonExport) as failure,
        ):
            _freeze_triton_kernel("source", [kernel, evicted])
        rejected = failure.exception.sources[0]["instances"]
        self.assertEqual(
            [(r["reason"], r["error"]) for r in rejected],
            [("cubin_unavailable", "missing selected binary")] * 2,
        )
        self.assertIs(kernel.compile_results, original_results)
        self.assertIs(kernel.launchers, original_launchers)
        self.assertIs(kernel._cached_launcher, original_launchers[0])
        self.assertIs(kernel.fn.fn, original_fn)
        kernel.launchers = []
        with self.assertRaisesRegex(RuntimeError, "no fully resolved static launcher"):
            _freeze_triton_kernel("source", [kernel])

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_static_export_keeps_incremental_candidates(self):
        from torch._inductor.runtime.triton_heuristics import CachingAutotunerPlugin
        from torch.compiler._runtime_cache import _freeze_triton_kernel

        class Holding(CachingAutotunerPlugin):
            def holds_candidates(self, autotuner):
                return True

        kernel = _static_runtime_kernel(32)
        kernel.compile_results = [
            _static_runtime_kernel(block).compile_results[0] for block in (32, 64, 128)
        ]
        launchers = kernel.launchers = []
        kernel._cached_launcher = None
        # As incremental autotuning does while it is still timing the candidates.
        kernel._plugins = [Holding()]
        kernel.inductor_meta["coordinate_descent_tuning"] = True
        kernel.inductor_meta["combo_tuning_groups"] = [{"group": 0}]
        # A sibling that finished tuning, recorded later and never fast-path cached.
        tuned = _static_runtime_kernel(256)
        tuned._cached_launcher = None
        payload, tuning, _ = _freeze_triton_kernel("source", [kernel])
        sibling, sibling_tuning, _ = _freeze_triton_kernel("source", [kernel, tuned])
        saved = pickle.loads(payload).kernel
        blocks = [result.config.kwargs["XBLOCK"] for result in saved.compile_results]
        self.assertEqual(blocks, [32, 64, 128])
        self.assertTrue(tuning)
        self.assertFalse(saved.inductor_meta["coordinate_descent_tuning"])
        self.assertIsNone(saved.inductor_meta["combo_tuning_groups"])
        self.assertTrue(kernel.inductor_meta["coordinate_descent_tuning"])
        self.assertEqual(len(kernel.compile_results), 3)
        self.assertIs(kernel.launchers, launchers)
        self.assertEqual(launchers, [])
        results = pickle.loads(sibling).kernel.compile_results
        self.assertEqual([result.config.kwargs["XBLOCK"] for result in results], [256])
        self.assertFalse(sibling_tuning)
        # A plugin that does not hold the candidates leaves the kernel refused.
        kernel._plugins = [CachingAutotunerPlugin()]
        with self.assertRaises(RuntimeError) as cm:
            _freeze_triton_kernel("source", [kernel])
        (instance,) = cm.exception.sources[0]["instances"]
        self.assertEqual(instance["reason"], "launcher_count_not_one")

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_static_export_keeps_unlaunched_candidates(self):
        from torch._inductor.runtime.triton_heuristics import CachingAutotunerPlugin
        from torch.compiler._runtime_cache import (
            _freeze_triton_kernel,
            _freeze_triton_kernels,
        )

        class Tuning(CachingAutotunerPlugin):
            def tunes_prebuilt_launchers(self, autotuner):
                return True

        kernel = _static_runtime_kernel(32)
        kernel.compile_results = [
            _static_runtime_kernel(block).compile_results[0] for block in (32, 64, 128)
        ]
        # As precompile leaves a kernel no captured call launched.
        launchers = kernel.launchers = [
            types.SimpleNamespace(config=result.config, _compile_result=result)
            for result in kernel.compile_results
        ]
        kernel._cached_launcher = None
        kernel._plugins = [Tuning()]
        kernel.inductor_meta["coordinate_descent_tuning"] = True
        payload, tuning, untuned = _freeze_triton_kernel("source", [kernel])
        saved = pickle.loads(payload).kernel
        blocks = [result.config.kwargs["XBLOCK"] for result in saved.compile_results]
        self.assertEqual(blocks, [32, 64, 128])
        self.assertTrue(tuning)
        self.assertFalse(untuned)
        self.assertFalse(saved.inductor_meta["coordinate_descent_tuning"])
        self.assertIs(kernel.launchers, launchers)
        self.assertEqual(len(launchers), 3)
        # A plugin that declines the kernel leaves it refused, unless the capture
        # left tuning to the replay: then it keeps its first candidate.
        kernel._plugins = [CachingAutotunerPlugin()]
        with self.assertRaises(RuntimeError) as cm:
            _freeze_triton_kernel("source", [kernel])
        (instance,) = cm.exception.sources[0]["instances"]
        self.assertEqual(instance["reason"], "launcher_count_not_one")
        frozen = _freeze_triton_kernel("source", [kernel], tunes_at_replay=True)
        payload, tuning, untuned = frozen
        saved = pickle.loads(payload).kernel
        blocks = [result.config.kwargs["XBLOCK"] for result in saved.compile_results]
        self.assertEqual(blocks, [32])
        self.assertFalse(tuning)
        self.assertTrue(untuned)
        self.assertFalse(saved.inductor_meta["coordinate_descent_tuning"])
        self.assertEqual(len(launchers), 3)
        # The export warns once for all of them, not once per kernel.
        tuned = _static_runtime_kernel(32)
        kernels = {"one": [kernel], "two": [kernel], "tuned": [tuned]}
        with self.assertLogs("torch.compiler._runtime_cache", "WARNING") as logs:
            _freeze_triton_kernels(kernels, tunes_at_replay=True)
        (warning,) = logs.output
        self.assertIn("2 of 3 Triton sources with their first candidate", warning)
        # A kernel compiled for no plugin stays refused.
        kernel._plugins = []
        with self.assertRaises(RuntimeError) as cm:
            _freeze_triton_kernel("source", [kernel], tunes_at_replay=True)
        (instance,) = cm.exception.sources[0]["instances"]
        self.assertEqual(instance["reason"], "launcher_count_not_one")

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    @parametrize("incremental", (True, False))
    def test_static_load_serves_incremental_candidates(self, incremental):
        from torch._inductor.runtime import triton_heuristics
        from torch._inductor.runtime.triton_heuristics import (
            CachingAutotuner,
            StaticTritonCompileResult,
        )
        from torch._inductor.triton_bundler import StaticallyLaunchedAutotuner
        from torch.compiler import _runtime_cache

        class Tuning(triton_heuristics.CachingAutotunerPlugin):
            def tunes_prebuilt_launchers(self, autotuner):
                return True

        kernel = _static_runtime_kernel(32)
        kernel.compile_results = [
            _static_runtime_kernel(block).compile_results[0] for block in (32, 64)
        ]
        kernel.prepare_for_pickle()
        record = StaticallyLaunchedAutotuner("source", "runtime_kernel", kernel)
        frozen = {"source": pickle.dumps(record)}
        plugins = [Tuning()] if incremental else []
        warns = self.assertLogs("torch.compiler._runtime_cache", "WARNING")
        with (
            contextlib.nullcontext() if incremental else warns,
            mock.patch.object(_runtime_cache, "_frozen_triton_kernels", frozen),
            mock.patch.object(_runtime_cache, "_loaded_triton_kernels", {}),
            # The plugins unpickling gives the kernel in the serving process.
            mock.patch.object(
                triton_heuristics, "get_caching_autotuner_plugins", return_value=plugins
            ),
            mock.patch.object(StaticTritonCompileResult, "reload_cubin_path") as reload,
            mock.patch.object(CachingAutotuner, "_make_launchers") as make_launchers,
        ):
            loaded = _runtime_cache.load_triton_kernel("source")
        blocks = [result.config.kwargs["XBLOCK"] for result in loaded.compile_results]
        self.assertEqual(blocks, [32, 64] if incremental else [32])
        self.assertEqual(reload.call_count, len(blocks))
        make_launchers.assert_called_once()

    def test_static_records_follow_cache_reset(self):
        import hashlib

        from torch._inductor.async_compile import CompiledTritonKernels
        from torch._inductor.utils import fresh_cache
        from torch.compiler import _runtime_cache

        payload = pickle.dumps({"source": b"stale binary metadata"})
        artifact = _runtime_cache.InductorTritonCacheArtifact(
            hashlib.sha256(payload).hexdigest(), payload
        )
        with mock.patch.object(_runtime_cache, "_frozen_triton_kernels", {}):
            artifact.populate_cache()
            self.assertIn("source", _runtime_cache._frozen_triton_kernels)
            CompiledTritonKernels.cache_clear()
            self.assertIn("source", _runtime_cache._frozen_triton_kernels)
            with fresh_cache():
                self.assertIsNone(_runtime_cache.load_triton_kernel("source"))

    def test_frozen_cpp_kernel_serves_fresh_cache_without_compiling(self):
        import ctypes
        import hashlib

        from torch._inductor.codecache import CppCodeCache
        from torch._inductor.utils import fresh_cache
        from torch.compiler import _runtime_cache

        no_compilation = torch.compiler.precompile.no_compilation
        export = "__declspec(dllexport) " if IS_WINDOWS else ""
        source = (
            f'extern "C" {export}long frozen_cpp_kernel(long x) {{ return x + 7; }}'
        )
        # Frozen as a capture freezes it, under the key a replay looks it up by.
        with fresh_cache(), _runtime_cache.capture_scope():
            CppCodeCache.load(source)
            [(key, (binary_path, _))] = _runtime_cache._capture.cpp_kernels.items()
            with open(binary_path, "rb") as binary:
                payload = pickle.dumps({key: binary.read()})
        artifact = _runtime_cache.InductorCppCacheArtifact(
            hashlib.sha256(payload).hexdigest(), payload
        )
        with mock.patch.object(_runtime_cache, "_frozen_cpp_kernels", {}):
            for submit in (None, lambda fn: self.fail("compiled a frozen C++ kernel")):
                with fresh_cache(), no_compilation():
                    artifact.populate_cache()
                    loaded = CppCodeCache.load_async(source, submit_fn=submit)()
                    kernel = loaded.frozen_cpp_kernel
                    kernel.restype = ctypes.c_long
                    self.assertEqual(kernel(ctypes.c_long(5)), 12)

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_freezes_cpp_kernel_binaries(self):
        from pathlib import Path

        from torch._inductor.codecache import CppCodeCache
        from torch._inductor.utils import fresh_cache
        from torch.compiler import _runtime_cache
        from torch.compiler._cache import CacheArtifactManager

        code = 'extern "C" long captured_cpp_kernel(long x) { return x; }'
        with fresh_cache():
            loaded = []

            def load():
                loaded.append(CppCodeCache.load(code))

            source, cache = _capture_files(
                self,
                _no_compilation_single_graph,
                [(torch.ones(4),)],
                backend="eager",
                then=load,
            )
            [lib] = loaded
            binary = Path(lib._name).read_bytes()
            artifacts = CacheArtifactManager.deserialize(
                torch.load(cache, weights_only=True)["artifact"]
            )
            (frozen,) = artifacts["inductor_cpp"]
            # The key a replay looks the kernel up by.
            with _runtime_cache.capture_scope():
                CppCodeCache.load(code)
                (key,) = _runtime_cache._capture.cpp_kernels
            self.assertEqual(pickle.loads(frozen.content), {key: binary})

    def test_cpp_kernel_is_recorded_on_every_load(self):
        from torch._inductor.codecache import CppCodeCache
        from torch._inductor.utils import fresh_cache
        from torch.compiler import _runtime_cache

        source = 'extern "C" long memoized_cpp_kernel(long x) { return x; }'
        with fresh_cache():
            # Loaded before the scope opens, so the scope sees only a memo hit.
            CppCodeCache.load_async(source)
            with _runtime_cache.capture_scope():
                CppCodeCache.load_async(source)
                [(binary_path, _)] = _runtime_cache._capture.cpp_kernels.values()
            (key,) = CppCodeCache.cache
            self.assertEqual(CppCodeCache._binary_paths[key], binary_path)

    def test_capture_builds_unforced_cpp_loads_and_rejects_missing_binaries(self):
        from pathlib import Path

        from torch._inductor.codecache import CppCodeCache
        from torch._inductor.utils import fresh_cache
        from torch.compiler import _runtime_cache
        from torch.compiler._cache import CacheArtifactManager

        with tempfile.TemporaryDirectory() as directory, fresh_cache():
            source = os.path.join(directory, "artifact.py")
            cache = os.path.join(directory, "artifact.cache")
            recorded = []

            def record():
                CppCodeCache.load_async(
                    'extern "C" long unforced_cpp_kernel(long x) { return x; }'
                )
                [(key, (binary_path, _))] = _runtime_cache._capture.cpp_kernels.items()
                self.assertFalse(os.path.exists(binary_path))
                recorded.append((key, binary_path))
                missing = os.path.join(directory, "missing.so")
                _runtime_cache.record_cpp_kernel("missing", missing, lambda: None)

            with _runtime_cache.capture_scope():
                with self.assertRaisesRegex(
                    PrecompileError, "could not freeze"
                ) as failure:
                    _capture_files(
                        self,
                        _no_compilation_single_graph,
                        [(torch.ones(4),)],
                        backend="eager",
                        paths=(source, cache),
                        then=record,
                    )
                self.assertIn("missing.so", str(failure.exception.__cause__))
                self.assertFalse(os.path.exists(cache))
                del _runtime_cache._capture.cpp_kernels["missing"]
                _capture_files(
                    self,
                    _no_compilation_single_graph,
                    [(torch.ones(4),)],
                    backend="eager",
                    paths=(source, cache),
                )
            [(key, binary_path)] = recorded
            artifacts = CacheArtifactManager.deserialize(
                torch.load(cache, weights_only=True)["artifact"]
            )
            (frozen,) = artifacts["inductor_cpp"]
            self.assertEqual(
                pickle.loads(frozen.content), {key: Path(binary_path).read_bytes()}
            )

    def test_capture_rejects_a_failed_cpp_build(self):
        from torch._inductor.utils import fresh_cache
        from torch.compiler import _runtime_cache

        def fail_build():
            raise RuntimeError("compiler crashed")

        def record():
            failed = os.path.join(directory, "failed.so")
            _runtime_cache.record_cpp_kernel("failed", failed, fail_build)

        with tempfile.TemporaryDirectory() as directory, fresh_cache():
            cache = os.path.join(directory, "artifact.cache")
            with self.assertRaisesRegex(PrecompileError, "freeze.*compiler crashed"):
                _capture_files(
                    self,
                    _no_compilation_single_graph,
                    [(torch.ones(4),)],
                    backend="eager",
                    paths=(os.path.join(directory, "artifact.py"), cache),
                    then=record,
                )
            self.assertFalse(os.path.exists(cache))

    def test_frozen_cpp_kernels_follow_cache_reset(self):
        import hashlib

        from torch._inductor.codecache import CppCodeCache
        from torch._inductor.utils import fresh_cache
        from torch.compiler import _runtime_cache

        payload = pickle.dumps({"key": b"binary"})
        artifact = _runtime_cache.InductorCppCacheArtifact(
            hashlib.sha256(payload).hexdigest(), payload
        )
        with mock.patch.object(_runtime_cache, "_frozen_cpp_kernels", {}):
            artifact.populate_cache()
            CppCodeCache.cache_clear()
            self.assertEqual(_runtime_cache._frozen_cpp_kernels, {})
            artifact.populate_cache()
            with fresh_cache():
                self.assertEqual(_runtime_cache._frozen_cpp_kernels, {})

    def test_restore_cpp_kernel_keeps_an_existing_binary(self):
        import hashlib

        from torch.compiler import _runtime_cache

        payload = pickle.dumps({"key": b"frozen"})
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(_runtime_cache, "_frozen_cpp_kernels", {}),
        ):
            _runtime_cache.InductorCppCacheArtifact(
                hashlib.sha256(payload).hexdigest(), payload
            ).populate_cache()
            existing = os.path.join(directory, "existing.so")
            with open(existing, "wb") as f:
                f.write(b"local")
            _runtime_cache.restore_cpp_kernel("key", existing)
            missing = os.path.join(directory, "nested", "missing.so")
            _runtime_cache.restore_cpp_kernel("key", missing)
            with open(existing, "rb") as f:
                self.assertEqual(f.read(), b"local")
            with open(missing, "rb") as f:
                self.assertEqual(f.read(), b"frozen")
            self.assertEqual(sorted(os.listdir(directory)), ["existing.so", "nested"])
            self.assertEqual(os.listdir(os.path.dirname(missing)), ["missing.so"])

    @parametrize("damage", ("sha", "type"))
    def test_cpp_artifact_rejects_damaged_records(self, damage):
        import hashlib

        from torch.compiler import _runtime_cache

        payload = pickle.dumps({"key": "not bytes" if damage == "type" else b"ok"})
        digest = hashlib.sha256(payload).hexdigest()
        if damage == "sha":
            digest = hashlib.sha256(b"other").hexdigest()
        with (
            mock.patch.object(_runtime_cache, "_frozen_cpp_kernels", {}),
            self.assertRaisesRegex(
                RuntimeError, "Corrupt" if damage == "sha" else "Invalid"
            ),
        ):
            _runtime_cache.InductorCppCacheArtifact(digest, payload).populate_cache()
        self.assertEqual(_runtime_cache._frozen_cpp_kernels, {})

    @parametrize("build_separate", (False, True))
    @parametrize("precompile_headers", (False, True))
    def test_frozen_cpu_graph_serves_strict_load_from_empty_caches(
        self, precompile_headers, build_separate
    ):
        from torch._inductor import codecache, config as inductor_config, cpp_builder
        from torch._inductor.utils import clear_caches
        from torch.compiler import _runtime_cache

        @contextlib.contextmanager
        def fresh_host(root):
            # The precompiled-header directory is fixed at import time and
            # _precompile_header memoizes its result, so neither follows
            # TORCHINDUCTOR_CACHE_DIR.
            headers = os.path.join(root, "precompiled_headers")
            with (
                mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": root}),
                mock.patch.object(codecache, "_HEADER_DIR", headers),
                mock.patch.object(
                    codecache, "_HEADER_LOCK_DIR", os.path.join(headers, "locks")
                ),
                mock.patch.object(
                    codecache,
                    "_precompile_header",
                    functools.cache(codecache._precompile_header.__wrapped__),
                ),
            ):
                yield

        pc = torch.compiler.precompile
        fn = _no_compilation_inductor_graph
        x = torch.randn(8, 16)
        # Windows can't delete the loaded kernel modules.
        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=IS_WINDOWS) as directory,
            inductor_config.patch(
                cpp_cache_precompile_headers=precompile_headers,
                # Builds the C++ wrapper as main.o + optimized.o + a link step.
                cpp_wrapper=build_separate,
                cpp_wrapper_build_separate=build_separate,
            ),
        ):
            clear_caches()
            try:
                with (
                    fresh_host(os.path.join(directory, "p")),
                    _runtime_cache.capture_scope(),
                ):
                    source, cache = _capture_files(self, fn, [(x,)], backend="inductor")
                    self.assertTrue(_runtime_cache._capture.cpp_kernels)
                # Inductor never precompiles headers on Windows.
                self.assertEqual(
                    os.path.isdir(os.path.join(directory, "p", "precompiled_headers")),
                    precompile_headers and not IS_WINDOWS,
                )
                clear_caches()
                with (
                    fresh_host(os.path.join(directory, "c")),
                    pc.no_compilation(),
                    # no_compilation() does not gate C++ builds; compile in-process
                    # so a build on the serving host hits the patched build().
                    inductor_config.patch(compile_threads=1),
                    mock.patch.object(
                        cpp_builder.CppBuilder,
                        "build",
                        side_effect=AssertionError("built C++ on the serving host"),
                    ),
                ):
                    runnable = pc.load(source, cache)
                    with torch.no_grad():
                        self.assertEqual(runnable(x), fn(x))
            finally:
                clear_caches()

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_releases_static_kernel_instances(self):
        from torch.compiler import _runtime_cache

        with _runtime_cache.capture_scope():
            owner = _runtime_cache._capture
            self.assertIsNotNone(owner)
            kernel = _static_runtime_kernel(64)
            reference = weakref.ref(kernel)
            _runtime_cache.record_triton_kernel("source", kernel)
            del kernel
            self.assertIsNotNone(reference())
        self.assertEqual(owner.triton_kernels, {})
        self.assertIsNone(reference())

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_ships_late_native_dependency(self):
        from pathlib import Path

        from torch.compiler import _runtime_cache

        pc = torch.compiler.precompile
        triton_cache = _runtime_cache._triton_runtime_cache()
        late = {}

        def write_late_native_dependency():
            if triton_cache is not None:
                from triton.runtime.cache import get_cache_manager

                native = "late_helper" + sysconfig.get_config_var("EXT_SUFFIX")
                writer = get_cache_manager("bc" * 32)
                writer.put(b"late native dependency", native)
                late["path"] = Path(writer.key) / native

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, cache = _capture_files(
                self,
                _no_compilation_single_graph,
                [(torch.ones(4),)],
                backend="eager",
                then=write_late_native_dependency,
            )
            with _producer_triton_cache(root / "consumer"):
                pc.load(source, cache)
                pc.load(source, cache)
            if triton_cache is not None:
                self.assertEqual(
                    (root / "consumer" / late["path"]).read_bytes(),
                    b"late native dependency",
                )

    def test_misused_overlapping_captures_keep_one_scope(self):
        # Overlapping captures are unsupported (their cache halves mix); the
        # scope only must not close under the outer capture.
        from torch.compiler import _runtime_cache

        with tempfile.TemporaryDirectory() as directory:
            paths = [
                (os.path.join(directory, f"{i}.py"), os.path.join(directory, f"{i}.c"))
                for i in range(2)
            ]
            with capture(
                _no_compilation_single_graph,
                artifact_path=paths[0][0],
                cache_path=paths[0][1],
                tracer=DynamoTracer(require_no_risky_drops=False),
                backend="eager",
            ) as outer:
                owner = _runtime_cache._capture
                _capture_files(
                    self,
                    _no_compilation_single_graph,
                    [(torch.ones(4),)],
                    backend="eager",
                    paths=paths[1],
                )
                self.assertIs(_runtime_cache._capture, owner)
                outer(torch.ones(4))
            self.assertIsNone(_runtime_cache._capture)
            for _, cache in paths:
                self.assertIn("artifact", torch.load(cache, weights_only=True))

    def test_capture_scope_inherited_across_fork_is_not_the_childs(self):
        from torch.compiler import _runtime_cache

        with _runtime_cache.capture_scope():
            parent = _runtime_cache._capture
            # A forked child inherits the parent's scope object.
            with mock.patch.object(parent, "pid", os.getpid() + 1):
                with _runtime_cache.capture_scope():
                    self.assertIsNot(_runtime_cache._capture, parent)
                self.assertEqual(parent.captures, 1)

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_scope_skips_deleted_driver_module(self):
        from triton.runtime import driver

        from torch.compiler import _runtime_cache

        with tempfile.TemporaryDirectory() as directory:
            module = pathlib.Path(directory, "utils_key", "cuda_utils.so")
            module.parent.mkdir()
            module.write_bytes(b"driver utils")
            loaded = types.SimpleNamespace(__file__=str(module))
            utils = types.SimpleNamespace(load_binary=types.MethodType(len, loaded))
        active = types.SimpleNamespace(utils=utils)
        with mock.patch.object(driver, "_active", active):
            with _runtime_cache.capture_scope():
                root = pathlib.Path(_runtime_cache._capture.cache_root)
                self.assertFalse((root / "utils_key").exists())

    def test_failed_write_leaves_the_paths_and_a_new_capture_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "m.py")
            cache = os.path.join(directory, "m.cache")
            with (
                self.assertRaisesRegex(PrecompileError, "could not write") as ctx,
                contextlib.ExitStack() as stack,
                capture(
                    _no_compilation_single_graph,
                    artifact_path=source,
                    cache_path=cache,
                    tracer=DynamoTracer(require_no_risky_drops=False),
                    backend="eager",
                ) as cap,
            ):
                cap(torch.ones(4))
                replace = os.replace

                def fail_into_directory(src, dst):
                    if os.path.dirname(os.fspath(dst)) == directory:
                        raise OSError("disk full")
                    replace(src, dst)

                stack.enter_context(
                    mock.patch("os.replace", side_effect=fail_into_directory)
                )
            self.assertIsInstance(ctx.exception.__cause__, OSError)
            self.assertEqual(os.listdir(directory), [])
            _capture_files(
                self,
                _no_compilation_single_graph,
                [(torch.ones(4),)],
                "eager",
                paths=(source, cache),
            )
            torch.compiler.precompile.load(source, cache)

    def test_snapshot_oserror_is_not_reported_as_a_write_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "m.py")
            cache = os.path.join(directory, "m.cache")
            with (
                self.assertRaisesRegex(
                    PrecompileError, "could not freeze the runtime dependencies"
                ) as ctx,
                contextlib.ExitStack() as stack,
                capture(
                    _no_compilation_single_graph,
                    artifact_path=source,
                    cache_path=cache,
                    tracer=DynamoTracer(require_no_risky_drops=False),
                    backend="eager",
                ) as cap,
            ):
                cap(torch.ones(4))
                stack.enter_context(
                    mock.patch.object(
                        cap._session,
                        "snapshot_artifact",
                        side_effect=BrokenPipeError(),
                    )
                )
            self.assertIsInstance(ctx.exception.__cause__, BrokenPipeError)
            self.assertNotIn("could not write", str(ctx.exception))
            self.assertEqual(os.listdir(directory), [])

    @parametrize("backend", ("eager", "inductor"))
    def test_strict_load_serves_captured_pair(self, backend):
        pc = torch.compiler.precompile
        fn = (
            _no_compilation_single_graph
            if backend == "eager"
            else _no_compilation_inductor_graph
        )
        x = torch.ones(4)
        source, cache = _capture_files(self, fn, [(x,)], backend=backend)
        with pc.no_compilation():
            runnable = pc.load(source, cache)
            with torch.no_grad():
                self.assertEqual(runnable(x), fn(x))

    def test_inductor_capture_without_artifact_is_refused(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch(
                "torch.compiler._cache.CacheArtifactManager.serialize",
                return_value=None,
            ),
        ):
            with (
                self.assertRaisesRegex(PrecompileError, "saved none"),
                capture(
                    _no_compilation_inductor_graph,
                    artifact_path=os.path.join(directory, "m.py"),
                    cache_path=os.path.join(directory, "m.cache"),
                    tracer=DynamoTracer(require_no_risky_drops=False),
                ) as cap,
            ):
                cap(torch.ones(4))
            self.assertEqual(os.listdir(directory), [])

    def test_inductor_capture_without_fx_graph_cache_is_served(self):
        # The capture saves its artifact through the bundled AOTAutograd cache,
        # so it does not need Inductor's FX graph cache.
        pc = torch.compiler.precompile
        fn = _no_compilation_inductor_graph
        x = torch.ones(4)
        with torch._inductor.config.patch(fx_graph_cache=False):
            source, cache = _capture_files(self, fn, [(x,)], backend="inductor")
        with pc.no_compilation():
            runnable = pc.load(source, cache)
            with torch.no_grad():
                self.assertEqual(runnable(x), fn(x))

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_reports_all_unresolved_triton_sources(self):
        from pathlib import Path

        from torch._guards import CompileId
        from torch._inductor.runtime.hints import HeuristicType
        from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult
        from torch.compiler._runtime_cache import capture_scope, record_triton_kernel

        unlaunched = _static_runtime_kernel(32)
        unlaunched.launchers = []
        unlaunched._cached_launcher = None
        unlaunched.filename = "/tmp/runtime_kernel.py"
        unlaunched.compile_id = CompileId(frame_id=24, frame_compile_id=5)
        unlaunched.is_backward = True
        unlaunched.heuristic_type = HeuristicType.REDUCTION
        unlaunched.configs = [unlaunched.compile_results[0].config]
        unlaunched.inductor_meta["private_config"] = "do not include config values"
        ambiguous = _static_runtime_kernel(64)
        ambiguous.launchers.append(_static_runtime_kernel(128).launchers[0])
        dynamic = _static_runtime_kernel(64)
        dynamic.launchers[0]._compile_result = object()
        combo = _static_runtime_kernel(64)
        combo.inductor_meta["combo_tuning_groups"] = [{"group": 0}]
        coordesc = _static_runtime_kernel(64)
        coordesc.inductor_meta["coordinate_descent_tuning"] = True
        coordesc._should_coordesc_tune = True
        eligible = _static_runtime_kernel(64)
        unresolved = {
            "unlaunched": unlaunched,
            "ambiguous": ambiguous,
            "dynamic": dynamic,
            "combo": combo,
            "coordesc": coordesc,
        }
        live_results = eligible.compile_results
        live_launchers = eligible.launchers
        live_fn = eligible.fn.fn
        source, cache = _capture_files(
            self, _no_compilation_single_graph, [(torch.ones(4),)], backend="eager"
        )
        source, cache = Path(source), Path(cache)
        before = (source.read_bytes(), cache.read_bytes())
        with capture_scope():
            for key, kernel in unresolved.items():
                record_triton_kernel(key, kernel)
            record_triton_kernel("eligible_duplicate", unlaunched)
            record_triton_kernel("eligible_duplicate", eligible)
            with (
                mock.patch.object(StaticTritonCompileResult, "reload_cubin_path"),
                mock.patch(
                    "torch.compiler._runtime_cache._freeze_cpp_kernels"
                ) as export,
                mock.patch("torch._logging.trace_structured") as trace,
                self.assertRaisesRegex(PrecompileError, "could not freeze") as failure,
            ):
                _capture_files(
                    self,
                    _no_compilation_single_graph,
                    [(torch.ones(4),)],
                    backend="eager",
                    paths=(source, cache),
                )
            report = json.loads(str(failure.exception.__cause__).split("\n", 1)[1])
            sources = {entry["source_key"]: entry for entry in report["sources"]}
            self.assertEqual(set(sources), set(unresolved))
            self.assertEqual(
                {
                    key: entry["instances"][0]["reason"]
                    for key, entry in sources.items()
                },
                {
                    "unlaunched": "launcher_count_not_one",
                    "ambiguous": "launcher_count_not_one",
                    "dynamic": "non_static_compile_result",
                    "combo": "combo_autotuning_incomplete",
                    "coordesc": "coordinate_descent_tuning_incomplete",
                },
            )
            self.assertEqual(sources["unlaunched"]["instance_count"], 1)
            info = sources["unlaunched"]["instances"][0]
            self.assertEqual(info["kernel_name"], "runtime_kernel")
            self.assertEqual(info["filename"], "/tmp/runtime_kernel.py")
            self.assertEqual(info["compile_id"], "24/5")
            self.assertEqual(info["direction"], "backward")
            self.assertEqual(info["heuristic"], "REDUCTION")
            self.assertEqual(info["config_count"], 1)
            self.assertEqual(info["launcher_count"], 0)
            self.assertEqual(info["compile_result_count"], 1)
            self.assertEqual(
                info["compile_result_types"], ["StaticTritonCompileResult"]
            )
            self.assertEqual(sources["ambiguous"]["instances"][0]["launcher_count"], 2)
            self.assertEqual(
                sources["dynamic"]["instances"][0]["launcher_result_types"],
                ["object"],
            )
            self.assertNotIn("do not include config values", json.dumps(report))
            [failures] = [
                call
                for call in trace.call_args_list
                if call.args == ("artifact",)
                and call.kwargs["metadata_fn"]()["name"]
                == "precompile_triton_export_failures"
            ]
            export.assert_not_called()
            self.assertEqual(
                failures.kwargs["metadata_fn"](),
                {"name": "precompile_triton_export_failures", "encoding": "json"},
            )
            self.assertEqual(failures.kwargs["payload_fn"](), report)
            self.assertEqual((source.read_bytes(), cache.read_bytes()), before)
            self.assertIs(eligible.compile_results, live_results)
            self.assertIs(eligible.launchers, live_launchers)
            self.assertIs(eligible._cached_launcher, live_launchers[0])
            self.assertIs(eligible.fn.fn, live_fn)

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    @parametrize("stage", ("cpp", "cubin", "pickle"))
    def test_failed_freeze_keeps_cache_and_scope_open(self, stage):
        from pathlib import Path

        from torch._guards import CompileId
        from torch._inductor.runtime.hints import HeuristicType
        from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult
        from torch._inductor.triton_bundler import StaticallyLaunchedAutotuner
        from torch.compiler._runtime_cache import capture_scope, record_triton_kernel

        kernel = _static_runtime_kernel(64)
        if stage == "cubin":
            kernel.compile_results[0].kernel.cubin_raw = None
            kernel.filename = "/tmp/runtime_kernel.py"
            kernel.compile_id = CompileId(frame_id=3, frame_compile_id=1)
            kernel.is_backward = False
            kernel.heuristic_type = HeuristicType.POINTWISE
            kernel.configs = None
        live_results = kernel.compile_results
        live_launchers = kernel.launchers
        live_fn = kernel.fn.fn
        target = {
            "cpp": "torch.compiler._runtime_cache._freeze_cpp_kernels",
            "cubin": (
                "torch._inductor.runtime.triton_heuristics."
                "StaticTritonCompileResult.reload_cubin_path"
            ),
            "pickle": "torch.compiler._runtime_cache.pickle.dumps",
        }[stage]
        error = (
            pickle.PicklingError("incomplete dependency")
            if stage == "pickle"
            else RuntimeError("incomplete dependency")
        )
        original_dumps = pickle.dumps

        def reject_static_record(value, *args, **kwargs):
            if isinstance(value, StaticallyLaunchedAutotuner):
                raise error
            return original_dumps(value, *args, **kwargs)

        source, cache = _capture_files(
            self, _no_compilation_single_graph, [(torch.ones(4),)], backend="eager"
        )
        source, cache = Path(source), Path(cache)
        before = (source.read_bytes(), cache.read_bytes())
        with capture_scope():
            record_triton_kernel("source", kernel)
            with (
                mock.patch.object(StaticTritonCompileResult, "reload_cubin_path"),
                mock.patch(
                    target,
                    side_effect=reject_static_record if stage == "pickle" else error,
                ),
                self.assertRaisesRegex(PrecompileError, "could not freeze") as failure,
            ):
                _capture_files(
                    self,
                    _no_compilation_single_graph,
                    [(torch.ones(4),)],
                    backend="eager",
                    paths=(source, cache),
                )
            if stage == "cubin":
                [rejected] = failure.exception.__cause__.sources[0]["instances"]
                self.assertEqual(rejected["reason"], "cubin_unavailable")
                self.assertEqual(rejected["error"], "incomplete dependency")
                self.assertEqual(rejected["kernel_name"], "runtime_kernel")
                self.assertEqual(rejected["filename"], "/tmp/runtime_kernel.py")
                self.assertEqual(rejected["compile_id"], "3/1")
                self.assertEqual(rejected["direction"], "forward")
                self.assertEqual(rejected["heuristic"], "POINTWISE")
                self.assertEqual(rejected["config_count"], 1)
            else:
                self.assertIs(failure.exception.__cause__, error)
            self.assertEqual((source.read_bytes(), cache.read_bytes()), before)
            self.assertIs(kernel.compile_results, live_results)
            self.assertIs(kernel.launchers, live_launchers)
            self.assertIs(kernel._cached_launcher, live_launchers[0])
            self.assertIs(kernel.fn.fn, live_fn)

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_static_export_freezes_a_copy_with_cubin_bytes(self):
        from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult
        from torch.compiler import _runtime_cache

        kernel = _static_runtime_kernel(64)
        live_binary = kernel.compile_results[0].kernel
        # A launched static kernel has already dropped its cubin bytes.
        live_binary.cubin_raw = None
        launcher = kernel.launchers[0]
        live_fn = kernel.fn.fn
        original_dumps = pickle.dumps

        def check_live_kernel(value, *args, **kwargs):
            # A concurrent run() must keep seeing the live launchers.
            self.assertIs(kernel._cached_launcher, launcher)
            self.assertEqual(kernel.launchers, [launcher])
            self.assertIs(kernel.fn.fn, live_fn)
            return original_dumps(value, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            cubin = os.path.join(directory, "runtime_kernel.cubin")
            with open(cubin, "wb") as f:
                f.write(b"from disk")

            def locate(result):
                result.kernel.cubin_path = cubin

            with (
                mock.patch.object(
                    StaticTritonCompileResult,
                    "reload_cubin_path",
                    autospec=True,
                    side_effect=locate,
                ),
                mock.patch(
                    "torch.compiler._runtime_cache.pickle.dumps",
                    side_effect=check_live_kernel,
                ),
            ):
                payload, *_ = _runtime_cache._freeze_triton_kernel("source", [kernel])
        saved = pickle.loads(payload).kernel
        self.assertEqual(saved.compile_results[0].kernel.cubin_raw, b"from disk")
        self.assertIsNone(live_binary.cubin_raw)
        self.assertFalse(hasattr(live_binary, "cubin_path"))
        self.assertIs(kernel.compile_results[0].kernel, live_binary)

    def test_frozen_kernel_is_unpickled_once_per_source(self):
        import hashlib

        from torch.compiler import _runtime_cache

        first, second = object(), object()
        with (
            mock.patch.object(_runtime_cache, "_frozen_triton_kernels", {}),
            mock.patch.object(_runtime_cache, "_loaded_triton_kernels", {}),
            mock.patch.object(
                _runtime_cache,
                "_load_frozen_triton_kernel",
                side_effect=[first, second],
            ) as load,
        ):
            for binary in (b"old", b"new"):
                payload = pickle.dumps({"source": binary})
                _runtime_cache.InductorTritonCacheArtifact(
                    hashlib.sha256(payload).hexdigest(), payload
                ).populate_cache()
                expected = first if binary == b"old" else second
                self.assertIs(_runtime_cache.load_triton_kernel("source"), expected)
                self.assertIs(_runtime_cache.load_triton_kernel("source"), expected)
                load.assert_called_with("source", binary)
            self.assertEqual(load.call_count, 2)
            self.assertIsNone(_runtime_cache.load_triton_kernel("other"))

    def test_frozen_triton_hit_records_compile_info(self):
        from torch._guards import compile_context, CompileContext, CompileId
        from torch._inductor.async_compile import AsyncCompile

        kernel = mock.MagicMock()
        compile_id = CompileId(frame_id=3, frame_compile_id=1)
        with (
            mock.patch(
                "torch.compiler._runtime_cache.load_triton_kernel",
                return_value=kernel,
            ),
            compile_context(CompileContext(compile_id)),
        ):
            self.assertIs(AsyncCompile().triton("frozen", "# source"), kernel)
        kernel.set_compile_info.assert_called_once_with(compile_id, False)

    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires CUDA and Triton")
    @parametrize("coordesc", (False, True))
    def test_frozen_gpu_kernel_serves_strict_load_from_empty_caches(self, coordesc):
        import gc
        from pathlib import Path

        import triton

        from torch._inductor import config as inductor_config
        from torch._inductor.async_compile import CompiledTritonKernels
        from torch._inductor.utils import clear_caches
        from torch.compiler import _runtime_cache

        def fn(x):
            return (x.sin() * 2).sum(dim=-1)

        pc = torch.compiler.precompile
        x = torch.randn(64, 1024, device="cuda")
        with tempfile.TemporaryDirectory() as directory:
            producer = {"TORCHINDUCTOR_CACHE_DIR": os.path.join(directory, "producer")}
            consumer = {"TORCHINDUCTOR_CACHE_DIR": os.path.join(directory, "consumer")}
            clear_caches()
            with (
                mock.patch.dict(os.environ, producer),
                inductor_config.patch(coordinate_descent_tuning=coordesc),
                _runtime_cache.capture_scope(),
            ):
                compiled = torch.compile(fn, backend="inductor")
                with torch.no_grad():
                    expected = compiled(x)
                source, cache = _capture_files(self, fn, [(x,)], backend="inductor")
                [recorded] = _runtime_cache._capture.triton_kernels.values()
                # Collecting the frozen copies must not unload the live modules.
                gc.collect()
                with torch.no_grad():
                    self.assertEqual(compiled(x), expected)
            winner = recorded[0].launchers[0].config
            clear_caches()
            try:
                with (
                    triton.knobs.cache.scope(),
                    triton.knobs.autotuning.scope(),
                    mock.patch.dict(os.environ, consumer),
                    pc.no_compilation(),
                ):
                    # TRITON_CACHE_DIR holds other kernels, as Inductor's shared
                    # cache does once it compiles, so the import gets its own.
                    shared = Path(directory, "shared_triton")
                    (shared / "unrelated").mkdir(parents=True)
                    triton.knobs.cache.dir = str(shared)
                    runnable = pc.load(source, cache)
                    self.assertNotEqual(triton.knobs.cache.dir, str(shared))
                    self.assertEqual(os.listdir(shared), ["unrelated"])
                    with torch.no_grad():
                        self.assertEqual(runnable(x), expected)
                    [served] = _runtime_cache._loaded_triton_kernels.values()
                    self.assertEqual(len(served.launchers), 1)
                    self.assertEqual(served.launchers[0].config.kwargs, winner.kwargs)
                    if coordesc:
                        self.assertTrue(served.launchers[0].config.found_by_coordesc)
                    self.assertTrue(os.listdir(triton.knobs.cache.dir))
            finally:
                CompiledTritonKernels.cache_clear()
                clear_caches()

    def test_triton_root_is_importable_under_the_import_rule(self):
        from torch.compiler._runtime_cache import _importable
        from torch.compiler._triton_runtime_cache import _READY

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory, "triton")
            self.assertTrue(_importable(root, "digest", {"key"}))
            root.mkdir()
            # What a running or killed import leaves: its staging directory and
            # an entry it renamed into place.
            (root / f"{_READY}.hydrate-1-ab").mkdir()
            (root / "key").mkdir()
            self.assertTrue(_importable(root, "digest", {"key"}))
            (root / _READY).write_text("other")
            self.assertFalse(_importable(root, "digest", {"key"}))
            (root / _READY).write_text("digest")
            # Kernels compiled into an imported directory since do not matter.
            (root / "unrelated").mkdir()
            self.assertTrue(_importable(root, "digest", {"key"}))
            (root / _READY).unlink()
            self.assertFalse(_importable(root, "digest", {"key"}))

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_rejects_an_unresolved_triton_source(self):
        from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult
        from torch.compiler import _runtime_cache

        unlaunched = _static_runtime_kernel(32)
        unlaunched.launchers = []
        unlaunched._cached_launcher = None
        unlaunched.inductor_meta = {"kernel_name": "triton_poi_unlaunched_0"}

        def record():
            _runtime_cache.record_triton_kernel("unlaunched", unlaunched)
            _runtime_cache.record_triton_kernel("eligible", _static_runtime_kernel(64))

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(StaticTritonCompileResult, "reload_cubin_path"),
        ):
            cache = os.path.join(directory, "artifact.cache")
            with self.assertRaisesRegex(PrecompileError, "could not freeze") as failure:
                _capture_files(
                    self,
                    _no_compilation_single_graph,
                    [(torch.ones(4),)],
                    backend="eager",
                    paths=(os.path.join(directory, "artifact.py"), cache),
                    then=record,
                )
            cause = str(failure.exception.__cause__)
            self.assertIn("unlaunched", cause)
            self.assertIn('"kernel_name": "triton_poi_unlaunched_0"', cause)
            self.assertIn("inside the capture block", cause)
            self.assertFalse(os.path.exists(cache))
        self.assertIsNone(_runtime_cache._capture)

    def test_triton_runtime_cache_hydrates_before_graph_artifacts(self):
        from torch._inductor.codecache import InductorCacheArtifact
        from torch.compiler._cache import CacheArtifactManager
        from torch.compiler._runtime_cache import TritonRuntimeCacheArtifact

        writes = []
        graph = InductorCacheArtifact("graph", b"compiled graph")
        runtime = TritonRuntimeCacheArtifact("runtime", b"runtime dependencies")
        with (
            mock.patch.object(
                InductorCacheArtifact,
                "populate_cache",
                side_effect=lambda: writes.append("graph"),
            ),
            mock.patch.object(
                TritonRuntimeCacheArtifact,
                "populate_cache",
                side_effect=lambda: writes.append("runtime"),
            ),
        ):
            CacheArtifactManager.populate_caches(
                {"inductor": [graph], "triton_runtime": [runtime]}
            )
        self.assertEqual(writes, ["runtime", "graph"])

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_triton_runtime_cache_round_trips_once_per_consumer(self):
        from pathlib import Path

        import triton

        pc = torch.compiler.precompile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with _fake_triton_runtime_cache(root / "producer") as fake:
                source, cache = _capture_files(
                    self,
                    _no_compilation_single_graph,
                    [(torch.ones(4),)],
                    backend="eager",
                )
                fake.root = root / "consumer"
                triton.knobs.autotuning.cache = False
                pc.load(source, cache)
                self.assertTrue(triton.knobs.autotuning.cache)
                with pc.no_compilation():
                    pc.load(artifact_path=source, cache_path=cache)
                payload = f"runtime cache from {root / 'producer'}".encode()
                self.assertEqual(fake.imports, [(payload, root / "consumer")])

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_one_triton_runtime_cache_per_directory(self):
        import hashlib

        from triton.runtime.cache import get_cache_manager

        from torch.compiler import _runtime_cache
        from torch.compiler._triton_runtime_cache import (
            _READY,
            export_runtime_cache,
            import_runtime_cache,
        )

        artifacts = []
        with tempfile.TemporaryDirectory() as directory:
            for name in ("first", "second"):
                with _triton_cache_namespace(pathlib.Path(directory, name)):
                    _write_triton_runtime_entries()
                    if name == "second":
                        native = "extra" + sysconfig.get_config_var("EXT_SUFFIX")
                        get_cache_manager("cd" * 32).put(b"second", native)
                    payload = export_runtime_cache(
                        context=_runtime_cache._runtime_context()
                    )
                artifacts.append(
                    _runtime_cache.TritonRuntimeCacheArtifact(
                        hashlib.sha256(payload).hexdigest(), payload
                    )
                )
            consumer = pathlib.Path(directory, "consumer")
            with (
                _triton_cache_namespace(consumer),
                mock.patch.object(_runtime_cache, "_imported_triton_runtime", set()),
            ):
                artifacts[0].import_into_triton()
                hydrated = sorted(consumer.rglob("*"))
                # The second cache gets a directory of its own.
                artifacts[1].import_into_triton()
                self.assertEqual(sorted(consumer.rglob("*")), hydrated)
                second = pathlib.Path(os.environ["TRITON_CACHE_DIR"])
                self.assertNotEqual(second, consumer)
                self.assertEqual((second / _READY).read_text(), artifacts[1].key)
                with self.assertRaisesRegex(RuntimeError, "its own empty"):
                    import_runtime_cache(
                        artifacts[0].content, context=_runtime_cache._runtime_context()
                    )

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_repeat_triton_runtime_import_skips_directory_setup(self):
        import hashlib

        import triton

        from torch.compiler import _runtime_cache

        payload = b"runtime cache"
        runtime = _runtime_cache.TritonRuntimeCacheArtifact(
            hashlib.sha256(payload).hexdigest(), payload
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            triton.knobs.cache.scope(),
            mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": directory}),
            _fake_triton_runtime_cache(pathlib.Path(directory)) as fake,
            mock.patch.object(
                _runtime_cache,
                "_serving_triton_root",
                wraps=_runtime_cache._serving_triton_root,
            ) as serving,
        ):
            runtime.populate_cache()
            runtime.populate_cache()
            self.assertEqual(serving.call_count, 1)
            self.assertEqual(len(fake.imports), 1)

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_triton_runtime_import_refused_inside_capture(self):
        import hashlib

        import triton

        from torch.compiler import _runtime_cache

        payload = b"runtime cache"
        runtime = _runtime_cache.TritonRuntimeCacheArtifact(
            hashlib.sha256(payload).hexdigest(), payload
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            triton.knobs.cache.scope(),
            _fake_triton_runtime_cache(pathlib.Path(directory)) as fake,
        ):
            triton.knobs.cache.dir = directory
            with (
                _runtime_cache.capture_scope(),
                torch.compiler.precompile.no_compilation(),
                self.assertRaisesRegex(RuntimeError, "inside a precompile.capture"),
            ):
                runtime.populate_cache()
            self.assertEqual(triton.knobs.cache.dir, directory)
            self.assertEqual(fake.imports, [])

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_scope_restores_triton_cache_settings(self):
        import triton

        from torch.compiler import _runtime_cache

        with triton.knobs.cache.scope(), triton.knobs.autotuning.scope():
            triton.knobs.autotuning.cache = False
            before = triton.knobs.cache.dir
            for raises in (False, True):
                with contextlib.suppress(ValueError):
                    with _runtime_cache.capture_scope():
                        root = _runtime_cache._capture.cache_root
                        self.assertEqual(triton.knobs.cache.dir, root)
                        self.assertNotEqual(root, before)
                        self.assertTrue(triton.knobs.autotuning.cache)
                        if raises:
                            raise ValueError
                self.assertIsNone(_runtime_cache._capture)
                self.assertEqual(triton.knobs.cache.dir, before)
                self.assertFalse(triton.knobs.autotuning.cache)

    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires CUDA and Triton")
    def test_capture_retunes_into_its_own_triton_cache(self):
        from pathlib import Path

        import triton
        import triton.language as tl

        from torch.compiler import _runtime_cache

        knobs = triton.knobs
        # Decorated with Triton's autotuning cache off, as by default.
        knobs.autotuning.cache = False

        @triton.autotune(
            configs=[triton.Config({"BLOCK": 64}), triton.Config({"BLOCK": 128})],
            key=["n"],
            restore_value=["x_ptr"],
        )
        @triton.jit
        def tuned_add_one(x_ptr, n, BLOCK: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n
            tl.store(
                x_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) + 1, mask=mask
            )

        # Triton never caches the decision of a tuner with pre_hook configs.
        hooked_add_one = triton.autotune(
            configs=[
                triton.Config({"BLOCK": 64}, pre_hook=lambda nargs: None),
                triton.Config({"BLOCK": 128}),
            ],
            key=["n"],
            restore_value=["x_ptr"],
        )(tuned_add_one.fn)
        # ...unless it prunes its configs, so this one is dropped and tuned again.
        keep_all = {"early_config_prune": lambda configs, nargs, **kw: configs}
        pruned_add_one = triton.autotune(
            configs=hooked_add_one.configs,
            key=["n"],
            restore_value=["x_ptr"],
            prune_configs_by=keep_all,
        )(tuned_add_one.fn)
        # Tuned before the capture and not launched in it.
        untouched_add_one = triton.autotune(
            configs=tuned_add_one.configs, key=["n"], restore_value=["x_ptr"]
        )(tuned_add_one.fn)

        @triton.jit
        def untouched_jit(x_ptr, n, BLOCK: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n
            tl.store(
                x_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) + 1, mask=mask
            )

        # Compiled for two block sizes before the capture, launched for one in it.
        two_block_jit = triton.jit(untouched_jit.fn)

        hits = []
        compiled = []

        def launch(kernel=tuned_add_one):
            x = torch.zeros(1000, device="cuda")
            kernel[lambda meta: (triton.cdiv(1000, meta["BLOCK"]),)](x, 1000)
            self.assertEqual(x, torch.ones_like(x))

        def launch_jit(kernel=untouched_jit, block=128):
            x = torch.zeros(1000, device="cuda")
            kernel[(triton.cdiv(1000, block),)](x, 1000, BLOCK=block)
            self.assertEqual(x, torch.ones_like(x))

        roots = []

        def in_block():
            roots.append(Path(_runtime_cache._capture.cache_root))
            self.assertEqual(os.environ["TRITON_CACHE_DIR"], str(roots[0]))
            self.assertTrue(knobs.autotuning.cache)
            launch()
            launch(hooked_add_one)
            launch(pruned_add_one)
            launch_jit(two_block_jit, 128)

        with (
            mock.patch.object(_runtime_cache, "_imported_triton_runtime", set()),
            knobs.autotuning.scope(),
            knobs.runtime.scope(),
            tempfile.TemporaryDirectory() as elsewhere,
        ):
            knobs.autotuning.listener = lambda **kw: hits.append(kw["cache_hit"])
            knobs.runtime.jit_post_compile_hook = lambda fn, **kw: compiled.append(
                fn.jit_function
            )
            # Tuned and kept in memory before the capture.
            for kernel in (tuned_add_one, hooked_add_one, pruned_add_one):
                launch(kernel)
            launch(untouched_add_one)
            launch_jit()
            launch_jit(two_block_jit, 64)
            launch_jit(two_block_jit, 128)
            self.assertEqual(hits, [False] * 4)
            self.assertIn(untouched_jit, compiled)
            self.assertEqual(compiled.count(two_block_jit), 2)
            hooked = dict(hooked_add_one.cache)
            untouched = dict(untouched_add_one.cache)
            hooked_add_one.configs_timings = pruned_add_one.configs_timings = None
            # The capture starts from a directory the loaded driver module is not in.
            knobs.cache.dir = elsewhere
            previous = (knobs.cache.dir, os.environ["TRITON_CACHE_DIR"])
            source, cache = _capture_files(
                self,
                _no_compilation_single_graph,
                [(torch.ones(4),)],
                backend="eager",
                then=in_block,
            )
            # Tuned again in the block, so the decision is in the capture's cache;
            # the non-pruning pre_hook tuner kept its decision rather than
            # benchmark again, and the pruning one tuned again.
            self.assertEqual(hits, [False] * 6)
            self.assertEqual(hooked_add_one.cache, hooked)
            self.assertIsNone(hooked_add_one.configs_timings)
            self.assertIsNotNone(pruned_add_one.configs_timings)
            self.assertIn(two_block_jit, compiled)
            # What the block did not launch kept its decision and kernels.
            compiled.clear()
            launch(untouched_add_one)
            launch_jit()
            launch_jit(two_block_jit, 64)
            launch_jit(two_block_jit, 128)
            self.assertEqual(hits, [False] * 6)
            self.assertEqual(untouched_add_one.cache, untouched)
            self.assertEqual(compiled, [])
            [root] = roots
            self.assertTrue(list(root.glob("*/*.autotune.json")))
            # The driver utility module this process loaded before the capture.
            suffix = sysconfig.get_config_var("EXT_SUFFIX")
            self.assertTrue(list(root.glob(f"*/*_utils{suffix}")))
            self.assertEqual(
                (knobs.cache.dir, os.environ["TRITON_CACHE_DIR"]), previous
            )
            self.assertFalse(knobs.autotuning.cache)
            self.assertFalse(tuned_add_one.cache_results)

            # A serving process without TRITON_CACHE_DIR reads the decision.
            tuned_add_one.cache.clear()
            with mock.patch.dict(os.environ), knobs.cache.scope():
                del os.environ["TRITON_CACHE_DIR"]
                torch.compiler.precompile.load(source, cache)
                self.assertNotIn(knobs.cache.dir, previous)
                self.assertTrue(tuned_add_one.cache_results)
                launch()
            self.assertEqual(hits, [False] * 6 + [True])

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_scope_restores_triton_cache_settings_when_opening_fails(self):
        import triton

        from torch.compiler import _runtime_cache

        with triton.knobs.cache.scope(), triton.knobs.autotuning.scope():
            triton.knobs.autotuning.cache = False
            before = triton.knobs.cache.dir
            # The live-autotuner walk runs after the knobs are overridden.
            boom = RuntimeError("boom")
            with mock.patch.object(_runtime_cache.gc, "get_objects", side_effect=boom):
                # Not assertRaises, which clears the traceback's frames: that
                # would finalize a leaked knobs scope and restore it anyway.
                caught = None
                try:
                    with _runtime_cache.capture_scope():
                        pass
                except RuntimeError as e:
                    caught = e
            self.assertIs(caught, boom)
            self.assertIsNone(_runtime_cache._capture)
            self.assertEqual(triton.knobs.cache.dir, before)
            self.assertFalse(triton.knobs.autotuning.cache)
            del caught

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_refuses_changed_triton_cache_dir(self):
        import triton

        with tempfile.TemporaryDirectory() as directory:

            def move_root():
                triton.knobs.cache.dir = directory

            with self.assertRaisesRegex(PrecompileError, "could not freeze") as failure:
                _capture_files(
                    self,
                    _no_compilation_single_graph,
                    [(torch.ones(4),)],
                    backend="eager",
                    then=move_root,
                )
            self.assertIn("directory changed", str(failure.exception.__cause__))

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_strict_import_rejects_corrupt_triton_runtime_cache(self):
        import hashlib
        from pathlib import Path

        from torch.compiler._runtime_cache import TritonRuntimeCacheArtifact

        runtime = TritonRuntimeCacheArtifact(
            hashlib.sha256(b"other").hexdigest(), b"runtime cache"
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            _fake_triton_runtime_cache(Path(directory)) as fake,
        ):
            with _triton_settings_unchanged(self):
                with (
                    torch.compiler.precompile.no_compilation(),
                    self.assertRaisesRegex(RuntimeError, "Corrupt"),
                ):
                    runtime.populate_cache()
            self.assertEqual(fake.imports, [])

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_strict_import_rejects_incompatible_triton_runtime_cache(self):
        import hashlib

        from torch.compiler import _runtime_cache
        from torch.compiler._triton_runtime_cache import export_runtime_cache

        with tempfile.TemporaryDirectory() as directory:
            with _triton_cache_namespace(directory):
                _write_triton_runtime_entries()
                bundle = export_runtime_cache(context={"torch_key": "other"})
            runtime = _runtime_cache.TritonRuntimeCacheArtifact(
                hashlib.sha256(bundle).hexdigest(), bundle
            )
            with (
                mock.patch.object(_runtime_cache, "_imported_triton_runtime", set()),
                _triton_settings_unchanged(self),
                torch.compiler.precompile.no_compilation(),
                self.assertRaisesRegex(RuntimeError, "Incompatible"),
            ):
                runtime.populate_cache()

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_capture_scope_leaves_triton_alone_without_active_backend(self):
        from triton.backends import backends

        from torch.compiler import _runtime_cache

        with contextlib.ExitStack() as stack:
            for backend in backends.values():
                stack.enter_context(
                    mock.patch.object(backend.driver, "is_active", return_value=False)
                )
            stack.enter_context(_triton_settings_unchanged(self))
            with _runtime_cache.capture_scope():
                self.assertIsNone(_runtime_cache._capture.cache_root)

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    @parametrize("missing", ("import", "cache_dir"))
    def test_unimportable_triton_runtime_cache(self, missing):
        from pathlib import Path

        from torch.compiler import _runtime_cache

        pc = torch.compiler.precompile
        x = torch.ones(4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with _fake_triton_runtime_cache(root / "producer") as fake:
                source, cache = _capture_files(
                    self, _no_compilation_single_graph, [(x,)], backend="eager"
                )
                fake.root = root / "consumer"
                with contextlib.ExitStack() as stack:
                    if missing == "import":
                        stack.enter_context(
                            mock.patch.object(
                                _runtime_cache,
                                "_triton_runtime_cache",
                                return_value=None,
                            )
                        )
                        reason = "too old to import"
                    else:
                        stack.enter_context(
                            mock.patch.object(
                                fake,
                                "runtime_cache_root",
                                side_effect=RuntimeError("TRITON_CACHE_DIR is not set"),
                            )
                        )
                        reason = "no cache directory"
                    with (
                        pc.no_compilation(),
                        self.assertRaisesRegex(PrecompileError, "hydrate") as failure,
                    ):
                        pc.load(source, cache)
                    self.assertIn(reason, _exception_chain(failure.exception))
                self.assertEqual(fake.imports, [])

    @unittest.skipUnless(HAS_TRITON, "requires Triton")
    def test_triton_runtime_cache_needs_triton_cache_knobs(self):
        import triton

        from torch.compiler import _runtime_cache, _triton_runtime_cache

        self.assertIs(_runtime_cache._triton_runtime_cache(), _triton_runtime_cache)
        knobs = types.SimpleNamespace(cache=types.SimpleNamespace(dir="/tmp"))
        with mock.patch.object(triton, "knobs", knobs):
            self.assertIsNone(_runtime_cache._triton_runtime_cache())
        with _replace_module("triton", None):
            self.assertIsNone(_runtime_cache._triton_runtime_cache())

    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires Triton")
    @parametrize("device", (0, None))
    @parametrize("explicit_cache", (False, True))
    def test_strict_hydration_restores_kernel_where_autotuner_loads_it(
        self, device, explicit_cache
    ):
        from pathlib import Path

        from torch._inductor.runtime.cache_dir_utils import triton_cache_dir
        from torch._inductor.runtime.triton_heuristics import _resolve_load_device
        from torch._inductor.triton_bundler import (
            TritonBundle,
            TritonBundler,
            TritonKernelArtifact,
            TritonKernelArtifacts,
        )

        bundle = TritonBundle(
            [
                TritonKernelArtifacts(
                    "kernel-key",
                    device,
                    [
                        TritonKernelArtifact("kernel.cubin", b"compiled-kernel"),
                        TritonKernelArtifact(
                            "__grp__kernel.json",
                            b'{"child_paths": {"kernel.cubin": "[REPLACE]/kernel.cubin"}}',
                        ),
                    ],
                )
            ],
            [],
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": directory}),
            torch._inductor.config.patch(
                bundle_triton_into_fx_graph_cache=True,
                use_static_triton_launcher=False,
            ),
            torch.compiler.precompile.no_compilation(),
        ):
            if explicit_cache:
                os.environ["TRITON_CACHE_DIR"] = str(Path(directory) / "explicit")
            else:
                os.environ.pop("TRITON_CACHE_DIR", None)
            TritonBundler.read_and_emit(bundle)
            # CachingAutotuner.__init__ and reload_cubin_path resolve the kernel
            # directory this way, so a None (compile_on_one_rank) device must land
            # under the current device rather than triton/None.
            basedir = Path(triton_cache_dir(_resolve_load_device(device, "cuda")))
            if not explicit_cache:
                expected = torch.cuda.current_device() if device is None else device
                self.assertEqual(basedir, Path(directory) / "triton" / str(expected))
            kernel_dir = basedir / "kernel-key"
            self.assertEqual(
                (kernel_dir / "kernel.cubin").read_bytes(), b"compiled-kernel"
            )
            children = json.loads((kernel_dir / "__grp__kernel.json").read_text())[
                "child_paths"
            ]
            self.assertEqual(
                {name: os.path.normpath(path) for name, path in children.items()},
                {"kernel.cubin": str(kernel_dir / "kernel.cubin")},
            )
            TritonBundler.read_and_emit(bundle)
            (kernel_dir / "kernel.cubin").unlink()
            with self.assertRaisesRegex(
                RuntimeError, "incomplete or incompatible Triton kernel file"
            ):
                TritonBundler.read_and_emit(bundle)
            (kernel_dir / "kernel.cubin").write_bytes(b"compiled-kernel")
            group = kernel_dir / "__grp__kernel.json"
            group.write_bytes(group.read_bytes()[:10])
            with self.assertRaisesRegex(
                RuntimeError, "incomplete or incompatible Triton kernel file"
            ):
                TritonBundler.read_and_emit(bundle)

    def _capture_and_replay(self, module_source, driver, marker, *extra_args):
        from torch.compiler._runtime_cache import _triton_runtime_cache

        if _triton_runtime_cache() is None:
            self.skipTest("requires a Triton with cache and autotuning knobs")
        with tempfile.TemporaryDirectory() as directory:
            module = f"precompile_runtime_{uuid.uuid4().hex}"
            with open(os.path.join(directory, module + ".py"), "w") as f:
                f.write(module_source)
            outs = {}
            for phase in ("capture", "replay"):
                cmd = [sys.executable, "-c", driver, phase, directory, module]
                out = subprocess.run(
                    [*cmd, *extra_args], capture_output=True, text=True, timeout=900
                )
                self.assertEqual(out.returncode, 0, out.stderr)
                self.assertIn(f"{marker}: {phase}", out.stdout)
                outs[phase] = out
            return outs

    @skipIfCrossRef
    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires Triton")
    def test_strict_replay_in_fresh_process(self):
        self._capture_and_replay(
            _RUNTIME_CACHE_MODULE, _RUNTIME_CACHE_DRIVER, "runtime cache phase ok"
        )

    @skipIfCrossRef
    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires Triton")
    def test_strict_replay_of_a_never_run_backward(self):
        self._capture_and_replay(
            _NEVER_RUN_BACKWARD_MODULE,
            _NEVER_RUN_BACKWARD_DRIVER,
            "never-run backward phase ok",
        )

    @skipIfCrossRef
    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires Triton")
    def test_capture_user_stream_region(self):
        # The capture forces triton.autotune_at_compile_time, whose autotune block
        # needs raw_stream defined for a kernel inside a user stream context.
        from torch._inductor.codegen.wrapper import PythonWrapperCodegen
        from torch._inductor.utils import fresh_cache

        blocks = []
        run_block = PythonWrapperCodegen.generate_and_run_autotune_block

        def spy(self):
            blocks.append(self.kernel_autotune_calls.getvalue())
            return run_block(self)

        x = torch.randn(1024, device="cuda")
        with (
            fresh_cache(),
            mock.patch.object(
                PythonWrapperCodegen, "generate_and_run_autotune_block", spy
            ),
        ):
            source, cache = _capture_files(
                self, _user_stream_fn, [(x,)], backend="inductor"
            )
        self.assertIn("raw_stream = get_raw_stream(", "".join(blocks))
        runnable = torch.compiler.precompile.load(source, cache)
        with torch.no_grad():
            out = runnable(x)
        torch.testing.assert_close(out, _user_stream_fn(x))

    @skipIfCrossRef
    @unittest.skipUnless(TEST_CUDA and IS_BIG_GPU, "requires Triton GEMM templates")
    @torch._inductor.config.patch(
        multi_kernel_hints=[64, 256],
        max_autotune_gemm=True,
        max_autotune_gemm_backends="TRITON",
    )
    def test_capture_with_multi_kernel_hints(self):
        from torch._inductor.codegen.multi_kernel import (
            SizeHintMultiKernel,
            SizeHintMultiKernelCall,
        )
        from torch._inductor.utils import fresh_cache

        a = torch.randn(128, 64, device="cuda")
        b = torch.randn(64, 64, device="cuda")
        gemm = _multi_kernel_hints_gemm
        built = []
        init = SizeHintMultiKernel.__init__

        def counting_init(self, *args, **kwargs):
            built.append(self)
            init(self, *args, **kwargs)

        with (
            fresh_cache(),
            mock.patch.object(SizeHintMultiKernel, "__init__", counting_init),
        ):
            source, cache = _capture_files(
                self, gemm, [(a, b)], backend="inductor", dynamic=True
            )
        self.assertTrue(built, "capture built no SizeHintMultiKernel")
        dispatched = []
        run = SizeHintMultiKernelCall.run

        def recording_run(self, *args, **kwargs):
            dispatched.append(self.multi_kernel_name)
            return run(self, *args, **kwargs)

        with (
            mock.patch.object(SizeHintMultiKernelCall, "run", recording_run),
            torch.compiler.precompile.no_compilation(),
            torch.no_grad(),
        ):
            out = torch.compiler.precompile.load(source, cache)(a, b)
        self.assertTrue(dispatched, "the artifact ran no SizeHintMultiKernelCall")
        torch.testing.assert_close(out, gemm(a, b))

    @skipIfCrossRef
    @unittest.skipUnless(TEST_CUDA and HAS_TRITON, "requires Triton")
    @parametrize("tracer", ["dynamo", "make_fx"])
    def test_strict_replay_with_multi_kernel(self, tracer):
        outs = self._capture_and_replay(
            _MULTI_KERNEL_MODULE, _MULTI_KERNEL_DRIVER, "multi-kernel phase ok", tracer
        )
        warning = "overrides triton.multi_kernel=1 to 0"
        self.assertIn(warning, outs["capture"].stderr)


_CUSTOM_OP_MODULE = """
import torch

import {bwmod}


@torch.library.custom_op("{ns}::triple", mutates_args=())
def triple(x: torch.Tensor) -> torch.Tensor:
    return x * 3


@triple.register_fake
def _(x):
    return torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    pass


def _backward(ctx, grad):
    return torch.ops.{bwns}.scale.default(grad)


triple.register_autograd(_backward, setup_context=_setup_context)


@torch.library.custom_op("{ns}::bump", mutates_args=("x",))
def bump(x: torch.Tensor) -> None:
    x.add_(1)


@bump.register_fake
def _(x):
    return None

lib = torch.library.Library("{ns}", "FRAGMENT")
lib.define("cpu_only(Tensor x) -> Tensor")
lib.impl("cpu_only", lambda x: x * 2, "CPU")
lib.define("fragment(Tensor x) -> Tensor")
lib.impl("fragment", torch.Tensor.clone, "CompositeExplicitAutograd")

# Dynamo graph-breaks on each of these and runs it eagerly, outside every graph.
@torch.library.custom_op("{ns}::unfakeable", mutates_args=())
def unfakeable(x: torch.Tensor) -> torch.Tensor:
    return x * 2

@unfakeable.register_fake
def _(x):
    return torch.ops.{ns}.cpu_only.default(x)

@torch.library.custom_op("{ns}::not_implemented", mutates_args=())
def not_implemented(x: torch.Tensor) -> torch.Tensor:
    return x * 2

@not_implemented.register_fake
def _(x):
    raise NotImplementedError("no fake result for this input")

@torch.library.custom_op("{ns}::data_dependent", mutates_args=())
def data_dependent(x: torch.Tensor) -> torch.Tensor:
    return x * 2

@data_dependent.register_fake
def _(x):
    return x.new_empty(int(x.sum().item()))

@torch.library.custom_op("{ns}::dynamic_shape", mutates_args=())
def dynamic_shape(x: torch.Tensor) -> torch.Tensor:
    return x * 2

@dynamic_shape.register_fake
def _(x):
    return x.new_empty(torch.library.get_ctx().new_dynamic_size())
"""


# Calls the op without importing the module that registers it, so a standalone
# artifact rebinding these functions does not import that module either.
_ENTRY_MODULE = """
import torch


def fn(x):
    y = x.sin()
    torch.ops.{ns}.bump.default(y)
    return torch.ops.{ns}.triple.default(y) + 1

class Child(torch.nn.Module):
    def forward(self, x):
        y = torch.ops.{ns}.triple.default(x.sin())
        torch._dynamo.graph_break()
        return y + 1

child = Child()

def step(x):
    return child(x * 2) + 1


def train_fn(x):
    x = x.detach().requires_grad_()
    y = torch.ops.{ns}.triple.default(x.sin())
    y.sum().backward()
    return x.grad + y.detach()

def cond_fn(x):
    return torch.cond(x.sum() > 0, lambda y: torch.ops.{ns}.triple.default(y), lambda y: y.cos(), (x,))

def unfakeable_fn(x):
    return torch.ops.{ns}.unfakeable.default(x.sin()) + 1

def not_implemented_fn(x):
    return torch.ops.{ns}.not_implemented.default(x.sin()) + 1

def data_dependent_fn(x):
    return torch.ops.{ns}.data_dependent.default(x.sin()) + 1

def dynamic_shape_fn(x):
    return torch.ops.{ns}.dynamic_shape.default(x.sin()) + 1

# torch.library.define records the module whose body calls it.
torch.library.define("{ns}::entry_op", "(Tensor x) -> Tensor")
torch.library.impl("{ns}::entry_op", "CPU", func=lambda x: x * 2)
torch.library.impl("{ns}::entry_op", "Meta", func=torch.empty_like)

def library_fn(x):
    return torch.ops.{ns}.entry_op.default(torch.ops.{ns}.triple.default(x.sin())) + 1

def fragment_fn(x):
    return torch.ops.{ns}.fragment.default(x.sin()) + 1

# Under only_allow_pt2_compliant_ops, Dynamo graph-breaks on the untagged fragment.
def fragment_break_fn(x):
    return torch.ops.{ns}.fragment.default(x.sin()) + 1

# Frames it cannot resume after that break: it runs the rest of them eagerly.
def fragment_try_break_fn(x):
    return in_try(x.sin()) + in_loop(x.cos())

def in_try(y):
    torch._dynamo.graph_break()
    try:
        return torch.ops.{ns}.fragment.default(y.cos())
    finally:
        pass

def in_loop(y):
    for _ in range(2):
        y = torch.ops.{ns}.fragment.default(y)
    return y
"""


_BACKWARD_OP_MODULE = """
import torch


@torch.library.custom_op("{bwns}::scale", mutates_args=())
def scale(x: torch.Tensor) -> torch.Tensor:
    return x * 3


@scale.register_fake
def _(x):
    return torch.empty_like(x)
"""


_UNUSED_OP_MODULE = """
import torch


@torch.library.custom_op("{ns}::unused", mutates_args=())
def unused(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@unused.register_fake
def _(x):
    return torch.empty_like(x)
"""


_CUSTOM_OP_LIBRARY_MODULE = """
import torch

lib = torch.library.Library("{ns}", "DEF")
lib.define("triple(Tensor x) -> Tensor")
lib.impl("triple", lambda x: x * 3, "CompositeExplicitAutograd")
"""


_CUSTOM_OP_LIBRARY_DRIVER = """
import os
import sys

import torch
from torch.compiler.precompile import capture, load, MakeFxTracer

phase, directory, module, ns, artifact, cache = sys.argv[1:]
sys.path.insert(0, directory)
x = torch.arange(6, dtype=torch.float32)
if phase == "capture":
    __import__(module)
    op = getattr(torch.ops, ns).triple.default
    with capture(
        lambda x: op(x.sin()) + 1,
        artifact_path=artifact,
        cache_path=cache,
        tracer=MakeFxTracer(),
        backend="eager",
    ) as cap:
        torch.save(cap(x), artifact + ".pt")
elif phase == "load":
    assert module not in sys.modules, module
    loaded = load(artifact, cache)
    torch.testing.assert_close(loaded(x), torch.load(artifact + ".pt"))
    assert module in sys.modules, "the artifact did not import its op's module"
else:
    # Loaded under another name, so importing the recorded one runs its
    # Library(ns, "DEF") again, which raises.
    import importlib.util
    import warnings

    path = os.path.join(directory, module + ".py")
    spec = importlib.util.spec_from_file_location("preregistered_ops", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load(artifact, cache)
    assert any(repr(module) in str(w.message) for w in caught), caught
    torch.testing.assert_close(loaded(x), torch.load(artifact + ".pt"))
print("library op phase ok:", phase)
"""


_CUSTOM_OP_DRIVER = """
import os
import sys

import torch

phase, directory, module, entries, unused, tracer, backend, entry = sys.argv[1:9]
bwmod = sys.argv[9]
if phase in ("capture", "replay"):
    sys.path.insert(0, directory)
pc = torch.compiler.precompile
artifact = os.path.join(directory, "artifact.py")
cache = os.path.join(directory, "artifact.cache")
expected_path = os.path.join(directory, "expected.pt")
x = torch.arange(6, dtype=torch.float32)


def exec_module(name, alias):
    import importlib.util

    path = os.path.join(directory, name + ".py")
    spec = importlib.util.spec_from_file_location(alias, path)
    sys.modules[alias] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[alias])


if phase == "capture":
    __import__(module)
    __import__(unused)
    fn = getattr(__import__(entries), entry)
    torch._dynamo.config.nested_graph_breaks = False
    torch._dynamo.config.only_allow_pt2_compliant_ops = entry.endswith("break_fn")
    with pc.capture(
        fn,
        artifact_path=artifact,
        cache_path=cache,
        tracer=pc.DynamoTracer() if tracer == "dynamo" else pc.MakeFxTracer(),
        backend=backend,
    ) as cap:
        torch.save(cap(x), expected_path)
elif phase == "replay":
    assert module not in sys.modules, module
    loaded = pc.load(artifact, cache)
    torch.testing.assert_close(loaded(x), torch.load(expected_path))
    assert module in sys.modules, "the artifact did not import its custom op module"
    assert unused not in sys.modules, "the artifact imported an unused custom op module"
elif phase == "preregistered":
    # The ops are registered by modules the server loaded under other names, so the
    # recorded module does not import and the artifact still loads. A Dynamo
    # artifact imports the entry's module, which is loaded under its own name.
    loads = ((bwmod, bwmod), (module, "preregistered_ops"), (entries, entries))
    for name, alias in loads:
        exec_module(name, alias)
    if (tracer, backend, entry) == ("dynamo", "eager", "train_fn"):
        # The op's Python backward is a frame of the op's module, which it serves.
        try:
            pc.load(artifact, cache)
        except torch.compiler.PrecompileError as e:
            assert repr(module) in str(e), e
        else:
            raise AssertionError("load served a frame of a module it cannot import")
    else:
        loaded = pc.load(artifact, cache)
        torch.testing.assert_close(loaded(x), torch.load(expected_path))
else:
    # Only the op modules are missing: a server loads the entry's module first.
    exec_module(entries, entries)
    try:
        pc.load(artifact, cache)
    except torch.compiler.PrecompileError as e:
        assert repr(module) in str(e), e
    else:
        raise AssertionError("load ran an artifact whose custom op module is missing")
print("custom op phase ok:", phase)
"""


@skipIfTorchDynamo("precompile captures cannot run under dynamo wrapping")
@instantiate_parametrized_tests
class TestPrecompileCustomOpModules(TestCase):
    @skipIfCrossRef
    @parametrize(
        "tracer,backend,entry,mode",
        [
            ("make_fx", "eager", "fn", None),
            ("make_fx", "inductor", "fn", None),
            ("make_fx", "eager", "train_fn", None),
            ("make_fx", "inductor", "train_fn", None),
            ("dynamo", "eager", "fn", "standalone"),
            ("dynamo", "inductor", "fn", "standalone"),
            ("dynamo", "eager", "step", "installed"),
            ("dynamo", "inductor", "cond_fn", "standalone"),
            ("dynamo", "eager", "train_fn", "installed"),
            ("dynamo", "inductor", "train_fn", "standalone"),
            ("dynamo", "eager", "unfakeable_fn", "standalone"),
            ("dynamo", "eager", "not_implemented_fn", "standalone"),
            ("dynamo", "eager", "data_dependent_fn", "standalone"),
            ("dynamo", "eager", "dynamic_shape_fn", "standalone"),
            ("dynamo", "eager", "library_fn", "standalone"),
            ("dynamo", "inductor", "library_fn", "standalone"),
            ("dynamo", "eager", "fragment_fn", "standalone"),
            ("dynamo", "eager", "fragment_break_fn", "standalone"),
            ("dynamo", "eager", "fragment_try_break_fn", "installed"),
        ],
    )
    def test_load_imports_only_the_modules_of_the_custom_ops_it_calls(
        self, tracer, backend, entry, mode
    ):
        with tempfile.TemporaryDirectory() as directory:
            tag = uuid.uuid4().hex
            module, unused = f"precompile_op_module_{tag}", f"precompile_unused_{tag}"
            bwmod, entries = f"precompile_bw_op_{tag}", f"precompile_entries_{tag}"
            ns, bwns = f"precompile_op_test_{tag}", f"precompile_bw_test_{tag}"
            for name, source in (
                (module, _CUSTOM_OP_MODULE),
                (entries, _ENTRY_MODULE),
                (bwmod, _BACKWARD_OP_MODULE),
                (unused, _UNUSED_OP_MODULE),
            ):
                with open(os.path.join(directory, name + ".py"), "w") as f:
                    f.write(
                        source.replace("{ns}", ns)
                        .replace("{bwns}", bwns)
                        .replace("{bwmod}", bwmod)
                    )
            for phase in ("capture", "replay", "preregistered", "missing"):
                out = subprocess.run(
                    [sys.executable, "-c", _CUSTOM_OP_DRIVER, phase, directory]
                    + [module, entries, unused, tracer, backend, entry, bwmod],
                    capture_output=True,
                    text=True,
                    timeout=900,
                )
                self.assertEqual(out.returncode, 0, out.stderr)
                self.assertIn(f"custom op phase ok: {phase}", out.stdout)
            with open(os.path.join(directory, "artifact.py")) as f:
                python_code = f.read()
            (line,) = [
                line
                for line in python_code.splitlines()
                if line.startswith("CUSTOM_OP_MODULES = ")
            ]
            # A make_fx training capture traces the backward, and a Dynamo one
            # records the ops of Inductor's backward code or of the backward frame
            # it compiled, so the backward op's module is recorded.
            traced_bw = entry == "train_fn"
            # A Dynamo artifact also imports its frames' modules, which may register
            # an op or kernel, in the order their imports finished at capture.
            modules = (bwmod, module) if traced_bw else (module,)
            modules += (entries,) if tracer == "dynamo" else ()
            self.assertEqual(line, f"CUSTOM_OP_MODULES = {modules!r}")
            if traced_bw:
                self.assertIn(repr((f"{bwns}::scale", "")), python_code)
            if entry == "fn":
                (ops_line,) = [
                    line
                    for line in python_code.splitlines()
                    if line.startswith("CUSTOM_OPS = ")
                ]
                ops = ast.literal_eval(ops_line.removeprefix("CUSTOM_OPS = "))
                self.assertIn((f"{ns}::bump", ""), ops)
                self.assertIn((f"{ns}::triple", ""), ops)
            if mode is not None:
                self.assertIn(f'SERVING_MODE = "{mode}"', python_code)

    @parametrize("tracer", ["make_fx", "dynamo"])
    def test_inductor_records_the_custom_ops_its_code_calls(self, tracer):
        from torch._inductor import decomposition
        from torch.library import _scoped_library

        ns = "precompile_inductor_ops"
        directory = self.enterContext(tempfile.TemporaryDirectory())
        artifact = os.path.join(directory, "artifact.py")
        cache = os.path.join(directory, "artifact.cache")
        x = torch.arange(4, dtype=torch.float32)
        ops = getattr(torch.ops, ns)

        def insert_op(graph):
            (out,) = graph.find_nodes(op="output")
            with graph.inserting_before(out):
                result = graph.call_function(ops.inserted.default, out.args[0])
            out.args = ((result,),)

        with _scoped_library(ns, "FRAGMENT") as lib:
            lib.define("inserted(Tensor x) -> Tensor")
            lib.impl("inserted", lambda x: x * 2, "CompositeExplicitAutograd")
            with _scoped_library(ns, "FRAGMENT") as decomposed_lib:
                decomposed_lib.define("decomposed(Tensor x) -> Tensor")
                decomposed_lib.impl(
                    "decomposed", lambda x: x * 2, "CompositeExplicitAutograd"
                )
                op = ops.decomposed.default
                decomposition.register_decomposition(op)(lambda x: x * 2)
                decomposition.fast_random_decomps.cache_clear()
                self.addCleanup(decomposition.fast_random_decomps.cache_clear)
                self.addCleanup(decomposition.decompositions.pop, op)
                with torch._inductor.config.patch(post_grad_custom_post_pass=insert_op):
                    _capture_files(
                        self,
                        _decomposed_op_fn,
                        [(x,)],
                        "inductor",
                        tracer=MakeFxTracer() if tracer == "make_fx" else None,
                        paths=(artifact, cache),
                    )
            # Inductor decomposed the op away, so a make_fx artifact loads without
            # it. A Dynamo artifact still needs it: its guards name the op.
            if tracer == "make_fx":
                expected = ((f"{ns}::inserted", ""),)
                self.assertEqual(load(artifact, cache)(x), (x.sin() * 2 + 1) * 2)
            else:
                expected = ((f"{ns}::decomposed", ""), (f"{ns}::inserted", ""))
                with self.assertRaisesRegex(PrecompileError, f"{ns}::decomposed"):
                    load(artifact, cache)
            with open(artifact) as f:
                self.assertIn(f"CUSTOM_OPS = {expected!r}", f.read())
        with self.assertRaisesRegex(PrecompileError, f"{ns}::inserted"):
            load(artifact, cache)

    @skipIfCrossRef
    def test_load_imports_the_torch_module_defining_a_library_op(self):
        # torch.ao.quantization.fx._decomposed defines quantized_decomposed with
        # Library.define, and a plain `import torch` does not import it.
        module = "torch.ao.quantization.fx._decomposed"
        script = textwrap.dedent(
            f"""
            import sys
            import torch
            from torch.compiler.precompile import capture, load, MakeFxTracer
            phase, artifact, cache = sys.argv[1:]
            x = torch.linspace(-20, 20, 8)
            if phase == "capture":
                import {module}
                def fn(x):
                    q = torch.ops.quantized_decomposed.quantize_per_tensor.default
                    return q(x, 0.1, 0, -128, 127, torch.int8)
                with capture(fn, artifact_path=artifact, cache_path=cache, tracer=MakeFxTracer(), backend="eager") as cap:
                    torch.save(cap(x), artifact + ".pt")
            else:
                assert "{module}" not in sys.modules
                torch.testing.assert_close(load(artifact, cache)(x), torch.load(artifact + ".pt"))
            print("ok", phase)
            """
        )
        directory = self.enterContext(tempfile.TemporaryDirectory())
        paths = [os.path.join(directory, "artifact.py"), os.path.join(directory, "c")]
        for phase in ("capture", "load"):
            cmd = [sys.executable, "-c", script, phase, *paths]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(f"ok {phase}", out.stdout)
        with open(paths[0]) as f:
            self.assertIn(f"CUSTOM_OP_MODULES = {(module,)!r}", f.read())

    @skipIfCrossRef
    def test_load_imports_the_user_module_defining_a_library_op(self):
        tag = uuid.uuid4().hex
        module, ns = f"precompile_library_op_{tag}", f"precompile_library_test_{tag}"
        directory = self.enterContext(tempfile.TemporaryDirectory())
        with open(os.path.join(directory, module + ".py"), "w") as f:
            f.write(_CUSTOM_OP_LIBRARY_MODULE.replace("{ns}", ns))
        artifact = os.path.join(directory, "artifact.py")
        args = [directory, module, ns, artifact, os.path.join(directory, "c")]
        for phase in ("capture", "load", "preregistered"):
            cmd = [sys.executable, "-c", _CUSTOM_OP_LIBRARY_DRIVER, phase, *args]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(f"library op phase ok: {phase}", out.stdout)
        with open(artifact) as f:
            source = f.read()
        self.assertIn(f"CUSTOM_OP_MODULES = {(module,)!r}", source)
        # Its kernel overrode no other, so its failed import only warns.
        self.assertIn("CUSTOM_OP_OVERRIDE_MODULES = {}", source)

    @skipIfCrossRef
    @parametrize("shared", (False, True))
    def test_load_imports_the_module_registering_a_library_op_kernel(self, shared):
        tag = uuid.uuid4().hex
        defmod, implmod = f"precompile_def_{tag}", f"precompile_impl_{tag}"
        ns = f"precompile_kernel_test_{tag}"
        directory = self.enterContext(tempfile.TemporaryDirectory())
        sources = {
            defmod: f'import torch\nlib = torch.library.Library("{ns}", "DEF")\nlib.define("triple(Tensor x) -> Tensor")\n',
            implmod: f'import torch, {defmod}\nlib = torch.library.Library("{ns}", "IMPL")\nlib.impl("triple", lambda x: x * 3, "CPU")\n',
        }
        if shared:
            # The kernel is attributed to defmod, which built the Library, so the
            # artifact does not import implmod and only the load check catches it.
            impl = 'lib.impl("triple", lambda x: x * 3, "CPU")'
            sources[implmod] = f"import {defmod}\n{defmod}.{impl}\n"
        for name, source in sources.items():
            with open(os.path.join(directory, name + ".py"), "w") as f:
                f.write(source)
        script = textwrap.dedent(
            f"""
            import sys
            import torch
            from torch.compiler.precompile import capture, load, MakeFxTracer
            phase, artifact, cache = sys.argv[1:]
            sys.path.insert(0, {directory!r})
            x = torch.arange(6, dtype=torch.float32)
            if phase == "capture":
                import {implmod}
                op = torch.ops.{ns}.triple.default
                with capture(lambda x: op(x.sin()) + 1, artifact_path=artifact, cache_path=cache, tracer=MakeFxTracer(), backend="eager") as cap:
                    torch.save(cap(x), artifact + ".pt")
            elif phase == "load":
                assert "{implmod}" not in sys.modules
                torch.testing.assert_close(load(artifact, cache)(x), torch.load(artifact + ".pt"))
            else:
                try:
                    load(artifact, cache)
                except torch.compiler.PrecompileError as e:
                    print(e)
            print("ok", phase)
            """
        )
        paths = [os.path.join(directory, "artifact.py"), os.path.join(directory, "c")]
        for phase in ("capture", "broken") if shared else ("capture", "load", "broken"):
            if phase == "broken" and not shared:
                # The schema is still registered by defmod, but not the CPU kernel.
                with open(os.path.join(directory, implmod + ".py"), "w") as f:
                    f.write("raise ImportError('no kernels here')\n")
            cmd = [sys.executable, "-c", script, phase, *paths]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(f"ok {phase}", out.stdout)
        self.assertIn(f"['{ns}::triple (CPU kernel)']", out.stdout)
        with open(paths[0]) as f:
            source = f.read()
        modules = (defmod,) if shared else (defmod, implmod)
        self.assertIn(f"CUSTOM_OP_MODULES = {modules!r}", source)
        self.assertIn(f"CUSTOM_OP_KERNELS = {{'{ns}::triple': ('CPU',)}}", source)

    @skipIfCrossRef
    @parametrize("mode", ("load", "broken", "deferred", "reordered", "nested"))
    def test_load_imports_the_overriding_kernel_module_last(self, mode):
        tag = uuid.uuid4().hex
        # Alphabetical order would import the overriding module first.
        override, vendor = f"precompile_a_override_{tag}", f"precompile_z_vendor_{tag}"
        cuda_only, ns = f"precompile_cuda_{tag}", f"precompile_override_test_{tag}"
        directory = self.enterContext(tempfile.TemporaryDirectory())
        deferred, nested = mode == "deferred", mode == "nested"
        lib = f'import torch\nlib = torch.library.Library("{ns}", "IMPL")\n'
        sources = {
            vendor: f'import torch\nlib = torch.library.Library("{ns}", "DEF")\nlib.define("op(Tensor x) -> Tensor")\nlib.impl("op", lambda x: x * 3, "CPU")\n'
            # Imported from inside vendor, so it finishes first.
            + (f"import {override}\n" if nested else ""),
            # A deferred override registers its kernel only when enable() runs.
            override: 'import os\nmode = os.environ.get("PRECOMPILE_OVERRIDE")\nif mode == "broken":\n    raise ImportError("broken")\n'
            + lib
            + 'def enable():\n    lib.impl("op", lambda x: x * 5, "CPU")\nif mode != "deferred":\n    enable()\n',
            cuda_only: lib + 'lib.impl("op", lambda x: x * 7, "CUDA")\n',
        }
        for name, source in sources.items():
            with open(os.path.join(directory, name + ".py"), "w") as f:
                f.write(source)
        script = textwrap.dedent(
            f"""
            import sys, warnings
            import torch
            from torch.compiler.precompile import capture, load, MakeFxTracer
            phase, artifact, cache = sys.argv[1:]
            sys.path.insert(0, {directory!r})
            x = torch.arange(6, dtype=torch.float32)
            if phase == "capture":
                warnings.simplefilter("ignore")
                import {vendor}, {override}, {cuda_only}
                if {deferred}:
                    {override}.enable()
                op = torch.ops.{ns}.op.default
                with capture(lambda x: op(x), artifact_path=artifact, cache_path=cache, tracer=MakeFxTracer(), backend="eager") as cap:
                    torch.testing.assert_close(cap(x), x * 5)
            elif phase in ("load", "nested"):
                torch.testing.assert_close(load(artifact, cache)(x), x * 5)
                assert "{cuda_only}" not in sys.modules
            else:
                if phase == "reordered":
                    warnings.simplefilter("ignore")
                    import {override}, {vendor}
                # vendor's x * 3 CPU kernel must not stand in for the override's.
                try:
                    load(artifact, cache)
                except torch.compiler.PrecompileError as e:
                    print(e)
                else:
                    raise AssertionError("load did not fail")
            print("ok", phase)
            """
        )
        paths = [os.path.join(directory, "artifact.py"), os.path.join(directory, "c")]
        env = dict(os.environ)
        for phase in ("capture", mode):
            # The override breaks only at load; a deferred one is deferred at both.
            breaks = phase != "capture" or deferred
            env["PRECOMPILE_OVERRIDE"] = mode if breaks else ""
            cmd = [sys.executable, "-c", script, phase, *paths]
            out = subprocess.run(
                cmd, capture_output=True, text=True, timeout=900, env=env
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(f"ok {phase}", out.stdout)
        if mode == "broken":
            self.assertIn(f"failed to import: {[override]!r}", out.stdout)
        elif mode not in ("load", "nested"):
            replaced = [f"{ns}::op (CPU kernel of {override})"]
            self.assertIn(f"another kernel replaced: {replaced!r}", out.stdout)
        with open(paths[0]) as f:
            source = f.read()
        modules = (override, vendor) if nested else (vendor, override)
        self.assertIn(f"CUSTOM_OP_MODULES = {modules!r}", source)
        overrides = {f"{ns}::op": {"CPU": override}}
        self.assertIn(f"CUSTOM_OP_OVERRIDE_MODULES = {overrides!r}", source)

    @skipIfCrossRef
    @parametrize("mode", ("load", "broken", "skipped"))
    def test_load_checks_a_register_kernel_from_another_module(self, mode):
        tag = uuid.uuid4().hex
        vendor, override = f"precompile_vendor_{tag}", f"precompile_override_{tag}"
        ns = f"precompile_rk_test_{tag}"
        directory = self.enterContext(tempfile.TemporaryDirectory())
        # The override replaces only vendor's _backend_fns["cpu"]: the dispatcher
        # kernel stays custom_ops.py's.
        sources = {
            vendor: f'import torch\n@torch.library.custom_op("{ns}::op", mutates_args=(), device_types="cpu")\ndef op(x: torch.Tensor) -> torch.Tensor:\n    return x * 3\n',
            override: f'import os, torch, {vendor}\nmode = os.environ.get("PRECOMPILE_OVERRIDE")\nif mode == "broken":\n    raise ImportError("broken")\nif mode != "skipped":\n    {vendor}.op.register_kernel("cpu", lambda x: x * 5)\n',
        }
        for name, source in sources.items():
            with open(os.path.join(directory, name + ".py"), "w") as f:
                f.write(source)
        script = textwrap.dedent(
            f"""
            import sys, warnings
            import torch
            from torch.compiler.precompile import capture, load, MakeFxTracer
            phase, artifact, cache = sys.argv[1:]
            sys.path.insert(0, {directory!r})
            x = torch.arange(6, dtype=torch.float32)
            if phase == "capture":
                import {override}
                op = torch.ops.{ns}.op.default
                with capture(lambda x: op(x), artifact_path=artifact, cache_path=cache, tracer=MakeFxTracer(), backend="eager") as cap:
                    torch.testing.assert_close(cap(x), x * 5)
            elif phase == "load":
                torch.testing.assert_close(load(artifact, cache)(x), x * 5)
            else:
                # vendor's x * 3 CPU kernel must not stand in for the override's.
                warnings.simplefilter("ignore")
                try:
                    load(artifact, cache)
                except torch.compiler.PrecompileError as e:
                    print(e)
                else:
                    raise AssertionError("load did not fail")
            print("ok", phase)
            """
        )
        paths = [os.path.join(directory, "artifact.py"), os.path.join(directory, "c")]
        env = dict(os.environ)
        for phase in ("capture", mode):
            env["PRECOMPILE_OVERRIDE"] = "" if phase == "capture" else mode
            cmd = [sys.executable, "-c", script, phase, *paths]
            out = subprocess.run(
                cmd, capture_output=True, text=True, timeout=900, env=env
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(f"ok {phase}", out.stdout)
        if mode == "broken":
            self.assertIn(f"failed to import: {[override]!r}", out.stdout)
        elif mode == "skipped":
            replaced = [f"{ns}::op (CPU kernel of {override})"]
            self.assertIn(f"another kernel replaced: {replaced!r}", out.stdout)
        with open(paths[0]) as f:
            source = f.read()
        self.assertIn(f"CUSTOM_OP_MODULES = {(vendor, override)!r}", source)
        overrides = {f"{ns}::op": {"CPU": override}}
        self.assertIn(f"CUSTOM_OP_OVERRIDE_MODULES = {overrides!r}", source)


def _decomposed_op_fn(x):
    return torch.ops.precompile_inductor_ops.decomposed.default(x.sin()) + 1


def _composite_impl(x):
    return torch.ops.precompile_no_fake.op.default(x) * 2


def _composite_op_fn(x):
    # Fake mode fails on the decomposed op, but the graph break runs this one.
    return torch.ops.precompile_no_fake.composite.default(x.sin()) + 1


def _caught_fake_failure_fn(x):
    # The fake impl raises, which this try handles inside the trace: the compiled
    # code never calls the op.
    try:
        y = torch.ops.precompile_fake_raises.op.default(x)
    except RuntimeError:
        y = x.cos()
    return y + 1


class _UserContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _eager_fallback_op_fn(x):
    x = x.sin()
    torch._dynamo.graph_break()
    # Dynamo cannot graph-break under a user context manager, so it falls back
    # to eager on the resume frame, which serving then runs eagerly.
    with _UserContext():
        x = torch.ops.precompile_no_fake.op.default(x)
    return x + 1


def legacy_op(x: torch.Tensor) -> torch.Tensor: ...


@skipIfTorchDynamo("precompile captures cannot run under dynamo wrapping")
@instantiate_parametrized_tests
class TestPrecompileCustomOpRecording(TestCase):
    def _op(self, name):
        from torch._library.custom_ops import OPDEFS

        ns = f"precompile_recording_{uuid.uuid4().hex}"

        @torch.library.custom_op(f"{ns}::{name}", mutates_args=())
        def op(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        self.addCleanup(op._lib._destroy)
        self.addCleanup(OPDEFS.pop, f"{ns}::{name}", None)
        return op, f"{ns}::{name}"

    def test_op_names_include_ops_passed_to_higher_order_ops(self):
        from torch._precompile import _op_names

        called, called_name = self._op("called")
        passed, passed_name = self._op("passed")
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.call_function(called._opoverload, (x,))
        # As auto_functionalized and with_effects take the op they run.
        z = graph.call_function(operator.getitem, ((passed._opoverload, y), 1))
        graph.call_function(torch.ops.aten.add.Tensor, (y, z))
        graph.output(z)
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        expected = {(called_name, ""), (passed_name, ""), ("aten::add", "Tensor")}
        self.assertEqual(_op_names(gm), expected)

    def test_op_names_walk_subgraphs_and_expand_packets(self):
        from torch._precompile import _op_names

        inner_op, inner_name = self._op("inner")
        packet_op, packet_name = self._op("packet")
        packet = getattr(torch.ops, packet_name.split("::")[0]).packet
        sub = torch.fx.Graph()
        sub.output(sub.call_function(inner_op._opoverload, (sub.placeholder("x"),)))
        graph = torch.fx.Graph()
        graph.output(graph.call_function(packet, (graph.placeholder("x"),)))
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        gm.add_submodule("branch", torch.fx.GraphModule(torch.nn.Module(), sub))
        self.assertEqual(_op_names(gm), {(inner_name, ""), (packet_name, "")})

    def test_load_checks_ops_not_modules(self):
        from torch._functorch._aot_autograd.codegen import PySourceBuilder
        from torch._precompile import (
            _custom_op_modules,
            _custom_ops,
            _KERNEL_KEYS,
            _parse_artifact_metadata,
            _write_custom_op_imports,
        )
        from torch.library import _scoped_library

        ns = f"precompile_define_{uuid.uuid4().hex}"
        lib = self.enterContext(_scoped_library(ns, "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        lib.impl("op", lambda x: x.clone(), "CompositeExplicitAutograd")
        names = {(f"{ns}::op", ""), ("aten::add", "Tensor")}
        # A Library a torch helper created records no module, but is still checked.
        found = _custom_op_modules(dict.fromkeys(names, ("CPU",)))
        self.assertEqual((found.modules, found.unrecorded), ((), ((f"{ns}::op", ""),)))
        self.assertEqual(_custom_ops(names), ((f"{ns}::op", ""),))

        # A module that imports but raises is collected like a missing one.
        broken = f"precompile_broken_{uuid.uuid4().hex}"
        directory = self.enterContext(tempfile.TemporaryDirectory())
        with open(os.path.join(directory, broken + ".py"), "w") as f:
            f.write("raise RuntimeError('half registered')\n")
        self.enterContext(mock.patch.object(sys, "path", [directory, *sys.path]))
        modules = (broken, "precompile_no_such_module")

        def run(ops):
            buf = PySourceBuilder()
            _write_custom_op_imports(
                buf, modules, ops, dict.fromkeys(ops, _KERNEL_KEYS)
            )
            namespace = {}
            exec(buf.getvalue(), namespace)
            return buf.getvalue(), namespace

        with self.assertWarnsRegex(UserWarning, rf"'{broken}' raised RuntimeError"):
            source, namespace = run(((f"{ns}::op", ""),))
        # Only the metadata names stay in the artifact's namespace.
        names = {name for name in namespace if not name.startswith("__")}
        self.assertEqual(
            names,
            {
                "CUSTOM_OP_MODULES",
                "CUSTOM_OPS",
                "CUSTOM_OP_KERNELS",
                "CUSTOM_OP_OVERRIDE_MODULES",
            },
        )
        with self.assertNoLogs("torch._precompile", "DEBUG"):
            with self.assertRaisesRegex(PrecompileError, "missing calling-convention"):
                _parse_artifact_metadata(source)
        with self.assertRaisesRegex(
            torch.compiler.PrecompileError,
            rf"{ns}::missing\.out'\]\..*'precompile_no_such_module'",
        ) as raised:
            run(((f"{ns}::op", ""), (f"{ns}::missing", "out")))
        # Chained to the first module's error.
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    def test_torch_cpp_op_is_decided_by_namespace_and_source_root(self):
        from torch._precompile import (
            _custom_op_modules,
            _CustomOpModules,
            _torch_cpp_op,
            _torch_source_root,
        )

        op = ("inductor::accumulate_grad_", "")
        self.assertEqual(
            _custom_op_modules({op: ("CPU",)}), _CustomOpModules((), (), ())
        )
        root = mock.patch("torch._precompile._torch_source_root", return_value="/pt")
        path = mock.patch("torch._precompile._registration_path", return_value="/x.cpp")
        with root, path:
            # As an extension built elsewhere would record its TORCH_LIBRARY_FRAGMENT.
            self.assertEqual(
                _custom_op_modules({op: ("CPU",)}), _CustomOpModules((), (op,), ())
            )
        # Under the root (an in-tree test/cpp_extensions build, ~/.cache/torch_extensions
        # under a home root) or with no root, only the namespace decides.
        for root, path in (
            ("/pt", "/pt/test/cpp_extensions/ext.cpp"),
            ("/home/u", "/home/u/.cache/torch_extensions/ext/ext.cpp"),
            (None, "/x.cpp"),
        ):
            with (
                mock.patch("torch._precompile._torch_source_root", return_value=root),
                mock.patch("torch._precompile._registration_path", return_value=path),
            ):
                self.assertFalse(_torch_cpp_op("precompile_ext::op", ""))
                self.assertTrue(_torch_cpp_op("inductor::op", ""))
        # No recorded path, or an out-of-tree build sharing only "/", records no root.
        lstm = "/pt/aten/src/ATen/native/RNN.cpp"
        for add in ("", "/tmp/build/aten/src/ATen/RegisterSchema.cpp"):
            paths = {"aten::add": add, "aten::quantized_lstm": lstm}
            with mock.patch(
                "torch._precompile._registration_path",
                side_effect=lambda o, _: paths[o],
            ):
                self.assertIsNone(_torch_source_root.__wrapped__())

    def test_kernels_recorded_only_for_the_graph_devices(self):
        from torch._precompile import _COMPOSITE_KERNEL_KEYS, _graph_kernel_keys
        from torch.library import _scoped_library

        ns = f"precompile_devices_{uuid.uuid4().hex}"
        lib = self.enterContext(_scoped_library(ns, "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        for key in ("CPU", "SparseCPU", "CUDA", "CompositeExplicitAutograd"):
            lib.impl("op", lambda x: x.clone(), key)
        op = getattr(torch.ops, ns).op.default
        directory = self.enterContext(tempfile.TemporaryDirectory())
        artifact = os.path.join(directory, "artifact.py")
        cache = os.path.join(directory, "artifact.cache")

        def read_kernels():
            with open(artifact) as f:
                (line,) = [x for x in f if x.startswith("CUSTOM_OP_KERNELS = ")]
            return ast.literal_eval(line.removeprefix("CUSTOM_OP_KERNELS = "))

        def kernels(fn, *args):
            with capture(
                fn,
                artifact_path=artifact,
                cache_path=cache,
                tracer=MakeFxTracer(),
                backend="eager",
            ) as cap:
                cap(*args)
            return read_kernels()

        # A CPU graph does not require the op's CUDA kernel at load.
        expected = {f"{ns}::op": ("CPU", "CompositeExplicitAutograd")}
        self.assertEqual(kernels(lambda x: op(x), torch.randn(2)), expected)
        # A real-mode trace records no tensor for the sparse parameter, so its
        # SparseCPU key comes from the example inputs.
        model = torch.nn.Module()
        sparse = torch.randn(2).to_sparse()
        model.w = torch.nn.Parameter(sparse, requires_grad=False)
        keys = ("CPU", "SparseCPU", "CompositeExplicitAutograd")

        def fn(m, x):
            return op(m.w).to_dense() + x

        self.assertEqual(kernels(fn, model, torch.randn(2)), {f"{ns}::op": keys})
        # QuantizedMeta, like many per-backend keys, does not parse as a key name.
        quantized_meta = torch._C.DispatchKeySet(torch._C.DispatchKey.QuantizedMeta)
        gm = torch.fx.symbolic_trace(lambda x: x)
        with mock.patch.object(torch._C, "_dispatch_keys", return_value=quantized_meta):
            keys = _graph_kernel_keys(gm, [torch.randn(2)])
        self.assertEqual(keys, _COMPOSITE_KERNEL_KEYS)

        # As does a Dynamo capture's.
        def dynamo_capture(body):
            # Of fn in a new module, defined with body, where ops is torch.ops.<ns>.
            name = self._module(f"import torch\nops = torch.ops.{ns}\ndef fn{body}\n")
            return capture(
                importlib.import_module(name).fn,
                artifact_path=artifact,
                cache_path=cache,
                tracer=DynamoTracer(),
                backend="eager",
            )

        with dynamo_capture("(x): return ops.op(x)") as cap:
            cap(torch.randn(2))
        self.assertEqual(read_kernels(), expected)

        # Graph-break ops are checked on the devices the frames ran on, or every
        # kernel with no compiled graph naming a device.
        lib.define("nofake(Tensor x) -> Tensor")
        for key in ("CPU", "CUDA"):
            lib.impl("nofake", lambda x: x.clone(), key)
        nofake = "(*a): return ops.nofake(*a)"
        with dynamo_capture(nofake) as cap:
            cap(torch.randn(2))
        self.assertEqual(read_kernels(), {f"{ns}::nofake": ("CPU",)})
        with dynamo_capture(nofake) as cap:
            cap(torch.randn(2))
            # As a frame whose graphs name no device: its tensors come from elsewhere.
            package = cap._session._package
            package._device_types = frozenset()
            package.device_types.clear()
            package.graph_break_op_devices.clear()
        expected = {f"{ns}::nofake": ("CPU", "CUDA")}
        self.assertEqual(read_kernels(), expected)
        with dynamo_capture(nofake) as cap:
            with torch._dynamo.config.patch(only_allow_pt2_compliant_ops=True):
                cap(torch.randn(2))
            # As CUDA frames around a non-compliant op called on CPU tensors via *a.
            package = cap._session._package
            package._device_types = frozenset({"cuda"})
            for backend_id in package.device_types:
                package.device_types[backend_id] = frozenset({"cuda"})
        self.assertEqual(read_kernels(), expected)
        # Neither an aten graph-break op on CPU nor a CPU graph adds a CPU kernel
        # to a CUDA graph's op.
        with dynamo_capture("(x, c): return ops.op(x), c.nonzero() + 1") as cap:
            cap(torch.randn(2), torch.randn(2))
            package = cap._session._package
            self.assertIn(("aten::nonzero", ""), package.graph_break_op_names)
            self.assertEqual(len(package.op_names), 2)
            for backend_id, names in package.op_names.items():
                device = "cuda" if (f"{ns}::op", "") in names else "cpu"
                package.device_types[backend_id] = frozenset({device})
        cuda = {f"{ns}::op": ("CUDA", "CompositeExplicitAutograd")}
        self.assertEqual(read_kernels(), cuda)

    def test_torch_op_namespaces_cover_torchs_cpp_registrations(self):
        from torch._precompile import _torch_source_root

        if _torch_source_root() is None:
            self.skipTest("this build recorded no source root for torch's C++ ops")
        # A fresh interpreter, so no test's extension library has added ops.
        code = textwrap.dedent(
            """
            import os, torch
            from torch._precompile import _registration_path, _torch_source_root
            from torch._precompile import _TORCH_OP_NAMESPACES
            prefix = os.path.normcase(os.path.join(_torch_source_root(), ""))
            tests = os.path.join(prefix, "test", "")  # Windows loads their DLLs too
            namespaces = set()
            for name in torch._C._dispatch_get_all_op_names():
                op, _, overload = name.partition(".")
                path = os.path.normcase(_registration_path(op, overload))
                if path.startswith(prefix) and not path.startswith(tests) and not path.endswith(".py"):
                    namespaces.add(op.split("::")[0])
            print(sorted(namespaces - _TORCH_OP_NAMESPACES))
            """
        )
        cmd = [sys.executable, "-c", code]
        out = subprocess.check_output(cmd, text=True, timeout=600)
        msg = "add these to _TORCH_OP_NAMESPACES in torch/_precompile.py, or artifacts import torch's modules for their ops"
        self.assertEqual(out.strip(), "[]", msg)

    def test_pystub_module_is_recorded(self):
        from torch._precompile import _custom_op_module

        # As a C++ op that names its module with m.set_python_module.
        name = f"precompile_pystub_{uuid.uuid4().hex}::op"
        with mock.patch.object(torch._C, "_dispatch_pystub") as dispatch_pystub:
            dispatch_pystub.return_value = ("unittest", "context")
            self.assertEqual(_custom_op_module(name, ""), "unittest")
            dispatch_pystub.return_value = None
            self.assertIsNone(_custom_op_module(name, ""))

    def test_a_cpp_extension_ops_cpp_kernels_are_not_reported(self):
        from torch._precompile import _custom_op_modules

        # As an op of a module, defined by a C++ extension or in Python, with a kernel
        # from a C++ extension the module loads, or from a script run as __main__.
        ns = f"precompile_ext_{uuid.uuid4().hex}"
        lib = self.enterContext(torch.library._scoped_library(ns, "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        lib.impl("op", torch.clone, "CPU")
        dump, op, at = torch._C._dispatch_dump, f"{ns}::op", "CPU: registered at "
        pystub = ("unittest", "context")
        cases = [(s, "/ext/k.cu", ()) for s in ("/ext/op.cpp", "/ext/ops.py")]
        cases.append(("/ext/op.cpp", "/main.py", ((op, "CPU"),)))
        for schema, path, untracked in cases:
            cpp = lambda q: re.sub(rf"(?m)^{at}\S+:", f"{at}{path}:", dump(q))  # noqa: E731
            with (
                mock.patch.object(torch._C, "_dispatch_pystub", return_value=pystub),
                mock.patch.object(torch._C, "_dispatch_dump", side_effect=cpp),
                mock.patch("torch._precompile._registration_path", return_value=schema),
            ):
                found = _custom_op_modules({(op, ""): ("CPU",)})
            self.assertEqual(found.modules, pystub[:1])
            self.assertEqual(found.untracked_kernels, untracked)

    @parametrize("backend", ("eager", "inductor"))
    def test_a_single_graph_capture_warns_once_about_an_unrecorded_op(self, backend):
        op, qualname = self._op("in_main")
        op._init_fn.__module__ = "__main__"
        op.register_fake(torch.empty_like)
        inputs, tracer = [(torch.ones(4),)], MakeFxTracer()
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            _capture_files(self, lambda x: op(x) + 1, inputs, backend, tracer=tracer)
        (warning,) = [m for m in logs.output if qualname in m]
        self.assertIn("no importable module is known to register", warning)

    @parametrize("backend", ("eager", "inductor"))
    def test_a_single_graph_capture_warns_about_a_kernel_registered_from_main(
        self, backend
    ):
        op, qualname = self._op("overridden")
        module = types.ModuleType(f"precompile_registering_{uuid.uuid4().hex}")
        module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
        # Not mock.patch.dict, which would drop the modules the compile imports.
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__)
        callers = op._backend_fn_callers
        op._init_fn.__module__ = callers["CompositeExplicitAutograd"] = module.__name__
        op.register_fake(torch.empty_like)
        inputs, tracer = [(torch.ones(4),)], MakeFxTracer()
        with self.assertNoLogs("torch._precompile", level="WARNING"):
            _capture_files(self, lambda x: op(x) + 1, inputs, backend, tracer=tracer)
        # As a script run as __main__ overrides the op's CPU kernel.
        src = "lib = Library(ns, 'IMPL')\nlib.impl(name, torch.neg, 'CPU')"
        path = os.path.join(tempfile.gettempdir(), "precompile_main.py")
        scope = {"Library": torch.library.Library, "torch": torch}
        scope.update(ns=op._namespace, name=op._name)
        exec(compile(src, path, "exec"), scope)
        self.addCleanup(scope["lib"]._destroy)
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            _capture_files(self, lambda x: op(x) + 1, inputs, backend, tracer=tracer)
        (warning,) = [m for m in logs.output if qualname in m]
        self.assertIn(f"run the kernels {qualname} (CPU), which no recorded", warning)

    @parametrize("helper", ("register_kernel", "impl"))
    def test_the_module_calling_register_kernel_or_impl_registers_the_kernel(
        self, helper
    ):
        from torch._precompile import _custom_op_modules, _warn_unregistered_ops

        op, qualname = self._op("overridden")
        module, other = (
            types.ModuleType(f"precompile_registering_{uuid.uuid4().hex}")
            for _ in range(2)
        )
        for m in (module, other):
            m.__spec__ = importlib.machinery.ModuleSpec(m.__name__, None)
            self.enterContext(_replace_module(m.__name__, m))
        callers = op._backend_fn_callers
        op._init_fn.__module__ = callers["CompositeExplicitAutograd"] = module.__name__
        keys = ("CPU", "CUDA", "XPU", "CompositeExplicitAutograd")
        libs = self.enterContext(mock.patch.object(torch.library, "_keep_alive", []))
        self.addCleanup(lambda: [lib._destroy() for lib in libs])

        def register(caller, device, kernel):
            code = f"torch.library.{helper}(qualname, device, kernel)"
            scope = {"qualname": qualname, "device": device, "kernel": kernel}
            exec(code, {"__name__": caller, "torch": torch}, scope)
            return _custom_op_modules({(qualname, ""): keys})

        # The calling module counts, not the kernel's: the op's module registers a
        # functools.partial, another importable module a function of the op's
        # module, which the artifact then imports, and __main__ one as well.
        in_module = lambda x: x + 2  # noqa: E731
        in_module.__module__ = module.__name__
        found = register(module.__name__, "cpu", functools.partial(torch.add, other=1))
        self.assertEqual(
            (found.modules, found.untracked_kernels), ((module.__name__,), ())
        )
        found = register(other.__name__, "xpu", in_module)
        self.assertEqual(
            (found.modules, found.untracked_kernels),
            ((module.__name__, other.__name__), ()),
        )
        # Under python -m, __main__ has a spec but is the loading process's own.
        spec = importlib.machinery.ModuleSpec("precompile_train", None)
        self.enterContext(mock.patch.object(sys.modules["__main__"], "__spec__", spec))
        found = register("__main__", "cuda", in_module)
        self.assertEqual(found.untracked_kernels, ((qualname, "CUDA"),))
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            _warn_unregistered_ops(found)
        (warning,) = logs.output
        self.assertIn(f"run the kernels {qualname} (CUDA), which no recorded", warning)
        # A spawn worker runs that __main__ again as __mp_main__.
        mp_main = types.ModuleType("__mp_main__")
        mp_main.__spec__ = spec
        self.enterContext(_replace_module("__mp_main__", mp_main))
        found = register("__mp_main__", "cuda", in_module)
        self.assertEqual(found.untracked_kernels, ((qualname, "CUDA"),))

    @parametrize("helper", ("register_kernel", "impl"))
    def test_a_kernel_registered_outside_an_import_is_untracked(self, helper):
        from torch._precompile import _custom_op_modules

        op, qualname = self._op("overridden")
        names = [f"precompile_{n}_{uuid.uuid4().hex}" for n in ("ops", "utils", "user")]
        modules = {n: types.ModuleType(n) for n in names}
        for m in modules.values():
            m.__spec__ = importlib.machinery.ModuleSpec(m.__name__, None)
            m.__file__ = os.path.join(tempfile.gettempdir(), f"{m.__name__}.py")
            self.enterContext(_replace_module(m.__name__, m))
        ops, utils, user = modules.values()
        callers = op._backend_fn_callers
        op._init_fn.__module__ = callers["CompositeExplicitAutograd"] = ops.__name__
        keys = ("CPU", "CUDA", "XPU", "CompositeExplicitAutograd")
        libs = self.enterContext(mock.patch.object(torch.library, "_keep_alive", []))
        self.addCleanup(lambda: [lib._destroy() for lib in libs])

        def run(module, code, **scope):
            vars(module).update(scope)
            exec(compile(code, module.__file__, "exec"), vars(module))

        # Defined in the op's module and a helper module, but called later.
        enable = f"def enable(device):\n    torch.library.{helper}(q, device, k)"
        for m in (ops, utils):
            run(m, enable, torch=torch, q=qualname, k=torch.neg)
        main = types.ModuleType("__main__")
        main.__file__ = os.path.join(tempfile.gettempdir(), "precompile_main.py")
        # A script calling either at runtime registers nothing a module import does.
        run(main, "enable('cuda')", enable=vars(ops)["enable"])
        found = _custom_op_modules({(qualname, ""): keys})
        self.assertEqual(found.modules, (ops.__name__,))
        self.assertEqual(found.untracked_kernels, ((qualname, "CUDA"),))
        # A module whose body calls the helper is the one whose import registers.
        run(user, "enable('xpu')", enable=vars(utils)["enable"])
        found = _custom_op_modules({(qualname, ""): keys})
        self.assertEqual(found.modules, (ops.__name__, user.__name__))
        self.assertEqual(found.untracked_kernels, ((qualname, "CUDA"),))

    @parametrize("replace", ("scoped_library", "thread"))
    def test_a_replaced_register_kernel_kernel_is_not_its_callers(self, replace):
        from torch._library.custom_ops import OPDEFS
        from torch._precompile import _custom_op_modules

        ns = f"precompile_recording_{uuid.uuid4().hex}"
        module = types.ModuleType(f"precompile_ops_{uuid.uuid4().hex}")
        module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
        self.enterContext(_replace_module(module.__name__, module))
        source = (
            f"@torch.library.custom_op('{ns}::f', mutates_args=(), device_types='cpu')\n"
            "def f(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n"
        )
        module.torch = torch
        exec(source, vars(module))
        op = module.f
        self.addCleanup(op._lib._destroy)
        self.addCleanup(OPDEFS.pop, op._qualname, None)
        self.assertEqual(op._backend_fn_callers, {"CPU": module.__name__})
        keys = {(op._qualname, ""): ("CPU",)}
        self.assertEqual(_custom_op_modules(keys).unrecorded_kernels, ())
        libs = self.enterContext(mock.patch.object(torch.library, "_keep_alive", []))
        self.addCleanup(lambda: [lib._destroy() for lib in libs])
        if replace == "scoped_library":
            lib = self.enterContext(torch.library._scoped_library(ns, "FRAGMENT"))
            lib.impl("f", torch.neg, "CPU")
            untracked = ()
        else:
            # A thread runs no module body, so its caller is unknown.
            args = (op._qualname, "cpu", torch.neg)
            thread = threading.Thread(target=torch.library.impl, args=args)
            thread.start()
            thread.join()
            untracked = ((op._qualname, "CPU"),)
        found = _custom_op_modules(keys)
        self.assertEqual(found.modules, (module.__name__,))
        self.assertEqual(found.unrecorded_kernels, ((op._qualname, ""),))
        self.assertEqual(found.untracked_kernels, untracked)

    def test_register_kernel_on_a_torch_custom_op_imports_the_calling_module(self):
        from torch._functorch._aot_autograd.codegen import PySourceBuilder
        from torch._precompile import _custom_op_modules, _write_custom_op_imports

        op, qualname = self._op("torch_owned")
        # As a custom_op a torch module defines.
        callers = op._backend_fn_callers
        op._init_fn.__module__ = callers["CompositeExplicitAutograd"] = (
            "torch._precompile"
        )
        user = types.ModuleType(f"precompile_user_{uuid.uuid4().hex}")
        user.__spec__ = importlib.machinery.ModuleSpec(user.__name__, None)
        self.enterContext(_replace_module(user.__name__, user))
        code = "torch.library.register_kernel(qualname, 'cpu', torch.neg)"
        exec(code, {"__name__": user.__name__, "torch": torch}, {"qualname": qualname})
        keys = {(qualname, ""): ("CPU",)}
        modules = _custom_op_modules(keys).modules
        self.assertEqual(set(modules), {"torch._precompile", user.__name__})
        buf = PySourceBuilder()
        _write_custom_op_imports(buf, modules, tuple(keys), keys, call=False)
        namespace = {}
        exec(buf.getvalue(), namespace)
        overrides = {qualname: {"CPU": user.__name__}}
        self.assertEqual(namespace["CUSTOM_OP_OVERRIDE_MODULES"], overrides)
        # The load check accepts the kernel that call registered.
        namespace["_import_custom_op_modules"]()

    def test_torch_library_define_records_the_module_whose_body_calls_it(self):
        from torch._precompile import _custom_op_modules

        ns = f"precompile_define_{uuid.uuid4().hex}"
        module = types.ModuleType(f"precompile_defining_{uuid.uuid4().hex}")
        module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
        self.enterContext(_replace_module(module.__name__, module))
        libs = self.enterContext(mock.patch.object(torch.library, "_keep_alive", []))
        self.addCleanup(lambda: [lib._destroy() for lib in libs])
        for caller, name in ((module.__name__, "op"), ("__main__", "main_op")):
            code = f"torch.library.define('{ns}::{name}', '(Tensor x) -> Tensor')"
            exec(code, {"__name__": caller, "torch": torch})
        found = _custom_op_modules({(f"{ns}::op", ""): (), (f"{ns}::main_op", ""): ()})
        self.assertEqual(found.modules, (module.__name__,))
        self.assertEqual(found.unrecorded, ((f"{ns}::main_op", ""),))

    def test_an_overloaded_custom_op_records_its_module_and_kernel_callers(self):
        from torch._library.custom_ops import OPDEFS
        from torch._precompile import _custom_op_modules, _warn_unregistered_ops

        ns = f"precompile_recording_{uuid.uuid4().hex}"

        @torch.library.custom_op(f"{ns}::f.ovl", mutates_args=())
        def op(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        self.addCleanup(op._lib._destroy)
        self.addCleanup(OPDEFS.pop, op._qualname, None)
        module = types.ModuleType(f"precompile_registering_{uuid.uuid4().hex}")
        module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
        self.enterContext(_replace_module(module.__name__, module))
        callers = op._backend_fn_callers
        op._init_fn.__module__ = callers["CompositeExplicitAutograd"] = module.__name__
        code = "torch.library.register_kernel(qualname, 'cpu', torch.neg)"
        exec(code, {"__name__": "__main__", "torch": torch}, {"qualname": op._qualname})
        found = _custom_op_modules({(f"{ns}::f", "ovl"): ("CPU",)})
        self.assertEqual(
            (found.modules, found.unrecorded, found.untracked_kernels),
            ((module.__name__,), (), ((f"{ns}::f.ovl", "CPU"),)),
        )
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            _warn_unregistered_ops(found)
        self.assertIn(f"{ns}::f.ovl (CPU)", logs.output[0])

    def test_custom_op_modules_reports_the_ops_no_module_registers(self):
        from torch._native import registry as native_registry
        from torch._precompile import _custom_op_modules, _warn_unregistered_ops

        op, qualname = self._op("in_main")
        op._init_fn.__module__ = "__main__"
        recorded, _ = self._op("recorded")
        module = types.ModuleType(f"precompile_registering_{uuid.uuid4().hex}")
        module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
        self.enterContext(_replace_module(module.__name__, module))
        recorded._init_fn.__module__ = module.__name__
        ns = f"precompile_library_{uuid.uuid4().hex}"
        lib = self.enterContext(torch.library._scoped_library(ns, "DEF"))
        lib.define("f(Tensor x) -> Tensor")
        torch._custom_ops.custom_op(f"{ns}::legacy_op")(legacy_op)
        registry = torch._custom_op.impl.global_registry
        self.addCleanup(registry[f"{ns}::legacy_op"]._destroy)
        names = [(qualname, ""), (f"{ns}::f", ""), (f"{ns}::legacy_op", "")]
        names.append((recorded._qualname, ""))
        importlib.import_module("torch.export.custom_ops")
        # A register_op_override op, which only that call defines.
        native = f"precompile_{uuid.uuid4().hex}"
        # Scope the op's definition and its register_fake library to this test.
        nlib = self.enterContext(torch.library._scoped_library("_native", "FRAGMENT"))
        self.enterContext(mock.patch.dict(native_registry._def_libs, {"_native": nlib}))
        self.addCleanup(native_registry._defined_native_ops.discard, native)
        fakes = self.enterContext(mock.patch.object(torch.library, "_keep_alive", []))
        self.addCleanup(lambda: [fake._destroy() for fake in fakes])
        native_registry._define_native_op_once(native, "aten", "neg")
        names.append((f"_native::{native}", ""))

        # Torch's own ops, registered from C++ and from Python inside torch.
        names += [("aten::add", "Tensor"), ("export::access_subclass_inner_tensor", "")]
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            found = _custom_op_modules(dict.fromkeys(names, ("CPU",)))
            _warn_unregistered_ops(found)
        self.assertEqual(
            set(found.modules), {module.__name__, "torch.export.custom_ops"}
        )
        self.assertEqual(
            {op_name for op_name, _ in found.unrecorded},
            {qualname, f"{ns}::f", f"{ns}::legacy_op"},
        )
        torch_ops, message = logs.output
        self.assertIn(f"_native::{native}", torch_ops)
        self.assertIn("register_op_override", torch_ops)
        self.assertNotIn(f"_native::{native}", message)
        self.assertIn(qualname, message)
        self.assertIn(f"{ns}::f", message)
        self.assertIn(f"{ns}::legacy_op", message)
        self.assertNotIn(recorded._qualname, message)
        self.assertNotIn("aten::add", message)
        self.assertNotIn("export::", message)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_an_op_a_torch_submodule_registers_records_that_module(self):
        from torch._precompile import _custom_op_modules, _CustomOpModules

        module = "torch.distributed._ops.device_mesh"
        importlib.import_module(module)
        ops = [
            ("device_mesh::_runtime_compute_coordinate_on_dim", ""),
            ("device_mesh::_get_submesh", ""),
        ]
        found = _custom_op_modules(dict.fromkeys(ops, ("CPU",)))
        self.assertEqual(found, _CustomOpModules((module,), (), ()))

    def test_an_op_torch_defines_at_cuda_init_is_reported_with_its_setup(self):
        from torch._precompile import _custom_op_modules, _warn_unregistered_ops

        # torch/cuda/__init__.py defines torch's triton ops this way at CUDA init.
        key = f"precompile_{uuid.uuid4().hex}"
        self.enterContext(mock.patch.dict(torch._TritonLibrary.ops_table))
        lib = self.enterContext(torch.library._scoped_library("triton", "FRAGMENT"))
        self.enterContext(mock.patch.object(torch._TritonLibrary, "lib", lib))
        torch._TritonLibrary.registerOp(
            key, f"{key}(Tensor x) -> Tensor", torch.clone, "CPU"
        )
        name = f"triton::{key}"
        found = _custom_op_modules({(name, ""): ("CPU",)})
        self.assertEqual((found.modules, found.unrecorded), ((), ()))
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            _warn_unregistered_ops(found)
        (message,) = logs.output
        self.assertIn(name, message)
        self.assertIn("torch.cuda.init()", message)
        self.assertNotIn("set_python_module", message)

    def test_a_user_op_in_a_lazy_torch_namespace_records_its_module(self):
        from torch._library.custom_ops import OPDEFS
        from torch._precompile import _custom_op_modules, _CustomOpModules

        name = f"triton::precompile_{uuid.uuid4().hex}"

        @torch.library.custom_op(name, mutates_args=())
        def op(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        self.addCleanup(op._lib._destroy)
        self.addCleanup(OPDEFS.pop, name, None)
        module = types.ModuleType(f"precompile_registering_{uuid.uuid4().hex}")
        module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
        self.enterContext(_replace_module(module.__name__, module))
        op._init_fn.__module__ = module.__name__
        found = _custom_op_modules({(name, ""): ("CPU",)})
        self.assertEqual(found, _CustomOpModules((module.__name__,), (), ()))

    def test_a_user_op_in_a_torch_helper_namespace_is_unrecorded(self):
        from torch._precompile import _custom_op_modules, _CustomOpModules

        name = f"precompile_{uuid.uuid4().hex}"
        lib = self.enterContext(torch.library._scoped_library("onnx", "FRAGMENT"))
        lib.define(f"{name}(Tensor x) -> Tensor")
        op = (f"onnx::{name}", "")
        found = _custom_op_modules({op: ("CPU",)})
        self.assertEqual(found, _CustomOpModules((), (op,), ()))

    def test_the_lazy_op_setups_name_existing_functions(self):
        from torch._precompile import _TORCH_LAZY_OP_NAMESPACES, _TORCH_LAZY_OPS

        setups = [*_TORCH_LAZY_OP_NAMESPACES.values(), *_TORCH_LAZY_OPS.values()]
        names = {n for s in setups for n in re.findall(r"(torch(?:\.\w+)+)\(\)", s)}
        self.assertIn(
            "torch._inductor.runtime.debug_utils.register_check_mem_op", names
        )
        for name in names:
            module, attr = name.rsplit(".", 1)
            self.assertTrue(
                callable(getattr(importlib.import_module(module), attr)), name
            )

    def test_an_op_a_torch_function_defines_is_reported_with_its_setup(self):
        from torch._precompile import _custom_op_modules, _warn_unregistered_ops

        ops = [
            ("semi_structured::cusparselt_mm", ""),
            ("semi_structured::cutlass_mm", ""),
        ]
        found = _custom_op_modules(dict.fromkeys(ops, ("CPU",)))
        self.assertEqual((found.modules, found.unrecorded), ((), ()))
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            _warn_unregistered_ops(found)
        cusparselt, cutlass = logs.output
        self.assertIn("semi_structured::cusparselt_mm,", cusparselt)
        self.assertIn(
            "inside torch.sparse.semi_structured._ensure_cusparselt_mm", cusparselt
        )
        self.assertNotIn("cutlass", cusparselt)
        self.assertIn("semi_structured::cutlass_mm,", cutlass)
        self.assertIn("inside torch.sparse.semi_structured._ensure_cutlass_mm", cutlass)
        self.assertNotIn("cusparselt", cutlass)

    def test_a_prim_a_lazy_module_defines_is_imported_and_checked(self):
        from torch._functorch._aot_autograd.codegen import PySourceBuilder
        from torch._precompile import (
            _custom_op_modules,
            _custom_ops,
            _write_custom_op_imports,
        )

        importlib.import_module("torch._dynamo.tensor_version_op")
        names = {("prims::_unsafe_set_version_counter", ""), ("aten::add", "Tensor")}
        ops = _custom_ops(names)
        modules = _custom_op_modules(dict.fromkeys(names, ("CPU",))).modules
        self.assertEqual(modules, ("torch._dynamo.tensor_version_op",))
        self.assertEqual(ops, (("prims::_unsafe_set_version_counter", ""),))
        buf = PySourceBuilder()
        _write_custom_op_imports(buf, modules, ops, dict.fromkeys(ops, ("CPU",)))
        self.assertIn("torch._dynamo.tensor_version_op", buf.getvalue())
        self.assertIn("prims::_unsafe_set_version_counter", buf.getvalue())

    def test_a_prim_records_the_module_defining_it(self):
        from torch._precompile import _custom_op_modules, _CustomOpModules

        importlib.import_module("torch._inductor.inductor_prims")
        importlib.import_module("torch._dynamo.tensor_version_op")
        expected = {
            "add": "torch._prims",
            "inductor_random": "torch._inductor.inductor_prims",
            "_tensor_version": "torch._dynamo.tensor_version_op",
            "_unsafe_set_version_counter": "torch._dynamo.tensor_version_op",
        }
        for name, module in expected.items():
            found = _custom_op_modules({(f"prims::{name}", ""): ("CPU",)})
            self.assertEqual(found, _CustomOpModules((module,), (), ()))

    def test_a_prim_another_module_defines_records_that_module(self):
        from torch._library.custom_ops import OPDEFS
        from torch._precompile import _custom_op_modules

        name = f"precompile_{uuid.uuid4().hex}"
        source = textwrap.dedent(
            f"""
            import torch
            from torch._prims import _make_prim, RETURN_TYPE

            lib = torch.library.Library("prims", "FRAGMENT")
            lib.define("{name}_fragment(Tensor x) -> Tensor")
            lib.impl("{name}_fragment", torch.clone, "CompositeExplicitAutograd")
            made = _make_prim(
                schema="{name}_made(Tensor a) -> Tensor",
                return_type=RETURN_TYPE.NEW,
                meta=torch.empty_like,
                impl_aten=torch.clone,
                doc="",
            )
            """
        )
        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = os.path.join(directory, f"{name}.py")
        with open(path, "w") as f:
            f.write(source)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name)
        spec.loader.exec_module(module)
        self.addCleanup(module.lib._destroy)
        # _make_prim defines a functional prim as a custom_op with its own Library.
        made = f"prims::{name}_made"
        self.addCleanup(OPDEFS.pop, made)
        self.addCleanup(OPDEFS[made]._lib._destroy)
        found = _custom_op_modules({(f"prims::{name}_fragment", ""): ("CPU",)})
        self.assertEqual((found.modules, found.unrecorded), ((name,), ()))
        # _make_prim registers it from torch._prims, which does not define it.
        found = _custom_op_modules({(made, ""): ("CPU",)})
        self.assertEqual((found.modules, found.unrecorded), ((), ((made, ""),)))

    @unittest.skipIf(IS_WINDOWS or IS_MACOS, "forks")
    def test_no_op_torch_registers_is_reported(self):
        script = textwrap.dedent(
            """
            import functools
            import json
            import torch
            import torch.onnx.ops
            import torch._dynamo.tensor_version_op
            import torch._inductor.inductor_prims
            from torch._precompile import _file_modules, _op_registration
            if torch.distributed.is_available():
                import torch.distributed.fsdp
                import torch.distributed.pipelining
                import torch.distributed.tensor
                import torch.distributed._ops.device_mesh
            reported = set()
            modules = {}
            file_modules = functools.cache(_file_modules)
            for name in torch._C._dispatch_get_all_op_names():
                op_name, _, overload = name.partition(".")
                kind, module = _op_registration(op_name, overload, file_modules)
                if kind == "unrecorded":
                    reported.add(op_name.split("::")[0])
                elif kind == "module":
                    modules.setdefault(module, []).append([op_name, overload])
            print(json.dumps({"reported": sorted(reported), "modules": modules}))
            """
        )
        # Only a source build records C++ schemas under torch/, so they are checked
        # against the list itself. The script first imports the torch modules that
        # register ops on import. Namespaces this build does not register (vulkan,
        # metal, nnapi, ...) are not checked.
        cmd = [sys.executable, "-c", script]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr)
        scan = json.loads(out.stdout)
        # "_test" holds TorchScript's own test ops.
        self.assertEqual(set(scan["reported"]) - {"_test"}, set())

        # Each recorded module must register its ops when imported alone, as on a fresh
        # host. A child forked from a process that imported only torch imports each one.
        check = textwrap.dedent(
            """
            import importlib, json, os, sys
            import torch
            modules = json.load(sys.stdin)
            for module, ops in sorted(modules.items()):
                sys.stdout.flush()
                if os.fork() != 0:
                    assert os.waitstatus_to_exitcode(os.wait()[1]) == 0, module
                    continue
                try:
                    importlib.import_module(module)
                    for op_name, overload in ops:
                        try:
                            torch._C._dispatch_find_schema_or_throw(op_name, overload)
                        except RuntimeError:
                            print(module, op_name, overload)
                except BaseException as e:
                    print(module, repr(e))
                finally:
                    sys.stdout.flush()
                    os._exit(0)
            """
        )
        self.assertGreater(len(scan["modules"]), 1)
        modules = json.dumps(scan["modules"])
        cmd = [sys.executable, "-c", check]
        out = subprocess.run(
            cmd, input=modules, capture_output=True, text=True, timeout=900
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout, "")

    def test_a_bypassed_compiles_graph_break_ops_stay_out_of_a_later_fallback(self):
        from torch._dynamo.precompile_package import _CapturePackage

        bypassed, bypassed_name = self._op("bypassed")
        fallback, fallback_name = self._op("fallback")

        def other(x):
            return x

        package = _CapturePackage(_composite_op_fn)
        with package.code_context(_composite_op_fn.__code__):
            package.add_graph_break_op(bypassed._opoverload)
            package.bypass_current_compile()
        # As a generator frame Dynamo skips without entering code_context.
        package.record_eager_fallback(other.__code__)
        self.assertEqual(package.graph_break_op_names, set())
        with package.code_context(_composite_op_fn.__code__):
            package.add_graph_break_op(fallback._opoverload)
        package.record_eager_fallback(_composite_op_fn.__code__)
        self.assertEqual(package.graph_break_op_names, {(fallback_name, "")})

    def _module(self, source):
        # Writes an importable module with source to a new directory; returns its name.
        directory = self.enterContext(tempfile.TemporaryDirectory())
        name = f"precompile_recording_{uuid.uuid4().hex}"
        with open(os.path.join(directory, name + ".py"), "w") as f:
            f.write(source)
        self.enterContext(mock.patch.object(sys, "path", [directory, *sys.path]))
        self.addCleanup(sys.modules.pop, name, None)
        return name

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def _render_with_ops(self, op_names, mode="standalone", prelude="", then=()):
        # A Dynamo capture of a function in an importable module starting with
        # prelude, imported before the modules then, whose graphs are taken to call
        # op_names. Returns the artifact's CUSTOM_OP_MODULES, the entry's module
        # name and the artifact.
        if mode == "installed":
            # The helper's own frame is unreachable from the entry's.
            prelude += (
                "import torch\ndef helper(y):\n    y = y.sin()\n    torch._dynamo.graph_break()\n"
                "    return y.cos()\ndef fn(x):\n    return helper(x) + 1\n"
            )
        else:
            prelude += "def fn(x):\n    return x.sin() + 1\n"
        name = self._module(prelude)
        fn = importlib.import_module(name).fn
        for module in then:
            importlib.import_module(module)

        def add_ops(package):
            package.graph_break_op_names |= set(op_names)

        python_code = self._capture_fn(fn, add_ops, tracer=DynamoTracer())
        self.assertIn(f'SERVING_MODE = "{mode}"', python_code)
        (line,) = [
            l for l in python_code.splitlines() if l.startswith("CUSTOM_OP_MODULES = ")
        ]
        return line.strip(), name, python_code

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_a_torch_cpp_op_does_not_import_the_frame_modules(self):
        importlib.import_module("torch.distributed._ops.device_mesh")
        ops = [("_c10d_functional::wait_tensor", ""), ("device_mesh::_get_submesh", "")]
        line, _, _ = self._render_with_ops(ops)
        modules = ("torch.distributed._ops.device_mesh",)
        self.assertEqual(line, f"CUSTOM_OP_MODULES = {modules!r}")

    def test_an_unrecorded_op_warns_once_and_imports_the_frame_modules(self):
        op, qualname = self._op("in_main")
        op._init_fn.__module__ = "__main__"
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            line, name, _ = self._render_with_ops([(qualname, "")])
        self.assertEqual(line, f"CUSTOM_OP_MODULES = {(name,)!r}")
        (warning,) = [m for m in logs.output if qualname in m]
        self.assertIn(f"imports {name}, the modules its frames run in", warning)

    def test_each_save_warns_only_about_new_unrecorded_ops(self):
        op, qualname = self._op("in_main")
        op._init_fn.__module__ = "__main__"
        fn = importlib.import_module(self._module("def fn(x):\n    return x + 1\n")).fn
        d = self.enterContext(tempfile.TemporaryDirectory())
        paths = {"artifact_path": f"{d}/a.py", "cache_path": f"{d}/a.cache"}
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            with capture(fn, **paths, backend="eager", tracer=DynamoTracer()) as cap:
                cap(torch.ones(4))
                cap._session._package.graph_break_op_names.add((qualname, ""))
                cap.save()
                cap.save()
        self.assertEqual(len([m for m in logs.output if qualname in m]), 1)

    def test_a_library_defined_op_warns_that_the_frame_modules_are_a_fallback(self):
        from torch.library import _scoped_library

        lib = self.enterContext(_scoped_library("precompile_defined", "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            line, name, _ = self._render_with_ops([("precompile_defined::op", "")])
        self.assertEqual(line, f"CUSTOM_OP_MODULES = {(name,)!r}")
        (warning,) = [m for m in logs.output if "precompile_defined::op" in m]
        self.assertIn(f"imports {name}, the modules its frames run in", warning)
        self.assertIn("as a best-effort fallback", warning)

    def test_a_kernel_registered_from_main_warns_that_the_frame_modules_are_a_fallback(
        self,
    ):
        op, qualname = self._op("overridden")
        module = types.ModuleType(f"precompile_registering_{uuid.uuid4().hex}")
        module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
        # Not mock.patch.dict, which would drop the modules the compile imports.
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__)
        callers = op._backend_fn_callers
        op._init_fn.__module__ = callers["CompositeExplicitAutograd"] = module.__name__
        with self.assertNoLogs("torch._precompile", level="WARNING"):
            line, name, _ = self._render_with_ops([(qualname, "")])
        self.assertEqual(line, f"CUSTOM_OP_MODULES = {(module.__name__, name)!r}")
        register = "torch.library.register_kernel(qualname, 'cpu', torch.neg)"
        exec(register, {"__name__": "__main__", "torch": torch}, {"qualname": qualname})
        # As under python -m, where __main__ has a spec.
        spec = importlib.machinery.ModuleSpec("precompile_train", None)
        self.enterContext(mock.patch.object(sys.modules["__main__"], "__spec__", spec))
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            line, name, _ = self._render_with_ops([(qualname, "")])
        self.assertEqual(line, f"CUSTOM_OP_MODULES = {(module.__name__, name)!r}")
        (warning,) = [m for m in logs.output if qualname in m]
        self.assertIn(f"run the kernels {qualname} (CPU), which no recorded", warning)
        self.assertIn(f"imports {name}, the modules its frames run in", warning)

    def test_an_op_dynamo_graph_breaks_on_is_checked(self):
        from torch.library import _scoped_library

        lib = self.enterContext(_scoped_library("precompile_no_fake", "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        lib.impl("op", lambda x: x.clone(), "CPU")
        lib.define("composite(Tensor x) -> Tensor")
        lib.impl("composite", _composite_impl, "CompositeImplicitAutograd")
        lib.define("bypassed(Tensor x) -> Tensor")
        with tempfile.TemporaryDirectory() as directory:
            artifact = os.path.join(directory, "artifact.py")
            with capture(
                _composite_op_fn,
                artifact_path=artifact,
                cache_path=os.path.join(directory, "artifact.cache"),
                tracer=DynamoTracer(),
                backend="eager",
            ) as cap:
                cap(torch.ones(4))
                # A compile that graph-broke on an op and was then bypassed.
                package = cap._session._package
                with package.code_context(_composite_op_fn.__code__):
                    package.add_graph_break_op(
                        torch.ops.precompile_no_fake.bypassed.default
                    )
                    package.bypass_current_compile()
                # A recompile that records a guarded code must not keep its ops.
                cap(torch.ones(4, 4))
            with open(artifact) as f:
                python_code = f.read()
        expected = (
            ("precompile_no_fake::composite", ""),
            ("precompile_no_fake::op", ""),
        )
        self.assertIn(f"CUSTOM_OPS = {expected!r}", python_code)

    def test_an_op_in_a_frame_dynamo_falls_back_on_is_checked(self):
        from torch.library import _scoped_library

        lib = self.enterContext(_scoped_library("precompile_no_fake", "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        lib.impl("op", torch.Tensor.clone, "CPU")
        python_code = self._capture_fn(_eager_fallback_op_fn, tracer=DynamoTracer())
        expected = (("precompile_no_fake::op", ""),)
        self.assertIn(f"CUSTOM_OPS = {expected!r}", python_code)

    def test_an_op_whose_fake_failure_the_trace_handles_is_not_checked(self):
        from torch.library import _scoped_library

        def fake(x):
            raise RuntimeError("precompile: no fake result for this input")

        lib = self.enterContext(_scoped_library("precompile_fake_raises", "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        lib.impl("op", torch.Tensor.clone, "CPU")
        torch.library.register_fake("precompile_fake_raises::op", fake, lib=lib)
        python_code = self._capture_fn(
            _caught_fake_failure_fn,
            lambda package: self.assertEqual(package.graph_break_op_names, set()),
            tracer=DynamoTracer(),
        )
        self.assertNotIn("CUSTOM_OPS = ", python_code)

    @parametrize("error", ["type_error", "unsupported_fake"])
    def test_an_op_whose_fake_impl_raises_is_checked(self, error):
        from torch._subclasses.fake_tensor import UnsupportedFakeTensorException
        from torch.library import _scoped_library

        # Dynamo graph-breaks on both, as fake tensors cannot run the op.
        raised = {
            "type_error": TypeError("op() got an unexpected keyword argument 'y'"),
            "unsupported_fake": UnsupportedFakeTensorException("unsupported input"),
        }[error]

        def fake(x):
            raise raised

        ns = f"precompile_fake_{error}"
        lib = self.enterContext(_scoped_library(ns, "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        lib.impl("op", torch.Tensor.clone, "CPU")
        torch.library.register_fake(f"{ns}::op", fake, lib=lib)
        python_code = self._capture_module(
            f"import torch\ndef fn(x):\n    return torch.ops.{ns}.op.default(x) + 1\n",
            tracer=DynamoTracer(),
        )
        self.assertIn(f"CUSTOM_OPS = {((f'{ns}::op', ''),)!r}", python_code)

    def _capture_fn(self, fn, then=None, **kwargs):
        # Captures fn, then calls then(session package) inside the capture; returns
        # the artifact's text.
        directory = self.enterContext(tempfile.TemporaryDirectory())
        artifact = os.path.join(directory, "artifact.py")
        with capture(
            fn,
            artifact_path=artifact,
            cache_path=os.path.join(directory, "artifact.cache"),
            backend="eager",
            **kwargs,
        ) as cap:
            cap(torch.ones(4))
            if then is not None:
                then(cap._session._package)
        with open(artifact) as f:
            return f.read()

    def _capture_module(self, source, **kwargs):
        # Captures fn of a temp module with source.
        return self._capture_fn(
            importlib.import_module(self._module(source)).fn, **kwargs
        )

    def test_an_op_whose_fake_impl_the_trace_registers_is_checked(self):
        ns = f"precompile_pending_fake_{uuid.uuid4().hex}"
        # register_fake runs inside the trace, so Dynamo graph-breaks on the op.
        python_code = self._capture_module(
            f"import torch\n@torch.library.custom_op({ns + '::op'!r}, mutates_args=())\n"
            "def op(x: torch.Tensor) -> torch.Tensor:\n    return x.clone()\n"
            "def fake(x):\n    return x.clone()\n"
            "def fn(x):\n    op.register_fake(fake)\n    return op(x + 1)\n",
            tracer=DynamoTracer(),
        )
        self.assertIn(f"CUSTOM_OPS = {((f'{ns}::op', ''),)!r}", python_code)

    def test_an_op_passed_to_a_skipped_call_is_checked(self):
        (_, name), (_, nested) = self._op("passed"), self._op("nested")
        # The global ops are still lazy when the call they are passed to breaks.
        source = (
            f"import torch\nop = torch.ops.{name.replace('::', '.')}.default\n"
            f"nested = torch.ops.{nested.replace('::', '.')}.default\n"
            "call = torch._dynamo.disable(lambda o, x, _: o(x))\n"
            "def fn(x):\n    return call(op, x.sin(), (torch.ops.aten.add, nested)) + 1\n"
        )
        python_code = self._capture_module(source, tracer=DynamoTracer())
        ops = tuple(sorted([(name, ""), (nested, "")]))
        self.assertIn(f"CUSTOM_OPS = {ops!r}", python_code)
        # A failing device walk still records the ops, checked on the frames' devices.
        devices = mock.patch.object(
            torch._dynamo.symbolic_convert,
            "_tensor_device_types",
            side_effect=RecursionError,
        )
        with devices as raising:
            python_code = self._capture_module(source, tracer=DynamoTracer())
        self.assertTrue(raising.called)
        self.assertIn(f"CUSTOM_OPS = {ops!r}", python_code)

    @skipIfCrossRef
    @torch._dynamo.config.patch(install_free_tensors=True)
    def test_a_bypassed_compiles_graph_break_op_is_not_checked(self):
        from torch.library import _scoped_library

        lib = self.enterContext(_scoped_library("precompile_bypassed", "DEF"))
        for op in ("dropped", "kept"):
            lib.define(f"{op}(Tensor x) -> Tensor")
            lib.impl(op, torch.Tensor.clone, "CPU")
        # apply() graph-breaks on dropped, and the graph before the break holds
        # LIN's parameter as an attribute, so output_graph bypasses the compile.
        from torch._dynamo.precompile_package import _CapturePackage as P

        add = P.add_graph_break_op
        spy = mock.patch.object(P, "add_graph_break_op", autospec=True, side_effect=add)
        spy = self.enterContext(spy)
        python_code = self._capture_module(
            "import torch\nclass Scale(torch.nn.Module):\n    def __init__(self):\n"
            "        super().__init__()\n        self.w = torch.nn.Parameter(torch.ones(4))\n"
            "    def forward(self, x):\n        return x * self.w\nLIN = Scale()\n"
            "def apply(x):\n    return torch.ops.precompile_bypassed.dropped.default(LIN(x))\n"
            "@torch._dynamo.disable(recursive=False)\ndef scale(x):\n    return apply(x)\n"
            "def fn(x):\n    return torch.ops.precompile_bypassed.kept.default(scale(x.sin()))\n",
            tracer=DynamoTracer(require_complete=False),
        )
        dropped = torch.ops.precompile_bypassed.dropped.default
        self.assertIn(dropped, [c.args[1] for c in spy.call_args_list])
        expected = (("precompile_bypassed::kept", ""),)
        self.assertIn(f"CUSTOM_OPS = {expected!r}", python_code)

    @parametrize("key", ["CPU", "CompositeExplicitAutograd"])
    def test_an_op_only_a_fake_impl_calls_is_not_checked(self, key):
        from torch._precompile import _parse_artifact_metadata
        from torch.library import _scoped_library

        # The helper lives in a module the server need not import: the op's own
        # kernel runs eagerly, and only its fake impl calls the helper.
        helper_ns = f"precompile_fake_only_{uuid.uuid4().hex}"
        name = self._module(
            f"import torch\nlib = torch.library.Library({helper_ns!r}, 'DEF')\n"
            "lib.define('helper(Tensor x) -> Tensor')\n"
            "lib.impl('helper', lambda x: x * 2, 'CPU')\n"
        )
        self.addCleanup(lambda: sys.modules[name].lib._destroy())
        helper = getattr(torch.ops, importlib.import_module(name).lib.ns).helper
        lib = self.enterContext(_scoped_library("precompile_fake_helper", "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        lib.impl("op", torch.Tensor.clone, key)
        torch.library.register_fake("precompile_fake_helper::op", helper, lib=lib)
        entry = self._module(
            "import torch\ndef fn(x):\n"
            "    return torch.ops.precompile_fake_helper.op.default(x) + 1\n"
        )
        fn = importlib.import_module(entry).fn
        python_code = self._capture_fn(fn, tracer=DynamoTracer())
        self.assertIn("CUSTOM_OPS = (('precompile_fake_helper::op', ''),)", python_code)
        modules = _parse_artifact_metadata(python_code)["CUSTOM_OP_MODULES"]
        self.assertIn(entry, modules)
        self.assertNotIn(name, modules)

    @parametrize("mode", ["standalone", "installed"])
    def test_a_served_module_that_fails_to_import_fails_the_load(self, mode):
        from torch.library import _scoped_library

        lib = self.enterContext(_scoped_library("precompile_served_fallback", "DEF"))
        lib.define("op(Tensor x) -> Tensor")
        line, name, python_code = self._render_with_ops([(f"{lib.ns}::op", "")], mode)
        self.assertEqual(line, f"CUSTOM_OP_MODULES = {(name,)!r}")
        path = sys.modules.pop(name).__file__
        hits = types.ModuleType(f"precompile_hits_{uuid.uuid4().hex}")
        hits.count = 0
        sys.modules[hits.__name__] = hits
        self.addCleanup(sys.modules.pop, hits.__name__)
        with open(path, "w") as f:
            f.write(
                f"import {hits.__name__} as h\nh.count += 1\nraise ImportError('boom')\n"
            )
        importlib.invalidate_caches()
        # Failed through the driver's import: not warned about as a custom op
        # module's (its op is registered) and then imported again.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with self.assertRaisesRegex(PrecompileError, f"{name}.*not importable"):
                exec(python_code, {"__name__": "artifact"})
        self.assertEqual(hits.count, 1)

    @parametrize("mode", ["standalone", "installed"])
    def test_a_served_module_overriding_a_kernel_registers_it_last(self, mode):
        ns = f"precompile_override_{uuid.uuid4().hex}"
        ops = self._module(
            f"import torch\nlib = torch.library.Library({ns!r}, 'DEF')\n"
            "lib.define('op(Tensor x) -> Tensor')\n"
            "lib.impl('op', lambda x: x * 2, 'CPU')\n"
        )
        importlib.import_module(ops)
        # The served module overrides the kernel without importing ops.
        prelude = (
            f"import torch\nlib = torch.library.Library({ns!r}, 'IMPL')\n"
            "lib.impl('op', lambda x: x * 3, 'CPU')\n"
        )
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("ignore", message="Warning only once for all operators")
        line, name, python_code = self._render_with_ops(
            [(f"{ns}::op", "")], mode, prelude
        )
        self.assertEqual(line, f"CUSTOM_OP_MODULES = {(ops, name)!r}")
        # As a fresh server, which registers neither.
        for module in (name, ops):
            sys.modules.pop(module).lib._destroy()
        exec(python_code, {"__name__": "artifact"})
        for module in (name, ops):
            self.addCleanup(sys.modules[module].lib._destroy)
        self.assertEqual(getattr(torch.ops, ns).op(torch.ones(1)), torch.ones(1) * 3)

    def test_a_served_module_registering_a_kernel_through_a_torch_helper_is_imported(
        self,
    ):
        ns = f"precompile_helper_kernel_{uuid.uuid4().hex}"
        ops = self._module(
            f"import torch\nlib = torch.library.Library({ns!r}, 'DEF')\n"
            "lib.define('op(Tensor x) -> Tensor')\n"
            "lib.impl('op', lambda x: x * 2, 'CUDA')\n"
        )
        importlib.import_module(ops)
        # The CPU kernel is registered through a Library torch's helper made, so
        # no module is recorded for it.
        prelude = (
            f"import torch\nimport {ops}\n"
            "from torch.library import _scoped_library\n"
            f"scope = _scoped_library({ns!r}, 'IMPL')\nlib = scope.__enter__()\n"
            f"torch.library.register_kernel('{ns}::op', 'cpu', lambda x: x * 3, lib=lib)\n"
        )
        line, name, python_code = self._render_with_ops(
            [(f"{ns}::op", "")], prelude=prelude
        )
        self.assertEqual(line, f"CUSTOM_OP_MODULES = {(ops, name)!r}")
        self.assertIn(f"CUSTOM_OP_KERNELS = {{'{ns}::op': ('CPU',)}}", python_code)
        for module in (name, ops):
            sys.modules.pop(module).lib._destroy()
        exec(python_code, {"__name__": "artifact"})
        for module in (name, ops):
            self.addCleanup(sys.modules[module].lib._destroy)
        self.assertEqual(getattr(torch.ops, ns).op(torch.ones(1)), torch.ones(1) * 3)

    @parametrize("mapped", [False, True])
    def test_a_kernel_overriding_a_served_modules_registers_it_last(self, mapped):
        ns = f"precompile_served_override_{uuid.uuid4().hex}"
        override = self._module(
            f"import torch\nlib = torch.library.Library({ns!r}, 'IMPL')\n"
            "lib.impl('op', lambda x: x * 3, 'CPU')\n"
        )
        define = "defs.define('op(Tensor x) -> Tensor')\n"
        defs = self._module(
            f"import torch\ndefs = torch.library.Library({ns!r}, 'DEF')\n{define}"
        )
        # The served module registers its own kernel, which a module imported after
        # it overrides, for an op defs defines or it defines with no known module.
        prelude = "import torch\n" + (
            f"from {defs} import defs\n"
            if mapped
            else "from torch.library import _scoped_library\n"
            f"scope = _scoped_library({ns!r}, 'DEF')\ndefs = scope.__enter__()\n{define}"
        )
        prelude += f"lib = torch.library.Library({ns!r}, 'IMPL')\nlib.impl('op', lambda x: x * 2, 'CPU')\n"
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("ignore", message="Warning only once for all operators")
        line, name, python_code = self._render_with_ops(
            [(f"{ns}::op", "")], prelude=prelude, then=(override,)
        )
        modules = (defs, name, override) if mapped else (name, override)
        self.assertEqual(line, f"CUSTOM_OP_MODULES = {modules!r}")
        sys.modules.pop(override).lib._destroy()
        served = sys.modules.pop(name)
        served.lib._destroy()
        served.defs._destroy()
        sys.modules.pop(defs, None)
        exec(python_code, {"__name__": "artifact"})
        self.addCleanup(sys.modules[name].defs._destroy)
        self.addCleanup(sys.modules[name].lib._destroy)
        self.addCleanup(sys.modules[override].lib._destroy)
        self.assertEqual(getattr(torch.ops, ns).op(torch.ones(1)), torch.ones(1) * 3)

    def test_an_artifact_imports_the_modules_of_only_the_backends_it_serves(self):
        served, served_name = self._op("served")
        unserved, unserved_name = self._op("unserved")
        for op in (served, unserved):
            module = types.ModuleType(f"precompile_registering_{uuid.uuid4().hex}")
            module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
            op._init_fn.__module__ = module.__name__
            # Not mock.patch.dict, which would also unload the modules capture imports.
            sys.modules[module.__name__] = module
            self.addCleanup(sys.modules.pop, module.__name__)

        def add_ops(package):
            (served_ops,) = package.op_names.values()
            served_ops.add((served_name, ""))
            # As a compile bypass_current_compile drops: recorded, never served.
            package.op_names["__compiled_fn_unserved"] = {(unserved_name, "")}

        python_code = self._capture_fn(
            _no_compilation_single_graph, add_ops, tracer=DynamoTracer()
        )
        (line,) = [
            l for l in python_code.splitlines() if l.startswith("CUSTOM_OP_MODULES = ")
        ]
        # The op's kernel has no known module, so the entry's is imported too.
        modules = ast.literal_eval(line.removeprefix("CUSTOM_OP_MODULES = "))
        self.assertIn(served._init_fn.__module__, modules)
        self.assertNotIn(unserved._init_fn.__module__, modules)

    @parametrize("mode", ["standalone", "installed"])
    def test_a_version_mismatch_refuses_before_the_custom_op_imports(self, mode):
        from torch.library import _scoped_library

        ns = f"precompile_unregistered_{uuid.uuid4().hex}"
        # Registered only during the capture, so the artifact's op check fails.
        with _scoped_library(ns, "DEF") as lib:
            lib.define("op(Tensor x) -> Tensor")
            _, name, python_code = self._render_with_ops([(f"{ns}::op", "")], mode)
        root = os.path.dirname(sys.modules[name].__file__)
        (served,) = [
            l for l in python_code.splitlines() if l.startswith("SERVED_MODULES = ")
        ]
        package = f"precompile_raising_package_{uuid.uuid4().hex}"
        os.mkdir(os.path.join(root, package))
        with open(os.path.join(root, package, "__init__.py"), "w") as f:
            f.write("raise ValueError('half initialized')\n")
        importlib.invalidate_caches()
        # A frame module that does not import, or a standalone artifact's defined in
        # __main__, even a frame other than the entry's, is refused before the op
        # check too, without blaming the torch build for the module's own error.
        main = "__main__ module" if mode == "standalone" else "not registered here"
        for modules, error in (
            (
                (f"{package}.mod",),
                rf"'{package}.mod'.*not importable.*initialized\)\.$",
            ),
            (("unittest",), "not registered here"),
            (("__main__",), main),
            (("__main__", "unittest"), main),
            (("precompile_missing",), "'precompile_missing'.*not importable"),
        ):
            code = python_code.replace(served, f"SERVED_MODULES = {modules!r}")
            with self.assertRaisesRegex(PrecompileError, error):
                exec(code, {"__name__": "artifact"})
        if mode == "installed":
            # A __main__ entry is refused before section 0 checks the ops.
            entry = f"ENTRY_MODULE = {name!r}"
            self.assertIn(entry, python_code)
            code = python_code.replace(entry, "ENTRY_MODULE = '__main__'")
            with self.assertRaisesRegex(PrecompileError, "__main__ module"):
                exec(code, {"__name__": "artifact"})
        version = f"TORCH_VERSION = {torch.__version__!r}"
        self.assertIn(version, python_code)
        python_code = python_code.replace(version, "TORCH_VERSION = '0.0'")
        with self.assertRaisesRegex(PrecompileError, "produced by torch 0.0"):
            exec(python_code, {"__name__": "artifact"})


if __name__ == "__main__":
    run_tests()
