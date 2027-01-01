"""
What ``CompilePackage.install()`` puts in place so that ``uninstall()`` can take
exactly that back out: the globals it binds in each module and the frame
execution strategies it holds on code objects. See ``_Installation``.
"""

from __future__ import annotations

import importlib
import logging
import sys
import types
from typing import Any, TYPE_CHECKING

import torch
from torch.utils.weak import WeakIdKeyDictionary

from .utils import CleanupHook, dynamo_timed


if TYPE_CHECKING:
    from torch._guards import Source

    from .package import _BackendId, _FunctionId


logger = logging.getLogger(__name__)


# The skips installed packages hold on each code object, one per package, True
# for a skip of everything the code calls. A strategy is process-global, so a
# code keeps the widest skip still held and goes back to the default only when
# the last holder uninstalls. A strategy set before install() (e.g. by
# torch._dynamo.skip) is not restored: there is no getter for it.
_SKIP_HOLDS: WeakIdKeyDictionary = WeakIdKeyDictionary()


def _update_skip_hold(code: types.CodeType, recursive: bool, hold: bool) -> None:
    from torch._C._dynamo.eval_frame import set_code_exec_strategy

    from .types import FrameAction, FrameExecStrategy

    holds = _SKIP_HOLDS.setdefault(code, [])
    if hold:
        holds.append(recursive)
    else:
        holds.remove(recursive)
    if not holds:
        del _SKIP_HOLDS[code]
        strategy = FrameExecStrategy(FrameAction.DEFAULT, FrameAction.DEFAULT)
    else:
        callees = FrameAction.SKIP if any(holds) else FrameAction.DEFAULT
        strategy = FrameExecStrategy(FrameAction.SKIP, callees)
    set_code_exec_strategy(code, strategy)


class _Installation:
    """
    What CompilePackage.install() put in place, so uninstall() takes exactly
    that back out: the globals it bound in each module and the skips it holds
    in _SKIP_HOLDS.
    """

    def __init__(self) -> None:
        self.globals: dict[types.ModuleType, list[str]] = {}
        # (code, whether its callees are skipped too)
        self.skipped_codes: list[tuple[types.CodeType, bool]] = []

    def bind(
        self,
        module: types.ModuleType,
        name: str,
        value: object,
        *,
        record_only_if_new: bool = False,
    ) -> None:
        # A pre-reset compile in this process may still own `name` via a
        # CleanupHook that hasn't fired yet. We're taking over the binding now,
        # so that hook must not delete it once its code object is collected.
        owned = CleanupHook.disown(module.__dict__, name)
        record = owned or not (record_only_if_new and name in module.__dict__)
        module.__dict__[name] = value
        if record:
            self.globals.setdefault(module, []).append(name)

    def bind_import_sources(
        self, module: types.ModuleType, import_sources: dict[str, str]
    ) -> None:
        # An __import_* alias someone else bound first may be held BY REFERENCE
        # by a loaded artifact's guards -- AOTCompiledFunction._seed_guard_scope
        # seeds those aliases into a live module scope and nothing re-seeds them
        # -- so uninstall() must leave a binding this package did not create
        # alone. The aliases and the ___unnamed_scope keys bind_unnamed_scopes
        # binds are the only names install() records that are ever seeded that
        # way.
        for alias, module_name in import_sources.items():
            module_obj = importlib.import_module(module_name)
            self.bind(module, alias, module_obj, record_only_if_new=True)

    def bind_resume_functions(
        self,
        module: types.ModuleType,
        code: types.CodeType,
        function_names: list[_FunctionId],
        function_scopes: dict[_FunctionId, str],
    ) -> None:
        # The functions run in `module`; each name is bound where it is loaded.
        for function_name in function_names:
            scope_module = function_scopes.get(function_name)
            scope = sys.modules[scope_module] if scope_module else module
            if code.co_freevars:
                # Resume functions with freevars need a factory that takes a
                # closure tuple, matching install_resume_function_global in
                # output_graph.py.
                def _make_fn(
                    closure: tuple[types.CellType, ...],
                    _code: types.CodeType = code,
                    _globals: dict[str, Any] = module.__dict__,
                    _name: str = function_name,
                ) -> types.FunctionType:
                    return types.FunctionType(_code, _globals, _name, None, closure)

                self.bind(scope, function_name, _make_fn)
            else:
                fn = types.FunctionType(code, module.__dict__, function_name)
                self.bind(scope, function_name, fn)

    def bind_backends(
        self,
        module: types.ModuleType,
        backend_ids: list[_BackendId],
        backends: dict[_BackendId, Any],
    ) -> None:
        import torch._inductor.config as inductor_config

        for backend_id in backend_ids:
            if backend_id not in backends:
                raise RuntimeError(
                    f"Backend {backend_id} is not found in the given backends"
                )
            # AutotuneCacheBundler keeps one bundle per compile context, left
            # open on a remote-cache miss until the first compiled call. A
            # backend with a backward post-compiles both in one
            # after_deserialization(), and a frame can have several backends, so
            # a second bundle would fail to open. With the flag off these
            # kernels' first-call autotune results are not uploaded as a bundle;
            # the per-kernel autotune caches still apply.
            with (
                dynamo_timed("after_deserialization", phase_name="backend_compile"),
                inductor_config.patch(bundled_autotune_remote_cache=False),
            ):
                backend = backends[backend_id].after_deserialization()
                self.bind(module, backend_id, torch._dynamo.disable(backend))

    def bind_unnamed_scopes(
        self,
        module: types.ModuleType,
        global_scope: dict[str, Any],
        sources: dict[str, Source],
    ) -> None:
        # The ___unnamed_scope_<id>_c<n> key embeds id() of a dict in the
        # tracing process, so a fresh process has no binding for it. Bind it to
        # the live namespace, found again through the inlined function's
        # source, so the guards and the bytecode see what they saw while
        # tracing; the artifact's copy of the dict is frozen and has its tensors
        # faked. A key whose source does not resolve here (one rooted at a frame
        # local, or a chain through user objects that raises against this
        # process's state) stays unbound and misses as before. A binding already
        # here is kept; a live compile's is taken over from its CleanupHook, so
        # uninstall() drops it, and anyone else's is left alone.
        closure_vars = torch._dynamo.guards._get_closure_vars()
        for name, source in sources.items():
            try:
                namespace = source.get_value({"G": global_scope}, closure_vars, {})
            except Exception as e:
                logger.debug("leaving %s unbound, %s raised: %r", name, source.name, e)
                continue
            if isinstance(namespace, dict):
                self.bind(
                    module,
                    name,
                    global_scope.get(name, namespace),
                    record_only_if_new=True,
                )

    def hold_skip(self, code: types.CodeType, recursive: bool) -> None:
        _update_skip_hold(code, recursive, hold=True)
        self.skipped_codes.append((code, recursive))

    def release(self) -> None:
        for module, names in self.globals.items():
            for name in names:
                module.__dict__.pop(name, None)
        self.globals = {}
        for code, recursive in self.skipped_codes:
            _update_skip_hold(code, recursive, hold=False)
        self.skipped_codes = []
