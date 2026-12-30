"""
Which dict an ``aot_compile`` artifact's global guards resolve names against.

``_GuardScope`` names the three possibilities. ``_resolve_guard_scope`` finds the
live namespace of a module's ``forward`` (or why there is none to use), and
``_guard_source_globals`` / ``_recorded_guard_globals`` are the global names the
kept guards certify and read.
"""

import enum
import re
import sys
from typing import Any, TYPE_CHECKING

import torch

from . import convert_frame, external_utils


if TYPE_CHECKING:
    from .guards import GuardsState
    from .output_graph import OutputGraphGuardsState


# The G['NAME'] operands of a symbolic-shape guard installed as a Python lambda.
# Anchored: shape exprs are source names, so L['self'].myG['k'] carries no global.
_SHAPE_GUARD_GLOBAL_RE = re.compile(r"\bG\['([^']*)'\]")


class _GuardScope(enum.Enum):
    """Which dict the artifact's global guards resolve names against."""

    # Never serialized: the guards still hold the tracing process's globals.
    CAPTURED = "captured"
    # A live scope the load path re-rooted the guards at, e.g. a function
    # load's f_globals.
    SUPPLIED = "supplied"
    # Rebuilt for this load: the globals the graph lifted, the graph's freshly
    # imported module aliases, the backend id, and whatever an f_globals= was
    # merged over them. That merge copies, so a name bound in the f_globals
    # after the load is invisible to these guards.
    RECONSTRUCTED = "reconstructed"


def _module_namespace_name(scope: dict[str, Any]) -> str | None:
    """The name of the module whose live namespace ``scope`` is, else None."""
    # Identity, not __name__ alone: a GraphModule's forward is exec'd into a
    # private copy of its codegen globals, and a caller can hand over any dict.
    name = scope.get("__name__")
    module = sys.modules.get(name) if isinstance(name, str) else None
    return name if module is not None and vars(module) is scope else None


def _guard_source_globals(output_graph: "OutputGraphGuardsState") -> set[str]:
    """The global names a kept guard's own originating_source IS."""
    # A guard certifies its own source, not the object that source is reached
    # through, so a CHAINED source does not count: a TENSOR_MATCH on
    # G['D']['a'] certifies that one item, while the name a load can substitute
    # is D, whose every other key the graph would then read live and unchecked.
    # get_global_source_name would walk such a source up to D.
    # guard_on_key_order is deliberately not unioned in, even though a
    # dict-order check roots a global: guard_filter_fn never prunes that set, so
    # a name only it contributes is precisely a name no surviving guard checks
    # the value of. On the default aot_compile filter, which drops every global
    # guard, an iterated global dict is exactly that shape.
    # Narrower than the serialized global_scope for the same reason: the
    # serializer also fills that from a ShapeEnvSource guard's shape_env_sources
    # and from DUPLICATE_INPUT's source_b -- names whose value no guard checks,
    # and which DUPLICATE_INPUT records before its optimizer-source early return,
    # so an optimizer-rooted pair records one with no guard installed at all.
    from .source import GlobalSource

    return {
        guard.originating_source.global_name
        for guard in output_graph.guards
        if isinstance(guard.originating_source, GlobalSource)
    }


def _recorded_guard_globals(guards_state: "GuardsState") -> set[str]:
    """Every global name recorded in the serialized guard state.

    Includes ``output_graph.global_scope`` (kept-guard roots, ``DUPLICATE_INPUT``
    ``source_b``, cpp-form ``SHAPE_ENV`` ``shape_env_sources``, build-time
    ``guard_on_key_order`` entries, and the unconditionally serialized builtins
    key) plus any ``G['NAME']`` operands from Python-fallback shape guards.
    """
    # A SHAPE_ENV guard installed as a Python lambda reads its G['NAME']
    # operands from the same scope, and none of them reaches global_scope --
    # shape_env_sources is filled from the cpp code parts alone -- so they are
    # recovered from the lambda's own text. A filter that drops SHAPE_ENV drops
    # them too: the builder records shape_code_parts on the save pass only,
    # which runs over the kept guards.
    names = set(guards_state.output_graph.global_scope)
    shape_code_parts = guards_state.shape_code_parts
    if shape_code_parts is not None and shape_code_parts.python_fallback:
        for expr in shape_code_parts.python_code_parts.exprs:
            names.update(_SHAPE_GUARD_GLOBAL_RE.findall(expr))
    return names


def _check_time_guard_globals(guards_state: "GuardsState") -> set[str]:
    """Global names read by kept guards at check time.

    Unlike ``_recorded_guard_globals``, excludes names serialized solely for
    build-time ``guard_on_key_order`` lookups and the unconditionally
    serialized ``builtins_key`` unless a kept guard actually roots at it.
    """
    import functools

    from torch._guards import (
        ChainedSource,
        DuplicateInputs,
        Source,
        StorageOverlap,
        StorageOverlapPartition,
    )

    from .guards import GuardBuilder
    from .source import (
        GlobalSource,
        GlobalWeakRefSource,
        is_from_optimizer_source,
        is_from_skip_guard_source,
        ShapeEnvSource,
    )

    def _root_global_name(source: Source | None) -> str | None:
        while isinstance(source, ChainedSource):
            source = source.base
        if isinstance(source, (GlobalSource, GlobalWeakRefSource)):
            return source.global_name
        return None

    output_graph = guards_state.output_graph
    names: set[str] = set()
    for guard in output_graph.guards:
        if isinstance(guard.originating_source, ShapeEnvSource):
            shape_code_parts = guards_state.shape_code_parts
            if shape_code_parts is not None:
                for source in shape_code_parts.shape_env_sources:
                    if (name := _root_global_name(source)) is not None:
                        names.add(name)
                if shape_code_parts.python_fallback:
                    for expr in shape_code_parts.python_code_parts.exprs:
                        names.update(_SHAPE_GUARD_GLOBAL_RE.findall(expr))
            continue

        create_fn = guard.create_fn
        if (
            isinstance(create_fn, functools.partial)
            and create_fn.func is GuardBuilder.DUPLICATE_INPUT
        ):
            source_b = create_fn.keywords.get("source_b")
            if source_b is None and create_fn.args:
                source_b = create_fn.args[0]
            if (
                isinstance(source_b, Source)
                and not is_from_skip_guard_source(guard.originating_source)
                and not is_from_skip_guard_source(source_b)
                and not is_from_optimizer_source(guard.originating_source)
                and not is_from_optimizer_source(source_b)
            ):
                for source in (guard.originating_source, source_b):
                    if (name := _root_global_name(source)) is not None:
                        names.add(name)
            continue

        if (name := _root_global_name(guard.originating_source)) is not None:
            names.add(name)

    for aot_guard in output_graph.aotautograd_guards:
        if isinstance(aot_guard, DuplicateInputs):
            sources: tuple[Source, ...] = (
                aot_guard.input_source_a,
                aot_guard.input_source_b,
            )
        elif isinstance(aot_guard, StorageOverlap):
            sources = (
                *aot_guard.overlapping_sources,
                *aot_guard.non_overlapping_sources,
            )
        elif isinstance(aot_guard, StorageOverlapPartition):
            sources = tuple(aot_guard.input_sources)
        else:
            continue
        for source in sources:
            if (name := _root_global_name(source)) is not None:
                names.add(name)

    return names


def _resolve_guard_scope(
    model: torch.nn.Module,
) -> tuple[dict[str, Any] | None, str | None]:
    # From model.forward, not the model: for a hooked module get_traced_fn would
    # return Module._wrapped_call_impl and nn.Module's namespace. An nn.Module
    # forward is refused for the same reason -- get_traced_fn rewrites an
    # nn.Module argument to THAT module's forward, rooting the guards in its
    # namespace with nothing raising. Plain assignment cannot produce one
    # (nn.Module.__setattr__ files a Module under _modules, and the class
    # attribute keeps winning the lookup), but object.__setattr__ can; refusing
    # here also keeps get_traced_fn's Module branch, whose hook reads can raise
    # AttributeError on an uninitialized module, off this path entirely.
    from torch._dynamo.eval_frame import _static_getattr, innermost_fn

    forward = model.forward
    # Describe forward AS GIVEN, not what the unwrap below reached, in a bounded
    # way that avoids dumping the entire module repr (functools.partial embeds
    # the module's full repr).
    forward_type = type(forward).__name__
    forward_qualname = getattr(forward, "__qualname__", "")
    described = (
        f"{type(model).__name__}.forward ({forward_type}"
        f"{f' named {forward_qualname}' if forward_qualname else ''})"
    )
    if isinstance(forward, torch.nn.Module):
        return None, (
            f"{described} is an nn.Module, which get_traced_fn would rewrite to "
            "that module's forward, rooting the guards in its defining namespace; "
            "bind a plain function or bound method as model.forward instead"
        )
    # innermost_fn follows the _torchdynamo_orig_callable chain the wrappers
    # torch.compile, torch._dynamo.disable, run, optimize and optimize_assert
    # return carry. A compile that wrapped its target in external_utils.wrap_inline
    # (config.wrap_top_frame, or a forward defined under torch/) ends that chain
    # on wrap_inline's inner, which only forwards to what it wraps, so a function
    # OWNING external_utils' dict is followed to its __wrapped__, one hop per
    # stacked compile. Keyed on the dict's identity, not __module__ (functools.wraps
    # copies it): torch._dynamo.decorators' wraps'd wrappers are the root frame a
    # capture traces, so they stay put. A bound method owns no __globals__ for
    # _static_getattr (object.__getattribute__) to read, so one is never hopped.
    resolved = innermost_fn(forward)
    while _static_getattr(resolved, "__globals__") is vars(external_utils):
        wrapped = _static_getattr(resolved, "__wrapped__")
        if wrapped is None:
            # wrap_dunder_call_ctx_manager's inner skips functools.wraps on purpose,
            # as does wrap_inline_with_error_on_graph_break's wrapper, which only
            # compile_wrapper._torchdynamo_inline holds: no public API binds it.
            hopped = resolved is not forward
            via = "resolves through a Dynamo wrapper to" if hopped else "is"
            return None, (
                f"{described} {via} a torch._dynamo.external_utils function with "
                "no __wrapped__ to see through to the forward it wraps -- the "
                "wrapper torch._dynamo.error_on_graph_break, patch_dynamo_config, "
                "dont_skip_tracing, disable_nested_graph_breaks and "
                "override_cudagraphs return skips functools.wraps; bind the "
                "forward that decorator wrapped as model.forward instead"
            )
        resolved = wrapped
    # torch.compile(mod).forward wraps the module's DISPATCH, not the forward
    # the capture traced: the module itself under config.wrap_top_frame or a
    # skip rule (OptimizedModule._initialize hands it to wrap_inline), which
    # only the hop can reach, or otherwise the bound nn.Module.__call__, whose
    # __func__ owns torch.nn.modules.module's namespace and fails the namespace
    # test below. So does mod.forward = other.__call__ with no wrapper in
    # front, a shape a capture did record that namespace for: refusing forgoes
    # that agreement rather than seed a process-wide torch namespace.
    if isinstance(resolved, torch.nn.Module):
        return None, (
            f"{described} resolves through a Dynamo wrapper to an nn.Module, "
            "the module's dispatch rather than its forward; bind that module's "
            "forward, or a wrapper over the forward rather than over the "
            "module, as model.forward instead"
        )
    # get_traced_fn raises RuntimeError on a callable that is neither a
    # function nor a method, and its __self__ branch returns __func__
    # unchecked, so a C-implemented bound method (a tensor's sum) raises
    # AttributeError there or on the __globals__ read.
    try:
        traced_fn = convert_frame.get_traced_fn(resolved)[0]
        scope = traced_fn.__globals__
    except (RuntimeError, AttributeError):
        if resolved is forward:
            return None, (
                f"get_traced_fn cannot resolve {described} to a Python function; "
                "make model.forward a plain function or bound method so its own "
                "globals are used instead"
            )
        # torch.compile over a functools.partial or a tensor method wraps it in
        # wrap_inline (no source file, not a function), so the unwrap lands on
        # it; the cannot-resolve advice above would describe the
        # compile_wrapper, a plain function that resolves fine.
        return None, (
            f"{described} resolves through a Dynamo wrapper to an instance of "
            f"{type(resolved).__name__}, which get_traced_fn cannot resolve to "
            "a Python function; bind a plain function or bound method as "
            "model.forward instead"
        )
    # A forward that resolves to a function torch itself defines -- the
    # nn.Module.forward a module never overrode, _LazyGraphModule._lazy_forward
    # before a real recompile, the bound Module._wrapped_call_impl a wrapper over
    # the module's dispatch hops to -- owns a torch module's namespace, which a
    # load must neither root guards in nor seed: the seeding is permanent and
    # installs no CleanupHook. The test is the namespace, not the function's
    # __module__, which functools.wraps copies; a GraphModule's forward is
    # exec'd into a private per-instance copy of its codegen globals, no
    # module's namespace, and resolves.
    namespace = _module_namespace_name(scope)
    if namespace is not None and namespace.partition(".")[0] == "torch":
        hopped = resolved is not forward
        via = "resolves through a Dynamo wrapper to" if hopped else "resolves to"
        what = traced_fn.__qualname__
        wrapped = _static_getattr(traced_fn, "__wrapped__")
        code = _static_getattr(traced_fn, "__code__")
        if wrapped is not None and code is not None:
            # functools.wraps copied the wrappee's __qualname__ onto the wrapper
            # (a class-body @torch.compiler.wrap_numpy forward binds external_utils'
            # wrap), which would read "X resolves to X".
            what = (
                f"{code.co_qualname}, a functools.wraps'd "
                f"wrapper over {getattr(wrapped, '__qualname__', what)}"
            )
        return None, (
            f"{described} {via} {what}, whose globals are {namespace}'s namespace, "
            "a torch module a load neither roots guards in nor seeds; bind the "
            "module's own forward, defined outside torch, as model.forward instead"
        )
    return scope, None
