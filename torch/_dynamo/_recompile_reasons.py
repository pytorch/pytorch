"""
Recompilation reasons: when every cache entry for a frame fails its guards,
get_and_maybe_log_recompilation_reasons asks each entry's GuardManagerWrapper
which guard failed, turns that into a user-facing reason string, records it in
guard_failures, logs it under the "recompiles" artifacts and raises
RecompileError when config.error_on_recompile is set.
"""

from __future__ import annotations

import collections
import functools
import logging
import textwrap
from typing import Any, TYPE_CHECKING
from typing_extensions import TypeAliasType

import torch
from torch.utils._traceback import report_compile_source_on_error

from . import config, exc
from ._guard_manager_wrapper import DeletedGuardManagerWrapper, GuardManagerWrapper
from ._guard_source_lookup import (
    _GuardSourceLookupError,
    _raise_if_unavailable_guard_source,
)
from .types import GuardFail
from .utils import guard_failures, orig_code_map


if TYPE_CHECKING:
    import traceback
    import types
    from collections.abc import Callable, Mapping

    from torch._C._dynamo.guards import GuardDebugInfo
    from torch._guards import CompileId, Source

    from .types import CacheEntry, DynamoFrameType


log = logging.getLogger(__name__)
recompiles_log = torch._logging.getArtifactLogger(__name__, "recompiles")
recompiles_verbose_log = torch._logging.getArtifactLogger(
    __name__, "recompiles_verbose"
)


def is_recompiles_enabled() -> bool:
    return torch._logging._internal.log_state.is_artifact_enabled("recompiles")


def is_recompiles_verbose_enabled() -> bool:
    return torch._logging._internal.log_state.is_artifact_enabled("recompiles_verbose")


Scope = TypeAliasType("Scope", dict[str, object])


def recompilation_reason_for_no_tensor_aliasing_guard(
    guard_manager: GuardManagerWrapper, scope: Scope
) -> list[str]:
    if guard_manager.global_scope is None:
        raise AssertionError("guard_manager.global_scope must not be None")
    global_scope = dict(guard_manager.global_scope)
    ids_to_source = collections.defaultdict(list)
    source_eval_failures: list[str] = []
    cache: dict[Source, Any] = {}
    for tensor_source in guard_manager.no_tensor_aliasing_sources:
        tensor_source_name = tensor_source.name
        global_scope["__compile_source__"] = tensor_source_name
        try:
            tensor = tensor_source.get_value(
                global_scope,
                dict(scope),
                cache,
                on_error=_raise_if_unavailable_guard_source,
            )
        except _GuardSourceLookupError as e:
            # The compiled source path may no longer exist after container
            # structure or object type changes; keep explaining other sources.
            error = e.error
            source_eval_failures.append(
                f"{tensor_source_name} ({type(error).__name__}: {error})"
            )
            continue
        tensor_id = id(tensor)
        ids_to_source[tensor_id].append(tensor_source_name)

    duplicate_tensors = [
        f"{ids_to_source[key]}" for key in ids_to_source if len(ids_to_source[key]) > 1
    ]

    reasons: list[str] = []
    if duplicate_tensors:
        reason = ", ".join(duplicate_tensors)
        reasons.append(f"Duplicate tensors found: {reason}")
    if source_eval_failures:
        reason = ", ".join(source_eval_failures)
        reasons.append(
            "NO_TENSOR_ALIASING guard source(s) no longer evaluate: " + reason
        )
    if not reasons:
        reasons.append("NO_TENSOR_ALIASING guard failed")
    return reasons


def strip_local_scope(s: str) -> str:
    """
    Replace occurrences of L[...] with just the inner content.
    Handles both single and double quotes.

    This is to generate user friendly recompilation messages.
    """
    import re

    pattern = r"L\[\s*['\"](.*?)['\"]\s*\]"
    return re.sub(pattern, r"\1", s)


def format_user_stack_trace(
    user_stack: traceback.StackSummary | None,
) -> str:
    """
    Format the user stack trace for display in guard failure messages.

    Returns a formatted string representation of the stack trace,
    or an empty string if no user stack is available.
    """
    if user_stack is None or len(user_stack) == 0:
        return ""

    lines: list[str] = []
    for frame in user_stack:
        filename = frame.filename
        lineno = frame.lineno
        name = frame.name
        source_line = frame.line.strip() if frame.line else ""
        lines.append(f'  File "{filename}", line {lineno}, in {name}')
        if source_line:
            lines.append(f"    {source_line}")
    return "\n".join(lines)


def describe_backend(backend: Callable[..., object] | None) -> str:
    """Return a human-readable string describing a backend callable for debugging."""
    if backend is None:
        return "None"

    # _TorchCompileWrapper is the internal wrapper created by torch.compile().
    # It has structured fields that are more informative than generic introspection.
    from torch import _TorchCompileWrapper

    if isinstance(backend, _TorchCompileWrapper):
        details = f"compiler={backend.compiler_name!r}, dynamic={backend.dynamic!r}"
        if backend.kwargs:
            details += f", kwargs={backend.kwargs!r}"
        return f"_TorchCompileWrapper({details}) (id={id(backend):#x})"

    actual = backend
    prefix = ""
    if isinstance(actual, functools.partial):
        prefix = "functools.partial wrapping "
        actual = actual.func

    qualname = getattr(actual, "__qualname__", None)
    module = getattr(actual, "__module__", None)

    if qualname and module:
        name = f"{module}.{qualname}"
    elif qualname:
        name = qualname
    elif hasattr(actual, "__name__"):
        name = actual.__name__
    else:
        name = type(actual).__name__

    code = getattr(actual, "__code__", None)
    location = (
        f" defined at {code.co_filename}:{code.co_firstlineno}"
        if code is not None
        else ""
    )

    return f"{prefix}{name}{location} (id={id(backend):#x})"


def build_guard_eval_scope(
    guard_manager: GuardManagerWrapper,
    f_locals: Mapping[str, object],
) -> tuple[dict[str, Any], Scope]:
    """Build ``(global_scope, local_scope)`` for evaluating guard expressions."""
    if guard_manager.global_scope is None:
        raise AssertionError("guard_manager.global_scope must not be None")
    if guard_manager.closure_vars is None:
        raise AssertionError("guard_manager.closure_vars must not be None")
    scope: Scope = {"L": f_locals, "G": guard_manager.global_scope["G"]}
    scope.update(guard_manager.closure_vars)
    return guard_manager.global_scope, scope


def eval_guard_expr(
    expr: str,
    global_scope: Mapping[str, Any],
    scope: Scope,
) -> Any:
    """Evaluate a single guard expression in the scope from ``build_guard_eval_scope``."""
    eval_globals = dict(global_scope)
    eval_globals["__compile_source__"] = expr
    return eval(expr, eval_globals, scope)


def get_guard_fail_reason_helper(
    guard_manager: GuardManagerWrapper,
    f_locals: dict[str, object],
    compile_id: CompileId | None,
    backend: Callable[..., object] | None,
    cache_entry_backend: Callable[..., object] | None = None,
    guard_debug_info: GuardDebugInfo | None = None,
) -> str:
    """
    Return the reason why `guard_manager` failed.
    Updates `guard_failures` with the generated reason.
    Only the first failed check of guard_manager is reported.
    """

    global_scope, scope = build_guard_eval_scope(guard_manager, f_locals)
    reasons: list[str] = []

    no_tensor_aliasing_check_failed = False

    verbose_code_parts: list[str] = []
    if guard_debug_info is None:
        guard_debug_info = guard_manager.check_verbose(f_locals)
    user_stack_str = ""

    # For test_export_with_map_cond, the check_verbose fail even without the
    # C++ guard manager. We need to fix the issue to remove the comment.
    # assert not guard_debug_info.result
    if not guard_debug_info.result:
        verbose_code_parts = guard_debug_info.verbose_code_parts
        # verbose_code_parts is either the actual reason (e.g. in case of
        # TENSOR_MATCH) or it could be a list of verbose_code_part that we
        # passed to the leaf guard at construction time. If its a list, we
        # walk through this list and find the guard that failed. This is
        # very important for symbolic shape guards which are currently
        # installed as a lambda guard and can encompass a long list of code_parts.

        if len(verbose_code_parts) == 1:
            if "Duplicate tensor found" in verbose_code_parts[0]:
                no_tensor_aliasing_check_failed = True
            else:
                reasons = verbose_code_parts
                verbose_code_parts = []

        # Format user stack trace if available and recompile logging is enabled
        if guard_debug_info.user_stack:
            user_stack_str = format_user_stack_trace(guard_debug_info.user_stack)
    elif cache_entry_backend != backend:
        # None of the guard entries failed - a backend match issue
        cached_desc = describe_backend(cache_entry_backend)
        new_desc = describe_backend(backend)
        reason = (
            f"BACKEND_MATCH failure: torch.compile detected different backend callables."
            f" Cached backend: {cached_desc}."
            f" New backend: {new_desc}."
            " If this is unexpected, wrap your backend in functools.partial (or reuse the"
            " same cached backend) to avoid creating a new backend function each time."
            " More details: https://github.com/pytorch/pytorch/issues/168373"
        )
        reasons.append(reason)
    else:
        # Unexpected recompilation - points to a bug
        reason = (
            "Unexpected recompilation: runtime guards failed even though they passed"
            " during recompilation-reason analysis."
            " Please open an issue with a minimal repro:"
            " https://github.com/pytorch/pytorch"
        )
        reasons.append(reason)

    if no_tensor_aliasing_check_failed:
        reasons = recompilation_reason_for_no_tensor_aliasing_guard(
            guard_manager, scope
        )
    else:
        for part in verbose_code_parts:
            with report_compile_source_on_error():
                try:
                    fail_reason = eval_guard_expr(part, global_scope, scope)
                except Exception:
                    if is_recompiles_verbose_enabled():
                        continue
                    else:
                        raise
            # Only ___check_tensors knows how to return a fancy fail reason;
            # for everything else we just report the code that failed

            if isinstance(fail_reason, bool) and not fail_reason:
                fail_reason = part
            if isinstance(fail_reason, str):
                reasons.append(fail_reason)
                if not is_recompiles_verbose_enabled():
                    break

    # Build reason string - simple format for normal logging
    # Use singular "reason" when there's only one, plural "reasons" for multiple
    if len(reasons) == 1:
        reason_str = f"{compile_id}: {reasons[0]}"
    else:
        reason_str = f"{compile_id}: " + "; ".join(reasons)
    if user_stack_str:
        reason_str += f"\nUser stack trace:\n{user_stack_str}"
    return strip_local_scope(reason_str)


def get_guard_fail_reason(
    guard_manager: GuardManagerWrapper,
    code: types.CodeType,
    f_locals: dict[str, object],
    compile_id: CompileId,
    backend: Callable[..., object],
    skip_logging: bool = False,
    cache_entry_backend: Callable[..., object] | None = None,
) -> str:
    if isinstance(guard_manager, DeletedGuardManagerWrapper):
        return f"{compile_id}: {guard_manager.invalidation_reason}"
    reason_str = get_guard_fail_reason_helper(
        guard_manager, f_locals, compile_id, backend, cache_entry_backend
    )
    # A reset clears orig_code_map, and can run after a compile but before its
    # entry is cached, leaving the entry with nothing to attribute it to.
    orig_code = orig_code_map.get(code)
    if skip_logging or orig_code is None:
        return reason_str
    guard_failures[orig_code].append(reason_str)

    try:
        if guard_manager.guard_fail_fn is not None:
            guard_manager.guard_fail_fn(
                GuardFail(reason_str or "unknown reason", orig_code)
            )
    except Exception:
        log.exception(
            "Failure in guard_fail_fn callback - raising here will cause a NULL Error on guard eval",
        )

    return reason_str


def get_and_maybe_log_recompilation_reasons(
    cache_entries: list[CacheEntry],
    frame: DynamoFrameType,
    backend: Callable[..., object],
    skip_logging: bool = False,
) -> list[str]:
    """
    Return the list of guard failure reasons using cache entries.
    Logs the recompilation reason if `recompiles` logging is enabled.
    Raises a RecompileError if `config.error_on_recompile` is enabled.
    """
    # pyrefly: ignore [implicit-any]
    reasons = []
    for cache_entry in cache_entries:
        reason = get_guard_fail_reason(
            cache_entry.guard_manager,
            cache_entry.code,
            frame.f_locals,
            cache_entry.compile_id,
            backend,
            skip_logging,
            cache_entry.backend,
        )
        if reason:
            reasons.append(reason)

    code = frame.f_code

    if skip_logging:
        return reasons
    # at least one of "recompiles" or "recompiles_verbose" is enabled
    do_recompiles_log = is_recompiles_enabled() or is_recompiles_verbose_enabled()

    if do_recompiles_log or config.error_on_recompile:
        if is_recompiles_verbose_enabled():
            failures = "\n\n".join(
                f"guard {i} failures:\n" + textwrap.indent(reason, "- ")
                for i, reason in enumerate(reasons)
            )
        else:
            failures = textwrap.indent("\n".join(reasons), "- ")
        guard_failure_details = (
            f"triggered by the following guard failure(s):\n{failures}"
        )
        message = (
            f"Recompiling function {code.co_name} in {code.co_filename}:{code.co_firstlineno}\n"
            f"{textwrap.indent(guard_failure_details, '    ')}"
        )
        if do_recompiles_log:
            if is_recompiles_verbose_enabled():
                recompiles_verbose_log.debug(message)
            else:
                recompiles_log.debug(message)
        if config.error_on_recompile:
            raise exc.RecompileError(message)

    torch._logging.trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "recompile_reasons",
            "encoding": "json",
        },
        payload_fn=lambda: reasons[0] if len(reasons) == 1 else reasons,
    )

    return reasons
