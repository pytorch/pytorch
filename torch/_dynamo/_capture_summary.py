"""
The ``PrecompileSummary`` of a precompile capture and the gates a snapshot
runs on it. ``_GuardLedger`` records what the capture's guard filter kept and
dropped on each compilation, ``_summarize`` assembles the report from a cache
entry and those records, and ``_check_complete`` and ``_check_no_risky_drops``
refuse a snapshot the report says is incomplete or lossy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch.compiler._precompile_types import GuardFact as _GuardFact, PrecompileSummary

from ._guard_facts import (
    _frame_key,
    _is_noop_guard_type,
    _normalize,
    _render_code,
    _UNMODELLED_GUARD_TYPES,
    _value_fingerprint,
    _wont_generalize,
)
from ._risky_drops import _is_risky_drop, _module_namespaces
from .exc import PackageError
from .guards import strip_local_scope


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any

    from .package import _DynamoCacheEntry
    from .types import GuardFilterEntry


def _is_variantless_entry_fallback(entry: _DynamoCacheEntry) -> bool:
    # The artifact build refuses an entry frame that fell back on its first
    # call (it has no variant to dispatch to), so that one stays uncovered.
    if not entry.codes:
        return False
    first = entry.codes[0]
    return first.eager_fallback and not first.bypassed and not first.guarded_codes


def _variantless_entry_fallback_message(fn_name: str) -> str:
    return (
        f"precompile captured no dispatchable graph for {fn_name!r}: Dynamo gave up "
        f"on the entry frame at its first call, so it holds no variant to serve. "
        f"Dynamo gives up on, and skips for the rest of the capture, a frame with a "
        f"graph break it cannot resume from (such as one inside a loop; check "
        f"TORCH_LOGS=graph_breaks), a frame that calls torch._dynamo.skip_frame(), "
        f"a frame it refuses to trace such as a generator, a frame whose UserError "
        f"Dynamo suppressed, or one whose graph the backend declined by raising "
        f"SkipFrame or failed on with an error Dynamo falls back on, such as "
        f"DynamicOutputShapeException (check the backend's log). Fix that, or "
        f"capture the functions the entry calls instead."
    )


def _served_as_eager_fallback(entry: _DynamoCacheEntry, code: Any) -> bool:
    return (
        code.eager_fallback
        and not code.bypassed
        and not (code is entry.codes[0] and _is_variantless_entry_fallback(entry))
    )


def _summarize(
    entry: _DynamoCacheEntry,
    *,
    dropped: set[tuple[str, str]],
    kept: set[tuple[str, str]],
    policy_dropped: set[tuple[str, str]],
    risky: set[tuple[str, str]],
    truncated: frozenset[str],
    capture_errors: Sequence[str],
    guard_sets: Mapping[tuple[str, str, int], Sequence[frozenset[_GuardFact]]],
    dropped_code: Mapping[tuple[str, str], str],
    served_eagerly: frozenset[tuple[str, str, int]] = frozenset(),
) -> PrecompileSummary:
    """Assemble the report. ``dropped_code`` maps a dropped slot to the one
    rendering the report carries for it, the caller's pick among the variants
    that dropped it; a slot without one gets no ``dropped_guard_code`` entry.

    ``bypassed`` and ``uncovered_frames`` are read off the entry, one bare
    ``co_name`` per frame, so a repeated name is two frames and both lists are
    subsets of ``frames`` by construction. Uncovered is the coverage gap: the
    frame entered Dynamo (``has_compile_id``, or ``eager_fallback`` for a
    generator entry, flagged before ``_compile``), holds no guarded code, and
    was neither bypassed nor served as an ``eager_fallback`` (Dynamo gave up on
    it, so a load serves any variants it has and runs a call they miss
    eagerly; those are ``eager_fallbacks``). ``install()`` ``skip_code()``s
    every entry that is not bypassed and has no guarded codes whether or not it
    entered Dynamo, so a generated-but-never-executed resume entry is skipped
    there and is not a gap here. ``backend_graphs`` counts the backend ids of
    the entries that are not bypassed, the ones ``install()`` loads: a
    save-time bypass (``PrecompileCacheEntry.from_cache_entry``, backend
    artifact missing) marks the entry and leaves its ids in place.
    ``truncated`` comes from the compile path, which sees a frame hit the limit
    once and records it as ``co_name (filename:firstlineno)``, so that set
    cannot merge two frames. ``served_eagerly`` names the frames
    ``PrecompileSession._served_entry`` emptied: they hold no guarded code by
    design, not for lack of coverage.
    """
    return PrecompileSummary(
        frames=len(entry.codes),
        resume_functions=sum(1 for c in entry.codes if c.install_to_global),
        guarded_codes=sum(len(c.guarded_codes) for c in entry.codes),
        backend_graphs=len(
            {b for c in entry.codes if not c.bypassed for b in c.backend_ids}
        ),
        bypassed=tuple(c.python_code.co_name for c in entry.codes if c.bypassed),
        truncated=tuple(sorted(truncated)),
        uncovered_frames=tuple(
            c.python_code.co_name
            for c in entry.codes
            if (c.has_compile_id or c.eager_fallback)
            and not c.guarded_codes
            and not c.bypassed
            and _frame_key(c.python_code) not in served_eagerly
            and not _served_as_eager_fallback(entry, c)
        ),
        eager_fallbacks=tuple(
            f"{c.python_code.co_name} "
            f"({c.python_code.co_filename}:{c.python_code.co_firstlineno})"
            for c in entry.codes
            if _served_as_eager_fallback(entry, c)
        ),
        wont_generalize=_wont_generalize(kept, guard_sets),
        dropped_guards=tuple(sorted(dropped)),
        dropped_guard_code=tuple(
            (gtype, name, dropped_code[(gtype, name)])
            for gtype, name in sorted(dropped | policy_dropped)
            if (gtype, name) in dropped_code
        ),
        kept_guards=tuple(sorted(kept)),
        risky_dropped_guards=tuple(sorted(risky)),
        policy_dropped_guards=tuple(sorted(policy_dropped)),
        capture_errors=tuple(capture_errors),
    )


def _check_no_risky_drops(
    summary: PrecompileSummary, nonportable_classes: Iterable[str]
) -> None:
    """The ``require_no_risky_drops`` gate of a session's snapshot."""
    if summary.risky_dropped_guards:
        risky = set(summary.risky_dropped_guards)
        class_advice = (
            " Keep guarded classes, including mutable MRO bases and classes reached through "
            "assume_constant_result, importable under stable qualified names, with module-level metaclasses."
            if any(("CLASS_MATCH", name) in risky for name in nonportable_classes)
            else ""
        )
        raise PackageError(
            f"Precompilation dropped guard(s) that can affect dispatch on "
            f"{[n for _, n in summary.risky_dropped_guards]}. Each of those names "
            f"a slot whose value differed between captured variants, a "
            f"configuration-dependent identity slot, a mutable MRO base, or a guard discarded by a "
            f"custom filter. Nothing checks it at load time, so a different value "
            f"can silently select the wrong graph instead of recompiling. Make the "
            f"value reachable through a serializable guard, pin both machines to "
            f"the same value, or pass require_no_risky_drops=False to accept the "
            f"risk explicitly.{class_advice}"
        )


def _check_complete(summary: PrecompileSummary) -> None:
    """The ``require_complete`` gate of a session's snapshot: raise naming
    the first reason ``summary`` is incomplete."""
    if summary.capture_errors:
        raise PackageError(
            "Precompilation is incomplete because a captured call raised: "
            f"{list(summary.capture_errors)}. Re-run every example "
            "successfully, or pass require_complete=False to save the partial "
            "artifact."
        )
    if summary.guarded_codes == 0:
        raise PackageError(
            "Precompilation captured no compiled code. Capture happens by "
            "execution, so the callable must actually be run inside the "
            "capture block."
        )
    if summary.backend_graphs == 0:
        raise PackageError(
            "Precompilation compiled no graph: every captured frame was "
            "empty, so the artifact carries no compiled compute. Pass "
            "require_complete=False to write the guards-only artifact anyway."
        )
    if summary.uncovered_frames:
        raise PackageError(
            f"Precompilation exercised frame(s) that produced NO guarded code "
            f"at all: {list(summary.uncovered_frames)}. Those paths are absent "
            f"from the artifact. This is expected for a frame that only "
            f"dispatches to covered submodules; it also looks exactly like a "
            f"frame whose compile error was suppressed (suppress_errors=True; "
            f"Dynamo logs that error as a warning). Pass require_complete=False "
            f"once you have confirmed which."
        )
    if summary.bypassed:
        raise PackageError(
            f"Precompilation is incomplete: {len(summary.bypassed)} frame(s) "
            f"were bypassed and will serve nothing: {list(summary.bypassed)}. "
            f"This usually means their guards could not be serialized. Pass "
            f"require_complete=False to accept a partial artifact."
        )
    # Backstop: the branches above only add detail, and any reason they
    # do not name (a truncated frame) still refuses.
    if not summary.complete:
        raise PackageError(
            f"Precompilation is incomplete: {summary}. Pass "
            "require_complete=False to save the partial artifact."
        )


class _GuardLedger:
    """What a capture's guard filter kept and dropped, per compilation, for the
    PrecompileSummary.

    A dropped guard does not fail at serving time; it silently widens what a
    graph is reused for, so the set has to be inspectable.
    """

    def __init__(self) -> None:
        # slot -> the rendered code of the first compile that dropped it
        self.dropped_code: dict[tuple[str, str], str] = {}
        # slot -> the frames whose compiles kept / dropped / riskily dropped it
        self.keep_frames: dict[tuple[str, str], set[tuple[str, str, int]]] = {}
        self.drop_frames: dict[tuple[str, str], set[tuple[str, str, int]]] = {}
        self.risky_drop_frames: dict[tuple[str, str], set[tuple[str, str, int]]] = {}
        self.nonportable_class_drops: set[tuple[tuple[str, str, int], str]] = set()
        # (co_name, co_filename, co_firstlineno) -> one fact set per compilation
        self.guard_sets: dict[tuple[str, str, int], list[frozenset[_GuardFact]]] = {}

    def record(
        self,
        key: tuple[str, str, int],
        entries: Sequence[GuardFilterEntry],
        decisions: Sequence[bool],
        default_kept: Sequence[bool],
    ) -> None:
        """Record one compilation of the frame ``key``: the filter's
        ``decisions`` on ``entries``, and what the default filter would have
        kept, against which a drop it would not have made is risky."""
        namespaces = _module_namespaces(entries)
        global_state_kept = any(
            keep and e.guard_type == "GLOBAL_STATE"
            for keep, e in zip(decisions, entries)
        )
        facts: set[_GuardFact] = set()
        for keep, by_default, entry in zip(decisions, default_kept, entries):
            # One spelling for every slot and fact, so the dropped, risky and
            # kept sets and the per-variant facts compare as equals.
            slot = (entry.guard_type, _normalize(strip_local_scope(entry.name)))
            # A no-op type's check, where it has one, is GLOBAL_STATE's leaf.
            enforced = keep or (
                _is_noop_guard_type(entry.guard_type) and global_state_kept
            )
            if enforced:
                self.keep_frames.setdefault(slot, set()).add(key)
            else:
                self.drop_frames.setdefault(slot, set()).add(key)
                if (
                    not by_default
                    and entry.guard_type == "CLASS_MATCH"
                    and entry.has_value
                ):
                    self.nonportable_class_drops.add((key, slot[1]))
                rendered = " ; ".join(_render_code(entry.code_parts))
                if rendered:
                    self.dropped_code.setdefault(slot, rendered)
                if by_default or _is_risky_drop(entry, namespaces):
                    self.risky_drop_frames.setdefault(slot, set()).add(key)
            if entry.guard_type in _UNMODELLED_GUARD_TYPES:
                # Never compared, so never claimed to hold or to vary.
                continue
            facts.add(
                _GuardFact(
                    guard_type=entry.guard_type,
                    source=slot[1],
                    code=_render_code(entry.code_parts),
                    value=_value_fingerprint(entry),
                    enforced=enforced,
                )
            )
        self.guard_sets.setdefault(key, []).append(frozenset(facts))

    def lossy_frames(self) -> set[tuple[str, str, int]]:
        """The frames some compile of which dropped a guard."""
        return {frame for frames in self.drop_frames.values() for frame in frames}

    def summarize(
        self,
        entry: _DynamoCacheEntry,
        eager: frozenset[tuple[str, str, int]],
        capture_errors: Sequence[str],
    ) -> PrecompileSummary:
        """The report for ``entry``, leaving out the frames in ``eager``."""
        # A frame served eagerly checks no guard, so neither its guards nor
        # its drops describe what the artifact serves.
        guard_sets = {k: v for k, v in self.guard_sets.items() if k not in eager}

        dropped = {s for s, frames in self.drop_frames.items() if not frames <= eager}
        kept = {s for s, frames in self.keep_frames.items() if not frames <= eager}

        # A dropped slot is risky when the SAME source held DIFFERENT values
        # across a frame's variants: a dropped guard that told the variants
        # apart cannot pick between them at serve time. Merely being absent
        # from one variant (a MODULE_MATCH a branch does not touch) is not.
        # Only variants some kept guard split apart can be compared, so a
        # dropped slot that is the sole difference between two calls never
        # recompiles and is never reported here.
        risky = {
            s for s, frames in self.risky_drop_frames.items() if not frames <= eager
        }
        for variants in guard_sets.values():
            values: dict[tuple[str, str], set[str]] = {}
            for facts in variants:
                for f in facts:
                    if not f.enforced:
                        values.setdefault((f.guard_type, f.source), set()).add(f.value)
            risky |= {slot for slot, seen in values.items() if len(seen) > 1}
        return _summarize(
            entry,
            dropped=dropped,
            kept=kept,
            policy_dropped=set(),
            risky=risky,
            truncated=frozenset(),
            capture_errors=capture_errors,
            guard_sets=guard_sets,
            dropped_code=self.dropped_code,
            served_eagerly=eager,
        )
