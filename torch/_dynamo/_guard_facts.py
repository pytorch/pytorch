"""
Guard facts for the precompile capture's report: each guard a compile's filter
saw, rendered so that it reads the same in every process (``_normalize``,
``_value_fingerprint``), and the comparisons across a frame's captured variants
built on them (``_varying_guard_slots``, ``_wont_generalize``). The guard-type
sets here classify every GuardBuilder guard method for those comparisons.
"""

from __future__ import annotations

import hashlib
import os
import re
import types
from typing import TYPE_CHECKING

import torch

from ._aot_guard_failures import _BUILTINS_DICT_PREFIX
from ._library_modules import _owning_module
from .guards import CheckFunctionManager


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any

    from torch.compiler._precompile_types import GuardFact as _GuardFact

    from .types import GuardFilterEntry


# The guards that pin a Python value by equality. CONSTANT_MATCH is the front
# door: it delegates a bool to BOOL_MATCH, None to NONE_MATCH, a code object to
# ID_MATCH and everything else -- ints included -- to EQUALS_MATCH, and it is
# the only guard method that derives into another one of these, so a slot's
# top-level guard type is enough here. CONSTANT_SUBCLASS_MATCH pins the base
# value of an int/float/str subclass argument; the two iterator guards pin an
# iterator argument's exact position. Length and key-set guards
# (SEQUENCE_LENGTH, TUPLE_ITERATOR_LEN, MAPPING_KEYS_CHECK) pin a container's
# structure rather than a value and are deliberately not counted; the set keys
# on guard type alone, so an EQUALS_MATCH installed on a container argument
# itself (a dict_keys or a frozenset of torch ops, variables/builder.py) IS
# counted, its contents being the value the artifact then serves only for.
_VALUE_EQUALITY_GUARD_TYPES = frozenset(
    {
        "CONSTANT_MATCH",
        "CONSTANT_SUBCLASS_MATCH",
        "COUNT_ITERATOR_MATCH",
        "EQUALS_MATCH",
        "RANGE_ITERATOR_MATCH",
    }
)


def _pins_a_value(guard_type: str, name: str) -> bool:
    """
    Whether this kept guard makes the artifact serve only the value it saw.

    Two things have to line up, and keying on either one alone is wrong.

    The guard has to be a value-equality one. TENSOR_MATCH, SHAPE_ENV and the
    global-state guards are what every capture has and they generalize fine --
    a TENSOR that crosses a graph break gets TENSOR_MATCH on a ``___stackN``
    source and is emphatically not a pin.

    And the source has to be a BARE name -- a plain local of some traced frame,
    or the ``___stackN`` Dynamo gives a value crossing a graph break. Anything
    dotted or subscripted (``self.eps``, ``model._modules['ln'].eps``,
    ``G['CFG'].width``) is reached THROUGH an argument rather than being one,
    which is where model config lives: every LayerNorm and Dropout contributes
    a CONSTANT_MATCH there, so counting those would flag every model and make
    the field noise. The EMPTY source of a guard checked against no source
    (``GuardFact.source`` for SHAPE_ENV, GLOBAL_STATE) is not a name either.

    KNOWN GAP: a constant inside a container argument is guarded on a
    subscripted source (``dims[0]`` for ``x.sum(dim=[0])``) and is not counted.
    ``kept_guards`` is the authoritative list; this is a lint over it.
    """
    return (
        bool(name)
        and guard_type in _VALUE_EQUALITY_GUARD_TYPES
        and not any(c in name for c in ".[")
    )


# Object addresses differ every run, so they are scrubbed from rendered guard
# facts. Keep these anchored to the call shapes that carry addresses: a bare
# \b\d{9,}\b also eats a user constant (a dict key, a slice bound), so two
# variants guarding different values render the same fact and invent an
# invariant neither holds.
_OBJ_ID = re.compile(r"(?<=, )\d+(?=\), type=)")
_SAVED_HOOK_IDS = re.compile(r"(?<=top_saved_tensors_hooks ids == )\(\d+(?:, \d+)*\)")
# Dynamo appends a per-process counter to the builtins dict it installs, so the
# same guard reads __builtins_dict___6 in one compilation and ___8 in the next.
# Of the globals Dynamo mints, only the three families in
# _aot_guard_failures._MINTED_GLOBAL_PREFIXES can root a serializable guard: this
# one and the two install_global_by_id shapes the pattern below covers.
# __compiled_fn_* and __resume_at_* are codegen-only LOAD_GLOBAL targets, never
# guard subjects.
_DYNAMO_COUNTER = re.compile(re.escape(_BUILTINS_DICT_PREFIX) + r"_\d+")
# OutputGraph.install_global_by_id names a global "<prefix>_<id(value)>_c<n>",
# so a guard reading one carries BOTH an address and a compile counter inside
# an identifier, where neither pattern above can see it. Real models reach this
# -- transformers' Qwen2 installs three -- and the report then differs run to
# run, which is exactly what the "commit and diff" contract rules out. The
# prefix can be empty (torch itself is installed as "_<id>_c<n>"), so the digit
# width is the anchor: it is what keeps a user identifier such as w_1_c2 intact.
_DYNAMO_GLOBAL_BY_ID = re.compile(r"_\d{9,}_c\d+\b")


def _normalize(text: str) -> str:
    text = _SAVED_HOOK_IDS.sub("(<ids>)", text)
    text = _DYNAMO_GLOBAL_BY_ID.sub("_<id>_c<n>", _OBJ_ID.sub("<id>", text))
    return _DYNAMO_COUNTER.sub(_BUILTINS_DICT_PREFIX + "_<n>", text)


def _render_code(code_list: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(_normalize(part) for part in (code_list or ()))


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# Guards whose check IS object identity, directly or through a derived guard,
# which is also what the default guard filter drops. The stored hash guard
# protects lookup semantics even when its layout cannot be serialized.
_IDENTITY_GUARD_TYPES = frozenset(
    CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
) - {"ORDERED_DICT_STORED_HASHES"}


# Ellipsis and NotImplemented repr by name, so they are as stable as a literal.
_STABLE_CONST_TYPES = (
    str,
    int,
    float,
    complex,
    bytes,
    bool,
    type(None),
    type(Ellipsis),
    type(NotImplemented),
)


def _stable_consts(consts: tuple[object, ...]) -> tuple[object, ...]:
    """
    co_consts reduced to the part that reprs the same in every process.

    A nested code object reprs with its ADDRESS, so it cannot go into a digest
    that ends up in a file meant to be committed and diffed. Containers are
    filtered recursively rather than dropped whole: two lambdas differing only
    in a tuple or frozenset constant -- ``x * (1, 2)`` against ``x * (1, 3)`` --
    are genuinely different variants, and dropping the container is what let
    them collide. A const of any other type keeps its SLOT as a type marker:
    ``x[..., 0]`` and ``x[0, ...]`` fold to one const tuple at the same index,
    so with the slot dropped they would collide the same way.
    """
    out: list[object] = []
    for c in consts:
        if isinstance(c, _STABLE_CONST_TYPES):
            out.append(c)
        elif isinstance(c, types.CodeType):
            # A nested code object reprs with its ADDRESS, so it cannot go in
            # verbatim -- but dropping it merges two lambdas that differ only in
            # a comprehension or an inner lambda, which is this same bug one
            # level down. Recurse into its own fingerprint instead.
            out.append(_code_fingerprint(c))
        elif isinstance(c, tuple):
            out.append(_stable_consts(c))
        elif isinstance(c, frozenset):
            # Sorted by repr so the digest does not inherit set iteration order.
            out.append(tuple(sorted(_stable_consts(tuple(c)), key=repr)))
        else:
            out.append(f"<{type(c).__name__}>")
    return tuple(out)


def _code_fingerprint(code: types.CodeType) -> str:
    """
    Name a code object by its body, for callables a definition site cannot tell
    apart -- an ACT2FN table written on one source line makes every lambda in it
    agree on file AND lineno.

    Everything hashed is derived from the source, so the digest is identical in
    another process. It is NOT stable across Python versions, since co_code is
    version-specific bytecode: a committed invariants file churns wholesale on
    an interpreter upgrade even with unchanged source.
    """
    return _hash_text(
        repr(
            (
                code.co_code,
                code.co_names,
                code.co_varnames,
                # LOAD_DEREF addresses a cell by INDEX, so two closures that
                # capture different variables have identical co_code and are
                # told apart only by the names they close over.
                code.co_freevars,
                code.co_cellvars,
                _stable_consts(code.co_consts),
            )
        )
    )


def _object_identity(value: object) -> str:
    """
    A stable stand-in for the id ``_normalize`` stripped.

    A qualname alone does not separate the case this exists for: an ACT2FN-style
    table whose entries are all ``<lambda>`` in one module, where two variants
    holding different entries would render identically and the CLOSURE_MATCH
    that split them would be reported as an invariant of both. So a callable is
    also named by where it is DEFINED (basename, so no checkout path) and by a
    digest of its body, both source-derived and so stable across processes.

    The discriminating part goes FIRST: truncation bounds this string, and a
    transformers lambda nested in a long module path exceeds the limit on the
    qualname alone, so a digest appended at the end would be cut off exactly on
    the names that need it most.

    Only the code object is named, not the data bound to it. Two closures from
    one factory (``make(2)`` and ``make(3)``), two functions differing only in
    ``__defaults__``, bound methods of two instances, and every
    ``functools.partial`` render the same, as do two instances of one class.
    """
    if isinstance(value, types.ModuleType):
        return f"is module {value.__name__}"
    name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
    if isinstance(name, str):
        code = getattr(value, "__code__", None)
        where = ""
        if isinstance(code, types.CodeType):
            filename = os.path.basename(code.co_filename or "?")
            where = f"@{filename}:{code.co_firstlineno}#{_code_fingerprint(code)} "
        return _normalize(f"is {where}{_owning_module(value) or '?'}.{name}")[:160]
    return f"is a {type(value).__module__}.{type(value).__qualname__}"[:160]


# Guard types that pin an input's shape, value or kind. An invariance policy
# never drops one, and the report compares them across variants.
_SHAPE_BEARING_GUARD_TYPES = frozenset(
    {
        "BUILTIN_METHOD_RECEIVER_ALIAS",
        "BOOL_MATCH",
        "CONSTANT_MATCH",
        "CONSTANT_SUBCLASS_MATCH",
        "COUNT_ITERATOR_MATCH",
        "COW_TENSOR_MATCH",
        "DICT_CONTAINS",
        "DICT_KEYS_MATCH",
        "DICT_NOT_CONTAINS",
        "DICT_SPLIT_KEYS",
        "DUPLICATE_INPUT",
        "EMPTY_NN_MODULE_HOOKS_DICT",
        "EQUALS_MATCH",
        "FAKE_SCRIPT_TYPE_MATCH",
        "FAKE_TENSOR_MATCH",
        "FUNCTION_CODE_MATCH",
        "HASATTR",
        "DEEPCOPY_MEMO_CONTAINS_ID",
        "LIST_REVERSEITERATOR_LEN",
        "MAPPING_KEYS_CHECK",
        "MRO_IDENTITY",
        "NATIVE_METHOD_MATCH",
        "NN_MODULE_HOOKS_DICT_CONTAINS",
        "NONE_MATCH",
        "NOT_NONE_MATCH",
        "NOT_PRESENT_IN_GENERIC_DICT",
        "NO_TANGENT_MATCH",
        "NOT_DUPLICATE_INPUT",
        "ORDERED_DICT_KEYS_MATCH",
        "ORDERED_DICT_ORDER_MATCH",
        "ORDERED_DICT_STORED_HASHES",
        "ORDERED_DICT_UNIQUE_ENUM_KEY",
        "RANGE_ITERATOR_MATCH",
        "SEQUENCE_LENGTH",
        "SET_CONTAINS",
        "SET_COPY_ORDER",
        "SET_LAYOUT",
        "SET_LITERAL_ORDER",
        "SET_NOT_CONTAINS",
        "SLOT_BINDING",
        "SLOT_PRESENCE",
        "TENSOR_MATCH",
        "TENSOR_STORAGE_DISJOINT",
        "TUPLE_ITERATOR_LEN",
        "TYPE_MATCH",
        "TYPE_NAME_MATCH",
    }
)


# Guard types on ambient or process state that the guard leaf checks for itself
# and nothing in this module fingerprints. Never dropped, never compared.
_UNMODELLED_GUARD_TYPES = frozenset(
    {
        "AUTOGRAD_SAVED_TENSORS_HOOKS",
        "CURRENT_STREAM_MATCH",
        "DEFAULT_DEVICE",
        "DISPATCH_KEY_SET_MATCH",
        "DTENSOR_SPEC_MATCH",
        "DUAL_LEVEL",
        "FSDP_TRAINING_STATE",
        "FUNCTORCH_STACK_MATCH",
        "FX_ANNOTATION",
        "GLOBAL_STATE",
        "OPAQUE_OBJ_GUARD_FN_MATCH",
        "SHAPE_ENV",
        "TENSOR_SUBCLASS_METADATA_MATCH",
        "TORCH_FUNCTION_STATE",
    }
)


# Guard types whose GuardBuilder method is `pass`: the guard is a marker, and
# the check it names is made by GLOBAL_STATE's leaf. Nothing about them is
# serialized or dropped, so they never appear in a dropped-guard report --
# listing GRAD_MODE as "a precondition nothing checks" would be false, since
# GlobalStateGuard checks it on every call. Their facts ARE compared, from the
# same process state GlobalStateGuard snapshots (see _value_fingerprint).
_NOOP_GUARD_TYPES = frozenset({"DETERMINISTIC_ALGORITHMS", "GRAD_MODE"})


def _is_noop_guard_type(guard_type: str) -> bool:
    # EMPTY_NN_MODULE_HOOKS_DICT is classified shape-bearing for the config
    # where it emits a check; under skip_nnmodule_hook_guards, the default,
    # GuardBuilder emits nothing for it, so a report must not call it a
    # precondition.
    return guard_type in _NOOP_GUARD_TYPES or (
        guard_type == "EMPTY_NN_MODULE_HOOKS_DICT"
        and torch._dynamo.config.skip_nnmodule_hook_guards
    )


# The ONLY guard types the invariance policy may drop, and only when proven
# invariant across every captured variant: the identity guards the default
# filter drops anyway as unserializable, plus BUILTIN_MATCH, an identity match
# on a builtin that the default filter keeps. The four sets are a total,
# disjoint classification of GuardBuilder's guard methods, pinned by
# test_guard_policy_classification_is_total: a guard type in none of them --
# any type added to GuardBuilder after this list -- is KEPT unconditionally
# until someone classifies it, so a new value-pinning guard can never become
# silently droppable. Guards installed outside GuardBuilder (the root manager's
# AOTAutograd DuplicateInputs/StorageOverlap/StorageOverlapPartition exprs, the
# dimension-marking lambda) never reach the guard filter and are outside the
# policy as well.
_INVARIANT_DROPPABLE_GUARD_TYPES = _IDENTITY_GUARD_TYPES | frozenset({"BUILTIN_MATCH"})


def _saved_hooks_fingerprint() -> str:
    """
    Name the installed saved-tensors hooks the way the saved guard compares them.

    A serialized AUTOGRAD_SAVED_TENSORS_HOOKS guard compares
    ``guards._saved_tensors_hooks_fingerprint``: None for hooks it cannot inline,
    so plain-Python hooks and no hooks at all are one value, and otherwise a
    content hash of each hook's graph and fx.wrap ``user_cache_hash``es, with
    None for a graph the guard never accepts. Reusing it keeps two hook sets one
    line here exactly when the loaded guard treats them alike; an id could not
    go in a committed, diffable file anyway.
    """
    try:
        from torch._dynamo.guards import _saved_tensors_hooks_fingerprint
        from torch._functorch._aot_autograd.utils import top_saved_tensors_hooks

        fingerprint = _saved_tensors_hooks_fingerprint(top_saved_tensors_hooks())
        if fingerprint is None:
            return "hooks=None"
        return (
            "hooks=("
            + ", ".join("unverifiable" if p is None else p[:12] for p in fingerprint)
            + ")"
        )
    except Exception:
        # Distinct from the "" that means "the rendered code already names the
        # check": a failed read must not merge two variants.
        return "hooks=<unreadable>"


def _value_fingerprint(entry: GuardFilterEntry) -> str:
    """
    What the guard checks, when the rendered code does not say.

    TENSOR_MATCH is the case that matters: its code_list carries only the
    _dynamo_*_indices hasattr checks, while everything it really compares lives
    in the C++ leaf. Without those two specializations of one frame look
    identical and wrongly land in the intersection, so this mirrors TensorCheck
    -- python type and the full dispatch key set included, since a Parameter
    against a Tensor, a conjugated view against a plain one, or an
    inference-mode tensor against a no_grad one, splits a compilation exactly
    as dtype does. KNOWN GAP: that leaf checks nothing for a dim the compile
    made dynamic, so under ``dynamic=True`` the concrete shape here is narrower
    than the guard and a shape-generic TENSOR_MATCH is reported as varying
    rather than invariant.

    An identity guard needs one too, because ``_normalize`` strips the id its
    code renders: without a name for the object, two variants holding different
    callables at one source collapse into one fact and are reported as an
    invariant neither of them holds.

    Every other guard takes its value from its own rendered code, which names
    it, so fingerprinting it again SPLITS identical guards: TYPE_MATCH on an
    unspecialized int checks only that the int is an int, and stamping 1 on one
    variant and 2 on the next demotes a real invariant into two identical
    'varies' lines. So every branch dispatches on the guard type, never on the
    value's: the NOT_NONE_MATCH Dynamo installs on an optimizer's .grad, or a
    TYPE_MATCH on a tensor attribute, holds a tensor whose shape and dtype it
    never checks.
    """
    if entry.guard_type == "AUTOGRAD_SAVED_TENSORS_HOOKS":
        # Its code renders tuple(map(id, hooks)), which _normalize has to erase
        # or the file churns -- but erasing it alone would merge two variants
        # that differ ONLY in their hooks and report the guard that split them
        # as an invariant. Put back a discriminator derived from what the hooks
        # ARE rather than where they live, which is both stable across
        # processes and still telling.
        return _saved_hooks_fingerprint()
    if entry.guard_type == "GRAD_MODE":
        # Global-state guards carry no name, code or value, so two variants of
        # one frame that differ only in grad mode render identically and land
        # in the intersection. The filter runs in the traced frame's own state.
        return f"grad_enabled={torch.is_grad_enabled()}"
    if entry.guard_type == "DETERMINISTIC_ALGORITHMS":
        # Same as GRAD_MODE: the two fields GlobalStateGuard snapshots for it.
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        return f"deterministic={torch.are_deterministic_algorithms_enabled()}, warn_only={warn_only}"
    if not entry.has_value:
        return ""
    value = entry.value
    if entry.guard_type == "TENSOR_MATCH" and isinstance(value, torch.Tensor):
        # Render exactly what TensorCheck stores (notably the TLS-adjusted
        # dispatch key set, not the tensor's own) rather than reconstructing it.
        # The fact's source already names the tensor, so no name goes in.
        from .guards import convert_to_concrete_values, get_tensor_guard_code_part

        try:
            return get_tensor_guard_code_part(
                value,
                "<value>",
                convert_to_concrete_values(value.size()),
                convert_to_concrete_values(value.stride()),
                type(value),
                torch._C._dispatch_keys(value),
            )
        except Exception:
            # A subclass whose __torch_function__ refuses attribute reads got
            # here; type() is the one read that cannot raise.
            return f"type={type(value).__name__}, <unrenderable>"
    if entry.guard_type in _IDENTITY_GUARD_TYPES or any(
        d in _IDENTITY_GUARD_TYPES for d in entry.derived_guard_types
    ):
        return _object_identity(value)
    return ""


def _fact_order(fact: _GuardFact) -> tuple[str, str, str, str]:
    # value is part of the key: once the boilerplate code parts are filtered a
    # TENSOR_MATCH renders no code, so two shape specializations would otherwise
    # tie and sort unstably, making the file differ run to run.
    return (fact.source, fact.guard_type, " ".join(fact.code), fact.value)


def _wont_generalize(
    kept: set[tuple[str, str]],
    guard_sets: Mapping[tuple[str, str, int], Sequence[frozenset[_GuardFact]]],
) -> tuple[str, ...]:
    """Sources no captured variant will serve a new value for.

    A source pinned in ONE variant is not pinned for the artifact: the union of
    kept guards says "some graph equality-matched this", while what the warning
    claims is "no graph will take anything else". A frame whose other variant
    guards the same source generically -- the ordinary shape once two examples
    are captured -- serves the new value fine, and warning about it tells the
    caller to enumerate values that already work.

    Cancellation is per frame, like every comparison in this module: a bare
    name means nothing across frames, and ``___stack0`` names whatever crossed
    the break in EVERY resume frame -- a tensor in one, an ``.item()`` int in
    the next -- so a generic mention elsewhere must not erase a real pin here.
    ``GuardFact.source`` and a kept slot's name share one spelling, the
    ``GuardFilterEntry.name`` with local scope stripped (``L['x']`` -> ``x``).
    A fact whose guard the filter dropped (``enforced`` False) checks nothing,
    so its variant counts as serving the source generically, not as pinning it;
    the drop itself is what ``dropped_guards`` reports, so the case changes
    fields rather than disappearing. A variant's OWN companion guards on a
    source it pins (the SEQUENCE_LENGTH beside a dict_keys EQUALS_MATCH) are
    not a generic mention, hence the ``- here`` below.

    KNOWN GAP: "reached it without pinning it" is read as "serves other
    values", and an unspecialized int breaks that: its variant carries only a
    TYPE_MATCH on the name, and if the trace then specializes the symbol the
    ``L['scale'] == 3`` check is a SHAPE_ENV fact with an EMPTY source, so the
    variant looks generic and cancels a sibling's pin that nothing serves.
    """
    pinned = {n for t, n in kept if _pins_a_value(t, n)}
    if not pinned:
        return ()
    # A source survives if SOME frame pins it and never serves it generically;
    # a frame that does both cancels only its own pin, not another frame's.
    survivors: set[str] = set()
    for variants in guard_sets.values():
        pins: set[str] = set()
        generic: set[str] = set()
        for facts in variants:
            here = {
                f.source
                for f in facts
                if f.enforced and _pins_a_value(f.guard_type, f.source)
            }
            pins |= here
            # A variant that reached the source without pinning it is the
            # graph that serves other values.
            generic |= {f.source for f in facts} - here
        survivors |= pins - generic
    return tuple(sorted(pinned & survivors))


def _varying_guard_slots(
    guard_sets: Mapping[tuple[str, str, int], Sequence[frozenset[_GuardFact]]],
) -> frozenset[tuple[str, str]]:
    """The guard slots that actually discriminate between captured variants.

    A slot is ``(guard_type, source)``, the source as ``GuardFact.source``
    spells it: the ``GuardFilterEntry.name`` with local scope stripped
    (``L['x']`` -> ``x``). It varies when two variants of one frame
    recorded DIFFERENT facts for it, and also when it is present in some
    variants and absent in others -- a guard only one variant carries is what
    tells that variant apart, and comparing values alone would call it
    invariant and drop it. That present-in-some case is the majority of what is
    kept, not an edge. A fact is its rendered code and value; ``enforced`` says
    whether the serialized copy keeps the guard, not what it checks, so two
    variants that differ only there agree. One variant can hold several facts
    on one slot (a ``HASATTR`` per attribute name, all on the parent source),
    so what is compared across variants is each variant's SET of facts for the
    slot, never one fact against another inside a variant.

    Everything else held identically in every variant, which is what licenses a
    caller to leave it out of the serialized copy.
    """
    varying: set[tuple[str, str]] = set()
    for variants in guard_sets.values():
        seen: dict[tuple[str, str], list[frozenset[tuple[tuple[str, ...], str]]]] = {}
        for facts in variants:
            rendered: dict[tuple[str, str], set[tuple[tuple[str, ...], str]]] = {}
            for f in facts:
                slot = (f.guard_type, f.source)
                rendered.setdefault(slot, set()).add((f.code, f.value))
            for slot, facts_here in rendered.items():
                seen.setdefault(slot, []).append(frozenset(facts_here))
        for slot, per_variant in seen.items():
            if len(per_variant) != len(variants) or len(set(per_variant)) > 1:
                varying.add(slot)
    return frozenset(varying)


def _frame_key(code: Any) -> tuple[str, str, int]:
    return (code.co_name, code.co_filename, code.co_firstlineno)
