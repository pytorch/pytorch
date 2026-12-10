"""
How an ``aot_compile`` artifact words a guard check that failed or raised.

A failure that is exactly a missing top-level global gets advice to define it
(``_names_a_missing_global``), unless the name is one Dynamo minted into the
guard scope itself (``_MINTED_GLOBAL_PREFIXES``). A guard tree that raised is
quoted as what it meant to raise (``_unwrapped_raise``, ``_raise_text``), with
``_STALE_AFTER_THROW`` as the caveat a no-match report attaches.
"""

import re

from .symbolic_convert import UNNAMED_SCOPE_PREFIX as _UNNAMED_SCOPE_PREFIX


# What a raise can cost the tree it came out of, as the no-match report's caveat
# states it. Phrased for one tree or several, since the report's caveat names
# every tree it rests on. Hedged, because only a throw skips the reset on
# check_nopybind_template's exits: a tree that returns with an error set (the
# SystemError _unwrapped_raise reads through) reset on its way out, and neither
# the last-resort veto nor this clause tells the two apart.
_STALE_AFTER_THROW = (
    "a C++ throw out of a tree can leave that tree's relational guard state "
    "stale, so its next check can reject a call it fits or accept one it does not"
)


# A guard failure that is exactly a missing top-level global: the verbose code
# part a guard tree reports for one ("KeyError on G['CONFIG']"). A trailing
# subscript ("KeyError on G['CONFIG']['scale']") means the global itself
# resolved and only a key inside it is absent, so the advice to define the
# global would be wrong.
_MISSING_GLOBAL_RE = re.compile(r"KeyError on G\[(?P<name>[^\[\]]*)\]")


# Names Dynamo mints into the scope the guards resolve against, rather than
# names the caller wrote: the __import_* module aliases, the __builtins_dict___N
# key, and the ___unnamed_scope_<id>_c<n> key an inlined frame whose globals
# belong to no module is guarded through. A load seeds each of the three a kept
# guard is rooted at, so a KeyError on one reports a gap in that seeding -- for
# the last, a namespace the graph only specialized on: the key embeds id() of a
# dict in the tracing process, so no module's vars() in a loading process holds
# it, and the artifact carries the dict only where the graph lifted a value read
# through it. None of the three is a name the define-this-global advice
# (AOTCompiledFunction._missing_global_hint in aot_compile.py) can send a caller
# to define. The list is complete because a report here needs
# a serializable guard rooted at a GlobalSource on the name: every other minted
# family builds no Source (the codegen-only installs) or a guard type in
# UNSUPPORTED_SERIALIZATION_GUARD_TYPES, which ___unnamed_scope's was not -- so
# moving a type off that list means re-checking this one.
_IMPORT_ALIAS_PREFIX = "__import_"
_BUILTINS_DICT_PREFIX = "__builtins_dict__"
_MINTED_GLOBAL_PREFIXES = (
    _IMPORT_ALIAS_PREFIX,
    _BUILTINS_DICT_PREFIX,
    _UNNAMED_SCOPE_PREFIX,
)


def _names_a_missing_global(text: str) -> bool:
    # Matched whole, against one verbose code part: matching a substring of the
    # GuardDebugInfo string would also fire for the nested-key failure above.
    match = _MISSING_GLOBAL_RE.fullmatch(text)
    if match is None:
        return False
    return not match["name"].strip("\"'").startswith(_MINTED_GLOBAL_PREFIXES)


def _unwrapped_raise(e: Exception) -> tuple[str, BaseException]:
    """What a guard tree meant to raise, as ``(type name, exception)``. The
    report line and the warning both read it, so the two cannot drift."""
    # A tree returning to pybind with an exception still set arrives as a
    # SystemError whose str() is the bound method's repr, so report what
    # _PyErr_FormatFromCause chained behind it. __cause__, not __context__: that
    # call sets both, but PEP 3134 sets __context__ for ANY exception raised while
    # another was handled, so it would quote what the CALLER was handling. The
    # whole run of SystemErrors, not one hop: a leaf's own `raise
    # SystemError(...) from <exc>` is wrapped again at that boundary, so what the
    # tree meant can sit two hops down, and an interrupt down there must not be
    # read as an answer. It stops at the first link that is not a SystemError: an
    # exception user code raised `from` an interrupt is that code's own answer,
    # and reading past it would report the interrupt in its place.
    # Bounded by the links already walked, the way TracebackException's own walk
    # is: a key's __eq__ can chain two SystemErrors to each other, and an
    # unbounded walk of that cycle spins inside dispatch before any record exists
    # for the report to recover from. Ids are enough for the chain CPython
    # builds, whose __cause__ is a strong reference: every link stays alive, so
    # none is freed and its id reused under the set. A subclass shadowing
    # __cause__ with a property that returns a fresh object is not covered --
    # the walk still ends, at the first id it sees twice.
    reason: BaseException = e
    seen = {id(reason)}
    while isinstance(reason, SystemError) and reason.__cause__ is not None:
        reason = reason.__cause__
        if id(reason) in seen:
            break
        seen.add(id(reason))
    return type(reason).__name__, reason


def _meant_an_exception(e: Exception) -> bool:
    """Whether what a guard tree meant to raise is an ordinary ``Exception``."""
    return isinstance(_unwrapped_raise(e)[1], Exception)


def _quoted(reason: BaseException) -> str:
    # The exception is the tree's, so its __str__ is user code: one that raises
    # must not take the report or the warning with it. Every Exception is caught,
    # one wrapping an interrupt included: nothing is unwrapped here, so a bare
    # KeyboardInterrupt or SystemExit out of __str__ propagates while a
    # SystemError raised from one is quoted as the raise it is. What a bare
    # interrupt costs differs by caller: on the two _raised_line sites and on the
    # advice's caveat -- which quotes a dispatch raise whose own entry line quotes
    # something else, so this may be the first str() of it -- the interrupt
    # escapes the report the caller was about to get, a report path that was
    # already failing; the warning's quote is built over a graph whose guards
    # passed, so the warning spends its one-shot only after the record is out.
    try:
        return str(reason)
    except Exception as exc:
        return f"<str() raised {type(exc).__name__}>"


def _raise_text(e: Exception) -> str:
    kind, reason = _unwrapped_raise(e)
    # Keyed on that chain, not on where the raise came from: the clause explains
    # why the text quotes a chained exception rather than the tree's own, so a
    # raise with nothing chained (a TORCH_CHECK, which pybind translates at the
    # same boundary into a plain RuntimeError) gets the text without it.
    boundary = "" if reason is e else " (through the guard tree's pybind boundary)"
    # Both halves are user text -- the kind is a class __name__, which a class
    # built with type() can put a separator in -- and the report is read back
    # with splitlines(); collapsed before the boundary clause is appended so a
    # reason ending in a separator leaves no stray space before it.
    return f"{' '.join(f'{kind}: {_quoted(reason)}'.splitlines())}{boundary}"


def _raised_line(index: int, e: Exception) -> str:
    return f"  [{index}] <guard check raised {_raise_text(e)}>"
