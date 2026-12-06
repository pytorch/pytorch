"""Which of a trace's reads a region's own check of its arguments stands for.

A region finds a tree argument (a list, a tuple, a dict, a namedtuple or
another pytree node, a function made of parts) by its structure: ``func``
walks the argument on every call (``_walk``, or exec's TreeChecks) and
compares what the walk sees. What the traced run read of the objects inside
such an argument is then no entry check: ``Reads.forget`` drops it, because
the object at that place is another one on a later call.

THE RULE. What the walk compares of an object is what ``forget`` may take out
of the reads, and nothing else. What the walk compares, node by node:

  - an exact list or tuple: the class, the length, each item by its rule;
  - an exact dict: the class, the keys in order and their classes, each value;
  - a cell of a function made of parts: what it holds;
  - a function with a closure or defaults: its code, which globals it has,
    how many defaults and cells, the names of the keyword-only defaults, and
    each default and each cell's content (FUNCTION);
  - a ``functools.partial`` (exactly): the names of its keywords, its
    function, each argument and each keyword's value (PARTIAL);
  - a bound method: its function and what it is bound to;
  - a namedtuple, a struct sequence, or another subclass of list, tuple or
    dict that pytree has a node for (an OrderedDict, a defaultdict): the
    class, the context its flattening gives (the keys, the default factory)
    and each child (the items);
  - a subclass of tuple pytree has no node for, and whatever pytree finds
    inside a namedtuple that it has no node for (there also a partial, a
    function, a method): nothing of it. It is a leaf, compared by identity
    (the leaf checks of the plan say which objects those are).

No walk compares an object's ``__dict__``: which dict it has, whether a name
is in it, what is under a name. So a read through the ``__dict__`` of an
object inside a tree argument (an attribute the program put on a tuple
subclass, a namedtuple subclass, a partial, an OrderedDict or a function; the
"not there" that a method load of such an object rests on) is forgotten of no
object, and neither is an attribute C code gave that is none of the above.
Such a read stays an entry check of its own, and of the object it was read
of ``forget`` takes only what the walk compares (its items, its class). The
read is a check of the traced call's object. Where it found something THERE
(a value under a name, that a name is in the dict, the dict's content), the
entry has to find that very object again:

  - a leaf compared by identity is that object on every call that enters:
    nothing read of it is forgotten, its ``__dict__`` is never handed
    over, and neither is what it holds (the walk stops at a leaf: what is
    inside one is found through the reads made of it). That is said of the
    OBJECT, not of one place: where the arguments hold a leaf, or a holder
    inside a leaf (a part of a function, an item of a tuple of a class
    pytree has no node for), a second time where the walk finds it by its
    structure (``_in_leaves``), nothing of it is forgotten there either,
    and it is pinned there like an object with such a read;
  - an object the walk finds by structure is another one on a later call.
    Where func can step to it through exact lists, tuples and dicts alone
    (``_places``), it is pinned there: func compares what the call has at
    that place with it, by identity, before the region runs (``pins``);
  - where one such object of an argument has no such place (inside a cell,
    a namedtuple, a partial, a pytree node), the walk says nothing of the
    way to it: of that ARGUMENT nothing at all is forgotten, and func
    compares the argument itself by identity. The reads the run made on its
    way from the argument to the object (a cell's content, a partial's
    arguments) are then entry checks too, and lead where they led.

Where the run only found a name NOT there, the read is kept and nothing is
pinned: it holds the traced object to having no such attribute for as long
as that object lives. KNOWN LIMIT: another object at that place that has an
attribute of its own under the name is not seen (as before this module;
pinning would take the region from every call that makes its OrderedDict
anew). The limit is every read that rests on a name being absent from an
object's ``__dict__``: a method load, an attribute of the class,
``hasattr``, ``getattr(h, "j", d)``; of a namedtuple subclass, an
OrderedDict, a function with defaults, a ``functools.partial``.

What a region HANDS BACK of such an argument is decided in whole.py; the
pins here hold it to its place too (``hold``). And a trace can be refused
for a read that is kept: a kept read leads to its object like any other
entry (``_one_or_two``, ``_lost``), so a partial with a read of its own
attribute whose arguments hold a list has no region where it had one.

The default for a read nobody listed (``_given``) is that it is kept, and
that its object is pinned.

The one exception is a class listed in ``_TREES``: it is listed because its
flattening reads all of its ``__dict__``, so the walk does compare that.

Interface: ``split(reads, args, plan, placed, unplaced)`` -> ``(forgotten,
partly, pins)`` (the two lists are ``Reads.forget``'s), ``hold(pins,
handed, placed, unplaced)`` -> the pins with those of the objects a region
hands back as they are (whole.py), ``pinned(pins)`` -> the objects, and
``same(pins, args)``. May not assume that a pinned object is alive on a
later call (a pin holds it as a leaf check does: weakly where its class
takes a weak reference).
"""

from __future__ import annotations

import collections
import functools
import types

import torch._rust_inductor as _t


# The attributes C code gives that the walk compares (see _made_of).
FUNCTION = frozenset(
    ("__code__", "__defaults__", "__kwdefaults__", "__closure__", "__globals__")
)
PARTIAL = frozenset(("func", "args", "keywords"))
# The descriptors that give an item of the tuple they are asked of: a
# namedtuple's field, a struct sequence's.
_ITEM = (type(collections.namedtuple("_Probe", "a").a), types.MemberDescriptorType)


def _listed(x) -> bool:
    t = type(x)
    return f"{t.__module__}.{t.__qualname__}" in _t._TREES


def _given(x, name: str) -> bool:
    """Whether what a descriptor of C gave for ``x.name`` is something the
    walk compares of ``x``."""
    t = type(x)
    if t is types.CellType:
        return True
    if t is types.FunctionType:
        return name in FUNCTION
    if t is functools.partial:
        return name in PARTIAL
    if t is collections.defaultdict:
        return name == "default_factory"
    if isinstance(x, tuple):
        for cls in t.__mro__:
            if name in cls.__dict__:
                return type(cls.__dict__[name]) in _ITEM
    return False


def _own(reads, holders):
    """``(partly, valued)`` of ``holders``: those of which the trace read
    something the walk does not compare, and of them those of which it read
    something that is there (not only names the object's ``__dict__`` does
    not have)."""
    partly, valued = [], []
    for x, (read, names) in zip(holders, reads.own(holders)):
        other = not all(_given(x, n) for n in names)
        if (read and not _listed(x)) or other:
            partly.append(x)
            if read == 2 or other:
                valued.append(x)
    return partly, valued


def _in_leaves(args, plan) -> set[int]:
    """The ids of the holders that func's walk has as a leaf compared by
    identity somewhere in ``args`` (a function made of parts or a partial
    inside a namedtuple), and of every holder such a leaf holds: the parts
    of a function, the items of a tuple of a class pytree has no node for."""
    tops = []
    for p in plan:
        if p is not None and p[0] == "tree":
            pinned = (w for k, w in p[2] if k == _t._IS)
            tops.extend(w.kept if w.ref is None else w.ref() for w in pinned)
    found: set[int] = set()
    seen: set[int] = set()
    while tops:
        x = tops.pop()
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        if issubclass(type(x), tuple):
            # (_tree_holders stops at a tuple pytree has no node for.)
            tops.extend(tuple.__iter__(x))
        for y in _t._tree_holders([x], [("tree",)], True):
            found.add(id(y))
            if issubclass(type(y), tuple):
                tops.append(y)
    return found


def split(reads, args, plan, placed, unplaced):
    """``(the holders to forget, those to forget only the items and the
    class of, pins)`` for the traced call's ``args``. ``placed``,
    ``unplaced``: _places of them. A pin is ``(arg, steps, _Pinned)``: the
    object the call must have at that place of that argument (see _places
    for the steps)."""
    forgotten, partly, pins = [], [], []
    in_leaves = _in_leaves(args, plan)
    for i, (a, p) in enumerate(zip(args, plan)):
        if p is None or p[0] != "tree":
            continue
        # (With what a namedtuple holds: pytree flattens through those.)
        every = _t._tree_holders([a], [p], True)
        pinned = (w for k, w in p[2] if k == _t._IS)
        leaves = {id(w.kept if w.ref is None else w.ref()) for w in pinned}
        # The walk stops at a leaf: what is inside one is found through it.
        tops = [x for x in every if id(x) in leaves]
        stay = {id(x) for x in _t._tree_holders(tops, [("tree",)] * len(tops), True)}
        walked = [x for x in every if id(x) not in stay]
        some, valued = _own(reads, walked)
        # What a leaf of any argument is or holds is that object here too.
        had = {id(x) for x in valued}
        valued += [x for x in walked if id(x) in in_leaves and id(x) not in had]
        stay |= in_leaves
        places = [[s for h, at, s in placed if h is x and at == i] for x in valued]
        if not all(places) or any(id(x) in unplaced for x in valued):
            pins.append((i, [], _t._Pinned(a)))
            continue
        for x, steps in zip(valued, places):
            pins.extend((i, s, _t._Pinned(x)) for s in steps)
        # A node's own __dict__ (as _tree_holders lists it) is no walk's.
        holders = _t._tree_holders([a], [p])
        nodes = [x for x in holders if _t._is_tree(x) and not _listed(x)]
        stay |= {id(getattr(x, "__dict__", None)) for x in nodes}
        own = {id(x) for x in some}
        partly.extend(x for x in holders if id(x) in own and id(x) not in stay)
        forgotten.extend(x for x in holders if id(x) not in own | stay)
    return forgotten, partly, pins


def hold(pins, handed, placed, unplaced) -> list:
    """The pins of ``split`` and one more for each place of each of
    ``handed``: the objects inside the arguments that the region hands back
    as the objects they are (whole.py), which the call must then have where
    the traced call had them. Only for one that func can step to wherever
    the arguments hold it (``placed`` and not ``unplaced``: _places), in an
    argument that is not pinned whole already. Any other gets no pin here:
    it is found from an argument that is pinned whole by what was read on
    the way to it, or the trace is no region (``_lost``)."""
    whole = {i for i, steps, _ in pins if not steps}
    more = [
        (i, steps, _t._Pinned(x))
        for x in handed
        if id(x) not in unplaced
        for h, i, steps in placed
        if h is x and i not in whole
    ]
    return [*pins, *more]


def pinned(pins) -> list:
    """The objects ``same`` compares by identity, as far as they are alive:
    an argument, or what the traced call had at a place of one."""
    held = (pin.kept if pin.ref is None else pin.ref() for _, _, pin in pins)
    return [x for x in held if x is not None]


def same(pins, args) -> bool:
    """Whether ``args``, which passed func's walk, have every pinned object
    at its place. (The walk found exact lists, tuples and dicts on the way
    to each place.)"""
    for i, steps, pin in pins:
        x = args[i]
        for kind, n in steps:
            x = x[n] if kind == 0 else list(x.values())[n]
        if not pin.holds(x):
            return False
    return True
