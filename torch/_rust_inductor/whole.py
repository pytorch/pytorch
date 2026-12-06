"""Which objects a region hands back as the objects they are.

What a region's block hands on (an output, an item of one, a value it
stores) a region makes again on every run from its leaves: a tuple, a list
or a dict of the exact class by a display, a dataclass instance by a call of
its class (``_init_fields``), anything else that is a tree by the
``unflatten`` pytree has for its class (``_template``). An object made that
way holds its items and nothing else.

THE RULE. A region never makes again an object that holds more than the
leaves it is made from: what the program put into its ``__dict__``, what a
slot of its class holds. It is decided from what the object is when the
trace hands it out, in two questions:

  - ``roomy(o)``: whether ``o`` is a tuple of a class whose objects have a
    ``__dict__`` (a subclass of tuple or of a namedtuple class that does not
    say ``__slots__ = ()``). Such an object can be given an attribute at any
    time, also after the trace, so what its ``__dict__`` holds at the trace
    says nothing. It is handed on in ONE way: as the program's own object,
    where ``_held`` can show that the run's reads lead to it from what was
    there before (an argument, a default of a function that ran, a cell, a
    global, an item or an attribute of one of those). The region then hands
    back that very object, and its entry finds it again: by the reads that
    led to it, or by a pin where it sits inside an argument that is found
    by its structure (forgotten.py ``hold``). A roomy tuple of which that
    cannot be shown is NO REGION (``_held`` and ``_template`` refuse; the
    block runs as written): the record of what a run makes (exec/made.rs)
    names no tuple, so nothing shows that the run made it either, and a
    region does not make it again on the guess that it did: no such tuple
    is made by a call of its class that the program did not make. A list,
    a dict, a set or an object of a subclass of one goes the same two ways
    already (``_held``: seen made, or led to).
  - ``alike(again, o)``: for every other tree a region makes again by
    pytree's ``unflatten`` (an OrderedDict or another node the run made),
    whether ``again``, the object the region would make, holds beside its
    items what ``o`` holds: the same names in its ``__dict__`` with the
    same objects under them, and the same objects in its slots. Where the
    answer is no, the trace is no region. No store of an attribute is made
    again on an object a region builds.

The default for an object nobody listed is to refuse: a roomy tuple that is
not shown to be the program's own; ``alike`` False for a ``__dict__`` that
cannot be read without running code of the program, or a value that is
equal and another object.

KNOWN LIMIT. A tuple of a class WITHOUT a ``__dict__`` (a namedtuple
subclass that says ``__slots__ = ()``) is no concern of this module: it is
made again as every tuple is, by a call of its class, also where that class
has an ``__init__`` or a ``__new__`` of the program.

KNOWN LIMIT. What ``_held`` asks is the walk ``led`` of exec/reads.rs, which
does not follow a read through the ``__dict__`` of a function, of a tuple
or of a dict, list or set subclass, nor ``f.__defaults__`` of a function
that did not run: the program's own roomy tuple behind one of those is
refused where it could be handed back.

The exception is a class listed in ``_TREES``: it is listed because its
flattening reads all of its ``__dict__``.

May not assume that a class of the program has its ``__dict__`` where
``object`` puts it: what the class has under that name is looked up as
``type`` looks a name up, and only a descriptor of C is asked.
"""

from __future__ import annotations

import types

import torch._rust_inductor as _t


_DICT_OFFSET = type.__dict__["__dictoffset__"]


def roomy(o) -> bool:
    """Whether ``o`` is a tuple, not of the exact class, whose class gives
    its objects a ``__dict__``. (A subclass of tuple has no slots of its own:
    CPython refuses them.)"""
    t = type(o)
    return t is not tuple and issubclass(t, tuple) and _DICT_OFFSET.__get__(t) != 0


def _beside(o):
    """What ``o`` holds beside its items, as ``(name, id of the object)``:
    the items of its ``__dict__``, then its slots (None for an empty one).
    None where it cannot be read without code of the program."""
    cls = type(o)
    held: list[tuple[object, int | None]] = []
    at = _t._class_has(cls, "__dict__")
    if at is not None:
        if type(at) is not types.GetSetDescriptorType:
            return None
        attrs = at.__get__(o)
        if not isinstance(attrs, dict):
            return None
        held.extend((k, id(v)) for k, v in dict.items(attrs))
    if issubclass(cls, tuple):
        # (What a member descriptor of a tuple's class gives is an item: a
        # field of a struct sequence.)
        return held
    for base in type.__dict__["__mro__"].__get__(cls):
        for name, slot in type.__dict__["__dict__"].__get__(base).items():
            if type(slot) is types.MemberDescriptorType:
                try:
                    held.append((name, id(slot.__get__(o))))
                except AttributeError:
                    held.append((name, None))
    return held


def alike(again, o) -> bool:
    """Whether ``again``, made from the leaves of ``o`` and of its class,
    holds beside its items exactly what ``o`` holds."""
    if _t._forgotten._listed(o):
        return True
    mine, its = _beside(again), _beside(o)
    return mine is not None and mine == its
