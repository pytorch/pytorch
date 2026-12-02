# mypy: allow-untyped-defs
"""A float64 run of a program as written, for a judge of torch.vm.check
that asks for one (``entry.wide()``; torch/vm/_judge.py ``no_worse``).

``Twin(reference)`` copies what the reference computes on (the cells of
its closure and the objects its code names among its globals, or the
object its method is bound to: one ``copy.deepcopy`` memo, so what they
share stays shared) and makes every floating point tensor of the copy
float64. ``twin.of(tensor)`` is the copy of one of the program's tensors,
or None. ``twin.run(args, kwargs, around)`` calls the copy on the
arguments with their floating point tensors made float64 and returns the
call's ``Outcome`` (torch/vm/_check_state.py); the generators are left as
they were.

Raises ``Unwide`` (torch/vm/_judge.py) with the reason where there is no
such copy: a reference that is neither a function nor a bound method, one
that holds nothing, something it holds that cannot be copied, tensors of
the program that share memory (the copies would not). What the reference
reaches through another function (a helper's closure or globals) is not
copied: the float64 run then computes on the program's own tensors there.

Costs: a copy of everything the reference holds, with its floating point
tensors at eight bytes an element, for as long as the twin is kept.
"""

import copy
import types
from typing import Any

import torch
from torch.vm._check_state import _ATOMS, generators, Outcome, ran
from torch.vm._judge import Unwide


def _wide(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.double() if value.is_floating_point() else value
    if isinstance(value, (list, tuple)):
        return type(value)(_wide(v) for v in value)
    if isinstance(value, dict):
        return {k: _wide(v) for k, v in value.items()}
    return value


class Twin:
    def __init__(self, reference: Any) -> None:
        self.memo: dict[int, Any] = {}
        try:
            if isinstance(reference, types.MethodType):
                bound = copy.deepcopy(reference.__self__, self.memo)
                self.fn = getattr(bound, reference.__func__.__name__)
            elif isinstance(reference, types.FunctionType):
                cells = tuple(
                    types.CellType(copy.deepcopy(c.cell_contents, self.memo))
                    for c in reference.__closure__ or ()
                )
                named = {
                    n: copy.deepcopy(reference.__globals__[n], self.memo)
                    for n in reference.__code__.co_names
                    if not isinstance(reference.__globals__.get(n), _ATOMS)
                }
                if not cells and not named:
                    raise Unwide(
                        "the program as written holds nothing that could be copied"
                    )
                # A code object of its own: what an engine keeps for the
                # program's code is not asked about the copy's frames.
                self.fn = types.FunctionType(
                    reference.__code__.replace(),
                    {**reference.__globals__, **named}
                    if named
                    else reference.__globals__,
                    reference.__name__,
                    reference.__defaults__,
                    cells or None,
                )
                self.fn.__kwdefaults__ = reference.__kwdefaults__
            else:
                raise Unwide(
                    "the program as written is neither a function nor a bound method: what it computes on cannot be copied"
                )
        except Unwide:
            raise
        except Exception as e:
            said = (str(e).splitlines() or [""])[0][:160]
            raise Unwide(
                f"what the program as written holds could not be copied ({type(e).__name__}: {said})"
            ) from None
        # The copies only (the memo's values): what the reference reaches
        # another way is the program's own.
        found = {id(v): v for v in self.memo.values() if isinstance(v, torch.Tensor)}
        copies = list(found.values())
        if len({t.untyped_storage()._cdata for t in copies}) != len(copies):
            raise Unwide("tensors of the program share memory")
        with torch.no_grad():
            for t in copies:
                if t.is_floating_point() and t.dtype != torch.float64:
                    t.data = t.data.double()

    def of(self, t: torch.Tensor) -> torch.Tensor | None:
        return self.memo.get(id(t))

    def run(self, args: Any, kwargs: Any, around: Any) -> Outcome:
        rng = generators()
        try:
            return ran(self.fn, _wide(list(args)), _wide(dict(kwargs)), around)
        finally:
            generators(rng)
