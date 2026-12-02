# mypy: allow-untyped-defs
"""How torch.vm.check compares the two sides of a call (torch/vm/_check.py
has the call; the comparison of two values is a trial's:
torch/vm/_proof.py ``compared``).

``Rule(strict, rtol, atol, by_dtype, judged)`` is how right is judged:
``strict`` under a list that lowers nothing (version counters and the
generators are held exactly), ``rtol`` and ``atol`` the caller's,
``by_dtype`` for ``vm.tolerance`` of each value's dtype, ``judged`` where
the elements of floating point tensors are a judge's to decide.

Each method returns the sentence of the first difference, or None:
``value`` of two values; ``differs`` of two calls (the exceptions, every
result with its layout, autograd state and place, the arguments behind
the call, the thread's modes, the hooks' counts); ``autograd`` and
``bound`` of what the calls left of the program (its tensors' autograd
state and ``.grad``; what its dicts, lists and objects hold).
``counter`` says whether a version counter moved otherwise than as
written.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import torch
from torch.vm import _check_state as state
from torch.vm._check_report import WRITTEN
from torch.vm._check_state import _GONE, Ground, Outcome
from torch.vm._graph import tolerance
from torch.vm._proof import compared


def _worded(text: str) -> str:
    """A sentence of a trial's comparison or of a judge, said of a call."""
    text = text.replace("the recorded operators give", f"{WRITTEN} gives")
    text = text.replace("the recorded operators'", f"{WRITTEN}'s")
    text = text.replace("the present form", WRITTEN)
    return text.replace("the recorded operators", WRITTEN)


def _mapped(value: Any, f: Callable) -> Any:
    if isinstance(value, torch.Tensor):
        return f(value)
    if isinstance(value, (list, tuple)):
        return type(value)(_mapped(v, f) for v in value)
    if isinstance(value, dict):
        return {k: _mapped(v, f) for k, v in value.items()}
    return value


def _tensors(args: Any, kwargs: Any) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    _mapped([list(args), kwargs], lambda t: out.append(t) or t)
    return out


def _laid(t: torch.Tensor) -> tuple[Any, ...]:
    """How the elements of ``t`` lie: its strides in the dimensions that
    are longer than one (the stride of a dimension of one element moves
    nothing), and whether it is contiguous."""
    strides = tuple(s for s, n in zip(t.stride(), t.shape) if n != 1)
    return strides, t.is_contiguous()


@dataclasses.dataclass
class Rule:
    strict: bool
    rtol: float = 0.0
    atol: float = 0.0
    by_dtype: bool = False
    judged: bool = False

    def value(self, name: str, want: Any, have: Any) -> str | None:
        """How one value differs, by the call's tolerance."""
        rtol, atol = self.rtol, self.atol
        if self.by_dtype and isinstance(want, torch.Tensor):
            rtol = tolerance(want.dtype)
        what, _, _ = compared(want, have, rtol, atol, judged=self.judged)
        return None if what is None else f"{name} {_worded(what)}"

    def differs(self, r: Outcome, c: Outcome, given_r, given_c, ground) -> str | None:
        """How the compiled side's call differs from the reference's."""
        if r.raised is not None or c.raised is not None:
            mine = f"raised {type(c.raised).__name__}: {str(c.raised)[:200]}"
            theirs = f"raised {type(r.raised).__name__}: {str(r.raised)[:200]}"
            if c.raised is None:
                return f"it returned, and {WRITTEN} {theirs}"
            if r.raised is None:
                return f"it {mine}, and {WRITTEN} returned"
            if type(r.raised) is not type(c.raised):
                return f"it {mine}, and {WRITTEN} {theirs}"
            return None
        if [n for n, _ in r.leaves] != [n for n, _ in c.leaves]:
            return f"it returned {[n for n, _ in c.leaves][:6]}, and {WRITTEN} {[n for n, _ in r.leaves][:6]}"
        names = [n for n, _ in r.leaves]
        for k, ((name, want), (_, have)) in enumerate(zip(r.leaves, c.leaves)):
            if isinstance(want, torch.Tensor) and isinstance(have, torch.Tensor):
                what = self.value(name, r.kept[k], have.detach())
            else:
                what = self.value(name, want, have)
            if what is not None:
                return what
            if not isinstance(want, torch.Tensor):
                continue
            if have.requires_grad != want.requires_grad:
                does = ("does not require grad", "requires grad")
                return f"{name} {does[have.requires_grad]}, and {WRITTEN}'s {does[want.requires_grad]}"
            if _laid(have) != _laid(want):
                flat = ("contiguous", "not contiguous")
                return f"{name} has strides {tuple(have.stride())} ({flat[not have.is_contiguous()]}), and {WRITTEN}'s has strides {tuple(want.stride())} ({flat[not want.is_contiguous()]})"
            for what, mine, theirs in (
                ("a leaf", have.is_leaf, want.is_leaf),
                ("without a grad_fn", have.grad_fn is None, want.grad_fn is None),
                ("an inference tensor", have.is_inference(), want.is_inference()),
            ):
                if mine != theirs:
                    no = ("is not", "is")
                    return f"{name} {no[mine]} {what}, and {WRITTEN}'s {no[theirs]}"
            if r.places[k] != c.places[k]:
                return f"{name} is {state.said(c.places[k], ground, names)}, and {WRITTEN}'s is {state.said(r.places[k], ground, names)}"
        pairs = zip(_tensors(*given_r), _tensors(*given_c), r.moved, c.moved)
        for k, (want, have, was, now) in enumerate(pairs):
            what = self.value(f"tensor argument {k} after the call", want, have)
            if what is None and self.counter(was, now, False):
                what = f"the version counter of tensor argument {k} moved by {now}, and by {was} as written"
            if what is not None:
                return what
        for k, what in enumerate(state.MODES):
            if c.behind[k] != r.behind[k]:
                return f"it left {what} {c.behind[k]}, and {WRITTEN} leaves it {r.behind[k]}"
        if r.counts != c.counts:
            mine, theirs = c.counts or {}, r.counts or {}
            key = next(k for k in {**theirs, **mine} if mine.get(k) != theirs.get(k))
            return f"the hook on {key!r} ran {mine.get(key, 0)} time(s) in the call, and {theirs.get(key, 0)} as written"
        return None

    def counter(self, was: int | None, now: int | None, written: bool) -> bool:
        """Whether a version counter moved otherwise than as written. Under
        a list that lowers only a write to a tensor the program as written
        left alone counts (``written``: it changed the tensor's storage):
        a lowering does not keep how often a tensor is written."""
        if was is None or now is None:
            return False
        if self.strict:
            return was != now
        return now != 0 and was == 0 and not written

    def autograd(self, ground: Ground, flags: list, grads: list) -> str | None:
        """How the autograd state of the program's tensors behind the
        compiled side's calls differs from that behind the reference's
        (``flags``, ``grads``: ``Ground.flags`` and ``.grads`` then)."""
        now = zip(
            ground.names, ground.own, flags, ground.flags(), grads, ground.grads()
        )
        for name, own, was, has, want, have in now:
            if not own:
                continue
            if was != has:
                does = ("does not require grad", "requires grad")
                fn = ("without", "with")
                return f"{name} {does[has[0]]} ({fn[has[1]]} a grad_fn) after the call, and as written it {does[was[0]]} ({fn[was[1]]} one)"
            if want is have:
                continue
            if want is None or have is None:
                kind = ("a tensor", "None")
                return f"{name}.grad is {kind[have is None]} after the call, and as written {kind[want is None]}"
            what = self.value(f"{name}.grad after the call", want, have)
            if what is not None:
                return what
        return None

    def bound(self, ground: Ground, r: dict, c: dict) -> str | None:
        """How what the holders hold behind the compiled side's calls
        differs from what they held behind the reference's."""
        for key in {**r, **c}:
            if not ground.own_holders[key[0]]:
                continue
            name = f"{ground.holders[key[0]][0]}[{key[1]!r}]"
            if key not in r or key not in c:
                does = ("was left as it was", "was written")
                return f"{name} {does[key in c]}, and by {WRITTEN} it {does[key in r]}"
            want, have = r[key], c[key]
            if want is _GONE or have is _GONE:
                if want is not have:
                    does = ("is there", "is gone")
                    return f"{name} {does[have is _GONE]} after the call, and as written it {does[want is _GONE]}"
                continue
            if isinstance(want, torch.Tensor) or isinstance(have, torch.Tensor):
                both = isinstance(want, torch.Tensor) and isinstance(have, torch.Tensor)
                what = self.value(f"{name} after the call", want, have)
                if what is None and both and want.layout == torch.strided:
                    if _laid(want) != _laid(have):
                        what = f"{name} after the call has strides {tuple(have.stride())}, and as written {tuple(want.stride())}"
                if what is not None:
                    return what
            elif isinstance(want, (int, float, complex, str, bytes, bool, type(None))):
                if type(want) is not type(have) or (want != have and want == want):
                    return f"{name} is {have!r} after the call, and as written {want!r}"
            elif type(want) is not type(have):
                return f"{name} is a {type(have).__name__} after the call, and as written a {type(want).__name__}"
        return None
