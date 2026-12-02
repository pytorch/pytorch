# mypy: allow-untyped-defs
"""What torch.vm.check (torch/vm/_check.py) runs the two forms of a program
on: the program's own tensors, found once, put back between the two.

Interface
  ``holds(fn)``: what a callable holds, as (name, object): the cells of its
  closure, its defaults, the object a method is bound to, the parts of a
  ``functools.partial``, the globals its code names; of a function from
  ``torch.vm`` those of the function it was made from. Functions among them
  are followed three deep.
  ``find(roots)``: a ``Found``: the modules and the strided tensors those
  objects lead to through modules (parameters, buffers, attributes), dicts,
  lists, tuples, sets and the attributes of plain objects, each once, with
  a name that says the way. Nothing of the program is called: only
  ``__dict__`` and ``__slots__`` are read.
  ``Ground(found)``: ``take()`` copies every storage of those tensors
  aside with the tensors' version counters, whether each requires grad or
  has a grad_fn, which tensor its ``.grad`` is, and what every dict, list
  and object on the way holds, by object (``Snap``); ``put(snap)`` writes
  the bytes back, sets the counters to what they were, detaches a tensor
  that got a grad_fn, puts ``requires_grad`` and ``.grad`` back and gives
  every such holder its items again; ``moved(snap)`` says which storages hold other
  bytes and by how much each counter moved, ``rebound(snap)`` which items
  of the holders are other objects. The copies go through a tensor of the
  ground's own over each storage, so no counter of the program's moves by
  them.
  ``Outcome`` and ``ran(fn, args, kwargs, around)``: one call and what it
  left: the exception or the result's leaves (``leaves``), the thread's
  grad mode, inference mode and autocast state before and behind it.
  ``where(t, arguments, ground, earlier)``: where a result is.

May not assume: that this is all of a program's state. What is put back
is what the walk reaches: not a set or a deque, not what a function of the
program holds beyond three deep, not what lives behind C code.

Costs: one copy of every tensor of the program per ``Snap``; ``moved`` is
one pass over all of them.
"""

import collections
import dataclasses
import functools
import types
from collections.abc import Callable
from typing import Any

import torch


LIMIT = 200_000
_ATOMS = (
    str,
    bytes,
    bytearray,
    int,
    float,
    complex,
    type(None),
    type,
    types.ModuleType,
    types.BuiltinFunctionType,
    types.FunctionType,
    types.MethodType,
    types.CodeType,
    torch.dtype,
    torch.device,
    torch.Size,
)
_MODULE_OWN = ("_parameters", "_buffers", "_modules")
_FUNCTIONS = (types.FunctionType, types.MethodType, functools.partial)


def holds(fn: Any) -> list[tuple[str, Any]]:
    """See the module."""
    out: list[tuple[str, Any]] = []
    seen: set[int] = set()

    def of(f: Any, depth: int) -> None:
        if depth > 3 or id(f) in seen:
            return
        seen.add(id(f))
        program = getattr(f, "__vm_program__", None)
        if getattr(program, "fn", None) is not None:
            return of(program.fn, depth)
        if isinstance(f, functools.partial):
            of(f.func, depth + 1)
            out.extend((f"argument {k}", a) for k, a in enumerate(f.args))
            out.extend(f.keywords.items())
            return
        bound = getattr(f, "__self__", None)
        if bound is not None and not isinstance(bound, types.ModuleType):
            out.append((type(bound).__name__, bound))
            f = getattr(f, "__func__", f)
        if getattr(f, "__wrapped__", None) is not None:
            of(f.__wrapped__, depth + 1)
        code = getattr(f, "__code__", None)
        if not isinstance(f, types.FunctionType) or code is None:
            if bound is None and not isinstance(f, _ATOMS):
                out.append((type(f).__name__, f))
            return
        named = []
        for name, cell in zip(code.co_freevars, f.__closure__ or ()):
            try:
                named.append((name, cell.cell_contents))
            except ValueError:
                continue
        named += [(n, f.__globals__[n]) for n in code.co_names if n in f.__globals__]
        named += [(f"default {k}", v) for k, v in enumerate(f.__defaults__ or ())]
        named += list((f.__kwdefaults__ or {}).items())
        for name, value in named:
            if isinstance(value, _FUNCTIONS):
                of(value, depth + 1)
            elif not isinstance(value, _ATOMS):
                out.append((name, value))

    of(fn, 0)
    return out


@dataclasses.dataclass
class Found:
    """See the module. ``modules``: those no other found module holds."""

    tensors: list[torch.Tensor] = dataclasses.field(default_factory=list)
    names: list[str] = dataclasses.field(default_factory=list)
    modules: list[torch.nn.Module] = dataclasses.field(default_factory=list)
    # The dicts and lists on the way (an object's own dict among them).
    holders: list[tuple[str, Any]] = dataclasses.field(default_factory=list)
    cut: bool = False


def find(roots: list[tuple[str, Any]]) -> Found:
    """See the module."""
    found = Found()
    seen: set[int] = set()
    # (name, object, inside a module); the objects stay alive in ``roots``.
    todo = collections.deque((name, obj, False) for name, obj in roots)
    while todo:
        name, obj, inside = todo.popleft()
        if id(obj) in seen or isinstance(obj, _ATOMS):
            continue
        seen.add(id(obj))
        if len(seen) > LIMIT:
            found.cut = True
            break
        if isinstance(obj, torch.Tensor):
            if obj.layout == torch.strided and not obj.is_meta:
                found.tensors.append(obj)
                found.names.append(name)
                if obj.is_leaf and obj.requires_grad and obj.grad is not None:
                    todo.append((f"{name}.grad", obj.grad, inside))
        elif isinstance(obj, torch.nn.Module):
            if not inside:
                found.modules.append(obj)
            found.holders.append((name, vars(obj)))
            for own in _MODULE_OWN:
                found.holders.append((f"{name}.{own}", vars(obj)[own]))
                for key, value in vars(obj)[own].items():
                    todo.append((f"{name}.{key}", value, True))
            for key, value in vars(obj).items():
                if key not in _MODULE_OWN and not key.startswith(("_forward", "_back")):
                    todo.append((f"{name}.{key}", value, True))
        elif isinstance(obj, dict):
            found.holders.append((name, obj))
            for k, (key, value) in enumerate(obj.items()):
                said = repr(key) if isinstance(key, (str, int)) else f"key {k}"
                todo.append((f"{name}[{said}]", value, inside))
        elif isinstance(obj, (list, tuple, set, frozenset, collections.deque)):
            if isinstance(obj, list):
                found.holders.append((name, obj))
            for k, value in enumerate(obj):
                todo.append((f"{name}[{k}]", value, inside))
        else:
            own = getattr(obj, "__dict__", None)
            if isinstance(own, dict):
                found.holders.append((name, own))
                for key, value in own.items():
                    todo.append((f"{name}.{key}", value, inside))
            for cls in type(obj).__mro__:
                slots = vars(cls).get("__slots__", ())
                for key in (slots,) if isinstance(slots, str) else slots:
                    try:
                        todo.append((f"{name}.{key}", getattr(obj, key), inside))
                    except AttributeError:
                        continue
    return found


def whole(t: torch.Tensor) -> torch.Tensor:
    """The bytes of the storage ``t`` is in, as a tensor of its own."""
    storage = t.untyped_storage()
    flat = torch.empty(0, dtype=torch.uint8, device=t.device)
    return flat.set_(storage, 0, (storage.nbytes(),), (1,))


def over(buffer: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``t`` as it lies in a copy of its storage's bytes."""
    view = torch.empty(0, dtype=t.dtype, device=t.device)
    return view.set_(buffer.untyped_storage(), t.storage_offset(), t.shape, t.stride())


@dataclasses.dataclass
class Snap:
    aside: list[torch.Tensor]
    versions: tuple[int, ...] = ()
    held: list[Any] = dataclasses.field(default_factory=list)
    flags: list[tuple[bool, bool]] = dataclasses.field(default_factory=list)
    grads: list[Any] = dataclasses.field(default_factory=list)


_GONE = object()


def _items(holder: Any) -> Any:
    return holder.items() if isinstance(holder, dict) else enumerate(holder)


class Ground:
    """See the module."""

    def __init__(self, found: Found) -> None:
        self.tensors, self.names = found.tensors, found.names
        self.flats: list[torch.Tensor] = []
        self.storage: list[int] = []
        index: dict[int, int] = {}
        with torch.no_grad():
            for t in self.tensors:
                key = t.untyped_storage()._cdata
                if key not in index:
                    index[key] = len(self.flats)
                    self.flats.append(whole(t))
                self.storage.append(index[key])
        self.index = index
        self.counted = tuple(t for t in self.tensors if not t.is_inference())
        self.counted_names = [
            n for n, t in zip(self.names, self.tensors) if not t.is_inference()
        ]
        self.counted_storage = [
            j for j, t in zip(self.storage, self.tensors) if not t.is_inference()
        ]
        self.holders = found.holders
        # Which tensors, counted tensors and holders are the program's (the
        # caller says: torch/vm/_check.py ``grounded``); all, until then.
        self.own = [True] * len(self.tensors)
        self.own_counted = [True] * len(self.counted)
        self.own_holders = [True] * len(self.holders)

    def nbytes(self) -> int:
        return sum(f.numel() for f in self.flats)

    def take(self, into: Snap | None = None) -> Snap:
        with torch.no_grad():
            snap = into or Snap([torch.empty_like(f) for f in self.flats])
            for a, f in zip(snap.aside, self.flats):
                a.copy_(f)
        snap.versions = tuple(t._version for t in self.counted)
        snap.held = [
            dict(h) if isinstance(h, dict) else list(h) for _, h in self.holders
        ]
        snap.flags, snap.grads = self.flags(), self.grads()
        return snap

    def flags(self) -> list[tuple[bool, bool]]:
        """Per tensor: whether it requires grad, and whether it has a
        grad_fn (a write under grad mode gives a buffer one)."""
        return [(t.requires_grad, t.grad_fn is not None) for t in self.tensors]

    def grads(self) -> list[Any]:
        """Per tensor: what its ``.grad`` is (None for one that has none)."""
        return [t.grad if t.is_leaf and t.requires_grad else None for t in self.tensors]

    def put(self, snap: Snap, only: Any = None) -> None:
        with torch.no_grad():
            for j, (a, f) in enumerate(zip(snap.aside, self.flats)):
                if only is None or j in only:
                    f.copy_(a)
        if self.counted:
            torch._C._autograd._unsafe_set_version_counter(self.counted, snap.versions)
        for t, (needs, made), grad in zip(self.tensors, snap.flags, snap.grads):
            if not made and t.grad_fn is not None:
                try:
                    t.detach_()
                except RuntimeError:
                    # (A view cannot be detached in place: it stays.)
                    continue
            if t.requires_grad != needs and t.grad_fn is None:
                t.requires_grad_(needs)
            if t.is_leaf and t.requires_grad and t.grad is not grad:
                t.grad = grad
        for (_, h), was in zip(self.holders, snap.held):
            if isinstance(h, dict):
                if len(h) != len(was) or any(
                    h.get(k, _GONE) is not v for k, v in was.items()
                ):
                    h.clear()
                    h.update(was)
            elif len(h) != len(was) or any(a is not b for a, b in zip(h, was)):
                h[:] = was

    def rebound(self, snap: Snap) -> dict[tuple[int, Any], Any]:
        """(holder, key or index) -> what it holds now, for every item of a
        holder that is another object than in ``snap`` (``_GONE``: none)."""
        out: dict[tuple[int, Any], Any] = {}
        for j, ((_, h), was) in enumerate(zip(self.holders, snap.held)):
            if isinstance(h, dict):
                for key in h.keys() | was.keys():
                    now = h.get(key, _GONE)
                    if now is not was.get(key, _GONE):
                        out[(j, key)] = now
            else:
                for k in range(max(len(h), len(was))):
                    now = h[k] if k < len(h) else _GONE
                    if now is not (was[k] if k < len(was) else _GONE):
                        out[(j, k)] = now
        return out

    def moved(self, snap: Snap) -> tuple[set[int], list[int]]:
        other = {
            j
            for j, (a, f) in enumerate(zip(snap.aside, self.flats))
            if not torch.equal(a, f)
        }
        return other, [t._version - v for t, v in zip(self.counted, snap.versions)]

    def within(self, j: int) -> list[int]:
        """The tensors of storage ``j``, by place."""
        return [k for k, s in enumerate(self.storage) if s == j]


def modes() -> tuple[Any, ...]:
    """The thread's grad mode, inference mode and autocast state."""
    return (
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        torch.is_autocast_enabled("cpu"),
        torch.get_autocast_dtype("cpu"),
        torch.is_autocast_enabled("cuda"),
        torch.get_autocast_dtype("cuda"),
    )


MODES = (
    "grad mode",
    "inference mode",
    "autocast on the CPU",
    "the autocast dtype of the CPU",
    "autocast on CUDA",
    "the autocast dtype of CUDA",
)


def generators(put: Any = None) -> Any:
    """The state of torch's default generators (of CUDA's once CUDA is in
    use); with ``put``, sets them to it."""
    cuda = torch.cuda.is_initialized()
    if put is None:
        return torch.get_rng_state(), torch.cuda.get_rng_state_all() if cuda else None
    torch.set_rng_state(put[0])
    if put[1] is not None and cuda:
        torch.cuda.set_rng_state_all(put[1])
    return put


def drawn(a: Any, b: Any) -> bool:
    """Whether two states of the generators differ."""
    if not torch.equal(a[0], b[0]):
        return True
    if a[1] is None or b[1] is None:
        return (a[1] is None) != (b[1] is None)
    return any(not torch.equal(x, y) for x, y in zip(a[1], b[1]))


def leaves(value: Any, name: str = "result", depth: int = 0) -> list[tuple[str, Any]]:
    """What a call handed back, flat: (name, tensor), and for a container
    or an object a line that says its type and what it holds."""
    if isinstance(value, torch.Tensor) or depth > 6:
        return [(name, value)]
    if isinstance(value, dict):
        out = [(name, f"{type(value).__name__} with keys {list(value)!r}")]
        for key, item in value.items():
            out += leaves(item, f"{name}[{key!r}]", depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        out = [(name, f"{type(value).__name__} of {len(value)}")]
        for k, item in enumerate(value):
            out += leaves(item, f"{name}[{k}]", depth + 1)
        return out
    if isinstance(value, (int, float, complex, str, bytes, bool, type(None))):
        return [(name, value)]
    own = getattr(value, "__dict__", None)
    out = [(name, f"a {type(value).__name__}")]
    if isinstance(own, dict) and not isinstance(value, (type, types.ModuleType)):
        for key, item in own.items():
            out += leaves(item, f"{name}.{key}", depth + 1)
    return out


@dataclasses.dataclass
class Outcome:
    """One call: see the module. ``kept``: a copy of every tensor leaf,
    taken as the call returned."""

    raised: BaseException | None = None
    leaves: list[tuple[str, Any]] = dataclasses.field(default_factory=list)
    kept: list[Any] = dataclasses.field(default_factory=list)
    places: list[Any] = dataclasses.field(default_factory=list)
    before: tuple[Any, ...] = ()
    behind: tuple[Any, ...] = ()
    counts: Any = None
    runs: int = 0
    # By how much the version counter of each tensor argument moved.
    moved: list[Any] = dataclasses.field(default_factory=list)


def ran(fn: Callable, args: Any, kwargs: Any, around: Any) -> Outcome:
    """Calls ``fn`` under ``around()`` (a context manager, or None)."""
    out = Outcome(before=modes())
    try:
        if around is None:
            value = fn(*args, **kwargs)
        else:
            with around():
                value = fn(*args, **kwargs)
        out.leaves = leaves(value)
    except Exception as e:
        out.raised = e
    out.behind = modes()
    if out.behind != out.before:
        torch.set_grad_enabled(out.before[0])
    return out


def where(
    t: Any, arguments: list[Any], ground: Ground, earlier: list[Any]
) -> tuple[Any, ...] | None:
    """Where a result is: an argument itself, in an argument's storage, a
    tensor of the program's itself, in one's storage, in an earlier
    result's, or None for memory of its own."""
    if not isinstance(t, torch.Tensor) or t.layout != torch.strided:
        return None
    for k, a in enumerate(arguments):
        if a is t:
            return ("argument", k)
    for k, a in enumerate(ground.tensors):
        if a is t:
            return ("the program's", k)
    storage = t.untyped_storage()._cdata
    at = (t.storage_offset(), tuple(t.stride()))
    for k, a in enumerate(arguments):
        if isinstance(a, torch.Tensor) and a.layout == torch.strided:
            if a.untyped_storage()._cdata == storage:
                return ("in argument", k, *at)
    if storage in ground.index:
        return ("in the program's", ground.within(ground.index[storage])[0], *at)
    for k, a in enumerate(earlier):
        if isinstance(a, torch.Tensor) and a.layout == torch.strided:
            if a is not t and a.untyped_storage()._cdata == storage:
                return ("in result", k, *at)
    return None


def said(at: Any, ground: Ground, names: list[str]) -> str:
    if at is None:
        return "memory of its own"
    if at[0] == "argument":
        return f"argument {at[1]} itself"
    if at[0] == "the program's":
        return f"{ground.names[at[1]]} itself"
    if at[0] == "in argument":
        what = f"argument {at[1]}"
    elif at[0] == "in the program's":
        what = ground.names[at[1]]
    else:
        what = names[at[1]]
    return f"in the storage of {what} at offset {at[2]} with strides {at[3]}"
