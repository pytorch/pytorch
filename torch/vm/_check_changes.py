# mypy: allow-untyped-defs
"""The changes torch.vm.check makes to a program after warm-up
(torch/vm/_check.py has the call; ``python -m torch.vm check`` the page).

A change is a context manager made by calling it: inside, the program is
in the changed state, and behind it the change has put back what it
replaced (objects, hooks, modes). What it wrote INTO a tensor of the
program it need not put back: the call restores the bytes and the version
counter of every tensor it found, behind every change.

``Change(name, says, apply)``: a change of the standard list. ``apply``
is called with the call's ``World`` and may set, for the calls made under
it: ``world.arguments`` (a function of the fresh ``(args, kwargs)`` of a
call that returns those to use, for both sides), ``world.around`` (makes
the context manager each side's call runs under), ``world.between`` (run
in front of every call of the compiled side), ``world.reuse`` (each side has one set of
argument tensors, overwritten in place for every call), ``world.shape``
(the ``shape=`` hint ``inputs`` is asked with), ``world.block`` (how many
calls a side makes back to back before anything is read) and
``world.counts`` (returns counters that both sides must move alike).
``NotApplicable(why)`` raised when it is entered, or by one of those,
makes the row "not applicable".

A user's change is any callable that returns a context manager; it is
called with the model (the first module found or given) if it takes an
argument. ``CHANGES`` is the standard list, in the order it runs.
"""

import collections
import contextlib
import copy
import dataclasses
import gc
from collections.abc import Callable
from typing import Any

import torch


class NotApplicable(Exception):
    """A change that says nothing about this program, and why."""


@dataclasses.dataclass(frozen=True)
class Change:
    name: str
    says: str
    apply: Callable = dataclasses.field(repr=False, compare=False)
    # Whether the program's own answer should be another under it.
    moves: bool = False

    def __call__(self, world: Any) -> Any:
        return self.apply(world)


class World:
    """What a change acts on: see the module."""

    def __init__(self, compiled, reference, modules, passes, calls, shaped) -> None:
        self.compiled, self.reference = compiled, reference
        self.modules: list[torch.nn.Module] = modules
        self.passes, self.calls, self.shaped = passes, calls, shaped
        self.first: Any = None
        self.device = torch.device("cpu")
        # How many calls warm a second compiled function up.
        self.warm = 30
        self.reset()

    @property
    def model(self) -> torch.nn.Module | None:
        return self.modules[0] if self.modules else None

    def reset(self) -> None:
        self.arguments: Callable | None = None
        self.around: Callable | None = None
        self.between: Callable | None = None
        self.counts: Callable | None = None
        self.reuse = False
        self.shape: tuple[int, ...] | None = None
        self.block = 1

    def need(self) -> list[torch.nn.Module]:
        if not self.modules:
            raise NotApplicable(
                "no module was found in what the compiled function holds: give model="
            )
        return self.modules

    def every(self) -> list[torch.nn.Module]:
        seen: dict[int, torch.nn.Module] = {}
        for top in self.need():
            for m in top.modules():
                seen.setdefault(id(m), m)
        return list(seen.values())

    def parameters(self) -> list[tuple[torch.nn.Module, str, torch.nn.Parameter]]:
        return [
            (m, n, p)
            for m in self.every()
            for n, p in m._parameters.items()
            if p is not None
        ]

    def buffers(self) -> list[tuple[torch.nn.Module, str, torch.Tensor]]:
        return [
            (m, n, b)
            for m in self.every()
            for n, b in m._buffers.items()
            if b is not None
        ]


def _once(held: list[tuple[Any, str, torch.Tensor]]) -> list[torch.Tensor]:
    return list({id(t): t for _, _, t in held}.values())


def _floating(world: World) -> list[torch.Tensor]:
    out = [p for p in _once(world.parameters()) if p.is_floating_point() and p.numel()]
    if not out:
        raise NotApplicable("the model has no floating point parameter")
    return out


@contextlib.contextmanager
def _weight_in_place(world):
    with torch.no_grad():
        for p in _floating(world):
            p.mul_(1.03125)
    yield


@contextlib.contextmanager
def _weight_data(world):
    for p in _floating(world):
        p.data.mul_(0.96875)
    yield


@contextlib.contextmanager
def _parameter_replaced(world):
    held = world.parameters()
    if not held:
        raise NotApplicable("the model has no parameter")
    new = {}
    for p in _once(held):
        value = p.detach().clone()
        if p.is_floating_point():
            value *= 1.0625
        new[id(p)] = torch.nn.Parameter(value, requires_grad=p.requires_grad)
    try:
        for m, n, p in held:
            setattr(m, n, new[id(p)])
        yield
    finally:
        for m, n, p in held:
            setattr(m, n, p)


@contextlib.contextmanager
def _load_state_dict(world):
    for top in world.need():
        state = {
            k: v * 1.015625 if v.is_floating_point() else v.clone()
            for k, v in top.state_dict().items()
        }
        if not state:
            raise NotApplicable("the model's state dict is empty")
        top.load_state_dict(state)
    yield


@contextlib.contextmanager
def _requires_grad_off(world):
    p = next((p for p in _once(world.parameters()) if p.requires_grad), None)
    if p is None:
        raise NotApplicable("no parameter of the model requires grad")
    p.requires_grad_(False)
    try:
        yield
    finally:
        p.requires_grad_(True)


@contextlib.contextmanager
def _buffer_replaced(world):
    held = world.buffers()
    if not held:
        raise NotApplicable("the model has no buffer")
    with torch.no_grad():
        new = {
            id(b): b + 0.5 if b.is_floating_point() else b.clone() for b in _once(held)
        }
    try:
        for m, n, b in held:
            setattr(m, n, new[id(b)])
        yield
    finally:
        for m, n, b in held:
            setattr(m, n, b)


def _hooked(pre: bool) -> Callable:
    @contextlib.contextmanager
    def change(world):
        counts: collections.Counter = collections.Counter()
        handles = []
        try:
            for top in world.need():
                for name, m in top.named_modules():

                    def hook(module, *rest, _key=name or type(top).__name__):
                        counts[_key] += 1

                    register = (
                        m.register_forward_pre_hook if pre else m.register_forward_hook
                    )
                    handles.append(register(hook))
            world.counts = lambda: dict(counts)
            yield
        finally:
            for h in handles:
                h.remove()

    return change


def _shapes(m: torch.nn.Module) -> list[Any]:
    return [(k, tuple(v.shape), v.dtype) for k, v in m.state_dict().items()]


@contextlib.contextmanager
def _modules_swapped(world):
    for parent in world.every():
        kids = [(n, c) for n, c in parent._modules.items() if c is not None]
        for i, (a_name, a) in enumerate(kids):
            for b_name, b in kids[i + 1 :]:
                if type(a) is type(b) and a is not b and _shapes(a):
                    if _shapes(a) == _shapes(b):
                        try:
                            setattr(parent, a_name, b)
                            setattr(parent, b_name, a)
                            yield
                        finally:
                            setattr(parent, a_name, a)
                            setattr(parent, b_name, b)
                        return
    raise NotApplicable(
        "no two sibling submodules of one class with state of equal shapes"
    )


@contextlib.contextmanager
def _module_replaced(world):
    for parent in world.every():
        for name, child in parent._modules.items():
            if child is not None and any(p is not None for p in child.parameters()):
                try:
                    setattr(parent, name, copy.deepcopy(child))
                    yield
                finally:
                    setattr(parent, name, child)
                return
    raise NotApplicable("the model has no submodule with parameters")


@contextlib.contextmanager
def _train_eval(world):
    flags = [(m, m.training) for m in world.every()]
    to = not world.need()[0].training
    try:
        for top in world.need():
            top.train(to)
        yield
    finally:
        for m, was in flags:
            m.training = was


@contextlib.contextmanager
def _half_float(world):
    params, buffers = world.parameters(), world.buffers()
    floating = [t for t in _once(params + buffers) if t.is_floating_point()]
    if not floating or any(t.dtype != torch.float32 for t in floating):
        raise NotApplicable("the model's floating point tensors are not all float32")
    data = [(p, p.data) for p in _once(params)]
    try:
        for top in world.need():
            top.half()
        for top in world.need():
            top.float()
        yield
    finally:
        for p, was in data:
            p.data = was
        for m, n, b in buffers:
            m._buffers[n] = b


def _first_shape(world: World) -> tuple[int, ...]:
    if not world.shaped:
        raise NotApplicable(
            "inputs takes no shape= (def inputs(i, shape=None)) and no shapes= was given"
        )
    if world.first is None or not len(world.first):
        raise NotApplicable("no argument of a call is a tensor with a dimension")
    return tuple(world.first)


def _other_size(n: int) -> int:
    return n // 2 if n > 1 else 2


@contextlib.contextmanager
def _batch_size(world):
    shape = _first_shape(world)
    world.shape = (_other_size(shape[0]), *shape[1:])
    yield


@contextlib.contextmanager
def _length(world):
    shape = _first_shape(world)
    if len(shape) < 2:
        raise NotApplicable("the first tensor argument has one dimension")
    world.shape = (*shape[:-1], _other_size(shape[-1]))
    yield


def shaped(shape: Any) -> Change:
    """The change for one of the caller's ``shapes=``."""
    shape = tuple(shape)

    @contextlib.contextmanager
    def change(world):
        world.shape = shape
        yield

    return Change(
        f"shape {shape}", f"inputs is asked for arguments with shape={shape}", change
    )


def _first(fits: Callable, make: Callable, why: str) -> Callable:
    """A function of (args, kwargs) that puts ``make(t)`` in the place of
    the first tensor argument that ``fits``."""

    def arguments(args, kwargs):
        done = []

        def one(a):
            if done or not isinstance(a, torch.Tensor) or a.requires_grad:
                return a
            if a.layout != torch.strided or not fits(a):
                return a
            done.append(a)
            return make(a)

        args = [one(a) for a in args]
        kwargs = {k: one(v) for k, v in kwargs.items()}
        if not done:
            raise NotApplicable(why)
        return args, kwargs

    return arguments


@contextlib.contextmanager
def _non_contiguous(world):
    world.arguments = _first(
        lambda a: a.numel() > 1,
        lambda a: torch.stack([a, a], dim=-1).select(-1, 0),
        "no argument is a tensor of more than one element",
    )
    yield


@contextlib.contextmanager
def _integer_input(world):
    world.arguments = _first(
        lambda a: a.is_floating_point(),
        lambda a: a.to(torch.int64),
        "no argument is a floating point tensor",
    )
    yield


@contextlib.contextmanager
def _input_overwritten(world):
    world.reuse = True
    yield


@contextlib.contextmanager
def _no_grad(world):
    world.around = torch.no_grad if torch.is_grad_enabled() else torch.enable_grad
    yield


@contextlib.contextmanager
def _inference_mode(world):
    if torch.is_inference_mode_enabled():
        raise NotApplicable("the caller is in inference mode already")
    world.around = torch.inference_mode
    yield


@contextlib.contextmanager
def _autocast(world):
    kind = "cuda" if world.device.type == "cuda" else "cpu"
    to = not torch.is_autocast_enabled(kind)
    dtype = torch.float16 if kind == "cuda" else torch.bfloat16
    world.around = lambda: torch.autocast(kind, dtype=dtype, enabled=to)
    yield


def _small(x):
    return (x * 2.0 + 1.0).sin().sum()


@contextlib.contextmanager
def _second_function(world):
    # The list's cfg passes and torch.vm's own block passes: a block pass
    # of the caller's is written for the program's graphs.
    own = [
        p
        for p in world.passes
        if torch.vm.kind(p) == "cfg"
        or getattr(p, "__module__", type(p).__module__) == "torch.vm.passes"
    ]
    other = torch.vm(_small, passes=own)
    x = torch.linspace(0.0, 1.0, 16, device=world.device)
    for _ in range(world.warm):
        other(x)
    world.between = lambda: other(x)
    yield


@contextlib.contextmanager
def _gc_between(world):
    world.between = gc.collect
    yield


@contextlib.contextmanager
def _back_to_back(world):
    world.block = world.calls
    yield


CHANGES: tuple[Change, ...] = (
    Change(
        "weight_in_place",
        "every floating point parameter is multiplied in place (version counters move)",
        _weight_in_place,
        moves=True,
    ),
    Change(
        "weight_data",
        "every floating point parameter is written through .data (no counter moves)",
        _weight_data,
        moves=True,
    ),
    Change(
        "parameter_replaced",
        "every Parameter is replaced by a new one of its shape with other values",
        _parameter_replaced,
        moves=True,
    ),
    Change(
        "load_state_dict",
        "load_state_dict of the model's state with every floating point entry scaled",
        _load_state_dict,
        moves=True,
    ),
    Change(
        "requires_grad_off",
        "requires_grad_(False) on the first parameter that requires grad",
        _requires_grad_off,
    ),
    Change(
        "buffer_replaced",
        "every buffer is replaced by a new tensor (floating point ones with other values)",
        _buffer_replaced,
        moves=True,
    ),
    Change(
        "forward_hook",
        "a forward hook on every module, registered now: both sides must call each as often",
        _hooked(False),
    ),
    Change(
        "forward_pre_hook",
        "a forward pre-hook on every module, registered now, counted likewise",
        _hooked(True),
    ),
    Change(
        "modules_swapped",
        "two sibling submodules of one class and equal state shapes change places",
        _modules_swapped,
    ),
    Change(
        "module_replaced",
        "the first submodule with parameters is replaced by a deep copy of itself",
        _module_replaced,
    ),
    Change(
        "train_eval",
        "the calls run in the other of train() and eval(); then the model is put back",
        _train_eval,
    ),
    Change(
        "half_float",
        "half() then float(): float32 weights rounded through float16, in new memory",
        _half_float,
    ),
    Change(
        "batch_size",
        "another first dimension of the first tensor argument (inputs(i, shape=))",
        _batch_size,
    ),
    Change(
        "length",
        "another last dimension of the first tensor argument (inputs(i, shape=))",
        _length,
    ),
    Change(
        "non_contiguous",
        "the first tensor argument is handed over with equal values and other strides",
        _non_contiguous,
    ),
    Change(
        "input_overwritten",
        "each side keeps one set of argument tensors and overwrites it for every call",
        _input_overwritten,
    ),
    Change(
        "integer_input",
        "the first floating point argument is handed over as int64",
        _integer_input,
    ),
    Change(
        "no_grad",
        "the calls run under torch.no_grad() (torch.enable_grad() where grad mode is off)",
        _no_grad,
    ),
    Change(
        "inference_mode", "the calls run under torch.inference_mode()", _inference_mode
    ),
    Change(
        "autocast",
        "the calls run under torch.autocast (switched off where it is on)",
        _autocast,
    ),
    Change(
        "second_function",
        "a second function is compiled (the list without the caller's block passes), warmed up, and called between the calls",
        _second_function,
    ),
    Change("gc_between", "gc.collect() between the calls", _gc_between),
    Change(
        "back_to_back",
        "each side makes all its calls back to back; every result is read after the last",
        _back_to_back,
    ),
)
