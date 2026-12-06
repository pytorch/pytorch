"""What the modules of ``torch.vm.library`` share: how a parameter's range
is checked, how a pass says what it did and what it left, and how a kernel
gets into a graph.

A kernel goes in two checks deep.

1. ``launch_checked``: before a pass puts an operator in, the operator's kernel is
   launched once on tensors the pass makes itself, of exactly the shapes,
   dtype and device the graph has for it and with the pass's parameters,
   and compared with the operators it stands for. A combination the kernel
   does not compute (or does not launch for) leaves the nodes as they are,
   with a row in ``torch.vm.explain``. One comparison per combination and
   process; the program's tensors are not read and its generators are not
   drawn from.
2. ``swap``: the kernel is then handed to ``vm.swap_checked``, which
   compares it with the nodes it replaces on the traced run's own values,
   wherever those can be computed a second time. Behind memory the graph
   writes in place (a decode step reads its cache's counter and then
   advances it) they cannot: such a kernel goes in on the first check
   alone, a row says so, and ``torch.vm.trial`` is the proof on the
   program's own calls.
"""

import collections
import contextlib
import dataclasses
import functools
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
import torch.fx
from torch.vm._examples import raw
from torch.vm._graph import (
    _Again,
    _args_nodes,
    _replacements,
    Kernel,
    note,
    put,
    swap_checked,
    SWAP_RTOL,
    tolerance,
)
from torch.vm.kernels._shared import calls, val


# What the bfloat16 kernels share: a value read and stored as the
# conversion of PyTorch does (to nearest, ties to even; a NaN stays one).
BF16 = r"""
typedef unsigned short elem_t;
__device__ __forceinline__ float ld(elem_t x) { return __uint_as_float(((unsigned int)x) << 16); }
__device__ __forceinline__ elem_t st(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (elem_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (elem_t)(u >> 16);
}
__device__ __forceinline__ float rnd(float f) { return ld(st(f)); }
__device__ __forceinline__ void unpack8(const uint4 w, float* x) {
    x[0] = __uint_as_float(w.x << 16); x[1] = __uint_as_float(w.x & 0xffff0000u);
    x[2] = __uint_as_float(w.y << 16); x[3] = __uint_as_float(w.y & 0xffff0000u);
    x[4] = __uint_as_float(w.z << 16); x[5] = __uint_as_float(w.z & 0xffff0000u);
    x[6] = __uint_as_float(w.w << 16); x[7] = __uint_as_float(w.w & 0xffff0000u);
}
"""

CATALOG_KEYS = ("name", "needs", "knobs", "regime", "guard", "example")


def between(name: str, value: Any, low: int, high: int) -> int:
    """``value`` if it is a whole number from ``low`` to ``high``."""
    if type(value) is not int or not low <= value <= high:
        raise ValueError(
            f"{name}={value!r}: {name} is a whole number from {low} to {high}"
        )
    return value


def yes_or_no(name: str, value: Any) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name}={value!r}: {name} is True or False")
    return value


def one_of(name: str, value: Any, allowed: Sequence[Any]) -> Any:
    if value not in allowed:
        raise ValueError(
            f"{name}={value!r}: {name} is one of {', '.join(map(repr, allowed))}"
        )
    return value


def subset(name: str, value: Any, allowed: Sequence[int]) -> tuple[int, ...]:
    """``value`` as a tuple if it is a non-empty selection of ``allowed``."""
    try:
        chosen = tuple(value)
    except TypeError:
        chosen = ()
    if not chosen or any(type(v) is not int or v not in allowed for v in chosen):
        raise ValueError(
            f"{name}={value!r}: {name} is a non-empty selection of {tuple(allowed)}"
        )
    return chosen


class Pass:
    """A block pass with parameters: ``name`` and ``knobs`` (as given, in
    the order of the signature) are what ``torch.vm.explain`` shows."""

    name = "pass"

    def __init__(self, **knobs: Any) -> None:
        self.knobs = knobs

    def __repr__(self) -> str:
        return f"{self.name}({', '.join(f'{k}={v!r}' for k, v in self.knobs.items())})"

    def say(self, gm: torch.fx.GraphModule, text: str) -> None:
        """A row of ``torch.vm.explain`` (which names the pass by its repr:
        the parameters are in every row)."""
        note(gm, text)


class Left:
    """The nodes a pass leaves as traced, by reason: one row each."""

    def __init__(self, what: str) -> None:
        self.what = what
        self.by_reason: dict[str, list[str]] = {}

    def add(self, reason: str, node: torch.fx.Node) -> None:
        self.by_reason.setdefault(reason, []).append(node.name)

    def say(self, gm: torch.fx.GraphModule) -> None:
        for reason, where in self.by_reason.items():
            shown = ", ".join(where[:5]) + (" ..." if len(where) > 5 else "")
            note(gm, f"{len(where)} {self.what} stay as traced ({reason}): {shown}")


def fake_mode_of(gm: torch.fx.GraphModule) -> Any:
    for n in gm.graph.nodes:
        found = n.meta.get("val")
        mode = getattr(found, "fake_mode", None)
        if isinstance(found, torch.Tensor) and mode is not None:
            return mode
    return None


def whole_graph(gm: torch.fx.GraphModule, on_cuda: bool, fallback: bool) -> str | None:
    """Why no kernel of this package goes into ``gm`` at all, or None."""
    if gm.meta.get("vm_stage", "forward") != "forward" or torch.is_grad_enabled():
        return "gradients are enabled, and the kernel has no derivative"
    if not on_cuda and not fallback:
        return "none of it is on CUDA, and the kernel is a CUDA kernel (fallback=True puts the operator in all the same: it then runs the operators it stands for)"
    if fake_mode_of(gm) is None:
        return "the graph records no values to read shapes from"
    return None


def empty(gm: torch.fx.GraphModule, shape: Any, like: torch.Tensor, dtype: Any = None):
    """A value for a new node's ``meta["val"]``."""
    with fake_mode_of(gm):
        return torch.empty(tuple(shape), dtype=dtype or like.dtype, device=like.device)


def mutated(node: torch.fx.Node) -> bool:
    """Whether an operator of the graph may write to ``node``, directly or
    through a view of it."""
    return written_by(node, node.users)


def written_by(node: torch.fx.Node, users: Any) -> bool:
    """Whether one of ``users`` (nodes that read ``node``) may write to it,
    directly or through a view of it."""
    for user in users:
        schema = getattr(user.target, "_schema", None)
        if user.op != "call_function" or schema is None:
            return True
        for i, a in enumerate(schema.arguments):
            if a.alias_info is not None and a.alias_info.is_write:
                given = user.args[i] if i < len(user.args) else user.kwargs.get(a.name)
                if given is node:
                    return True
                if isinstance(given, (list, tuple)) and any(g is node for g in given):
                    return True
        if any(r.alias_info is not None for r in schema.returns) and mutated(user):
            return True
    return False


def rms_of(node: Any) -> tuple[torch.fx.Node, torch.fx.Node, float] | None:
    """(x, weight, eps) if ``node`` is an RMS normalization computed in
    float32: ``weight * (x.float() * rsqrt(x.float().pow(2).mean(-1, True)
    + eps)).to(x.dtype)``, every value on the way read by the next only
    (for a float32 ``x`` the two casts are no nodes)."""
    aten = torch.ops.aten
    if not calls(node, aten.mul.Tensor) or len(node.args) != 2 or node.kwargs:
        return None
    for weight, cast in (node.args, node.args[::-1]):
        scaled = cast
        if calls(cast, aten._to_copy.default):
            if (
                len(cast.args) != 1
                or set(cast.kwargs) != {"dtype"}
                or len(cast.users) != 1
            ):
                continue
            scaled = cast.args[0]
        if not (calls(scaled, aten.mul.Tensor) and len(scaled.args) == 2):
            continue
        if scaled.kwargs or len(scaled.users) != 1:
            continue
        for wide, root in (scaled.args, scaled.args[::-1]):
            if not calls(root, aten.rsqrt.default) or not isinstance(
                wide, torch.fx.Node
            ):
                continue
            x = wide
            if calls(wide, aten._to_copy.default):
                if len(wide.args) != 1 or wide.kwargs != {"dtype": torch.float32}:
                    continue
                if len(wide.users) != 2:
                    continue
                x = wide.args[0]
            plus = root.args[0]
            if not (calls(plus, aten.add.Tensor) and len(plus.args) == 2):
                continue
            if plus.kwargs or not isinstance(plus.args[1], float):
                continue
            mean = plus.args[0]
            if not (calls(mean, aten.mean.dim) and len(mean.args) == 3):
                continue
            if mean.kwargs or mean.args[2] is not True:
                continue
            square = mean.args[0]
            if not calls(square, aten.pow.Tensor_Scalar):
                continue
            if square.args[0] is not wide or square.args[1] != 2:
                continue
            xv, wv, out, sv = val(x), val(weight), val(node), val(scaled)
            if xv is None or wv is None or out is None or sv is None:
                continue
            # Computed in float32 and handed on in the dtype of x.
            if sv.dtype != torch.float32 or (cast is scaled) != (
                xv.dtype == torch.float32
            ):
                continue
            if (x is wide) != (xv.dtype == torch.float32):
                continue
            if list(mean.args[1]) not in ([-1], [xv.dim() - 1]):
                continue
            if any(len(n.users) != 1 for n in (root, plus, mean, square)):
                continue
            if out.dtype != xv.dtype or out.shape != xv.shape:
                continue
            if tuple(wv.shape) != (xv.shape[-1],) or wv.dtype != xv.dtype:
                continue
            if xv.requires_grad or wv.requires_grad:
                continue
            return x, weight, float(plus.args[1])
    return None


def rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The RMS normalization ``rms_of`` reads off a graph."""
    xf = x.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(x.dtype)


NO_LAUNCH = "its kernel does not launch for tensors of these shapes on this device"
_verdicts: dict[Any, str | None] = {}
# How often each operator launched its kernel, and how often it ran the
# operators it stands for instead.
launches: dict[str, int] = {}


def count(name: str) -> None:
    launches[name] = launches.get(name, 0) + 1


class Recording:
    """What a lowering records a region's code into (``graph``, a
    ``torch.cuda.CUDAGraph``), for the kernels that are launched meanwhile:
    ``kept`` is theirs, by a key of their own, for as long as it records."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.kept: dict[Any, Any] = {}

    def hold(self, memory: torch.Tensor) -> bool:
        """The graph holds ``memory`` until it is destroyed or reset
        (``CUDAGraph.retain_object``), and ``HELD_ON`` holds it from then
        until that many others came after it: True where both are set
        up."""
        try:
            self.graph.retain_object(memory)
            # (The callback names the memory and the queue, not the graph.)
            self.graph.register_destroy_callback(
                functools.partial(HELD_ON.append, memory)
            )
        except Exception:
            return False
        return True


# Memory a graph held, for a while behind the graph: a graph that is let go
# of may still be running its last replay (the device frees it when that
# ends; the replay is not waited for, see CUDAGraph.retain_object), and
# memory that went back to the allocator at once could be another tensor's
# before that replay read it for the last time. The last 64 are kept: by
# the time 64 more graphs were recorded, replayed and let go of, that
# replay is over.
HELD_ON: collections.deque[torch.Tensor] = collections.deque(maxlen=64)


# The recording whose capture is live on each stream, by (device index,
# stream), and what a kernel's module does in front of every recording,
# for that recording (never under a capture: its launches there would be
# part of somebody's graph). What it makes it puts into the recording's
# ``kept``: two recordings, of two threads at the same time, share nothing.
_recordings: dict[tuple[Any, int], Recording] = {}
before_recording: list[Callable[[Recording], None]] = []


def _stream() -> tuple[Any, int]:
    stream = torch.cuda.current_stream()
    return stream.device.index, stream.cuda_stream


@contextlib.contextmanager
def recording(graph: Any) -> Iterator[Recording]:
    """For a lowering, around the capture of ``graph`` (``with
    recording(graph), torch.cuda.graph(graph): ...``): says to the kernels
    launched inside which graph records them. A launch that is recorded
    bakes its addresses into the graph. Its arguments and results are the
    graph's own or the region's, and the lowering answers for those;
    memory of the kernel's own that every replay uses again (words its
    blocks count in) has no holder unless the kernel hands it to the
    graph: ``recording_now().hold(tensor)``. A kernel that finds no
    recording under a capture has nobody to hand it to and launches what
    needs no such memory.

    The graph itself says when its capture is live and on which stream (a
    hook of its ``capture_begin``, taken off again here): only launches on
    that stream, between then and the end of the ``with``, find the
    recording."""
    made = Recording(graph)
    for prepare in before_recording.copy():
        with contextlib.suppress(Exception):
            prepare(made)
    put: list[tuple[tuple[Any, int], Recording | None]] = []

    def begun(_: Any) -> None:
        key = _stream()
        put.append((key, _recordings.get(key)))
        _recordings[key] = made

    register = getattr(graph, "register_capture_start_hook", None)
    handle = register(begun) if register is not None else None
    try:
        yield made
    finally:
        if handle is not None:
            handle.remove()
        for key, before in reversed(put):
            if before is None:
                _recordings.pop(key, None)
            else:
                _recordings[key] = before


def recording_now() -> Recording | None:
    """The recording whose capture is live on the current stream, where a
    lowering said so (``recording``), or None."""
    return _recordings.get(_stream())


def drawn(g: torch.Generator, shape: Any, like: torch.Tensor, scale: float = 1.0):
    """Numbers for a comparison, from a generator of the pass's own."""
    made = torch.randn(tuple(shape), generator=g, dtype=torch.float32) * scale
    return made.to(device=like.device, dtype=like.dtype)


def _apart(want: Any, have: Any, rtol: float | None) -> str | None:
    if isinstance(want, (tuple, list)):
        if not isinstance(have, (tuple, list)) or len(have) != len(want):
            return "gives another number of results"
        found = (_apart(w, h, rtol) for w, h in zip(want, have))
        return next(filter(None, found), None)
    if have.shape != want.shape or have.dtype != want.dtype:
        return f"gives {have.dtype} of shape {tuple(have.shape)}, not {want.dtype} of shape {tuple(want.shape)}"
    w, h = want.double(), have.double()
    top = w.abs().max().item() if w.numel() else 0.0
    r = tolerance(want.dtype) if rtol is None else rtol
    off = (w - h).abs().max().item() if w.numel() else 0.0
    if not off <= r * top:
        return f"is up to {off:.3g} from the operators it stands for (largest value {top:.3g}; allowed {r:.3g} of it)"
    return None


def launch_checked(
    key: Any,
    make: Callable[[torch.Generator], tuple[Any, ...]],
    kernel: Callable[..., Any],
    plain: Callable[..., Any],
    writes: Sequence[int] = (),
    dtype: Any = None,
) -> str | None:
    """Launches a kernel once per combination ``key`` (shapes, dtype,
    device, parameters) on tensors made for it and compares it with the
    operators it stands for: why it is not what they are, or None where it
    is. For the pass of a kernel: a reason leaves the nodes as traced, with
    the reason as a row; ``NO_LAUNCH`` is the reason where the kernel does
    not launch at all.

    ``make(generator)`` gives the arguments (tensors of the pass's own,
    drawn from a generator of its own); ``kernel(*args)`` launches and
    returns the result, or None where it does not launch;
    ``plain(*args)`` is the operators; ``writes`` are the positions of
    arguments both write (each gets copies of its own, which are compared
    too); ``dtype``: the dtype the kernel computes for, whose
    ``vm.tolerance`` every result is held to (a float32 by-product of a
    bfloat16 kernel is as exact as its bfloat16 inputs).

    WHAT IT PROVES: for these shapes, this dtype, this device and these
    parameters the kernel launches and computes what ``plain`` computes,
    within the tolerance, on one set of drawn values; a combination the
    kernel's source does not cover (a size its layout breaks on, a
    parameter value, a device limit) is found here and not in a result.
    WHAT IT DOES NOT: that ``plain`` is what the graph's nodes compute (the
    pass's match says so, and only ``vm.swap_checked`` on the traced run's
    values or ``torch.vm.trial`` on the program's calls checks the two
    together), nor anything about the program's own values: an input
    outside what was drawn (infinities, a mask that excludes every slot, a
    position at the last slot) is not seen. The verdict is kept for the
    process; the program's tensors are not read and its generators are not
    drawn from."""
    if key in _verdicts:
        return _verdicts[key]
    from torch._rust_inductor import autocast_on

    g = torch.Generator().manual_seed(20261202)
    rtol = None if dtype is None else tolerance(dtype)
    why: str | None
    try:
        with torch.no_grad(), torch._C._ExcludeDispatchKeyGuard(autocast_on()):
            args = make(g)
            ours = [a.clone() if i in writes else a for i, a in enumerate(args)]
            theirs = [a.clone() if i in writes else a for i, a in enumerate(args)]
            have = kernel(*ours)
            if have is None:
                why = NO_LAUNCH
            else:
                want = plain(*theirs)
                why = _apart(want, have, rtol)
                for i in writes:
                    why = why or _apart(theirs[i], ours[i], rtol)
                if why is not None:
                    why = f"its kernel {why}"
    except Exception as e:
        why = f"comparing its kernel with the operators it stands for raised {type(e).__name__}: {e}"
    _verdicts[key] = why
    return why


def signature(*values: Any) -> tuple[Any, ...]:
    """What ``launch_checked`` keys a combination by: of a tensor (or what a graph
    records of one) its shape, dtype and device; anything else as it is."""
    out: list[Any] = []
    for v in values:
        if isinstance(v, torch.Tensor):
            out.append((tuple(v.shape), v.dtype, str(v.device)))
        elif isinstance(v, (list, tuple)):
            out.append(signature(*v))
        else:
            out.append(v)
    return tuple(out)


def _held(again: _Again, k: Kernel) -> str | None:
    """Why ``vm.swap_checked`` cannot compute ``k`` and its nodes a second
    time on the traced run's inputs (as it decides itself), or None."""
    for n in k.nodes:
        if n in again.same:
            return f"{n.name} writes to an input in place"
        if n in again.left:
            return again.left[n]
    for a in _args_nodes(k.args):
        why = again.stale(a, k.nodes[-1])
        if why is not None:
            return why
    return again.stale(k.nodes[-1])


def swap(
    gm: torch.fx.GraphModule, kernels: Sequence[Kernel], who: Pass
) -> list[torch.fx.Node | None]:
    """Puts each kernel (already through ``launch_checked``) in the place of its
    nodes: through ``vm.swap_checked`` where the traced run's values can be
    computed a second time, else as it is, with one row that says how many
    went in on the first check alone and why. Returns the new node of each
    kernel, None where the nodes stayed."""
    if not kernels:
        return []
    again = _Again(gm, raw(gm))
    inside = [set(k.nodes) for k in kernels]
    shared = [
        any(u not in s for n in k.nodes[:-1] for u in n.users)
        for k, s in zip(kernels, inside)
    ]
    held = [None if s else _held(again, k) for k, s in zip(kernels, shared)]
    first = [i for i, why in enumerate(held) if why is None]
    out: list[torch.fx.Node | None] = [None] * len(kernels)
    stands: dict[torch.fx.Node, torch.fx.Node] = {}
    if first:
        for i, new in zip(first, swap_checked(gm, [kernels[i] for i in first])):
            out[i] = new
            if new is not None:
                stands[kernels[i].nodes[-1]] = new
    rest = [i for i, why in enumerate(held) if why is not None]
    if rest:
        moved = [
            dataclasses.replace(
                kernels[i],
                args=torch.fx.node.map_arg(kernels[i].args, lambda n: stands.get(n, n)),
            )
            for i in rest
        ]
        for i, new in zip(rest, put(gm, moved, None, SWAP_RTOL)):
            out[i] = new
        who.say(
            gm,
            f"{len(rest)} kernel(s) are compared with the operators they stand for on tensors of the traced shapes that the pass makes itself, and not on the traced run's own values, which cannot be computed a second time ({held[rest[0]]}); torch.vm.trial proves them on the program's calls",
        )
    return out


def replaced(gm: torch.fx.GraphModule, target: Any, rtol: float | None = None) -> None:
    """Records that a pass put ``target`` in by hand (as ``put`` records it
    for a ``Kernel``)."""
    _replacements(gm).append((target, 0.0, rtol or SWAP_RTOL, "same"))


def sweep(graph: torch.fx.Graph) -> None:
    """Drops what nothing reads any more (operators that write nothing)."""
    import operator

    for n in reversed(list(graph.nodes)):
        if n.op == "call_function" and not n.users:
            schema = getattr(n.target, "_schema", None)
            if n.target is operator.getitem or (
                schema is not None and not schema.is_mutable
            ):
                graph.erase_node(n)


def run_of(last: torch.fx.Node, stop: Sequence[Any]) -> list[torch.fx.Node]:
    """The nodes that ``last`` alone is computed from, behind ``stop`` (a
    kernel's arguments): what a kernel that gives ``last`` from ``stop``
    replaces, in the graph's order. A node enters where every reader of it
    is inside and it writes nothing."""
    outside = set(_args_nodes(tuple(stop)))
    inside = {last}
    todo = [last]
    while todo:
        # (A node whose last reader has just entered is looked at again.)
        for a in todo.pop().all_input_nodes:
            if a in inside or a in outside or a.op != "call_function":
                continue
            schema = getattr(a.target, "_schema", None)
            if schema is not None and schema.is_mutable:
                continue
            if all(u in inside for u in a.users):
                inside.add(a)
                todo.append(a)
    return [n for n in last.graph.nodes if n in inside]


def catalog(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``entries`` if each has exactly the catalogue's keys."""
    for e in entries:
        if tuple(e) != CATALOG_KEYS:
            raise ValueError(
                f"a catalogue entry has the keys {CATALOG_KEYS}, not {tuple(e)}"
            )
    return entries
