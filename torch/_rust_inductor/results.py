# mypy: allow-untyped-defs
"""Where the results of a region are whose graph is not the program's
operators as the traced call ran them.

What a block pass made of a region's graph (the callable of
``vm.lower_to``, a kernel swapped in, AOT Autograd, the graph rewritten:
whatever runs but the graph as its first pass was given it, which
``Pipeline.__call__`` says of each region's function) is taken to compute
the graph's values and nothing more. Where it puts them is its own:
Inductor's CUDA graphs keep results in a pool that a later replay writes
again, so a result the program keeps changes under its holder, whatever
holds it (the tensor, a view, a DLPack capsule, a pointer C code took);
Inductor hands back the input itself for ``x * 1``, and so does a pass
that drops the multiplication, or puts ``aten.alias`` in its place, where
the program's operator made a new tensor that can be written without the
input changing. The traced call ran the program's own operators, so where
its results were is where eager's are, and a region hands its results out
there:

- a result that was one of the graph's arguments (an input, or a tensor the
  graph reads from state) is that argument, the object itself;
- a result that was the very tensor an earlier result was (a local and the
  operand of the call the region ends in front of) is the object handed
  out for that one;
- a result that was in an argument's storage (a view of one) is what was
  made of the graph returned, which must be in that argument's storage: a
  region whose function returns something else raises, since the memory
  the program is to share is not there;
- every other result was memory of its own, and is a copy of what was
  returned, made by the region on every call. The copy holds the result's
  elements; of a result that does not start where its storage starts, or
  strides through it otherwise than a ``clone`` lays it out, the whole
  storage is copied. What is returned is never handed on, so nothing of
  the program's ever holds memory that the pass's function still uses.

A region whose function runs the graph as it was given to the first block
pass (there is none, every one was dropped, or they left the graph as it
was) hands out what the program's operators made, as it is: nothing here is
called for it.

What a copy has. Of what was returned: its values, sizes, strides and
offset, its dtype, layout and device, whether it requires grad, and its
history (a leaf that requires grad is copied to a leaf that does). Of the
traced call's result, which is eager's: pinned memory, if that one was in
pinned memory (``pin_memory()`` in the block); its version counter, if the
program wrote the result in place; and no conjugate or negative bit, which
that one cannot have had (see below). What a result could carry beside
these is not made inside a region, so no copy loses it: an attribute or a
class of its own (a store on a tensor, ``as_subclass``), a hook or
``retain_grad``, shared memory (``share_memory_``), a leaf made with
``requires_grad=True``, and a tensor that is sparse, quantized, nested or
of MKL-DNN's layout, all end a trace or are refused by it; a result made
under ``torch.inference_mode()`` is copied under it.

What a copy is not. It is a new tensor made by ``clone``, behind the
returned result in the autograd graph. So a write in place to a result
never raises autograd's "modified by an inplace operation" (eager raises
it where the operator that made the result saved it for its backward, as
``exp`` does; the lowering's backward reads what it saved itself, which
the write to the copy leaves alone, and the gradient is that of the
program as written), and a result that is a view of a tensor the region
made (``z[:2]``) is no view of anything the program can reach:
``_is_view()`` is False and its storage holds its own elements only, or
(``z[1:, ::2]``) its ``_base`` is the flat copy of the whole storage.

That last case needs each such result to have been alone in its memory. A
traced call with two results in one storage that is no argument's (a
tensor and a view of it), or with a result in other memory than an
argument's that overlaps it (two storages over one buffer), is ``Shared``:
its graph is not given to block passes, and runs as traced, where the
program's own operators make the sharing.

So is a traced call with a result that has the conjugate or the negative
bit (``Marked``; an argument that is handed back itself keeps its own). A
lowering is run for values in memory, and the bit says the memory is not
the value: Inductor's CUDA graphs rebuild a result from its storage, sizes,
strides and dtype, without the bit, so ``torch.conj(y * 3)`` came back as
``y * 3``; Inductor, with CUDA graphs or without, hands
``torch.conj(y).imag`` back with the values negated in memory and no
negative bit (AOT Autograd by itself keeps both bits: the rule holds it to
the graph as traced all the same). (An input or a weight with a bit:
the trace is refused under a list with block passes.) What is returned
with a bit where the program's result has none is copied to the values it
stands for, without the bit, and raises where the program has a view of an
argument.

Whose turn it is. What a lowering returned is the lowering's memory until
the copies are made, and a lowering may give the same memory to its next
call (a CUDA graph's results; the tensors a recording of
torch/vm/_replay.py copies its inputs into). No instruction of the program
runs between a region's call of its function and its copies, but what the
interpreter runs unasked can (a signal handler, a finalizer), and may enter
another region. ``lent.depth`` counts, per thread, the regions that are
between the two: one that hands out copies adds one before it calls its
function and takes it back when it has copied, or when it leaves another
way. A lowering that reads more than one there was called by a region
entered inside another's turn: it must leave alone the memory it keeps
between calls (torch/vm/_replay.py then runs the compiled function as it
is).

Imports nothing of this package.
"""

import threading
from collections.abc import Sequence
from typing import Any

import torch


class _Lent(threading.local):
    # See "Whose turn it is" above.
    depth = 0


lent = _Lent()


class Unlowered(Exception):
    """The results of a traced call are what no lowering hands back: the
    graph is for its own operators to run."""


class Shared(Unlowered):
    """Results of a traced call share memory that is no argument's."""


class Marked(Unlowered):
    """A result of a traced call has the conjugate or the negative bit."""


def _span(t: torch.Tensor) -> tuple[int, int, int]:
    storage = t.untyped_storage()
    # Read, not asked for: `data_ptr()` asks PyTorch for a writable pointer,
    # which hands the memory out (it ends a torch.vm.Unwritten on a weight,
    # and copies a storage that still shares its memory lazily).
    start = torch._C._data_address(t)
    return storage._cdata, start, start + storage.nbytes()


def _kept(r: torch.Tensor) -> Any:
    """What a copy of the traced result ``r``, memory of its own, is to
    have beside its values: None, or ``("own", (pinned, version))`` for a
    result in pinned memory or with a version counter that is not 0 (the
    program wrote it in place)."""
    pinned = r.layout is torch.strided and r.device.type == "cpu" and r.is_pinned()
    # An inference tensor counts no versions.
    version = 0 if r.is_inference() else r._version
    return ("own", (pinned, version)) if pinned or version else None


def places(results: Sequence[Any], arguments: Sequence[Any]) -> list[Any]:
    """For each result of a traced call where it is: ``("is", j)`` it is
    ``arguments[j]``; ``("again", i)`` it is the tensor that result ``i``
    is; ``("in", j)`` it is in the storage of ``arguments[j]``; None, memory
    of its own (and what is no tensor); ``("own", (pinned, version))``,
    memory of its own that is pinned, or whose version counter is not 0.
    Raises ``Shared``, and ``Marked`` for a result with the conjugate or
    the negative bit that is no argument itself."""
    homes: dict[int, int] = {}
    first: dict[int, int] = {}
    taken: list[tuple[int, int]] = []
    for j, a in enumerate(arguments):
        if isinstance(a, torch.Tensor) and a.layout is torch.strided:
            storage, start, end = _span(a)
            if storage not in homes:
                homes[storage] = j
                taken.append((start, end))
    out: list[Any] = []
    for r in results:
        if not isinstance(r, torch.Tensor):
            out.append(None)
            continue
        same = next((j for j, a in enumerate(arguments) if a is r), None)
        if same is not None:
            out.append(("is", same))
        elif id(r) in first:
            out.append(("again", first[id(r)]))
        elif r.is_conj() or r.is_neg():
            raise Marked("a result has the conjugate or the negative bit")
        elif r.layout is not torch.strided:
            first[id(r)] = len(out)
            out.append(_kept(r))
        else:
            first[id(r)] = len(out)
            storage, start, end = _span(r)
            if storage in homes:
                out.append(("in", homes[storage]))
                continue
            if any(start < e and s < end for s, e in taken):
                raise Shared(
                    "a result shares memory with another, or with an argument through another storage"
                )
            taken.append((start, end))
            out.append(_kept(r))
    return out


# What a graph returns beside tensors: values that are no memory.
_VALUES = (int, float, bool, complex, type(None))


def _own(t: torch.Tensor, pinned: bool) -> torch.Tensor:
    if pinned:
        # `pin_memory()` would hand a pinned tensor back itself.
        return torch.empty_like(t, pin_memory=True).copy_(t)
    return t.clone()


def _copy(t: torch.Tensor, pinned: bool = False, version: int = 0) -> torch.Tensor:
    """``t``'s values over memory of its own, as the program's result is
    (places): with ``t``'s sizes, strides and offset, its dtype, layout and
    device, its history if it has one, in pinned memory if ``pinned``, with
    ``version`` for its version counter, and without a conjugate or
    negative bit (a traced result with one has no lowering: Marked)."""
    if t.is_conj() or t.is_neg():
        t = t.resolve_conj().resolve_neg()
    if t.requires_grad and t.grad_fn is None:
        new = _own(t.detach(), pinned).requires_grad_()
    else:
        new = _own(t, pinned)
    if t.layout is torch.strided and not (
        t.storage_offset() == 0 and new.stride() == t.stride()
    ):
        # A part of its storage: the storage whole, and the same part of
        # the copy.
        whole = t.untyped_storage().nbytes() // t.element_size()
        new = _own(t.as_strided((whole,), (1,), 0), pinned).as_strided(
            t.size(), t.stride(), t.storage_offset()
        )
    if pinned or version:
        # (`copy_` into pinned memory has counted a version of its own.)
        torch._C._autograd._unsafe_set_version_counter([new], [version])
    return new


def hand_out(
    made: Sequence[Any], arguments: Sequence[Any], where: Sequence[Any]
) -> list[Any]:
    """What a region hands out of ``made``, the results of a lowering of
    its graph on ``arguments``, with ``where`` what ``places`` said of the
    traced call. Raises RuntimeError for what it cannot hand out there:
    another number of results, a result that is neither a tensor nor a
    plain value where the program has memory of its own or a value (a
    container of tensors would be handed on as the lowering holds it), other
    memory than the argument's where the program has a view of it."""
    out = list(made)
    if len(out) != len(where):
        raise RuntimeError(
            f"torch.vm: a region's graph has {len(where)} results, and what a block pass made of it returned {len(out)}"
        )
    for k, place in enumerate(where):
        r = out[k]
        if place is None or place[0] == "own":
            if isinstance(r, torch.Tensor):
                out[k] = _copy(r) if place is None else _copy(r, *place[1])
            elif type(r) not in _VALUES:
                raise RuntimeError(
                    f"torch.vm: result {k} of a region is a tensor or a number in the program, and what a block pass made of its graph returned a {type(r).__name__}"
                )
            continue
        how, j = place
        if how == "is":
            out[k] = arguments[j]
        elif how == "again":
            out[k] = out[j]
        elif (
            not isinstance(r, torch.Tensor)
            or r.layout is not torch.strided
            or r.untyped_storage()._cdata != arguments[j].untyped_storage()._cdata
        ):
            raise RuntimeError(
                f"torch.vm: result {k} of a region is a view of one of its inputs in the program, and what a block pass made of its graph returned other memory"
            )
        elif r.is_conj() or r.is_neg():
            # No argument has a bit under a lowering (the trace is refused).
            raise RuntimeError(
                f"torch.vm: result {k} of a region is a view of one of its inputs in the program, and what a block pass made of its graph returned it with the conjugate or the negative bit"
            )
    return out
