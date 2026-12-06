"""Whether an operator, called in one FORM, sizes its results by keys alone.

A region that runs its operator log calls every record's operator again on
the call's own tensors, so the tensors a record returns are right whatever
the kernel read. What is NOT right by that is what the trace took for fixed
around the record: a size Python read off a result, how many results there
are, which of them is handed on. Those hold on a later call only where the
sizes and the number of an operator's results follow from the KEYS of its
arguments (their sizes, dtypes, devices) and from its arguments that are no
tensors, all of which the entry of a region compares. A kernel that reads
the MEMORY of an operand for a size (``tensor_split`` by a tensor of
indices, ``_reshape_from_tensor``, ``_pad_packed_sequence``) breaks that,
and where no dispatch under it carries a tag the log says nothing of it.

THE QUESTION IS ASKED OF THE KERNEL ITSELF, not of a list of names: the
operator is called ONCE on stand-ins that have the keys of the record's
tensors and no memory (a ``FakeTensorMode``, as build.py ``normalize`` runs
a whole graph; no decomposition table, no tracer). A kernel that needs more
than keys cannot finish there: it raises (the data is not allocated, a value
is asked of a tensor that has none). ANY exception of that call says the
form is data-sized, and ``build`` stops the trace at the record as it does
for a name of its own list. THE DEFAULT is therefore "no region": a form
that cannot be shown to run on keys is not taken to. That holds out more
than the kernels that read memory: a tensor no stand-in can be made of (a
quantized one), and a call that is in bounds only for the storage its
tensor sits in, which a record does not have (``as_strided_`` to a place
outside its tensor's own elements).

NO KERNEL COMPUTES. The mode's fallback, which runs an operator that has no
kernel for stand-ins by its own kernel on tensors of zeros, is off: such a
kernel would draw where the operator draws (``binomial``), and the mode
turns what it returns into stand-ins under a replaced
``warnings.showwarning``. An operator with no kernel for stand-ins
(``binomial``, ``geqrf``, ``batch_norm_update_stats``) raises there and is
held out. ONE KERNEL IS GIVEN HERE (``Pins``): ``_pin_memory``, for which
the mode has none by its own word ("NYI"), and under which every
``pin_memory`` of a tensor that is not pinned runs. It needs an accelerator,
so only a process that has one meets the form. The copy it makes has its
operand's sizes, strides and dtype, on the CPU; and where the operand is
pinned already ``pin_memory`` hands back the operand itself, which has the
same keys (whether a tensor's memory is pinned is a field of its key at a
region's entry, exec/tensor_key.rs). build.py ``normalize`` rebuilds a
graph under the same kernel.

NOTHING OF THE PROCESS'S WARNING STATE IS WRITTEN. The filters, the
registries and ``showwarning`` are one per process, and
``warnings.catch_warnings`` saves and restores them without a lock: used
here, two threads that close traces at once could leave the program's
filters replaced. So a call on stand-ins runs under the filters the
program has, and may warn. Where the program has that warning raised as an
error, the call raises it: an exception that is a ``Warning`` says nothing
of the form (``Warned``): the trace stops at the record for this once, its
place runs as written, and the answer is NOT kept, so the form is asked
again at its next sight. Where the warning is shown or recorded, it is
shown or recorded as any warning of that text and place: a kernel that
warns on keys alone, or on a path the program's data did not take (``cov``
warns where its normalization is not positive, one of its two answers),
is heard once more than the program's own calls say.

A QUESTION WITH TWO ANSWERS is the one thing a kernel may ask of a
stand-in's memory: whether a tensor is true, whether two are equal (``cov``
asks whether its normalization is positive, to warn). It decides a path,
and a path could size the results. So the call is made once for EVERY way
such questions can be answered (``_StandIns``: at most ``_RUNS`` calls), and
the form runs on keys only where every one of those calls ran and all of
them gave results of the same number, sizes, dtypes and devices. A number
read off a tensor (``tensor_split`` by a 0-d tensor of sections) has no
such bound and is no such question.

A FORM is the overload and, per argument, its kind: a tensor by its dtype,
whether it has no dimension and whether it has no element (a kernel reads
nothing of an operand that has none, so such a call says nothing of one that
has); a list by the kinds in it; everything else by the kind the log gives
it (a number by its class). Sizes, devices and the values of numbers and
strings are not in it. The stand-ins do not require grad whatever the
record's tensors did, so that the answer does not follow what is not in the
form.

``_shown`` keeps the answer per form for the process: a form that ran is
never run on stand-ins again, one that raised (other than a warning) stops
every later trace it is in. Its size is bounded by the forms a process calls operators in (overloads
times the dtypes it uses: hundreds for a model, not a function of how often
anything runs). Two threads that meet a new form together both ask and store
the same answer; a dict's store is one step under the interpreter's lock.
"""

from __future__ import annotations

from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.immutable_collections import immutable_dict


# By form: None where the call ran on stand-ins, else what it raised.
_shown: dict[tuple[Any, ...], str | None] = {}

_NUMBERS = frozenset({"int", "float", "bool", "complex", "number"})
# The operators by which a kernel asks a tensor a question with two answers
# (the second pair: where the tensor is of bools).
_TRUTHS = frozenset({torch.ops.aten.equal.default, torch.ops.aten.is_nonzero.default})
_VALUES = frozenset(
    {torch.ops.aten._local_scalar_dense.default, torch.ops.aten.item.default}
)
# The operator the mode has no kernel for and ``Pins`` has (see the head).
_PIN = torch.ops.aten._pin_memory.default
# How many calls on stand-ins a form may take (three questions asked on
# every path are eight).
_RUNS = 8


class Warned(Exception):
    """A call on stand-ins raised a warning (the program has it raised as
    an error): nothing is known of the form, and nothing is kept of it."""


class _Asked(Exception):
    """A kernel asked one question more than ``_StandIns`` has answers."""


class Pins(FakeTensorMode):
    """A mode of stand-ins with the one kernel that is given here:
    ``_pin_memory`` makes a stand-in of its operand's sizes, strides, dtype
    and device. No stand-in is pinned, so every ``pin_memory`` under the
    mode comes to it."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=immutable_dict()):
        if func is _PIN:
            x = args[0]
            with self:
                return torch.empty_strided(
                    x.shape, x.stride(), dtype=x.dtype, device=x.device
                )
        return super().__torch_dispatch__(func, types, args, kwargs)


class _StandIns(Pins):
    """A mode of stand-ins in which a kernel's questions that have two
    answers are answered with ``answers``, in the order they are asked, and
    in which no kernel computes (FakeTensorMode's fallback is off: an
    operator that has no kernel for stand-ins raises; ``_pin_memory`` has
    one, ``Pins``)."""

    def __init__(self, answers: tuple[bool, ...]) -> None:
        super().__init__(allow_fallback_kernels=False)
        self.answers = answers
        self.asked = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=immutable_dict()):
        if func in _TRUTHS or (func in _VALUES and args[0].dtype is torch.bool):
            self.asked += 1
            if self.asked > len(self.answers):
                raise _Asked
            return self.answers[self.asked - 1]
        return super().__torch_dispatch__(func, types, args, kwargs)


def _kind(v):
    kind = v[0]
    if kind == "tensor":
        t = v[1]
        sizes = t["sizes"]
        if sizes is None:
            return ("tensor", None)
        return (t["dtype"], not sizes, 0 in sizes)
    if kind == "list":
        return frozenset(map(_kind, v[1]))
    if kind in _NUMBERS:
        return type(v[1])
    return kind


def _stand_in(v):
    """What stands for a record's value in the one call: a tensor of the
    mode with the record's sizes, strides, dtype and device for a tensor,
    the value itself for everything else (what ``build`` hands a node)."""
    kind = v[0]
    if kind == "tensor":
        t = v[1]
        return torch.empty_strided(
            t["sizes"], t["strides"], dtype=t["dtype"], device=t["device"]
        )
    if kind == "list":
        return [_stand_in(member) for member in v[1]]
    if kind in ("none", "undefined"):
        return None
    return v[1]


def _keys(out):
    """What a call on stand-ins returned, as far as a trace takes it for
    fixed: the number of its results and each one's sizes, dtype and device."""
    if isinstance(out, torch.Tensor):
        return (tuple(out.shape), out.dtype, out.device)
    if isinstance(out, (list, tuple)):
        return tuple(map(_keys, out))
    return (type(out), out)


def _raises(target, values) -> str | None:
    """Why the form does not run on stand-ins (what its call raised there,
    or that its results follow an answer), None where it does; ``Warned``
    where what a call raised is a warning. The calls are the engine's own:
    no ``__torch_function__`` of the program's hears of them. They write
    nothing of the warnings module's state (see the module)."""
    schema = target._schema.arguments
    try:
        with torch._C.DisableTorchFunction():
            first = None
            todo: list[tuple[bool, ...]] = [()]
            for run in range(_RUNS + 1):
                if not todo:
                    return None
                if run == _RUNS:
                    return f"its kernel asks more of a tensor than {_RUNS} calls answer"
                answers = todo.pop()
                try:
                    with _StandIns(answers):
                        args, kwargs = [], {}
                        for v, declared in zip(values, schema, strict=True):
                            if declared.kwarg_only:
                                kwargs[declared.name] = _stand_in(v)
                            else:
                                args.append(_stand_in(v))
                        keys = _keys(target(*args, **kwargs))
                except _Asked:
                    todo += [(*answers, False), (*answers, True)]
                    continue
                if first is None:
                    first = keys
                elif keys != first:
                    return "its results follow what its kernel asks of a tensor"
    except Warning as e:
        raise Warned(f"{type(e).__name__}: {e}"[:200]) from None
    except Exception as e:
        return f"{type(e).__name__}: {e}"[:200]
    return None


def data_sized(target, values) -> bool:
    """Whether the operator ``target`` (an overload), called with a
    record's ``values`` (exec/oplog_door.rs), is in a form that does not
    run on stand-ins. Runs the operator on stand-ins the first time the
    process sees the form; nothing of the program is run or asked. Raises
    ``Warned``, and keeps no answer, where that run raised a warning."""
    form = (target, *map(_kind, values))
    try:
        return _shown[form] is not None
    except KeyError:
        pass
    raised = _raises(target, values)
    _shown[form] = raised
    return raised is not None
