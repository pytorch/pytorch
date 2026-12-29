"""Experimental Inductor registration API. Register before starting a compile."""

from __future__ import annotations

import dataclasses
from collections import deque
from collections.abc import Callable
from threading import RLock
from types import MappingProxyType


@dataclasses.dataclass(frozen=True)
class Entry:
    name: str
    fn: Callable
    priority: int
    cache_key: Callable


@dataclasses.dataclass(frozen=True)
class Registration:
    op: object
    entry: Entry

    def remove(self):
        with lock:
            _publish(
                self.op,
                tuple(x for x in providers.get(self.op, ()) if x is not self.entry),
            )


@dataclasses.dataclass(frozen=True)
class Call:
    args: tuple
    kwargs: object


@dataclasses.dataclass
class Context:
    op: object
    device: object
    name: str
    options: object
    reason: str = "unsupported"

    def note(self, reason):
        self.reason = reason


lock = RLock()
providers = {}
flex_names = ()
events: deque[tuple[str, str, str, str]] = deque(maxlen=128)  # Prototype diagnostics


def _publish(op, chain):
    global providers, flex_names
    import torch

    updated = dict(providers)
    if chain:
        updated[op] = tuple(sorted(chain, key=lambda p: (-p.priority, p.name)))
    else:
        updated.pop(op, None)
    providers = updated
    flex_names = tuple(
        p.name for p in updated.get(torch.ops.higher_order.flex_attention, ())
    )


def register_lowering(
    op, fn, *, name: str, priority: int = 0, cache_key
) -> Registration:
    """Register an experimental override before compiling a graph with Inductor.

    fn(context, call) must return all IR results or NotImplemented before
    changing the graph. Higher priorities run first, then names alphabetically.
    cache_key(device) must return a stable string, including for unknown devices.
    Remove the returned handle and reset Dynamo to change the configuration.
    This prototype does not support changing registrations during compilation.
    """
    import torch

    if not isinstance(op, (torch._ops.OpOverload, torch._ops.HigherOrderOperator)):
        raise TypeError("expected OpOverload or HigherOrderOperator")
    if not name or name in ("AUTO", "TRITON", "TRITON_DECODE", "FLASH", "FLYDSL"):
        raise ValueError(f"reserved or empty name: {name}")
    if not callable(fn) or not callable(cache_key):
        raise TypeError("fn and cache_key must be callable")
    with lock:
        chain = providers.get(op, ())
        if any(p.name == name for p in chain):
            raise ValueError(f"duplicate lowering {op}: {name}")
        entry = Entry(name, fn, priority, cache_key)
        _publish(op, (*chain, entry))
        return Registration(op, entry)


def graph_keys(gm, *, before_decomposition=False):
    import torch

    ops = torch.ops.higher_order
    snapshot = providers
    if not snapshot:
        return ()
    keys = set()
    # AOT sees e.g. operator.neg, not aten.neg.default. Conservative for
    # ordinary ATen providers here; Flex HOPs are already visible to AOT.
    if before_decomposition:
        for target, entries in snapshot.items():
            if isinstance(target, torch._ops.OpOverload):
                for entry in entries:
                    keys.add(
                        (
                            str(target),
                            -entry.priority,
                            entry.name,
                            "pre",
                            entry.cache_key(None),
                        )
                    )
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if node.op != "call_function":
                continue
            targets = (node.target,)
            if node.target is ops.flex_attention:
                targets += (ops.flex_attention_backward,)
            for target in targets:
                for entry in snapshot.get(target, ()):
                    arg = node.args[0] if node.args else None
                    meta = arg.meta if isinstance(arg, torch.fx.Node) else {}
                    device = getattr(
                        meta.get("val", meta.get("example_value")), "device", None
                    )
                    keys.add(
                        (
                            str(target),
                            -entry.priority,
                            entry.name,
                            str(device),
                            entry.cache_key(device),
                        )
                    )
    return tuple(sorted(keys))


def dispatch(op, args, kwargs):
    import torch
    from torch._inductor import flex_view

    chain = providers.get(op, ())
    if not chain and op not in (
        torch.ops.higher_order.flex_attention,
        torch.ops.higher_order.flex_attention_backward,
    ):
        return NotImplemented
    flex = op in (
        torch.ops.higher_order.flex_attention,
        torch.ops.higher_order.flex_attention_backward,
    )
    call = (
        flex_view.view(op, *args, **kwargs)
        if flex
        else Call(tuple(args), MappingProxyType(kwargs))
    )
    selected = call.backend if flex else "AUTO"
    opts = call.options if flex else {}
    if selected in ("TRITON", "TRITON_DECODE", "FLASH", "FLYDSL"):
        return NotImplemented
    if selected == "AUTO" and opts:
        raise ValueError("BACKEND_OPTIONS requires an external name")
    device = next(
        (x.get_device() for x in args if isinstance(x, torch._inductor.ir.TensorBox)),
        None,
    )
    reasons = []
    for p in chain:
        if selected not in ("AUTO", p.name):
            continue
        ctx = Context(op, device, p.name, MappingProxyType(opts))
        result = p.fn(ctx, call)
        if result is NotImplemented:
            reasons.append(ctx.reason)
            events.append((str(op), p.name, "decline", ctx.reason))
            continue
        if result is None:
            raise TypeError(f"{p.name} must return IR or NotImplemented, not None")
        packed = flex_view.pack(call, result) if flex else result
        events.append((str(op), p.name, "accept", str(device)))
        return packed
    if selected != "AUTO":
        raise RuntimeError(
            f"{op} {selected} {device}: {reasons or ['no registered lowering']}"
        )
    return NotImplemented
