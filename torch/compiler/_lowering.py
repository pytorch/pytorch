"""Public registration for Inductor's existing user_lowerings dispatch point."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from torch._ops import HigherOrderOperator, OpOverload


@dataclass(frozen=True)
class Entry:
    name: str
    fn: Callable
    priority: int
    cache_key: Callable


@dataclass(frozen=True)
class Call:
    args: tuple
    kwargs: Mapping[str, Any]


@dataclass
class Context:
    op: OpOverload | HigherOrderOperator
    device: torch.device | None
    name: str
    options: Mapping[str, Any]
    reason: str = "unsupported"

    def note(self, reason: str) -> None:
        self.reason = reason


_lock = RLock()
_BUILTINS = ("TRITON", "TRITON_DECODE", "FLASH", "FLYDSL")
events: deque[tuple[str, str, str, str]] = deque(maxlen=128)  # Prototype diagnostics


@dataclass(frozen=True)
class LoweringDispatcher:
    """A single user lowering. Inductor owns recursion and native fallback."""

    op: OpOverload | HigherOrderOperator
    entries: tuple[Entry, ...]
    previous: Callable | None

    def __call__(self, *args, **kwargs):
        import torch
        from torch._inductor.ir import TensorBox

        ops = torch.ops.higher_order
        flex = self.op in (ops.flex_attention, ops.flex_attention_backward)
        selected = "AUTO"
        options = {}
        if flex:
            from torch._inductor import flex_view

            call = flex_view.build_flex_call(self.op, *args, **kwargs)
            selected, options = call.backend, call.options
            if selected in _BUILTINS:
                return self._fallback(*args, **kwargs)
            if selected == "AUTO" and options:
                raise ValueError("BACKEND_OPTIONS requires an external name")
        else:
            call = Call(args, MappingProxyType(kwargs))

        device = next((t.get_device() for t in args if isinstance(t, TensorBox)), None)
        reasons = []
        for entry in self.entries:
            if selected not in ("AUTO", entry.name):
                continue
            ctx = Context(self.op, device, entry.name, MappingProxyType(options))
            result = entry.fn(ctx, call)
            if result is NotImplemented:
                reasons.append(ctx.reason)
                events.append((str(self.op), entry.name, "decline", ctx.reason))
                continue
            if result is None:
                raise TypeError(
                    f"{entry.name} must return IR or NotImplemented, not None"
                )
            packed = (
                flex_view.validate_and_pack_outputs(call, result) if flex else result
            )
            events.append((str(self.op), entry.name, "accept", str(device)))
            return packed
        if selected != "AUTO":
            reason = "; ".join(reasons) or "no registered lowering"
            raise RuntimeError(f"{self.op} {selected} {device}: {reason}")
        return self._fallback(*args, **kwargs)

    def _fallback(self, *args, **kwargs):
        # Only the public providers use NotImplemented. A legacy None lets
        # GraphLowering run the original lowering on the original arguments.
        if self.previous is not None:
            return self.previous(*args, **kwargs)
        return None


def _set_slot(op, entries, previous) -> None:
    from torch._inductor.lowering import user_lowerings

    if entries:
        user_lowerings[op] = LoweringDispatcher(op, entries, previous)
    elif previous is not None:
        user_lowerings[op] = previous
    else:
        user_lowerings.pop(op, None)


def _sync_flex_backward(op) -> None:
    # A named forward also makes its backward strict. An empty backward
    # dispatcher declines AUTO but reports a missing forced implementation.
    import torch
    from torch._inductor.lowering import user_lowerings

    ops = torch.ops.higher_order
    fwd, bwd = ops.flex_attention, ops.flex_attention_backward
    if op is not fwd and op is not bwd:
        return
    current = user_lowerings.get(bwd)
    if isinstance(user_lowerings.get(fwd), LoweringDispatcher):
        if not isinstance(current, LoweringDispatcher):
            user_lowerings[bwd] = LoweringDispatcher(bwd, (), current)
    elif isinstance(current, LoweringDispatcher) and not current.entries:
        _set_slot(bwd, (), current.previous)


@dataclass(frozen=True)
class Registration:
    op: OpOverload | HigherOrderOperator
    entry: Entry

    def remove(self) -> None:
        import torch
        from torch._inductor.lowering import user_lowerings

        with _lock:
            current = user_lowerings.get(self.op)
            if isinstance(current, LoweringDispatcher):
                remaining = tuple(p for p in current.entries if p is not self.entry)
                if len(remaining) != len(current.entries):
                    _set_slot(self.op, remaining, current.previous)
                    _sync_flex_backward(self.op)
            elif self.op is torch.ops.higher_order.flex_attention:
                # A direct write superseded this forward. Retire its empty
                # backward guard without replacing the new forward callable.
                _sync_flex_backward(self.op)


def register_lowering(
    op: OpOverload | HigherOrderOperator,
    fn: Callable,
    *,
    name: str,
    priority: int = 0,
    cache_key: Callable,
) -> Registration:
    """Install a provider in Inductor's user_lowerings slot before compilation.

    fn(context, call) returns all IR results or NotImplemented before changing
    the graph. Higher priorities run first, then names alphabetically. An
    existing user lowering runs last. cache_key(device) returns a stable string
    even for unknown devices. Register through this function to compose: a
    direct dictionary write replaces the slot. Reset Dynamo on reconfiguration.
    Concurrent reconfiguration during compilation is not supported.
    """
    import torch
    from torch._inductor.lowering import user_lowerings

    if not isinstance(op, (torch._ops.OpOverload, torch._ops.HigherOrderOperator)):
        raise TypeError("expected OpOverload or HigherOrderOperator")
    if not name or name == "AUTO" or name in _BUILTINS:
        raise ValueError(f"reserved or empty name: {name}")
    if not callable(fn) or not callable(cache_key):
        raise TypeError("fn and cache_key must be callable")
    with _lock:
        current = user_lowerings.get(op)
        if isinstance(current, LoweringDispatcher):
            entries, previous = current.entries, current.previous
        else:
            entries, previous = (), current
        if any(p.name == name for p in entries):
            raise ValueError(f"duplicate lowering {op}: {name}")
        entry = Entry(name, fn, priority, cache_key)
        ordered = tuple(sorted((*entries, entry), key=lambda p: (-p.priority, p.name)))
        _set_slot(op, ordered, previous)
        _sync_flex_backward(op)
        return Registration(op, entry)


def graph_keys(gm, *, before_decomposition=False):
    import torch
    from torch._inductor.lowering import user_lowerings

    # Read the same immutable chains that GraphLowering will call. Legacy
    # callables and empty backward sentinels have no provider keys of their own.
    with _lock:
        snapshot = {
            op: slot.entries
            for op, slot in user_lowerings.items()
            if isinstance(slot, LoweringDispatcher) and slot.entries
        }
    if not snapshot:
        return ()
    ops = torch.ops.higher_order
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
