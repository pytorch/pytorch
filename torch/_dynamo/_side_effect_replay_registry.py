"""
Registry of side effect replay handlers.

``SideEffects.codegen_update_mutated`` builds a ``SideEffectReplayContext`` for
each mutated variable and asks the registry for the handler whose matcher
accepts it; the handler emits the bytecode that replays the mutation. Handlers
register themselves with ``register_side_effect_replay_handler``.
"""

import dataclasses
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING

from torch._library.utils import RegistrationHandle

from .bytecode_transformation import Instruction
from .codegen import PyCodegen
from .variables.base import VariableTracker


if TYPE_CHECKING:
    from .side_effects import SideEffects


@dataclasses.dataclass(frozen=True)
class SideEffectReplayContext:
    side_effects: "SideEffects"
    codegen: PyCodegen
    var: VariableTracker
    suffixes: list[list[Instruction]]
    log: Callable[[VariableTracker], None]
    # Earlier suffixes execute later, after the current mutation.
    replayed_later: Collection[VariableTracker] = ()


SideEffectReplayMatcher = Callable[[SideEffectReplayContext], bool]
SideEffectReplayCodegen = Callable[[SideEffectReplayContext], None]
SideEffectReplayHandlerDecorator = Callable[
    [SideEffectReplayCodegen], SideEffectReplayCodegen
]


@dataclasses.dataclass(frozen=True)
class SideEffectReplayHandler:
    name: str
    matcher: SideEffectReplayMatcher
    codegen: SideEffectReplayCodegen
    priority: int = 0


class _SideEffectReplayRegistry:
    def __init__(self) -> None:
        self.handlers: list[SideEffectReplayHandler] = []

    def register_handler(self, handler: SideEffectReplayHandler) -> RegistrationHandle:
        self.handlers.append(handler)

        def deregister() -> None:
            self.handlers.remove(handler)

        return RegistrationHandle(deregister)

    def lookup_handler(
        self, ctx: SideEffectReplayContext
    ) -> SideEffectReplayHandler | None:
        matches = [handler for handler in self.handlers if handler.matcher(ctx)]
        if not matches:
            return None
        matches.sort(key=lambda handler: handler.priority, reverse=True)
        top = matches[0]
        if len(matches) > 1 and matches[1].priority == top.priority:
            names = [
                handler.name for handler in matches if handler.priority == top.priority
            ]
            raise RuntimeError(
                f"Ambiguous side effect replay handler for "
                f"{type(ctx.var).__name__}: {names}"
            )
        return top


_side_effect_replay_registry = _SideEffectReplayRegistry()


def _register_side_effect_replay_handler(
    handler: SideEffectReplayHandler,
) -> RegistrationHandle:
    return _side_effect_replay_registry.register_handler(handler)


def register_side_effect_replay_handler(
    *,
    name: str,
    matcher: SideEffectReplayMatcher,
    priority: int = 0,
) -> SideEffectReplayHandlerDecorator:
    def decorator(
        codegen: SideEffectReplayCodegen,
    ) -> SideEffectReplayCodegen:
        _register_side_effect_replay_handler(
            SideEffectReplayHandler(
                name=name,
                matcher=matcher,
                codegen=codegen,
                priority=priority,
            )
        )
        return codegen

    return decorator
