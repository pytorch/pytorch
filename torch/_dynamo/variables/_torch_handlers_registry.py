"""
Registry for the handlers of torch functions that Dynamo can't just record as a
call in the graph.

``TorchInGraphFunctionVariable.call_function`` looks up the called function in
``TorchInGraphFunctionVariable._get_handlers()``, which combines the registries of
the ``_torch_handlers_*.py`` modules next to this file. A handler is called as
``handler(torch_function_variable, tx, *args, **kwargs)``. If it returns ``None``,
the call is traced as if there was no handler.
"""

from collections.abc import Callable
from typing import Any


class TorchHandlerRegistry:
    def __init__(self) -> None:
        self.handlers: dict[Callable[..., Any], Callable[..., Any]] = {}

    def register(
        self, *fns: Callable[..., Any]
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _register(handler: Callable[..., Any]) -> Callable[..., Any]:
            for fn in fns:
                if fn in self.handlers:
                    raise AssertionError(f"Handler already registered for {fn}")
                self.handlers[fn] = handler
            return handler

        if not callable(fns[0]):
            raise AssertionError(
                f"Expected first argument to be callable, got {type(fns[0])}"
            )
        return _register

    def update(self, other: "TorchHandlerRegistry") -> None:
        for fn, handler in other.handlers.items():
            self.register(fn)(handler)
