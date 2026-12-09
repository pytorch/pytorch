from collections.abc import Callable
from typing import Any

class Timings:
    """Timer totals of one Dynamo bytecode tracing pass."""

    def flush(self) -> dict[str, int]: ...
    def _push(self, name: str, /) -> None: ...
    def _pop(self) -> None: ...

class Timed:
    """Call fn and add its wall time to timer ``name`` of the active Timings."""

    __wrapped__: Callable[..., Any]
    def __init__(
        self,
        fn: Callable[..., Any],
        name: str,
        *,
        exclusive: bool = False,
        name_inside: dict[str, str] | None = None,
    ) -> None: ...
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...
    def __get__(self, obj: object, objtype: type | None = None) -> Any: ...

def set_active(timings: Timings | None, /) -> Timings | None: ...
def get_active() -> Timings | None: ...
