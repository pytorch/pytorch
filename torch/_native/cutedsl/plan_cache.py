# Cache compiled kernels and shape-invariant host decisions by operand signature. None is a
# cached decline, avoiding repeated plan derivation on eager calls.

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def cached_plan(cache: dict | LRUCache, key, build: Callable, *, op: str | None = None):
    """Memoize build() by key, including None declines; when callers race, the first
    stored plan wins. When op is set, instrument the miss-only build so every real
    compile emits TLParse data.
    """
    plan = cache.get(key, _MISS)
    if plan is _MISS:
        if op is not None:
            from torch._native.instrumentation import instrument_cutedsl_compile

            # build is a miss-only closure without cache_info, so mark compilation explicitly.
            plan = instrument_cutedsl_compile(
                op, key_fn=lambda: str(key), compiled=True
            )(build)()
        else:
            plan = build()
        # No lock here (some callers serialize their builds); keep the first stored plan
        # so racing callers share one compiled kernel instead of each holding its own.
        plan = cache.setdefault(key, plan)
    return plan


_MISS = object()  # sentinel so a cached None (declined) is distinct from a miss


class LRUCache:
    """A cache of its `maxsize` most recently used entries, supporting `get`, `pop`,
    `setdefault`, item assignment, `in`, `len`, iteration, `items()` and `clear()`. Every
    method holds its lock, so concurrent use is safe (free-threaded builds included).
    Only `get`, `setdefault` and item assignment update recency; iteration and `items()`
    return snapshots.
    """

    def __init__(self, maxsize: int) -> None:
        self.maxsize = maxsize
        self._d: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any, default: Any = None, /) -> Any:
        # Unlike flydsl_jit_cache's lock-free hits, a hit here mutates the OrderedDict
        # (move_to_end updates recency), so it takes the lock too.
        with self._lock:
            try:
                value = self._d[key]
            except KeyError:
                return default
            self._d.move_to_end(key)
            return value

    def pop(self, key: Any, default: Any = _MISS, /) -> Any:
        with self._lock:
            if default is _MISS:
                return self._d.pop(key)
            return self._d.pop(key, default)

    def __setitem__(self, key: Any, value: Any) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            if len(self._d) > self.maxsize:
                self._d.popitem(last=False)

    def setdefault(self, key: Any, value: Any, /) -> Any:
        with self._lock:
            value = self._d.setdefault(key, value)
            self._d.move_to_end(key)
            if len(self._d) > self.maxsize:
                self._d.popitem(last=False)
            return value

    def __contains__(self, key: Any) -> bool:
        with self._lock:
            return key in self._d

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)

    def __iter__(self) -> Iterator[Any]:
        with self._lock:
            return iter(list(self._d))

    def items(self) -> list[tuple[Any, Any]]:
        with self._lock:
            return list(self._d.items())

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
