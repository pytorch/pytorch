"""Native CUDA driver callbacks for torch.cuda.memory history."""

from __future__ import annotations

import atexit
from typing import TYPE_CHECKING

from cupti import cupti  # pyrefly: ignore[missing-import]

from .core import Cuspy
from .cupti_python import CuptiError


if TYPE_CHECKING:
    from ._driver_history import DriverCallbacks


class AllocationHistory:
    def __init__(self, mode: str):
        try:
            from . import _driver_history
        except (ImportError, OSError) as e:
            raise RuntimeError(
                "CUDA driver memory history requires the native _driver_history extension in a Linux PyTorch build with CUDA >= 13.5"
            ) from e

        self.mode = mode
        try:
            self._cuspy = Cuspy()
        except (OSError, RuntimeError) as e:
            raise RuntimeError(
                f"CUDA driver memory history could not load CUPTI: {e}"
            ) from e
        self._domain = int(cupti.CallbackDomain.DRIVER_API)
        self._cbids = _driver_history.cbids
        self._armed: set[int] = set()
        self._native: DriverCallbacks | None = None
        atexit.register(self.close)

    def arm(self) -> DriverCallbacks:
        if self._native is not None:
            return self._native
        try:
            for cbid in self._cbids:
                self._cuspy._arm_native_callback(self._domain, cbid)
                self._armed.add(cbid)
        except CuptiError as e:
            raise RuntimeError(
                "Could not enable CUPTI driver memory history. Another CUDA tool "
                f"may hold the subscription: {e}"
            ) from e
        except (OSError, RuntimeError) as e:
            raise RuntimeError(
                f"CUDA driver memory history requires compatible CUDA and CUPTI: {e}"
            ) from e
        native = self._cuspy._driver_dispatch
        if native is None:
            raise RuntimeError("Cuspy did not initialize native driver callbacks")
        self._native = native
        return native

    def configure(self, mode: str | None, clear: bool) -> None:
        native = self.arm()
        if mode is not None:
            self.mode = mode
        native.configure(self.mode == "native_stacks", clear)

    def freeze(self):
        return self._native.freeze() if self._native is not None else None

    def close(self) -> None:
        if self._native is not None:
            self._native.configure(None, True)
            self._native = None
        # Keep each key until both disabling it and releasing an idle subscriber
        # succeed. A later stop can retry after a CUPTI error.
        while self._armed:
            cbid = next(iter(self._armed))
            self._cuspy._disarm_native_callback(self._domain, cbid)
            self._armed.remove(cbid)
        self._cuspy._release_subscriber_if_idle()
        atexit.unregister(self.close)
