"""Order host-driven transport operations on CUDA streams.

A host callback enqueued on the stream schedules the transfer on a shared
asyncio loop, which awaits it and signals a pinned completion flag. A stream memory wait
holds later stream work until that flag is set, so no kernel occupies SMs while
the transfer runs. The callback itself never blocks: CUDA forbids CUDA calls
from host callbacks, and blocking on native CUDA work can deadlock graph replay.
The shared parts are in ``_stream_ordering.py``.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

import torch

from ._stream_ordering import _fatal, _HostFn, _NUM_SLOTS, _StreamOrdering


_CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING = 118
_CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER = 100
_CU_STREAM_WAIT_VALUE_GEQ = 0

_libcuda: ctypes.CDLL | None = None


def _driver() -> ctypes.CDLL:
    global _libcuda
    if _libcuda is None:
        if sys.platform != "linux":
            raise RuntimeError("CUDA stream transfers require Linux")
        # cuLaunchHostFunc is called directly: callback userdata owned by
        # binding libraries may be released after a captured node first runs.
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuLaunchHostFunc.argtypes = [ctypes.c_void_p, _HostFn, ctypes.c_void_p]
        lib.cuStreamWaitValue32_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint,
        ]
        lib.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        _libcuda = lib
    return _libcuda


def _check(result: int, what: str) -> None:
    if result:
        raise RuntimeError(f"{what} failed with CUDA driver error {result}")


class _CudaStreamOrdering(_StreamOrdering):
    """Orders transfers on one CUDA stream: ``cuLaunchHostFunc`` starts each
    transfer and ``cuStreamWaitValue32`` waits for its pinned flag."""

    _backend = "CUDA"

    def __init__(self, stream: torch.Stream) -> None:
        driver = _driver()
        ordering = ctypes.c_int()
        _check(
            driver.cuDeviceGetAttribute(
                ctypes.byref(ordering),
                _CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING,
                stream.device.index,
            ),
            "cuDeviceGetAttribute",
        )
        # Host-observed completion must imply that device consumers can read
        # remote writes without an explicit flush.
        if ordering.value < _CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER:
            raise RuntimeError(
                "CUDA stream transfers require native GPUDirect RDMA write ordering"
            )
        super().__init__(stream)
        self._driver = driver
        # Pinned memory is device-mapped at the same address under UVA.
        self._flags = torch.zeros(_NUM_SLOTS, dtype=torch.int32, pin_memory=True)

    def _flag(self, slot: int) -> ctypes.c_uint32:
        return ctypes.c_uint32.from_address(self._flags.data_ptr() + slot * 4)

    def _capturing(self) -> bool:
        return self._stream.is_capturing()

    def _reset(self, slot: int) -> None:
        self._flag(slot).value = 0

    def _complete(self, slot: int) -> None:
        self._flag(slot).value = 1

    def _launch(self, callback: Any, slot: int) -> Any:
        _check(
            self._driver.cuLaunchHostFunc(self._stream.native_handle, callback, None),
            "cuLaunchHostFunc",
        )
        try:
            _check(
                self._driver.cuStreamWaitValue32_v2(
                    self._stream.native_handle,
                    self._flags.data_ptr() + slot * 4,
                    1,
                    _CU_STREAM_WAIT_VALUE_GEQ,
                ),
                "cuStreamWaitValue32",
            )
        except BaseException as error:
            _fatal("CUDA stream transfer completion wait failed", error)
        return callback
