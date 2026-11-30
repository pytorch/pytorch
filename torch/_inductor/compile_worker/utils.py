import contextlib
import os
import signal
import sys
from collections.abc import Iterator
from threading import Thread
from time import sleep
from typing import Any, IO

from torch._inductor.compile_worker import watchdog


_IN_TOPLEVEL_PROCESS = True


@contextlib.contextmanager
def _subprocess_pipe_fds(
    fds: tuple[int, ...],
) -> Iterator[tuple[tuple[int, ...], dict[str, Any]]]:
    if sys.platform != "win32":
        yield fds, {"pass_fds": fds}
        return

    import msvcrt

    if any(os.get_inheritable(descriptor) for descriptor in fds):
        raise ValueError("Autotune pipe descriptors must be non-inheritable")
    yield tuple(msvcrt.get_osfhandle(descriptor) for descriptor in fds), {
        "close_fds": True
    }


def _open_pipe_from_parent(
    descriptor: int, mode: str, parent_handle: int | None = None
) -> IO[bytes]:
    if sys.platform == "win32":
        import _winapi
        import msvcrt

        if parent_handle is None:
            raise ValueError("A parent process handle is required on Windows")
        handle = _winapi.DuplicateHandle(
            parent_handle,
            descriptor,
            _winapi.GetCurrentProcess(),
            0,
            False,
            _winapi.DUPLICATE_SAME_ACCESS,
        )
        flags = os.O_BINARY | (os.O_RDONLY if mode == "rb" else os.O_WRONLY)
        try:
            descriptor = msvcrt.open_osfhandle(handle, flags)
        except BaseException:
            _winapi.CloseHandle(handle)
            raise
    try:
        if sys.platform == "win32":
            os.set_inheritable(descriptor, False)
        return os.fdopen(descriptor, mode)
    except BaseException:
        os.close(descriptor)
        raise


def in_toplevel_process() -> bool:
    global _IN_TOPLEVEL_PROCESS
    return _IN_TOPLEVEL_PROCESS


def _get_process_creation_time(process_handle: int | None = None) -> int:
    import ctypes
    import _winapi
    from ctypes import wintypes

    if process_handle is None:
        process_handle = _winapi.GetCurrentProcess()
    get_process_times = ctypes.WinDLL("kernel32", use_last_error=True).GetProcessTimes
    get_process_times.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
    )
    get_process_times.restype = wintypes.BOOL
    creation_time = wintypes.FILETIME()
    exit_time = wintypes.FILETIME()
    kernel_time = wintypes.FILETIME()
    user_time = wintypes.FILETIME()
    if not get_process_times(
        process_handle,
        ctypes.byref(creation_time),
        ctypes.byref(exit_time),
        ctypes.byref(kernel_time),
        ctypes.byref(user_time),
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return (creation_time.dwHighDateTime << 32) | creation_time.dwLowDateTime


def _open_parent_process(parent_pid: int, creation_time: int | None = None) -> int:
    import _winapi

    handle = _winapi.OpenProcess(
        _winapi.SYNCHRONIZE | _winapi.PROCESS_DUP_HANDLE | 0x1000, False, parent_pid
    )
    try:
        if creation_time is not None and _get_process_creation_time(handle) != creation_time:
            raise RuntimeError("Autotune parent process identity changed")
        if _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_TIMEOUT:
            raise RuntimeError("Autotune parent process has exited")
        return handle
    except BaseException as error:
        try:
            _winapi.CloseHandle(handle)
        except BaseException as cleanup_error:
            error.add_note(f"Autotune parent handle cleanup failed: {cleanup_error!r}")
        raise


# If this process dies abnormally (e.g. segfault)
# it will not shut down the workers. Instead,
# the workers will have their parent reassigned to the
# init process. This launches a separate thread to
# watch for the worker getting reassigned,
# and cleans it up in this case.
#
# This function cannot be an inner function since otherwise mp_context="spawn" would
# not work for ProcessPoolExecutor since inner functions cannot be pickled.
def _async_compile_initializer(
    orig_ppid: int,
    close_fds: tuple[int, ...] = (),
    *,
    parent_handle: int | None = None,
) -> None:
    # In fork mode a worker inherits the sidecar's entire fd table, including the
    # sidecar<->parent pipes. The worker must not keep those open: holding the
    # result pipe's write end would stop the parent from ever seeing EOF when the
    # sidecar dies. The caller only passes these fds under fork; under spawn the
    # worker doesn't inherit them and the same integers would name unrelated fds
    # the fresh interpreter reused, so closing them there would be silent
    # corruption (the OSError guard wouldn't catch it) rather than a no-op.
    for fd in close_fds:
        try:
            os.close(fd)
        except OSError:
            pass

    import torch._C

    global _parent_handle
    _parent_handle = parent_handle
    if parent_handle is not None:
        import _winapi

        def run() -> None:
            try:
                status = _winapi.WaitForSingleObject(parent_handle, _winapi.INFINITE)
                if status == _winapi.WAIT_OBJECT_0:
                    os._exit(1)
                raise OSError(f"Unexpected parent wait status: {status}")
            finally:
                _winapi.CloseHandle(parent_handle)
    else:

        def run() -> None:
            while True:
                sleep(60)
                if orig_ppid != os.getppid():
                    os.kill(os.getpid(), signal.SIGKILL)

    global _watchdog_thread, _original_parent
    _original_parent = orig_ppid
    _watchdog_thread = Thread(target=run, daemon=True)
    _watchdog_thread.start()
    # Ignore Ctrl-C (i.e. SIGINT) sent to pool workers to avoid meaningless log spam.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # Install a crash handler to print out the stacktrace for SEGV
    torch._C._initCrashHandler()

    # Set a bit to distinguish async_compile subprocesses from the toplevel process.
    global _IN_TOPLEVEL_PROCESS
    _IN_TOPLEVEL_PROCESS = False

    # Claim a heartbeat slot so the sidecar watchdog can report this worker's
    # compile phase (no-op unless the sidecar allocated the shared buffer).
    watchdog.init_worker_slot()


_watchdog_thread: Thread | None = None
_original_parent: int | None = None
_parent_handle: int | None = None


def has_parent_changed() -> bool:
    if sys.platform == "win32" and _parent_handle is not None:
        import _winapi

        return (
            _winapi.WaitForSingleObject(_parent_handle, 0) == _winapi.WAIT_OBJECT_0
        )
    return _original_parent != os.getppid()
