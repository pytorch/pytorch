# mypy: allow-untyped-defs
# !/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Taken and modified from original source:
# https://eli.thegreenplace.net/2015/redirecting-all-kinds-of-stdout-in-python/
import ctypes
import errno
import logging
import os
import sys
from contextlib import contextmanager, ExitStack
from functools import partial


IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"


logger = logging.getLogger(__name__)


_WIN32_STD_HANDLE = {
    "stdout": -11,  # STD_OUTPUT_HANDLE
    "stderr": -12,  # STD_ERROR_HANDLE
}


def get_libc():
    if IS_MACOS:
        logger.warning("NOTE: Redirects are currently not supported in MacOs.")
        return None
    elif IS_WINDOWS:
        for lib_name in ("ucrtbase", "msvcrt", "msvcr110", "msvcr100"):
            try:
                lib = ctypes.CDLL(lib_name)
                logger.debug("Loaded Windows C runtime: %s", lib_name)
                return lib
            except OSError:
                continue
        raise RuntimeError(
            "Could not load a C runtime DLL on Windows (tried: ucrtbase, msvcrt, "
            "msvcr110, msvcr100). Redirects cannot function without a CRT."
        )
    else:
        return ctypes.CDLL("libc.so.6")


libc = get_libc()


def _c_std(stream: str):
    if IS_WINDOWS:
        stream_index = 2 if stream == "stderr" else 1
        try:
            iob_func = libc.__acrt_iob_func
            iob_func.restype = ctypes.POINTER(ctypes.c_void_p)
            iob_func.argtypes = [ctypes.c_uint]
            return iob_func(stream_index)
        except AttributeError:
            pass
        try:
            legacy_index = 2 if stream == "stderr" else 1
            iob = (ctypes.POINTER(ctypes.c_void_p) * 3).in_dll(libc, "_iob")
            return iob[legacy_index]
        except (AttributeError, OSError) as err:
            raise RuntimeError(
                f"Could not resolve C-runtime FILE* for '{stream}'. "
                "Neither __acrt_iob_func nor _iob are available in the loaded CRT."
            ) from err
    return ctypes.c_void_p.in_dll(libc, stream)


_VALID_STD = {"stdout", "stderr"}


if IS_WINDOWS:  # libc is None on macOS; all of the below is Windows-only
    import io as _io
    import msvcrt as _msvcrt

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]

    _crt_dup = libc._dup
    _crt_dup2 = libc._dup2
    _crt_dup.restype = ctypes.c_int
    _crt_dup.argtypes = [ctypes.c_int]
    _crt_dup2.restype = ctypes.c_int
    _crt_dup2.argtypes = [ctypes.c_int, ctypes.c_int]

    @contextmanager
    def redirect(std: str, to_file: str):
        """
        Redirect ``std`` (one of ``"stdout"`` or ``"stderr"``) to a file at ``to_file``.

        On Windows this performs a four-layer redirect:

        1. ``sys.stdout``/``sys.stderr`` -- rewired to a new TextIOWrapper so
           Python's ``print()`` writes to the destination file.
        2. CRT fd (``_dup2``) -- captures C ``printf`` and UCRT ``FILE*`` writers.
        3. Win32 ``SetStdHandle`` -- captures native code using ``WriteFile``/
           ``WriteConsole`` directly, including HIP/ROCm.
        4. ``fflush`` before each switch -- prevents lost output from CRT buffering.

        .. note:: If ROCm/HIP caches the Win32 HANDLE before this redirect runs
                  (e.g. at ``import torch`` time), set up the redirect *before*
                  importing torch/ROCm to capture all output.

        .. warning:: On Windows the temporary Python stream uses the
                     destination file descriptor, which closes on exit.
                     Reconfigure logging handlers and ``faulthandler`` that
                     captured this stream or descriptor before reusing them.

        Directory of ``to_file`` is assumed to exist. The destination file is
        overwritten if it already exists.
        """
        if std not in _VALID_STD:
            raise ValueError(
                f"unknown standard stream <{std}>, must be one of {_VALID_STD}"
            )

        std_fd = 1 if std == "stdout" else 2
        win32_handle_id = _WIN32_STD_HANDLE[std]
        orig_sys_std = getattr(sys, std)
        orig_fd_dup = _crt_dup(std_fd)
        if orig_fd_dup == -1:
            raise OSError(f"CRT _dup failed for {std} (fd={std_fd})")
        orig_win32_handle = _kernel32.GetStdHandle(win32_handle_id)

        with open(to_file, mode="w+b") as dst:
            dst_fd = dst.fileno()

            try:
                libc.fflush(_c_std(std))
            except Exception:
                pass
            try:
                orig_sys_std.flush()
            except Exception:
                pass

            _kernel32.SetStdHandle(
                win32_handle_id,
                _msvcrt.get_osfhandle(dst_fd),  # pyrefly: ignore [missing-attribute]
            )

            if _crt_dup2(dst_fd, std_fd) == -1:
                raise OSError(f"CRT _dup2 failed redirecting {std}")

            new_sys_std = _io.TextIOWrapper(
                open(dst_fd, mode="wb", closefd=False),  # noqa: SIM115
                encoding=orig_sys_std.encoding or "utf-8",
                errors="replace",
                line_buffering=True,
            )
            setattr(sys, std, new_sys_std)

            try:
                yield
            finally:
                try:
                    new_sys_std.flush()
                except Exception:
                    pass
                try:
                    libc.fflush(_c_std(std))
                except Exception:
                    pass

                setattr(sys, std, orig_sys_std)
                _crt_dup2(orig_fd_dup, std_fd)
                os.close(orig_fd_dup)
                _kernel32.SetStdHandle(win32_handle_id, orig_win32_handle)

else:

    @contextmanager
    def _redirect_fd(std_fd: int, to_file: str):
        """Redirect a standard descriptor, preserving its inheritance flag."""
        with ExitStack() as stack:
            try:
                saved_fd = os.dup(std_fd)
            except OSError as exc:
                if exc.errno != errno.EBADF:
                    raise
                # Reserve std_fd so cached writes cannot reach a new file.
                restore_fd = partial(_redirect_to_devnull, std_fd)
            else:
                stack.callback(os.close, saved_fd)
                restore_fd = partial(
                    os.dup2, saved_fd, std_fd, inheritable=os.get_inheritable(std_fd)
                )

            # Opening the destination can itself allocate std_fd.
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            destination_fd = os.open(to_file, flags, 0o666)
            if destination_fd == std_fd:
                os.set_inheritable(std_fd, True)
            else:
                try:
                    os.dup2(destination_fd, std_fd)
                finally:
                    os.close(destination_fd)
            stack.callback(restore_fd)
            yield

    def _redirect_to_devnull(std_fd: int) -> None:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), std_fd, inheritable=False)

    @contextmanager
    def redirect(std: str, to_file: str):
        """Temporarily redirect stdout or stderr to ``to_file``.

        Set ``std`` to ``"stdout"`` (fd 1) or ``"stderr"`` (fd 2). Redirecting
        the descriptor also captures C stdio and child process output.
        If the Python stream is missing, has no descriptor, or uses a
        different descriptor, temporarily install a stream on the standard
        descriptor. Existing references to a separate Python stream keep
        writing to their original destination.

        On exit, restore the original Python stream and descriptor. If the
        descriptor was closed on entry, leave it pointing to /dev/null so
        retained handlers cannot write into a file that reuses its number.

        The destination directory must exist. Any existing file is overwritten.

        .. note:: Buffering can change the order in which output from different
                  sources appears in the file.

        Usage::

            # Equivalent to redirect("stdout", "/tmp/stdout.log").
            with redirect_stdout("/tmp/stdout.log"):
                print("python stdouts are redirected")
                libc = ctypes.CDLL("libc.so.6")
                libc.printf(b"c stdouts are also redirected")
                os.system("echo system stdouts are also redirected")

            print("stdout restored")
        """
        if std not in _VALID_STD:
            raise ValueError(
                f"unknown standard stream <{std}>, must be one of {_VALID_STD}"
            )

        c_stream = _c_std(std)
        original_stream = getattr(sys, std)
        std_fd = 1 if std == "stdout" else 2
        try:
            should_replace_stream = original_stream.fileno() != std_fd
        except (AttributeError, OSError):
            # Some streams lack fileno(). Others, such as io.StringIO, raise
            # io.UnsupportedOperation, a subclass of OSError.
            should_replace_stream = True

        libc.fflush(c_stream)
        if original_stream is not None:
            original_stream.flush()
        with _redirect_fd(std_fd, to_file):
            active_stream = original_stream
            if should_replace_stream:
                # Wrap the standard fd directly so logging handlers and
                # faulthandler remain usable after the redirect exits.
                active_stream = os.fdopen(
                    std_fd,
                    "w",
                    closefd=False,
                    buffering=1,
                    encoding=getattr(original_stream, "encoding", None) or "utf-8",
                    errors="replace",
                )
                setattr(sys, std, active_stream)
            try:
                yield
            finally:
                if should_replace_stream:
                    setattr(sys, std, original_stream)
                libc.fflush(c_stream)
                active_stream.flush()


redirect_stdout = partial(redirect, "stdout")
redirect_stderr = partial(redirect, "stderr")
