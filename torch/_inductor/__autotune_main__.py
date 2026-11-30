import argparse
import contextlib
import logging
import sys

from torch._inductor.autotune_process import TuningProcess
from torch._inductor.compile_worker.utils import (
    _async_compile_initializer,
    _open_pipe_from_parent,
    _open_parent_process,
)


log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=int)
    parser.add_argument("--parent-creation-time", type=int)
    parser.add_argument("--read-fd", type=int)
    parser.add_argument("--write-fd", type=int)
    args = parser.parse_args()
    if sys.platform != "win32":
        read_pipe = _open_pipe_from_parent(args.read_fd, "rb")
        write_pipe = _open_pipe_from_parent(args.write_fd, "wb")
        try:
            _async_compile_initializer(args.parent)
            TuningProcess.process_main(read_pipe, write_pipe)
        except Exception:
            log.exception("Uncaught exception in autotune subprocess")
        finally:
            read_pipe.close()
            write_pipe.close()
        return

    parent_handle = None
    try:
        with contextlib.ExitStack() as stack:
            parent_handle = _open_parent_process(args.parent, args.parent_creation_time)
            read_pipe = stack.enter_context(
                _open_pipe_from_parent(args.read_fd, "rb", parent_handle)
            )
            write_pipe = stack.enter_context(
                _open_pipe_from_parent(args.write_fd, "wb", parent_handle)
            )
            watchdog_handle = parent_handle
            parent_handle = None
            _async_compile_initializer(args.parent, parent_handle=watchdog_handle)
            TuningProcess.send(None, write_pipe)
            TuningProcess.process_main(read_pipe, write_pipe)
    except Exception:
        log.exception("Uncaught exception in autotune subprocess")
        raise
    finally:
        if parent_handle is not None:
            import _winapi

            _winapi.CloseHandle(parent_handle)


if __name__ == "__main__":
    main()
