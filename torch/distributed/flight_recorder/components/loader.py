# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import gc
import os
import pickle
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from torch.distributed.flight_recorder.components.fr_logger import FlightRecorderLogger


__all__ = [
    "read_dump",
    "read_dir",
]


logger: FlightRecorderLogger = FlightRecorderLogger()


class _InvalidDump(Exception):
    pass


def read_dump(prefix: str, filename: str) -> dict[str, str | int | list[Any]]:
    basename = os.path.basename(filename)

    rank = int(basename[len(prefix) :])
    host_name = f"host_rank{rank}"

    with open(filename, "rb") as infile:
        try:
            dump = pickle.load(infile)
        except (EOFError, pickle.UnpicklingError) as exc:
            # Empty and truncated pickle streams can raise either exception.
            raise _InvalidDump(f"{type(exc).__name__}: {exc}") from exc

    entries = dump["entries"]
    version = dump["version"]
    pg_config = dump["pg_config"]

    return {
        "host_name": host_name,
        "rank": rank,
        "entries": entries,
        "version": version,
        "pg_config": pg_config,
    }


exp = re.compile(r"([\w\-\_]*?)(\d+)$")
# A torchelastic restart's dumps: restart<n>.<prefix><rank>, next to the first
# attempt's <prefix><rank> (see DebugInfoWriter::getWriter).
_restart_file = re.compile(r"restart(\d+)\.")


def _restart_of(filename: str) -> int:
    m = _restart_file.match(filename)
    return int(m.group(1)) if m else 0


def _determine_prefix(files: list[str]) -> str:
    """If the user doesn't specify a prefix, but does pass a dir full of similarly-prefixed files, we should be able to
    infer the common prefix most of the time.  But if we can't confidently infer, just fall back to requiring the user
    to specify it
    """
    possible_prefixes: defaultdict[str, set[int]] = defaultdict(set)
    for f in files:
        m = exp.search(f)
        if m:
            p, r = m.groups()
            possible_prefixes[p].add(int(r))
    if len(possible_prefixes) == 1:
        prefix = next(iter(possible_prefixes))
        logger.debug("Inferred common prefix %s", prefix)
        return prefix
    else:
        raise ValueError(
            "Unable to automatically determine the common prefix for the trace file names. "
            "Please specify --prefix argument manually"
        )


@contextmanager
def _disable_gc() -> Iterator[None]:
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def read_dir(
    args: argparse.Namespace, skipped_dump_files: list[str] | None = None
) -> tuple[dict[str, dict[str, Any]], str]:
    """Loads every dump in args.trace_dir. A dump that cannot be read (empty,
    truncated or corrupt) is skipped with a warning, and its path appended to
    skipped_dump_files if given."""
    with _disable_gc():
        prefix = args.prefix
        details = {}
        t0 = time.time()
        version = ""
        filecount = 0
        if not os.path.isdir(args.trace_dir):
            raise AssertionError(f"folder {args.trace_dir} does not exist")
        for root, _, files in os.walk(args.trace_dir):
            if prefix is None:
                prefix = _determine_prefix(files)
            for f in files:
                if (offset := f.find(prefix)) == -1:
                    continue
                if not f[offset + len(prefix) :].isdigit():
                    continue
                filename = os.path.join(root, f)
                try:
                    dump = read_dump(f[:offset] + prefix, filename)
                except _InvalidDump as exc:
                    logger.warning("Skipping unreadable dump %s: %s", filename, exc)
                    if skipped_dump_files is not None:
                        skipped_dump_files.append(filename)
                    continue
                details[f] = dump
                filecount += 1
                if not version:
                    version = str(details[f]["version"])
        tb = time.time()
        if len(details) <= 0:
            raise AssertionError(
                f"no files loaded from {args.trace_dir} with prefix {prefix}"
            )
        # Dumps of different attempts do not match up: keep one attempt. By
        # default the one with the most dumps (the latest of those): an attempt
        # cut short, e.g. at startup, can leave a single dump.
        counts = Counter(_restart_of(f) for f in details)
        restart = getattr(args, "restart", None)
        if restart is None and len(counts) > 1:
            restart = max(counts, key=lambda r: (counts[r], r))
        if restart is not None:
            if restart not in counts:
                raise AssertionError(
                    f"no dumps of restart {restart} in {args.trace_dir}; "
                    f"found restarts {sorted(counts)}"
                )
            if len(counts) > 1:
                logger.warning(
                    "%s holds dumps of torchelastic restarts %s (restart: "
                    "dumps); analyzing restart %s only (--restart picks another)",
                    args.trace_dir,
                    dict(sorted(counts.items())),
                    restart,
                )
            details = {f: d for f, d in details.items() if _restart_of(f) == restart}
            version = str(next(iter(details.values()))["version"])
        logger.debug("loaded %s files in %ss", filecount, tb - t0)
        return details, version
