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
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from torch.distributed.flight_recorder.components.fr_logger import FlightRecorderLogger


__all__ = [
    "read_dump",
    "read_dir",
]


logger: FlightRecorderLogger = FlightRecorderLogger()


def read_dump(prefix: str, filename: str) -> dict[str, str | int | list[Any]]:
    basename = os.path.basename(filename)

    rank = int(basename[len(prefix) :])
    host_name = f"host_rank{rank}"

    with open(filename, "rb") as infile:
        dump = pickle.load(infile)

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
# Matches restart<n>.<prefix><rank> dump files.
_restart_file = re.compile(r"restart(\d+)\.")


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


def _collect_candidates(
    trace_dir: str, prefix: str | None
) -> tuple[defaultdict[int, list[tuple[str, str]]], str | None]:
    candidates: defaultdict[int, list[tuple[str, str]]] = defaultdict(list)
    prefix_has_restart = prefix is not None and _restart_file.match(prefix) is not None
    for root, _, files in os.walk(trace_dir):
        if not files:
            continue
        if prefix is None:
            prefix = _determine_prefix(files)
            prefix_has_restart = _restart_file.match(prefix) is not None
        for f in files:
            if f.startswith(".") and not prefix.startswith("."):
                continue
            m = _restart_file.match(f)
            start = m.end() if m and not prefix_has_restart else 0
            offset = f.find(prefix, start)
            if offset == -1 or not f[offset + len(prefix) :].isdigit():
                continue
            candidates[int(m.group(1)) if m else 0].append(
                (f[: offset + len(prefix)], os.path.join(root, f))
            )
    return candidates, prefix


def _load_attempt(
    items: list[tuple[str, str]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    attempt_details: dict[str, dict[str, Any]] = {}
    attempt_skipped: list[str] = []
    for dump_prefix, filename in items:
        try:
            attempt_details[os.path.basename(filename)] = read_dump(
                dump_prefix, filename
            )
        except (EOFError, pickle.UnpicklingError) as exc:
            logger.warning(
                "Skipping unreadable dump %s: %s: %s",
                filename,
                type(exc).__name__,
                exc,
            )
            attempt_skipped.append(filename)
    return attempt_details, attempt_skipped


def read_dir(
    args: argparse.Namespace, skipped_dump_files: list[str] | None = None
) -> tuple[dict[str, dict[str, Any]], str]:
    """Loads dumps for one restart attempt from args.trace_dir (args.restart if
    set, otherwise the attempt with the most readable dumps, ties broken by
    latest restart id). Unreadable dumps are skipped with a warning and
    appended to skipped_dump_files if given."""
    with _disable_gc():
        requested = getattr(args, "restart", None)
        t0 = time.time()
        if not os.path.isdir(args.trace_dir):
            raise AssertionError(f"folder {args.trace_dir} does not exist")
        candidates, prefix = _collect_candidates(args.trace_dir, args.prefix)
        if not candidates:
            raise AssertionError(
                f"no files loaded from {args.trace_dir} with prefix {prefix}"
            )
        if requested is not None and requested not in candidates:
            raise AssertionError(
                f"no dumps of restart {requested} in {args.trace_dir}; "
                f"found restarts {sorted(candidates)}"
            )

        order = (
            [(requested, candidates[requested])]
            if requested is not None
            else sorted(
                candidates.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True
            )
        )
        details: dict[str, dict[str, Any]] = {}
        selected_restart = -1
        selected_skipped: list[str] = []
        all_skipped: list[str] = []
        for restart_id, items in order:
            if (len(items), restart_id) < (len(details), selected_restart):
                break
            attempt_details, attempt_skipped = _load_attempt(items)
            all_skipped.extend(attempt_skipped)
            if attempt_details and (len(attempt_details), restart_id) > (
                len(details),
                selected_restart,
            ):
                details = attempt_details
                selected_restart = restart_id
                selected_skipped = attempt_skipped

        tb = time.time()
        if not details:
            if skipped_dump_files is not None:
                skipped_dump_files.extend(all_skipped)
            suffix = f" (restart {requested})" if requested is not None else ""
            unreadable = (
                f"; skipped {len(all_skipped)} unreadable file(s)"
                if all_skipped
                else ""
            )
            raise AssertionError(
                f"no files loaded from {args.trace_dir} with prefix {prefix}"
                f"{suffix}{unreadable}"
            )
        if requested is None and len(candidates) > 1:
            logger.warning(
                "%s holds dumps of torchelastic restarts %s (restart: "
                "candidate files); analyzing restart %s (%s readable) only "
                "(--restart picks another)",
                args.trace_dir,
                {r: len(v) for r, v in sorted(candidates.items())},
                selected_restart,
                len(details),
            )
        version = str(next(iter(details.values()))["version"])
        if skipped_dump_files is not None:
            skipped_dump_files.extend(selected_skipped)
        logger.debug("loaded %s files in %ss", len(details), tb - t0)
        return details, version
