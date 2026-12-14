"""Ramjet test timings. Runs and snapshots share a versioned gzip JSON format."""

import gzip
import hashlib
import json
import re
import secrets
import statistics
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from tools.ramjet.logger import log


TTL = 30 * 24 * 3600
KEEP = 10
MAX_MS = 25 * 60 * 1000  # worker.SLOW_TEST_TIMEOUT_SECONDS
MAX_BYTES = 32 * 1024 * 1024
MAX_DECODED = 64 * 1024 * 1024
_ID = re.compile("[0-9a-f]{32}")
_MODE = re.compile("[a-zA-Z0-9_-]{1,64}")
_RUN = {"run_id", "finished_at"}
_GROUP = {"file", "source", "pool", "subprocess", "slow", "modes"}


@dataclass(frozen=True, order=True)
class Group:
    file: str  # digest of the repository-relative path
    source: str  # digest of the synced file's contents
    pool: str
    subprocess: bool
    slow: bool
    modes: tuple[str, ...]


Timings = dict[Group, dict[str, int]]  # node id digest -> milliseconds
Sample = tuple[str, str, int]  # UTC finish time, run id, milliseconds


def digest(value: str | bytes) -> str:
    data = value.encode() if isinstance(value, str) else value
    return hashlib.sha256(data).hexdigest()[:32]


def stamp(when: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(when))


def _compress(record: dict[str, Any], limit: int | None = None) -> bytes:
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"))
    if limit is not None and len(raw) > limit:
        return b""
    return gzip.compress(raw.encode(), compresslevel=6, mtime=0)


def encode(profile: str, timings: Timings) -> bytes:
    """One immutable upload. Retries should reuse the same bytes and run id."""
    return _compress(
        {
            "v": 1,
            "profile": profile,
            "run_id": secrets.token_hex(16),
            "finished_at": stamp(time.time()),
            "groups": [{**vars(g), "times_ms": times} for g, times in timings.items()],
        }
    )


def _group(row: dict[str, Any]) -> Group:
    return Group(
        row["file"],
        row["source"],
        row["pool"],
        row["subprocess"],
        row["slow"],
        tuple(row["modes"]),
    )


def _valid_ms(value: Any) -> bool:
    return type(value) is int and 0 < value <= MAX_MS


def _valid_samples(samples: Any, runs: int) -> bool:
    if not isinstance(samples, list) or not 1 <= len(samples) <= KEEP:
        return False
    seen = set()
    for pair in samples:
        if not isinstance(pair, list) or len(pair) != 2:
            return False
        index, ms = pair
        if type(index) is not int or not 0 <= index < runs or index in seen:
            return False
        seen.add(index)
        if not _valid_ms(ms):
            return False
    return True


def _valid(record: Any, profile: str) -> bool:
    if not isinstance(record, dict):
        return False
    snapshot = "runs" in record
    fields = {"v", "profile", "groups"} | ({"runs"} if snapshot else _RUN)
    if record.keys() != fields or record["profile"] != profile:
        return False
    if type(record["v"]) is not int or record["v"] != 1:
        return False
    runs = record["runs"] if snapshot else [record]
    if not isinstance(runs, list) or not isinstance(record["groups"], list):
        return False
    latest = stamp(time.time() + 300)  # allow for clock skew
    ids = set()
    for run in runs:
        if not isinstance(run, dict) or (snapshot and run.keys() != _RUN):
            return False
        key, when = run["run_id"], run["finished_at"]
        if not _ID.fullmatch(key) or key in ids:
            return False
        ids.add(key)
        if not isinstance(when, str) or len(when) != 20 or when > latest:
            return False
        if when[10] != "T" or when[-1] != "Z":
            return False
        datetime.strptime(when, "%Y-%m-%dT%H:%M:%SZ")
    data = "samples_ms" if snapshot else "times_ms"
    groups = set()
    for row in record["groups"]:
        if not isinstance(row, dict) or row.keys() != _GROUP | {data}:
            return False
        modes = row["modes"]
        if (
            not _ID.fullmatch(row["file"])
            or not _ID.fullmatch(row["source"])
            or row["pool"] not in ("pool", "solo")
            or type(row["subprocess"]) is not bool
            or type(row["slow"]) is not bool
            or not isinstance(modes, list)
            or len(modes) > 32
            or not all(_MODE.fullmatch(mode) for mode in modes)
            or modes != sorted(set(modes))
        ):
            return False
        group = _group(row)
        if group in groups or not isinstance(row[data], dict):
            return False
        groups.add(group)
        for key, value in row[data].items():
            if not _ID.fullmatch(key):
                return False
            if snapshot:
                if not _valid_samples(value, len(runs)):
                    return False
            elif not _valid_ms(value):
                return False
    return True


def decode(payload: bytes, profile: str) -> dict[str, Any] | None:
    """Treat an invalid, oversized or incompatible shared file as a cache miss."""
    if not isinstance(payload, bytes) or len(payload) > MAX_BYTES:
        return None
    try:
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)  # one gzip member
        raw = decoder.decompress(payload, MAX_DECODED + 1)
        if len(raw) > MAX_DECODED or not decoder.eof or decoder.unused_data:
            return None
        record = json.loads(raw.decode())
        return record if _valid(record, profile) else None
    except (TypeError, ValueError, RecursionError, zlib.error):
        return None


class History:
    """The newest distinct observations for one machine profile."""

    def __init__(self) -> None:
        self.samples: dict[Group, dict[str, list[Sample]]] = {}
        self._finished: dict[str, str] = {}
        self._revisions: dict[Group, list[Group]] | None = None

    def merge(self, record: dict[str, Any]) -> None:
        """Merge a decoded run or snapshot, expiring by the original finish time."""
        cutoff = stamp(time.time() - TTL)
        snapshot = "runs" in record
        runs = record["runs"] if snapshot else [record]
        fresh = {}
        overlap = False
        for index, run in enumerate(runs):
            when, run_id = run["finished_at"], run["run_id"]
            if when <= cutoff:
                continue
            if run_id in self._finished:
                if self._finished[run_id] != when:
                    continue
                overlap = True
            self._finished[run_id] = when
            fresh[index] = when, run_id
        if not fresh:
            return
        self._revisions = None
        data = "samples_ms" if snapshot else "times_ms"
        for row in record["groups"]:
            group = _group(row)
            cases = self.samples.setdefault(group, {})
            for key, value in row[data].items():
                pairs = value if snapshot else ((0, value),)
                observations = [(*fresh[i], ms) for i, ms in pairs if i in fresh]
                if not observations:
                    continue
                previous = cases.get(key)
                if previous:
                    observations.extend(previous)
                observations.sort()
                # Two snapshots can retain different cases from the same run.
                if overlap and previous:
                    observations = list({s[1]: s for s in observations}.values())
                del observations[:-KEEP]
                cases[key] = observations
            if not cases:
                del self.samples[group]

    def seconds(self, group: Group, key: str) -> float | None:
        observations = self.samples.get(group, {}).get(key)
        if not observations:
            return None
        return statistics.median(ms for _, _, ms in observations) / 1000

    def previous_seconds(self, group: Group, key: str) -> float | None:
        """Use the median from the latest other revision that ran this case."""
        if not group.source or "skipped" in group.modes:
            return None
        if self._revisions is None:
            self._revisions = {}
            for other in self.samples:
                match = replace(other, source="")
                self._revisions.setdefault(match, []).append(other)
        revisions = self._revisions.get(replace(group, source=""), ())
        latest = max(
            (g for g in revisions if g != group and key in self.samples[g]),
            key=lambda g: self.samples[g][key][-1][:2],
            default=None,
        )
        return self.seconds(latest, key) if latest is not None else None

    def snapshot(self, profile: str, *, limit: int | None = None) -> bytes:
        """Index original runs once. Return empty bytes if the JSON exceeds limit."""
        if limit is not None:
            # Reject obviously oversized histories before materializing pairs.
            # Count the group header, each quoted hash and each [0,1] pair.
            minimum = sum(
                150
                + sum(map(len, group.modes))
                + 37 * len(cases)
                + 6 * sum(map(len, cases.values()))
                for group, cases in self.samples.items()
            )
            if minimum > limit:
                return b""
        runs = sorted(
            {
                (when, run_id)
                for cases in self.samples.values()
                for observations in cases.values()
                for when, run_id, _ in observations
            }
        )
        index = {run_id: i for i, (_, run_id) in enumerate(runs)}
        groups = []
        for group, cases in sorted(self.samples.items()):
            samples = {
                key: [(index[run_id], ms) for _, run_id, ms in observations]
                for key, observations in cases.items()
            }
            groups.append({**vars(group), "samples_ms": samples})
        return _compress(
            {
                "v": 1,
                "profile": profile,
                "runs": [{"finished_at": t, "run_id": i} for t, i in runs],
                "groups": groups,
            },
            limit,
        )

    def snapshots(self, profile: str) -> Iterator[bytes]:
        """Split oversized snapshots without losing samples. Empty bytes signal failure."""
        if not self.samples:
            return
        payload = self.snapshot(profile, limit=MAX_DECODED)
        if payload and len(payload) <= MAX_BYTES:
            yield payload
            return
        del payload
        if len(self.samples) > 1:
            groups = sorted(self.samples.items())
            mid = len(groups) // 2
            parts = dict(groups[:mid]), dict(groups[mid:])
        else:
            group, cases = next(iter(self.samples.items()))
            if len(cases) > 1:
                items = sorted(cases.items())
                mid = len(items) // 2
                parts = {group: dict(items[:mid])}, {group: dict(items[mid:])}
            else:
                key, rows = next(iter(cases.items()))
                mid = len(rows) // 2
                if mid == 0:
                    log.debug("one timing sample too large for %s", profile)
                    yield b""
                    return
                parts = {group: {key: rows[:mid]}}, {group: {key: rows[mid:]}}
        for samples in parts:
            part = History()
            part.samples = samples
            yield from part.snapshots(profile)
