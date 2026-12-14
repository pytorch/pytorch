"""Shared test timings on a Modal Volume. Only the driver reads or writes it."""

import hashlib
import io
import json
import queue
import re
import secrets
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from itertools import islice
from typing import Any, TypeVar

import modal
from modal.exception import Error, NotFoundError
from modal.types import FileEntry, FileEntryType

from tools.ramjet.logger import log
from tools.ramjet.times import decode, History, MAX_BYTES, stamp, TTL


VOLUME = "ramjet-timings"
ROOT = "v1/pytorch/pytorch"
INTERVAL = 15 * 60
BUDGET = 1024**3
RECENT_FILES = 128
RECENT_BYTES = MAX_BYTES
MERGE_FILES = 256
IO_WORKERS = 12
MAX_ENTRIES = 16_384
SNAPSHOT_BYTES = 4 * MAX_BYTES
_T = TypeVar("_T")
_U = TypeVar("_U")
_PROFILE = r"(?:cpu|[a-z0-9_]+x\d+)-c\d+-m\d+-p\d+-t\d+"
_GPU = re.compile(r"([a-z0-9_]+)x1-(c\d+-m\d+)-p\d+-t(\d+)")
_DAY = r"incoming/\d{4}-\d\d-\d\d"
_GENERATION = r"snapshots/\d{8}T\d{6}Z-(?:[0-9a-f]{8}|[0-9a-f]{32})"
_PATH = re.compile(
    rf"{ROOT}/({_PROFILE})/(?:"
    rf"{_DAY}/\d\d/[0-9a-f]{{32}}\.json\.gz|"
    rf"{_GENERATION}/(?:index\.json|times\.json\.gz))"
)
_DIR = re.compile(rf"{ROOT}/{_PROFILE}/(?:{_DAY}(?:/\d\d)?|{_GENERATION})")


def _inventory(
    volume: modal.Volume, *, cleanup: bool = False
) -> tuple[dict[str, list[FileEntry]], bool]:
    files: dict[str, list[FileEntry]] = {}
    dirs, parents = set(), set()
    cutoff = time.time() - INTERVAL
    truncated = False
    for i, entry in enumerate(volume.iterdir(ROOT, recursive=True)):
        if i == MAX_ENTRIES:
            truncated = True
            break
        match = _PATH.fullmatch(entry.path)
        if match and entry.type == FileEntryType.FILE:
            files.setdefault(match[1], []).append(entry)
        if cleanup:
            parents.add(entry.path.rsplit("/", 1)[0])
            if entry.type == FileEntryType.DIRECTORY and entry.mtime <= cutoff:
                if _DIR.fullmatch(entry.path):
                    dirs.add(entry.path)
    # A late upload can race directory cleanup. Never recursively delete incoming.
    for folder in islice(dirs - parents, 64):
        try:
            volume.remove_file(folder, recursive=False)
        except (OSError, Error):
            pass
    for entries in files.values():
        entries.sort(key=lambda e: (e.mtime, e.path), reverse=True)
    return files, truncated


def _parallel(fn: Callable[[_T], _U], items: list[_T]) -> Iterator[_U]:
    """Keep blocking Volume calls off the interpreter's shutdown path."""
    if len(items) < 2:
        yield from map(fn, items)
        return
    jobs: queue.SimpleQueue[tuple[_T, Future[_U]]] = queue.SimpleQueue()
    results: list[Future[_U]] = []
    for item in items:
        future: Future[_U] = Future()
        jobs.put((item, future))
        results.append(future)

    def worker() -> None:
        while True:
            try:
                item, result = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                result.set_result(fn(item))
            except Exception as error:
                result.set_exception(error)

    # Unlike daemon threads, ThreadPoolExecutor workers hold up CLI exit.
    for _ in range(min(IO_WORKERS, len(items))):
        threading.Thread(target=worker, daemon=True).start()
    for future in results:
        yield future.result()


def _read(volume: modal.Volume, path: str, limit: int) -> bytes:
    data = bytearray()
    for chunk in volume.read_file(path):
        if len(data) + len(chunk) > limit:
            return b""
        data.extend(chunk)
    return bytes(data)


def _upload(volume: modal.Volume, path: str, payload: bytes) -> bool:
    try:
        with volume.batch_upload(force=False) as batch:
            batch.put_file(io.BytesIO(payload), path)
        return True
    except FileExistsError:
        return _read(volume, path, len(payload)) == payload


def _snapshots(
    volume: modal.Volume, profile: str, entries: list[FileEntry], history: History
) -> list[str]:
    """Merge independent generations. A delayed writer can publish an older view last."""
    loaded = []
    indexes = (e for e in entries if e.path.endswith("/index.json"))
    room = SNAPSHOT_BYTES
    for entry in indexes:
        if entry.size > 4096:
            continue
        folder = entry.path.removesuffix("index.json")
        try:
            index = json.loads(_read(volume, entry.path, 4096))
            if (
                not isinstance(index, dict)
                or type(index.get("v")) is not int
                or index.get("v") != 1
                or index.get("profile") != profile
                or type(index.get("bytes")) is not int
                or not 0 < index["bytes"] <= min(MAX_BYTES, room)
            ):
                continue
            room -= index["bytes"]
            raw = _read(volume, folder + "times.json.gz", index["bytes"])
            if len(raw) != index["bytes"] or hashlib.sha256(
                raw
            ).hexdigest() != index.get("sha256"):
                continue
            record = decode(raw, profile)
            if record and "runs" in record:
                history.merge(record)
                loaded.append(folder.rstrip("/"))
        except (FileNotFoundError, NotFoundError, ValueError, RecursionError):
            continue
    return loaded


def _other(profile: str, files: dict[str, list[FileEntry]]) -> str | None:
    gpu = _GPU.fullmatch(profile)
    if not gpu:
        return None
    candidates = {}
    for name, entries in files.items():
        other = _GPU.fullmatch(name)
        if other and other[1] != gpu[1] and other.groups()[1:] == gpu.groups()[1:]:
            for e in entries:
                if not e.path.endswith("/times.json.gz"):
                    candidates[name] = e.mtime
                    break
    return max(candidates, key=candidates.__getitem__, default=None)


def _runs(
    volume: modal.Volume, profile: str, entries: list[FileEntry], limit: int, room: int
) -> Iterator[tuple[str, dict[str, Any] | None]]:
    """Download in parallel but decode one payload at a time to bound memory."""
    selected = []
    for entry in entries:
        if "/incoming/" not in entry.path:
            continue
        if not 0 < entry.size <= MAX_BYTES:
            yield entry.path, None
        elif entry.size <= room:
            selected.append(entry)
            room -= entry.size
            if len(selected) == limit or not room:
                break

    def read(entry: FileEntry) -> bytes | None:
        try:
            return _read(volume, entry.path, entry.size)
        except (FileNotFoundError, NotFoundError):
            return None

    for entry, raw in zip(selected, _parallel(read, selected)):
        if raw is None or len(raw) != entry.size:
            continue
        record = decode(raw, profile)
        if record and "run_id" in record:
            hour = record["finished_at"][:13].replace("T", "/")
            if entry.path.endswith(f"/{hour}/{record['run_id']}.json.gz"):
                yield entry.path, record
                continue
        yield entry.path, None


def fetch(profile: str) -> tuple[History, History]:
    """Read one matching machine and at most one other compatible GPU."""
    exact, fallback = History(), History()
    try:
        volume = modal.Volume.from_name(VOLUME, version=2)
        files, _ = _inventory(volume)
        for name, history in ((profile, exact), (_other(profile, files), fallback)):
            if not name or name not in files:
                continue
            _snapshots(volume, name, files[name], history)
            if RECENT_FILES:
                for _, record in _runs(
                    volume, name, files[name], RECENT_FILES, RECENT_BYTES
                ):
                    if record:
                        history.merge(record)
    except Exception as error:
        log.debug("could not load shared test times: %s", error)
    return exact, fallback


def _publish(volume: modal.Volume, profile: str, history: History) -> bool:
    """Retire inputs only if every part of the union was published and verified."""
    published = False
    for raw in history.snapshots(profile):
        if not raw or not decode(raw, profile):
            log.debug(
                "rejected invalid or oversized test timing snapshot for %s", profile
            )
            return False
        if not _publish_part(volume, profile, raw):
            return False
        published = True
    return published


def _publish_part(volume: modal.Volume, profile: str, raw: bytes) -> bool:
    """The index is the publication marker. An interrupted upload is invisible."""
    now = time.time()
    generation = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
    folder = f"{ROOT}/{profile}/snapshots/{generation}-{secrets.token_hex(16)}"
    index = {
        "v": 1,
        "profile": profile,
        "published_at": stamp(now),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    data = json.dumps(index, sort_keys=True, separators=(",", ":")).encode()
    path = f"{folder}/times.json.gz"
    verified = (
        _upload(volume, path, raw)
        and _upload(volume, f"{folder}/index.json", data)
        and _read(volume, f"{folder}/index.json", len(data)) == data
        and _read(volume, path, len(raw)) == raw
    )
    if not verified:
        log.debug("failed to verify test timing snapshot for %s", profile)
    return verified


def _compact(volume: modal.Volume, profile: str, entries: list[FileEntry]) -> set[str]:
    """Only retire inputs we actually incorporated into a verified replacement."""
    pending = [e for e in reversed(entries) if "/incoming/" in e.path]
    if not pending:
        return set()
    history = History()
    generations = _snapshots(volume, profile, entries, history)
    merged, invalid = set(), set()
    cutoff = stamp(time.time() - TTL)
    for path, record in _runs(volume, profile, pending, MERGE_FILES, MAX_BYTES):
        if (
            record
            and record["finished_at"] > cutoff
            and any(group["times_ms"] for group in record["groups"])
        ):
            history.merge(record)
            merged.add(path)
        else:
            invalid.add(path)
    if not merged:
        return invalid
    if not _publish(volume, profile, history):
        return invalid
    # Keep the newest verified input as a fallback for readers.
    return merged | invalid | set(generations[1:])


def _prune(
    volume: modal.Volume,
    files: dict[str, list[FileEntry]],
    retired: set[str],
    truncated: bool,
) -> None:
    # Treat each immutable generation as a unit so eviction never strands an index.
    units: dict[str, list[FileEntry]] = defaultdict(list)
    for entries in files.values():
        for e in entries:
            key = e.path.rsplit("/", 1)[0] if "/snapshots/" in e.path else e.path
            units[key].append(e)
    total = sum(e.size for group in units.values() for e in group)
    target = 4 * BUDGET // 5 if total >= BUDGET else BUDGET
    now = time.time()
    remove = []
    # A listing with just the payload might have raced publication of its index.
    # Never infer that an unpaired file is abandoned from a directory listing.
    for path in sorted(
        units, key=lambda key: (key not in retired, units[key][0].mtime)
    ):
        mtime = units[path][0].mtime
        if len(remove) >= MERGE_FILES * 2:
            break
        if mtime > now - INTERVAL:
            continue
        incomplete = "/snapshots/" in path and len(units[path]) != 2
        if (
            path not in retired
            and mtime > now - TTL
            and (truncated or incomplete or total <= target)
        ):
            continue
        for entry in units[path]:
            remove.append(entry.path)
            total -= entry.size

    def delete(path: str) -> None:
        try:
            volume.remove_file(path)
        except (FileNotFoundError, NotFoundError):
            pass

    list(_parallel(delete, remove))


def save(profile: str, payload: bytes) -> None:
    """Upload one immutable run after its tests finish."""
    record = decode(payload, profile)
    if not record or "run_id" not in record or not re.fullmatch(_PROFILE, profile):
        log.debug("skipping invalid test timing payload or profile")
        return
    hour = record["finished_at"][:13].replace("T", "/")
    path = f"{ROOT}/{profile}/incoming/{hour}/{record['run_id']}.json.gz"
    try:
        volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
        try:
            files, truncated = _inventory(volume)
        except (FileNotFoundError, NotFoundError):
            files, truncated = {}, False
        if (
            truncated
            or sum(e.size for group in files.values() for e in group) >= BUDGET
        ):
            log.debug("skipping test timing upload until maintenance frees space")
            return
        try:
            saved = _upload(volume, path, payload)
        except (OSError, Error):
            # The server may have committed the first upload before a timeout.
            saved = _upload(volume, path, payload)
        if not saved:
            log.debug("conflicting upload for test run %s", record["run_id"])
    except Exception as error:
        log.debug("could not share test times: %s", error)


def maintain(profile: str) -> None:
    """Compact earlier runs opportunistically while this driver's tests execute."""
    try:
        volume = modal.Volume.from_name(VOLUME, version=2)
        # A write-only election. Never unpickle shared Dict values on the driver.
        slot = int(time.time() // INTERVAL)
        try:
            slots = modal.Dict.from_name(
                f"{VOLUME}-maintenance", create_if_missing=True
            )
            if not slots.put((profile, slot), True, skip_if_exists=True):
                return
        except Exception as error:
            log.debug("could not claim timing maintenance slot: %s", error)
            slot = None
        files, truncated = _inventory(volume, cleanup=True)
        retired = set()
        try:
            if slot is not None:
                if truncated and files:
                    # A busy profile can fill the listing before we see our own.
                    profile = max(files, key=lambda name: len(files[name]))
                retired = _compact(volume, profile, files.get(profile, []))
        finally:
            _prune(volume, files, retired, truncated)
    except Exception as error:
        log.debug("could not maintain shared test times: %s", error)
