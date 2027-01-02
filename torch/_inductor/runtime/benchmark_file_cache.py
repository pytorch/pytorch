"""Persist a private Inductor benchmark cache as a scoped MegaCache snapshot.

Use recording() around one compile. Supply device and compiler
identity for legacy timings. Native load_cache_artifacts() skips timings
without a matching environment. Policy-bound timings require a matching
performance_policy. make_bundle() stops observation and collects worker
writes and untouched restored entries.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self, TYPE_CHECKING
from typing_extensions import override

from torch.compiler._cache import (
    CacheArtifact,
    CacheArtifactFactory,
    CacheArtifactManager,
)
from torch.utils._filelock import FileLock
from torch.utils._ordered_set import OrderedSet

from .. import config
from .cache_dir_utils import cache_dir


if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch.utils._config_module import ContextDecorator


log: logging.Logger = logging.getLogger(__name__)
MAX_BUNDLE_BYTES = 16 * 1024 * 1024
MAX_ENTRY_BYTES = 256 * 1024
MAX_ENTRIES = 20000
SCHEMA = 2
_PATH = re.compile(r"[a-z0-9]{2}/[a-z0-9]{32,128}\.(best_config|kernel_perf)")
_MARKER = ".benchmark_file_cache.json"
_RECORDING = ".benchmark_recording"
SPILL_REJECTIONS = "spill_rejections"
ASSERTION_FALLBACKS = "assertion_fallbacks"
_FEATURES = frozenset((SPILL_REJECTIONS, ASSERTION_FALLBACKS))


def scoped_features(features: frozenset[str]) -> ContextDecorator:
    if not isinstance(features, frozenset) or not features <= _FEATURES:
        raise ValueError(f"invalid benchmark cache features: {features!r}")
    return config.patch({"triton.benchmark_cache_features": tuple(sorted(features))})


def feature_enabled(name: str) -> bool:
    features = config.triton.benchmark_cache_features
    if not isinstance(features, (tuple, list)) or any(
        not isinstance(feature, str) or feature not in _FEATURES for feature in features
    ):
        raise ValueError(f"invalid benchmark cache features: {features!r}")
    return name in features


def encode(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    from ..codecache import write_atomic

    write_atomic(str(path), data, make_dirs=True)


def validate_path(path: str) -> None:
    if not _PATH.fullmatch(path):
        raise ValueError(f"unsafe benchmark path: {path}")


def _finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite winner field")
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)


def _decode(data: bytes) -> Any:
    try:
        return json.loads(data)
    except RecursionError as error:
        raise ValueError("benchmark JSON nesting is too deep") from error


def _parse_performance(data: bytes, *, portable: bool = False) -> tuple[float, ...]:
    values = tuple(float(item) for item in data.split())
    if portable and (
        len(values) not in (1, 2)
        or not all(math.isfinite(value) for value in values)
        # A single fused timing can be negative after subtracting clone overhead.
        or (len(values) == 2 and min(values) < 0)
    ):
        raise ValueError("invalid performance measurement")
    return values


def _timing_environment() -> str:
    from ..codecache import CacheBase, torch_key

    return digest(encode((torch_key().hex(), CacheBase.get_system()["hash"])))


class KernelPerformanceCacheArtifact(CacheArtifact):
    """Native imports require a matching compiler and device environment.

    Policy-tagged timings also require a matching consumer policy in the
    manifest. An unconfigured consumer must benchmark them locally.
    """

    @override
    @staticmethod
    def type() -> str:
        return "kernel_perf"

    def unpack(self) -> dict[str, Any]:
        entry = _decode(self.content)
        if not isinstance(entry, dict) or not isinstance(entry.get("timing"), str):
            raise ValueError("invalid kernel performance artifact")
        entry["payload"] = entry.pop("timing").encode("ascii")
        return entry

    @override
    def populate_cache(self) -> None:
        self.populate_cache_group([self])

    @override
    @classmethod
    def populate_cache_group(cls, artifacts: list[Self]) -> list[Self]:
        # One manifest write per stream. Native loads are best effort, so bad
        # timings must not prevent unrelated cache artifacts from loading.
        entries = {}
        accepted: dict[str, Self] = {}
        for artifact in artifacts:
            try:
                entry = artifact.unpack()
                if entry.get("environment") != _timing_environment():
                    raise ValueError("incompatible kernel timing environment")
                entry["sha256"] = digest(entry["payload"])
                _validate_entry(artifact.key, entry, cls)
            except (ValueError, TypeError, KeyError) as error:
                log.debug("Skipping invalid timing %s: %s", artifact.key, error)
                continue
            entries.setdefault(artifact.key, entry)
            accepted.setdefault(artifact.key, artifact)
        if not entries:
            return []
        try:
            installed = _install(
                Path(cache_dir()).resolve(), entries, skip_existing=True
            )
        except (OSError, ValueError, TypeError) as error:
            log.warning("Skipping kernel timing import: %s", error)
            return []
        return [accepted[key] for key in installed]


CacheArtifactFactory.register(KernelPerformanceCacheArtifact)


def validate_payload(path: str, data: bytes) -> type[CacheArtifact]:
    validate_path(path)
    if not data or len(data) > MAX_ENTRY_BYTES:
        raise ValueError("benchmark entry size")
    if path.endswith(".kernel_perf"):
        _parse_performance(data, portable=True)
        return KernelPerformanceCacheArtifact

    from .autotune_cache import AssertionFallbackCacheArtifact, AutotuneCacheArtifact

    winner = _decode(data)
    if not isinstance(winner, dict) or not isinstance(winner.get("configs_hash"), str):
        raise ValueError("missing winner candidate identity")
    for key in ("num_warps", "num_stages"):
        if type(winner.get(key)) is not int or winner[key] < 1:
            raise ValueError(f"invalid winner {key}")
    timing = winner.get("time_taken_ms", 0)
    if type(timing) not in (int, float) or timing < 0:
        raise ValueError("failed winner measurement")
    try:
        _finite(winner)
    except RecursionError as error:
        raise ValueError("benchmark JSON nesting is too deep") from error
    if winner.get("assertion_first_config") is True:
        return AssertionFallbackCacheArtifact
    return AutotuneCacheArtifact


def timing_artifact(
    path: Path,
    relative: str,
    data: bytes,
    previous: dict[str, str] | None = None,
    performance_policy: str | None = None,
) -> KernelPerformanceCacheArtifact:
    """Package a measured timing with its source identity for a MegaCache stream."""
    if not relative.endswith(".kernel_perf"):
        raise ValueError("expected a kernel timing path")
    validate_payload(relative, data)
    module = path.with_suffix(".py")
    if module.is_symlink():
        raise ValueError("symlink module")
    if previous:
        source = previous["module_sha256"]
        if module.exists() and digest(module.read_bytes()) != source:
            raise ValueError("changed source for imported performance")
        performance_policy = previous.get("benchmark_policy")
        environment = previous.get("environment")
    else:
        source = digest(module.read_bytes())
        environment = _timing_environment()
    record = {"timing": data.decode("ascii"), "module_sha256": source}
    if environment is not None:
        record["environment"] = environment
    if performance_policy is not None:
        record["benchmark_policy"] = performance_policy
    return KernelPerformanceCacheArtifact(relative, encode(record))


def _read_entry(path: Path, marker: Path) -> tuple[bytes, dict[str, dict[str, str]]]:
    if path.suffix == ".best_config":
        return path.read_bytes(), {}
    # Local writers mark a file after replacement. Importers publish the
    # manifest before the file. Read the two markers in the opposite order.
    local = _written(str(path)).exists()
    data = path.read_bytes()
    if local or not marker.is_file():
        return data, {}
    return data, _imported_entries(marker)


def make_bundle(
    root: Path,
    compatibility: dict[str, Any],
    *,
    performance_policy: str | None = None,
) -> tuple[bytes, dict[str, str]]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    end_recording(root)
    entries: dict[str, str] = {}
    artifacts: list[CacheArtifact] = []
    content_bytes = 0
    rejected: dict[str, str] = {}
    marker = root / _MARKER
    for folder, directories, files in os.walk(root, followlinks=False):
        directories.sort()
        for filename in sorted(files):
            if not filename.endswith((".best_config", ".kernel_perf")):
                continue
            path = Path(folder) / filename
            relative = path.relative_to(root).as_posix()
            try:
                if path.is_symlink() or path.stat().st_size > MAX_ENTRY_BYTES:
                    raise ValueError("symlink or oversized entry")
                data, manifest = _read_entry(path, marker)
                previous = manifest.get(relative)
                checksum = digest(data)
                artifact: CacheArtifact
                if relative.endswith(".kernel_perf"):
                    if previous is not None and previous["sha256"] != checksum:
                        previous = None
                    artifact = timing_artifact(
                        path, relative, data, previous, performance_policy
                    )
                else:
                    artifact_type = validate_payload(relative, data)
                    artifact = CacheArtifactFactory.create(
                        artifact_type.type(), relative, data
                    )
                artifacts.append(artifact)
                content_bytes += len(artifact.content)
                entries[relative] = checksum
            except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
                rejected[relative] = str(error)
            if len(entries) > MAX_ENTRIES:
                raise ValueError("too many benchmark entries")
            # Base64 alone needs four bytes for every three bytes of content.
            if content_bytes > MAX_BUNDLE_BYTES // 4 * 3:
                raise ValueError("benchmark bundle size")
    stream = CacheArtifactManager.serialize_artifacts(artifacts)
    data = encode(
        {
            "schema": SCHEMA,
            "compatibility": compatibility,
            "entries": entries,
            "artifacts": base64.b64encode(stream).decode("ascii"),
        }
    )
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError("benchmark bundle size")
    return data, rejected


def _validate_entry(
    path: str, entry: dict[str, Any], artifact_type: type[CacheArtifact] | None = None
) -> None:
    payload = entry["payload"]
    expected = validate_payload(path, payload)
    if artifact_type is not None and artifact_type is not expected:
        raise ValueError(f"unexpected benchmark artifact type: {path}")
    if digest(payload) != entry.get("sha256"):
        raise ValueError(f"benchmark digest mismatch: {path}")
    if path.endswith(".kernel_perf"):
        source = entry.get("module_sha256")
        if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{64}", source):
            raise ValueError("missing performance source identity")
        if "benchmark_policy" in entry and not isinstance(
            entry["benchmark_policy"], str
        ):
            raise ValueError("invalid performance benchmark policy")


def validate_bundle(data: bytes, compatibility: dict[str, Any]) -> dict[str, Any]:
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError("benchmark bundle size")
    bundle = _decode(data)
    if not isinstance(bundle, dict):
        raise ValueError("invalid benchmark bundle")
    if encode(bundle.get("compatibility")) != encode(compatibility):
        raise ValueError("incompatible benchmark bundle")
    index = bundle.get("entries")
    if not isinstance(index, dict) or len(index) > MAX_ENTRIES:
        raise ValueError("invalid benchmark entries")
    for path in index:
        validate_path(path)
    if bundle.get("schema") == 1:
        # Existing model snapshots store a base64 payload in each index entry.
        for path, entry in index.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("payload"), str):
                raise ValueError("invalid benchmark entry")
            entry["payload"] = base64.b64decode(entry["payload"], validate=True)
            _validate_entry(path, entry)
        return index
    if bundle.get("schema") != SCHEMA or not isinstance(bundle.get("artifacts"), str):
        raise ValueError("incompatible benchmark bundle")
    stream = base64.b64decode(bundle["artifacts"], validate=True)
    artifacts = CacheArtifactManager.deserialize(stream)
    if artifacts is None:
        raise ValueError("invalid benchmark MegaCache stream")
    entries: dict[str, Any] = {}
    for group in artifacts.values():
        for artifact in group:
            path = artifact.key
            if path not in index or path in entries:
                raise ValueError(f"unexpected or duplicate benchmark artifact: {path}")
            if isinstance(artifact, KernelPerformanceCacheArtifact):
                entry = artifact.unpack()
            else:
                entry = {"payload": artifact.content}
            entry["sha256"] = index[path]
            _validate_entry(path, entry, type(artifact))
            entries[path] = entry
    if entries.keys() != index.keys():
        raise ValueError("missing benchmark artifacts")
    return entries


def restore_bundle(data: bytes, root: Path, compatibility: dict[str, Any]) -> int:
    """Validate first and return the number of newly installed files."""
    entries = validate_bundle(data, compatibility)
    for entry in entries.values():
        if "environment" in entry and entry["environment"] != _timing_environment():
            raise ValueError("incompatible kernel timing environment")
    return len(_install(root, entries))


def _install(
    root: Path, entries: dict[str, Any], *, skip_existing: bool = False
) -> list[str]:
    if root.is_symlink():
        raise ValueError("symlink benchmark root")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / _MARKER
    with FileLock(str(root / f"{_MARKER}.lock")):
        if marker.is_symlink():
            raise ValueError("symlink benchmark manifest")
        previous = _imported_entries(marker) if marker.is_file() else None
        identities = _entry_identities(entries)
        pending = {}
        for relative, entry in entries.items():
            path = root / relative
            written = _written(str(path))
            if (
                path.parent.is_symlink()
                or path.is_symlink()
                or written.is_symlink()
                or written.exists()
            ):
                if skip_existing:
                    continue
                raise ValueError(f"benchmark destination is occupied: {relative}")
            if path.exists():
                if skip_existing:
                    continue
                prior = (previous or {}).get(relative)
                if (
                    path.is_file()
                    and (prior is None or prior == identities[relative])
                    and path.stat().st_size == len(entry["payload"])
                    and path.read_bytes() == entry["payload"]
                ):
                    continue
                raise ValueError(f"benchmark destination is occupied: {relative}")
            pending[relative] = entry
        if not pending:
            return []
        manifest = dict(previous or {})
        manifest.update((key, identities[key]) for key in pending)
        # A crash must never leave an imported timing looking like a local write.
        atomic_write(marker, encode(manifest))
        if skip_existing:
            linked = _install_shared_timings(root, pending)
            if len(linked) != len(pending):
                for relative in OrderedSet(pending) - OrderedSet(linked):
                    del manifest[relative]
                atomic_write(marker, encode(manifest))
            return linked
        installed = []
        try:
            for relative, entry in pending.items():
                path = root / relative
                atomic_write(path, entry["payload"])
                installed.append(path)
        except OSError:
            for path in installed:
                path.unlink(missing_ok=True)
            if previous is None:
                marker.unlink(missing_ok=True)
            else:
                atomic_write(marker, encode(previous))
            raise
    return list(pending)


def _install_shared_timings(root: Path, pending: dict[str, Any]) -> list[str]:
    # Local benchmark writers do not take the manifest lock. Link complete
    # files without replacing a local measurement made since the initial check.
    installed = []
    with tempfile.TemporaryDirectory(dir=root) as staging:
        for index, (relative, entry) in enumerate(pending.items()):
            target = root / relative
            try:
                target.parent.mkdir(exist_ok=True)
                source = Path(staging) / str(index)
                source.write_bytes(entry["payload"])
                os.link(source, target)
            except FileExistsError:
                continue
            except OSError as error:
                log.warning("Skipping kernel timing %s: %s", relative, error)
                continue
            installed.append(relative)
    return installed


def _entry_identities(entries: dict[str, Any]) -> dict[str, dict[str, str]]:
    return {
        path: {
            key: entry[key]
            for key in ("sha256", "module_sha256", "benchmark_policy", "environment")
            if key in entry
        }
        for path, entry in entries.items()
    }


@dataclass
class Recording:
    root: Path
    data: bytes = b""
    rejected: dict[str, str] = field(default_factory=dict)


@contextmanager
def recording(compatibility: dict[str, Any]) -> Iterator[Recording]:
    """Export on successful exit, before removing the private cache directory."""
    from ..utils import fresh_cache

    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
        fresh_cache(dir=tmp, delete=False),
        CacheArtifactManager.with_fresh_cache(),
    ):
        root = Path(cache_dir())
        result = Recording(root)
        begin_recording(root, {})
        try:
            yield result
            result.data, result.rejected = make_bundle(root, compatibility)
        finally:
            end_recording(root)


def begin_recording(
    root: Path, entries: dict[str, Any], *, performance_policy: str | None = None
) -> None:
    """For callers owning a private root. Pair with end_recording in finally."""
    root.mkdir(parents=True, exist_ok=True)
    marker = root / _MARKER
    with FileLock(str(root / f"{_MARKER}.lock")):
        if marker.is_symlink():
            raise ValueError("symlink benchmark manifest")
        previous = _imported_entries(marker) if marker.is_file() else {}
        manifest = {**_entry_identities(entries), **previous}
        if performance_policy is None:
            manifest.pop("benchmark_policy", None)
        else:
            manifest["benchmark_policy"] = {"value": performance_policy}
        atomic_write(marker, encode(manifest))
        atomic_write(root / _RECORDING, b"")


def end_recording(root: Path) -> None:
    """Stop worker event logging without discarding imported timing provenance."""
    (root / _RECORDING).unlink(missing_ok=True)


@functools.lru_cache(maxsize=1)
def _read_marker(
    marker: Path, _version: tuple[int, int, int]
) -> dict[str, dict[str, str]]:
    manifest = _decode(marker.read_bytes())
    if not isinstance(manifest, dict) or not all(
        isinstance(entry, dict) for entry in manifest.values()
    ):
        raise ValueError("invalid benchmark manifest")
    return manifest


def _imported_entries(marker: Path) -> dict[str, dict[str, str]]:
    stat = marker.stat()
    return _read_marker(marker, (stat.st_dev, stat.st_ino, stat.st_mtime_ns))


def _record(
    path: str, outcome: str, reason: str = "", *, imported: bool | None = None
) -> None:
    root = Path(path).parent.parent
    marker = root / _MARKER
    if not (root / _RECORDING).is_file():
        return
    try:
        relative = Path(path).relative_to(root).as_posix()
        event: dict[str, Any] = {
            "path": relative,
            "outcome": outcome,
            "reason": reason,
            "timestamp_ns": time.monotonic_ns(),
        }
        if outcome == "winner_accepted":
            entry = _imported_entries(marker).get(relative)
            imported = bool(
                entry
                and not _written(path).exists()
                and digest(Path(path).read_bytes()) == entry["sha256"]
            )
        if imported is not None:
            event["imported"] = imported
        data = encode(event)
        descriptor = os.open(
            root / f".benchmark_events_{os.getpid()}.jsonl",
            os.O_CREAT | os.O_APPEND | os.O_WRONLY,
            0o600,
        )
        try:
            if os.fstat(descriptor).st_size:
                data = b"\n" + data
            while data:
                written = os.write(descriptor, data)
                if not written:
                    raise OSError("benchmark event write made no progress")
                data = data[written:]
        finally:
            os.close(descriptor)
    except (OSError, ValueError, TypeError, KeyError) as error:
        log.debug("Benchmark cache observation failed: %s", error)


def record_remote_winner(path: str, winner: Any, accepted: bool) -> None:
    file = Path(path)
    if not (file.parent.parent / _RECORDING).is_file():
        return
    try:
        if accepted:
            from .autotune_cache import AutotuneCacheArtifact

            validate_path(file.relative_to(file.parent.parent).as_posix())
            atomic_write(file, AutotuneCacheArtifact.encode(winner))
            record_write(path)
        record_winner(path, accepted, "remote_candidate_admission")
    except (OSError, TypeError, ValueError) as error:
        log.debug("Remote winner observation failed: %s", error)


def record_winner(path: str, accepted: bool, reason: str) -> None:
    _record(path, "winner_accepted" if accepted else "winner_rejected", reason)


def record_performance_rejection(
    path: str, reason: str, *, reused: bool = False
) -> None:
    outcome = (
        "performance_rejection_reused" if reused else "performance_benchmark_rejected"
    )
    _record(path, outcome, reason)


def record_write(path: str) -> None:
    file = Path(path)
    marker = file.parent.parent / _MARKER
    if marker.is_file():
        try:
            try:
                entries = _imported_entries(marker)
            except (OSError, ValueError):
                # Retain evidence of a fresh measurement even if the manifest broke.
                entries = None
            if entries is None or file.relative_to(marker.parent).as_posix() in entries:
                _written(path).touch()
        except OSError as error:
            log.debug("Benchmark write observation failed: %s", error)
    elif file.suffix == ".kernel_perf":
        try:
            key = file.relative_to(marker.parent).as_posix()
            timing = timing_artifact(file, key, file.read_bytes())
            CacheArtifactManager.record_artifact(timing.type(), key, timing.content)
        except (OSError, ValueError, RuntimeError) as error:
            log.debug("Skipping kernel timing export: %s", error)
    _record(path, "write")


def _written(path: str) -> Path:
    return Path(path).with_name("." + Path(path).name + ".written")


def load_performance(
    path: str, count: int, bypass: bool = False
) -> tuple[float, ...] | None:
    file = Path(path)
    root = file.parent.parent
    marker = root / _MARKER
    if bypass:
        _record(path, "performance_bypass", "launcher_population")
        return None
    if not marker.is_file():
        try:
            data = file.read_text()
        except FileNotFoundError:
            return None
        if not marker.is_file():
            if count == 1:
                return (float(data),)
            return tuple(float(item) for item in data.split())
    try:
        relative = file.relative_to(root).as_posix()
        data, manifest = _read_entry(file, marker)
        entry = manifest.get(relative)
        if entry is not None:
            if digest(data) != entry["sha256"]:
                raise ValueError("imported performance digest mismatch")
            policy = manifest.get("benchmark_policy", {}).get("value")
            if entry.get("benchmark_policy") != policy:
                raise ValueError("performance benchmark policy mismatch")
            if digest(file.with_suffix(".py").read_bytes()) != entry["module_sha256"]:
                raise ValueError("performance source/candidate/input mismatch")
        values = _parse_performance(data, portable=entry is not None)
        if len(values) != count:
            raise ValueError("performance arity mismatch")
        _record(path, "performance_accepted", imported=entry is not None)
        return values
    except FileNotFoundError:
        _record(path, "performance_miss", "missing")
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.debug("Ignoring unusable timing %s: %s", path, error)
        _record(path, "performance_rejected", str(error))
    return None


def read_events(root: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for path in root.glob(".benchmark_events_*.jsonl"):
        try:
            with path.open("rb") as stream:
                for line in stream:
                    try:
                        event = _decode(line)
                    except ValueError as error:
                        log.debug("Skipping invalid event in %s: %s", path, error)
                        continue
                    if isinstance(event, dict) and isinstance(
                        event.get("timestamp_ns"), int
                    ):
                        events.append(event)
        except OSError as error:
            log.debug("Cannot read benchmark events from %s: %s", path, error)
    return sorted(events, key=lambda event: event["timestamp_ns"])
