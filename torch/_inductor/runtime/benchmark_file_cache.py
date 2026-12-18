"""Persist a private Inductor benchmark cache as a scoped MegaCache snapshot.

Restore trusted artifacts before compilation. The caller supplies the device
and compiler identity, and may start observation with begin_recording().
make_bundle() ends observation and collects the final files, including worker
writes and restored entries that this compilation didn't need.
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
import time
from pathlib import Path
from typing import Any, Self, TYPE_CHECKING
from typing_extensions import override

from torch.compiler._cache import (
    CacheArtifact,
    CacheArtifactFactory,
    CacheArtifactManager,
)
from torch.utils._filelock import FileLock

from .. import config
from .cache_dir_utils import cache_dir


if TYPE_CHECKING:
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


@CacheArtifactFactory.register
class KernelPerformanceCacheArtifact(CacheArtifact):
    """Keep the source identity and measurement policy with the timing."""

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
    def populate_cache_group(cls, artifacts: list[Self]) -> None:
        entries = {}
        for artifact in artifacts:
            entry = artifact.unpack()
            entry["sha256"] = digest(entry["payload"])
            _validate_entry(artifact.key, entry, cls)
            entries.setdefault(artifact.key, entry)
        _install(Path(cache_dir()), entries, skip_existing=True)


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


def _timing_artifact(
    path: Path,
    relative: str,
    data: bytes,
    previous: dict[str, str] | None,
    performance_policy: str | None,
) -> KernelPerformanceCacheArtifact:
    module = path.with_suffix(".py")
    if module.is_symlink():
        raise ValueError("symlink module")
    if previous:
        source = previous["module_sha256"]
        if module.exists() and digest(module.read_bytes()) != source:
            raise ValueError("changed source for imported performance")
        performance_policy = previous.get("benchmark_policy")
    else:
        source = digest(module.read_bytes())
    record = {"timing": data.decode("ascii"), "module_sha256": source}
    if performance_policy is not None:
        record["benchmark_policy"] = performance_policy
    return KernelPerformanceCacheArtifact(relative, encode(record))


def _read_entry(
    path: Path, previous: dict[str, str] | None
) -> tuple[bytes, dict[str, str] | None]:
    # Writers publish .written after replacing the file. Sample it first so
    # a concurrent replacement cannot reclassify old bytes as a local write.
    if previous is not None and _written(str(path)).exists():
        previous = None
    return path.read_bytes(), previous


def make_bundle(
    root: Path,
    compatibility: dict[str, Any],
    *,
    performance_policy: str | None = None,
) -> tuple[bytes, dict[str, str]]:
    end_recording(root)
    entries: dict[str, str] = {}
    artifacts: list[CacheArtifact] = []
    content_bytes = 0
    rejected: dict[str, str] = {}
    marker = root / _MARKER
    imported = _imported_entries(marker) if marker.is_file() else {}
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
                data, previous = _read_entry(path, imported.get(relative))
                artifact_type = validate_payload(relative, data)
                checksum = digest(data)
                artifact: CacheArtifact
                if artifact_type is KernelPerformanceCacheArtifact:
                    if previous and previous["sha256"] != checksum:
                        previous = None
                    artifact = _timing_artifact(
                        path, relative, data, previous, performance_policy
                    )
                else:
                    artifact = CacheArtifactFactory.create(
                        artifact_type.type(), relative, data
                    )
                artifacts.append(artifact)
                content_bytes += len(artifact.content)
                entries[relative] = checksum
            except (OSError, ValueError, TypeError, RecursionError) as error:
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
    if bundle.get("compatibility") != compatibility:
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
    """Validate the entire snapshot before installing any file in the private root."""
    entries = validate_bundle(data, compatibility)
    return _install(root, entries)


def _install(
    root: Path, entries: dict[str, Any], *, skip_existing: bool = False
) -> int:
    if root.is_symlink():
        raise ValueError("symlink benchmark root")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / _MARKER
    with FileLock(str(root / f"{_MARKER}.lock")):
        if marker.is_symlink():
            raise ValueError("symlink benchmark manifest")
        pending = {}
        for relative, entry in entries.items():
            path = root / relative
            written = _written(str(path))
            if path.parent.is_symlink() or path.is_symlink() or written.is_symlink():
                raise ValueError(f"benchmark destination is occupied: {relative}")
            if skip_existing and (path.is_file() or written.is_file()):
                continue
            if path.exists() or written.exists():
                raise ValueError(f"benchmark destination is occupied: {relative}")
            pending[relative] = entry
        if skip_existing and not pending:
            return 0
        previous = _imported_entries(marker) if marker.is_file() else {}
        manifest = encode({**previous, **_entry_identities(pending)})
        installed = []
        try:
            for relative, entry in pending.items():
                path = root / relative
                atomic_write(path, entry["payload"])
                installed.append(path)
            atomic_write(marker, manifest)
        except OSError:
            for path in installed:
                path.unlink(missing_ok=True)
            raise
    return len(installed)


def _entry_identities(entries: dict[str, Any]) -> dict[str, dict[str, str]]:
    return {
        path: {
            key: entry[key]
            for key in ("sha256", "module_sha256", "benchmark_policy")
            if key in entry
        }
        for path, entry in entries.items()
    }


def begin_recording(
    root: Path, entries: dict[str, Any], *, performance_policy: str | None = None
) -> None:
    """Start recording observations while retaining restored provenance."""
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
    return json.loads(marker.read_bytes())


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
        data = encode(event) + b"\n"
        descriptor = os.open(
            root / f".benchmark_events_{os.getpid()}.jsonl",
            os.O_CREAT | os.O_APPEND | os.O_WRONLY,
            0o600,
        )
        try:
            os.write(descriptor, data)
        finally:
            os.close(descriptor)
    except (OSError, ValueError, TypeError, KeyError) as error:
        log.debug("Benchmark cache observation failed: %s", error)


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
            if file.relative_to(marker.parent).as_posix() in _imported_entries(marker):
                _written(path).touch()
        except (OSError, ValueError) as error:
            log.debug("Benchmark write observation failed: %s", error)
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
        if not os.path.exists(path):
            return None
        data = file.read_text()
        if count == 1:
            return (float(data),)
        return tuple(float(item) for item in data.split())
    try:
        relative = file.relative_to(root).as_posix()
        manifest = _imported_entries(marker)
        data, entry = _read_entry(file, manifest.get(relative))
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
        _record(path, "performance_rejected", str(error))
    return None


def read_events(root: Path) -> list[dict[str, Any]]:
    events = []
    for path in root.iterdir():
        if path.name.startswith(".benchmark_events_") and path.suffix == ".jsonl":
            events.extend(json.loads(line) for line in path.read_bytes().splitlines())
    return sorted(events, key=lambda event: event["timestamp_ns"])
