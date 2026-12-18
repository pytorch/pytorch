"""Move benchmark files between private Inductor cache roots.

Build bundles from trusted compiler output and supply the same compiler and
device compatibility identity at restore. Digests check file integrity and
bind imported timings to generated source. They do not authenticate producers.
Restore into torch._inductor.runtime.cache_dir_utils.cache_dir() before compiling.
The manifest tracks imports, .written sidecars mark local replacements, and
per-process JSONL files record observations for the lifetime of the cache root.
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
from typing import Any, TYPE_CHECKING

from torch.utils._filelock import FileLock

from .. import config


if TYPE_CHECKING:
    from torch.utils._config_module import ContextDecorator


log: logging.Logger = logging.getLogger(__name__)
MAX_BUNDLE_BYTES = 16 * 1024 * 1024
MAX_ENTRY_BYTES = 256 * 1024
MAX_ENTRIES = 20000
SCHEMA = 1
_PATH = re.compile(r"[a-z0-9]{2}/[a-z0-9]{32,128}\.(best_config|kernel_perf)")
_MARKER = ".benchmark_file_cache.json"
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


def validate_payload(path: str, data: bytes) -> None:
    validate_path(path)
    if not data or len(data) > MAX_ENTRY_BYTES:
        raise ValueError("benchmark entry size")
    if path.endswith(".kernel_perf"):
        _parse_performance(data, portable=True)
    else:
        winner = _decode(data)
        if not isinstance(winner, dict) or not isinstance(
            winner.get("configs_hash"), str
        ):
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


def make_bundle(
    root: Path,
    compatibility: dict[str, Any],
    *,
    performance_policy: str | None = None,
) -> tuple[bytes, dict[str, str]]:
    entries: dict[str, Any] = {}
    rejected: dict[str, str] = {}
    marker = root / _MARKER
    imported = _imported_entries(marker) if marker.is_file() else {}
    for folder, directories, files in os.walk(root, followlinks=False):
        directories[:] = [d for d in directories if not (Path(folder) / d).is_symlink()]
        for filename in sorted(files):
            if not filename.endswith((".best_config", ".kernel_perf")):
                continue
            path = Path(folder) / filename
            relative = path.relative_to(root).as_posix()
            try:
                if path.is_symlink() or path.stat().st_size > MAX_ENTRY_BYTES:
                    raise ValueError("symlink or oversized entry")
                data = path.read_bytes()
                validate_payload(relative, data)
                entry = {
                    "sha256": digest(data),
                    "payload": base64.b64encode(data).decode(),
                }
                if filename.endswith(".kernel_perf"):
                    module = path.with_suffix(".py")
                    if module.is_symlink():
                        raise ValueError("symlink module")
                    previous = imported.get(relative)
                    if (
                        previous
                        and previous["sha256"] == entry["sha256"]
                        and not _written(str(path)).exists()
                    ):
                        entry["module_sha256"] = previous["module_sha256"]
                        if (
                            module.exists()
                            and digest(module.read_bytes()) != entry["module_sha256"]
                        ):
                            raise ValueError("changed source for imported performance")
                        if "benchmark_policy" in previous:
                            entry["benchmark_policy"] = previous["benchmark_policy"]
                    else:
                        entry["module_sha256"] = digest(module.read_bytes())
                        if performance_policy is not None:
                            entry["benchmark_policy"] = performance_policy
                entries[relative] = entry
            except (OSError, ValueError, TypeError, RecursionError) as error:
                rejected[relative] = str(error)
    if len(entries) > MAX_ENTRIES:
        raise ValueError("too many benchmark entries")
    data = encode(
        {"schema": SCHEMA, "compatibility": compatibility, "entries": entries}
    )
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError("benchmark bundle size")
    return data, rejected


def validate_bundle(data: bytes, compatibility: dict[str, Any]) -> dict[str, Any]:
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError("benchmark bundle size")
    bundle = _decode(data)
    if not isinstance(bundle, dict):
        raise ValueError("invalid benchmark bundle")
    if bundle.get("schema") != SCHEMA or bundle.get("compatibility") != compatibility:
        raise ValueError("incompatible benchmark bundle")
    entries = bundle.get("entries")
    if not isinstance(entries, dict) or len(entries) > MAX_ENTRIES:
        raise ValueError("invalid benchmark entries")
    for path, entry in entries.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("payload"), str):
            raise ValueError("invalid benchmark entry")
        payload = base64.b64decode(entry["payload"], validate=True)
        validate_payload(path, payload)
        if digest(payload) != entry.get("sha256"):
            raise ValueError(f"benchmark digest mismatch: {path}")
        if path.endswith(".kernel_perf"):
            module_digest = entry.get("module_sha256")
            if not isinstance(module_digest, str) or not re.fullmatch(
                "[0-9a-f]{64}", module_digest
            ):
                raise ValueError("missing performance source identity")
            if "benchmark_policy" in entry and not isinstance(
                entry["benchmark_policy"], str
            ):
                raise ValueError("invalid performance benchmark policy")
    return entries


def restore_bundle(data: bytes, root: Path, compatibility: dict[str, Any]) -> int:
    """Restore trusted benchmark files and their provenance before compilation."""
    entries = validate_bundle(data, compatibility)
    if root.is_symlink():
        raise ValueError("symlink benchmark root")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / _MARKER
    with FileLock(str(root / f"{_MARKER}.lock")):
        if marker.is_symlink():
            raise ValueError("symlink benchmark manifest")
        previous = _imported_entries(marker) if marker.is_file() else {}
        manifest = encode({**previous, **_entry_identities(entries)})
        for relative in entries:
            path = root / relative
            written = _written(str(path))
            if (
                path.parent.is_symlink()
                or path.is_symlink()
                or path.exists()
                or written.is_symlink()
                or written.exists()
            ):
                raise ValueError(f"benchmark destination is occupied: {relative}")
        installed = []
        try:
            for relative, entry in entries.items():
                path = root / relative
                atomic_write(path, base64.b64decode(entry["payload"], validate=True))
                installed.append(path)
            atomic_write(marker, manifest)
        except OSError:
            for path in installed:
                path.unlink(missing_ok=True)
            raise
    return len(entries)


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
    if imported is None and not marker.is_file():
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
    if (Path(path).parent.parent / _MARKER).is_file():
        try:
            _written(path).touch()
        except OSError as error:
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
        data = file.read_bytes()
        relative = file.relative_to(root).as_posix()
        manifest = _imported_entries(marker)
        entry = manifest.get(relative)
        imported = False
        if entry and not _written(path).exists():
            if digest(data) != entry["sha256"]:
                raise ValueError("imported performance digest mismatch")
            policy = manifest.get("benchmark_policy", {}).get("value")
            if policy is not None and entry.get("benchmark_policy") != policy:
                raise ValueError("performance benchmark policy mismatch")
            if digest(file.with_suffix(".py").read_bytes()) != entry["module_sha256"]:
                raise ValueError("performance source/candidate/input mismatch")
            imported = True
        values = _parse_performance(data, portable=imported)
        if len(values) != count:
            raise ValueError("performance arity mismatch")
        _record(path, "performance_accepted", imported=imported)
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
