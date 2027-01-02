"""Load source-validated Triton benchmark timings from MegaCache."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Self
from typing_extensions import override

from torch.compiler._cache import CacheArtifact, CacheArtifactFactory
from torch.utils._filelock import FileLock
from torch.utils._ordered_set import OrderedSet

from .cache_dir_utils import cache_dir


log: logging.Logger = logging.getLogger(__name__)
MAX_ENTRY_BYTES = 256 * 1024
_PATH = re.compile(r"[a-z0-9]{2}/[a-z0-9]{32,128}\.kernel_perf")
_MARKER = ".benchmark_file_cache.json"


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


@CacheArtifactFactory.register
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


def validate_payload(path: str, data: bytes) -> type[CacheArtifact]:
    validate_path(path)
    if not data or len(data) > MAX_ENTRY_BYTES:
        raise ValueError("benchmark entry size")
    _parse_performance(data, portable=True)
    return KernelPerformanceCacheArtifact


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
    # Local writers mark a file after replacement. Importers publish the
    # manifest before the file. Read the two markers in the opposite order.
    local = _written(str(path)).exists()
    data = path.read_bytes()
    if local or not marker.is_file():
        return data, {}
    return data, _imported_entries(marker)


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
        pending = {}
        for relative, entry in entries.items():
            path = root / relative
            written = _written(str(path))
            if (
                path.parent.is_symlink()
                or path.is_symlink()
                or written.is_symlink()
                or path.exists()
                or written.exists()
            ):
                if skip_existing:
                    continue
                raise ValueError(f"benchmark destination is occupied: {relative}")
            pending[relative] = entry
        if skip_existing and not pending:
            return []
        previous = _imported_entries(marker) if marker.is_file() else None
        manifest = {**(previous or {}), **_entry_identities(pending)}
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
                log.debug("Skipping kernel timing %s: %s", relative, error)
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


def _written(path: str) -> Path:
    return Path(path).with_name("." + Path(path).name + ".written")


def load_performance(
    path: str, count: int, bypass: bool = False
) -> tuple[float, ...] | None:
    file = Path(path)
    root = file.parent.parent
    marker = root / _MARKER
    if bypass:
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
        return values
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.debug("Ignoring unusable timing %s: %s", path, error)
        return None
