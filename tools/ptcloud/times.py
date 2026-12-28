"""How long each test took, which ptcloud test cuts its shards by: a folder for each kind of
machine, test file and settings, on a Modal Volume that the workspace shares. A run adds a
file for each test file that it ran whole, with its own times, and changes none. Only the
driver reads or writes them."""

import asyncio
import gzip
import io
import json
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from typing import Any

import modal

from tools.ptcloud.common import modal_user
from tools.ptcloud.logger import log


VOLUME = "ptcloud-pytorch-timings"
FOLDER = "v1/pytorch/pytorch/{}/{}/{}"  # by machine, test file and settings
TTL = 30 * 24 * 3600  # seconds after which a file counts no more
LAST = 3  # files of a folder that count, the newest: shards go by their mean
TIMEOUT = 60  # seconds for a load or a save
PATIENCE = 15  # seconds for one of its test files: Modal's storage may never answer
AT_ONCE = 100  # test files: with all of a big run at once, Modal drops the connection

# By test file, as run_test.py names it (nn/test_pooling), the milliseconds of each of its
# tests (TestNN::test_linear): below 0 if its last run skipped it
History = dict[str, dict[str, int]]


def _mean(times: list[int]) -> int:
    """A test's time by its last ones, the newest first: only of runs that passed it, or
    only of runs that skipped it, as the newest did."""
    same = [ms for ms in times if (ms > 0) == (times[0] > 0)]
    return round(sum(same) / len(same))


async def _each(
    names: Iterable[str], work: Callable[[str], Awaitable[None]], stop: threading.Event
) -> None:
    """Do this for each name, many at once: what fails, or isn't done in time or before the
    stop, is left."""
    limit = asyncio.Semaphore(AT_ONCE)

    async def one(name: str) -> None:
        try:
            async with limit:
                await asyncio.wait_for(work(name), PATIENCE)
        except Exception as error:
            log.debug("no shared test times for %s: %r", name, error)

    left = {asyncio.create_task(one(name)) for name in names}
    until = time.monotonic() + TIMEOUT
    try:
        while left and time.monotonic() < until and not stop.is_set():
            _, left = await asyncio.wait(left, timeout=0.1)
    finally:  # also on Ctrl-C: Python prints an error for each that it has to end itself
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)


async def _load(
    machine: str,
    settings: str,
    files: Iterable[str],
    history: History,
    stop: threading.Event,
) -> None:
    volume = modal.Volume.from_name(VOLUME, version=2)

    async def add(file: str) -> None:
        try:
            found = await volume.listdir.aio(FOLDER.format(machine, file, settings))
        except modal.exception.NotFoundError:
            return
        found = [entry for entry in found if entry.mtime > time.time() - TTL]
        found.sort(key=lambda entry: entry.mtime, reverse=True)
        times: dict[str, list[int]] = {}
        for entry in found[:LAST]:
            try:
                raw = [part async for part in volume.read_file.aio(entry.path)]
                saved = json.loads(gzip.decompress(b"".join(raw)))
                skipped = {test: -ms for test, ms in saved["skipped_ms"].items()}
                for test, ms in (saved["passed_ms"] | skipped).items():
                    times.setdefault(test, []).append(ms)
            except Exception as error:  # such as the format of another ptcloud
                log.debug("leaving out the times in %s: %r", entry.path, error)
        history[file] = {test: _mean(last) for test, last in times.items()}

    await _each(set(files), add, stop)


async def _save(machine: str, settings: str, seen: History) -> None:
    volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
    user = await modal_user()
    saved = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time()))

    async def add(file: str) -> None:
        mine = {
            "user": user,
            "saved": saved,
            "file": file,
            "settings": settings,
            "passed_ms": {test: ms for test, ms in seen[file].items() if ms > 0},
            "skipped_ms": {test: -ms for test, ms in seen[file].items() if ms < 0},
        }
        text = io.BytesIO(gzip.compress(json.dumps(mine, indent=1).encode()))
        folder = FOLDER.format(machine, file, settings)
        async with volume.batch_upload() as batch:
            batch.put_file(text, f"{folder}/{uuid.uuid4().hex}.json.gz")

    # An upload for each: a single one takes a minute if a run has every test file
    await _each(seen, add, threading.Event())


class Loading:
    """A load of what the workspace has seen of test files on a kind of machine, in a thread
    of its own: it only sizes the shards."""

    def __init__(self, machine: str, settings: str, files: Iterable[str]) -> None:
        self.history: History = {}  # each file as it is read
        self.stop, self.done = threading.Event(), threading.Event()
        load = _load(machine, settings, files, self.history, self.stop)
        threading.Thread(target=self.run, args=(load,), daemon=True).start()

    def run(self, load: Coroutine[Any, Any, None]) -> None:
        try:
            asyncio.run(load)
        except Exception as error:
            log.debug("could not read shared test times: %r", error)
        finally:
            self.done.set()

    def end(self, seconds: float) -> History:
        """What has come after so many more seconds at most. A load that has not ended as
        Python exits can hang it."""
        try:
            self.done.wait(seconds)
        finally:  # also on Ctrl-C
            self.stop.set()
            self.done.wait(1)
        return dict(self.history)


def save(machine: str, settings: str, seen: History) -> None:
    """Add what a run has seen of the test files that it ran whole."""
    try:
        asyncio.run(_save(machine, settings, seen))
    except Exception as error:
        log.debug("could not share test times: %r", error)
