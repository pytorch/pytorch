# Owner(s): ["module: devx"]

import gzip
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from tools.ramjet import times


HAS_MODAL = importlib.util.find_spec("modal") is not None
if HAS_MODAL:
    from tools.ramjet import timing_store as store

sys.path.remove(str(REPO_ROOT))

PROFILE = "l4x1-c4-m16384-p3-t4"
GROUP = times.Group("a" * 32, "b" * 32, "pool", False, False, ())
KEY = times.digest("test/test_a.py::TestA::test_x[1]")


@unittest.skipUnless(HAS_MODAL, "requires modal")
class TestTimingStore(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        clock = mock.patch.object(times.time, "time", return_value=1_735_689_600)
        self.now = clock.start()
        self.addCleanup(clock.stop)
        patch = mock.patch.object(store, "modal")
        self.modal = patch.start()
        self.addCleanup(patch.stop)
        self.files = {}
        self.folders = set()
        self.volume = self.modal.Volume.from_name.return_value
        self.volume.iterdir.side_effect = self.list_files
        self.volume.read_file.side_effect = lambda path: [self.files[path][1]]
        self.volume.remove_file.side_effect = self.remove
        batch = self.volume.batch_upload.return_value.__enter__.return_value
        batch.put_file.side_effect = self.upload
        self.slot = self.modal.Dict.from_name.return_value.put
        self.slot.return_value = True

    def list_files(self, root, recursive):
        self.assertEqual(root, "v1/pytorch/pytorch")
        self.assertTrue(recursive)
        for path, (mtime, data) in self.files.items():
            yield store.FileEntry(path, store.FileEntryType.FILE, mtime, len(data))
        for path in self.folders:
            yield store.FileEntry(path, store.FileEntryType.DIRECTORY, 0, 0)

    def upload(self, stream, path):
        if path in self.files:
            raise FileExistsError(path)
        self.files[path] = self.now(), stream.read()

    def remove(self, path, recursive=False):
        self.folders.discard(path)
        for key in list(self.files):
            if key == path or (recursive and key.startswith(path + "/")):
                del self.files[key]

    def save(self, ms, profile=PROFILE):
        payload = times.encode(profile, {GROUP: {KEY: ms}})
        store.save(profile, payload)
        return payload

    def test_overlay(self):
        self.now.return_value -= 1
        payload = self.save(100)
        path = next(iter(self.files))
        self.assertIn("/incoming/2024-12-31/23/", path)
        self.now.return_value += 2
        store.save(PROFILE, payload)
        changed = json.loads(gzip.decompress(payload))
        changed["groups"][0]["times_ms"][KEY] = 999
        store.save(PROFILE, gzip.compress(json.dumps(changed).encode()))
        self.assertEqual(self.files[path][1], payload)
        self.volume.batch_upload.assert_called_with(force=False)
        self.slot.assert_not_called()
        self.assertEqual(len(self.files), 1)
        newest = self.save(300)
        history, _ = store.fetch(PROFILE)
        self.assertEqual(history.seconds(GROUP, KEY), 0.2)
        with mock.patch.object(store, "RECENT_FILES", 1):
            self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.3)
        with mock.patch.object(store, "RECENT_BYTES", len(newest)):
            self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.3)
        self.now.return_value += 2 * 86400
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.2)

    def test_other_gpu(self):
        self.save(100, "t4x1-c4-m16384-p2-t4")
        self.now.return_value += 1
        self.save(200, "a10gx1-c4-m16384-p3-t4")
        self.now.return_value += 1
        self.save(300, "a10gx2-c4-m16384-p3-t4")
        self.save(400, "a10gx1-c8-m16384-p3-t4")
        self.save(500, "a10gx1-c4-m32768-p3-t4")
        exact, other = store.fetch(PROFILE)
        self.assertFalse(exact.samples)
        self.assertEqual(other.seconds(GROUP, KEY), 0.2)
        self.assertFalse(store.fetch("cpu-c4-m16384-p3-t4")[1].samples)
        self.assertFalse(store.fetch("l4x2-c4-m16384-p3-t4")[1].samples)

    def test_lost_upload_response(self):
        calls = []

        def upload(stream, path):
            calls.append(path)
            self.upload(stream, path)
            raise TimeoutError

        batch = self.volume.batch_upload.return_value.__enter__.return_value
        batch.put_file.side_effect = upload
        self.save(100)
        self.assertEqual(calls, list(self.files) * 2)
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.1)

    def test_compact(self):
        self.save(100)
        store.maintain(PROFILE)
        self.slot.assert_called_with(
            (PROFILE, self.now() // 900), True, skip_if_exists=True
        )
        self.assertEqual(len(self.files), 3)
        self.now.return_value += 7200
        self.save(300)
        store.maintain(PROFILE)
        self.assertEqual(len(self.files), 5)
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.2)
        self.now.return_value += 7200
        self.save(200)
        store.maintain(PROFILE)
        self.assertEqual(len(self.files), 5)
        self.now.return_value += 7200
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.2)
        latest = max(p for p in self.files if p.endswith("/index.json"))
        index = json.loads(self.files[latest][1])
        index["sha256"] = "0" * 64
        self.files[latest] = self.now(), json.dumps(index).encode()
        with mock.patch.object(store, "RECENT_FILES", 0):
            samples = store.fetch(PROFILE)[0].samples[GROUP][KEY]
        self.assertEqual([s[2] for s in samples], [100, 300])

    def test_history_grows_from_five_to_ten(self):
        for i in range(1, 12):
            self.save(i * 100)
            self.now.return_value += 1
            if i in (5, 11):
                self.now.return_value += 3600
                store.maintain(PROFILE)
        history, _ = store.fetch(PROFILE)
        self.assertEqual(
            [s[2] for s in history.samples[GROUP][KEY]], list(range(200, 1200, 100))
        )
        self.assertEqual(history.seconds(GROUP, KEY), 0.65)

    def test_burst(self):
        expected = {}
        for i in range(128):
            key = times.digest(str(i))
            expected[key] = i + 1
            store.save(PROFILE, times.encode(PROFILE, {GROUP: {key: i + 1, KEY: 200}}))
        self.assertEqual(len(self.files), 128)
        self.assertEqual(len(store.fetch(PROFILE)[0].samples[GROUP]), 129)
        self.now.return_value += 3600
        store.maintain(PROFILE)
        self.assertFalse(any("/incoming/" in p for p in self.files))
        history, _ = store.fetch(PROFILE)
        samples = history.samples[GROUP]
        self.assertEqual(len(samples.pop(KEY)), 10)
        self.assertEqual({k: v[0][2] for k, v in samples.items()}, expected)

    def test_split_publication(self):
        keys = [times.digest(str(i)) for i in range(12)]
        values = dict.fromkeys(keys, 100)
        payload = times.encode(PROFILE, {GROUP: values})
        store.save(PROFILE, payload)
        self.now.return_value += 3600
        history = times.History()
        history.merge(times.decode(payload, PROFILE))
        parts = []
        for key in keys:
            part = times.History()
            part.samples[GROUP] = {key: history.samples[GROUP][key]}
            parts.append(part.snapshot(PROFILE))
        with mock.patch.object(
            times.History, "snapshots", return_value=[parts[0], b""]
        ):
            store.maintain(PROFILE)
        self.assertTrue(any("/incoming/" in p for p in self.files))
        self.now.return_value += 3600
        with mock.patch.object(times.History, "snapshots", return_value=parts):
            store.maintain(PROFILE)
        self.assertFalse(any("/incoming/" in p for p in self.files))
        self.assertEqual(store.fetch(PROFILE)[0].samples, history.samples)
        self.now.return_value += 3600
        self.volume.read_file.reset_mock()
        store.maintain(PROFILE)
        self.volume.read_file.assert_not_called()

    def test_delayed_writer(self):
        self.save(100)
        self.now.return_value += 2 * store.INTERVAL - 1
        publish = store._publish

        def delayed(*args):
            with mock.patch.object(store, "_publish", publish):
                self.save(300)
                self.now.return_value += 2
                store.maintain(PROFILE)
                self.now.return_value += store.INTERVAL + 1
                store.maintain(PROFILE)
            self.assertFalse(any("/incoming/" in p for p in self.files))
            self.now.return_value += 1
            return publish(*args)

        # Resume the first merge after two later windows have published and
        # removed both originals. The delayed snapshot only has the first run.
        with mock.patch.object(store, "_publish", side_effect=delayed):
            store.maintain(PROFILE)
        self.assertEqual(self.slot.call_count, 3)
        self.assertEqual(sum(p.endswith("/index.json") for p in self.files), 3)
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.2)
        self.save(500)
        self.now.return_value += 3600
        store.maintain(PROFILE)
        self.assertEqual(sum(p.endswith("/index.json") for p in self.files), 2)
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.3)

    def test_cleanup_during_publication(self):
        self.save(100)
        self.now.return_value += 3600
        listing = {}

        def concurrent(stream, path):
            self.upload(stream, path)
            if path.endswith("/times.json.gz"):
                listing.update(store._inventory(self.volume)[0])

        self.volume.batch_upload.return_value.__enter__.return_value.put_file.side_effect = concurrent
        store.maintain(PROFILE)
        self.assertTrue(listing)
        self.now.return_value += 3600
        store._prune(self.volume, listing, set(), False)
        self.assertFalse(any("/incoming/" in p for p in self.files))
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.1)

    def test_short_read(self):
        payload = self.save(100)
        self.now.return_value += 3600
        self.volume.read_file.side_effect = lambda path: [payload[:-1]]
        store.maintain(PROFILE)
        self.assertEqual(len(self.files), 1)
        self.assertIn("/incoming/", next(iter(self.files)))

    def test_upload_during_merge(self):
        self.save(100)
        old = next(iter(self.files))
        late = old.replace(old.split("/")[-1], "c" * 32 + ".json.gz")
        data = json.loads(gzip.decompress(self.files[old][1]))
        data["run_id"] = "c" * 32
        self.now.return_value += 7200
        with mock.patch.object(store, "_publish", return_value=False):
            self.save(300)
            store.maintain(PROFILE)
        self.assertIn(old, self.files)
        self.now.return_value += 7200
        publish = store._publish

        def concurrent(*args):
            self.files[late] = self.now(), gzip.compress(json.dumps(data).encode())
            return publish(*args)

        with mock.patch.object(store, "_publish", side_effect=concurrent):
            self.save(200)
            store.maintain(PROFILE)
        self.assertNotIn(old, self.files)
        self.assertIn(late, self.files)
        self.now.return_value += 7200
        self.save(400)
        store.maintain(PROFILE)
        self.assertNotIn(late, self.files)
        self.assertEqual(len(store.fetch(PROFILE)[0].samples[GROUP][KEY]), 5)

    def test_partial_listing_recovers(self):
        for ms in (100, 200, 300, 400, 500):
            self.save(ms)
            self.now.return_value += 1
        self.now.return_value += 3600
        with mock.patch.object(store, "MAX_ENTRIES", 4):
            self.save(600)
            self.assertEqual(len(self.files), 5)
            store.maintain(PROFILE)
            self.assertEqual(len(self.files), 3)
            self.assertEqual(len(store.fetch(PROFILE)[0].samples[GROUP][KEY]), 5)
            self.save(600)
            self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.35)

    def test_bad_runs_do_not_block_merge(self):
        for i in range(64):
            path = f"{store.ROOT}/{PROFILE}/incoming/2025-01-01/00/{i:032x}.json.gz"
            self.files[path] = self.now(), b"invalid"
        self.now.return_value += 3600
        self.save(200)
        self.now.return_value += 3600
        store.maintain(PROFILE)
        self.assertTrue(all("/snapshots/" in p for p in self.files))
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.2)

    def test_rejected_snapshot_keeps_source(self):
        self.save(100)
        self.now.return_value += 3600
        with (
            mock.patch.object(times.History, "snapshots", return_value=[b""]),
            self.assertLogs(store.log, level="DEBUG") as logs,
        ):
            store.maintain(PROFILE)
        self.assertIn("rejected", logs.output[0])
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.1)

    def test_interrupted_publication(self):
        self.save(100)
        self.volume.iterdir.reset_mock()
        self.slot.return_value = False
        store.maintain(PROFILE)
        self.volume.iterdir.assert_not_called()
        self.slot.return_value = True

        def interrupted(stream, path):
            if path.endswith("/index.json"):
                raise OSError("offline")
            self.upload(stream, path)

        batch = self.volume.batch_upload.return_value.__enter__.return_value
        batch.put_file.side_effect = interrupted
        store.maintain(PROFILE)
        self.assertEqual(len(self.files), 2)
        with mock.patch.object(store, "RECENT_FILES", 0):
            self.assertFalse(store.fetch(PROFILE)[0].samples)
        orphan = next(path for path in self.files if "/snapshots/" in path)
        self.folders.add(f"{store.ROOT}/{PROFILE}/incoming/2024-12-01/00")
        self.now.return_value += 3600
        store.maintain(PROFILE)
        self.assertFalse(self.folders)
        # A missing index may still be in flight.
        self.assertIn(orphan, self.files)
        self.assertEqual(store.fetch(PROFILE)[0].seconds(GROUP, KEY), 0.1)
        self.now.return_value += times.TTL
        store.maintain(PROFILE)
        self.assertNotIn(orphan, self.files)

    def test_prune(self):
        self.save(100)
        old = next(iter(self.files))
        self.now.return_value += 3600
        with mock.patch.object(store, "BUDGET", 300):
            self.save(200, "cpu-c8-m32768-p6-t4")
            store.maintain("cpu-c8-m32768-p6-t4")
        self.assertNotIn(old, self.files)
        retained = set(self.files)
        self.now.return_value += times.TTL + 1
        self.assertFalse(store.fetch("cpu-c8-m32768-p6-t4")[0].samples)
        self.slot.side_effect = OSError
        store.maintain(PROFILE)
        self.assertFalse(retained.intersection(self.files))

    def test_new_volume_and_full_volume(self):
        self.volume.iterdir.side_effect = FileNotFoundError
        data = self.save(100)
        self.assertEqual(len(self.files), 1)
        self.volume.iterdir.side_effect = self.list_files
        with mock.patch.object(store, "BUDGET", len(data)):
            self.save(200)
        self.assertEqual(len(self.files), 1)

    def test_unrelated_snapshot_files_survive(self):
        self.save(100)
        store.maintain(PROFILE)
        index = next(p for p in self.files if p.endswith("/index.json"))
        note = index.removesuffix("index.json") + "notes.txt"
        self.files[note] = self.now(), b"unrelated"
        self.now.return_value += times.TTL + 1
        store.maintain(PROFILE)
        self.assertEqual(set(self.files), {note})

    def test_unavailable(self):
        self.modal.Volume.from_name.side_effect = OSError
        self.save(100)
        store.maintain(PROFILE)
        self.assertFalse(store.fetch(PROFILE)[0].samples)
        self.assertFalse(self.files)

    def test_unknown_paths(self):
        with self.assertLogs(store.log, level="DEBUG") as logs:
            self.save(100, "../other")
            store.save(PROFILE, b"invalid")
        self.assertEqual(len(logs.output), 2)
        self.assertFalse(self.files)
        self.save(200)
        path = next(iter(self.files))
        self.files[path.replace("v1/", "v2/")] = self.files.pop(path)
        self.now.return_value += times.TTL + 1
        store.maintain(PROFILE)
        self.assertFalse(store.fetch(PROFILE)[0].samples)
        self.volume.read_file.assert_not_called()
        self.volume.remove_file.assert_not_called()


if __name__ == "__main__":
    run_tests()
