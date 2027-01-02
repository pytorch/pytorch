# Owner(s): ["oncall: distributed checkpointing"]

import os
import tempfile
import threading
import time
from unittest.mock import MagicMock, patch

import torch
import torch.distributed.checkpoint as dcp
import torch.distributed.checkpoint.state_dict_saver as saver
from torch.distributed.checkpoint.staging import AsyncStager
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class _BoundedLock:
    """A lock whose blocking acquires time out, so a leaked lock fails the test instead of hanging it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if not blocking:
            return self._lock.acquire(blocking=False)
        if self._lock.acquire(timeout=10 if timeout == -1 else timeout):
            return True
        raise AssertionError("_ASYNC_SAVE_LOCK was not released")

    def release(self) -> None:
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()


class TestAsyncSaveSerialization(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        self.lock = _BoundedLock()
        patcher = patch.object(saver, "_ASYNC_SAVE_LOCK", self.lock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def assert_lock_free(self) -> None:
        # The upload future's callbacks may still be running.
        self.lock.acquire()
        self.lock.release()

    def test_async_save_waits_for_previous_upload(self) -> None:
        real_save = saver.save

        def slow_save(state_dict, **kwargs):
            time.sleep(0.2)
            return real_save(state_dict, **kwargs)

        with tempfile.TemporaryDirectory() as path:
            ids = [os.path.join(path, str(i)) for i in range(3)]
            futures = []
            with patch.object(saver, "save", slow_save):
                for i, ckpt_id in enumerate(ids):
                    futures.append(
                        dcp.async_save(
                            {"w": torch.full((4,), float(i))},
                            checkpoint_id=ckpt_id,
                            no_dist=True,
                        )
                    )
                    for earlier in futures[:-1]:
                        self.assertTrue(earlier.done())
                for f in futures:
                    f.result()
            for i, ckpt_id in enumerate(ids):
                loaded = {"w": torch.zeros(4)}
                dcp.load(loaded, checkpoint_id=ckpt_id, no_dist=True)
                self.assertEqual(loaded["w"], torch.full((4,), float(i)))

    def test_stateful_state_dict_runs_under_lock(self) -> None:
        test = self

        class Model:
            def state_dict(self):
                test.assertTrue(test.lock.locked())
                return {"w": torch.zeros(4)}

            def load_state_dict(self, state_dict) -> None:
                pass

        with tempfile.TemporaryDirectory() as path:
            dcp.async_save(
                {"model": Model()}, checkpoint_id=path, no_dist=True
            ).result()
        self.assert_lock_free()

    def test_failed_state_dict_releases_lock(self) -> None:
        class Model:
            def state_dict(self):
                raise RuntimeError("state_dict failed")

            def load_state_dict(self, state_dict) -> None:
                pass

        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(RuntimeError, "state_dict failed"):
                dcp.async_save({"model": Model()}, checkpoint_id=path, no_dist=True)
        self.assert_lock_free()

    def test_failed_upload_releases_lock(self) -> None:
        def failing_save(state_dict, **kwargs):
            self.assertTrue(self.lock.locked())
            raise RuntimeError("upload failed")

        with tempfile.TemporaryDirectory() as path:
            with patch.object(saver, "save", failing_save):
                f = dcp.async_save(
                    {"w": torch.zeros(4)}, checkpoint_id=path, no_dist=True
                )
                with self.assertRaisesRegex(RuntimeError, "upload failed"):
                    f.result()
        self.assert_lock_free()

    def test_failed_staging_releases_lock(self) -> None:
        def failing_stage(state_dict):
            self.assertTrue(self.lock.locked())
            raise RuntimeError("staging failed")

        stager = MagicMock(spec=AsyncStager)
        stager.stage.side_effect = failing_stage
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(RuntimeError, "staging failed"):
                dcp.async_save(
                    {"w": torch.zeros(4)},
                    checkpoint_id=path,
                    async_stager=stager,
                    no_dist=True,
                )
        self.assert_lock_free()


if __name__ == "__main__":
    run_tests()
