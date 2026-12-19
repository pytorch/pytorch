# Owner(s): ["oncall: distributed checkpointing"]

import faulthandler
import functools
import os
import signal
import sys
from unittest.mock import Mock, patch

import torch
import torch.distributed.checkpoint._async_process_executor as async_process_executor
import torch.testing._internal.common_utils as common
from torch import distributed as dist
from torch.distributed.checkpoint._async_process_executor import (
    _AsyncCheckpointProcess,
    _ProcessBasedAsyncCheckpointExecutor,
    _ProcessGroupInitInfo,
)
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.state_dict_saver import set_checkpoint_process_init_fn
from torch.distributed.checkpoint.storage import StorageWriter
from torch.distributed.elastic.utils.distributed import get_free_port
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import skip_if_win32
from torch.testing._internal.common_utils import (
    HardwareClassification,
    retry_on_connect_failures,
    run_tests,
    TEST_WITH_DEV_DBG_ASAN,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorContinuousTestBase,
    DTensorTestBase,
    NUM_DEVICES,
    with_comms,
)


if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)


_INIT_FN_ENV = "DCP_TEST_CHECKPOINT_PROCESS_INIT_FN"


def _set_init_fn_env() -> None:
    os.environ[_INIT_FN_ENV] = str(os.getpid())


def _init_fn(fail: bool) -> None:
    if fail:
        raise ValueError("init_fn failed")


def _exiting_init_fn() -> None:
    sys.exit(3)


class TestStorageWriter(StorageWriter):
    """Unified test storage writer with configurable behaviors."""

    def __init__(
        self,
        behavior="success",
    ):
        """
        Create a test storage writer with specified behavior.

        Args:
            behavior: "success", "fail_once", "segfault", "report_faulthandler"
        """
        self.behavior = behavior
        self.call_count = 0

    def _should_fail(self):
        """Determine if this call should fail based on the configured behavior."""
        self.call_count += 1

        if self.behavior == "success":
            return False
        elif self.behavior == "fail_once":
            return self.call_count == 1

        return False

    # Implement all required StorageWriter methods directly
    def reset(self, checkpoint_id=None):
        """Reset for new checkpoint."""

    def set_up_storage_writer(self, is_coordinator):
        """Set up storage writer."""

    def prepare_local_plan(self, plan):
        """Prepare local plan."""
        return plan

    def prepare_global_plan(self, plans):
        """Prepare global plan."""
        return plans

    def write_data(self, plan, planner):
        """Write data with policy-based failure behavior."""
        from torch.futures import Future

        if self.behavior == "segfault":
            os.kill(os.getpid(), signal.SIGSEGV)
        if self.behavior == "report_faulthandler":
            raise RuntimeError(f"faulthandler enabled: {faulthandler.is_enabled()}")
        if self.behavior == "report_init_fn_env":
            ran_here = os.environ.get(_INIT_FN_ENV) == str(os.getpid())
            raise RuntimeError(f"init_fn ran in this process: {ran_here}")

        # Check if we should fail based on policy
        if self._should_fail():
            raise RuntimeError(
                f"TestStorageWriter: {self.behavior} policy triggered failure on call {self.call_count}"
            )

        # Return a Future that completes to simple WriteResult-like objects
        future = Future()
        result = [{"success": True, "bytes_written": 100}]
        future.set_result(result)
        return future

    def finish(self, metadata, results):
        """Finish checkpoint."""
        return None

    def storage_meta(self):
        """Return storage metadata."""
        return None

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id):
        """Validate checkpoint ID."""
        return True


class TestAsyncProcessExecutor(DTensorTestBase):
    """Test suite for async checkpoint process executor error handling using public APIs."""

    hw_classification = HardwareClassification.ACCELERATOR

    @with_comms
    def test_checkpoint_save_failure_continues_serving(self, device) -> None:
        """Test that checkpoint save failure doesn't exit process, continues serving."""

        test_state_dict = {
            "model": {"weight": torch.randn(4, 4), "bias": torch.randn(4)},
            "optimizer": {"param_groups": [{"lr": 0.01}]},
            "epoch": 5,
        }

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DCP_USE_PREFIX_STORE", None)

            # 1. Simulate a failure in creating PG in background process.
            with patch(
                "torch.distributed.checkpoint._async_process_executor.get_free_port",
                return_value=-1,
            ):
                with self.assertRaises(ValueError) as _:
                    proc_executor = _ProcessBasedAsyncCheckpointExecutor()
                    fut = proc_executor.execute_save(
                        staging_future_or_state_dict=test_state_dict,
                    )
                    fut.result()

            # 2. Attempt save with failing storage writer
            with patch(
                "torch.distributed.checkpoint._async_process_executor.get_free_port",
                return_value=get_free_port(),
            ) as mock_get_free_port:
                proc_executor = _ProcessBasedAsyncCheckpointExecutor()
                fut = proc_executor.execute_save(
                    staging_future_or_state_dict=test_state_dict,
                    storage_writer=TestStorageWriter(behavior="fail_once"),
                )
                self.assertIn(
                    "fail_once policy triggered failure", str(fut.exception())
                )
                # Verify new process was created for this attempt
                if dist.get_rank() == 0:
                    mock_get_free_port.assert_called_once()

            # 3. Second save attempt with successful storage writer - process should still be alive
            with patch(
                "torch.distributed.checkpoint._async_process_executor.get_free_port",
            ) as mock_get_free_port:
                proc_executor = _ProcessBasedAsyncCheckpointExecutor()
                fut = proc_executor.execute_save(
                    staging_future_or_state_dict=test_state_dict,
                    storage_writer=TestStorageWriter(behavior="success"),
                )
                result = fut.result()
                # Verify process is still alive
                mock_get_free_port.assert_not_called()
                # Verify successful save
                self.assertIsNotNone(result)

    @with_comms
    def test_init_fn_failure_on_one_rank_fails_every_rank(self, device) -> None:
        test_state_dict = {"model": {"weight": torch.randn(4, 4)}}
        failing_rank = dist.get_rank() == 0

        set_checkpoint_process_init_fn(functools.partial(_init_fn, failing_rank))
        try:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("DCP_USE_PREFIX_STORE", None)
                fut = _ProcessBasedAsyncCheckpointExecutor().execute_save(
                    staging_future_or_state_dict=test_state_dict,
                    storage_writer=TestStorageWriter(behavior="success"),
                )
                exc = fut.exception()
        finally:
            set_checkpoint_process_init_fn(None)

        expected = "init_fn failed" if failing_rank else "failed in another rank"
        self.assertIn(expected, str(exc))
        self.assertIsNone(async_process_executor._CHECKPOINT_PROCESS)


class TestAsyncProcessExecutorPrefixStore(TestCase):
    # Uses CPU tensors and a single-rank Gloo process group.
    hw_classification = HardwareClassification.GENERIC

    @skip_if_win32()
    @retry_on_connect_failures
    def test_checkpoint_save_with_prefix_store_enabled(self) -> None:
        """Test that checkpoint save works when DCP_USE_PREFIX_STORE is enabled."""

        test_state_dict = {
            "model": {"weight": torch.randn(4, 4), "bias": torch.randn(4)},
            "optimizer": {"param_groups": [{"lr": 0.01}]},
            "epoch": 5,
        }

        master_addr = "localhost"
        master_port = str(common.find_free_port())

        # retry_on_connect_failures re-runs this whole body on a RuntimeError,
        # so nothing it created may survive a failed attempt.
        try:
            with patch.dict(
                os.environ,
                {
                    "DCP_USE_PREFIX_STORE": "1",
                    "MASTER_ADDR": master_addr,
                    "MASTER_PORT": master_port,
                },
            ):
                with patch(
                    "torch.distributed.checkpoint._async_process_executor.get_free_port"
                ) as mock_get_free_port:
                    dist.init_process_group(
                        backend=dist.Backend.GLOO,
                        rank=0,
                        world_size=1,
                    )

                    proc_executor = _ProcessBasedAsyncCheckpointExecutor()
                    fut = proc_executor.execute_save(
                        staging_future_or_state_dict=test_state_dict,
                        storage_writer=TestStorageWriter(behavior="success"),
                    )
                    result = fut.result()
                    self.assertIsNotNone(result)
                    mock_get_free_port.assert_not_called()
        finally:
            # The daemon is cached in a module global and outlives the test. Drop
            # it first: its __del__ terminates the child while the rank-0 store
            # that child is connected to is still owned by the live group.
            async_process_executor._CHECKPOINT_PROCESS = None
            if dist.is_initialized():
                dist.destroy_process_group()


class TestAsyncProcessDiagnostics(TestCase):
    """Single-rank tests of what the background process reports when it fails."""

    hw_classification = HardwareClassification.GENERIC

    # Exercise the EOF path even when the process still has cleanup to do.
    def test_eof_omits_unknown_exit_code_after_bounded_join(self) -> None:
        process = _AsyncCheckpointProcess.__new__(_AsyncCheckpointProcess)
        child = Mock(exitcode=None)
        child.is_alive.return_value = False
        process._save_process = child
        pipe = Mock()
        pipe.recv.side_effect = EOFError
        process._process_pipe = pipe

        with patch.object(child, "is_alive", return_value=True):
            with self.assertRaises(RuntimeError) as caught:
                process._wait_for_response()

        child.join.assert_called_once_with(timeout=30)
        self.assertEqual(
            str(caught.exception), "Checkpoint background process is dead."
        )
        self.assertTrue(caught.exception.__suppress_context__)

    def test_already_exited_process_reports_exit_code_zero(self) -> None:
        process = _AsyncCheckpointProcess.__new__(_AsyncCheckpointProcess)
        child = Mock(exitcode=0)
        child.is_alive.return_value = False
        process._save_process = child
        pipe = Mock()
        process._process_pipe = pipe

        with self.assertRaises(RuntimeError) as caught:
            process._wait_for_response()

        child.join.assert_called_once_with()
        pipe.recv.assert_not_called()
        self.assertEqual(
            str(caught.exception), "Checkpoint background process is dead. Exit code: 0"
        )

    def test_already_exited_process_reports_its_queued_error(self) -> None:
        process = _AsyncCheckpointProcess.__new__(_AsyncCheckpointProcess)
        child = Mock(exitcode=0)
        child.is_alive.return_value = False
        process._save_process = child
        process._has_init_fn = True
        pipe = Mock()
        pipe.poll.return_value = True
        pipe.recv.return_value = ValueError("init_fn failed")
        process._process_pipe = pipe

        with self.assertRaisesRegex(ValueError, "init_fn failed"):
            process._wait_for_response()

    def _start_up(self, init_fn) -> tuple[Mock, Mock, Mock, Mock]:
        """Run the checkpoint process's startup in this process with a prefix store
        and a mocked process group, then stop it."""
        pg_init_info = _ProcessGroupInitInfo.__new__(_ProcessGroupInitInfo)
        pg_init_info.local_rank = 0
        pg_init_info.global_rank = 0
        pg_init_info.world_size = 1
        pg_init_info.tcp_store_master_addr = "localhost"
        pg_init_info.tcp_store_master_port = 12345
        pg_init_info.use_prefix_store = True
        pg_init_info.startup_id = "startup"
        pg_init_info.disable_automatic_gc = False
        pg_init_info.disable_manual_gc = False
        parent_conn = Mock()
        parent_conn.recv.return_value = (
            async_process_executor._CheckpointSaveProcessControlOpts.TERMINATE
        )
        with (
            patch.dict(os.environ),
            patch.object(async_process_executor, "_init_logger"),
            patch.object(async_process_executor, "TCPStore"),
            patch.object(async_process_executor, "PrefixStore") as prefix_store,
            patch.object(async_process_executor.dist, "init_process_group"),
            patch.object(async_process_executor.dist, "barrier") as barrier,
            patch.object(async_process_executor.dist, "all_reduce") as all_reduce,
            patch.object(async_process_executor.dist, "destroy_process_group"),
        ):
            _AsyncCheckpointProcess._checkpointing_subprocess(
                pg_init_info, parent_conn, init_fn
            )
        parent_conn.send.assert_called_once_with(
            async_process_executor._CheckpointSaveProcessControlOpts.INIT_COMPLETE
        )
        return prefix_store, barrier, all_reduce, parent_conn

    def test_startup_without_init_fn_is_unchanged(self) -> None:
        prefix_store, barrier, all_reduce, _ = self._start_up(init_fn=None)

        self.assertEqual(prefix_store.call_args.args[0], "AsyncCheckpointProcess/")
        barrier.assert_called_once_with()
        all_reduce.assert_not_called()

    def test_startup_with_init_fn_agrees_on_its_outcome(self) -> None:
        prefix_store, barrier, all_reduce, _ = self._start_up(init_fn=lambda: None)

        self.assertEqual(
            prefix_store.call_args.args[0], "AsyncCheckpointProcess/startup/"
        )
        barrier.assert_not_called()
        all_reduce.assert_called_once()

    def _save_exception(
        self, behavior: str, checkpoint_process_init_fn=None
    ) -> BaseException | None:
        test_state_dict = {"model": {"weight": torch.randn(4, 4)}}
        master_port = str(common.find_free_port())
        env = {
            "DCP_USE_PREFIX_STORE": "1",
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": master_port,
        }
        set_checkpoint_process_init_fn(checkpoint_process_init_fn)
        try:
            with patch.dict(os.environ, env):
                dist.init_process_group(backend=dist.Backend.GLOO, rank=0, world_size=1)
                fut = _ProcessBasedAsyncCheckpointExecutor().execute_save(
                    staging_future_or_state_dict=test_state_dict,
                    storage_writer=TestStorageWriter(behavior=behavior),
                )
                return fut.exception()
        finally:
            set_checkpoint_process_init_fn(None)
            # The returned exception's traceback keeps the process object
            # alive, so stop the child here instead of relying on __del__.
            proc = async_process_executor._CHECKPOINT_PROCESS
            async_process_executor._CHECKPOINT_PROCESS = None
            if proc is not None:
                proc._save_process.terminate()
                proc._save_process.join(timeout=30)
            if dist.is_initialized():
                dist.destroy_process_group()

    @skip_if_win32()
    @retry_on_connect_failures
    def test_crash_reports_signal_exit_code(self) -> None:
        exc = self._save_exception("segfault")
        self.assertIn(
            f"Checkpoint background process is dead. Exit code: {-signal.SIGSEGV}",
            str(exc),
        )

    @skip_if_win32()
    @retry_on_connect_failures
    def test_faulthandler_enabled_in_background_process(self) -> None:
        exc = self._save_exception("report_faulthandler")
        self.assertIn("faulthandler enabled: True", str(exc))

    @skip_if_win32()
    @retry_on_connect_failures
    def test_init_fn_runs_in_the_background_process(self) -> None:
        exc = self._save_exception(
            "report_init_fn_env", checkpoint_process_init_fn=_set_init_fn_env
        )
        self.assertIn("init_fn ran in this process: True", str(exc))

    @skip_if_win32()
    @retry_on_connect_failures
    def test_init_fn_failure_fails_the_save(self) -> None:
        exc = self._save_exception(
            "report_init_fn_env",
            checkpoint_process_init_fn=functools.partial(_init_fn, True),
        )
        self.assertIsInstance(exc, ValueError)
        self.assertIn("init_fn failed", str(exc))

    @skip_if_win32()
    @retry_on_connect_failures
    def test_init_fn_exit_fails_the_save(self) -> None:
        exc = self._save_exception(
            "report_init_fn_env", checkpoint_process_init_fn=_exiting_init_fn
        )
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn("SystemExit(3)", str(exc))


class TestProcessGroupInitInfo(DTensorContinuousTestBase):
    """Test suite for _ProcessGroupInitInfo."""

    hw_classification = HardwareClassification.ACCELERATOR

    world_size = NUM_DEVICES

    @with_comms
    def test_process_group_init_info_with_default_pg(self, device) -> None:
        """Test that ProcessGroupInitInfo correctly initializes."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DCP_USE_PREFIX_STORE", None)

            pg_init_info = _ProcessGroupInitInfo()

            self.assertEqual(pg_init_info.global_rank, dist.get_rank())
            self.assertEqual(pg_init_info.world_size, dist.get_world_size())
            self.assertIsNotNone(pg_init_info.tcp_store_master_addr)
            self.assertGreater(pg_init_info.tcp_store_master_port, 0)
            self.assertEqual(pg_init_info.use_prefix_store, False)

    @with_comms
    def test_process_group_init_info_with_prefix_store_env_var(self, device) -> None:
        """Test that ProcessGroupInitInfo handles DCP_USE_PREFIX_STORE environment variable."""

        # Flag enabled, addr/port correctly defined
        with patch.dict(
            os.environ,
            {
                "DCP_USE_PREFIX_STORE": "1",
                "MASTER_ADDR": "localhost",
                "MASTER_PORT": "12345",
            },
        ):
            pg_init_info = _ProcessGroupInitInfo()
            # Each startup gets its own namespace in the prefix store.
            self.assertNotEqual(
                pg_init_info.startup_id, _ProcessGroupInitInfo().startup_id
            )
        self.assertTrue(pg_init_info.use_prefix_store)

        # Missing port
        with patch.dict(
            os.environ, {"DCP_USE_PREFIX_STORE": "1", "MASTER_ADDR": "localhost"}
        ):
            os.environ.pop("MASTER_PORT", None)
            with self.assertRaises(CheckpointException):
                pg_init_info = _ProcessGroupInitInfo()
        # Missing addr
        with patch.dict(
            os.environ, {"DCP_USE_PREFIX_STORE": "1", "MASTER_PORT": "12345"}
        ):
            os.environ.pop("MASTER_ADDR", None)
            with self.assertRaises(CheckpointException):
                pg_init_info = _ProcessGroupInitInfo()
        # Invalid port
        with patch.dict(
            os.environ,
            {
                "DCP_USE_PREFIX_STORE": "1",
                "MASTER_ADDR": "localhost",
                "MASTER_PORT": "a",
            },
        ):
            with self.assertRaises(CheckpointException):
                pg_init_info = _ProcessGroupInitInfo()

    @with_comms
    def test_process_group_init_info_without_prefix_store_env_var(self, device) -> None:
        """Test that ProcessGroupInitInfo defaults to not using prefix store."""

        # Env var set to 0
        with patch.dict(os.environ, {"DCP_USE_PREFIX_STORE": "0"}):
            pg_init_info = _ProcessGroupInitInfo()
            self.assertFalse(pg_init_info.use_prefix_store)

        # Missing env var
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DCP_USE_PREFIX_STORE", None)
            pg_init_info = _ProcessGroupInitInfo()
            self.assertFalse(pg_init_info.use_prefix_store)

        # Invalid env var
        with patch.dict(os.environ, {"DCP_USE_PREFIX_STORE": "2"}):
            pg_init_info = _ProcessGroupInitInfo()
            self.assertFalse(pg_init_info.use_prefix_store)

        with patch.dict(os.environ, {"DCP_USE_PREFIX_STORE": "true"}):
            pg_init_info = _ProcessGroupInitInfo()
            self.assertFalse(pg_init_info.use_prefix_store)

        with patch.dict(os.environ, {"DCP_USE_PREFIX_STORE": "false"}):
            pg_init_info = _ProcessGroupInitInfo()
            self.assertFalse(pg_init_info.use_prefix_store)

        with patch.dict(os.environ, {"DCP_USE_PREFIX_STORE": ""}):
            pg_init_info = _ProcessGroupInitInfo()
            self.assertFalse(pg_init_info.use_prefix_store)

    @with_comms
    def test_process_group_init_info_gc_env_vars(self, device) -> None:
        """Test that ProcessGroupInitInfo correctly reads GC-related environment variables."""

        # Test with both GC env vars enabled
        with patch.dict(
            os.environ,
            {
                "DCP_DISABLE_AUTOMATIC_GC": "1",
                "DCP_DISABLE_MANUAL_GC": "1",
            },
        ):
            pg_init_info = _ProcessGroupInitInfo()
            self.assertTrue(pg_init_info.disable_automatic_gc)
            self.assertTrue(pg_init_info.disable_manual_gc)

        # Test with automatic GC disabled, manual GC enabled
        with patch.dict(
            os.environ,
            {
                "DCP_DISABLE_AUTOMATIC_GC": "1",
            },
        ):
            pg_init_info = _ProcessGroupInitInfo()
            self.assertTrue(pg_init_info.disable_automatic_gc)
            self.assertFalse(pg_init_info.disable_manual_gc)

        # Test with automatic GC enabled, manual GC disabled
        with patch.dict(
            os.environ,
            {
                "DCP_DISABLE_MANUAL_GC": "1",
            },
        ):
            pg_init_info = _ProcessGroupInitInfo()
            self.assertFalse(pg_init_info.disable_automatic_gc)
            self.assertTrue(pg_init_info.disable_manual_gc)

        # Test with both GC env vars disabled
        with patch.dict(
            os.environ,
            {
                "DCP_DISABLE_AUTOMATIC_GC": "0",
                "DCP_DISABLE_MANUAL_GC": "0",
            },
        ):
            pg_init_info = _ProcessGroupInitInfo()
            self.assertFalse(pg_init_info.disable_automatic_gc)
            self.assertFalse(pg_init_info.disable_manual_gc)


instantiate_device_type_tests(
    TestAsyncProcessExecutor, globals(), except_for="cpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestProcessGroupInitInfo, globals(), except_for="cpu", allow_xpu=True
)
if __name__ == "__main__":
    run_tests()
