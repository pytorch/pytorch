# Owner(s): ["oncall: distributed"]

from unittest import mock

import torch
import torch.distributed as c10d
from torch.distributed.collective_utils import (
    _check_rng_sync,
    _check_rng_sync_internal,
    _summarize_ranks,
    all_gather,
    broadcast,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.testing import FileCheck
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.distributed.fake_pg import FakeStore


class TestCollectiveUtils(MultiProcessTestCase):
    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def tearDown(self) -> None:
        super().tearDown()

    def opts(self, threads=2):
        opts = c10d.ProcessGroupGloo._Options()
        opts._timeout = 50.0
        opts._threads = threads
        return opts

    def test_broadcast_result(self) -> None:
        """
        Basic unit test for broadcast using a process group of default world size.
        """
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        pg = c10d.new_group(pg_options=self.opts())

        func = mock.MagicMock()
        func.return_value = pg.rank()

        res = broadcast(data_or_fn=func, rank=0, pg=pg)
        if res != 0:
            raise AssertionError(f"Expect res to be 0 (got {res})")

        if pg.rank() == 0:
            func.assert_called_once()
        else:
            func.assert_not_called()

        func.reset_mock()

        res = broadcast(data_or_fn=func, rank=1, pg=pg)
        if res != 1:
            raise AssertionError(f"Expect res to be 1 (got {res})")

        if pg.rank() == 1:
            func.assert_called_once()
        else:
            func.assert_not_called()

    def test_broadcast_result_no_pg(self) -> None:
        """
        Ensure broadcast has no dependency on torch.distributed when run in single process.
        """
        func = mock.MagicMock()
        broadcast(data_or_fn=func, rank=0)
        func.assert_called_once()

    def test_broadcast_result_raises_exceptions_from_func(
        self,
    ) -> None:
        """
        Ensure broadcast exception is propagated properly.
        """
        # no process group
        func = mock.MagicMock()
        exc = Exception("test exception")
        func.side_effect = exc
        expected_exception = "test exception"
        with self.assertRaisesRegex(Exception, expected_exception):
            broadcast(data_or_fn=func, rank=0)

    def test_all_gather_result(self) -> None:
        """
        Basic unit test for all_gather using a process group of default world size.
        """
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        pg = c10d.new_group(pg_options=self.opts())

        func = mock.MagicMock()
        func.return_value = pg.rank()

        res = all_gather(data_or_fn=func, pg=pg)
        func.assert_called_once()
        if res != list(range(self.world_size)):
            raise AssertionError(
                f"Expect res to be list of 0 through {self.world_size} (got {res})"
            )

    def test_all_gather_result_no_pg(self) -> None:
        """
        Ensure all_gather has no dependency on torch.distributed when run in single process.
        """
        func = mock.MagicMock()
        all_gather(data_or_fn=func)
        func.assert_called_once()

    def test_all_gather_result_raises_exceptions_from_func(
        self,
    ) -> None:
        """
        Ensure all_gather exception is propagated properly.
        """
        # no process group
        func = mock.MagicMock()
        exc = Exception("test exception")
        func.side_effect = exc
        expected_exception = "test exception"
        with self.assertRaisesRegex(Exception, expected_exception):
            all_gather(data_or_fn=func)

    @parametrize("device", ["cpu", "cuda"])
    @skip_if_lt_x_gpu(4)
    def test_check_rng_sync(
        self,
        device,
    ) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            self.skipTest("Cuda is not available")
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        group = torch.distributed.distributed_c10d._get_default_group()
        generator = torch.Generator(device=device)
        generator.manual_seed(123)
        value_ranks, _ = _check_rng_sync_internal(generator, group)
        self.assertEqual(len(value_ranks), 1, value_ranks)
        for actual, expected in zip(value_ranks.values(), [{0, 1, 2, 3}]):
            self.assertEqual(actual, expected, actual)

        if torch.distributed.get_rank() == 1:
            torch.randn((10,), device=device, generator=generator)
        value_ranks, _ = _check_rng_sync_internal(generator, group)
        self.assertEqual(len(value_ranks), 2, value_ranks)
        for actual, expected in zip(value_ranks.values(), [{0, 2, 3}, {1}]):
            self.assertEqual(actual, expected, actual)

        if torch.distributed.get_rank() == 0:
            generator.manual_seed(456)
        value_ranks, _ = _check_rng_sync_internal(generator, group)
        self.assertEqual(len(value_ranks), 3, value_ranks)
        for actual, expected in zip(value_ranks.values(), [{0}, {1}, {2, 3}]):
            self.assertEqual(actual, expected, actual)

        log_str = _check_rng_sync(generator, group)
        FileCheck().check("Generator desync detected").check("Ranks").check("0").check(
            "1"
        ).check("2:4").run(log_str)


class TestUtils(TestCase):
    def setUp(self):
        super().setUp()

        if not c10d.is_initialized():
            self.rank = 0
            self.world_size = 4096

            store = FakeStore()
            c10d.init_process_group(
                backend="fake",
                world_size=self.world_size,
                rank=self.rank,
                store=store,
            )

    def tearDown(self):
        c10d.destroy_process_group()

    def test_summarize_ranks(self):
        mesh_dim_names = ("pp", "dp", "tp")
        mesh = init_device_mesh("cpu", (8, 64, 8), mesh_dim_names=mesh_dim_names)
        ranks_lists = {name: mesh[name].mesh.tolist() for name in mesh_dim_names}
        summaries = {
            name: _summarize_ranks(ranks_lists[name]) for name in mesh_dim_names
        }
        self.assertEqual(summaries["pp"], "0:4096:512")
        self.assertEqual(summaries["dp"], "0:512:8")
        self.assertEqual(summaries["tp"], "0:8")

        self.assertEqual(
            _summarize_ranks([1, 2, 3, 6, 7, 8, 10, 12, 14, 16]),
            "1:4,6:9,10:18:2",
        )
        self.assertEqual(
            _summarize_ranks([1]),
            "1",
        )

    def test_check_rng_sync_internal_dispatch(self):
        # cuda/xpu generators use the Philox (seed, offset) check; every other
        # device (cpu, in-tree mps/mtia, and out-of-tree accelerators) falls
        # back to comparing full generator state tensors.
        import torch.distributed.collective_utils as collective_utils

        group = mock.sentinel.group
        for device_type, expect_philox in [
            ("cuda", True),
            ("xpu", True),
            ("cpu", False),
            ("mtia", False),
            ("privateuse1", False),
        ]:
            with self.subTest(device_type=device_type):
                generator = mock.MagicMock()
                generator.device.type = device_type
                with (
                    mock.patch.object(
                        collective_utils, "_check_philox_rng_sync"
                    ) as philox_check,
                    mock.patch.object(
                        collective_utils, "_check_full_state_rng_sync"
                    ) as full_state_check,
                ):
                    collective_utils._check_rng_sync_internal(generator, group)
                if expect_philox:
                    philox_check.assert_called_once_with(generator, group)
                    full_state_check.assert_not_called()
                else:
                    full_state_check.assert_called_once_with(generator, group)
                    philox_check.assert_not_called()

    def test_state_digest(self):
        # The digest must differ whenever the state bytes differ, including
        # byte permutations that an XOR-based hash would collapse.
        import torch.distributed.collective_utils as collective_utils

        state_a = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
        state_b = torch.tensor([2, 1, 3, 4], dtype=torch.uint8)
        state_c = torch.tensor([1, 2, 3, 5], dtype=torch.uint8)
        digest_a = collective_utils._state_digest(state_a)
        self.assertEqual(digest_a, collective_utils._state_digest(state_a.clone()))
        self.assertNotEqual(digest_a, collective_utils._state_digest(state_b))
        self.assertNotEqual(digest_a, collective_utils._state_digest(state_c))
        self.assertNotEqual(
            collective_utils._state_digest(state_b),
            collective_utils._state_digest(state_c),
        )

    def test_check_full_state_rng_sync_rejects_unsupported_state(self):
        # Generators whose get_state() does not return a CPU/CUDA tensor must
        # fail with a clear error instead of an obscure collective failure.
        import torch.distributed.collective_utils as collective_utils

        group = mock.sentinel.group
        generator = mock.MagicMock()
        generator.device.type = "privateuse1"
        generator.get_state.return_value = mock.MagicMock(spec=torch.Tensor)
        with mock.patch.object(
            torch.Tensor, "device", new_callable=mock.PropertyMock
        ) as device_prop:
            device_prop.return_value = torch.device("privateuse1")
            with self.assertRaisesRegex(NotImplementedError, "privateuse1"):
                collective_utils._check_full_state_rng_sync(generator, group)
        generator.get_state.return_value = "not-a-tensor"
        with self.assertRaisesRegex(NotImplementedError, "does not return a tensor"):
            collective_utils._check_full_state_rng_sync(generator, group)


instantiate_parametrized_tests(TestCollectiveUtils)

if __name__ == "__main__":
    run_tests()
