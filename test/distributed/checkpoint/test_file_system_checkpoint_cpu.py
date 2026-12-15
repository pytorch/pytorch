# Owner(s): ["oncall: distributed"]

import io
import os
import stat
import sys
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, IO
from unittest import mock, skipUnless

import torch
import torch.distributed as dist
from torch.distributed._shard import sharded_tensor
from torch.distributed._shard.sharded_tensor import ShardedTensor, state_dict_hook
from torch.distributed._shard.sharding_spec import (
    ChunkShardingSpec,
    EnumerableShardingSpec,
    ShardingSpec,
    ShardMetadata,
)
from torch.distributed.checkpoint import (
    FileSystemReader,
    FileSystemWriter,
    load,
    load_state_dict,
    save,
    save_state_dict,
)
from torch.distributed.checkpoint._extension import ZStandard
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.filesystem import FileSystem
from torch.distributed.checkpoint.stateful import Stateful
from torch.testing._internal.common_distributed import MultiProcContinuousTest
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TEST_WITH_DEV_DBG_ASAN,
    TestCase,
)
from torch.testing._internal.distributed._shard.sharded_tensor._test_st_common import (
    MyShardedModel1,
)
from torch.testing._internal.distributed.checkpoint_utils import (
    get_test_extension_registry,
    Rot13Example,
)


if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)


_THREAD_COUNTS = {1, 2}


def assert_state_dict_equal(
    self: TestCase,
    state_dict_1: dict[str, torch.Tensor],
    state_dict_2: dict[str, torch.Tensor],
) -> bool:
    self.assertEqual(
        len(state_dict_1), len(state_dict_2), "state_dict must be the same size"
    )
    self.assertEqual(
        set(state_dict_1.keys()),
        set(state_dict_2.keys()),
        "state_dict keys do not match",
    )

    for key, value_1 in state_dict_1.items():
        value_2 = state_dict_2[key]
        if isinstance(value_1, ShardedTensor):
            for local_shard_1, local_shard_2 in zip(
                value_1.local_shards(), value_2.local_shards()
            ):
                self.assertTrue(
                    torch.equal(local_shard_1.tensor, local_shard_2.tensor),
                    lambda msg: f"{msg}\nKey {key}'s shard does not match",
                )
        elif isinstance(value_1, torch.Tensor):
            self.assertTrue(
                torch.equal(value_1, value_2),
                lambda msg: f"{msg}\nKey {key}'s tensor does not match",
            )
        elif isinstance(value_1, Stateful):
            self.assertEqual(value_1, value_2)

    return True


class MyTestModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_1 = torch.nn.Linear(5, 5)
        self.linear_2 = torch.nn.Linear(5, 1)
        self.emb = torch.nn.EmbeddingBag(5, 10)


# The ShardedModels are borrowed from test/distributed/_sharded_tensor/test_sharded_tensor.py
class MyShardedModel3(torch.nn.Module):
    def __init__(
        self,
        spec: ShardingSpec,
    ) -> None:
        super().__init__()
        self.sharded_tensor: ShardedTensor = sharded_tensor.rand(
            spec, 10, 20, init_rrefs=False
        )


class BlobState:
    def __init__(self, value: IO[bytes]) -> Any:
        self.state = {"blob": value}

    def state_dict(self) -> dict[str, Any]:
        return self.state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.state = state_dict

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BlobState) and self.state == other.state

    def __repr__(self) -> str:
        return f"BlobState({self.state['blob']})"


class TestDistributedStateDictSaveLoad(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @skipUnless(os.name == "posix", "requires POSIX checkpoint publication")
    def test_interrupted_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            unrelated = path / "user.distcp"
            unrelated.touch()
            unrelated_legacy = path / "__0_99.distcp"
            unrelated_legacy.touch()
            first = {"weight": torch.tensor([1])}
            second = {"weight": torch.tensor([2])}
            writer = FileSystemWriter(path)
            save(first, storage_writer=writer, no_dist=True)
            with mock.patch.object(
                writer, "finish", side_effect=OSError("interrupted")
            ):
                with self.assertRaisesRegex(CheckpointException, "interrupted"):
                    save(second, storage_writer=writer, no_dist=True)

            restored = {"weight": torch.empty_like(first["weight"])}
            load(restored, checkpoint_id=path, no_dist=True)
            self.assertEqual(restored, first)

            save(second, storage_writer=writer, no_dist=True)
            load(restored, checkpoint_id=path, no_dist=True)
            self.assertEqual(restored, second)
            metadata = FileSystemReader(path).read_metadata()
            live_files = {item.relative_path for item in metadata.storage_data.values()}
            self.assertEqual(
                {file.name for file in path.glob("*.distcp")},
                live_files | {unrelated.name, unrelated_legacy.name},
            )

    @skipUnless(os.name == "posix", "requires POSIX checkpoint publication")
    def test_overwrite_unreadable_metadata_preserves_legacy_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save({"weight": torch.tensor([1])}, checkpoint_id=path, no_dist=True)
            (path / ".metadata").write_bytes(b"")
            second = {"weight": torch.tensor([2])}
            with self.assertWarnsRegex(
                UserWarning, "Legacy shard files will be retained"
            ):
                save(second, checkpoint_id=path, no_dist=True)
            self.assertTrue((path / "__0_0.distcp").exists())
            restored = {"weight": torch.tensor([0])}
            load(restored, checkpoint_id=path, no_dist=True)
            self.assertEqual(restored, second)

    @skipUnless(os.name == "posix", "requires POSIX checkpoint publication")
    def test_overwrite_replace_failure_preserves_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = {"weight": torch.tensor([1])}
            save(first, checkpoint_id=tmp, no_dist=True)
            with mock.patch("os.replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(CheckpointException, "replace failed"):
                    save({"weight": torch.tensor([2])}, checkpoint_id=tmp, no_dist=True)

            restored = {"weight": torch.empty_like(first["weight"])}
            load(restored, checkpoint_id=tmp, no_dist=True)
            self.assertEqual(restored, first)

    @skipUnless(os.name == "posix", "requires POSIX checkpoint publication")
    def test_overwrite_directory_sync_failure_preserves_previous_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save({"weight": torch.tensor([0])}, checkpoint_id=path, no_dist=True)
            save({"weight": torch.tensor([1])}, checkpoint_id=path, no_dist=True)
            old_shards = set(path.glob("*.distcp"))
            self.assertTrue(old_shards)
            manifest = path / ".metadata"
            old_manifest = manifest.read_bytes()
            fsync = os.fsync

            def fail_after_replace(fd: int) -> None:
                if (
                    stat.S_ISDIR(os.fstat(fd).st_mode)
                    and manifest.read_bytes() != old_manifest
                ):
                    raise OSError("directory sync failed")
                fsync(fd)

            second = {"weight": torch.tensor([2])}
            with mock.patch("os.fsync", side_effect=fail_after_replace):
                with self.assertRaisesRegex(
                    CheckpointException, "directory sync failed"
                ):
                    save(second, checkpoint_id=path, no_dist=True)

            self.assertTrue(all(shard.exists() for shard in old_shards))
            restored = {"weight": torch.empty_like(second["weight"])}
            load(restored, checkpoint_id=path, no_dist=True)
            self.assertEqual(restored, second)

    @parametrize("thread_count", _THREAD_COUNTS)
    def test_read_write_only_tensor(self, thread_count) -> None:
        with tempfile.TemporaryDirectory() as path:
            state_dict_to_save = MyTestModule().state_dict()

            fs_writer = FileSystemWriter(path=path, thread_count=thread_count)
            save_state_dict(
                state_dict=state_dict_to_save,
                storage_writer=fs_writer,
                no_dist=True,
            )

            state_dict_to_load_to = MyTestModule().state_dict()

            with self.assertRaises(AssertionError):
                assert_state_dict_equal(self, state_dict_to_load_to, state_dict_to_save)

            # Load from file without any resharding
            fs_reader = FileSystemReader(path=path)
            load_state_dict(
                state_dict=state_dict_to_load_to,
                storage_reader=fs_reader,
                no_dist=True,
            )

            assert_state_dict_equal(self, state_dict_to_load_to, state_dict_to_save)


class TestDistributedStateDictSaveLoadRot13(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("thread_count", _THREAD_COUNTS)
    def test_read_write_tensor_and_blob(self, thread_count) -> None:
        with tempfile.TemporaryDirectory() as path:
            state_dict_to_save = MyTestModule().state_dict()
            state_dict_to_save["test_blob"] = BlobState(b"SomeBlobForTesting")

            fs_writer = FileSystemWriter(
                path=path,
                thread_count=thread_count,
                _extensions=[Rot13Example()],
            )
            save(
                state_dict=state_dict_to_save,
                storage_writer=fs_writer,
            )

            state_dict_to_load_to = MyTestModule().state_dict()
            state_dict_to_load_to["test_blob"] = BlobState(b"")

            with self.assertRaises(AssertionError):
                assert_state_dict_equal(self, state_dict_to_load_to, state_dict_to_save)

            # Load from file without any resharding.  Note there is no extension
            # specification here; it is determined dynamically from the metadata.
            fs_reader = FileSystemReader(
                path=path, _extension_registry=get_test_extension_registry()
            )
            load(
                state_dict=state_dict_to_load_to,
                storage_reader=fs_reader,
            )

            assert_state_dict_equal(self, state_dict_to_load_to, state_dict_to_save)


class TestDistributedStateDictSaveLoadZStandard(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("thread_count", _THREAD_COUNTS)
    def test_read_write_only_tensor(self, thread_count) -> None:
        with tempfile.TemporaryDirectory() as path:
            state_dict_to_save = MyTestModule().state_dict()
            state_dict_to_save["test_blob"] = BlobState(b"SomeBlobForTesting")

            fs_writer = FileSystemWriter(
                path=path,
                thread_count=thread_count,
                _extensions=[ZStandard()],
            )
            save(
                state_dict=state_dict_to_save,
                storage_writer=fs_writer,
            )

            state_dict_to_load_to = MyTestModule().state_dict()
            state_dict_to_load_to["test_blob"] = BlobState(b"")

            with self.assertRaises(AssertionError):
                assert_state_dict_equal(self, state_dict_to_load_to, state_dict_to_save)

            # Load from file without any resharding
            fs_reader = FileSystemReader(path=path)
            load(
                state_dict=state_dict_to_load_to,
                storage_reader=fs_reader,
            )

            assert_state_dict_equal(self, state_dict_to_load_to, state_dict_to_save)


class TestDistributedStateDictSaveLoadWithSharedTensor(MultiProcContinuousTest):
    hw_classification = HardwareClassification.CPU

    world_size = 2

    @classmethod
    def backend_str(cls, device) -> str:
        return "gloo"

    @parametrize("thread_count", _THREAD_COUNTS)
    def test_read_write_shard_tensor(self, thread_count) -> None:
        paths = [tempfile.mkdtemp()]
        dist.broadcast_object_list(paths)

        path = paths[0]

        # pyre-fixme [28]: Unexpected keyword argument `dim` to call `dist._sharding_spec.api.ChunkShardingSpec.__init__`.
        spec = ChunkShardingSpec(
            dim=0,
            placements=[
                "rank:0",
                "rank:1",
            ],
        )

        model_to_save = MyShardedModel1(spec, init_rrefs=False)

        # Test save
        model_to_save._register_state_dict_hook(state_dict_hook)
        state_dict_to_save = model_to_save.state_dict()

        fs_writer = FileSystemWriter(path=path, thread_count=thread_count)
        save_state_dict(state_dict=state_dict_to_save, storage_writer=fs_writer)

        dist.barrier()

        # Create a new model
        model_to_load = MyShardedModel1(spec, init_rrefs=False)
        # This is not the correct hook for loading the state dict
        # model_to_load._register_load_state_dict_pre_hook(pre_load_state_dict_hook, True)
        model_to_load._register_state_dict_hook(state_dict_hook)
        state_dict_to_load_to = model_to_load.state_dict()

        dist.barrier()

        with self.assertRaises(AssertionError):
            assert_state_dict_equal(self, state_dict_to_load_to, state_dict_to_save)

        # Test load.
        fs_reader = FileSystemReader(path=path)
        load_state_dict(state_dict=state_dict_to_load_to, storage_reader=fs_reader)

        assert_state_dict_equal(self, state_dict_to_load_to, state_dict_to_save)
        dist.barrier()


class TestDistributedStateDictSaveLoadNoCollectives(MultiProcContinuousTest):
    hw_classification = HardwareClassification.CPU

    world_size = 2

    @classmethod
    def backend_str(cls, device) -> str:
        return "gloo"

    @skipUnless(os.name == "posix", "requires POSIX checkpoint publication")
    def test_interrupted_overwrite_without_collectives(self) -> None:
        """With use_collectives=False each rank commits its own metadata and
        cleans up only its own shards. A failed overwrite on one rank must not
        disturb another rank's already-committed checkpoint or in-flight shards.
        """
        paths = [tempfile.mkdtemp()]
        dist.broadcast_object_list(paths)
        path = Path(paths[0])
        rank = dist.get_rank()

        first_value = rank + 1
        save(
            {"weight": torch.tensor([first_value])},
            checkpoint_id=path,
            use_collectives=False,
        )
        dist.barrier()

        own_shards_before = {f.name for f in path.glob(f"__{rank}_*.distcp")}
        self.assertTrue(own_shards_before)

        second_value = rank + 10
        if rank == 1:
            # Only rank 1's overwrite fails; rank 0's must still succeed normally.
            # use_collectives=False calls finish() directly, outside _DistWrapper,
            # so the failure surfaces as the raw OSError, not a wrapped
            # CheckpointException.
            with mock.patch("os.replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    save(
                        {"weight": torch.tensor([second_value])},
                        checkpoint_id=path,
                        use_collectives=False,
                    )
            # Match the barrier inside the other rank's successful save.
            dist.barrier()
        else:
            save(
                {"weight": torch.tensor([second_value])},
                checkpoint_id=path,
                use_collectives=False,
            )
        dist.barrier()

        restored = {"weight": torch.zeros(1, dtype=torch.int64)}
        load(restored, checkpoint_id=path)
        if rank == 0:
            self.assertEqual(restored["weight"].item(), second_value)
        else:
            # Rank 1's overwrite failed: its previously committed checkpoint from
            # the first save must still be loadable, untorn, with its original
            # shard files untouched.
            self.assertEqual(restored["weight"].item(), first_value)
            own_shards_after = {f.name for f in path.glob(f"__{rank}_*.distcp")}
            self.assertTrue(own_shards_before.issubset(own_shards_after))
            self.assertTrue(own_shards_after - own_shards_before)
        dist.barrier()

        save(
            {"weight": torch.tensor([second_value])},
            checkpoint_id=path,
            use_collectives=False,
        )
        metadata = FileSystemReader(path).read_metadata(rank=rank)
        live_files = {item.relative_path for item in metadata.storage_data.values()}
        self.assertEqual({f.name for f in path.glob(f"__{rank}_*.distcp")}, live_files)
        load(restored, checkpoint_id=path)
        self.assertEqual(restored["weight"], torch.tensor([second_value]))
        dist.barrier()


class TestDistributedReshardOnLoad(MultiProcContinuousTest):
    hw_classification = HardwareClassification.CPU

    world_size = 2

    @classmethod
    def backend_str(cls, device) -> str:
        return "gloo"

    def get_file_path(self) -> str:
        paths = [tempfile.mkdtemp()] if dist.get_rank() == 0 else [None]
        dist.broadcast_object_list(paths)
        return paths[0]

    def load_tensor(self, tensor: ShardedTensor) -> torch.Tensor:
        res = torch.zeros(tensor.shape, device="cpu") if dist.get_rank() == 0 else None
        tensor.gather(out=res)
        return res

    @parametrize("thread_count", _THREAD_COUNTS)
    def test_load_with_different_shard_plan(self, thread_count) -> None:
        path = self.get_file_path()

        # We hardcode the assumption of how many shards are around
        self.assertEqual(self.world_size, dist.get_world_size())

        specs = [
            # pyre-fixme [28]: Unexpected keyword argument `dim` to call `dist._sharding_spec.api.ChunkShardingSpec.__init__`.
            ChunkShardingSpec(
                dim=0,
                placements=[
                    "rank:0",
                    "rank:1",
                ],
            ),
            # pyre-fixme [28]: Unexpected keyword argument `dim` to call `dist._sharding_spec.api.ChunkShardingSpec.__init__`.
            ChunkShardingSpec(
                dim=0,
                placements=[
                    "rank:0",
                    "rank:1",
                    "rank:1",
                    "rank:0",
                ],
            ),
            # This requires the tensors to be [10, 20]
            EnumerableShardingSpec(
                shards=[
                    ShardMetadata(
                        shard_offsets=[0, 0],
                        shard_sizes=[2, 20],
                        placement="rank:0",
                    ),
                    ShardMetadata(
                        shard_offsets=[2, 0],
                        shard_sizes=[1, 20],
                        placement="rank:1",
                    ),
                    ShardMetadata(
                        shard_offsets=[3, 0],
                        shard_sizes=[3, 20],
                        placement="rank:0",
                    ),
                    ShardMetadata(
                        shard_offsets=[6, 0],
                        shard_sizes=[3, 20],
                        placement="rank:1",
                    ),
                    ShardMetadata(
                        shard_offsets=[9, 0],
                        shard_sizes=[1, 20],
                        placement="rank:0",
                    ),
                ]
            ),
            # This requires the tensors to be [10, 20]
            EnumerableShardingSpec(
                shards=[
                    ShardMetadata(
                        shard_offsets=[0, 0],
                        shard_sizes=[8, 20],
                        placement="rank:1",
                    ),
                    ShardMetadata(
                        shard_offsets=[8, 0],
                        shard_sizes=[2, 20],
                        placement="rank:0",
                    ),
                ]
            ),
        ]

        for s0 in specs:
            for s1 in specs:
                if s0 == s1:
                    continue

                dist.barrier()

                model_to_save = MyShardedModel3(s0)
                model_to_save._register_state_dict_hook(state_dict_hook)
                state_dict_to_save = model_to_save.state_dict()

                fs_writer = FileSystemWriter(path=path, thread_count=thread_count)
                save_state_dict(state_dict=state_dict_to_save, storage_writer=fs_writer)

                dist.barrier()

                model_to_load = MyShardedModel3(s1)
                model_to_load._register_state_dict_hook(state_dict_hook)
                state_dict_to_load_to = model_to_load.state_dict()
                dist.barrier()

                fs_reader = FileSystemReader(path=path)
                load_state_dict(
                    state_dict=state_dict_to_load_to, storage_reader=fs_reader
                )

                dist.barrier()
                store_tensor = self.load_tensor(model_to_save.sharded_tensor)
                dist.barrier()
                load_tensor = self.load_tensor(model_to_load.sharded_tensor)

                if dist.get_rank() == 0:
                    self.assertTrue(
                        torch.allclose(store_tensor, load_tensor),
                        msg=lambda msg: f"{msg}\n{s0} vs {s1}",
                    )

    @parametrize("thread_count", _THREAD_COUNTS)
    def test_load_rowwise_to_colwise(self, thread_count) -> None:
        path = self.get_file_path()
        self.assertEqual(self.world_size, dist.get_world_size())

        # pyre-fixme [28]: Unexpected keyword argument `dim` to call `dist._sharding_spec.api.ChunkShardingSpec.__init__`.
        src_spec = ChunkShardingSpec(
            dim=0,
            placements=[
                "rank:0",
                "rank:1",
            ],
        )

        # pyre-fixme [28]: Unexpected keyword argument `dim` to call `dist._sharding_spec.api.ChunkShardingSpec.__init__`.
        dst_spec = ChunkShardingSpec(
            dim=1,
            placements=[
                "rank:0",
                "rank:1",
            ],
        )

        device = f"cpu:{dist.get_rank()}"
        model_to_save = MyShardedModel3(src_spec).to(device)
        model_to_save._register_state_dict_hook(state_dict_hook)
        state_dict_to_save = model_to_save.state_dict()

        fs_writer = FileSystemWriter(path=path, thread_count=thread_count)
        save_state_dict(state_dict=state_dict_to_save, storage_writer=fs_writer)

        model_to_load = MyShardedModel3(dst_spec).to(device)
        model_to_load._register_state_dict_hook(state_dict_hook)
        state_dict_to_load_to = model_to_load.state_dict()

        fs_reader = FileSystemReader(path=path)

        load_state_dict(state_dict=state_dict_to_load_to, storage_reader=fs_reader)

        # We can't use torch.allclose since each ST has a different sharding spec
        store_tensor = self.load_tensor(model_to_save.sharded_tensor)
        load_tensor = self.load_tensor(model_to_load.sharded_tensor)

        if dist.get_rank() == 0:
            self.assertTrue(torch.allclose(store_tensor, load_tensor))

    @parametrize("thread_count", _THREAD_COUNTS)
    def test_save_load_bytes(self, thread_count) -> None:
        path = self.get_file_path()

        state_dict_to_save = {"bytes0": [1], "bytes1": "string"}

        fs_writer = FileSystemWriter(path=path, thread_count=thread_count)
        save_state_dict(state_dict=state_dict_to_save, storage_writer=fs_writer)

        state_dict_to_load = {"bytes0": [2], "bytes1": "other"}

        fs_reader = FileSystemReader(path=path)
        load_state_dict(state_dict=state_dict_to_load, storage_reader=fs_reader)

        self.assertEqual([1], state_dict_to_load["bytes0"])
        self.assertEqual("string", state_dict_to_load["bytes1"])

    @parametrize("thread_count", _THREAD_COUNTS)
    def test_switch_between_sharded_tensor_to_tensor(self, thread_count) -> None:
        path = self.get_file_path()
        tensor_size = 32

        specs = [
            ChunkShardingSpec(
                dim=0,
                placements=[
                    "rank:0",
                    "rank:1",
                ],
            ),
            ChunkShardingSpec(
                dim=0,
                placements=[
                    "rank:0",
                    "rank:1",
                    "rank:1",
                    "rank:0",
                ],
            ),
            EnumerableShardingSpec(
                shards=[
                    ShardMetadata(
                        shard_offsets=[0],
                        shard_sizes=[8],
                        placement="rank:1",
                    ),
                    ShardMetadata(
                        shard_offsets=[8],
                        shard_sizes=[tensor_size - 8],
                        placement="rank:0",
                    ),
                ]
            ),
            EnumerableShardingSpec(
                shards=[
                    ShardMetadata(
                        shard_offsets=[0],
                        shard_sizes=[10],
                        placement="rank:0",
                    ),
                    ShardMetadata(
                        shard_offsets=[10],
                        shard_sizes=[tensor_size - 10],
                        placement="rank:1",
                    ),
                ]
            ),
        ]

        for save_spec in specs:
            for load_spec in specs:
                save_dict = {
                    "sharded": sharded_tensor.rand(save_spec, tensor_size),
                    "replicated": torch.rand(tensor_size, device="cpu"),
                }
                dist.broadcast(save_dict["replicated"], src=0)

                fs_writer = FileSystemWriter(path=path, thread_count=thread_count)
                save_state_dict(state_dict=save_dict, storage_writer=fs_writer)

                # Freaky Friday the tensors
                load_dict = {
                    "sharded": torch.zeros(tensor_size, device="cpu"),
                    "replicated": sharded_tensor.zeros(load_spec, tensor_size),
                }

                fs_reader = FileSystemReader(path=path)
                load_state_dict(state_dict=load_dict, storage_reader=fs_reader)

                save_dict_sharded = self.load_tensor(save_dict["sharded"])
                load_dict_replicated = self.load_tensor(load_dict["replicated"])

                if dist.get_rank() == 0:
                    self.assertTrue(
                        torch.allclose(save_dict_sharded, load_dict["sharded"]),
                        lambda msg: f"{msg}\nsave-spec {save_spec} load-spec {load_spec}",
                    )

                    self.assertTrue(
                        torch.allclose(save_dict["replicated"], load_dict_replicated),
                        lambda msg: f"{msg}\nsave-spec {save_spec} load-spec {load_spec}",
                    )


class _FailingFileSystem(FileSystem):
    """A FileSystem that raises OSError on write streams."""

    @contextmanager
    def create_stream(
        self, path: str | os.PathLike, mode: str
    ) -> Generator[io.IOBase, None, None]:
        if "w" in mode:
            raise OSError("Injected write failure")
        with super().create_stream(path, mode) as stream:
            yield stream


class TestFileSystemWriterErrorPropagation(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("thread_count", _THREAD_COUNTS)
    def test_write_data_propagates_thread_errors(self, thread_count) -> None:
        """Regression test for gh-191391: writer thread exceptions must propagate
        through the returned future, not be silently swallowed. thread_count=1
        exercises the calling-thread path; thread_count=2 also exercises a spawned
        writer thread."""
        with tempfile.TemporaryDirectory() as path:
            state_dict = {"weight": torch.randn(10, 10)}
            fs_writer = FileSystemWriter(path=path, thread_count=thread_count)
            fs_writer.fs = _FailingFileSystem()
            with self.assertRaises(CheckpointException) as cm:
                save_state_dict(
                    state_dict=state_dict,
                    storage_writer=fs_writer,
                    no_dist=True,
                )
            rank_0_exc = cm.exception.failures[0][0]
            self.assertIsInstance(rank_0_exc, OSError)
            self.assertIn("Injected write failure", str(rank_0_exc))
            # finish() must not run on a failed write, so no metadata is published
            # for the partial checkpoint.
            self.assertFalse(os.path.exists(os.path.join(path, ".metadata")))


instantiate_parametrized_tests(TestFileSystemWriterErrorPropagation)
instantiate_parametrized_tests(TestDistributedStateDictSaveLoad)
instantiate_parametrized_tests(TestDistributedStateDictSaveLoadRot13)
instantiate_parametrized_tests(TestDistributedStateDictSaveLoadWithSharedTensor)
instantiate_parametrized_tests(TestDistributedStateDictSaveLoadZStandard)
instantiate_parametrized_tests(TestDistributedReshardOnLoad)

if __name__ == "__main__":
    run_tests()
