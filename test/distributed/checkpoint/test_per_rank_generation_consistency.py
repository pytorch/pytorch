# Owner(s): ["oncall: distributed"]

"""Tests for cross-rank generation_id consistency in per-rank DCP checkpoints.

Covers PyTorch issue #209829: when saving with ``use_collectives=False`` and
overwriting an existing checkpoint directory, a crash after some ranks commit
their ``__{rank}.metadata`` and before others do must be detected on load
instead of silently loading a mix of two checkpoint generations.
"""

import datetime
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.checkpoint import (
    DefaultSavePlanner,
    FileSystemReader,
    FileSystemWriter,
    async_save,
    load,
    save,
)
from torch.testing._internal.common_utils import run_tests, TestCase


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_gloo(rank: int, world_size: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )


def _worker_interrupted_overwrite_rejected(
    rank: int, world_size: int, port: int, ckpt_dir: str, gen1: str | None, gen2: str
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        # Generation 1: both ranks commit cleanly.
        save(
            {"weight": torch.full((4,), 10 + rank, dtype=torch.int64)},
            checkpoint_id=ckpt_dir,
            use_collectives=False,
            generation_id=gen1,
        )
        dist.barrier()

        # Generation 2: rank 0 commits; rank 1 fails before committing its
        # metadata (simulating a crash mid-overwrite).
        if rank == 0:
            save(
                {"weight": torch.full((4,), 20 + rank, dtype=torch.int64)},
                checkpoint_id=ckpt_dir,
                use_collectives=False,
                generation_id=gen2,
            )
        else:
            writer = FileSystemWriter(ckpt_dir)
            with mock.patch.object(
                writer, "finish", side_effect=OSError("simulated crash before commit")
            ):
                try:
                    save(
                        {"weight": torch.full((4,), 20 + rank, dtype=torch.int64)},
                        storage_writer=writer,
                        use_collectives=False,
                        generation_id=gen2,
                    )
                except OSError:
                    pass
            # Match rank 0's trailing barrier inside save(use_collectives=False).
            dist.barrier()
        dist.barrier()

        # Loading without specifying generation_id must still detect the
        # cross-rank generation mismatch and refuse before mutating state_dict.
        sentinel = torch.full((4,), -1, dtype=torch.int64)
        restored = {"weight": sentinel.clone()}
        try:
            load(restored, checkpoint_id=ckpt_dir)
        except RuntimeError as exc:
            if "Inconsistent checkpoint generation_id across ranks" not in str(exc):
                raise AssertionError(f"Unexpected error message: {exc}") from exc
        else:
            raise AssertionError(
                f"Rank {rank} silently loaded a mixed-generation checkpoint: "
                f"{restored['weight'].tolist()}"
            )

        # state_dict tensors must remain untouched when load is rejected.
        if not torch.equal(restored["weight"], sentinel):
            raise AssertionError(
                f"Rank {rank} mutated state_dict despite generation mismatch"
            )
    finally:
        dist.destroy_process_group()


def _worker_matching_overwrite_and_plan_cache(
    rank: int, world_size: int, port: int, ckpt_dir: str
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        planner = DefaultSavePlanner(enable_plan_caching=True)
        md1 = save(
            {"weight": torch.full((4,), 10 + rank, dtype=torch.int64)},
            checkpoint_id=ckpt_dir,
            planner=planner,
            use_collectives=False,
            generation_id=1,
        )
        if md1.generation_id != "1":
            raise AssertionError(f"Expected generation_id '1', got {md1.generation_id}")
        dist.barrier()

        md2 = save(
            {"weight": torch.full((4,), 20 + rank, dtype=torch.int64)},
            checkpoint_id=ckpt_dir,
            planner=planner,
            use_collectives=False,
            generation_id=2,
        )
        if md2.generation_id != "2":
            raise AssertionError(f"Expected generation_id '2', got {md2.generation_id}")
        dist.barrier()

        # Verify on-disk metadata reflects the updated generation_id even with
        # plan caching enabled.
        disk_md = FileSystemReader(ckpt_dir).read_metadata(rank=rank)
        if disk_md.generation_id != "2":
            raise AssertionError(
                f"Expected on-disk generation_id '2', got {disk_md.generation_id}"
            )

        expected = torch.full((4,), 20 + rank, dtype=torch.int64)
        # Load with implicit cross-rank check succeeds.
        restored = {"weight": torch.zeros(4, dtype=torch.int64)}
        load(restored, checkpoint_id=ckpt_dir)
        if not torch.equal(restored["weight"], expected):
            raise AssertionError(
                f"Unexpected restored tensor: {restored['weight'].tolist()}"
            )

        # Load with matching explicit generation_id succeeds.
        restored2 = {"weight": torch.zeros(4, dtype=torch.int64)}
        load(restored2, checkpoint_id=ckpt_dir, generation_id=2)
        if not torch.equal(restored2["weight"], expected):
            raise AssertionError(
                f"Unexpected restored2 tensor: {restored2['weight'].tolist()}"
            )

        # Load expecting a newer generation_id fails cleanly before mutation.
        sentinel = torch.full((4,), -7, dtype=torch.int64)
        restored3 = {"weight": sentinel.clone()}
        try:
            load(restored3, checkpoint_id=ckpt_dir, generation_id=3)
        except RuntimeError as exc:
            if "Checkpoint generation_id mismatch" not in str(exc):
                raise AssertionError(f"Unexpected error message: {exc}") from exc
        else:
            raise AssertionError("Expected mismatch when requesting generation_id=3")
        if not torch.equal(restored3["weight"], sentinel):
            raise AssertionError(
                "state_dict mutated despite expected generation mismatch"
            )
    finally:
        dist.destroy_process_group()


def _worker_legacy_no_generation_id_bc(
    rank: int, world_size: int, port: int, ckpt_dir: str
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        save(
            {"weight": torch.full((4,), 30 + rank, dtype=torch.int64)},
            checkpoint_id=ckpt_dir,
            use_collectives=False,
        )
        dist.barrier()

        restored = {"weight": torch.zeros(4, dtype=torch.int64)}
        load(restored, checkpoint_id=ckpt_dir)
        expected = torch.full((4,), 30 + rank, dtype=torch.int64)
        if not torch.equal(restored["weight"], expected):
            raise AssertionError(
                f"Legacy untagged load mismatch: {restored['weight'].tolist()}"
            )
    finally:
        dist.destroy_process_group()


def _worker_async_save_generation_id(
    rank: int, world_size: int, port: int, ckpt_dir: str
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        fut = async_save(
            {"weight": torch.full((4,), 50 + rank, dtype=torch.int64)},
            checkpoint_id=ckpt_dir,
            use_collectives=False,
            generation_id="async-step-5",
        )
        md = fut.result()
        if md.generation_id != "async-step-5":
            raise AssertionError(
                f"Expected async generation_id 'async-step-5', got {md.generation_id}"
            )
        dist.barrier()

        restored = {"weight": torch.zeros(4, dtype=torch.int64)}
        load(restored, checkpoint_id=ckpt_dir, generation_id="async-step-5")
        expected = torch.full((4,), 50 + rank, dtype=torch.int64)
        if not torch.equal(restored["weight"], expected):
            raise AssertionError(f"Async load mismatch: {restored['weight'].tolist()}")
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(
    dist.is_available() and dist.is_gloo_available(),
    "Requires gloo distributed backend",
)
class TestPerRankGenerationConsistency(TestCase):
    def _spawn_2rank(self, fn, *args) -> None:
        port = _find_free_port()
        mp.spawn(fn, args=(2, port, *args), nprocs=2, join=True)

    def test_interrupted_per_rank_overwrite_detected_on_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._spawn_2rank(
                _worker_interrupted_overwrite_rejected, tmp, "step-1", "step-2"
            )

    def test_mixed_legacy_and_tagged_overwrite_detected_on_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._spawn_2rank(
                _worker_interrupted_overwrite_rejected, tmp, None, "step-2"
            )

    def test_matching_overwrite_plan_caching_and_expected_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._spawn_2rank(_worker_matching_overwrite_and_plan_cache, tmp)

    def test_legacy_untagged_per_rank_checkpoint_remains_loadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._spawn_2rank(_worker_legacy_no_generation_id_bc, tmp)

    def test_async_save_propagates_generation_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._spawn_2rank(_worker_async_save_generation_id, tmp)

    def test_single_process_generation_id_validation_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaises(ValueError):
                save(
                    {"w": torch.ones(2)},
                    checkpoint_id=path,
                    no_dist=True,
                    generation_id="",
                )
            with self.assertRaises(ValueError):
                save(
                    {"w": torch.ones(2)},
                    checkpoint_id=path,
                    no_dist=True,
                    generation_id=True,
                )

            md = save(
                {"w": torch.tensor([1, 2])},
                checkpoint_id=path,
                no_dist=True,
                generation_id=42,
            )
            self.assertEqual(md.generation_id, "42")

            out = {"w": torch.zeros(2, dtype=torch.int64)}
            with self.assertRaisesRegex(
                RuntimeError, "Checkpoint generation_id mismatch"
            ):
                load(out, checkpoint_id=path, no_dist=True, generation_id=43)
            self.assertEqual(out["w"].tolist(), [0, 0])

            load(out, checkpoint_id=path, no_dist=True, generation_id="42")
            self.assertEqual(out["w"].tolist(), [1, 2])


if __name__ == "__main__":
    run_tests()
