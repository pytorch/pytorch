# Owner(s): ["oncall: distributed"]
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""CPU regression tests for c10d Gloo native reduce-scatter (#205855)."""

import os
import tempfile
import unittest
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=30),
    )
    try:
        for dtype in (torch.float32, torch.float64):
            for op in (
                dist.ReduceOp.SUM,
                dist.ReduceOp.AVG,
                dist.ReduceOp.PRODUCT,
                dist.ReduceOp.MIN,
                dist.ReduceOp.MAX,
            ):
                # Vary both destination and element to detect wrong offsets and strides.
                data = (
                    torch.arange(world * 15, dtype=dtype).reshape(world * 3, 5)
                    + rank
                    + 1
                )
                original = data.clone()
                expected = data.clone()
                dist.all_reduce(expected, op=op)
                expected = expected.chunk(world)[rank]
                output = torch.empty_like(expected)
                dist.reduce_scatter_single(output, data, op=op, async_op=True).wait()
                torch.testing.assert_close(output, expected)
                torch.testing.assert_close(data, original)

                strided_input = data.t().contiguous().t()
                strided_output = torch.empty((5, 3), dtype=dtype).t()
                dist.reduce_scatter_single(strided_output, strided_input, op=op)
                torch.testing.assert_close(strided_output, expected)

                chunks = list(strided_input.chunk(world))
                list_output = torch.empty_like(expected)
                dist.reduce_scatter(list_output, chunks, op=op, async_op=True).wait()
                torch.testing.assert_close(list_output, expected)
                torch.testing.assert_close(strided_input, original)

        if world == 4:
            # Exercise multi-packet transfers and an independent all-to-all in
            # flight. Both operations use Gloo alltoall slots on the same group.
            inputs = [
                torch.arange(world * 262144, dtype=torch.float32) + rank,
                torch.arange(world * 17, dtype=torch.float64) - rank,
            ]
            outputs = [torch.empty_like(x.chunk(world)[rank]) for x in inputs]
            work = dist.group.WORLD.reduce_scatter_single_coalesced(outputs, inputs)
            send = torch.arange(world) + rank * world
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send, async_op=True).wait()
            work.wait()
            torch.testing.assert_close(recv, torch.arange(world) * world + rank)
            for x, y in zip(inputs, outputs, strict=True):
                expected = x.clone()
                dist.all_reduce(expected)
                torch.testing.assert_close(y, expected.chunk(world)[rank])

        # Scalar list elements and empty tensors are valid on the fallback.
        scalar = torch.empty(())
        dist.reduce_scatter(
            scalar, [torch.tensor(float(rank + i)) for i in range(world)]
        )
        torch.testing.assert_close(
            scalar, torch.tensor(float(sum(range(world)) + rank * world))
        )
        dist.reduce_scatter_single(torch.empty(0), torch.empty(0))

        # Integer bitwise ops must continue through the existing fallback.
        bits = torch.full((world * 6,), rank + 1, dtype=torch.int32)
        bits_output = torch.empty(6, dtype=torch.int32)
        dist.reduce_scatter_tensor(bits_output, bits, op=dist.ReduceOp.BOR)
        expected_bits = 0
        for value in range(1, world + 1):
            expected_bits |= value
        torch.testing.assert_close(
            bits_output, torch.full_like(bits_output, expected_bits)
        )

        # Drop input references and wait in reverse submission order.
        pending = []
        for i in range(8):
            result = torch.empty(7)
            work = dist.reduce_scatter_single(
                result,
                torch.arange(world * 7, dtype=torch.float32) + rank + i,
                async_op=True,
            )
            pending.append((work, result))
        for i in reversed(range(len(pending))):
            work, result = pending[i]
            work.wait()
            expected = (
                torch.arange(7, dtype=torch.float32) + rank * 7 + i
            ) * world + sum(range(world))
            torch.testing.assert_close(result, expected)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo required")
class TestGlooNativeReduceScatter(unittest.TestCase):
    def _run_world(self, world):
        with tempfile.TemporaryDirectory(prefix="gloo-rs-") as directory:
            mp.spawn(
                _worker,
                args=(world, os.path.join(directory, "rendezvous")),
                nprocs=world,
                join=True,
            )

    def test_world_sizes(self):
        for world in (1, 2, 3, 4, 5, 7, 8):
            with self.subTest(world=world):
                self._run_world(world)


if __name__ == "__main__":
    unittest.main()
