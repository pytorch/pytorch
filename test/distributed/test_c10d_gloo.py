# Owner(s): ["oncall: distributed"]

import copy
import io
import logging
import math
import operator
import os
import random
import sys
import tempfile
import unittest
from datetime import timedelta
from functools import reduce
from itertools import groupby
from types import SimpleNamespace

import torch
import torch.distributed as c10d


if not c10d.is_available() or not c10d.is_gloo_available():
    print("c10d GLOO not available, skipping tests", file=sys.stderr)
    sys.exit(0)

import test_c10d_common
from test_c10d_common import (
    FFTModel,
    gpus_for_rank,
    LOOPBACK,
    ModuleForDdpCommHook,
    SparseGradientModule,
    Task,
)

import torch.distributed as dist
import torch.nn.functional as F
import torch.testing._internal.common_utils as common
from torch import nn
from torch._C._distributed_c10d import WorkResult
from torch.distributed._shard.sharded_tensor import (
    init_from_local_shards,
    Shard,
    ShardedTensor,
    ShardMetadata,
)
from torch.nn.parallel import DistributedDataParallel
from torch.testing._internal.common_distributed import (
    create_device,
    MultiProcContinuousTest,
    MultiProcessTestCase,
    requires_gloo,
    simple_sparse_reduce_tests,
    skip_if_lt_x_gpu,
    skip_if_win32,
    verify_ddp_error_logged,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_MACOS,
    parametrize,
    retry_on_connect_failures,
    run_tests,
    skip_but_pass_in_sandcastle,
    skipIfRocm,
    TestCase,
)


def simple_reduce_tests(rank, world_size):
    tests = [
        (
            c10d.ReduceOp.SUM,
            torch.tensor([rank + 1.0]),
            torch.tensor([float(world_size * (world_size + 1) / 2)]),
        ),
        (
            c10d.ReduceOp.PRODUCT,
            torch.tensor([rank + 1.0]),
            torch.tensor([float(math.factorial(world_size))]),
        ),
        (
            c10d.ReduceOp.MIN,
            torch.tensor([rank + 1.0]),
            torch.tensor([1.0]),
        ),
        (
            c10d.ReduceOp.MAX,
            torch.tensor([rank + 1.0]),
            torch.tensor([float(world_size)]),
        ),
        (
            c10d.ReduceOp.AVG,
            torch.tensor([rank + 1.0]),
            torch.tensor([float((world_size + 1) / 2)]),
        ),
    ]

    # Generate tests for BAND.
    # The bit that is set changes in every iteration to check
    # that the output changes accordingly.
    for i in range(4):
        vin = rank | (1 << i)
        vout = 1 << i
        tests.append(
            (
                c10d.ReduceOp.BAND,
                torch.tensor([vin], dtype=torch.int32),
                torch.tensor([vout], dtype=torch.int32),
            ),
        )

    # Generate tests for BOR.
    # These emulate a larger world size per iteration by having every
    # rank contribute multiple values that are pre-OR'ed.
    for i in range(1, 5):
        vin = reduce(operator.or_, [rank * i + j for j in range(i)])
        vout = reduce(operator.or_, range(world_size * i))
        tests.append(
            (
                c10d.ReduceOp.BOR,
                torch.tensor([vin], dtype=torch.int32),
                torch.tensor([vout], dtype=torch.int32),
            ),
        )

    # Generate tests for XOR.
    # These emulate a larger world size per iteration by having every
    # rank contribute multiple values that are pre-XOR'ed.
    for i in range(1, 5):
        vin = reduce(operator.xor, [rank * i + j for j in range(i)])
        vout = reduce(operator.xor, range(world_size * i))
        tests.append(
            (
                c10d.ReduceOp.BXOR,
                torch.tensor([vin], dtype=torch.int32),
                torch.tensor([vout], dtype=torch.int32),
            ),
        )

    # Extend tests for cfloat dtype
    tests.extend(
        (
            (
                c10d.ReduceOp.SUM,
                torch.tensor([complex(rank + 1.0, rank + 1.0)], dtype=torch.cfloat),
                torch.tensor(
                    [
                        complex(
                            world_size * (world_size + 1) / 2,
                            world_size * (world_size + 1) / 2,
                        )
                    ],
                    dtype=torch.cfloat,
                ),
            ),
            (
                c10d.ReduceOp.AVG,
                torch.tensor([complex(rank + 1.0, rank + 1.0)], dtype=torch.cfloat),
                torch.tensor(
                    [complex(float((world_size + 1) / 2), float((world_size + 1) / 2))],
                    dtype=torch.cfloat,
                ),
            ),
        )
    )
    return tests


def simple_coalesced_reduce_tests(rank, world_size):
    return [
        (
            c10d.ReduceOp.SUM,
            [torch.tensor([rank + 1.0]), torch.tensor([(rank + 1.0) ** 2])],
            [
                torch.tensor([float(world_size * (world_size + 1) / 2)]),
                torch.tensor(
                    [float(world_size * (world_size + 1) * (2 * world_size + 1) / 6)]
                ),
            ],
        ),
        (
            c10d.ReduceOp.PRODUCT,
            [torch.tensor([rank + 1.0]), torch.tensor([rank + 2.0])],
            [
                torch.tensor([float(math.factorial(world_size))]),
                torch.tensor([float(math.factorial(world_size + 1))]),
            ],
        ),
        (
            c10d.ReduceOp.MIN,
            [torch.tensor([rank + x]) for x in [0.0, 1.0]],
            [torch.tensor([0.0]), torch.tensor([1.0])],
        ),
        (
            c10d.ReduceOp.MAX,
            [torch.tensor([rank + x]) for x in [1.0, 2.0]],
            [torch.tensor([float(world_size)]), torch.tensor([world_size + 1.0])],
        ),
    ]


def simple_multi_input_reduce_tests(rank, world_size):
    return [
        (
            c10d.ReduceOp.SUM,
            [torch.tensor([2 * rank + 0.0]), torch.tensor([2 * rank + 1.0])],
            torch.tensor([float(world_size * (2 * world_size - 1))]),
        ),
        (
            c10d.ReduceOp.PRODUCT,
            [torch.tensor([2 * rank + 1.0]), torch.tensor([2 * rank + 2.0])],
            torch.tensor([float(math.factorial(2 * world_size))]),
        ),
        (
            c10d.ReduceOp.MIN,
            [torch.tensor([2 * rank + 1.0]), torch.tensor([2 * rank + 2.0])],
            torch.tensor([1.0]),
        ),
        (
            c10d.ReduceOp.MAX,
            [torch.tensor([2 * rank + 1.0]), torch.tensor([2 * rank + 2.0])],
            torch.tensor([2.0 * world_size]),
        ),
    ]


class RendezvousTCPTest(TestCase):
    @retry_on_connect_failures
    def test_tcp_init(self):
        rendezvous_iterator = dist.rendezvous("tcp://127.0.0.1:0", rank=0, world_size=1)
        store, rank, world_size = next(rendezvous_iterator)
        self.assertEqual(rank, 0)
        self.assertEqual(world_size, 1)
        # port number should get assigned
        self.assertNotEqual(store.port, "0")


class RendezvousEnvTest(TestCase):
    @requires_gloo()
    @retry_on_connect_failures
    def test_logging_init(self):
        # retry_on_connect_failures re-runs this whole body on a RuntimeError,
        # so every mutation below has to be undone before the next attempt.
        try:
            os.environ["WORLD_SIZE"] = "1"
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(common.find_free_port())
            os.environ["RANK"] = "0"

            previous_handlers = logging.root.handlers

            c10d.init_process_group(backend="gloo", init_method="env://")

            current_handlers = logging.root.handlers
            self.assertEqual(len(previous_handlers), len(current_handlers))
            for current, previous in zip(current_handlers, previous_handlers):
                self.assertEqual(current, previous)

            c10d.destroy_process_group()
        finally:
            if c10d.is_initialized():
                c10d.destroy_process_group()
            for var in ("WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "RANK"):
                os.environ.pop(var, None)

    @requires_gloo()
    @retry_on_connect_failures
    def test_device_id_cpu(self):
        try:
            os.environ["WORLD_SIZE"] = "1"
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(common.find_free_port())
            os.environ["RANK"] = "0"

            c10d.init_process_group(
                backend="gloo", init_method="env://", device_id=torch.device("cpu:0")
            )

            self.assertTrue(c10d.is_initialized())

            c10d.destroy_process_group()

        finally:
            if c10d.is_initialized():
                c10d.destroy_process_group()
            for var in ("WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "RANK"):
                os.environ.pop(var, None)

    @requires_gloo()
    @retry_on_connect_failures
    def test_device_id_cpu_no_index(self):
        try:
            os.environ["WORLD_SIZE"] = "1"
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(common.find_free_port())
            os.environ["RANK"] = "0"

            with self.assertRaisesRegex(
                ValueError, "must be a device with a valid index"
            ):
                c10d.init_process_group(
                    backend="gloo", init_method="env://", device_id=torch.device("cpu")
                )

        finally:
            if c10d.is_initialized():
                c10d.destroy_process_group()
            for var in ("WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "RANK"):
                os.environ.pop(var, None)


class TimeoutTest(test_c10d_common.AbstractTimeoutTest, TestCase):
    @requires_gloo()
    @retry_on_connect_failures
    def test_default_store_timeout_gloo(self):
        self._test_default_store_timeout("gloo")


class ProcessGroupGlooTest(MultiProcessTestCase):
    lazy_init = False

    def _create_process_group_gloo(self, store, rank, world_size, opts):
        pg = c10d.ProcessGroupGloo(store, self.rank, self.world_size, opts)
        dist.barrier(group=pg)
        return pg

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def opts(self, threads=2, group_name="0"):
        opts = c10d.ProcessGroupGloo._Options()
        opts._timeout = 50.0
        opts._devices = [create_device(interface=LOOPBACK, lazy_init=self.lazy_init)]
        opts._threads = threads
        opts.group_name = group_name
        return opts

    @requires_gloo()
    def test_reduce_scatter_single_sparse_input_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="sparse-single-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        ws = self.world_size
        chunk_size = 3
        dense_input = (
            torch.arange(ws * chunk_size, dtype=torch.float32) + 10 * self.rank
        )
        if self.rank == 0:
            indices = torch.arange(ws * chunk_size).unsqueeze(0)
            input = torch.sparse_coo_tensor(
                indices,
                dense_input,
                (ws * chunk_size,),
                dtype=torch.float32,
            )
        else:
            input = dense_input
        output = torch.empty(chunk_size, dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "non-strided input or output layouts, including sparse"
        ):
            pg.reduce_scatter_single(output, input).wait()

    @requires_gloo()
    def test_reduce_scatter_single_coalesced_sparse_input_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="sparse-coalesced-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        ws = self.world_size
        chunk_size = 3
        dense_input = (
            torch.arange(ws * chunk_size, dtype=torch.float32) + 10 * self.rank
        )
        if self.rank == 0:
            indices = torch.arange(ws * chunk_size).unsqueeze(0)
            input = torch.sparse_coo_tensor(
                indices,
                dense_input,
                (ws * chunk_size,),
                dtype=torch.float32,
            )
        else:
            input = dense_input
        output = torch.empty(chunk_size, dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "non-strided input or output layouts, including sparse"
        ):
            pg.reduce_scatter_single_coalesced([output], [input]).wait()

    @requires_gloo()
    def test_reduce_scatter_list_sparse_input_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="sparse-list-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        ws = self.world_size
        chunk_size = 3
        dense_input = torch.arange(chunk_size, dtype=torch.float32) + 10 * self.rank
        if self.rank == 0:
            indices = torch.arange(chunk_size).unsqueeze(0)
            sparse_input = torch.sparse_coo_tensor(
                indices,
                dense_input,
                (chunk_size,),
                dtype=torch.float32,
            )
            inputs = [sparse_input] + [dense_input for _ in range(ws - 1)]
        else:
            inputs = [dense_input for _ in range(ws)]
        output = torch.empty(chunk_size, dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "non-strided input or output layouts, including sparse"
        ):
            pg.reduce_scatter([output], [inputs]).wait()

    @requires_gloo()
    def test_reduce_scatter_single_sparse_output_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="sparse-single-output-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        ws = self.world_size
        chunk_size = 3
        input = torch.arange(ws * chunk_size, dtype=torch.float32) + 10 * self.rank
        values = torch.arange(chunk_size, dtype=torch.float32)
        indices = torch.arange(chunk_size).unsqueeze(0)
        output = (
            torch.sparse_coo_tensor(
                indices,
                values,
                (chunk_size,),
                dtype=torch.float32,
            )
            if self.rank == 0
            else torch.empty(chunk_size, dtype=torch.float32)
        )

        with self.assertRaisesRegex(
            RuntimeError, "non-strided input or output layouts, including sparse"
        ):
            pg.reduce_scatter_single(output, input).wait()

    @requires_gloo()
    def test_reduce_scatter_single_coalesced_sparse_output_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="sparse-coalesced-output-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        ws = self.world_size
        chunk_size = 3
        input = torch.arange(ws * chunk_size, dtype=torch.float32) + 10 * self.rank
        values = torch.arange(chunk_size, dtype=torch.float32)
        indices = torch.arange(chunk_size).unsqueeze(0)
        output = (
            torch.sparse_coo_tensor(
                indices,
                values,
                (chunk_size,),
                dtype=torch.float32,
            )
            if self.rank == 0
            else torch.empty(chunk_size, dtype=torch.float32)
        )

        with self.assertRaisesRegex(
            RuntimeError, "non-strided input or output layouts, including sparse"
        ):
            pg.reduce_scatter_single_coalesced([output], [input]).wait()

    @requires_gloo()
    def test_reduce_scatter_list_sparse_output_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="sparse-list-output-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        ws = self.world_size
        chunk_size = 3
        inputs = [
            torch.arange(chunk_size, dtype=torch.float32) + 10 * self.rank
            for _ in range(ws)
        ]
        values = torch.arange(chunk_size, dtype=torch.float32)
        indices = torch.arange(chunk_size).unsqueeze(0)
        output = (
            torch.sparse_coo_tensor(
                indices,
                values,
                (chunk_size,),
                dtype=torch.float32,
            )
            if self.rank == 0
            else torch.empty(chunk_size, dtype=torch.float32)
        )

        with self.assertRaisesRegex(
            RuntimeError, "non-strided input or output layouts, including sparse"
        ):
            pg.reduce_scatter([output], [inputs]).wait()

    @requires_gloo()
    def test_reduce_scatter_single_scalar_output_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="scalar-single-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        input = torch.arange(self.world_size, dtype=torch.float32)
        output = torch.scalar_tensor(0.0, dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "requires dimension 0 on both input and output"
        ):
            pg.reduce_scatter_single(output, input).wait()

    @requires_gloo()
    def test_reduce_scatter_single_scalar_input_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="scalar-single-input-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        input = torch.scalar_tensor(0.0, dtype=torch.float32)
        output = torch.empty(self.world_size, dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "requires dimension 0 on both input and output"
        ):
            pg.reduce_scatter_single(output, input).wait()

    @requires_gloo()
    def test_reduce_scatter_single_coalesced_scalar_output_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="scalar-coalesced-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        input = torch.arange(self.world_size, dtype=torch.float32)
        output = torch.scalar_tensor(0.0, dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "requires dimension 0 on both input and output"
        ):
            pg.reduce_scatter_single_coalesced([output], [input]).wait()

    @requires_gloo()
    def test_reduce_scatter_single_coalesced_scalar_input_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = self.opts(group_name="scalar-coalesced-input-reject")
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        input = torch.scalar_tensor(0.0, dtype=torch.float32)
        output = torch.empty(self.world_size, dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "requires dimension 0 on both input and output"
        ):
            pg.reduce_scatter_single_coalesced([output], [input]).wait()

    @requires_gloo()
    def test_multi_device_constructor(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = c10d.ProcessGroupGloo._Options()
        opts._timeout = 5.0
        opts._devices = [
            create_device(interface=LOOPBACK, lazy_init=self.lazy_init),
            create_device(interface=LOOPBACK, lazy_init=self.lazy_init),
        ]
        pg = self._create_process_group_gloo(store, self.rank, self.world_size, opts)

        # Execute 2x the number of operations to ensure we use every device.
        for fut in [pg.allreduce(torch.ones(i + 1)).get_future() for i in range(4)]:
            fut.wait()

    @requires_gloo()
    def test_split_world_pg_created_after_another_gloo_pg(self):
        # Regression test: ProcessGroupGloo::groupRanks() used to derive the
        # identity rank mapping only for the first ProcessGroupGloo constructed
        # in the process, so a world-sized pg built after any other gloo pg
        # (e.g. a stateless pg, or one inherited across fork) fell through to
        # its empty global_ranks_in_group, and split() then indexed that empty
        # vector and segfaulted on a null data pointer.
        store = c10d.FileStore(self.file_name, self.world_size)
        # (1) construct an unrelated gloo pg first.
        self._create_process_group_gloo(
            c10d.PrefixStore("prior", store),
            self.rank,
            self.world_size,
            self.opts(group_name="prior"),
        )
        # (2) a world-sized pg: default options -> global_ranks_in_group empty.
        pg = self._create_process_group_gloo(
            c10d.PrefixStore("world", store),
            self.rank,
            self.world_size,
            self.opts(group_name="world"),
        )

        ranks = list(range(self.world_size))
        split = pg.split(
            c10d.PrefixStore("split", store), ranks, self.opts(group_name="split")
        )
        self.assertIsNotNone(split)
        self.assertEqual(split.options.global_ranks_in_group, ranks)

        tensor = torch.full((4,), float(self.rank + 1))
        split.allreduce([tensor]).wait()
        expected = float(sum(r + 1 for r in ranks))
        self.assertEqual(tensor, torch.full_like(tensor, expected))

    @requires_gloo()
    def test_empty_tensors(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        xs = [torch.FloatTensor([])]
        fut = pg.broadcast(xs).get_future()
        fut.wait()
        output = fut.value()
        self.assertEqual(0, output[0].numel())
        self.assertEqual(xs[0], output[0])

    @requires_gloo()
    def test_broadcast_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros([1], dtype=torch.float32)
        t2 = torch.zeros([1], dtype=torch.float64)
        t3 = torch.zeros([2], dtype=torch.float32)

        with self.assertRaisesRegex(RuntimeError, "invalid root rank"):
            opts = c10d.BroadcastOptions()
            opts.rootRank = -1
            opts.rootTensor = 0
            pg.broadcast([t1], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid root rank"):
            opts = c10d.BroadcastOptions()
            opts.rootRank = self.world_size
            opts.rootTensor = 0
            pg.broadcast([t1], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid root tensor"):
            opts = c10d.BroadcastOptions()
            opts.rootRank = self.rank
            opts.rootTensor = -1
            pg.broadcast([t1], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid root tensor"):
            opts = c10d.BroadcastOptions()
            opts.rootRank = self.rank
            opts.rootTensor = 1
            pg.broadcast([t1], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid root tensor"):
            opts = c10d.BroadcastOptions()
            opts.rootRank = self.rank
            opts.rootTensor = 0
            pg.broadcast([], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor type"):
            opts = c10d.BroadcastOptions()
            opts.rootRank = self.rank
            opts.rootTensor = 0
            pg.broadcast([t1, t2], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor size"):
            opts = c10d.BroadcastOptions()
            opts.rootRank = self.rank
            opts.rootTensor = 0
            pg.broadcast([t1, t3], opts)

    def _test_broadcast_basics(self, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        def broadcast(xs, rootRank, rootTensor):
            opts = c10d.BroadcastOptions()
            opts.rootRank = rootRank
            opts.rootTensor = rootTensor
            fut = pg.broadcast(xs, opts).get_future()
            fut.wait()
            return fut.value()

        # Every rank is root once
        for i in range(self.world_size):
            # Run with 1 input tensor
            x = fn(torch.tensor([self.rank]))
            output = broadcast([x], i, 0)
            self.assertEqual(torch.tensor([i]), output[0])

            # Run with 2 input tensors
            num = 2
            for j in range(num):
                xs = [
                    fn(torch.tensor([self.rank * num + 0.0])),
                    fn(torch.tensor([self.rank * num + 1.0])),
                ]

                output = broadcast(xs, i, j)
                self.assertEqual(
                    torch.tensor([i * num + j], dtype=torch.float32), output[0]
                )
                self.assertEqual(
                    torch.tensor([i * num + j], dtype=torch.float32), output[1]
                )

            # Run with 1 input tensor of cfloat dtype
            x = fn(torch.tensor([complex(self.rank, self.rank)], dtype=torch.cfloat))
            output = broadcast([x], i, 0)
            self.assertEqual(
                torch.tensor([complex(i, i)], dtype=torch.cfloat), output[0]
            )

        # Test overloaded convenience function
        x = torch.tensor([self.rank + 1.0])
        fut = pg.broadcast(x, root=0).get_future()
        fut.wait()
        result = fut.value()
        self.assertEqual(torch.tensor([1.0]), result[0])

    @requires_gloo()
    def test_broadcast_basics(self):
        self._test_broadcast_basics(lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_broadcast_basics_cuda(self):
        self._test_broadcast_basics(lambda t: t.clone().cuda())

    def _test_broadcast_stress(self, inputs):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts(threads=8)
        )
        work_handles = [
            pg.broadcast(inputs[i], root=(i % self.world_size))
            for i in range(len(inputs))
        ]
        for i, work_handle in enumerate(work_handles):
            work_handle.wait()
            self.assertEqual(
                torch.tensor([(i * self.world_size) + (i % self.world_size)]),
                inputs[i],
                msg=(lambda msg: f"{msg}\nMismatch in iteration {i:d}"),
            )

    @requires_gloo()
    def test_broadcast_stress(self):
        inputs = [torch.tensor([i * self.world_size + self.rank]) for i in range(1000)]
        self._test_broadcast_stress(inputs)

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    @skipIfRocm(
        msg="CLR execution-lock busy wait, see https://github.com/ROCm/rocm-systems/issues/11678"
    )
    def test_broadcast_stress_cuda(self):
        inputs = [
            torch.tensor([i * self.world_size + self.rank]).cuda() for i in range(1000)
        ]
        self._test_broadcast_stress(inputs)

    @requires_gloo()
    def test_allreduce_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros([1], dtype=torch.float32)
        t2 = torch.zeros([1], dtype=torch.float64)
        t3 = torch.zeros([2], dtype=torch.float32)

        with self.assertRaisesRegex(RuntimeError, "requires non-empty tensor list"):
            opts = c10d.AllreduceOptions()
            pg.allreduce([], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor type"):
            opts = c10d.AllreduceOptions()
            pg.allreduce([t1, t2], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor size"):
            opts = c10d.AllreduceOptions()
            pg.allreduce([t1, t3], opts)

    @requires_gloo()
    def test_allreduce_op_timeout(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )
        opts = c10d.AllreduceOptions()
        opts.timeout = timedelta(milliseconds=1)

        if self.rank == 0:
            t1 = torch.zeros([1], dtype=torch.float32)
            work = pg.allreduce([t1], opts)
            with self.assertRaisesRegex(RuntimeError, "Timed out waiting 1ms"):
                work.wait()
            # Regression for #147312: Work.exception() must hand back a typed
            # Python exception, not a raw std::exception_ptr.
            exc = work.exception()
            self.assertIsInstance(exc, RuntimeError)
            self.assertIn("Timed out", str(exc))
            self.assertEqual(
                WorkResult(work.get_future_result().wait()), WorkResult.COMM_ERROR
            )

    @requires_gloo()
    def test_allreduce_overall_timeout(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        pg.set_timeout(timedelta(milliseconds=1))

        if self.rank == 0:
            t1 = torch.zeros([1], dtype=torch.float32)
            with self.assertRaisesRegex(RuntimeError, "Timed out waiting 1ms"):
                pg.allreduce([t1]).wait()

    def _test_allreduce_basics(self, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        # Single input tests
        tests = simple_reduce_tests(self.rank, self.world_size)
        for op, input, expected in tests:
            with self.subTest(op=op):
                opts = c10d.AllreduceOptions()
                opts.reduceOp = op
                tensor = fn(input)
                fut = pg.allreduce([tensor], opts).get_future()
                fut.wait()
                result = fut.value()
                self.assertEqual(expected, result[0])

        # Multi input tests
        tests = simple_multi_input_reduce_tests(self.rank, self.world_size)
        for op, inputs, output in tests:
            with self.subTest(op=op, multi_input=True):
                opts = c10d.AllreduceOptions()
                opts.reduceOp = op
                tensors = [fn(input) for input in inputs]
                fut = pg.allreduce(tensors, opts).get_future()
                fut.wait()
                result = fut.value()
                for tensor in result:
                    self.assertEqual(output, tensor)

        # Test overloaded convenience function (defaults to using sum)
        x = fn(torch.tensor([self.rank + 1.0]))
        fut = pg.allreduce(x).get_future()
        fut.wait()
        result = fut.value()
        self.assertEqual(
            torch.tensor([float(self.world_size * (self.world_size + 1) / 2)]),
            result[0],
        )

        # Test fp16 numerical correctness for all-reduce SUM.
        torch.manual_seed(self.rank)
        # TODO: when create larger sizes of tensors, numerical instability will be observed.
        # We need to investigate the root cause and ensure it is fixed.
        tensor = (
            (torch.rand(200, 1, dtype=torch.float32) * 2 - 1) * 65504 / self.world_size
        )
        opts = c10d.AllreduceOptions()
        tensor = tensor.to(torch.float16)
        output = [[torch.zeros_like(tensor) for _ in range(self.world_size)]]
        # allgather all local tensors first and then sum up.
        fut = pg.allgather(output, [tensor]).get_future()
        fut.wait()
        ag_result = fut.value()
        total = torch.stack(ag_result, dim=0).sum(dim=0)

        # result from fp16 all-reduce.
        fut = pg.allreduce([tensor], opts).get_future()
        fut.wait()
        result_fp16 = fut.value()
        # float16 has only ~11 bits of mantissa, and is sensitive to accumulation
        # order and rounding errors so we use a larger tolerance.
        self.assertEqual(total, result_fp16[0], rtol=1e-2, atol=1e-3)

    @requires_gloo()
    def test_allreduce_basics(self):
        self._test_allreduce_basics(lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_allreduce_basics_cuda(self):
        self._test_allreduce_basics(lambda t: t.clone().cuda())

    def _test_allreduce_stress(self, inputs):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts(threads=8)
        )
        future_handles = [
            pg.allreduce(inputs[i]).get_future() for i in range(len(inputs))
        ]
        for i, future_handle in enumerate(future_handles):
            future_handle.wait()
            self.assertEqual(
                torch.tensor(
                    [
                        (i * self.world_size)
                        + (self.world_size * (self.world_size - 1) // 2)
                    ]
                ),
                future_handle.value()[0],
                msg=(lambda msg: f"{msg}\nMismatch in iteration {i:d}"),
            )

    @requires_gloo()
    def test_allreduce_stress(self):
        inputs = [torch.tensor([i + self.rank]) for i in range(1000)]
        self._test_allreduce_stress(inputs)

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    @skipIfRocm(
        msg="CLR execution-lock busy wait, see https://github.com/ROCm/rocm-systems/issues/11678"
    )
    def test_allreduce_stress_cuda(self):
        inputs = [torch.tensor([i + self.rank]).cuda() for i in range(1000)]
        self._test_allreduce_stress(inputs)

    @requires_gloo()
    def test_allreduce_coalesced_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros(1, dtype=torch.float32)
        t2 = torch.zeros(1, dtype=torch.float64)
        t3 = torch.sparse_coo_tensor([[0]], [1], size=(1,))

        with self.assertRaisesRegex(RuntimeError, "requires non-empty tensor list"):
            opts = c10d.AllreduceCoalescedOptions()
            pg.allreduce_coalesced([], opts)

        with self.assertRaisesRegex(
            RuntimeError, "tensors must all have the same type"
        ):
            opts = c10d.AllreduceCoalescedOptions()
            pg.allreduce_coalesced([t1, t2], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor layout at index"):
            opts = c10d.AllreduceCoalescedOptions()
            pg.allreduce_coalesced([t1, t3], opts)

        with self.assertRaisesRegex(RuntimeError, "unsupported layout"):
            opts = c10d.AllreduceCoalescedOptions()
            pg.allreduce_coalesced([t3, t3.clone()], opts)

    @skip_if_lt_x_gpu(1)
    @requires_gloo()
    def test_allreduce_coalesced_checks_cuda(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros(1, dtype=torch.float32)

        with self.assertRaisesRegex(RuntimeError, "unsupported device type"):
            opts = c10d.AllreduceCoalescedOptions()
            pg.allreduce_coalesced([t1.cuda(), t1.cuda()], opts)

    def _test_allreduce_coalesced_basics(self, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        test_cases = simple_coalesced_reduce_tests(self.rank, self.world_size)
        for op, inputs, outputs in test_cases:
            opts = c10d.AllreduceCoalescedOptions()
            opts.reduceOp = op
            tensors = [fn(x) for x in inputs]
            fut = pg.allreduce_coalesced(tensors, opts).get_future()
            fut.wait()
            result = fut.value()
            for result_tensor, expected in zip(result, outputs):
                self.assertEqual(result_tensor, expected)

    @requires_gloo()
    def test_allreduce_coalesced_basics(self):
        self._test_allreduce_coalesced_basics(lambda t: t.clone())

    def _expected_output(self, i):
        ws = self.world_size
        return 2 * [torch.tensor([(i * ws) + (ws * (ws - 1) // 2)])]

    def _test_allreduce_coalesced_stress(self, inputs):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts(threads=8)
        )
        future_handles = [
            pg.allreduce_coalesced(input).get_future() for input in inputs
        ]
        for i, future_handle in enumerate(future_handles):
            future_handle.wait()
            result = future_handle.value()
            self.assertEqual(
                self._expected_output(i),
                result,
                msg=lambda msg: f"{msg}\nMismatch in iteration {i}",
            )

    @requires_gloo()
    def test_allreduce_coalesced_stress(self):
        inputs = [2 * [torch.tensor([i + self.rank])] for i in range(1000)]
        self._test_allreduce_coalesced_stress(inputs)

    @requires_gloo()
    def test_sparse_allreduce_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros([1])
        t2 = torch.sparse_coo_tensor([[0]], [1], size=(2,))
        t3 = torch.sparse_coo_tensor([[0]], [1], size=(4,))

        with self.assertRaisesRegex(RuntimeError, "requires non-empty tensor list"):
            opts = c10d.AllreduceOptions()
            pg.allreduce([], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor layout"):
            opts = c10d.AllreduceOptions()
            pg.allreduce([t1, t2], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor size"):
            opts = c10d.AllreduceOptions()
            pg.allreduce([t2, t3], opts)

        # Sparse allreduce only works with c10d.ReduceOp.SUM.
        for op in [c10d.ReduceOp.PRODUCT, c10d.ReduceOp.MIN, c10d.ReduceOp.MAX]:
            with self.assertRaisesRegex(
                RuntimeError, "unsupported reduction operation"
            ):
                opts = c10d.AllreduceOptions()
                opts.reduceOp = op
                pg.allreduce([t3], opts)

    def _test_sparse_allreduce_basics(self, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        for num_inputs_per_rank in [1, 2]:
            tests = simple_sparse_reduce_tests(
                self.rank, self.world_size, num_inputs=num_inputs_per_rank
            )
            for inputs, outputs in tests:
                tensors = [fn(input) for input in inputs]
                fut = pg.allreduce(tensors).get_future()
                fut.wait()
                result = fut.value()
                self.assertEqual(tensors, outputs)
                self.assertEqual(result, outputs)

    @requires_gloo()
    def test_sparse_allreduce_basics(self):
        self._test_sparse_allreduce_basics(lambda t: t)

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_sparse_allreduce_basics_cuda(self):
        self._test_sparse_allreduce_basics(lambda t: t.clone().cuda())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_sparse_allreduce_cuda_dispatched(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        tests = simple_sparse_reduce_tests(self.rank, self.world_size, num_inputs=1)
        for inputs, outputs in tests:
            tensors = inputs[-1].clone().cuda()
            work = dist.all_reduce(tensors, async_op=True)
            work.wait()
            self.assertEqual([tensors], outputs)

    @requires_gloo()
    def test_allgather_into_tensor_coalesced(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        torch.manual_seed(42)
        in_shapes = [(5, 5), (10, 10), (15, 15)]
        out_shapes = [(s[0] * self.world_size,) + s[1:] for s in in_shapes]

        outputs = [torch.empty(s) for s in out_shapes]
        inputs = [torch.rand(s) for s in in_shapes]
        work = dist.group.WORLD.allgather_into_tensor_coalesced(outputs, inputs)
        work.wait()

        for output, input in zip(outputs, inputs):
            expect = torch.cat([input] * self.world_size)
            self.assertTrue(torch.allclose(output, expect))

    @requires_gloo()
    def test_reduce_scatter(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        torch.manual_seed(42)

        for op in (
            c10d.ReduceOp.SUM,
            c10d.ReduceOp.AVG,
            c10d.ReduceOp.MIN,
            c10d.ReduceOp.MAX,
            c10d.ReduceOp.PRODUCT,
        ):
            with self.subTest(op=op):
                inputs = [
                    torch.full((3,), float(self.rank + i + 1))
                    for i in range(self.world_size)
                ]
                output = torch.empty(3)

                work = dist.reduce_scatter(output, inputs, op=op, async_op=True)
                work.wait()

                r = self.rank
                ws = self.world_size
                values = [float(r + k + 1) for k in range(ws)]

                if op == c10d.ReduceOp.SUM:
                    expected_val = sum(values)
                elif op == c10d.ReduceOp.AVG:
                    expected_val = sum(values) / ws
                elif op == c10d.ReduceOp.MIN:
                    expected_val = min(values)
                elif op == c10d.ReduceOp.MAX:
                    expected_val = max(values)
                elif op == c10d.ReduceOp.PRODUCT:
                    expected_val = reduce(operator.mul, values, 1.0)
                else:
                    raise ValueError(f"Unsupported op: {op}")

                expect = torch.full((3,), expected_val)
                self.assertTrue(
                    torch.allclose(output, expect),
                    lambda msg: f"{msg}\nop={op}, rank={self.rank}: output={output}, expected={expect}",
                )

    @requires_gloo()
    def test_reduce_scatter_tensor(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        torch.manual_seed(42)

        for op in [
            c10d.ReduceOp.SUM,
            c10d.ReduceOp.AVG,
            c10d.ReduceOp.MIN,
            c10d.ReduceOp.MAX,
            c10d.ReduceOp.PRODUCT,
        ]:
            with self.subTest(op=op):
                out_size = 10
                in_size = out_size * self.world_size

                input = torch.empty(in_size, 2)
                for i in range(self.world_size):
                    input[i * out_size : (i + 1) * out_size, :] = float(
                        self.rank + i + 1
                    )
                output = torch.empty(out_size, 2)

                work = dist.reduce_scatter_single(output, input, op=op, async_op=True)
                work.wait()

                r = self.rank
                ws = self.world_size
                values = [float(r + k + 1) for k in range(ws)]

                if op == c10d.ReduceOp.SUM:
                    expected_val = sum(values)
                elif op == c10d.ReduceOp.AVG:
                    expected_val = sum(values) / ws
                elif op == c10d.ReduceOp.MIN:
                    expected_val = min(values)
                elif op == c10d.ReduceOp.MAX:
                    expected_val = max(values)
                elif op == c10d.ReduceOp.PRODUCT:
                    expected_val = reduce(operator.mul, values, 1.0)
                else:
                    raise ValueError(f"Unsupported op: {op}")

                expect = torch.full((out_size, 2), expected_val)
                self.assertTrue(
                    torch.allclose(output, expect),
                    lambda msg: f"{msg}\nop={op}, rank={self.rank}: output={output[0]}, expected={expect[0]}",
                )

    @requires_gloo()
    def test_reduce_scatter_tensor_coalesced(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        torch.manual_seed(42)

        for op in (
            c10d.ReduceOp.SUM,
            c10d.ReduceOp.AVG,
            c10d.ReduceOp.MIN,
            c10d.ReduceOp.MAX,
            c10d.ReduceOp.PRODUCT,
        ):
            with self.subTest(op=op):
                out_sizes = [5, 10, 15]
                in_sizes = [s * self.world_size for s in out_sizes]

                outputs = [torch.empty(s) for s in out_sizes]
                inputs = []
                for in_size, out_size in zip(in_sizes, out_sizes, strict=True):
                    inp = torch.empty(in_size)
                    for i in range(self.world_size):
                        inp[i * out_size : (i + 1) * out_size] = float(
                            self.rank + i + 1
                        )
                    inputs.append(inp)

                opts = c10d.ReduceScatterOptions()
                opts.reduceOp = op
                work = dist.group.WORLD.reduce_scatter_tensor_coalesced(
                    outputs, inputs, opts
                )
                work.wait()

                r = self.rank
                ws = self.world_size
                values = [float(r + k + 1) for k in range(ws)]

                if op == c10d.ReduceOp.SUM:
                    expected_val = sum(values)
                elif op == c10d.ReduceOp.AVG:
                    expected_val = sum(values) / ws
                elif op == c10d.ReduceOp.MIN:
                    expected_val = min(values)
                elif op == c10d.ReduceOp.MAX:
                    expected_val = max(values)
                elif op == c10d.ReduceOp.PRODUCT:
                    expected_val = reduce(operator.mul, values, 1.0)
                else:
                    raise ValueError(f"Unsupported op: {op}")

                for output, out_size in zip(outputs, out_sizes, strict=True):
                    expect = torch.full((out_size,), expected_val)
                    self.assertTrue(
                        torch.allclose(output, expect),
                        lambda msg: f"{msg}\nop={op}, rank={self.rank}: output={output[0]}, expected={expect[0]}",
                    )

    def _test_reduce_scatter_public_sparse_rejection(self, call, sparse_output=False):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 3
        dense_input = (
            torch.arange(ws * chunk_size, dtype=torch.float32) + 10 * self.rank
        )
        input = (
            torch.sparse_coo_tensor(
                torch.arange(ws * chunk_size).unsqueeze(0),
                dense_input,
                (ws * chunk_size,),
                dtype=torch.float32,
            )
            if self.rank == 0 and not sparse_output
            else dense_input
        )
        output = (
            torch.sparse_coo_tensor(
                torch.arange(chunk_size).unsqueeze(0),
                torch.arange(chunk_size, dtype=torch.float32),
                (chunk_size,),
                dtype=torch.float32,
            )
            if self.rank == 0 and sparse_output
            else torch.empty(chunk_size, dtype=torch.float32)
        )

        with self.assertRaisesRegex(
            RuntimeError, "non-strided input or output layouts, including sparse"
        ):
            call(output, input).wait()

        follow_up = torch.ones(1)
        dist.all_reduce(follow_up)
        self.assertEqual(follow_up.item(), float(ws))

    @requires_gloo()
    def test_reduce_scatter_single_public_sparse_input_rejected(self):
        self._test_reduce_scatter_public_sparse_rejection(
            lambda output, input: dist.reduce_scatter_single(
                output, input, async_op=True
            )
        )

    @requires_gloo()
    def test_reduce_scatter_single_public_sparse_output_rejected(self):
        self._test_reduce_scatter_public_sparse_rejection(
            lambda output, input: dist.reduce_scatter_single(
                output, input, async_op=True
            ),
            sparse_output=True,
        )

    @requires_gloo()
    def test_reduce_scatter_tensor_coalesced_public_sparse_input_rejected(self):
        self._test_reduce_scatter_public_sparse_rejection(
            lambda output, input: dist.group.WORLD.reduce_scatter_tensor_coalesced(
                [output], [input]
            )
        )

    @requires_gloo()
    def test_reduce_scatter_tensor_coalesced_public_sparse_output_rejected(self):
        self._test_reduce_scatter_public_sparse_rejection(
            lambda output, input: dist.group.WORLD.reduce_scatter_tensor_coalesced(
                [output], [input]
            ),
            sparse_output=True,
        )

    @requires_gloo()
    def test_reduce_scatter_public_list_sparse_input_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 3
        dense_chunk = torch.arange(chunk_size, dtype=torch.float32) + 10 * self.rank
        inputs = [
            torch.sparse_coo_tensor(
                torch.arange(chunk_size).unsqueeze(0),
                dense_chunk,
                (chunk_size,),
                dtype=torch.float32,
            )
            if self.rank == 0 and index == 0
            else dense_chunk
            for index in range(ws)
        ]
        output = torch.empty(chunk_size, dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "non-strided input or output layouts, including sparse"
        ):
            dist.reduce_scatter(output, inputs, async_op=True).wait()

        follow_up = torch.ones(1)
        dist.all_reduce(follow_up)
        self.assertEqual(follow_up.item(), float(ws))

    @requires_gloo()
    def test_reduce_scatter_public_list_sparse_output_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 3
        inputs = [
            torch.arange(chunk_size, dtype=torch.float32) + 10 * self.rank
            for _ in range(ws)
        ]
        output = (
            torch.sparse_coo_tensor(
                torch.arange(chunk_size).unsqueeze(0),
                torch.arange(chunk_size, dtype=torch.float32),
                (chunk_size,),
                dtype=torch.float32,
            )
            if self.rank == 0
            else torch.empty(chunk_size, dtype=torch.float32)
        )

        with self.assertRaisesRegex(
            RuntimeError, "non-strided input or output layouts, including sparse"
        ):
            dist.reduce_scatter(output, inputs, async_op=True).wait()

        follow_up = torch.ones(1)
        dist.all_reduce(follow_up)
        self.assertEqual(follow_up.item(), float(ws))

    @staticmethod
    def _to_non_strided_layout(tensor, layout):
        if layout == "coo":
            return tensor.to_sparse()
        if layout == "csr":
            return tensor.to_sparse_csr()
        if layout == "mkldnn":
            return tensor.to_mkldnn()
        raise ValueError(f"Unknown layout: {layout}")

    def _test_reduce_scatter_public_layout_rejection(self, call):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 3
        layouts = ("coo", "csr")
        if torch.backends.mkldnn.is_available():
            layouts += ("mkldnn",)
        for layout in layouts:
            for non_strided_output in (False, True):
                with self.subTest(layout=layout, non_strided_output=non_strided_output):
                    dense_input = (
                        torch.arange(ws * chunk_size * 2, dtype=torch.float32).reshape(
                            ws * chunk_size, 2
                        )
                        + 10 * self.rank
                    )
                    input = (
                        self._to_non_strided_layout(dense_input, layout)
                        if self.rank == 0 and not non_strided_output
                        else dense_input
                    )
                    dense_output = torch.empty((chunk_size, 2), dtype=torch.float32)
                    output = (
                        self._to_non_strided_layout(dense_output, layout)
                        if self.rank == 0 and non_strided_output
                        else dense_output
                    )

                    with self.assertRaisesRegex(
                        RuntimeError,
                        "non-strided input or output layouts",
                    ):
                        call(output, input).wait()

                    follow_up = torch.ones(1)
                    dist.all_reduce(follow_up)
                    self.assertEqual(follow_up.item(), float(ws))

    @requires_gloo()
    def test_reduce_scatter_single_public_layouts_rejected(self):
        self._test_reduce_scatter_public_layout_rejection(
            lambda output, input: dist.reduce_scatter_single(
                output, input, async_op=True
            )
        )

    @requires_gloo()
    def test_reduce_scatter_tensor_coalesced_public_layouts_rejected(self):
        self._test_reduce_scatter_public_layout_rejection(
            lambda output, input: dist.group.WORLD.reduce_scatter_tensor_coalesced(
                [output], [input]
            )
        )

    @requires_gloo()
    def test_reduce_scatter_public_list_layouts_rejected(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 3
        layouts = ("coo", "csr")
        if torch.backends.mkldnn.is_available():
            layouts += ("mkldnn",)
        for layout in layouts:
            for non_strided_output in (False, True):
                with self.subTest(layout=layout, non_strided_output=non_strided_output):
                    dense_chunks = [
                        torch.arange(chunk_size * 2, dtype=torch.float32).reshape(
                            chunk_size, 2
                        )
                        + 10 * self.rank
                        for _ in range(ws)
                    ]
                    inputs = dense_chunks
                    if self.rank == 0 and not non_strided_output:
                        inputs = [
                            self._to_non_strided_layout(inputs[0], layout)
                        ] + inputs[1:]
                    dense_output = torch.empty((chunk_size, 2), dtype=torch.float32)
                    output = dense_output
                    if self.rank == 0 and non_strided_output:
                        output = self._to_non_strided_layout(output, layout)

                    with self.assertRaisesRegex(
                        RuntimeError,
                        "non-strided input or output layouts",
                    ):
                        dist.reduce_scatter(output, inputs, async_op=True).wait()

                    follow_up = torch.ones(1)
                    dist.all_reduce(follow_up)
                    self.assertEqual(follow_up.item(), float(ws))

    @requires_gloo()
    def test_reduce_scatter_list_mixed_memory_formats(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        logical_values = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])
        chunks = [
            logical_values.to(
                memory_format=torch.contiguous_format
                if self.rank % 2 == 0
                else torch.channels_last
            )
            for chunk_index in range(self.world_size)
        ]
        output = torch.empty_like(logical_values)

        dist.reduce_scatter(output, chunks)

        expected = logical_values * self.world_size
        self.assertTrue(torch.equal(output, expected))

    @requires_gloo()
    def test_reduce_scatter_single_stacked_input(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        output_shape = (2, 2)
        base = torch.arange(4, dtype=torch.float32).reshape(output_shape)
        input = torch.stack([base + 100 * source_rank for source_rank in range(ws)])
        output = torch.empty(output_shape, dtype=torch.float32)

        dist.reduce_scatter_single(output, input)

        expected = ws * (base + 100 * self.rank)
        self.assertTrue(torch.equal(output, expected))

    @requires_gloo()
    def test_reduce_scatter_list_strided_fallback_output(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = self.rank + 2
        chunks = [
            torch.arange(i + 2, dtype=torch.float32) + 100 * self.rank
            for i in range(ws)
        ]
        base = torch.full((2 * chunk_size,), -50.0)
        output = base[::2]

        dist.reduce_scatter(output, chunks)

        expected = torch.arange(chunk_size, dtype=torch.float32) * ws + 50 * ws * (
            ws - 1
        )
        self.assertTrue(torch.equal(output, expected))
        self.assertTrue(torch.equal(base[1::2], torch.full((chunk_size,), -50.0)))

    @requires_gloo()
    def test_reduce_scatter_list_strided(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        torch.manual_seed(42)

        ws = self.world_size
        # Strided chunks with distinct per-element values exercise the
        # concatenated single-allreduce path, including a chunk-ordering
        # mistake being unable to hide.
        for dtype in (torch.float32, torch.float64, torch.int32):
            with self.subTest(dtype=dtype):
                chunks = [
                    (torch.arange(4, dtype=dtype) + 100 * self.rank + 1000 * i)
                    .unsqueeze(1)
                    .repeat(1, 3)[:, 1]
                    for i in range(ws)
                ]
                for chunk in chunks:
                    self.assertFalse(chunk.is_contiguous())
                originals = [chunk.clone() for chunk in chunks]
                output = torch.empty(4, dtype=dtype)

                work = dist.reduce_scatter(output, chunks, async_op=True)
                work.wait()

                base = 50 * ws * (ws - 1)
                expect = torch.tensor(
                    [ws * j + base + 1000 * ws * self.rank for j in range(4)],
                    dtype=dtype,
                )
                self.assertTrue(torch.equal(output, expect))
                for chunk, original in zip(chunks, originals, strict=True):
                    self.assertTrue(torch.equal(chunk, original))

    @requires_gloo()
    @parametrize(
        "op",
        [c10d.ReduceOp.BAND, c10d.ReduceOp.BOR, c10d.ReduceOp.BXOR],
    )
    def test_reduce_scatter_tensor_bitwise(self, op):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 7
        rank_inputs = [
            torch.arange(ws * chunk_size, dtype=torch.int64) + 100 * source_rank
            for source_rank in range(ws)
        ]
        input = rank_inputs[self.rank]
        original = input.clone()
        output = torch.empty(chunk_size, dtype=torch.int64)

        work = dist.reduce_scatter_single(output, input, op=op, async_op=True)
        work.wait()

        functions = {
            c10d.ReduceOp.BAND: operator.and_,
            c10d.ReduceOp.BOR: operator.or_,
            c10d.ReduceOp.BXOR: operator.xor,
        }
        expected = rank_inputs[0].chunk(ws)[self.rank].clone()
        for source_rank in range(1, ws):
            expected = functions[op](
                expected, rank_inputs[source_rank].chunk(ws)[self.rank]
            )
        self.assertTrue(torch.equal(output, expected))
        self.assertTrue(torch.equal(input, original))

    @requires_gloo()
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_reduce_scatter_tensor_low_precision(self, dtype):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 5
        input = torch.arange(ws * chunk_size, dtype=dtype) + 10 * self.rank
        original = input.clone()
        output = torch.empty(chunk_size, dtype=dtype)

        work = dist.reduce_scatter_single(output, input, async_op=True)
        work.wait()

        expected = sum(
            (
                torch.arange(ws * chunk_size, dtype=dtype) + 10 * source_rank
                for source_rank in range(ws)
            ),
            start=torch.zeros(ws * chunk_size, dtype=dtype),
        ).chunk(ws)[self.rank]
        self.assertTrue(torch.equal(output, expected))
        self.assertTrue(torch.equal(input, original))

    @requires_gloo()
    def test_reduce_scatter_tensor_segmented(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        # More than two 4 MiB segments per rank, with a non-zero remainder.
        chunk_size = 2 * (4 * 1024 * 1024 // 4) + 7
        input = torch.arange(ws * chunk_size, dtype=torch.float32) + 100 * self.rank
        original = input.clone()
        output = torch.empty(chunk_size, dtype=torch.float32)

        work = dist.reduce_scatter_single(output, input, async_op=True)
        work.wait()

        expected = torch.zeros(ws * chunk_size, dtype=torch.float32)
        for source_rank in range(ws):
            expected += (
                torch.arange(ws * chunk_size, dtype=torch.float32) + 100 * source_rank
            )
        expected = expected.chunk(ws)[self.rank]
        self.assertTrue(torch.equal(output, expected))
        self.assertTrue(torch.equal(input, original))

    @requires_gloo()
    def test_reduce_scatter_list_segmented(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 2 * (4 * 1024 * 1024 // 4) + 7
        chunks = [
            torch.arange(chunk_size, dtype=torch.float32)
            + 1000 * chunk_index
            + 100 * self.rank
            for chunk_index in range(ws)
        ]
        originals = [chunk.clone() for chunk in chunks]
        output = torch.empty(chunk_size, dtype=torch.float32)

        work = dist.reduce_scatter(output, chunks, async_op=True)
        work.wait()

        expected = (
            ws * torch.arange(chunk_size, dtype=torch.float32)
            + 1000 * ws * self.rank
            + 100 * ws * (ws - 1) / 2
        )
        self.assertTrue(torch.equal(output, expected))
        for chunk, original in zip(chunks, originals, strict=True):
            self.assertTrue(torch.equal(chunk, original))

    @requires_gloo()
    def test_reduce_scatter_single_concurrent_segmented(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 2 * (4 * 1024 * 1024 // 4) + 7
        outputs = []
        works = []
        for work_index in range(3):
            input = (
                torch.arange(ws * chunk_size, dtype=torch.float32)
                + 100 * self.rank
                + 1000 * work_index
            )
            output = torch.empty(chunk_size, dtype=torch.float32)
            outputs.append(output)
            works.append(dist.reduce_scatter_single(output, input, async_op=True))

        for work_index, work in enumerate(works):
            work.wait()
            expected = (
                ws * torch.arange(ws * chunk_size, dtype=torch.float32)
                + 100 * ws * (ws - 1) / 2
                + 1000 * ws * work_index
            ).chunk(ws)[self.rank]
            self.assertTrue(torch.equal(outputs[work_index], expected))

    @requires_gloo()
    def test_reduce_scatter_tensor_complex(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 6
        input = torch.complex(
            torch.arange(ws * chunk_size, dtype=torch.float32) + 100 * self.rank,
            torch.arange(ws * chunk_size, dtype=torch.float32) + 200 * self.rank,
        )
        original = input.clone()
        output = torch.empty(chunk_size, dtype=torch.complex64)

        work = dist.reduce_scatter_single(output, input, async_op=True)
        work.wait()

        expected = sum(
            (
                torch.complex(
                    torch.arange(ws * chunk_size, dtype=torch.float32)
                    + 100 * source_rank,
                    torch.arange(ws * chunk_size, dtype=torch.float32)
                    + 200 * source_rank,
                )
                for source_rank in range(ws)
            ),
            start=torch.zeros(ws * chunk_size, dtype=torch.complex64),
        ).chunk(ws)[self.rank]
        self.assertTrue(torch.equal(output, expected))
        self.assertTrue(torch.equal(input, original))

    @requires_gloo()
    def test_reduce_scatter_list_mixed_shapes(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        torch.manual_seed(42)

        ws = self.world_size
        # Chunk shapes that differ per index cannot be concatenated and
        # must keep taking the per-chunk allreduce path. The legacy path
        # only checks the own-rank chunk against the output, so the output
        # shape differs per rank here.
        chunks = [
            torch.arange(i + 2, dtype=torch.float32) + 100 * self.rank
            for i in range(ws)
        ]
        output = torch.empty(self.rank + 2, dtype=torch.float32)

        work = dist.reduce_scatter(output, chunks, async_op=True)
        work.wait()

        base = 50 * ws * (ws - 1)
        expect = torch.arange(self.rank + 2, dtype=torch.float32) * ws + base
        self.assertTrue(torch.allclose(output, expect))

    @requires_gloo()
    def test_reduce_scatter_list_concurrent(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        torch.manual_seed(42)

        ws = self.world_size
        first = [torch.full((4,), float(self.rank + 1 + i)) for i in range(ws)]
        second = [torch.full((4,), float(2 * (self.rank + 1 + i))) for i in range(ws)]
        first_out = torch.empty(4)
        second_out = torch.empty(4)
        # Two in-flight async works must complete independently.
        w1 = dist.reduce_scatter(first_out, first, async_op=True)
        w2 = dist.reduce_scatter(second_out, second, async_op=True)
        w2.wait()
        w1.wait()
        total = float(sum(p + 1 + self.rank for p in range(ws)))
        self.assertTrue(
            torch.allclose(first_out, torch.full((4,), total)),
            lambda msg: f"{msg}\nfirst_out={first_out}, expected total={total}",
        )
        self.assertTrue(
            torch.allclose(second_out, torch.full((4,), 2 * total)),
            lambda msg: f"{msg}\nsecond_out={second_out}, expected total={2 * total}",
        )

    @requires_gloo()
    def test_scatter_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros([1], dtype=torch.float32)
        t2 = torch.zeros([1], dtype=torch.float64)
        t3 = torch.zeros([2], dtype=torch.float32)

        with self.assertRaisesRegex(RuntimeError, "invalid root rank"):
            opts = c10d.ScatterOptions()
            opts.rootRank = -1
            pg.scatter([t1], [], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid root rank"):
            opts = c10d.ScatterOptions()
            opts.rootRank = self.world_size
            pg.scatter([t1], [], opts)

        with self.assertRaisesRegex(
            RuntimeError, "requires a single-element output tensor list"
        ):
            opts = c10d.ScatterOptions()
            opts.rootRank = 0
            pg.scatter([], [], opts)

        with self.assertRaisesRegex(
            RuntimeError, "requires a single-element output tensor list"
        ):
            opts = c10d.ScatterOptions()
            opts.rootRank = 0
            pg.scatter([t1, t1], [], opts)

        with self.assertRaisesRegex(
            RuntimeError, "requires a single-element input list"
        ):
            opts = c10d.ScatterOptions()
            opts.rootRank = self.rank
            pg.scatter([t1], [], opts)

        with self.assertRaisesRegex(
            RuntimeError, "requires a single-element input list"
        ):
            opts = c10d.ScatterOptions()
            opts.rootRank = self.rank
            pg.scatter([t1], [[t1] * self.world_size, [t1] * self.world_size], opts)

        desired_list_size = self.world_size
        incorrect_list_size = self.world_size - 1
        err_str = "Incorrect input list size {}. Input list size should be {}"
        with self.assertRaisesRegex(
            RuntimeError, err_str.format(incorrect_list_size, desired_list_size)
        ):
            opts = c10d.ScatterOptions()
            opts.rootRank = self.rank
            pg.scatter([t1], [[t1] * incorrect_list_size], opts)

        incorrect_list_size = self.world_size + 1
        with self.assertRaisesRegex(
            RuntimeError, err_str.format(incorrect_list_size, desired_list_size)
        ):
            opts = c10d.ScatterOptions()
            opts.rootRank = self.rank
            pg.scatter([t1], [[t1] * incorrect_list_size], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor type"):
            opts = c10d.ScatterOptions()
            opts.rootRank = self.rank
            pg.scatter([t1], [[t2] * self.world_size], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor size"):
            opts = c10d.ScatterOptions()
            opts.rootRank = self.rank
            pg.scatter([t1], [[t3] * self.world_size], opts)

        with self.assertRaisesRegex(RuntimeError, "requires empty input on non-root"):
            opts = c10d.ScatterOptions()
            opts.rootRank = (self.rank + 1) % self.world_size
            pg.scatter([t1], [[t1] * self.world_size], opts)

    def _test_scatter_basics(self, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        # Preallocate tensors for input/output
        input = [fn(torch.tensor([self.rank])) for _ in range(self.world_size)]
        outputs = [fn(torch.tensor([-1])) for _ in range(self.world_size)]

        # Take turns being the scatter root and accumulate work items
        futures = []
        for i in range(self.world_size):
            opts = c10d.ScatterOptions()
            opts.rootRank = i
            if i == self.rank:
                futures.append(pg.scatter([outputs[i]], [input], opts).get_future())
            else:
                futures.append(pg.scatter([outputs[i]], [], opts).get_future())

        # Wait for work to complete
        for i in range(self.world_size):
            futures[i].wait()
            result = futures[i].value()
            self.assertEqual(torch.tensor([i]), result[0])

    @requires_gloo()
    def test_scatter_basics(self):
        self._test_scatter_basics(lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_scatter_basics_cuda(self):
        self._test_scatter_basics(lambda t: t.clone().cuda())

    def _test_scatter_stress(self, inputs, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts(threads=8)
        )
        outputs = [
            [fn(torch.tensor([-1])) for _ in range(self.world_size)]
            for _ in range(len(inputs))
        ]
        future_handles = []
        for i in range(len(inputs)):
            for root in range(self.world_size):
                opts = c10d.ScatterOptions()
                opts.rootRank = root
                if root == self.rank:
                    fut = pg.scatter(
                        [outputs[i][root]], [[fn(e) for e in inputs[i]]], opts
                    ).get_future()
                else:
                    fut = pg.scatter([outputs[i][root]], [], opts).get_future()
                future_handles.append(fut)

        for i, future_handle in enumerate(future_handles):
            future_handle.wait()
            iter = i // self.world_size
            root = i % self.world_size
            result = future_handle.value()

            self.assertEqual(
                torch.tensor([iter + root]),
                result[0],
                msg=(
                    lambda msg: f"{msg}\nMismatch in iteration {iter:d} for rank {root:d}"
                ),
            )

    @requires_gloo()
    def test_set_gloo_pg_timeout(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )
        pg.allreduce(torch.rand(10))
        self.assertEqual(pg.options._timeout, timedelta(seconds=50))
        pg._set_default_timeout(timedelta(seconds=23))
        self.assertEqual(pg.options._timeout, timedelta(seconds=23))

    @requires_gloo()
    def test_gloo_set_timeout_api(self):
        """
        Test set_timeout API for Gloo backend (issue #165422).
        This test demonstrates that dynamically changing timeout via set_timeout
        actually affects operation timeouts by:
        1. verifying operations complete successfully with normal timeout
        2. setting a very short timeout via set_timeout
        3. demonstrating that operations timeout with the new short timeout value
        """
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=50),
        )

        pg = dist.distributed_c10d._get_default_group()
        backend = pg._get_backend(torch.device("cpu"))
        self.assertEqual(backend.options._timeout, timedelta(seconds=50))

        # operations work normally with default timeout
        tensor = torch.rand(10)
        pg.allreduce(tensor).wait()

        # change timeout to a very short value using set_timeout
        # this is the API from issue #165422
        c10d.set_timeout(timedelta(milliseconds=1), pg)
        self.assertEqual(backend.options._timeout, timedelta(milliseconds=1))

        # demonstrate that the new timeout is actually enforced
        # only rank 0 participates - this will cause a timeout
        if self.rank == 0:
            t1 = torch.zeros([1], dtype=torch.float32)
            with self.assertRaisesRegex(RuntimeError, "Timed out waiting 1ms"):
                pg.allreduce([t1]).wait()

        dist.destroy_process_group()

    @requires_gloo()
    def test_gloo_set_pg_timeout_deprecated(self):
        """
        The private `_set_pg_timeout` alias is deprecated but must remain
        functional, delegating to the public `set_timeout`.
        """
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=50),
        )

        pg = dist.distributed_c10d._get_default_group()
        backend = pg._get_backend(torch.device("cpu"))

        with self.assertWarnsRegex(FutureWarning, "_set_pg_timeout"):
            c10d.distributed_c10d._set_pg_timeout(timedelta(seconds=23), pg)
        self.assertEqual(backend.options._timeout, timedelta(seconds=23))

        dist.destroy_process_group()

    @requires_gloo()
    def test_scatter_stress(self):
        inputs = [
            [torch.tensor([i + self.rank]) for _ in range(self.world_size)]
            for i in range(1000)
        ]
        self._test_scatter_stress(inputs, lambda t: t.clone())

    @skip_but_pass_in_sandcastle(
        "Test is flaky, see https://github.com/pytorch/pytorch/issues/15963"
    )
    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    @skipIfRocm(
        msg="CLR execution-lock busy wait, see https://github.com/ROCm/rocm-systems/issues/11678"
    )
    def test_scatter_stress_cuda(self):
        inputs = [
            [torch.tensor([i + self.rank]) for _ in range(self.world_size)]
            for i in range(1000)
        ]
        self._test_scatter_stress(inputs, lambda t: t.clone().cuda())

    @requires_gloo()
    def test_gather_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros([1], dtype=torch.float32)
        t2 = torch.zeros([1], dtype=torch.float64)
        t3 = torch.zeros([2], dtype=torch.float32)

        with self.assertRaisesRegex(RuntimeError, "invalid root rank"):
            opts = c10d.GatherOptions()
            opts.rootRank = -1
            pg.gather([], [t1], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid root rank"):
            opts = c10d.GatherOptions()
            opts.rootRank = self.world_size
            pg.gather([], [t1], opts)

        with self.assertRaisesRegex(
            RuntimeError, "requires a single-element input tensor list"
        ):
            opts = c10d.GatherOptions()
            opts.rootRank = 0
            pg.gather([], [], opts)

        with self.assertRaisesRegex(
            RuntimeError, "requires a single-element input tensor list"
        ):
            opts = c10d.GatherOptions()
            opts.rootRank = 0
            pg.gather([], [t1, t1], opts)

        with self.assertRaisesRegex(
            RuntimeError, "requires a single-element output list"
        ):
            opts = c10d.GatherOptions()
            opts.rootRank = self.rank
            pg.gather([], [t1], opts)

        with self.assertRaisesRegex(
            RuntimeError, "requires a single-element output list"
        ):
            opts = c10d.GatherOptions()
            opts.rootRank = self.rank
            pg.gather([[t1] * self.world_size, [t1] * self.world_size], [t1], opts)

        desired_list_size = self.world_size
        incorrect_list_size = self.world_size - 1
        err_str = "Incorrect output list size {}. Output list size should be {}"
        with self.assertRaisesRegex(
            RuntimeError, err_str.format(incorrect_list_size, desired_list_size)
        ):
            opts = c10d.GatherOptions()
            opts.rootRank = self.rank
            pg.gather([[t1] * incorrect_list_size], [t1], opts)

        incorrect_list_size = self.world_size + 1
        with self.assertRaisesRegex(
            RuntimeError, err_str.format(incorrect_list_size, desired_list_size)
        ):
            opts = c10d.GatherOptions()
            opts.rootRank = self.rank
            pg.gather([[t1] * incorrect_list_size], [t1], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor type"):
            opts = c10d.GatherOptions()
            opts.rootRank = self.rank
            pg.gather([[t2] * self.world_size], [t1], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid tensor size"):
            opts = c10d.GatherOptions()
            opts.rootRank = self.rank
            pg.gather([[t3] * self.world_size], [t1], opts)

        with self.assertRaisesRegex(RuntimeError, "requires empty output on non-root"):
            opts = c10d.GatherOptions()
            opts.rootRank = (self.rank + 1) % self.world_size
            pg.gather([[t1] * self.world_size], [t1], opts)

    def _test_gather_basics(self, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        # Preallocate tensors for input/output
        input = [fn(torch.tensor([self.rank]))]
        outputs = [fn(torch.tensor([-1])) for _ in range(self.world_size)]

        # Take turns being the gather root and accumulate work items
        futures = []
        for i in range(self.world_size):
            opts = c10d.GatherOptions()
            opts.rootRank = i
            if i == self.rank:
                futures.append(pg.gather([outputs], input, opts).get_future())
            else:
                futures.append(pg.gather([], input, opts).get_future())

        # Wait for work to complete
        expected = [fn(torch.tensor([rank])) for rank in range(self.world_size)]
        for i in range(self.world_size):
            futures[i].wait()
            result = futures[i].value()
            if i == self.rank:
                self.assertEqual(expected, result)

    @requires_gloo()
    def test_gather_basics(self):
        self._test_gather_basics(lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_gather_basics_cuda(self):
        self._test_gather_basics(lambda t: t.clone().cuda())

    @requires_gloo()
    def test_gather_noncontiguous_input(self):
        # Take a column of 2D tensor, such that memory is not dense
        self._test_gather_basics(lambda t: t.expand(2, 2).tril().contiguous()[:, 0])

    def _test_gather_stress(self, inputs, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts(threads=8)
        )
        future_handles = []
        outputs = [
            [[fn(torch.tensor([-1])) for _ in range(self.world_size)]]
            for _ in range(len(inputs))
        ]
        expected_outputs = [
            [[torch.tensor([i + j]) for j in range(self.world_size)]]
            for i in range(len(inputs))
        ]
        for i in range(len(inputs)):
            for root in range(self.world_size):
                opts = c10d.GatherOptions()
                opts.rootRank = root
                if root == self.rank:
                    fut = pg.gather(outputs[i], [fn(inputs[i])], opts).get_future()
                else:
                    fut = pg.gather([], [fn(inputs[i])], opts).get_future()
                future_handles.append(fut)

        for i, future_handle in enumerate(future_handles):
            future_handle.wait()
            iter = i // self.world_size
            root = i % self.world_size
            if root == self.rank:
                result = future_handle.value()
                self.assertEqual(
                    expected_outputs[iter],
                    [result],
                    msg=(
                        lambda msg: f"{msg}\nMismatch in iteration {iter:d} for root {root:d}"
                    ),
                )

    @requires_gloo()
    def test_gather_stress(self):
        inputs = [torch.tensor([i + self.rank]) for i in range(1000)]
        self._test_gather_stress(inputs, lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @skipIfRocm(
        msg="CLR execution-lock busy wait, see https://github.com/ROCm/rocm-systems/issues/11678"
    )
    @requires_gloo()
    def test_gather_stress_cuda(self):
        inputs = [torch.tensor([i + self.rank]).cuda() for i in range(1000)]
        self._test_gather_stress(inputs, lambda t: t.clone().cuda())

    @requires_gloo()
    def test_allgather_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros([1], dtype=torch.float32)
        t2 = torch.zeros([1], dtype=torch.float64)
        t3 = torch.zeros([2], dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "requires non-empty input tensor list"
        ):
            pg.allgather([], [])

        with self.assertRaisesRegex(
            RuntimeError, "requires input/output tensor lists to have the same length"
        ):
            pg.allgather([], [t1])

        with self.assertRaisesRegex(
            RuntimeError, "requires input/output tensor lists to have the same length"
        ):
            pg.allgather([[t1] * self.world_size, [t1] * self.world_size], [t1])

        with self.assertRaisesRegex(RuntimeError, "invalid output tensor list"):
            pg.allgather([[t1] * (self.world_size - 1)], [t1])

        with self.assertRaisesRegex(RuntimeError, "invalid output tensor list"):
            pg.allgather([[t1] * (self.world_size + 1)], [t1])

        with self.assertRaisesRegex(RuntimeError, "invalid tensor type"):
            pg.allgather(
                [[t1, t1] * (self.world_size), [t1, t1] * (self.world_size)], [t1, t2]
            )

        with self.assertRaisesRegex(RuntimeError, "invalid tensor size"):
            pg.allgather(
                [[t1, t1] * (self.world_size), [t1, t1] * (self.world_size)], [t1, t3]
            )

        with self.assertRaisesRegex(RuntimeError, "invalid tensor type"):
            pg.allgather([([t1, t2] * (self.world_size))[: self.world_size]], [t1])

        with self.assertRaisesRegex(RuntimeError, "invalid tensor size"):
            pg.allgather([([t1, t3] * (self.world_size))[: self.world_size]], [t1])

    def _test_allgather_basics(self, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        # Run with N input tensor per rank
        for n in [1, 2, 3]:
            input = [fn(torch.tensor([n * self.rank + i])) for i in range(n)]
            output = [
                [fn(torch.tensor([-1])) for _ in range(n * self.world_size)]
                for _ in range(n)
            ]
            expected_output = [
                [fn(torch.tensor([i])) for i in range(n * self.world_size)]
                for _ in range(n)
            ]
            fut = pg.allgather(output, input).get_future()
            fut.wait()
            result = fut.value()
            if n == 1:
                result = [result]
            self.assertEqual(expected_output, result)

    @requires_gloo()
    def test_allgather_basics(self):
        self._test_allgather_basics(lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_allgather_basics_cuda(self):
        self._test_allgather_basics(lambda t: t.clone().cuda())

    @requires_gloo()
    def test_allgather_noncontiguous_input(self):
        # Take a column of 2D tensor, such that memory is not dense
        self._test_allgather_basics(lambda t: t.expand(2, 2).tril().contiguous()[:, 0])

    @requires_gloo()
    def test_allgather_inference_mode(self):
        with torch.inference_mode():
            self._test_allgather_basics(lambda t: t.clone())

    def _test_allgather_stress(self, inputs, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts(threads=8)
        )
        future_handles = []
        outputs = [
            [[fn(torch.tensor([-1])) for _ in range(self.world_size)]]
            for _ in range(len(inputs))
        ]
        expected_outputs = [
            [[torch.tensor([i + j]) for j in range(self.world_size)]]
            for i in range(len(inputs))
        ]
        input_holder = {}
        for i in range(len(inputs)):
            # Note that this works around the data race discussed in
            # https://github.com/pytorch/pytorch/issues/75529, but we should
            # actually be able to pass the list directly into allgather when
            # that race is fixed.
            input_holder[i] = [fn(inputs[i])]
            fut = pg.allgather(outputs[i], input_holder[i]).get_future()
            future_handles.append(fut)

        for i, future_handle in enumerate(future_handles):
            future_handle.wait()
            result = future_handle.value()
            self.assertEqual(
                expected_outputs[i],
                [result],
                msg=(lambda msg: f"{msg}\nMismatch in iteration {i:d}"),
            )

    @requires_gloo()
    def test_allgather_stress(self):
        inputs = [torch.tensor([i + self.rank]) for i in range(1000)]
        self._test_allgather_stress(inputs, lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    @skipIfRocm(
        msg="CLR execution-lock busy wait, see https://github.com/ROCm/rocm-systems/issues/11678"
    )
    def test_allgather_stress_cuda(self):
        inputs = [torch.tensor([i + self.rank]).cuda() for i in range(1000)]
        self._test_allgather_stress(inputs, lambda t: t.clone().cuda())

    @requires_gloo()
    def test_allgather_coalesced_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )
        dummy_input = [torch.zeros([1], dtype=torch.float32)]
        dummy_output_lists = [
            [torch.zeros([1], dtype=torch.float32)] for _ in range(self.world_size)
        ]

        # One of output tensors does not match input list.
        dummy_output_lists[0] = [torch.zeros([0], dtype=torch.float32)]
        with self.assertRaisesRegex(
            RuntimeError, "invalid size of output tensor at index 0"
        ):
            c10d.all_gather_coalesced(dummy_output_lists, dummy_input, pg)

        # One of output tensors does not match input list.
        dummy_output_lists[0] = [torch.zeros([1], dtype=torch.float64)]
        with self.assertRaisesRegex(RuntimeError, "invalid tensor type at index 0"):
            c10d.all_gather_coalesced(dummy_output_lists, dummy_input, pg)

        # Output lists have too many elements
        dummy_output_lists = [
            [torch.zeros([1], dtype=torch.float32)] for _ in range(self.world_size + 1)
        ]
        with self.assertRaisesRegex(
            RuntimeError, "output lists should be equal to world size"
        ):
            c10d.all_gather_coalesced(dummy_output_lists, dummy_input, pg)

        # Output is not a list of lists.
        dummy_output_lists = [torch.zeros([0], dtype=torch.float32)]
        with self.assertRaisesRegex(
            TypeError, "Invalid function argument.*output_tensor_lists"
        ):
            c10d.all_gather_coalesced(dummy_output_lists, dummy_input, pg)

    @requires_gloo()
    def test_unsupported_device_checks(self):
        # send, recv and allgather_coalesced hand data pointers straight to
        # Gloo, so they must refuse tensors outside CPU or CUDA memory (an MPS
        # tensor's data pointer is its MTLBuffer). A meta tensor stands in for
        # such a device on any machine.
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )
        t = torch.zeros(1, device="meta")
        peer = (self.rank + 1) % self.world_size
        with self.assertRaisesRegex(RuntimeError, "unsupported device type"):
            pg.send([t], peer, 0)
        with self.assertRaisesRegex(RuntimeError, "unsupported device type"):
            pg.recv([t], peer, 0)
        with self.assertRaisesRegex(RuntimeError, "unsupported device type"):
            pg.recv_anysource([t], 0)
        with self.assertRaisesRegex(RuntimeError, "unsupported device type"):
            pg.allgather_coalesced([[t]] * self.world_size, [t])

    @requires_gloo()
    def test_allgather_coalesced_async(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo", rank=self.rank, world_size=self.world_size, store=store
        )

        xxs = [2 * [torch.tensor([i + self.rank])] for i in range(2)]
        yys = [
            [[torch.zeros_like(x) for x in xx] for _ in range(self.world_size)]
            for xx in xxs
        ]
        futs = [
            c10d.all_gather_coalesced(yy, xx, async_op=True) for xx, yy in zip(xxs, yys)
        ]

        # expected outputs
        zzs = [
            [2 * [torch.tensor([i + r])] for r in range(self.world_size)]
            for i in range(2)
        ]

        torch.futures.wait_all(futs)
        for yy, zz in zip(yys, zzs):
            # one iteration
            for y_out, z_out in zip(yy, zz):
                # one output tensor list
                for y, z in zip(y_out, z_out):
                    # one tensor in output tensor list
                    self.assertEqual(y, z)

        # Added to address https://github.com/pytorch/pytorch/issues/65231
        # In the failed tests, all assertEqual are passed on all processes.
        # However, one of the processes didn't call ProcessGroupGloo
        # destructor before exiting program. This is not surprising as the only
        # guarantee that Python makes is that garbage collection MAY happen
        # before the program exits. If GC didn't happen, the two threads in
        # ProcessGroup might be destructed before joined.
        # FIXME: it's still unclear why only this test require explicit
        # destroy_process_group()
        c10d.destroy_process_group()

    @requires_gloo()
    def test_reduce_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros([1], dtype=torch.float32)

        with self.assertRaisesRegex(RuntimeError, "invalid root rank"):
            opts = c10d.ReduceOptions()
            opts.rootRank = -1
            opts.rootTensor = 0
            pg.reduce([t1], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid root rank"):
            opts = c10d.ReduceOptions()
            opts.rootRank = self.world_size
            opts.rootTensor = 0
            pg.reduce([t1], opts)

        with self.assertRaisesRegex(RuntimeError, "invalid root tensor"):
            opts = c10d.ReduceOptions()
            opts.rootRank = self.rank
            opts.rootTensor = 1
            pg.reduce([t1], opts)

        with self.assertRaisesRegex(
            RuntimeError, "requires a single-element tensor list"
        ):
            opts = c10d.ReduceOptions()
            opts.rootRank = self.rank
            opts.rootTensor = 0
            pg.reduce([t1, t1], opts)

    def _test_reduce_basics(self, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )
        for op, input, output in simple_reduce_tests(self.rank, self.world_size):
            for root in range(self.world_size):
                opts = c10d.ReduceOptions()
                opts.reduceOp = op
                opts.rootRank = root
                tmp = fn(input)
                fut = pg.reduce([tmp], opts).get_future()
                fut.wait()
                result = fut.value()
                if root == self.rank:
                    self.assertEqual(output, result[0])

    @requires_gloo()
    def test_reduce_basics(self):
        self._test_reduce_basics(lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_reduce_basics_cuda(self):
        self._test_reduce_basics(lambda t: t.clone().cuda())

    def _test_reduce_stress(self, inputs):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts(threads=8)
        )
        future_handles = []
        outputs = []
        for i in range(len(inputs)):
            for root in range(self.world_size):
                opts = c10d.ReduceOptions()
                opts.rootRank = root
                tmp = inputs[i].clone()
                outputs.append(tmp)
                fut = pg.reduce([tmp], opts).get_future()
                future_handles.append(fut)

        for i, future_handle in enumerate(future_handles):
            future_handle.wait()
            result = future_handle.value()
            iter = i // self.world_size
            root = i % self.world_size
            if root == self.rank:
                self.assertEqual(
                    torch.tensor(
                        [
                            (iter * self.world_size)
                            + (self.world_size * (self.world_size - 1) // 2)
                        ]
                    ),
                    result[0],
                    msg=(
                        lambda msg: f"{msg}\nMismatch in iteration {iter:d} with root rank {root:d}"
                    ),
                )

    @requires_gloo()
    def test_reduce_stress(self):
        inputs = [torch.tensor([i + self.rank]) for i in range(1000)]
        self._test_reduce_stress(inputs)

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    @skipIfRocm(
        msg="CLR execution-lock busy wait, see https://github.com/ROCm/rocm-systems/issues/11678"
    )
    def test_reduce_stress_cuda(self):
        inputs = [torch.tensor([i + self.rank]).cuda() for i in range(1000)]
        self._test_reduce_stress(inputs)

    @unittest.skipIf(IS_MACOS, "https://github.com/pytorch/pytorch/issues/71195")
    @requires_gloo()
    def test_send_recv_all_to_all(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        # Preallocate tensors for input/output
        inputs = [torch.tensor([self.rank]) for _ in range(self.world_size)]
        outputs = [torch.tensor([-1]) for _ in range(self.world_size)]

        # Issue sends
        send_work = []
        for i in range(self.world_size):
            if i == self.rank:
                continue
            send_work.append(pg.send([inputs[i]], i, 0))

        # Issue recvs
        recv_work = []
        for i in range(self.world_size):
            if i == self.rank:
                continue
            recv_work.append(pg.recv([outputs[i]], i, 0))

        # Wait for sends to complete
        for work in send_work:
            work.wait()
            self.assertTrue(work.is_completed())

        # Wait for recvs to complete
        for work in recv_work:
            work.wait()
            self.assertTrue(work.is_completed())

        # Test that every output other than our own contains the respective rank
        for i in range(self.world_size):
            if i == self.rank:
                continue
            self.assertEqual(torch.tensor([i]), outputs[i])

    @requires_gloo()
    def test_send_recv_work_result(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )
        tensor = torch.zeros(4)
        if self.rank == 0:
            work = pg.send([tensor], 1, 0)
        elif self.rank == 1:
            work = pg.recv([tensor], 0, 0)
        if self.rank < 2:
            # p2p results complete on wait().
            self.assertFalse(work.get_future_result().done())
            work.wait()
            self.assertEqual(
                WorkResult(work.get_future_result().wait()), WorkResult.SUCCESS
            )
        if self.rank == 0:
            # Never sent. The timeout closes the pairs, so this must be the
            # last op on pg.
            work = pg.recv([tensor], 1, 1)
            with self.assertRaisesRegex(RuntimeError, "Timed out waiting"):
                work.wait(timedelta(milliseconds=100))
            self.assertEqual(
                WorkResult(work.get_future_result().wait()), WorkResult.COMM_ERROR
            )
            store.set("done", "1")
        elif self.rank == 1:
            # Keep rank 1's pair open until rank 0's recv times out.
            store.wait(["done"])

    @requires_gloo()
    def test_reduce_scatter_work_result(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        pg = dist.group.WORLD
        output = torch.empty(1)
        work = pg.reduce_scatter_single_coalesced(
            [output], [torch.ones(self.world_size)]
        )
        work.wait()
        self.assertEqual(
            WorkResult(work.get_future_result().wait()), WorkResult.SUCCESS
        )
        self.assertEqual(output, torch.tensor([float(self.world_size)]))

        if self.rank == 0:
            # Only rank 0 joins, so the composed allreduces time out. This must
            # be the last op on pg.
            opts = c10d.ReduceScatterOptions()
            opts.timeout = timedelta(milliseconds=1)
            work = pg.reduce_scatter(
                [output], [[torch.ones(1)] * self.world_size], opts
            )
            # Gloo reports either the op timeout or the resulting pair closure.
            with self.assertRaisesRegex(RuntimeError, "(Timed out|timeout)"):
                work.wait()
            self.assertEqual(
                WorkResult(work.get_future_result().wait()), WorkResult.COMM_ERROR
            )
            store.set("done", "1")
        else:
            store.wait(["done"])

    @requires_gloo()
    def test_barrier_implies_wait(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        # Kick off allreduce operations
        size = (100, 100)
        num = 16
        tensors = [torch.full(size, float(i)) for i in range(num)]
        for tensor in tensors:
            # Note: leak the returned work handle
            pg.allreduce(tensor)

        # Barrier should ensure all previous work has completed
        pg.barrier().get_future().wait()

        for i, tensor in enumerate(tensors):
            self.assertEqual(torch.full(size, float(i * self.world_size)), tensor)

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    @skipIfRocm(
        msg="CLR execution-lock busy wait, see https://github.com/ROCm/rocm-systems/issues/11678"
    )
    def test_block_current_stream_cuda(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )
        t = torch.zeros(10, device="cuda")
        work = pg.allreduce(t)
        work.block_current_stream()
        torch.cuda.current_stream().synchronize()

        work.wait()

    @requires_gloo()
    def test_send_recv_complex(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )
        # Generate the same random tensor
        torch.manual_seed(0)
        send_tensor = torch.rand(10, 10, dtype=torch.cfloat)
        if self.rank == 0:
            pg.send([send_tensor], 1, 0).wait()
        if self.rank == 1:
            recv_tensor = torch.rand(10, 10, dtype=torch.cfloat)
            pg.recv([recv_tensor], 0, 0).wait()
            self.assertEqual(send_tensor, recv_tensor)

    @requires_gloo()
    def test_alltoall_checks(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        t1 = torch.zeros([1], dtype=torch.float32)
        t2 = torch.zeros([1], dtype=torch.float64)
        t3 = torch.zeros([2], dtype=torch.float32)

        # Check input tensor list size does not match world size
        with self.assertRaisesRegex(
            RuntimeError, "input tensor list size.*does not match world size"
        ):
            pg.alltoall([t1] * self.world_size, [t1] * (self.world_size - 1))

        # Check output tensor list size does not match world size
        with self.assertRaisesRegex(
            RuntimeError, "output tensor list size.*does not match world size"
        ):
            pg.alltoall([t1] * (self.world_size - 1), [t1] * self.world_size)

        # Check invalid tensor type in inputs
        with self.assertRaisesRegex(RuntimeError, "invalid tensor type"):
            pg.alltoall([t1] * self.world_size, [t1, t2] + [t1] * (self.world_size - 2))

        # Check invalid tensor size in inputs
        with self.assertRaisesRegex(RuntimeError, "invalid tensor size"):
            pg.alltoall([t1] * self.world_size, [t1, t3] + [t1] * (self.world_size - 2))

        # Check invalid tensor type in outputs
        with self.assertRaisesRegex(RuntimeError, "invalid tensor type"):
            pg.alltoall([t1, t2] + [t1] * (self.world_size - 2), [t1] * self.world_size)

        # Check invalid tensor size in outputs
        with self.assertRaisesRegex(RuntimeError, "invalid tensor size"):
            pg.alltoall([t1, t3] + [t1] * (self.world_size - 2), [t1] * self.world_size)

        # Check input and output tensors must have the same type
        with self.assertRaisesRegex(
            RuntimeError, "input and output tensors must have the same type"
        ):
            pg.alltoall([t2] * self.world_size, [t1] * self.world_size)

        # Check input and output tensors must have the same size
        with self.assertRaisesRegex(
            RuntimeError, "input and output tensors must have the same size"
        ):
            pg.alltoall([t3] * self.world_size, [t1] * self.world_size)

    def _test_alltoall_basics(self, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        # Preallocate tensors for input/output
        # Each rank sends tensor with value equal to rank to each other rank
        input_tensors = [fn(torch.tensor([self.rank])) for _ in range(self.world_size)]
        output_tensors = [fn(torch.tensor([-1])) for _ in range(self.world_size)]

        # Perform all-to-all
        fut = pg.alltoall(output_tensors, input_tensors).get_future()
        fut.wait()

        # After alltoall, rank i should have received tensor with value j from rank j
        # in output_tensors[j]
        for i in range(self.world_size):
            self.assertEqual(torch.tensor([i]), output_tensors[i])

    @requires_gloo()
    def test_alltoall_basics(self):
        self._test_alltoall_basics(lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_alltoall_basics_cuda(self):
        self._test_alltoall_basics(lambda t: t.clone().cuda())

    def _test_alltoall_stress(self, inputs, fn):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts(threads=8)
        )

        outputs = [
            [fn(torch.tensor([-1])) for _ in range(self.world_size)]
            for _ in range(len(inputs))
        ]

        future_handles = []
        for i in range(len(inputs)):
            input_tensors = [fn(inputs[i][j]) for j in range(self.world_size)]
            fut = pg.alltoall(outputs[i], input_tensors).get_future()
            future_handles.append(fut)

        for i, future_handle in enumerate(future_handles):
            future_handle.wait()

            # Verify correctness: output_tensors[j] should contain the value
            # that rank j sent to this rank (self.rank) at position self.rank in rank j's input.
            # All ranks construct inputs[i] = [tensor([i * world_size + 0]), ..., tensor([i * world_size + world_size-1])]
            # So rank j sends inputs[i][self.rank] = tensor([i * world_size + self.rank]) to this rank.
            # This rank receives that in output_tensors[j].
            for j in range(self.world_size):
                expected_value = torch.tensor([i * self.world_size + self.rank])
                self.assertEqual(
                    expected_value,
                    outputs[i][j],
                    msg=(
                        lambda msg: f"{msg}\nMismatch in iteration {i:d} from rank {j:d}"
                    ),
                )

    @requires_gloo()
    def test_alltoall_stress(self):
        inputs = [
            [torch.tensor([i * self.world_size + j]) for j in range(self.world_size)]
            for i in range(1000)
        ]
        self._test_alltoall_stress(inputs, lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    @skipIfRocm(
        msg="CLR execution-lock busy wait, see https://github.com/ROCm/rocm-systems/issues/11678"
    )
    def test_alltoall_stress_cuda(self):
        inputs = [
            [torch.tensor([i * self.world_size + j]) for j in range(self.world_size)]
            for i in range(1000)
        ]
        self._test_alltoall_stress(inputs, lambda t: t.clone().cuda())

    def _test_alltoall_data_routing(self, fn):
        """
        Test that data routing is correct: rank i sends inputTensors[j]
        to rank j
        """
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        # Each rank sends unique values to every other rank
        # Rank i sends tensor with value (i * 100 + j) to rank j
        input_tensors = []
        for j in range(self.world_size):
            value = self.rank * 100 + j
            input_tensors.append(fn(torch.tensor([value], dtype=torch.float32)))

        output_tensors = [
            fn(torch.tensor([-1], dtype=torch.float32)) for _ in range(self.world_size)
        ]

        # Perform all-to-all
        fut = pg.alltoall(output_tensors, input_tensors).get_future()
        fut.wait()

        # Verify: rank i should receive tensor with value (j * 100 + i)
        # from rank j in output_tensors[j]
        for j in range(self.world_size):
            expected_value = j * 100 + self.rank
            actual_value = output_tensors[j].item()
            self.assertEqual(
                expected_value,
                actual_value,
                msg=(
                    lambda msg: f"{msg}\nRank {self.rank}: output_tensors[{j}] = "
                    f"{actual_value}, expected {expected_value}"
                ),
            )

    @requires_gloo()
    def test_alltoall_data_routing(self):
        self._test_alltoall_data_routing(lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_alltoall_data_routing_cuda(self):
        self._test_alltoall_data_routing(lambda t: t.clone().cuda())

    def _test_alltoall_multidim(self, fn):
        """Test alltoall with multi-dimensional tensors."""
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_gloo(
            store, self.rank, self.world_size, self.opts()
        )

        # Each rank sends a 3x4 tensor with unique values to each destination
        # Value pattern: rank * 1000 + dest * 100 + row * 10 + col
        input_tensors = []
        for dest in range(self.world_size):
            t = torch.zeros(3, 4, dtype=torch.float32)
            for row in range(3):
                for col in range(4):
                    t[row, col] = self.rank * 1000 + dest * 100 + row * 10 + col
            input_tensors.append(fn(t))

        output_tensors = [
            fn(torch.zeros(3, 4, dtype=torch.float32)) for _ in range(self.world_size)
        ]

        fut = pg.alltoall(output_tensors, input_tensors).get_future()
        fut.wait()

        # Verify: output_tensors[src] should contain what rank src sent to us
        for src in range(self.world_size):
            expected = torch.zeros(3, 4, dtype=torch.float32)
            for row in range(3):
                for col in range(4):
                    expected[row, col] = src * 1000 + self.rank * 100 + row * 10 + col
            self.assertEqual(expected, output_tensors[src].cpu())

    @requires_gloo()
    def test_alltoall_multidim(self):
        self._test_alltoall_multidim(lambda t: t.clone())

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_alltoall_multidim_cuda(self):
        self._test_alltoall_multidim(lambda t: t.clone().cuda())


instantiate_parametrized_tests(ProcessGroupGlooTest)


# Exercises reduce_scatter at a non-power-of-two world size.
class ProcessGroupGlooReduceScatterUnevenTest(MultiProcContinuousTest):
    world_size = 3

    @classmethod
    def backend_str(cls, device):
        return "gloo"

    @requires_gloo()
    def test_reduce_scatter_single(self):
        ws = self.world_size
        # Distinct per-element and per-rank values, so a chunk-ordering
        # mistake cannot hide.
        for op in (c10d.ReduceOp.SUM, c10d.ReduceOp.AVG):
            with self.subTest(op=op):
                input = torch.arange(ws * 4, dtype=torch.float32) + 100 * self.rank
                output = torch.empty(4)
                work = dist.reduce_scatter_single(output, input, op=op, async_op=True)
                work.wait()
                # Element j on rank r reduces global element r*4+j:
                # sum_p (r*4+j + 100p).
                base = ws * (ws - 1) * 50.0
                expect = torch.tensor(
                    [ws * (self.rank * 4 + j) + base for j in range(4)],
                    dtype=torch.float32,
                )
                if op == c10d.ReduceOp.AVG:
                    expect /= ws
                self.assertTrue(torch.allclose(output, expect))

                chunks = [
                    1000 * i + torch.arange(4, dtype=torch.float32) + 100 * self.rank
                    for i in range(ws)
                ]
                list_output = torch.empty(4)
                work = dist.reduce_scatter(list_output, chunks, op=op, async_op=True)
                work.wait()
                # Output element j on rank r sums chunks[r] across ranks.
                list_expect = torch.tensor(
                    [1000 * ws * self.rank + ws * j + base for j in range(4)],
                    dtype=torch.float32,
                )
                if op == c10d.ReduceOp.AVG:
                    list_expect /= ws
                self.assertTrue(torch.allclose(list_output, list_expect))


class ProcessGroupGlooReduceScatterTwoRankTest(MultiProcessTestCase):
    world_size = 2

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    @classmethod
    def backend_str(cls, device):
        return "gloo"

    @requires_gloo()
    def test_reduce_scatter_single_delayed_peer(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        input = torch.arange(ws * 4, dtype=torch.float32) + 10 * self.rank
        output = torch.empty(4)
        if self.rank == 0:
            work = dist.reduce_scatter_single(output, input, async_op=True)
            store.set("reduce_scatter_peer_ready", "1")
            work.wait()
        else:
            store.wait(["reduce_scatter_peer_ready"])
            dist.reduce_scatter_single(output, input)

        expected = (
            ws * torch.arange(ws * 4, dtype=torch.float32) + 10 * ws * (ws - 1) / 2
        ).chunk(ws)[self.rank]
        self.assertTrue(torch.equal(output, expected))

    @requires_gloo()
    def test_reduce_scatter_single_segmented(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        ws = self.world_size
        chunk_size = 2 * (4 * 1024 * 1024 // 4) + 7
        input = torch.arange(ws * chunk_size, dtype=torch.float32) + 100 * self.rank
        output = torch.empty(chunk_size, dtype=torch.float32)

        work = dist.reduce_scatter_single(output, input, async_op=True)
        work.wait()

        expected = (
            ws * torch.arange(ws * chunk_size, dtype=torch.float32)
            + 100 * ws * (ws - 1) / 2
        ).chunk(ws)[self.rank]
        self.assertTrue(torch.equal(output, expected))


class ProcessGroupGlooReduceScatterOneRankTest(MultiProcessTestCase):
    world_size = 1

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    @requires_gloo()
    def test_reduce_scatter_single_validates_reduce_op(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        input = torch.arange(4, dtype=torch.float32)
        output = torch.empty(4, dtype=torch.float32)

        with self.assertRaisesRegex(
            RuntimeError, "Cannot use ReduceOp.BAND with non-integral dtype"
        ):
            dist.reduce_scatter_single(output, input, op=c10d.ReduceOp.BAND).wait()

        dist.reduce_scatter_single(output, input)
        self.assertTrue(torch.equal(output, input))


class DistributedDataParallelTest(
    test_c10d_common.CommonDistributedDataParallelTest, MultiProcessTestCase
):
    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def _get_process_group(self):
        store = self._get_store()
        c10d.init_process_group(
            backend="gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        return c10d.distributed_c10d._get_default_group()

    def _test_gloo_backend(
        self, devices, device_ids, multi_device=False, gradient_as_bucket_view=False
    ):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        process_group = c10d.distributed_c10d._get_default_group()
        device = devices[-1]
        backend = process_group._get_backend(device)
        backend.create_device(interface=LOOPBACK)
        self._test_ddp_with_process_group(
            process_group, devices, device_ids, multi_device, gradient_as_bucket_view
        )

    @requires_gloo()
    def test_gloo_backend_cpu_module(self):
        self._test_gloo_backend([torch.device("cpu")], None)

    @requires_gloo()
    def test_gloo_backend_cpu_module_grad_is_view(self):
        self._test_gloo_backend(
            [torch.device("cpu")], None, gradient_as_bucket_view=True
        )

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_gloo_backend_1gpu_module_device_ids_integer_list(self):
        int_devices = gpus_for_rank(self.world_size)[self.rank][:1]
        devices = [torch.device("cuda:" + str(i)) for i in int_devices]
        self._test_gloo_backend(devices, int_devices)

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_gloo_backend_1gpu_module_device_ids_torch_device_list(self):
        int_devices = gpus_for_rank(self.world_size)[self.rank][:1]
        devices = [torch.device("cuda:" + str(i)) for i in int_devices]
        self._test_gloo_backend(devices, devices)

    @requires_gloo()
    @skip_if_lt_x_gpu(4)
    def test_gloo_backend_2gpu_module(self):
        int_devices = gpus_for_rank(self.world_size)[self.rank][:2]
        devices = [torch.device("cuda:" + str(i)) for i in int_devices]
        self._test_gloo_backend(devices, None, multi_device=True)

    @requires_gloo()
    @skip_if_lt_x_gpu(8)
    def test_gloo_backend_4gpu_module(self):
        int_devices = gpus_for_rank(self.world_size)[self.rank][:4]
        devices = [torch.device("cuda:" + str(i)) for i in int_devices]
        self._test_gloo_backend(devices, None, multi_device=True)

    def _test_global_local_unused_params_grad(
        self, gradient_as_bucket_view=False, static_graph=False
    ):
        """
        By simulating a multi-task training, this test is to make sure:
        1) DDP does not touch the grad of globally unused parameters.
        2) DDP does update the grad of locally unused parameters.
        """

        class GlobalLocalUnusedParamModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.t0 = Task()
                self.t1 = Task()
                self.task_unused = Task()

            def task_parameters(self):
                return (self.t0.p, self.t1.p, self.task_unused.p)

            def forward(self, x, rank):
                return self.t0(x) if rank == 0 else self.t1(x)

        def run_and_verify_grad(model):
            # Run forward
            output = model(8, self.rank)

            # The grads of all parameters should be None at this point.
            t0_p, t1_p, task_unused_p = model.module.task_parameters()
            self.assertIsNone(t0_p.grad)
            self.assertIsNone(t1_p.grad)
            self.assertIsNone(task_unused_p.grad)

            # Run backward
            output.mean().backward()

            # Now locally unused parameter should have grad updated on all ranks.
            # However the globally unused parameter should still have None grad.
            self.assertIsNotNone(t0_p.grad)
            self.assertIsNotNone(t1_p.grad)
            self.assertIsNone(task_unused_p.grad)

        process_group = self._get_process_group()

        # Test on CPU
        cpu_model = DistributedDataParallel(
            GlobalLocalUnusedParamModule().cpu(),
            process_group=process_group,
            find_unused_parameters=True,
            gradient_as_bucket_view=gradient_as_bucket_view,
            static_graph=static_graph,
        )
        run_and_verify_grad(cpu_model)

        # Test on GPU
        device_id = gpus_for_rank(self.world_size)[self.rank][0]
        gpu_model = DistributedDataParallel(
            GlobalLocalUnusedParamModule().to(device_id),
            device_ids=[device_id],
            process_group=process_group,
            find_unused_parameters=True,
            gradient_as_bucket_view=gradient_as_bucket_view,
            static_graph=static_graph,
        )
        run_and_verify_grad(gpu_model)

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_global_local_unused_params_grad(self):
        self._test_global_local_unused_params_grad()

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_global_local_unused_params_grad_with_grad_is_view(self):
        self._test_global_local_unused_params_grad(gradient_as_bucket_view=True)

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_global_local_unused_params_grad_with_static_graph(self):
        self._test_global_local_unused_params_grad(static_graph=True)

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_find_unused_parameters_when_unused_parameters_empty(self):
        """
        An empty unused_parameters array does not imply find_unused_parameters =
        false. This test makes sure that DDP allreduces unused parameters
        accordingly where the forward pass in some process uses all parameters.
        This unit test creates a module that uses all parameters in rank = 0, and
        has unused parameters in other ranks.
        """

        class FindUnusedParamModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.t0 = Task()
                self.t1 = Task()

            def task_parameters(self):
                return (self.t0.p, self.t1.p)

            def forward(self, x, rank):
                return self.t1(self.t0(x)) if rank == 0 else self.t1(x)

        def run_and_verify_grad(model):
            # Run forward
            output = model(8, self.rank)

            # The grads of all parameters should be None at this point.
            [self.assertIsNone(t_p.grad) for t_p in model.module.task_parameters()]

            # Run backward
            output.mean().backward()

            # Now locally unused parameter should have grad updated on all ranks.
            [self.assertIsNotNone(t_p.grad) for t_p in model.module.task_parameters()]

        process_group = self._get_process_group()

        # Test on CPU
        cpu_model = DistributedDataParallel(
            FindUnusedParamModule().cpu(),
            process_group=process_group,
            find_unused_parameters=True,
        )
        run_and_verify_grad(cpu_model)

        # Test on GPU
        device_id = gpus_for_rank(self.world_size)[self.rank][0]
        gpu_model = DistributedDataParallel(
            FindUnusedParamModule().to(device_id),
            device_ids=[device_id],
            process_group=process_group,
            find_unused_parameters=True,
        )
        run_and_verify_grad(gpu_model)

    @requires_gloo()
    def test_ignored_output(self):
        """
        Test that the output of a model can be ignored and that there is no
        implicit requirement that `backward` gets called.
        """
        process_group = self._get_process_group()

        class IgnoredOutput(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(2, 10, bias=False)
                self.fc2 = nn.Linear(10, 4, bias=False)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.relu(self.fc2(x))
                return F.softmax(x, dim=1)

        model = DistributedDataParallel(
            IgnoredOutput().float(),
            process_group=process_group,
        )

        batch_size = 4
        criterion = nn.CrossEntropyLoss()
        input = torch.rand([batch_size, 2], dtype=torch.float)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)])

        # Run a few iterations where we ignore the output.
        for _ in range(4):
            output = model(input)
            del output

        # Run a few iterations where we use the output.
        for _ in range(4):
            output = model(input)
            loss = criterion(output, target)
            loss.backward()

    @requires_gloo()
    def test_ignored_output_with_unused_parameters(self):
        """
        Test that the output of a model can be ignored and that there is no
        implicit requirement that `backward` gets called, if not all model
        parameters participated in computing the model output.
        """
        process_group = self._get_process_group()

        class IgnoredOutputWithUnusedParameters(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(2, 10, bias=False)
                self.fc2 = nn.Linear(10, 4, bias=False)
                self.fc3 = nn.Linear(4, 4, bias=False)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.relu(self.fc2(x))
                return F.softmax(x, dim=1)

        model = DistributedDataParallel(
            IgnoredOutputWithUnusedParameters().float(),
            process_group=process_group,
            find_unused_parameters=True,
        )

        batch_size = 4
        criterion = nn.CrossEntropyLoss()
        input = torch.rand([batch_size, 2], dtype=torch.float)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)])

        # Run a few iterations where we ignore the output.
        for _ in range(4):
            output = model(input)
            del output

        # Run a few iterations where we use the output.
        for _ in range(4):
            output = model(input)
            loss = criterion(output, target)
            loss.backward()

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_ignored_sharded_tensor(self):
        class MyModule(nn.Module):
            def __init__(self, shard_tensor: ShardedTensor) -> None:
                super().__init__()
                self.fc1 = nn.Linear(2, 10, bias=False)
                self.st = nn.Parameter(shard_tensor)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.relu(self.fc1(x))
                return F.softmax(x, dim=1)

        pg = dist.init_process_group(
            "gloo",
            init_method=f"file://{self.file_name}",
            world_size=self.world_size,
            rank=self.rank,
        )
        device = torch.device(f"cuda:{self.rank}")
        local_shard_metadata = ShardMetadata(
            shard_offsets=[(self.rank % 2) * 5, 0],
            shard_sizes=[5, 10],
            placement=f"rank:{self.rank}/cuda:{self.rank}",
        )
        local_shards = [Shard(torch.randn(5, 10, device=device), local_shard_metadata)]
        st = init_from_local_shards(local_shards, [10, 10])
        m = MyModule(st)
        DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
            module=m, params_and_buffers_to_ignore={"st"}
        )
        # test to make DDP constructor will not fail when module includes a ShardedTensor when ignored
        DistributedDataParallel(
            m,
            device_ids=[device] if device.type == "gpu" else None,
            process_group=pg,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
            static_graph=True,
        )

    def _run_and_verify_sparse_gradients(self, vanilla_model, ddp_model):
        mult = 2
        batch_size = mult * self.world_size
        criterion = nn.CrossEntropyLoss()
        input = torch.randint(0, 10, [batch_size, 2])
        target = torch.randint(0, 10, [batch_size])

        # Run with entire batch against single process version
        criterion(vanilla_model(input), target).backward()

        # Run with partial batch against multi process version
        partial_input = input.split(mult)[self.rank]
        partial_target = target.split(mult)[self.rank]
        criterion(ddp_model(partial_input), partial_target).backward()

        # Check that the gradients are sparse and identical
        vanilla_parameter = next(vanilla_model.parameters())
        ddp_parameter = next(ddp_model.parameters())
        self.assertEqual(
            vanilla_parameter.grad.coalesce(), ddp_parameter.grad.coalesce()
        )

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_save_load_checkpoint(self):
        dist.init_process_group(
            "gloo",
            init_method=f"file://{self.file_name}",
            world_size=self.world_size,
            rank=self.rank,
        )

        class TestModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(2, 10, bias=False)
                self.fc2 = nn.Linear(10, 4, bias=False)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.relu(self.fc2(x))
                return F.softmax(x, dim=1)

        def train_loop(model, optimizer, iterations):
            for _ in range(iterations):
                optimizer.zero_grad()
                output = model(input)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

        device_id = gpus_for_rank(self.world_size)[self.rank][0]

        model_withload = TestModel().float().to(device_id)
        model_withoutload = TestModel().float().to(device_id)

        ddp_withload = DistributedDataParallel(
            model_withload,
            device_ids=[device_id],
        )
        ddp_withoutload = DistributedDataParallel(
            model_withoutload,
            device_ids=[device_id],
        )

        # ensure that all the three models start with the same set of parameters. By default they are randomized on construction
        for p in ddp_withload.parameters():
            with torch.no_grad():
                p.zero_()
        for p in model_withload.parameters():
            with torch.no_grad():
                p.zero_()
        for p in ddp_withoutload.parameters():
            with torch.no_grad():
                p.zero_()

        batch_size = 4
        criterion = nn.CrossEntropyLoss()

        optimizer_withload = torch.optim.SGD(ddp_withload.parameters(), lr=0.001)
        optimizer_non_ddp_withload = torch.optim.SGD(
            model_withload.parameters(), lr=0.001
        )
        optimizer_withoutload = torch.optim.SGD(ddp_withoutload.parameters(), lr=0.001)

        input = torch.rand([batch_size, 2], dtype=torch.float).to(device_id)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)]).to(
            device_id
        )

        # run the model for 6 iterations, with a checkpoint in the middle
        train_loop(ddp_withload, optimizer_withload, 3)

        # zero out parameters of both DDP and non-DDP models and reload them from the DDP state dict.
        # Broadcast the serialized checkpoint instead of sharing a file, so that concurrent runs on
        # the same host cannot collide on a fixed path under the shared temp directory.
        if self.rank == 0:
            buffer = io.BytesIO()
            torch.save(ddp_withload.state_dict(), buffer)
            object_list = [buffer.getvalue()]
        else:
            object_list = [None]
        dist.broadcast_object_list(object_list)

        map_location = {"cuda:0": f"cuda:{self.rank:d}"}
        ddp_state_dict = torch.load(
            io.BytesIO(object_list[0]), map_location=map_location
        )

        for model in [ddp_withload, model_withload]:
            for p in model.parameters():
                with torch.no_grad():
                    p.zero_()
        ddp_withload.load_state_dict(ddp_state_dict)
        # the non-DDP model needs to first remove the prefix of "module." from the DDP state dict
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(
            ddp_state_dict, "module."
        )
        model_withload.load_state_dict(ddp_state_dict)

        train_loop(ddp_withload, optimizer_withload, 3)
        train_loop(model_withload, optimizer_non_ddp_withload, 3)

        # re-run the model with the same inputs for 6 iterations with no checkpoint
        train_loop(ddp_withoutload, optimizer_withoutload, 6)

        for p_withload, p_withoutload, p_non_ddp_withload in zip(
            ddp_withload.parameters(),
            ddp_withoutload.parameters(),
            model_withload.parameters(),
        ):
            self.assertEqual(p_withload, p_withoutload)
            self.assertEqual(p_non_ddp_withload, p_withoutload)

    def _test_sparse_gradients(
        self, gradient_as_bucket_view=False, batched_grad_copy=False
    ):
        process_group = self._get_process_group()

        # Ensure initialized weights and inputs are identical across processes
        torch.manual_seed(1337)

        vanilla_model = SparseGradientModule()
        ddp_model = DistributedDataParallel(
            copy.deepcopy(vanilla_model),
            process_group=process_group,
            gradient_as_bucket_view=gradient_as_bucket_view,
            batched_grad_copy=batched_grad_copy,
        )

        self._run_and_verify_sparse_gradients(vanilla_model, ddp_model)

    @requires_gloo()
    def test_sparse_gradients(self):
        self._test_sparse_gradients()

    @requires_gloo()
    def test_sparse_gradients_grad_is_view(self):
        self._test_sparse_gradients(gradient_as_bucket_view=True)

    @requires_gloo()
    def test_sparse_gradients_batched_grad_copy(self):
        self._test_sparse_gradients(batched_grad_copy=True)

    @requires_gloo()
    def test_sparse_gradients_grad_is_view_batched_grad_copy(self):
        self._test_sparse_gradients(
            gradient_as_bucket_view=True, batched_grad_copy=True
        )

    @requires_gloo()
    def test_static_graph_batched_grad_copy(self):
        """Test batched_grad_copy with static_graph (delay_all_reduce path)."""
        process_group = self._get_process_group()
        torch.manual_seed(42)

        vanilla_model = nn.Linear(2, 4, bias=False).double()
        model_bat = copy.deepcopy(vanilla_model)

        ddp_bat = DistributedDataParallel(
            model_bat,
            process_group=process_group,
            static_graph=True,
            batched_grad_copy=True,
        )

        opt_van = torch.optim.SGD(vanilla_model.parameters(), lr=0.01)
        opt_bat = torch.optim.SGD(ddp_bat.parameters(), lr=0.01)

        mult = 2
        # Run multiple iterations to cover both static_graph first iteration
        # (delay_all_reduce path) and subsequent iterations.
        for _ in range(3):
            batch_size = mult * self.world_size
            input = torch.rand(batch_size, 2, dtype=torch.double)

            # Vanilla model on full batch (mean normalizes by batch size,
            # matching DDP's allreduce averaging across ranks)
            opt_van.zero_grad(set_to_none=True)
            vanilla_model(input).mean().backward()

            # DDP model on partial batch — allreduce averages gradients
            partial_input = input.split(mult)[self.rank]
            opt_bat.zero_grad(set_to_none=True)
            ddp_bat(partial_input).mean().backward()

            for p_van, p_bat in zip(vanilla_model.parameters(), ddp_bat.parameters()):
                self.assertEqual(p_van.grad, p_bat.grad)

            opt_van.step()
            opt_bat.step()

        for p_van, p_bat in zip(vanilla_model.parameters(), ddp_bat.parameters()):
            self.assertEqual(p_van, p_bat)

    @requires_gloo()
    def test_ddp_comm_hook_future_passing_cpu(self):
        """
        This unit test verifies whether the Future object is passed properly.
        The callback function creates a Future object and sets a value to it.
        """
        store = c10d.FileStore(self.file_name, self.world_size)  # noqa: F841

        process_group = self._get_process_group()

        # Test on CPU
        cpu_model = DistributedDataParallel(
            ModuleForDdpCommHook().cpu(), process_group=process_group
        )

        # Register DDP Communication Hook
        cpu_model.register_comm_hook(None, self._simple_hook)

        # check whether the grads are equal to what then callback returns.
        # without the comm_hook, result would be 0.25 * torch.ones(2, 2).
        self._run_and_verify_hook(cpu_model, 8, 2 * torch.ones(2, 2))

    def _gpu_model_with_ddp_comm_hook(
        self, process_group, hook=None, gradient_as_bucket_view=False, state=None
    ):
        device_id = gpus_for_rank(self.world_size)[self.rank][0]
        gpu_model = DistributedDataParallel(
            ModuleForDdpCommHook().to(device_id),
            device_ids=[device_id],
            process_group=process_group,
            gradient_as_bucket_view=gradient_as_bucket_view,
        )

        # Register a DDP communication hook if any.
        if hook is not None:
            gpu_model.register_comm_hook(state, hook)

        return gpu_model

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_ddp_comm_hook_future_passing_gpu_gloo(self):
        """
        This unit test verifies whether the Future object is passed properly using gloo backend.
        The hook callback function creates a Future object and sets a value to it.
        """
        process_group = self._get_process_group()

        # Get GPU model with simple_hook registered.
        gpu_model = self._gpu_model_with_ddp_comm_hook(process_group, self._simple_hook)

        # check whether the grads are equal to what simple_hook's then callback returns.
        # without the comm_hook, result would be 0.25 * torch.ones(2, 2).
        self._run_and_verify_hook(gpu_model, 8, 2 * torch.ones(2, 2))

    @requires_gloo()
    def test_ddp_invalid_comm_hook_init(self):
        """
        This unit test makes sure that register_comm_hook properly checks the format
        of hook defined by user. The Python hook must be callable. This test also
        checks whether bucket annotation checked properly if defined.
        """
        process_group = self._get_process_group()

        model = DistributedDataParallel(
            ModuleForDdpCommHook(), process_group=process_group
        )

        with self.assertRaisesRegex(TypeError, "Communication hook must be callable."):
            model.register_comm_hook(state=None, hook=1)

        with self.assertRaisesRegex(
            ValueError, "bucket annotation should be dist.GradBucket."
        ):

            def comm_hook(
                state: object, bucket: int
            ) -> torch.futures.Future[torch.Tensor]:
                return torch.futures.Future()

            model.register_comm_hook(state=None, hook=comm_hook)

    @requires_gloo()
    def test_ddp_invalid_comm_hook_return_type(self):
        """
        This test checks whether return annotation checked properly if defined. It also
        checks whether an internal error is thrown if return type is incorrect and user
        hasn't specified any return type annotation.
        """
        process_group = self._get_process_group()

        model = DistributedDataParallel(
            ModuleForDdpCommHook(), process_group=process_group
        )

        expected_err = (
            "Communication hook: return annotation should be torch.futures.Future"
        )
        with self.assertRaisesRegex(
            ValueError,
            expected_err,
        ):

            def comm_hook(state: object, bucket: dist.GradBucket) -> int:
                return torch.futures.Future()

            model.register_comm_hook(state=None, hook=comm_hook)

        verify_ddp_error_logged(model, expected_err)

        with self.assertRaisesRegex(
            RuntimeError,
            "callback must return a torch.futures.Future object, but got",
        ):

            def comm_hook(state: object, bucket: dist.GradBucket):
                return 1

            model.register_comm_hook(state=None, hook=comm_hook)

            # Run forward
            output = model(8, self.rank)

            # Run backward
            output.mean().backward()

    @requires_gloo()
    def test_ddp_comm_hook_register_just_once(self):
        """
        DDP communication hook can only be registered once. This test validates whether
        the error is thrown properly when register_comm_hook is called more than once.
        """
        process_group = self._get_process_group()

        model = DistributedDataParallel(
            ModuleForDdpCommHook(), process_group=process_group
        )

        def dummy_hook(state, bucket):
            fut = torch.futures.Future()
            fut.set_result([bucket.buffer()])
            return fut

        model.register_comm_hook(None, dummy_hook)

        with self.assertRaisesRegex(
            RuntimeError,
            "register_comm_hook or register_builtin_comm_hook can only be called once.",
        ):
            model.register_comm_hook(None, dummy_hook)

    @requires_gloo()
    def test_ddp_comm_hook_sparse_gradients(self):
        """
        Runs "test_sparse_gradients" unit test with DDP communication hook. We define a
        simple hook that does allreduce and works with gloo backend for this test.
        """
        process_group = self._get_process_group()

        # Ensure initialized weights and inputs are identical across processes
        torch.manual_seed(1337)

        vanilla_model = SparseGradientModule()
        ddp_model = DistributedDataParallel(
            copy.deepcopy(vanilla_model),
            process_group=process_group,
        )

        def allreduce_hook_gloo(
            state: object, bucket: dist.GradBucket
        ) -> torch.futures.Future[torch.Tensor]:
            def div_by_world_size(fut):
                # Divide the result by 2 * world_size.
                return fut.wait()[0] / self.world_size

            # Prepare allreduced grad bucket tensors by running an async work.
            fut = process_group.allreduce([bucket.buffer()]).get_future()
            return fut.then(div_by_world_size)

        ddp_model.register_comm_hook(None, allreduce_hook_gloo)

        self._run_and_verify_sparse_gradients(vanilla_model, ddp_model)

    @requires_gloo()
    def test_ddp_complex_params(self):
        process_group = self._get_process_group()
        N, C, H, W = 1, 16, 64, 64
        ddp_model = DistributedDataParallel(
            FFTModel(hin=H, win=W, n_features=C),
            process_group=process_group,
        )
        optimizer = torch.optim.Adam(ddp_model.parameters(), lr=0.001)

        inp = torch.ones((N, C, H, W), dtype=torch.float32)

        # train step
        out = ddp_model(inp)
        loss = torch.sum(out)
        loss.backward()
        optimizer.step()


class ReducerModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, 10, bias=False)
        self.fc2 = nn.Linear(10, 4, bias=False)
        self.fc3 = nn.Linear(4, 4, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x, use_fc3=True):
        x = self.relu(self.fc1(x)).float()
        x = self.relu(self.fc2(x)).float()
        if use_fc3:
            x = self.fc3(x).float()
        return F.softmax(x, dim=1)


class ReducerTest(TestCase):
    def setUp(self):
        super().setUp()
        with tempfile.NamedTemporaryFile(delete=False) as f:
            self.file = f
        world_size = 1
        self.store = c10d.FileStore(self.file.name, world_size)
        c10d.init_process_group(
            backend="gloo", store=self.store, rank=0, world_size=world_size
        )
        self.process_group = c10d.distributed_c10d._get_default_group()

    def tearDown(self):
        c10d.destroy_process_group()
        try:
            os.remove(self.file.name)
        except OSError as e:
            print(str(e))

    @requires_gloo()
    def test_single_dtype_single_bucket(self):
        model = ReducerModule()
        parameters = list(model.parameters())
        buckets = [list(range(len(parameters)))]
        dist.Reducer(
            parameters, buckets, [dist._DEFAULT_FIRST_BUCKET_BYTES], self.process_group
        )

    def _create_mixed_precision_model(self):
        model = ReducerModule()
        model.float()
        model.fc1.double()
        return model

    @requires_gloo()
    def test_multi_dtype_single_bucket(self):
        model = self._create_mixed_precision_model()

        # Raise if there are multiple types per bucket.
        # In this case we create one bucket for all parameters.
        with self.assertRaises(RuntimeError):
            parameters = list(model.parameters())
            buckets = [list(range(len(parameters)))]
            dist.Reducer(
                parameters,
                buckets,
                [dist._DEFAULT_FIRST_BUCKET_BYTES],
                self.process_group,
            )

    @requires_gloo()
    def test_multi_dtype_multi_bucket(self):
        model = self._create_mixed_precision_model()
        parameters = list(model.parameters())
        group_by_dtype = groupby(
            range(len(parameters)), key=lambda i: parameters[i].dtype
        )
        buckets = [list(indices) for _, indices in group_by_dtype]
        dist.Reducer(
            parameters,
            buckets,
            [dist._DEFAULT_FIRST_BUCKET_BYTES for _ in buckets],
            self.process_group,
        )

    def _create_reducer_for_models(self, models, find_unused_parameters=False):
        self.assertEqual(len(models), 1)
        parameters = list(models[0].parameters())
        group_by_dtype = groupby(
            range(len(parameters)), key=lambda i: parameters[i].dtype
        )
        buckets = [list(indices) for _, indices in group_by_dtype]
        return dist.Reducer(
            parameters,
            buckets,
            [dist._DEFAULT_FIRST_BUCKET_BYTES for _ in range(len(buckets))],
            self.process_group,
            find_unused_parameters=find_unused_parameters,
        )

    @requires_gloo()
    def test_forward_backward(self):
        batch_size = 10
        model = self._create_mixed_precision_model()
        reducer = self._create_reducer_for_models([model])
        reducer.prepare_for_forward()
        loss = nn.CrossEntropyLoss()
        input = torch.rand([batch_size, 2], dtype=torch.double)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)])
        output = loss(model(input), target)
        reducer.prepare_for_backward(output)
        output.backward()

    @requires_gloo()
    def test_forward_backward_unused_parameters(self):
        batch_size = 10
        model = self._create_mixed_precision_model()
        reducer = self._create_reducer_for_models([model], find_unused_parameters=True)
        reducer.prepare_for_forward()
        loss = nn.CrossEntropyLoss()
        input = torch.rand([batch_size, 2], dtype=torch.double)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)])
        output = loss(model(input, use_fc3=False), target)

        # Check that the grad of fc3 is not set.
        self.assertEqual(None, model.fc3.weight.grad)

        # Compute and accumulate gradients.
        reducer.prepare_for_backward(output)
        output.backward()

        # The reducer will have marked the grad of fc3 as ready, because
        # it doesn't show up in the autograd graph of `output`. Since fc3.weight
        # is considered being globally unused, it will be kept untouched as None.
        self.assertEqual(None, model.fc3.weight.grad)

    @requires_gloo()
    def test_forward_backward_optimizer(self):
        batch_size = 10
        model = self._create_mixed_precision_model()
        reducer = self._create_reducer_for_models([model], find_unused_parameters=True)
        reducer.prepare_for_forward()
        loss = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters())
        for i in range(3):
            input = torch.rand([batch_size, 2], dtype=torch.double)
            target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)])

            # The `zero_grad` function calls `detach_` and `zero_` on the grad
            # tensors of model parameters. If we tried to set the grad tensors
            # to a view of the reducer's bucket tensors, this would blow up.
            optimizer.zero_grad()

            # Unused parameter only in the first iteration.
            output = loss(model(input, use_fc3=(i > 0)), target)
            reducer.prepare_for_backward(output)
            output.backward()
            optimizer.step()

    def _create_reducer(
        self,
        model,
        find_unused_parameters=False,
        gradient_as_bucket_view=False,
        batched_grad_copy=False,
    ):
        parameters = list(model.parameters())
        group_by_dtype = groupby(
            range(len(parameters)), key=lambda i: parameters[i].dtype
        )
        buckets = [list(indices) for _, indices in group_by_dtype]
        return dist.Reducer(
            parameters,
            buckets,
            [dist._DEFAULT_FIRST_BUCKET_BYTES for _ in range(len(buckets))],
            self.process_group,
            find_unused_parameters=find_unused_parameters,
            gradient_as_bucket_view=gradient_as_bucket_view,
            batched_grad_copy=batched_grad_copy,
        )

    def _run_forward_backward(self, model, reducer, batch_size=10):
        """Run one forward+backward pass, return loss."""
        loss_fn = nn.CrossEntropyLoss()
        input = torch.rand([batch_size, 2], dtype=torch.double)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)])
        output = loss_fn(model(input), target)
        reducer.prepare_for_backward(output)
        output.backward()
        return output

    @requires_gloo()
    def test_batched_grad_copy_basic(self):
        """Verify batched_grad_copy uses _foreach_copy_ and produces grads."""
        model = self._create_mixed_precision_model()
        reducer = self._create_reducer(model, batched_grad_copy=True)
        reducer.prepare_for_forward()

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
        ) as prof:
            self._run_forward_backward(model, reducer)

        events = [e.key for e in prof.key_averages()]
        self.assertIn("aten::_foreach_copy_", events)
        # mul_out is the per-param copy+div — should NOT appear when batched
        self.assertNotIn("torch::distributed::reducer::mul_out", events)

        for p in model.parameters():
            if p.grad is not None:
                self.assertFalse(torch.all(p.grad == 0))

    @requires_gloo()
    def test_batched_grad_copy_matches_default(self):
        """Verify grads are numerically identical with and without batching."""
        torch.manual_seed(42)
        model_ref = self._create_mixed_precision_model()
        model_bat = copy.deepcopy(model_ref)

        input = torch.rand([10, 2], dtype=torch.double)
        target = torch.LongTensor([random.randrange(4) for _ in range(10)])
        loss_fn = nn.CrossEntropyLoss()

        # Reference: no batching
        reducer_ref = self._create_reducer(model_ref)
        reducer_ref.prepare_for_forward()
        out_ref = loss_fn(model_ref(input), target)
        reducer_ref.prepare_for_backward(out_ref)
        out_ref.backward()

        # Batched
        reducer_bat = self._create_reducer(model_bat, batched_grad_copy=True)
        reducer_bat.prepare_for_forward()
        out_bat = loss_fn(model_bat(input), target)
        reducer_bat.prepare_for_backward(out_bat)
        out_bat.backward()

        for p_ref, p_bat in zip(model_ref.parameters(), model_bat.parameters()):
            self.assertEqual(p_ref.grad, p_bat.grad)

    @requires_gloo()
    def test_batched_grad_copy_with_set_to_none(self):
        """Multi-iteration with set_to_none=True — the primary use case."""
        torch.manual_seed(42)
        model_ref = self._create_mixed_precision_model()
        model_bat = copy.deepcopy(model_ref)

        opt_ref = torch.optim.SGD(model_ref.parameters(), lr=0.01)
        opt_bat = torch.optim.SGD(model_bat.parameters(), lr=0.01)

        reducer_ref = self._create_reducer(model_ref)
        reducer_bat = self._create_reducer(model_bat, batched_grad_copy=True)
        loss_fn = nn.CrossEntropyLoss()

        for i in range(3):
            input = torch.rand([10, 2], dtype=torch.double)
            target = torch.LongTensor([random.randrange(4) for _ in range(10)])

            # set_to_none=True is the default
            opt_ref.zero_grad(set_to_none=True)
            opt_bat.zero_grad(set_to_none=True)

            reducer_ref.prepare_for_forward()
            out_ref = loss_fn(model_ref(input), target)
            reducer_ref.prepare_for_backward(out_ref)
            out_ref.backward()

            reducer_bat.prepare_for_forward()
            out_bat = loss_fn(model_bat(input), target)
            reducer_bat.prepare_for_backward(out_bat)
            out_bat.backward()

            for p_ref, p_bat in zip(model_ref.parameters(), model_bat.parameters()):
                self.assertEqual(p_ref.grad, p_bat.grad)

            opt_ref.step()
            opt_bat.step()

        # Params should be identical after training
        for p_ref, p_bat in zip(model_ref.parameters(), model_bat.parameters()):
            self.assertEqual(p_ref, p_bat)

    @requires_gloo()
    def test_batched_grad_copy_with_bucket_view(self):
        """Test batched_grad_copy + gradient_as_bucket_view (alias path)."""
        torch.manual_seed(42)
        model_ref = self._create_mixed_precision_model()
        model_bat = copy.deepcopy(model_ref)

        opt_ref = torch.optim.SGD(model_ref.parameters(), lr=0.01)
        opt_bat = torch.optim.SGD(model_bat.parameters(), lr=0.01)

        reducer_ref = self._create_reducer(model_ref, gradient_as_bucket_view=True)
        reducer_bat = self._create_reducer(
            model_bat,
            gradient_as_bucket_view=True,
            batched_grad_copy=True,
        )
        loss_fn = nn.CrossEntropyLoss()

        for i in range(3):
            input = torch.rand([10, 2], dtype=torch.double)
            target = torch.LongTensor([random.randrange(4) for _ in range(10)])

            # First iteration: grads undefined (set_to_none default).
            # Subsequent iterations: grads alias bucket views.
            opt_ref.zero_grad(set_to_none=True)
            opt_bat.zero_grad(set_to_none=True)

            reducer_ref.prepare_for_forward()
            out_ref = loss_fn(model_ref(input), target)
            reducer_ref.prepare_for_backward(out_ref)
            out_ref.backward()

            reducer_bat.prepare_for_forward()
            out_bat = loss_fn(model_bat(input), target)
            reducer_bat.prepare_for_backward(out_bat)
            out_bat.backward()

            for p_ref, p_bat in zip(model_ref.parameters(), model_bat.parameters()):
                self.assertEqual(p_ref.grad, p_bat.grad)

            opt_ref.step()
            opt_bat.step()

        for p_ref, p_bat in zip(model_ref.parameters(), model_bat.parameters()):
            self.assertEqual(p_ref, p_bat)

    @requires_gloo()
    def test_batched_grad_copy_with_unused_parameters(self):
        """Test batched_grad_copy + find_unused_parameters with fc3 unused."""
        torch.manual_seed(42)
        model_ref = self._create_mixed_precision_model()
        model_bat = copy.deepcopy(model_ref)

        reducer_ref = self._create_reducer(model_ref, find_unused_parameters=True)
        reducer_bat = self._create_reducer(
            model_bat, find_unused_parameters=True, batched_grad_copy=True
        )
        loss_fn = nn.CrossEntropyLoss()

        input = torch.rand([10, 2], dtype=torch.double)
        target = torch.LongTensor([random.randrange(4) for _ in range(10)])

        reducer_ref.prepare_for_forward()
        out_ref = loss_fn(model_ref(input, use_fc3=False), target)
        reducer_ref.prepare_for_backward(out_ref)
        out_ref.backward()

        reducer_bat.prepare_for_forward()
        out_bat = loss_fn(model_bat(input, use_fc3=False), target)
        reducer_bat.prepare_for_backward(out_bat)
        out_bat.backward()

        # fc3 is unused — its grad should remain None in both cases
        self.assertIsNone(model_ref.fc3.weight.grad)
        self.assertIsNone(model_bat.fc3.weight.grad)

        # Used parameters should have identical grads
        for (name_ref, p_ref), (name_bat, p_bat) in zip(
            model_ref.named_parameters(), model_bat.named_parameters()
        ):
            if p_ref.grad is not None:
                self.assertEqual(p_ref.grad, p_bat.grad, msg=name_ref)

    @requires_gloo()
    def test_batched_grad_copy_with_create_graph(self):
        """batched_grad_copy falls back to non-batched path with create_graph=True."""
        torch.manual_seed(42)

        # Run with batched_grad_copy=False (reference)
        model_ref = self._create_mixed_precision_model()
        reducer_ref = self._create_reducer(model_ref)
        loss_fn = nn.CrossEntropyLoss()
        input = torch.rand([10, 2], dtype=torch.double)
        target = torch.LongTensor([random.randrange(4) for _ in range(10)])

        reducer_ref.prepare_for_forward()
        out_ref = loss_fn(model_ref(input), target)
        reducer_ref.prepare_for_backward(out_ref)
        ref_error = None
        try:
            out_ref.backward(create_graph=True)
        except RuntimeError as e:
            ref_error = str(e)

        # Run with batched_grad_copy=True — should fall back to same path
        torch.manual_seed(42)
        model_bat = self._create_mixed_precision_model()
        reducer_bat = self._create_reducer(model_bat, batched_grad_copy=True)

        reducer_bat.prepare_for_forward()
        out_bat = loss_fn(model_bat(input), target)
        reducer_bat.prepare_for_backward(out_bat)
        bat_error = None
        try:
            out_bat.backward(create_graph=True)
        except RuntimeError as e:
            bat_error = str(e)

        # Both should behave identically (either both succeed or both fail)
        self.assertEqual(ref_error, bat_error)

    @requires_gloo()
    def test_batched_grad_copy_with_comm_hook(self):
        """batched_grad_copy works correctly when a comm_hook is registered."""
        torch.manual_seed(42)
        model_ref = self._create_mixed_precision_model()
        model_bat = copy.deepcopy(model_ref)

        reducer_ref = self._create_reducer(model_ref)
        reducer_bat = self._create_reducer(model_bat, batched_grad_copy=True)

        # A simple comm hook that just allreduces and divides by world_size.
        def simple_hook(state, bucket):
            fut = torch.futures.Future()
            fut.set_result(bucket.buffer() / state)
            return fut

        world_size = 1  # single-process test
        dist._register_comm_hook(reducer_ref, world_size, simple_hook)
        dist._register_comm_hook(reducer_bat, world_size, simple_hook)

        loss_fn = nn.CrossEntropyLoss()
        input = torch.rand([10, 2], dtype=torch.double)
        target = torch.LongTensor([random.randrange(4) for _ in range(10)])

        reducer_ref.prepare_for_forward()
        out_ref = loss_fn(model_ref(input), target)
        reducer_ref.prepare_for_backward(out_ref)
        out_ref.backward()

        reducer_bat.prepare_for_forward()
        out_bat = loss_fn(model_bat(input), target)
        reducer_bat.prepare_for_backward(out_bat)
        out_bat.backward()

        for p_ref, p_bat in zip(model_ref.parameters(), model_bat.parameters()):
            self.assertEqual(p_ref.grad, p_bat.grad)

    @requires_gloo()
    def test_batched_grad_copy_batches_copy_out(self):
        """batched_grad_copy also batches the bucket-to-grad copy-out."""
        model = self._create_mixed_precision_model()

        # Without batching: one copy_bucket_to_grad record per parameter.
        reducer_ref = self._create_reducer(model)
        reducer_ref.prepare_for_forward()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
        ) as prof_ref:
            self._run_forward_backward(model, reducer_ref)
        ref_events = [e.key for e in prof_ref.key_averages()]
        self.assertIn("torch.distributed.ddp.reducer::copy_bucket_to_grad", ref_events)

        # With batching: the per-parameter copy-out is replaced by a single
        # batched _foreach_copy_ per bucket.
        model_bat = copy.deepcopy(model)
        reducer_bat = self._create_reducer(model_bat, batched_grad_copy=True)
        reducer_bat.prepare_for_forward()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
        ) as prof_bat:
            self._run_forward_backward(model_bat, reducer_bat)
        bat_events = [e.key for e in prof_bat.key_averages()]
        self.assertNotIn(
            "torch.distributed.ddp.reducer::copy_bucket_to_grad", bat_events
        )
        self.assertIn(
            "torch.distributed.ddp.reducer::copy_bucket_to_grad_batched",
            bat_events,
        )


@skip_if_win32()
class ProcessGroupGlooLazyInitTest(ProcessGroupGlooTest):
    lazy_init = True

    def setUp(self):
        os.environ["TORCH_GLOO_LAZY_INIT"] = "1"
        super().setUp()

    def tearDown(self) -> None:
        del os.environ["TORCH_GLOO_LAZY_INIT"]
        return super().tearDown()


class CommTest(test_c10d_common.AbstractCommTest, MultiProcessTestCase):
    @property
    def device(self):
        return "cpu"

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def _test_broadcast_coalesced(self, process_group, device, root_rank):
        half = torch.float16

        # No support for float16 for CPU tensors
        if device == torch.device("cpu"):
            half = torch.float32

        target = torch.arange(60, dtype=half, device=device).chunk(5)
        target += torch.arange(60, dtype=torch.float32, device=device).chunk(5)
        target += torch.arange(60, dtype=half, device=device).chunk(5)
        target += torch.arange(60, dtype=torch.float64, device=device).chunk(5)
        target += torch.arange(60, dtype=half, device=device).chunk(5)
        target += torch.arange(60, dtype=torch.float32, device=device).chunk(5)

        # The tensors to pass to broadcast are identical to the target
        # only on the process that is the root of the broadcast.
        if self.rank == root_rank:
            tensors = [tensor.clone() for tensor in target]
        else:
            tensors = [torch.zeros_like(tensor) for tensor in target]

        if self.rank != root_rank:
            self.assertNotEqual(tensors, target)

        c10d._broadcast_coalesced(
            process_group, tensors, buffer_size=256, src=root_rank
        )

        if self.rank != root_rank:
            self.assertEqual(tensors, target)

    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_broadcast_coalesced_gloo_cuda(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        process_group = c10d.distributed_c10d._get_default_group()
        device = torch.device(f"cuda:{self.rank:d}")
        backend = process_group._get_backend(device)
        backend.create_device(interface=LOOPBACK)
        ranks = list(range(self.world_size))
        for root_rank in ranks:
            self._test_broadcast_coalesced(process_group, device, root_rank)

    @requires_gloo()
    def test_broadcast_coalesced_gloo_cpu(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        process_group = c10d.distributed_c10d._get_default_group()
        device = torch.device("cpu")
        backend = process_group._get_backend(device)
        backend.create_device(interface=LOOPBACK)
        ranks = list(range(self.world_size))
        for root_rank in ranks:
            self._test_broadcast_coalesced(process_group, device, root_rank)

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_gloo_warn_not_in_group(self):
        self._test_warn_not_in_group(backend="gloo")

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_gloo_rank_membership(self):
        self._test_rank_membership(backend="gloo")

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_tensor_dtype_mismatch(self):
        self._test_tensor_dtype_mismatch(backend="gloo")

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_tensor_dtype_complex(self):
        self._test_tensor_dtype_complex(backend="gloo")

    @requires_gloo()
    def test_bool_tensors(self):
        self._test_bool_tensors(backend="gloo")

    @requires_gloo()
    def test_split_group_does_not_alias_parent_options(self):
        # Regression test: ProcessGroup::splitGroup used to hand the parent
        # backend's live Options object to the child, so a split rewrote the
        # parent's group_name/timeout and ProcessGroupGloo::split overwrote the
        # parent's global_ranks_in_group with the child's ranks. The parent's
        # next split then indexed that subgroup-sized vector out of bounds.
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=111),
        )
        pg = c10d.distributed_c10d._get_default_group()
        cpu = torch.device("cpu")
        parent_options = pg._get_backend(cpu).options
        parent_group_name = parent_options.group_name

        half = self.world_size // 2
        halves = (
            list(range(half))
            if self.rank < half
            else list(range(half, self.world_size))
        )
        child = pg.split_group(
            halves, timeout=timedelta(seconds=222), group_name=f"halves{halves}"
        )
        child_options = child._get_backend(cpu).options
        self.assertIsNot(child_options, parent_options)
        self.assertEqual(parent_options.group_name, parent_group_name)
        self.assertEqual(parent_options._timeout, timedelta(seconds=111))
        self.assertEqual(parent_options.global_ranks_in_group, [])
        self.assertEqual(child_options._timeout, timedelta(seconds=222))
        self.assertEqual(child_options.global_ranks_in_group, halves)

        # A second split of the same parent must still see the world's ranks.
        parity = [r for r in range(self.world_size) if r % 2 == self.rank % 2]
        second = pg.split_group(
            parity, timeout=timedelta(seconds=333), group_name=f"parity{parity}"
        )
        self.assertEqual(second._get_backend(cpu).options.global_ranks_in_group, parity)

        c10d.destroy_process_group()

    @requires_gloo()
    def test_split_group_keeps_gloo_options(self):
        # A CPU-only Gloo parent selects its CPU backend without requiring a
        # bound accelerator, and each child keeps independently cloned options.
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        ranks = list(range(self.world_size))
        child = c10d.split_group(split_ranks=[ranks], timeout=timedelta(seconds=222))
        options = child._get_backend(torch.device("cpu")).options
        self.assertEqual(options._timeout, timedelta(seconds=222))
        self.assertEqual(options.group_name, child.group_name)
        self.assertEqual(options.global_ranks_in_group, ranks)
        value = torch.tensor(float(self.rank + 1))
        c10d.all_reduce(value, group=child)
        self.assertEqual(value, torch.tensor(float(sum(rank + 1 for rank in ranks))))
        c10d.destroy_process_group()

    @requires_gloo()
    def test_split_group_rejects_encryption_psk(self):
        # Only NCCL backends consume encryption_psk; other parents must not
        # silently drop it.
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        ranks = list(range(self.world_size))
        with self.assertRaisesRegex(ValueError, "encryption_psk is not supported"):
            c10d.split_group(
                split_ranks=[ranks],
                pg_options=SimpleNamespace(encryption_psk="secret"),
            )
        c10d.destroy_process_group()


class GlooProcessGroupWithDispatchedCollectivesTests(
    test_c10d_common.ProcessGroupWithDispatchedCollectivesTests
):
    @requires_gloo()
    def test_collectives(self):
        self._test_collectives(backend="gloo")

    @requires_gloo()
    def test_allreduce_coalesced(self):
        self._test_allreduce_coalesced(backend="gloo")

    @requires_gloo()
    def test_all_to_all_single(self):
        self._test_all_to_all_single(backend="gloo")

    @requires_gloo()
    def test_allgather_coalesced(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "gloo",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        input_tensor = torch.ones(10, 10, dtype=torch.float32)
        output_tensor_list = [torch.zeros_like(input_tensor)]
        dist.all_gather_coalesced([output_tensor_list], [input_tensor])
        self.assertEqual(output_tensor_list, [input_tensor])

    @requires_gloo()
    def test_monitored_barrier(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "gloo",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        dist.monitored_barrier()


class LargeCommTest(test_c10d_common.AbstractLargeCommTest, MultiProcessTestCase):
    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def device(self):
        return torch.device("cpu")

    @requires_gloo()
    def test_new_group_local_sync(self):
        self._test_new_group_local_sync(backend="gloo")

    @requires_gloo()
    def test_new_group_local_sync_sanity_check(self):
        self._test_new_group_local_sync_sanity_check(backend="gloo")

    @requires_gloo()
    def test_new_group_local_sync_duplicate_pg(self):
        self._test_new_group_local_sync_duplicate_pg(backend="gloo")

    @requires_gloo()
    def test_new_group_ordered(self):
        self._test_new_group_ordered(backend="gloo")


if __name__ == "__main__":
    if torch.cuda._initialized:
        raise AssertionError(
            "test_distributed must not have initialized CUDA context on main process"
        )

    run_tests()
