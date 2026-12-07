# Owner(s): ["oncall: distributed"]

import itertools
import sys
import unittest
import time
import torch
import torch.distributed as dist


if not dist.is_available():
    print("distributed package not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from c10d_backend_common import (
    C10D_BACKENDS,
    C10dBackendTest,
    C10dBackendTestContinuous,
    instantiate_backend_tests,
    skip_unsupported,
)

from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_distributed import MultiProcContinuousTest
from torch.testing._internal.common_utils import parametrize, run_tests


ASYNC_OPS = (False, True)
COUNTS = (0, 4)
FLOAT_REDUCE_OPS = (
    dist.ReduceOp.SUM,
    dist.ReduceOp.PRODUCT,
    dist.ReduceOp.MIN,
    dist.ReduceOp.MAX,
    dist.ReduceOp.AVG,
)
INTEGER_REDUCE_OPS = (
    dist.ReduceOp.SUM,
    dist.ReduceOp.PRODUCT,
    dist.ReduceOp.MIN,
    dist.ReduceOp.MAX,
    dist.ReduceOp.BAND,
    dist.ReduceOp.BOR,
    dist.ReduceOp.BXOR,
)


class CollectivesTestMixin:
    def _value(self, rank, dtype):
        if dtype == torch.bool:
            return bool(rank % 2)
        return rank + 1

    def _tensor(self, count, dtype, rank=None):
        rank = self.rank if rank is None else rank
        value = self._value(rank, dtype)
        return torch.full((count,), value, dtype=torch.float32, device=self.device).to(
            dtype
        )

    def _expected_tensor(self, count, dtype, rank):
        return self._tensor(count, dtype, rank=rank)

    def _wait(self, work, async_op):
        if async_op:
            self.assertIsNotNone(work)
            work.wait()
        else:
            self.assertIsNone(work)

    def _reduce_ops(self, dtype):
        if dtype.is_floating_point:
            return FLOAT_REDUCE_OPS
        if self.supports_bitwise_reductions:
            return INTEGER_REDUCE_OPS
        return INTEGER_REDUCE_OPS[:4]

    def _expected_reduce_value(self, dtype, op):
        values = [self._value(rank, dtype) for rank in range(self.world_size)]
        if op == dist.ReduceOp.SUM:
            result = sum(values)
        elif op == dist.ReduceOp.PRODUCT:
            result = 1
            for value in values:
                result *= value
        elif op == dist.ReduceOp.MIN:
            result = min(values)
        elif op == dist.ReduceOp.MAX:
            result = max(values)
        elif op == dist.ReduceOp.AVG:
            result = sum(values) / self.world_size
        elif op == dist.ReduceOp.BAND:
            result = values[0]
            for value in values[1:]:
                result &= value
        elif op == dist.ReduceOp.BOR:
            result = values[0]
            for value in values[1:]:
                result |= value
        elif op == dist.ReduceOp.BXOR:
            result = values[0]
            for value in values[1:]:
                result ^= value
        else:
            raise AssertionError(f"Unhandled reduce op: {op}")
        return result

    def _expected_reduce(self, count, dtype, op):
        value = self._expected_reduce_value(dtype, op)
        return torch.full((count,), value, dtype=torch.float32, device=self.device).to(
            dtype
        )

    def _test_broadcast(self, count, dtype, async_op):
        tensor = self._tensor(count, dtype)
        work = dist.broadcast(tensor, src=0, async_op=async_op)
        self._wait(work, async_op)
        self.assertEqual(tensor, self._expected_tensor(count, dtype, rank=0))

    def _test_all_gather(self, count, dtype, async_op):
        tensor = self._tensor(count, dtype)
        output = [torch.empty_like(tensor) for _ in range(self.world_size)]
        work = dist.all_gather(output, tensor, async_op=async_op)
        self._wait(work, async_op)
        for rank, result in enumerate(output):
            self.assertEqual(result, self._expected_tensor(count, dtype, rank))

    def _test_all_gather_single(self, count, dtype, async_op):
        tensor = self._tensor(count, dtype)
        output = torch.empty(self.world_size * count, dtype=dtype, device=self.device)
        work = dist.all_gather_single(output, tensor, async_op=async_op)
        self._wait(work, async_op)
        expected = torch.cat(
            [
                self._expected_tensor(count, dtype, rank)
                for rank in range(self.world_size)
            ]
        )
        self.assertEqual(output, expected)

    def _test_gather(self, count, dtype, async_op):
        tensor = self._tensor(count, dtype)
        output = (
            [torch.empty_like(tensor) for _ in range(self.world_size)]
            if self.rank == 0
            else None
        )
        work = dist.gather(tensor, output, dst=0, async_op=async_op)
        self._wait(work, async_op)
        if self.rank == 0:
            for rank, result in enumerate(output):
                self.assertEqual(result, self._expected_tensor(count, dtype, rank))

    def _test_gather_single(self, count, dtype, async_op):
        tensor = self._tensor(count, dtype)
        expected = [
            self._expected_tensor(count, dtype, rank) for rank in range(self.world_size)
        ]
        for stacked in (False, True):
            with self.subTest(stacked=stacked):
                shape = (
                    (self.world_size, count) if stacked else (self.world_size * count,)
                )
                output = (
                    torch.empty(shape, dtype=dtype, device=self.device)
                    if self.rank == 0
                    else None
                )
                work = dist.gather_single(tensor, output, dst=0, async_op=async_op)
                self._wait(work, async_op)
                if self.rank == 0:
                    self.assertEqual(
                        output,
                        torch.stack(expected) if stacked else torch.cat(expected),
                    )

    def _test_scatter(self, count, dtype, async_op):
        output = torch.empty(count, dtype=dtype, device=self.device)
        inputs = (
            [
                self._expected_tensor(count, dtype, rank)
                for rank in range(self.world_size)
            ]
            if self.rank == 0
            else None
        )
        work = dist.scatter(output, inputs, src=0, async_op=async_op)
        self._wait(work, async_op)
        self.assertEqual(output, self._expected_tensor(count, dtype, self.rank))

    def _test_all_to_all(self, count, dtype, async_op):
        inputs = [
            self._expected_tensor(count, dtype, self.rank)
            for _ in range(self.world_size)
        ]
        outputs = [torch.empty_like(inputs[0]) for _ in range(self.world_size)]
        work = dist.all_to_all(outputs, inputs, async_op=async_op)
        self._wait(work, async_op)
        for rank, result in enumerate(outputs):
            self.assertEqual(result, self._expected_tensor(count, dtype, rank))

    def _test_all_to_all_single(self, count, dtype, async_op):
        inputs = torch.cat(
            [
                self._expected_tensor(count, dtype, self.rank)
                for _ in range(self.world_size)
            ]
        )
        output = torch.empty_like(inputs)
        work = dist.all_to_all_single(output, inputs, async_op=async_op)
        self._wait(work, async_op)
        expected = torch.cat(
            [
                self._expected_tensor(count, dtype, rank)
                for rank in range(self.world_size)
            ]
        )
        self.assertEqual(output, expected)

    def _test_transport_matrix(self, test):
        for count in COUNTS:
            for dtype in self.dtypes:
                for async_op in ASYNC_OPS:
                    with self.subTest(count=count, dtype=dtype, async_op=async_op):
                        test(count, dtype, async_op)


class AbstractCollectivesTest(CollectivesTestMixin, C10dBackendTestContinuous):
    def test_broadcast(self):
        self._test_transport_matrix(self._test_broadcast)

    def test_all_gather(self):
        self._test_transport_matrix(self._test_all_gather)

    def test_all_gather_uneven(self):
        if not self.supports_uneven_all_gather:
            self.skipTest(f"{self.backend_name} does not support uneven all-gather")
        sizes = [rank + 1 for rank in range(self.world_size)]
        for async_op in ASYNC_OPS:
            with self.subTest(async_op=async_op):
                input = self._tensor(sizes[self.rank], torch.float32)
                outputs = [torch.empty(size, device=self.device) for size in sizes]
                work = dist.all_gather(outputs, input, async_op=async_op)
                self._wait(work, async_op)
                for rank, output in enumerate(outputs):
                    self.assertEqual(
                        output,
                        torch.full_like(output, self._value(rank, output.dtype)),
                    )

    def test_all_gather_single(self):
        self._test_transport_matrix(self._test_all_gather_single)

    def test_gather(self):
        self._test_transport_matrix(self._test_gather)

    def test_gather_into_tensor(self):
        if not self.supports_gather_single:
            skip_unsupported(self, "gather_single")
        tensor = self._tensor(4, torch.float32)
        output = (
            torch.empty(self.world_size * 4, device=self.device)
            if self.rank == 0
            else None
        )
        dist.gather_into_tensor(tensor, output, dst=0)
        if self.rank == 0:
            expected = torch.cat(
                [
                    self._expected_tensor(4, torch.float32, rank)
                    for rank in range(self.world_size)
                ]
            )
            self.assertEqual(output, expected)

    def test_scatter(self):
        self._test_transport_matrix(self._test_scatter)

    def test_all_to_all(self):
        self._test_transport_matrix(self._test_all_to_all)

    def test_all_to_all_single(self):
        self._test_transport_matrix(self._test_all_to_all_single)

    def test_all_to_all_single_split_sizes(self):
        for async_op in ASYNC_OPS:
            input_splits = [
                self.rank + destination + 1 for destination in range(self.world_size)
            ]
            output_splits = [
                source + self.rank + 1 for source in range(self.world_size)
            ]
            inputs = torch.cat(
                [
                    torch.full(
                        (count,),
                        self.rank,
                        dtype=torch.float32,
                        device=self.device,
                    )
                    for count in input_splits
                ]
            )
            output = torch.empty(sum(output_splits), device=self.device)
            work = dist.all_to_all_single(
                output,
                inputs,
                output_split_sizes=output_splits,
                input_split_sizes=input_splits,
                async_op=async_op,
            )
            self._wait(work, async_op)
            expected = torch.cat(
                [
                    torch.full(
                        (count,), source, dtype=torch.float32, device=self.device
                    )
                    for source, count in enumerate(output_splits)
                ]
            )
            self.assertEqual(output, expected)

    def test_all_to_all_single_independent_empty_split_sizes(self):
        input_count = self.rank + 1
        input = torch.full(
            (self.world_size * input_count,),
            self.rank,
            dtype=torch.float32,
            device=self.device,
        )
        output_splits = [rank + 1 for rank in range(self.world_size)]
        output = torch.empty(sum(output_splits), device=self.device)
        dist.all_to_all_single(
            output,
            input,
            output_split_sizes=output_splits,
            input_split_sizes=[],
        )
        expected = torch.cat(
            [
                torch.full((count,), rank, dtype=torch.float32, device=self.device)
                for rank, count in enumerate(output_splits)
            ]
        )
        self.assertEqual(output, expected)

        input_splits = [rank + 1 for rank in range(self.world_size)]
        input = torch.cat(
            [
                torch.full((count,), self.rank, dtype=torch.float32, device=self.device)
                for count in input_splits
            ]
        )
        output_count = self.rank + 1
        output = torch.empty(
            self.world_size * output_count, dtype=torch.float32, device=self.device
        )
        dist.all_to_all_single(
            output,
            input,
            output_split_sizes=[],
            input_split_sizes=input_splits,
        )
        expected = torch.cat(
            [
                torch.full(
                    (output_count,), rank, dtype=torch.float32, device=self.device
                )
                for rank in range(self.world_size)
            ]
        )
        self.assertEqual(output, expected)

    def test_all_reduce(self):
        for count in COUNTS:
            for dtype in self.dtypes:
                for op in self._reduce_ops(dtype):
                    for async_op in ASYNC_OPS:
                        with self.subTest(
                            count=count, dtype=dtype, op=op, async_op=async_op
                        ):
                            tensor = self._tensor(count, dtype)
                            work = dist.all_reduce(tensor, op=op, async_op=async_op)
                            self._wait(work, async_op)
                            self.assertEqual(
                                tensor, self._expected_reduce(count, dtype, op)
                            )

    def test_reduce(self):
        for count in COUNTS:
            for dtype in self.dtypes:
                for op in self._reduce_ops(dtype):
                    if op == dist.ReduceOp.AVG and not self.supports_reduce_avg:
                        continue
                    for async_op in ASYNC_OPS:
                        with self.subTest(
                            count=count, dtype=dtype, op=op, async_op=async_op
                        ):
                            tensor = self._tensor(count, dtype)
                            work = dist.reduce(tensor, dst=0, op=op, async_op=async_op)
                            self._wait(work, async_op)
                            if self.rank == 0:
                                self.assertEqual(
                                    tensor, self._expected_reduce(count, dtype, op)
                                )

    def test_reduce_scatter(self):
        for count in COUNTS:
            for dtype in self.dtypes:
                for op in self._reduce_ops(dtype):
                    for async_op in ASYNC_OPS:
                        with self.subTest(
                            count=count, dtype=dtype, op=op, async_op=async_op
                        ):
                            inputs = [
                                self._tensor(count, dtype)
                                for _ in range(self.world_size)
                            ]
                            output = torch.empty_like(inputs[0])
                            work = dist.reduce_scatter(
                                output, inputs, op=op, async_op=async_op
                            )
                            self._wait(work, async_op)
                            self.assertEqual(
                                output, self._expected_reduce(count, dtype, op)
                            )

    def test_reduce_scatter_uneven(self):
        sizes = [rank + 1 for rank in range(self.world_size)]
        for async_op in ASYNC_OPS:
            with self.subTest(async_op=async_op):
                inputs = [self._tensor(size, torch.float32) for size in sizes]
                output = torch.empty(
                    sizes[self.rank], dtype=torch.float32, device=self.device
                )
                work = dist.reduce_scatter(
                    output,
                    inputs,
                    op=dist.ReduceOp.SUM,
                    async_op=async_op,
                )
                self._wait(work, async_op)
                self.assertEqual(
                    output,
                    self._expected_reduce(
                        sizes[self.rank], torch.float32, dist.ReduceOp.SUM
                    ),
                )

    def test_reduce_scatter_single(self):
        for count in COUNTS:
            for dtype in self.dtypes:
                for op in self._reduce_ops(dtype):
                    for async_op in ASYNC_OPS:
                        with self.subTest(
                            count=count, dtype=dtype, op=op, async_op=async_op
                        ):
                            inputs = torch.cat(
                                [
                                    self._tensor(count, dtype)
                                    for _ in range(self.world_size)
                                ]
                            )
                            output = torch.empty(count, dtype=dtype, device=self.device)
                            work = dist.reduce_scatter_single(
                                output, inputs, op=op, async_op=async_op
                            )
                            self._wait(work, async_op)
                            self.assertEqual(
                                output, self._expected_reduce(count, dtype, op)
                            )

    def test_premul_sum(self):
        if not self.premul_sum_dtypes:
            self.skipTest(f"{self.backend_name} does not support PREMUL_SUM")
        expected = sum(range(1, self.world_size + 1)) * 0.5
        for dtype in self.premul_sum_dtypes:
            for factor in (
                0.5,
                torch.tensor(0.5, dtype=dtype, device=self.device),
            ):
                with self.subTest(dtype=dtype, factor_type=type(factor).__name__):
                    tensor = torch.full(
                        (4,), float(self.rank + 1), dtype=dtype, device=self.device
                    )
                    dist.all_reduce(tensor, op=dist.ReduceOp.PREMUL_SUM(factor))
                    self.assertEqual(tensor, torch.full_like(tensor, expected))

    def test_barrier(self):
        for async_op in ASYNC_OPS:
            work = dist.barrier(async_op=async_op)
            self._wait(work, async_op)

    def test_all_reduce_coalesced(self):
        for dtype in self.dtypes:
            for async_op in ASYNC_OPS:
                with self.subTest(dtype=dtype, async_op=async_op):
                    tensors = [self._tensor(i + 1, dtype) for i in range(3)]
                    work = dist.all_reduce_coalesced(tensors, async_op=async_op)
                    self._wait(work, async_op)
                    for tensor in tensors:
                        self.assertEqual(
                            tensor,
                            self._expected_reduce(
                                tensor.numel(), dtype, dist.ReduceOp.SUM
                            ),
                        )

    def test_coalescing_manager(self):
        if not self.supports_coalescing:
            self.skipTest(f"{self.backend_name} does not support coalescing")

        for async_ops in ASYNC_OPS:
            tensors = [
                torch.full((i + 1,), float(self.rank + i), device=self.device)
                for i in range(3)
            ]
            with dist._coalescing_manager(
                device=self.device, async_ops=async_ops
            ) as cm:
                for tensor in tensors:
                    dist.all_reduce(tensor)
            self.assertEqual(len(cm.works), 1 if async_ops else 0)
            cm.wait()
            rank_sum = self.world_size * (self.world_size - 1) // 2
            for i, tensor in enumerate(tensors):
                expected_value = rank_sum + i * self.world_size
                self.assertEqual(tensor, torch.full_like(tensor, expected_value))

        inputs = [
            torch.full((i + 1,), float(self.rank + i), device=self.device)
            for i in range(3)
        ]
        for async_ops in ASYNC_OPS:
            gathered = [
                torch.empty(input.numel() * self.world_size, device=self.device)
                for input in inputs
            ]
            with dist._coalescing_manager(
                device=self.device, async_ops=async_ops
            ) as cm:
                for output, input in zip(gathered, inputs):
                    dist.all_gather_single(output, input)
            self.assertEqual(len(cm.works), 1 if async_ops else 0)
            cm.wait()
            for i, output in enumerate(gathered):
                expected = torch.arange(
                    i, self.world_size + i, dtype=output.dtype, device=self.device
                ).repeat_interleave(i + 1)
                self.assertEqual(output, expected)

        inputs = [
            torch.full(
                (self.world_size * (i + 1),),
                float(self.rank + i),
                device=self.device,
            )
            for i in range(3)
        ]
        for async_ops in ASYNC_OPS:
            outputs = [torch.empty(i + 1, device=self.device) for i in range(3)]
            with dist._coalescing_manager(
                device=self.device, async_ops=async_ops
            ) as cm:
                for output, input in zip(outputs, inputs):
                    dist.reduce_scatter_single(output, input)
            self.assertEqual(len(cm.works), 1 if async_ops else 0)
            cm.wait()
            rank_sum = self.world_size * (self.world_size - 1) // 2
            for i, output in enumerate(outputs):
                expected_value = rank_sum + i * self.world_size
                self.assertEqual(output, torch.full_like(output, expected_value))

    def _coalescing_window(self, async_op, p2p, side, signal_peer=None):
        pg = dist.distributed_c10d._get_default_group()
        send_peer = (self.rank + 1) % self.world_size
        recv_peer = (self.rank - 1) % self.world_size
        n = 4 * self.world_size
        a2a_in = torch.full((n,), float(self.rank), device=self.device)
        a2a_out = torch.empty_like(a2a_in)
        reduced = torch.full((4,), float(self.rank + 1), device=self.device)
        sent = torch.full((4,), float(self.rank), device=self.device)
        received = torch.empty_like(sent)
        current = torch.accelerator.current_stream(self.device)
        stream = None
        if side:
            stream = torch.Stream(self.device)
            stream.wait_stream(current)
            current.synchronize()
        pg._start_coalescing(self.device)
        # A window may span streams; sync ops run on the stream they are issued on.
        with torch.get_device_module(self.device_type).stream(stream):
            dist.all_to_all_single(a2a_out, a2a_in, async_op=async_op)
            dist.all_reduce(reduced, async_op=async_op)
        if p2p:
            dist.isend(sent, send_peer)
            dist.irecv(received, recv_peer)
        work = pg._end_coalescing(self.device)
        # The legacy backend returns no work for an all-sync window.
        completed = work is not None and work.is_completed()
        if signal_peer is not None:
            try:
                # The peers have not issued anything yet, so the window cannot
                # be done.
                self.assertFalse(completed)
                # Only wait() orders the current stream after side-stream ops.
                # Check before the peers run, so a wrong wait can never clear,
                # and poll: the backend may have just recorded an event on the
                # current stream. Skipped on ROCm: HIP multiplexes streams onto
                # a few hardware queues (GPU_MAX_HW_QUEUES), so that event on
                # the null stream can queue behind a window kernel that waits
                # for the peers, and query() stays False until they run.
                if stream is not None and not torch.version.hip:
                    deadline = time.monotonic() + 1
                    while not current.query() and time.monotonic() < deadline:
                        pass
                    self.assertTrue(current.query())
            finally:
                signal_peer()
        if work is not None:
            work.wait()
        elif stream is not None:
            current.wait_stream(stream)

        ranks = torch.arange(self.world_size, device=self.device)
        self.assertEqual(a2a_out, ranks.repeat_interleave(4).float())
        expected = sum(range(1, self.world_size + 1))
        self.assertEqual(reduced, torch.full_like(reduced, float(expected)))
        if p2p:
            self.assertEqual(received, torch.full_like(received, float(recv_peer)))

    def test_coalescing_window_covers_all_ops(self):
        if not self.supports_coalescing:
            self.skipTest(f"{self.backend_name} does not support coalescing")
        store = dist.distributed_c10d._get_default_store()
        for async_op, p2p, side in itertools.product((False, True), repeat=3):
            # Warm up so NCCL connections exist and rank 0 can issue alone.
            self._coalescing_window(async_op, p2p, side)
            # XCCL's _end_coalescing() blocks until all peers issue the window, so rank 0
            # cannot issue alone: https://github.com/intel/torch-xpu-ops/issues/6314
            if not self.supports_nonblocking_coalescing:
                continue
            key = f"coalescing_window_rank0_issued_{async_op}_{p2p}_{side}"
            if self.rank != 0:
                store.wait([key])
                self._coalescing_window(async_op, p2p, side)
            else:
                self._coalescing_window(
                    async_op, p2p, side, lambda key=key: store.set(key, "1")
                )

    def test_float8_transport(self):
        if not self.float8_dtypes:
            self.skipTest(f"{self.backend_name} does not support Float8")
        if self.device_type == "cuda" and torch.cuda.get_device_capability(
            self.device
        ) < (9, 0):
            self.skipTest("Float8 collectives require sm90 or newer")
        tests = (
            self._test_broadcast,
            self._test_all_gather,
            self._test_all_gather_single,
            self._test_gather,
            self._test_scatter,
            self._test_all_to_all,
            self._test_all_to_all_single,
        )
        for test in tests:
            for dtype in self.float8_dtypes:
                for async_op in ASYNC_OPS:
                    with self.subTest(
                        collective=test.__name__,
                        dtype=dtype,
                        async_op=async_op,
                    ):
                        test(4, dtype, async_op)

    def test_complex_collectives(self):
        for dtype in self.complex_dtypes:
            for async_op in ASYNC_OPS:
                with self.subTest(
                    collective="broadcast", dtype=dtype, async_op=async_op
                ):
                    tensor = self._tensor(4, dtype)
                    work = dist.broadcast(tensor, src=0, async_op=async_op)
                    self._wait(work, async_op)
                    self.assertEqual(tensor, self._expected_tensor(4, dtype, rank=0))
            for op in (dist.ReduceOp.SUM, dist.ReduceOp.AVG):
                for async_op in ASYNC_OPS:
                    for collective in (dist.all_reduce, dist.reduce):
                        if (
                            collective is dist.reduce
                            and op == dist.ReduceOp.AVG
                            and not self.supports_reduce_avg
                        ):
                            continue
                        with self.subTest(
                            collective=collective.__name__,
                            dtype=dtype,
                            op=op,
                            async_op=async_op,
                        ):
                            tensor = self._tensor(4, dtype)
                            kwargs = {"dst": 0} if collective is dist.reduce else {}
                            work = collective(
                                tensor, op=op, async_op=async_op, **kwargs
                            )
                            self._wait(work, async_op)
                            if collective is dist.all_reduce or self.rank == 0:
                                self.assertEqual(
                                    tensor, self._expected_reduce(4, dtype, op)
                                )

    def test_all_to_all_single_invalid_split_sizes(self):
        valid_splits = [2] * self.world_size
        invalid_splits = (
            [-1, 1],
            [-1, 5],
            [4],
            [1] * self.world_size,
            [3] * self.world_size,
        )
        for invalid_side in ("input", "output"):
            for splits in invalid_splits:
                with self.subTest(invalid_side=invalid_side, splits=splits):
                    input_splits = splits if invalid_side == "input" else valid_splits
                    output_splits = splits if invalid_side == "output" else valid_splits
                    with self.assertRaisesRegex(RuntimeError, "[Ss]plit"):
                        dist.all_to_all_single(
                            torch.empty(4, device=self.device),
                            torch.ones(4, device=self.device),
                            output_split_sizes=output_splits,
                            input_split_sizes=input_splits,
                        )

        for invalid_side in ("input", "output"):
            with self.subTest(invalid_side=invalid_side, splits=[]):
                input_size = 3 if invalid_side == "input" else 4
                output_size = 3 if invalid_side == "output" else 4
                input_splits = [] if invalid_side == "input" else valid_splits
                output_splits = [] if invalid_side == "output" else valid_splits
                with self.assertRaisesRegex(
                    RuntimeError, "does not divide equally across group size"
                ):
                    dist.all_to_all_single(
                        torch.empty(output_size, device=self.device),
                        torch.ones(input_size, device=self.device),
                        output_split_sizes=output_splits,
                        input_split_sizes=input_splits,
                    )

        with self.assertRaisesRegex(
            RuntimeError, "does not divide equally across group size"
        ):
            dist.all_to_all_single(
                torch.empty(3, 2, device=self.device),
                torch.ones(3, 2, device=self.device),
                output_split_sizes=[],
                input_split_sizes=[],
            )

    def test_sync_barrier_blocks_host_on_stream(self):
        # A synchronous barrier must host-block the CPU thread until prior work
        # on the current stream has completed, not merely stream-order after it.
        # Downstream code relies on this (e.g. the flashinfer trtllm one-shot
        # Lamport all_reduce clears its IPC buffers on the stream, then issues a
        # barrier before the first all_reduce; a stream-order-only barrier lets
        # the all_reduce race the clear and both ranks spin forever). Enqueue a
        # long-running kernel, confirm the stream is still busy, then run a
        # synchronous barrier: once it returns the stream must have drained
        # (stream.query()). Only the synchronous path (async_op=False) host-
        # blocks; an async barrier stays stream-ordered and is not tested here.
        if self.device_type == "cpu":
            self.skipTest(
                f"{self.backend_name} host-block test requires an accelerator"
            )
        stream = torch.accelerator.current_stream()
        torch.get_device_module(self.device_type)._sleep(1_000_000_000)
        self.assertFalse(
            stream.query(), "precondition: enqueued work should leave stream busy"
        )
        self.assertIsNone(dist.barrier(async_op=False))
        self.assertTrue(
            stream.query(),
            "synchronous barrier must host-block until prior stream work completes",
        )

    def test_split_group(self):
        default_pg = dist.distributed_c10d._get_default_group()
        parent_backend = default_pg._get_backend(self.device)
        if not parent_backend.supports_splitting:
            skip_unsupported(self, "split_group")
        if self.device_type != "cpu":
            default_pg.bound_device_id = self.device
        # Initialize the parent communicator before splitting.
        dist.all_reduce(torch.ones(4, device=self.device))

        # First half are members; the rest are non-members and must get the
        # NON_GROUP_MEMBER sentinel (they still issue the no-color split so the
        # collective stays in lockstep across the parent group).
        members = list(range(self.world_size // 2))
        subgroup = dist.split_group(split_ranks=[members])

        if self.rank in members:
            self.assertIsNot(subgroup, dist.GroupMember.NON_GROUP_MEMBER)
            self.assertEqual(dist.get_process_group_ranks(subgroup), members)
            tensor = torch.full((4,), float(self.rank + 1), device=self.device)
            dist.all_reduce(tensor, group=subgroup)
            expected = float(sum(r + 1 for r in members))
            self.assertEqual(tensor, torch.full_like(tensor, expected))
        else:
            self.assertIs(subgroup, dist.GroupMember.NON_GROUP_MEMBER)

        dist.barrier()

    def test_split_group_full_partition(self):
        if self.world_size % 2 != 0:
            self.skipTest("full-partition split requires an even world size")
        default_pg = dist.distributed_c10d._get_default_group()
        parent_backend = default_pg._get_backend(self.device)
        if not parent_backend.supports_splitting:
            skip_unsupported(self, "split_group")
        if self.device_type != "cpu":
            default_pg.bound_device_id = self.device
        dist.all_reduce(torch.ones(4, device=self.device))

        half = self.world_size // 2
        first = list(range(half))
        second = list(range(half, self.world_size))
        subgroup = dist.split_group(split_ranks=[first, second])
        my_group = first if self.rank in first else second

        self.assertIsNot(subgroup, dist.GroupMember.NON_GROUP_MEMBER)
        self.assertEqual(dist.get_process_group_ranks(subgroup), my_group)
        tensor = torch.full((4,), float(self.rank + 1), device=self.device)
        dist.all_reduce(tensor, group=subgroup)
        expected = float(sum(r + 1 for r in my_group))
        self.assertEqual(tensor, torch.full_like(tensor, expected))
        dist.barrier()

    def test_noncontiguous_all_to_all_error(self):
        input = torch.ones(self.world_size, self.world_size, device=self.device).t()
        output = torch.empty_like(input.contiguous())
        with self.assertRaisesRegex(ValueError, "Tensors must be contiguous"):
            dist.all_to_all_single(output, input)

    def test_mismatched_dtypes(self):
        input = torch.ones(4, device=self.device)
        output = torch.empty(
            self.world_size * input.numel(),
            dtype=torch.float64,
            device=self.device,
        )
        with self.assertRaises((RuntimeError, TypeError, ValueError)):
            dist.all_gather_single(output, input)
        with self.assertRaises((RuntimeError, TypeError, ValueError)):
            dist.reduce_scatter_single(input, output)
        with self.assertRaises((RuntimeError, TypeError, ValueError)):
            dist.all_to_all_single(output, input)


class GatherComplexTest(C10dBackendTestContinuous, MultiProcContinuousTest):
    @classmethod
    def backend_str(cls):
        return dist.get_default_backend_for_device(cls.device_type)

    @classmethod
    def _get_world_size(cls, device_type):
        if device_type != "cpu":
            device_count = torch.get_device_module(device_type).device_count()
            if device_count < cls.world_size:
                raise unittest.SkipTest(f"Need {cls.world_size} {device_type} devices")
        return cls.world_size

    @dtypes(torch.complex64, torch.complex128)
    @parametrize("async_op", [False, True])
    @parametrize("destination", ["default", "dst", "group_dst", "subgroup"])
    def test_gather_complex(self, device, dtype, async_op, destination):
        expected = torch.tensor(
            [[1 + 2j, 3 - 1j], [2 + 4j, 6 - 2j]], dtype=dtype, device=self.device
        )
        tensor = expected[self.rank].clone()
        ranks = list(range(self.world_size))
        dst = 0 if destination == "default" else 1
        kwargs = {}
        if destination == "dst":
            kwargs["dst"] = dst
        elif destination in ("group_dst", "subgroup"):
            if destination == "subgroup":
                ranks = [1]
            kwargs["group"] = dist.new_group(ranks)
            kwargs["group_dst"] = ranks.index(dst)
        output = [torch.empty_like(tensor) for _ in ranks] if self.rank == dst else None
        original_output = tuple(output) if output is not None else ()

        if self.rank not in ranks:
            with self.assertWarnsRegex(UserWarning, "does not belong"):
                work = dist.gather(tensor, output, async_op=async_op, **kwargs)
            self.assertIsNone(work)
        else:
            work = dist.gather(tensor, output, async_op=async_op, **kwargs)
            if async_op:
                self.assertIsNotNone(work)
                work.wait()
            else:
                self.assertIsNone(work)

        self.assertEqual(tensor, expected[self.rank])
        if self.rank == dst:
            for result, original, rank in zip(
                output, original_output, ranks, strict=True
            ):
                self.assertIs(result, original)
                self.assertEqual(result, expected[rank])


class AbstractIsolatedCollectivesTest(CollectivesTestMixin, C10dBackendTest):
    """Tests that use another rank's device or call a collective on only some
    ranks, so they keep fresh rank processes."""

    def test_collective_preserves_current_device(self):
        if self.device_type == "cpu":
            self.skipTest(f"{self.backend_name} does not use an accelerator")
        self._init_pg()
        tensor = torch.ones(4, device=self.device)
        other_device = torch.device(self.device_type, (self.rank + 1) % self.world_size)
        torch.accelerator.set_device_index(other_device)

        dist.all_reduce(tensor)

        self.assertEqual(torch.accelerator.current_device_index(), other_device.index)
        self.assertEqual(tensor, torch.full_like(tensor, self.world_size))

    def test_all_gather_mixed_devices(self):
        if self.device_type == "cpu":
            self.skipTest(f"{self.backend_name} does not use an accelerator")
        self._init_pg()
        tensor = self._tensor(4, torch.float32)
        other_device = torch.device(self.device_type, (self.rank + 1) % self.world_size)
        outputs = [torch.empty_like(tensor) for _ in range(self.world_size)]
        outputs[-1] = torch.empty(4, device=other_device)
        torch.accelerator.set_device_index(other_device)

        work = dist.all_gather(outputs, tensor, async_op=True)

        self.assertEqual(torch.accelerator.current_device_index(), other_device.index)
        work.wait()
        self.assertEqual(torch.accelerator.current_device_index(), other_device.index)
        torch.accelerator.synchronize(self.device)
        torch.accelerator.synchronize(other_device)
        for rank, output in enumerate(outputs):
            self.assertEqual(
                output,
                torch.full_like(output, self._value(rank, output.dtype)),
            )

    def test_gather_single(self):
        self._init_pg()
        if not self.supports_gather_single:
            with self.assertRaisesRegex(
                RuntimeError,
                "does not support gather_single|gather_into_tensor_' is not currently implemented",
            ):
                self._test_gather_single(4, torch.float32, False)
            # Gloo's connecting side counts as connected before its peer accepts, so
            # exiting with no collective can close the socket under a peer still in init.
            dist.barrier()
            return
        self._test_transport_matrix(self._test_gather_single)

        root = self.world_size - 1
        tensor = torch.arange(6, device=self.device).view(2, 3) + 6 * self.rank
        output = None
        if self.rank == root:
            storage = tensor.new_full((self.world_size * 6 + 2,), -1)
            output = storage[1:-1].view(self.world_size, 2, 3)
        dist.gather_single(tensor, output, dst=root)
        if self.rank == root:
            self.assertEqual(
                output.flatten(), torch.arange(self.world_size * 6, device=self.device)
            )
            self.assertEqual(storage[0].item(), -1)
            self.assertEqual(storage[-1].item(), -1)

        if self.backend_name in ("nccl2", "nccl-lazy"):
            # The nccl2 self-copy must preserve the peers' storage order.
            values = torch.arange(12, device=self.device).view(1, 3, 2, 2)
            tensor = (values + 12 * self.rank).contiguous(
                memory_format=torch.channels_last
            )
            output = None
            if self.rank == root:
                storage = tensor.new_full((self.world_size * 12 + 2,), -1)
                output = storage[1:-1]
            dist.gather_single(tensor, output, dst=root)
            if self.rank == root:
                values = values.permute(0, 2, 3, 1).flatten()
                self.assertEqual(
                    output,
                    torch.cat([values + 12 * rank for rank in range(self.world_size)]),
                )
                self.assertEqual(storage[0].item(), -1)
                self.assertEqual(storage[-1].item(), -1)

        # Only the destination rank validates the output size, so only it calls
        # into the (failing) collective; the size check happens before any
        # communication is issued.
        if self.rank == 0:
            input = torch.ones(4, device=self.device)
            output = torch.empty(input.numel(), device=self.device)
            with self.assertRaises((RuntimeError, ValueError)):
                dist.gather_single(input, output, dst=0)

    def test_all_to_all_rejects_mixed_devices(self):
        if self.device_type == "cpu":
            self.skipTest(f"{self.backend_name} does not use an accelerator")
        self._init_pg()
        other_device = torch.device(self.device_type, (self.rank + 1) % self.world_size)
        inputs = [
            torch.full((1,), float(self.rank), device=self.device)
            for _ in range(self.world_size)
        ]
        inputs[-1] = torch.full((1,), float(self.rank), device=other_device)
        outputs = [torch.empty(1, device=self.device) for _ in range(self.world_size)]

        with self.assertRaisesRegex(
            (RuntimeError, ValueError), "same device|Expected tensor on"
        ):
            dist.all_to_all(outputs, inputs)


instantiate_backend_tests(
    globals(),
    "Collectives",
    AbstractCollectivesTest,
    C10D_BACKENDS,
    harness=MultiProcContinuousTest,
)
instantiate_backend_tests(
    globals(), "IsolatedCollectives", AbstractIsolatedCollectivesTest, C10D_BACKENDS
)


instantiate_device_type_tests(GatherComplexTest, globals(), only_for=("cpu", "cuda"))


if __name__ == "__main__":
    run_tests()
