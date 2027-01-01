# Owner(s): ["module: c10d"]
import gc
import re
import threading
import unittest
import warnings
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch._C import FileCheck
from torch._inductor.utils import fresh_cache, run_and_get_code, run_and_get_triton_code
from torch.distributed._functional_collectives import (
    all_gather_single,
    all_gather_single_coalesced,
    all_reduce,
    all_reduce_coalesced,
    all_to_all_single,
    AsyncCollectiveTensor,
    reduce_scatter_single,
    reduce_scatter_single_coalesced,
)
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_FP8
from torch.testing._internal.common_device_type import e4m3_type
from torch.testing._internal.common_distributed import (
    DistributedTestBase,
    requires_accelerator_dist_backend,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (  # type: ignore[attr-defined]
    IS_LINUX,
    run_tests,
    TEST_WITH_TORCHINDUCTOR,
    TestCase,
)
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.testing._internal.inductor_utils import HAS_GPU


def load_test_module(name):
    import sys
    from importlib.machinery import SourceFileLoader
    from pathlib import Path
    from unittest import mock

    testdir = Path(__file__).absolute().parent.parent
    with mock.patch("sys.path", [*sys.path, str(testdir)]):
        return SourceFileLoader(
            name, str(testdir / f"{name.replace('.', '/')}.py")
        ).load_module()


AOTIRunnerUtil = load_test_module("inductor.test_aot_inductor_utils").AOTIRunnerUtil

import sys


if not dist.is_available():
    print("distributed package not available, skipping tests", file=sys.stderr)
    sys.exit(0)


@requires_accelerator_dist_backend()
class TestWithNCCL(DistributedTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @property
    def ranks(self) -> list[int]:
        return list(range(self.world_size))

    @property
    def device(self) -> torch.device:
        return torch.device(self.rank)

    def _init_process_group(self) -> None:
        self.create_pg(self.device.type)
        torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)

    @skip_if_lt_x_gpu(2)
    def test_all_reduce_single(self) -> None:
        self._init_process_group()

        input = torch.full((10, 10), float(self.rank), device=self.device)
        output = torch.ops._c10d_functional.all_reduce(
            input,
            "avg",
            "default",
        )
        output = torch.ops._c10d_functional.wait_tensor(output)
        if id(output) == id(input):
            raise AssertionError("Expected output to be a different object than input")
        expect = sum(self.ranks) / self.world_size
        if not output.eq(expect).all():
            raise AssertionError(f"Expected output to equal {expect}")

        # Test Python API and AsyncCollectiveTensor
        output = all_reduce(
            input,
            "avg",
            "default",
        )
        if not isinstance(output, AsyncCollectiveTensor):
            raise AssertionError(f"Expected AsyncCollectiveTensor, got {type(output)}")
        if output.completed:
            raise AssertionError("Expected output.completed to be False")
        if not output.eq(expect).all():
            raise AssertionError(f"Expected output to equal {expect}")
        if not output.completed:
            raise AssertionError("Expected output.completed to be True after access")

    @skip_if_lt_x_gpu(2)
    def test_all_reduce_single_(self) -> None:
        self._init_process_group()

        input = torch.full((10, 10), float(self.rank), device=self.device)
        output = torch.ops._c10d_functional.all_reduce_(
            input,
            "avg",
            "default",
        )
        output = torch.ops._c10d_functional.wait_tensor(output)
        if id(output) != id(input):
            raise AssertionError("Expected output to be the same object as input")
        expect = sum(self.ranks) / self.world_size
        if not output.eq(expect).all():
            raise AssertionError(f"Expected output to equal {expect}")

    @skip_if_lt_x_gpu(2)
    def test_all_reduce_coalesced(self) -> None:
        self._init_process_group()

        inputs = [
            torch.full((i, i), float(self.rank * i), device=self.device)
            for i in range(10)
        ]
        outputs = torch.ops._c10d_functional.all_reduce_coalesced(
            inputs,
            "avg",
            "default",
        )
        for i, (output, input) in enumerate(zip(outputs, inputs)):
            output = torch.ops._c10d_functional.wait_tensor(output)
            if id(output) == id(input):
                raise AssertionError("Expected output to be different from input")
            expected = sum(self.ranks) / self.world_size * i
            if not output.eq(expected).all():
                raise AssertionError(f"Expected output to equal {expected}")

        # Test Python API and AsyncCollectiveTensor
        outputs = all_reduce_coalesced(
            inputs,
            "avg",
            "default",
        )
        for i, (output, input) in enumerate(zip(outputs, inputs)):
            if output.completed:
                raise AssertionError("Expected output.completed to be False")
            expected = sum(self.ranks) / self.world_size * i
            if not output.eq(expected).all():
                raise AssertionError(f"Expected output to equal {expected}")
            if not output.completed:
                raise AssertionError(
                    "Expected output.completed to be True after access"
                )

    @skip_if_lt_x_gpu(2)
    def test_all_reduce_coalesced_(self) -> None:
        self._init_process_group()

        inputs = [
            torch.full((i, i), float(self.rank * i), device=self.device)
            for i in range(10)
        ]
        outputs = torch.ops._c10d_functional.all_reduce_coalesced_(
            inputs,
            "avg",
            "default",
        )
        for i, (output, input) in enumerate(zip(outputs, inputs)):
            output = torch.ops._c10d_functional.wait_tensor(output)
            if id(output) != id(input):
                raise AssertionError("Expected output to be the same object as input")
            expected = sum(self.ranks) / self.world_size * i
            if not output.eq(expected).all():
                raise AssertionError(f"Expected output to equal {expected}")

    @skip_if_lt_x_gpu(2)
    def test_all_gather_into_tensor_single(self) -> None:
        self._init_process_group()

        input = torch.full((10, 10), float(self.rank), device=self.device)
        output = torch.ops._c10d_functional.all_gather_into_tensor(
            input,
            self.world_size,
            "default",
        )
        output = torch.ops._c10d_functional.wait_tensor(output)
        expect = torch.cat(
            [
                torch.full((10, 10), float(rank), device=self.device)
                for rank in self.ranks
            ]
        )
        if not torch.allclose(output, expect):
            raise AssertionError("Expected output to be close to expect")
        if not output.eq(expect).all():
            raise AssertionError("Expected output to equal expect")

        # Test out-variant of all_gather_into_tensor
        output = torch.empty(expect.shape, device=self.device)
        output = torch.ops._c10d_functional.all_gather_into_tensor_out(
            input,
            self.world_size,
            "default",
            out=output,
        )
        output = torch.ops._c10d_functional.wait_tensor(output)
        if not torch.allclose(output, expect):
            raise AssertionError("Expected output to be close to expect")
        if not output.eq(expect).all():
            raise AssertionError("Expected output to equal expect")

        # Test Python API and AsyncCollectiveTensor
        output = all_gather_single(
            input,
            0,
            "default",
        )
        if not isinstance(output, AsyncCollectiveTensor):
            raise AssertionError(f"Expected AsyncCollectiveTensor, got {type(output)}")
        if output.completed:
            raise AssertionError("Expected output.completed to be False")
        if not output.eq(expect).all():
            raise AssertionError("Expected output to equal expect")
        if not output.completed:
            raise AssertionError("Expected output.completed to be True after access")

    # https://github.com/pytorch/pytorch/issues/133421
    @skip_if_lt_x_gpu(2)
    def test_functional_collectives_inference_mode(self) -> None:
        self._init_process_group()

        with torch.inference_mode():
            input = torch.full((2, 2), float(self.rank), device=self.device)
            out1 = funcol.all_gather_single(
                input, gather_dim=0, group=torch.distributed.group.WORLD
            )
            out2 = out1.to(dtype=torch.bfloat16)
            # this tests that the call to .to() properly triggered a wait() on the AsyncCollectiveTensor
            self.assertTrue(type(out2) is torch.Tensor)
            self.assertEqual(
                out2,
                torch.tensor(
                    [[0, 0], [0, 0], [1, 1], [1, 1]],
                    device=self.device,
                    dtype=torch.bfloat16,
                ),
            )

    @skip_if_lt_x_gpu(2)
    def test_functional_collectives_batched(self) -> None:
        self._init_process_group()

        def f(x):
            if self.rank not in [0, 1]:
                return
            tensor = self.rank * x
            return funcol.wait_tensor(
                funcol.batch_p2p_ops_inplace(
                    op_list=["isend" if self.rank == 0 else "irecv"],
                    peer_list=[1 if self.rank == 0 else 0],
                    tensors=[tensor],
                    tag_list=[0],
                    group_name="",
                )[0]
            )

        with torch.inference_mode():
            input = torch.ones((10), device=self.device)
            output = f(input)
            if self.rank == 0:
                self.assertEqual(
                    output,
                    torch.empty(0, device=self.device, dtype=input.dtype),
                )
            else:
                self.assertEqual(output, 0 * input)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    # https://github.com/pytorch/pytorch/issues/126338
    def test_inductor_dtypeview_memory_leak(self):
        self._init_process_group()

        def func(arg: torch.Tensor) -> torch.Tensor:
            ag0 = torch.ops._c10d_functional.all_gather_into_tensor.default(
                arg,
                self.world_size,
                "default",
            )
            ag0_view = torch.ops.aten.view.dtype(ag0, torch.int32)
            return funcol.wait_tensor(ag0_view)

        arg = torch.full(
            (10, 10),
            float(self.rank),
            device=self.device,
            dtype=torch.float32,
        )
        compiled = torch.compile(func)
        mem_usage = {}
        # check if the aten.view.dtype is compiled to aten.view.dtype
        code = run_and_get_triton_code(compiled, arg)
        (
            FileCheck()
            .check("torch.ops._c10d_functional.wait_tensor.default(aten.view.dtype")
            .run(code)
        )
        # check memory leak
        for i in range(1, 10):
            mem_usage[i] = torch.accelerator.max_memory_allocated()
            compiled(arg)

        if mem_usage[9] != mem_usage[8]:
            raise AssertionError(
                f"Memory leak detected: {mem_usage[9]} != {mem_usage[8]}"
            )

    @skip_if_lt_x_gpu(2)
    def test_all_gather_into_tensor_coalesced(self) -> None:
        self._init_process_group()

        inputs = [
            torch.full((10, 10), float(self.rank * i), device=self.device)
            for i in range(10)
        ]
        outputs = torch.ops._c10d_functional.all_gather_into_tensor_coalesced(
            inputs,
            self.world_size,
            "default",
        )
        expect = [
            torch.cat(
                [
                    torch.full((10, 10), float(rank) * i, device=self.device)
                    for rank in self.ranks
                ]
            )
            for i in range(10)
        ]
        for i, output in enumerate(outputs):
            output = torch.ops._c10d_functional.wait_tensor(output)
            if not output.eq(expect[i]).all():
                raise AssertionError(f"Expected output to equal expect[{i}]")

        # Test Python API and AsyncCollectiveTensor
        outputs = all_gather_single_coalesced(
            inputs,
            "default",
        )
        for i, output in enumerate(outputs):
            if output.completed:
                raise AssertionError("Expected output.completed to be False")
            if not output.eq(expect[i]).all():
                raise AssertionError(f"Expected output to equal expect[{i}]")
            if not output.completed:
                raise AssertionError(
                    "Expected output.completed to be True after access"
                )

    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_tensor_single(self) -> None:
        self._init_process_group()

        input = torch.tensor(self.ranks, device=self.device)
        output = torch.ops._c10d_functional.reduce_scatter_tensor(
            input,
            "avg",
            self.world_size,
            "default",
        )
        output = torch.ops._c10d_functional.wait_tensor(output)
        if not output.eq(self.rank).all():
            raise AssertionError(f"Expected output to equal {self.rank}")

        # Test Python API and AsyncCollectiveTensor
        output = reduce_scatter_single(
            input,
            "avg",
            0,
            "default",
        )
        if not isinstance(output, AsyncCollectiveTensor):
            raise AssertionError(f"Expected AsyncCollectiveTensor, got {type(output)}")
        if output.completed:
            raise AssertionError("Expected output.completed to be False")
        if not output.eq(self.rank).all():
            raise AssertionError(f"Expected output to equal {self.rank}")
        if not output.completed:
            raise AssertionError("Expected output.completed to be True after access")

    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_tensor_out(self) -> None:
        self._init_process_group()

        input = torch.tensor(self.ranks, device=self.device)
        out = torch.tensor([-1], device=self.device)
        w = torch.ops._c10d_functional.reduce_scatter_tensor_out(
            input,
            "avg",
            self.world_size,
            "default",
            out=out,
        )
        torch.ops._c10d_functional.wait_tensor(w)
        if not out.eq(self.rank).all():
            raise AssertionError(f"Expected out to equal {self.rank}")

    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_tensor_coalesced(self) -> None:
        self._init_process_group()

        inputs = [torch.tensor(self.ranks, device=self.device) * i for i in range(10)]
        outputs = torch.ops._c10d_functional.reduce_scatter_tensor_coalesced(
            inputs,
            "avg",
            self.world_size,
            "default",
        )
        for i, output in enumerate(outputs):
            output = torch.ops._c10d_functional.wait_tensor(output)
            expected = self.rank * i
            if not output.eq(expected).all():
                raise AssertionError(f"Expected output to equal {expected}")

        # Test Python API and AsyncCollectiveTensor
        outputs = reduce_scatter_single_coalesced(
            inputs,
            "avg",
            [0] * 10,
            "default",
        )
        for i, output in enumerate(outputs):
            if output.completed:
                raise AssertionError("Expected output.completed to be False")
            expected = self.rank * i
            if not output.eq(expected).all():
                raise AssertionError(f"Expected output to equal {expected}")
            if not output.completed:
                raise AssertionError(
                    "Expected output.completed to be True after access"
                )

    @skip_if_lt_x_gpu(2)
    def test_all_to_all_single(self) -> None:
        self._init_process_group()
        torch.accelerator.set_device_index(self.rank)

        torch.manual_seed(42)
        send_sz_matrix = torch.randint(0, 20, (self.world_size, self.world_size))

        input_split_sizes = send_sz_matrix[self.rank].tolist()
        output_split_sizes = send_sz_matrix[:, self.rank].tolist()
        input = torch.full((sum(input_split_sizes),), float(self.rank)).to(
            self.device.type
        )

        output = torch.ops._c10d_functional.all_to_all_single(
            input,
            output_split_sizes,
            input_split_sizes,
            "default",
        )
        output = torch.ops._c10d_functional.wait_tensor(output)
        expect = torch.cat(
            [
                torch.full((sz,), float(rank)).to(self.device.type)
                for rank, sz in enumerate(output_split_sizes)
            ]
        )
        if not output.eq(expect).all():
            raise AssertionError("Expected output to equal expect")

        # Test Python API and AsyncCollectiveTensor
        output = all_to_all_single(
            input, output_split_sizes, input_split_sizes, "default"
        )
        if output.completed:
            raise AssertionError("Expected output.completed to be False")
        if not output.eq(expect).all():
            raise AssertionError("Expected output to equal expect")
        if not output.completed:
            raise AssertionError("Expected output.completed to be True after access")

    @skip_if_lt_x_gpu(2)
    def test_broadcast(self) -> None:
        self._init_process_group()

        input = torch.full((10, 10), float(self.rank), device=self.device)
        output = torch.ops._c10d_functional.broadcast(
            input,
            1,
            "default",
        )
        output = torch.ops._c10d_functional.wait_tensor(output)
        if id(output) == id(input):
            raise AssertionError("Expected output to be a different object than input")
        expect = 1
        if not output.eq(expect).all():
            raise AssertionError(f"Expected output to equal {expect}")

        # Test Python API and AsyncCollectiveTensor
        output = funcol.broadcast(
            input,
            1,
            "default",
        )
        if not isinstance(output, AsyncCollectiveTensor):
            raise AssertionError(f"Expected AsyncCollectiveTensor, got {type(output)}")
        if output.completed:
            raise AssertionError("Expected output.completed to be False")
        if not output.eq(expect).all():
            raise AssertionError(f"Expected output to equal {expect}")
        if not output.completed:
            raise AssertionError("Expected output.completed to be True after access")

    @skip_if_lt_x_gpu(2)
    def test_wait_tensor(self) -> None:
        self._init_process_group()

        input = torch.full((10, 10), float(self.rank), device=self.device)
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        output = torch.ops._c10d_functional.all_reduce(
            input,
            "avg",
            "default",
        )
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 1)
        torch.ops._c10d_functional.wait_tensor(output)
        # `wait_tensor(output)` will pop the work from the work registry immediately
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)

    @skip_if_lt_x_gpu(2)
    def test_unwaited(self) -> None:
        # Verify that the process can terminate gracefully
        # even with unwaited tensors
        self._init_process_group()

        input = torch.full((10, 10), float(self.rank), device=self.device)
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        torch.ops._c10d_functional.all_reduce(
            input,
            "avg",
            "default",
        )
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 1)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    @fresh_cache()
    def test_threading(self):
        self._init_process_group()
        device = self.device

        def func(arg: torch.Tensor) -> torch.Tensor:
            buf0 = arg + 42
            ar0 = funcol.all_reduce(buf0, "avg", "0")
            ar0 = funcol.wait_tensor(ar0)
            return ar0 + 1

        arg = torch.rand(4, 4, device=device)
        func(arg)

        compiled = torch.compile(func, fullgraph=True)
        code = run_and_get_triton_code(compiled, arg)
        FileCheck().check("all_reduce_.default(buf0, 'avg', '0')").run(code)

        # Unless explicitly specified (e.g. in a custom runtime), the process
        # group registry is shared among all threads in a process. Here we
        # verify that a process group registered in main thread can be resolved
        # in a different thread.
        class TestThread(threading.Thread):
            def run(self):
                self.exc = None
                try:
                    func(arg)
                    compiled(arg)
                except BaseException as exc:
                    self.exc = exc

            def join(self):
                threading.Thread.join(self)
                if self.exc:
                    raise self.exc

        t = TestThread()
        t.start()
        t.join()

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FP8,
        "_scaled_mm currently only supports sm>=90 on cuda and gfx94/95 on ROCm",
    )
    @skip_if_lt_x_gpu(2)
    @fresh_cache()
    def test_fixed_striding(self):
        self._init_process_group()

        def scale(t):
            scale = (
                torch.finfo(e4m3_type).max / t.abs().amax(dim=-1, keepdim=True).float()
            )
            t = t.mul(scale).to(e4m3_type)
            return t, scale

        def fp8_rowwise_backward(in_, w, out_grad):
            out_grad_fp8, scale_out_grad = scale(out_grad)
            w_fp8, scale_w = scale(w.t().contiguous())
            out_grad_fp8 = funcol.all_gather_single(
                out_grad_fp8, gather_dim=0, group=torch.distributed.group.WORLD
            )
            scale_out_grad = funcol.all_gather_single(
                scale_out_grad, gather_dim=0, group=torch.distributed.group.WORLD
            )
            in_grad = torch._scaled_mm(
                out_grad_fp8,
                w_fp8.t(),
                scale_a=scale_out_grad,
                scale_b=scale_w.t(),
                out_dtype=torch.bfloat16,
            )

            out_grad = funcol.all_gather_single(
                out_grad.t().contiguous(),
                gather_dim=0,
                group=torch.distributed.group.WORLD,
            )
            w_grad = out_grad @ in_

            return in_grad, w_grad

        m, n, k = 128, 256, 64
        in_ = torch.randn((m, k), device=self.device.type, dtype=torch.bfloat16)
        w = torch.randn((n, k), device=self.device.type, dtype=torch.bfloat16)
        out_grad = torch.randn((m, n), device=self.device.type, dtype=torch.bfloat16)

        eager_in_grad, eager_w_grad = fp8_rowwise_backward(in_, w, out_grad)
        compile_in_grad, compile_w_grad = torch.compile(fp8_rowwise_backward)(
            in_, w, out_grad
        )

        self.assertTrue(torch.allclose(compile_w_grad, eager_w_grad))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_inductor_bool_collectives(self) -> None:
        self._init_process_group()
        pg = dist.group.WORLD
        pg_name = pg.group_name
        peer = 1 - self.rank
        x = torch.tensor(
            [self.rank == 0, True, self.rank == 1, False],
            dtype=torch.bool,
            device=self.device,
        )
        x_rs = torch.tensor(
            [(self.rank + i) % 3 != 1 for i in range(4 * self.world_size)],
            dtype=torch.bool,
            device=self.device,
        )
        x_2d = torch.tensor(
            [[self.rank == 0, True], [False, self.rank == 1]],
            dtype=torch.bool,
            device=self.device,
        )
        v_ag = torch.arange(
            1, 4 * self.world_size + 1, dtype=torch.float32, device=self.device
        )
        v_loc = torch.arange(1, 5, dtype=torch.float32, device=self.device)

        def fn(inp, inp_rs, inp_2d, val_ag, val_loc):
            ag = funcol.all_gather_single(inp, 0, pg)
            rs_sum = funcol.reduce_scatter_single(inp_rs, "sum", 0, pg)
            rs_max = funcol.reduce_scatter_single(inp_rs, "max", 0, pg)
            bc = funcol.broadcast(inp, 1, pg)
            a2a = funcol.all_to_all_single(inp, [2, 2], [2, 2], pg)
            ar = funcol.all_reduce(inp, "max", pg)
            out_ag = torch.zeros(
                inp.numel() * self.world_size, dtype=torch.bool, device=inp.device
            )
            ag_out = funcol.wait_tensor(
                torch.ops._c10d_functional.all_gather_into_tensor_out(
                    inp, self.world_size, pg_name, out=out_ag
                )
            )
            out_rs = torch.zeros(inp.numel(), dtype=torch.bool, device=inp.device)
            rs_out = funcol.wait_tensor(
                torch.ops._c10d_functional.reduce_scatter_tensor_out(
                    inp_rs, "min", self.world_size, pg_name, out=out_rs
                )
            )
            shard_a2a = torch.ops._dtensor.shard_dim_alltoall.default(
                inp_2d, 0, 1, pg_name
            )
            if self.rank == 0:
                funcol.wait_tensor(
                    torch.ops._c10d_functional.isend(inp, peer, 0, pg_name)
                )
                p2p = inp
            else:
                recv_buf = torch.zeros_like(inp)
                p2p = funcol.wait_tensor(
                    torch.ops._c10d_functional.irecv(recv_buf, peer, 0, pg_name)
                )
            return (
                ~ag,
                torch.where(ag, val_ag, -val_ag),
                rs_sum,
                ~rs_sum,
                torch.where(rs_max, val_loc, -val_loc),
                ~bc,
                ~a2a,
                ~ar,
                ~ag_out,
                ~rs_out,
                ~shard_a2a,
                ~p2p,
            )

        expected = fn(x, x_rs, x_2d, v_ag, v_loc)
        actual = torch.compile(fn, fullgraph=True)(x, x_rs, x_2d, v_ag, v_loc)
        for act, exp in zip(actual, expected):
            self.assertEqual(act.dtype, exp.dtype)
            self.assertEqual(act, exp)


def dummy_init_pg() -> None:
    if not dist.is_initialized():
        dist.init_process_group(
            backend="gloo", rank=0, world_size=1, store=dist.HashStore()
        )


class _DummyWork(dist.Work):
    def __init__(self, pg: "ProcessGroupDummy") -> None:
        super().__init__()
        self.pg = pg

    def wait(self, timeout: timedelta | None = None) -> bool:
        self.pg.waits += 1
        return True

    def __del__(self):
        self.pg.dels += 1


class ProcessGroupDummy(dist.ProcessGroup):
    """
    This process group discards all data passed to it and returns success. This
    is intended for rare cases where we want to discard certain operations
    without modifying the underlying library.

    This PG only supports world_size of 1.
    """

    def __init__(self) -> None:
        super().__init__(0, 1)

        self._group_name = "dummy:dummy"

        self.waits = 0
        self.dels = 0

    def broadcast(self, tensor_list: list[torch.Tensor], opts: object) -> dist.Work:
        return _DummyWork(self)

    def allgather_into_tensor_coalesced(
        self,
        output_lists: list[torch.Tensor],
        input_list: list[torch.Tensor],
        opts: object,
    ) -> dist.Work:
        return _DummyWork(self)

    def allreduce(self, tensors: list[torch.Tensor], opts: object) -> dist.Work:
        return _DummyWork(self)

    def reduce_scatter_tensor_coalesced(
        self,
        outputTensors: list[torch.Tensor],
        inputTensors: list[torch.Tensor],
        opts: object,
    ) -> dist.Work:
        return _DummyWork(self)

    @property
    def group_name(self) -> str:
        if self._group_name is None:
            raise ValueError("ProcessGroup name not set")
        return self._group_name

    def _set_group_name(self, name: str) -> None:
        self._group_name = name

    def register(self) -> dist.ProcessGroup:
        def create_pg(
            prefix_store: dist.PrefixStore, rank: int, world_size: int, timeout: float
        ) -> dist.ProcessGroup:
            return self

        dist.Backend.register_backend(self.group_name, create_pg, devices=["cpu"])

        return dist.new_group(
            ranks=[0],
            backend=self.group_name,
            group_desc=self.group_name,
            timeout=timedelta(seconds=60.0),  # this timeout isn't used
        )


class CrossThreadWaitTest(TestCase):
    """
    Test that wait_tensor can find work registered on a different thread.
    This validates the cross-thread work registry lookup in wait_tensor
    that handles the case where wait() is called from a different thread
    than where the collective was initiated.
    """

    def test_wait_tensor_cross_thread(self) -> None:
        """
        Test that wait_tensor works when called from a different thread
        than where the collective was registered.
        """
        wait_called = False
        exception_in_thread: BaseException | None = None

        class MyWork(dist.Work):
            def wait(self, _=None):
                nonlocal wait_called
                wait_called = True
                return True

        # Create tensor and register work in main thread
        tensor = torch.rand(2, 2)
        work = MyWork()
        torch._C._distributed_c10d._register_work(tensor, work)

        # Verify work is registered
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 1)

        # Wait for the tensor in a different thread
        def wait_in_different_thread():
            nonlocal exception_in_thread
            try:
                # This should find the work registered in the main thread
                torch.ops._c10d_functional.wait_tensor(tensor)
            except Exception as e:
                exception_in_thread = e

        thread = threading.Thread(target=wait_in_different_thread)
        thread.start()
        thread.join()

        # Check no exception occurred
        if exception_in_thread is not None:
            raise exception_in_thread

        # Verify wait was called
        self.assertTrue(wait_called)

        # Verify work was removed from registry
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)

    def test_wait_tensors_consumes_shared_work(self) -> None:
        dist.init_process_group(backend="fake", rank=0, world_size=2)
        try:
            outputs = torch.ops._c10d_functional.all_reduce_coalesced(
                [torch.rand(2, 2), torch.rand(2, 2)],
                "sum",
                "0",
            )
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 2)

            torch.ops._c10d_functional.wait_tensors(outputs)
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        finally:
            dist.destroy_process_group()

    def test_wait_tensors_empty_raises(self) -> None:
        msg = "wait_tensors requires at least one tensor"
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.ops._c10d_functional.wait_tensors([])
        fake_mode = torch._subclasses.FakeTensorMode()
        with fake_mode, self.assertRaisesRegex(RuntimeError, msg):
            torch.ops._c10d_functional.wait_tensors([])


class PyWorkTest(TestCase):
    """
    Native functional collectives have some interesting interactions with
    PyProcessGroup due to Python reference counting and pybind trampoline
    classes with C++ types. This validates that PyProcessGroup and PyWork
    aren't getting prematurely freed.
    """

    def test_wait_tensor(self) -> None:
        wait_called = False

        class MyWork(dist.Work):
            def wait(self, _):
                nonlocal wait_called
                wait_called = True

        # check registration and implicit unregistration

        tensor = torch.rand(2, 2)
        work = MyWork()
        torch._C._distributed_c10d._register_work(tensor, work)

        # Force GC collection of the MyWork object, if we're not doing correct
        # reference counting we'll deadlock in wait_tensor.
        del work
        gc.collect()

        torch.ops._c10d_functional.wait_tensor(tensor)
        self.assertTrue(wait_called)

    def test_collectives(self) -> None:
        dummy_init_pg()

        pg = ProcessGroupDummy().register()

        x = torch.rand(2, 2)
        x = funcol.all_reduce(x, "sum", group=pg)
        gc.collect()
        self.assertEqual(pg.dels, 0)
        x.wait()
        self.assertEqual(pg.waits, 1)
        self.assertEqual(pg.dels, 1)

        x = torch.rand(2, 2)
        x = funcol.broadcast(x, 0, group=pg)
        gc.collect()
        self.assertEqual(pg.dels, 1)
        x.wait()
        self.assertEqual(pg.waits, 2)
        self.assertEqual(pg.dels, 2)

        x = torch.rand(2, 2)
        x = funcol.all_gather_single(x, 0, group=pg)
        gc.collect()
        self.assertEqual(pg.dels, 2)
        x.wait()
        self.assertEqual(pg.waits, 3)
        self.assertEqual(pg.dels, 3)

        x = torch.rand(2, 2)
        x = funcol.reduce_scatter_single(x, "sum", 0, group=pg)
        gc.collect()
        self.assertEqual(pg.dels, 3)
        x.wait()
        self.assertEqual(pg.waits, 4)
        self.assertEqual(pg.dels, 4)


class ProcessGroupArgTest(TestCase):
    """
    Test that _c10d_functional ops accept ProcessGroup objects directly
    (not just string group names) via the Any-typed group argument.
    """

    def setUp(self):
        super().setUp()
        dummy_init_pg()
        self.pg = ProcessGroupDummy().register()

    def test_all_reduce(self) -> None:
        x = torch.rand(2, 2)
        out = torch.ops._c10d_functional.all_reduce(x, "sum", self.pg)
        torch.ops._c10d_functional.wait_tensor(out)

    def test_all_reduce_(self) -> None:
        x = torch.rand(2, 2)
        out = torch.ops._c10d_functional.all_reduce_(x, "sum", self.pg)
        torch.ops._c10d_functional.wait_tensor(out)

    def test_all_gather_into_tensor(self) -> None:
        x = torch.rand(2, 2)
        out = torch.ops._c10d_functional.all_gather_into_tensor(x, 1, self.pg)
        torch.ops._c10d_functional.wait_tensor(out)

    def test_reduce_scatter_tensor(self) -> None:
        x = torch.rand(2, 2)
        out = torch.ops._c10d_functional.reduce_scatter_tensor(x, "sum", 1, self.pg)
        torch.ops._c10d_functional.wait_tensor(out)

    def test_broadcast(self) -> None:
        x = torch.rand(2, 2)
        out = torch.ops._c10d_functional.broadcast(x, 0, self.pg)
        torch.ops._c10d_functional.wait_tensor(out)

    def test_broadcast_(self) -> None:
        x = torch.rand(2, 2)
        out = torch.ops._c10d_functional.broadcast_(x, 0, self.pg)
        torch.ops._c10d_functional.wait_tensor(out)


class ProcessGroupOpaqueTypeRegistrationTest(TestCase):
    def test_process_group_is_registered_on_distributed_import(self) -> None:
        from torch._library.opaque_object import (
            get_member_type,
            is_custom_class,
            MemberType,
        )

        self.assertTrue(is_custom_class(dist.ProcessGroup))
        self.assertEqual(
            get_member_type(dist.ProcessGroup, "size"), MemberType.USE_REAL
        )

        def f(x: torch.Tensor, pg: dist.ProcessGroup) -> torch.Tensor:
            return x

        self.assertEqual(
            torch.library.infer_schema(f, mutates_args=()),
            "(Tensor x, torch.distributed.distributed_c10d.ProcessGroup pg) -> Tensor",
        )


def find_buffer_assignments(code):
    pattern = r"buf(\d+) = empty_strided_"
    matches = re.finditer(pattern, code)
    return tuple(f"buf{match.group(1)}" for match in matches)


def _check_inductor_bool_collectives(
    tc: TestCase,
    device: torch.device | str,
    world_size: int,
    *,
    cpp_wrappers: tuple[bool, ...] = (False,),
) -> None:
    x = torch.tensor([True, False, True, False], dtype=torch.bool, device=device)
    x_rs = torch.tensor(
        [True, False, True, True, False, True, False, False],
        dtype=torch.bool,
        device=device,
    )
    v_ag = torch.arange(1, 9, dtype=torch.float32, device=device)
    v = torch.arange(1, 5, dtype=torch.float32, device=device)

    def fn_ops(inp, inp_rs, val_ag, val):
        ag = funcol.all_gather_single(inp, 0, "0")
        rs = funcol.reduce_scatter_single(inp_rs, "max", 0, "0")
        bc = funcol.broadcast(inp, 1, "0")
        a2a = funcol.all_to_all_single(inp, [2, 2], [2, 2], "0")
        ar = funcol.all_reduce(inp, "max", "0")
        return (
            ~ag,
            torch.where(ag, val_ag, -val_ag),
            ~rs,
            torch.where(rs, val, -val),
            ~bc,
            torch.where(bc, val, -val),
            ~a2a,
            ~ar,
        )

    eager = fn_ops(x, x_rs, v_ag, v)
    for cpp_wrapper in cpp_wrappers:
        torch._dynamo.reset()
        with (
            torch._inductor.config.patch({"cpp_wrapper": cpp_wrapper}),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            compiled = torch.compile(fn_ops, fullgraph=True)
            actual, (code,) = run_and_get_code(compiled, x, x_rs, v_ag, v)
        for act, exp in zip(actual, eager):
            tc.assertEqual(act.dtype, exp.dtype)
            tc.assertEqual(act, exp)
        if not cpp_wrapper:
            tc.assertNotIn("torch.int64", code)
        non_bool_where = [
            str(w.message)
            for w in caught
            if "tl.where with a non-boolean condition" in str(w.message)
        ]
        tc.assertEqual(non_bool_where, [])

    def fn_inplace_and_p2p(inp, inp_rs):
        out_ag = torch.zeros(
            inp.numel() * world_size, dtype=torch.bool, device=inp.device
        )
        ag_out = funcol.wait_tensor(
            torch.ops._c10d_functional.all_gather_into_tensor_out(
                inp, world_size, "0", out=out_ag
            )
        )
        out_rs = torch.zeros(inp.numel(), dtype=torch.bool, device=inp.device)
        rs_out = funcol.wait_tensor(
            torch.ops._c10d_functional.reduce_scatter_tensor_out(
                inp_rs, "max", world_size, "0", out=out_rs
            )
        )
        # An Inductor-allocated bool intermediate triggers reinplace to
        # lower via _c10d_functional.broadcast_.
        bc_in = funcol.wait_tensor(funcol.broadcast(~inp, 1, "0"))
        funcol.wait_tensor(torch.ops._c10d_functional.isend(inp, 1, 0, "0"))
        recv_buf = torch.zeros_like(inp)
        recvd = funcol.wait_tensor(
            torch.ops._c10d_functional.irecv(recv_buf, 1, 0, "0")
        )
        return ~ag_out, ~rs_out, ~bc_in, ~recvd

    torch._dynamo.reset()
    eager_p2p = fn_inplace_and_p2p(x, x_rs)
    actual_p2p, (code_p2p,) = run_and_get_code(
        torch.compile(fn_inplace_and_p2p, fullgraph=True), x, x_rs
    )
    for act, exp in zip(actual_p2p, eager_p2p):
        tc.assertEqual(act.dtype, torch.bool)
        tc.assertEqual(act, exp)
    tc.assertIn("torch.ops._c10d_functional.broadcast_.default(", code_p2p)
    tc.assertNotIn("torch.int64", code_p2p)

    x_2d = torch.tensor([[True, False], [False, True]], dtype=torch.bool, device=device)

    def fn_shard_a2a(inp_2d):
        return ~torch.ops._dtensor.shard_dim_alltoall.default(inp_2d, 0, 1, "0")

    for decompose in (False, True):
        torch._dynamo.reset()
        with torch._inductor.config.patch({"decompose_shard_dim_alltoall": decompose}):
            eager_dt = fn_shard_a2a(x_2d)
            actual_dt, (code_dt,) = run_and_get_code(
                torch.compile(fn_shard_a2a, fullgraph=True), x_2d
            )
        tc.assertEqual(actual_dt.dtype, torch.bool)
        tc.assertEqual(actual_dt, eager_dt)
        tc.assertNotIn("torch.int64", code_dt)


class CompileTestCPU(TestCase):
    def setUp(self):
        super().setUp()

        if not dist.is_initialized():
            self.rank = 0
            self.world_size = 2

            store = FakeStore()
            dist.init_process_group(
                backend="fake",
                world_size=self.world_size,
                rank=self.rank,
                store=store,
            )

    def tearDown(self):
        dist.destroy_process_group()

    @fresh_cache()
    def _test_inductor_all_reduce_cpu(self, cpp_wrapper=False):
        def func(arg: torch.Tensor) -> torch.Tensor:
            buf0 = arg + 42
            ar0 = funcol.all_reduce(buf0, "avg", "0")
            ar0 = funcol.wait_tensor(ar0)
            return ar0

        arg = torch.rand(4, 4, device="cpu")
        with torch._inductor.config.patch({"cpp_wrapper": cpp_wrapper}):
            compiled = torch.compile(func)

            _, (code,) = run_and_get_code(compiled, arg)
            include_ops = (
                [
                    "aoti_torch_cpu__c10d_functional_all_reduce_",
                    "aoti_torch_cpu__c10d_functional_wait_tensor",
                ]
                if cpp_wrapper
                else [
                    "torch.ops._c10d_functional.all_reduce_.default",
                    "torch.ops._c10d_functional.wait_tensor.default",
                ]
            )
            for op in include_ops:
                self.assertIn(op, code)

        # AOTI uses the same configuration for both wrapper variants.
        if not cpp_wrapper:
            AOTIRunnerUtil.run(func, (arg,))
        torch.cpu.synchronize()

    def test_inductor_all_reduce_cpu(self):
        self._test_inductor_all_reduce_cpu(cpp_wrapper=False)
        self._test_inductor_all_reduce_cpu(cpp_wrapper=True)

    @fresh_cache()
    def test_inductor_all_reduce_coalesced_cpu(self):
        def func(args: list[torch.Tensor]) -> list[torch.Tensor]:
            return funcol.all_reduce_coalesced([arg + 42 for arg in args], "avg", "0")

        args = [torch.rand(4, 4) for _ in range(2)]
        compiled = torch.compile(func)
        _, (code,) = run_and_get_code(compiled, args)
        self.assertIn("torch.ops._c10d_functional.wait_tensors.default", code)

        torch._dynamo.reset()
        with (
            torch._inductor.config.patch({"cpp_wrapper": True}),
            self.assertRaisesRegex(
                torch._inductor.exc.InductorError,
                "wait_tensors is not supported with C\\+\\+ wrapper/AOTInductor",
            ),
        ):
            torch.compile(func)(args)

    @fresh_cache()
    def test_inductor_rooted_collectives_cpu(self):
        def func(arg: torch.Tensor) -> list[torch.Tensor]:
            return [
                funcol.wait_tensor(funcol.reduce(arg + 1, 1, "sum", "0")),
                funcol.wait_tensor(funcol.gather_single(arg + 2, 1, "0")),
                funcol.wait_tensor(funcol.scatter_single(arg + 3, 1, "0")),
            ]

        arg = torch.rand(4, 4)
        out, (code,) = run_and_get_code(torch.compile(func), arg)
        for op in ("reduce", "gather", "scatter"):
            self.assertIn(f"torch.ops._c10d_functional.{op}.default", code)
        self.assertEqual([o.shape for o in out], [(4, 4), (8, 4), (2, 4)])

    @fresh_cache()
    def test_inductor_batch_p2p_cpu(self):
        class Receive(torch.nn.Module):
            def forward(self, x):
                received = funcol.batch_p2p_ops_inplace(
                    ["irecv", "irecv"], [1, 1], [0, 1], [x * 2, x + 3], "0"
                )
                return funcol.wait_tensor(received[0]) + funcol.wait_tensor(received[1])

        class Send(torch.nn.Module):
            def forward(self, x):
                funcol.batch_p2p_ops_inplace(["isend"], [1], [0], [x * 2], "0")
                return x + 1

        arg = torch.rand(4, 4)
        next_arg = torch.rand(4, 4)
        for model in (Receive(), Send()):
            torch._dynamo.reset()
            with torch._inductor.config.patch({"cpp_wrapper": True}):
                compiled = torch.compile(model, fullgraph=True)
                self.assertEqual(compiled(arg), model(arg))
                self.assertEqual(compiled(next_arg), model(next_arg))

        torch._dynamo.reset()
        receive = Receive()
        self.assertEqual(AOTIRunnerUtil.run(receive, (arg,)), receive(arg))

    @fresh_cache()
    def test_inductor_bool_collectives_cpu(self):
        _check_inductor_bool_collectives(
            self, "cpu", self.world_size, cpp_wrappers=(False, True)
        )

    @fresh_cache()
    def test_inductor_bool_rooted_collectives_cpu(self):
        def func(arg: torch.Tensor) -> list[torch.Tensor]:
            return [
                ~funcol.wait_tensor(funcol.reduce(arg, 1, "max", "0")),
                ~funcol.wait_tensor(funcol.gather_single(arg, 1, "0")),
                ~funcol.wait_tensor(funcol.scatter_single(arg, 1, "0")),
            ]

        arg = torch.tensor(
            [[True, False], [False, True], [True, True], [False, False]],
            dtype=torch.bool,
        )
        eager = func(arg)
        out, (code,) = run_and_get_code(torch.compile(func, fullgraph=True), arg)
        for op in ("reduce", "gather", "scatter"):
            self.assertIn(f"torch.ops._c10d_functional.{op}.default", code)
        self.assertNotIn("torch.int64", code)
        for act, exp in zip(out, eager):
            self.assertEqual(act.dtype, torch.bool)
            self.assertEqual(act.shape, exp.shape)


class CompileTest(TestCase):
    def setUp(self):
        super().setUp()

        self.rank = 0
        self.world_size = 2
        torch.accelerator.set_device_index(0)
        self.device = torch.accelerator.current_accelerator()

        if not dist.is_initialized():
            store = FakeStore()
            dist.init_process_group(
                backend="fake",
                world_size=self.world_size,
                rank=self.rank,
                store=store,
            )

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    @torch._inductor.config.patch(
        {"aten_distributed_optimizations.enable_simple_overlap": False}
    )
    def test_inductor_all_reduce_single(self):
        def func(arg: torch.Tensor) -> torch.Tensor:
            buf0 = arg + 42
            # Expect in-place with inductor allocated buf
            ar0 = funcol.all_reduce(buf0, "avg", "0")
            ar0 = funcol.wait_tensor(ar0)
            # Expect no in-place with graph input
            ar1 = funcol.all_reduce(arg, "avg", "0")
            ar1 = funcol.wait_tensor(ar1)
            return ar0, ar1

        arg = torch.rand(4, 4, device=self.device)
        compiled = torch.compile(func)

        code = run_and_get_triton_code(compiled, arg)
        buf0, buf1 = find_buffer_assignments(code)
        (
            FileCheck()
            .check(f"{buf0} = empty")
            .check(f"{buf1} = empty")
            # Expect in-place with inductor allocated buf
            .check(f"torch.ops._c10d_functional.all_reduce_.default({buf0}")
            .check(f"torch.ops._c10d_functional.wait_tensor.default({buf0}")
            # Expect no in-place with graph input
            .check(f"torch.ops._c10d_functional.all_reduce_.default({buf1}")
            .check(f"torch.ops._c10d_functional.wait_tensor.default({buf1}")
            # Expect no extra copy on return
            .check(f"return ({buf0}, {buf1}, )")
            .run(code)
        )
        # Check the return tensor from wait_tensor is not used anywhere
        if "= torch.ops._c10d_functional.wait_tensor.default" in code:
            raise AssertionError(
                "Expected wait_tensor return value to not be used in code"
            )

        with torch._inductor.config.patch({"cpp_wrapper": True}):
            code = run_and_get_triton_code(compiled, arg)
            # Check the return tensors from all_reduce and wait_tensor are not used anywhere by
            # checking if they are explicitly deleted by calling aoti_torch_delete_tensor_object
            FileCheck().check_not(
                # all_reduce must have been rewritten into all_reduce_
                "aoti_torch_cpu__c10d_functional_all_reduce(buf"
            ).check_count("aoti_torch_delete_tensor_object(buf", 4).run(code)

        # Test aoti
        AOTIRunnerUtil.run(func, (arg,))
        torch.accelerator.synchronize()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_all_reduce_coalesced(self):
        def func(args: list[torch.Tensor]) -> torch.Tensor:
            bufs = [arg + 42 for arg in args]
            # Expect in-place with inductor allocated buf
            ar0 = funcol.all_reduce_coalesced(bufs, "avg", "0")
            # Expect no in-place with graph input
            ar1 = funcol.all_reduce_coalesced(args, "avg", "0")
            return ar0, ar1

        args = [torch.rand(4, 4, device=self.device.type) for _ in range(2)]
        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, args)
        buf0, buf1, buf2, buf3 = find_buffer_assignments(code)
        (
            FileCheck()
            .check(f"{buf0} = empty")
            .check(f"{buf1} = empty")
            .check(f"{buf2} = empty")
            .check(f"{buf3} = empty")
            # Expect in-place with inductor allocated buf
            .check(
                f"torch.ops._c10d_functional.all_reduce_coalesced_.default([{buf0}, {buf2}]"
            )
            # Expect no in-place with graph input ({buf1}, {buf3} are clones)
            .check(
                f"torch.ops._c10d_functional.all_reduce_coalesced_.default([{buf1}, {buf3}]"
            )
            .check(f"torch.ops._c10d_functional.wait_tensors.default([{buf0}, {buf2}])")
            .check(f"torch.ops._c10d_functional.wait_tensors.default([{buf1}, {buf3}])")
            # Expect no extra copy on return
            .check(f"return ({buf0}, {buf2}, {buf1}, {buf3}, )")
            .run(code)
        )
        if "= torch.ops._c10d_functional.wait_tensors.default" in code:
            raise AssertionError("Expected wait_tensors to have no return value")

        torch.accelerator.synchronize()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_inplace_op_on_view(self):
        def func(arg: torch.Tensor) -> torch.Tensor:
            buf0 = (arg + 10)[:2]
            ar0 = funcol.all_reduce(buf0, "avg", "0")
            ar0 = funcol.wait_tensor(ar0)
            return ar0

        arg = torch.rand(4, 4, device=self.device.type)
        compiled = torch.compile(func)

        code = run_and_get_triton_code(compiled, arg)
        (buf0,) = find_buffer_assignments(code)
        (
            FileCheck()
            .check(f"{buf0} = empty")
            # We always call .contiguous() on the input to all_reduce_,
            # so input will not be a view anymore.
            .check(f"torch.ops._c10d_functional.all_reduce_.default({buf0}")
            .check(f"torch.ops._c10d_functional.wait_tensor.default({buf0}")
            .check(f"return ({buf0}")
            .run(code)
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_all_reduce_non_contig_input(self):
        def func(arg: torch.Tensor) -> torch.Tensor:
            ar0 = funcol.all_reduce(arg, "avg", "0")
            ar0 = funcol.wait_tensor(ar0)
            # Expect allocation
            return ar0

        arg = torch.rand(4, 4, device=self.device.type).T
        compiled = torch.compile(func)

        code = run_and_get_triton_code(compiled, arg)
        # clone induced by non contig input
        if "torch.ops._c10d_functional.wait_tensor.default" not in code:
            raise AssertionError("Expected wait_tensor.default in code")

        def func2(arg: torch.Tensor) -> torch.Tensor:
            torch.ops._c10d_functional.all_reduce_(arg, "avg", "0")
            return arg

        compiled = torch.compile(func)

        code = run_and_get_triton_code(compiled, arg)
        # clone induced by non contig input
        if "torch.ops._c10d_functional.wait_tensor.default" not in code:
            raise AssertionError("Expected wait_tensor.default in code")

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(
        torch._inductor.config.triton.native_matmul, "no extern_kernels.mm"
    )
    @fresh_cache()
    def test_inductor_reuse_buffer_after_inplace_collective(self):
        def func(arg: torch.Tensor) -> torch.Tensor:
            # Expect allocation
            buf0 = arg + 42
            ar0 = funcol.all_reduce(buf0, "avg", "0")
            ar0 = funcol.wait_tensor(ar0)
            # Expect allocation
            buf1 = torch.mm(arg, ar0)
            # Expect buf0 to be reused
            buf2 = torch.mm(arg, buf1)
            return buf1, buf2

        arg = torch.rand(4, 4, device=self.device.type)
        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, arg)
        buf0, buf1 = find_buffer_assignments(code)
        (reused_buf,) = re.findall(rf"(buf\d+) = {buf0}; del {buf0}  # reuse", code)
        (
            FileCheck()
            # Expect allocation
            .check(f"{buf0} = empty")
            .check(f"torch.ops._c10d_functional.all_reduce_.default({buf0}")
            .check(f"torch.ops._c10d_functional.wait_tensor.default({buf0}")
            # Expect allocation
            .check(f"{buf1} = empty")
            .check(f"extern_kernels.mm(arg0_1, {buf0}, out={buf1}")
            # Expect {buf0} to be reused
            .check(f"{reused_buf} = {buf0}; del {buf0}  # reuse")
            .check(f"extern_kernels.mm(arg0_1, {buf1}, out={reused_buf}")
            # Expect no extra copy on return
            .check(f"return ({buf1}, {reused_buf}, )")
            .run(code)
        )
        if "= torch.ops._c10d_functional.wait_tensor.default" in code:
            raise AssertionError(
                "Expected wait_tensor return value to not be used in code"
            )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_all_gather_into_tensor_single(self):
        def func(arg: torch.Tensor) -> torch.Tensor:
            ag0 = funcol.all_gather_single(arg, 0, "0")
            ag0 = funcol.wait_tensor(ag0)
            return ag0

        arg = torch.rand(4, 4, device=self.device.type)
        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, arg)
        (
            FileCheck()
            .check(
                "buf0 = torch.ops._c10d_functional.all_gather_into_tensor.default(arg0_1"
            )
            .check("torch.ops._c10d_functional.wait_tensor.default(buf0")
            # Expect no extra copy on return
            .check("return (buf0, )")
            .run(code)
        )
        if "= torch.ops._c10d_functional.wait_tensor.default" in code:
            raise AssertionError(
                "Expected wait_tensor return value to not be used in code"
            )

        # Test aoti
        AOTIRunnerUtil.run(func, (arg,))
        torch.accelerator.synchronize()

    @unittest.skipIf(
        TEST_WITH_TORCHINDUCTOR or IS_LINUX,
        "https://github.com/pytorch/pytorch/issues/146806",
    )
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_all_gather_into_tensor_coalesced(self):
        def func(args: list[torch.Tensor]) -> torch.Tensor:
            return funcol.all_gather_single_coalesced(args, "0")

        args = [torch.rand(4, 4, device=self.device.type) for _ in range(4)]
        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, args)
        (
            FileCheck()
            .check(
                "buf0 = torch.ops._c10d_functional.all_gather_into_tensor_coalesced"
                ".default([arg0_1, arg1_1, arg2_1, arg3_1]"
            )
            .check("buf1 = buf0[0]")
            .check("buf2 = buf0[1]")
            .check("buf3 = buf0[2]")
            .check("buf4 = buf0[3]")
            .check(
                "torch.ops._c10d_functional.wait_tensors.default"
                "([buf1, buf2, buf3, buf4])"
            )
            # Expect no extra copy on return
            .check("return (buf1, buf2, buf3, buf4, )")
            .run(code)
        )

        torch.accelerator.synchronize()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_all_reduce_output_stride_matches_eager(self):
        def func(x):
            x = x.t()
            y = torch.ops._c10d_functional.all_reduce.default(x, "sum", "0")
            z = torch.ops._c10d_functional.wait_tensor.default(y)
            return y, z

        arg = torch.rand(16, 8, device=self.device)

        eager_y, eager_z = func(arg)

        compiled_f = torch.compile(func)
        compiled_y, compiled_z = compiled_f(arg)

        self.assertEqual(compiled_y.stride(), eager_y.stride())
        self.assertEqual(compiled_z.stride(), eager_z.stride())

    @unittest.skipIf(not HAS_GPU, "This is a GPU test!")
    @fresh_cache()
    def test_wait_tensor(self):
        def func(arg: torch.Tensor) -> torch.Tensor:
            t = torch.ops._c10d_functional.all_reduce(arg, "avg", "0")
            return funcol.wait_tensor(t)

        # Test aoti
        arg = torch.rand(4, 4, device=self.device.type)
        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, arg)
        (
            FileCheck()
            .check("torch.ops._c10d_functional.wait_tensor.default(buf0")
            .check("return (buf0, )")
            .run(code)
        )

        # Test aoti
        AOTIRunnerUtil.run(func, (arg,))
        torch.accelerator.synchronize()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_reduce_scatter_tensor_single(self):
        def func(arg: torch.Tensor) -> torch.Tensor:
            rs0 = funcol.reduce_scatter_single(arg, "avg", 0, "0")
            rs0 = funcol.wait_tensor(rs0)
            return rs0

        arg = torch.rand(4, 4, device=self.device.type)
        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, arg)
        (
            FileCheck()
            .check(
                "buf0 = torch.ops._c10d_functional.reduce_scatter_tensor.default(arg0_1"
            )
            .check("torch.ops._c10d_functional.wait_tensor.default(buf0")
            # Expect no extra copy on return
            .check("return (buf0, )")
            .run(code)
        )

        # Test aoti
        AOTIRunnerUtil.run(func, (arg,))
        torch.accelerator.synchronize()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_reduce_scatter_tensor_coalesced(self):
        def func(args: list[torch.Tensor]) -> torch.Tensor:
            return funcol.reduce_scatter_single_coalesced(
                args, "avg", [0] * len(args), "0"
            )

        args = [torch.rand(4, 4, device=self.device.type) for _ in range(4)]
        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, args)
        (
            FileCheck()
            .check(
                "buf0 = torch.ops._c10d_functional.reduce_scatter_tensor_coalesced"
                ".default([arg0_1, arg1_1, arg2_1, arg3_1]"
            )
            .check("buf1 = buf0[0]")
            .check("buf2 = buf0[1]")
            .check("buf3 = buf0[2]")
            .check("buf4 = buf0[3]")
            .check(
                "torch.ops._c10d_functional.wait_tensors.default"
                "([buf1, buf2, buf3, buf4])"
            )
            # Expect no extra copy on return
            .check("return (buf1, buf2, buf3, buf4, )")
            .run(code)
        )

        torch.accelerator.synchronize()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_all_to_all_single(self):
        def func(
            input: torch.Tensor,
            output_split_sizes: torch.Tensor,
            input_split_sizes: torch.Tensor,
        ) -> torch.Tensor:
            output = funcol.all_to_all_single(
                input,
                output_split_sizes.tolist(),
                input_split_sizes.tolist(),
                "0",
            )
            return funcol.wait_tensor(output)

        torch.manual_seed(42)
        send_sz_matrix = torch.randint(0, 20, (self.world_size, self.world_size))

        input_split_sizes = send_sz_matrix[self.rank]
        output_split_sizes = send_sz_matrix[:, self.rank].contiguous()
        input = torch.full((input_split_sizes.sum().item(),), float(self.rank)).to(
            self.device.type
        )

        with torch._dynamo.config.patch(
            dynamic_shapes=True,
            capture_dynamic_output_shape_ops=True,
            capture_scalar_outputs=True,
        ):
            compiled = torch.compile(func, dynamic=True)
            code = run_and_get_triton_code(
                compiled, input, output_split_sizes, input_split_sizes
            )
        (
            FileCheck()
            .check_regex(
                "torch.ops._c10d_functional.all_to_all_single.default\\("
                "arg\\d+_\\d+, \\[u\\d+, u\\d+\\], \\[u\\d+, u\\d+\\]"
            )
            .check("torch.ops._c10d_functional.wait_tensor.default(")
            .run(code)
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    @torch._inductor.config.patch(
        {"aten_distributed_optimizations.enable_simple_overlap": False}
    )
    def test_inductor_broadcast(self):
        def func(arg: torch.Tensor) -> torch.Tensor:
            buf0 = arg + 42
            # Expect in-place with inductor allocated buf
            br0 = funcol.broadcast(buf0, 1, "0")
            br0 = funcol.wait_tensor(br0)
            # Expect no in-place with graph input
            br1 = funcol.broadcast(arg, 0, "0")
            br1 = funcol.wait_tensor(br1)
            return br0, br1

        arg = torch.rand(4, 4, device=self.device.type)
        compiled = torch.compile(func)

        code = run_and_get_triton_code(compiled, arg)
        buf0, buf1 = find_buffer_assignments(code)
        (
            FileCheck()
            .check(f"{buf0} = empty")
            .check(f"buf1 = {buf0}")
            .check(f"{buf1} = empty")
            # Expect in-place with inductor allocated buf
            .check("torch.ops._c10d_functional.broadcast_.default(buf1")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf1")
            # Expect no in-place with graph input (buf5 is a clone)
            .check(f"torch.ops._c10d_functional.broadcast_.default({buf1}")
            .check(f"torch.ops._c10d_functional.wait_tensor.default({buf1}")
            # Expect no extra copy on return
            .check(f"return (buf1, {buf1}, )")
            .run(code)
        )

        # Test aoti
        AOTIRunnerUtil.run(func, (arg,))
        torch.accelerator.synchronize()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_ranks_and_tag(self):
        def func(arg: torch.Tensor) -> torch.Tensor:
            buf0 = arg + 42
            # Expect in-place with inductor allocated buf
            ar0 = funcol.all_reduce(buf0, "avg", [0, 1], "")
            ar0 = funcol.wait_tensor(ar0)
            # Expect no in-place with graph input
            ar1 = funcol.all_reduce(arg, "avg", [0, 1], "")
            ar1 = funcol.wait_tensor(ar1)
            return ar0, ar1

        arg = torch.rand(4, 4, device=self.device.type)
        compiled = torch.compile(func, fullgraph=True)

        code = run_and_get_triton_code(compiled, arg)
        (FileCheck().check("all_reduce_.default(buf0, 'avg', '0')").run(code))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_compile_all_gather_into_tensor_out(self):
        def func(input, out):
            y = torch.ops._c10d_functional.all_gather_into_tensor_out(
                input, self.world_size, "0", out=out
            )
            y = torch.ops._c10d_functional.wait_tensor(y)
            return y + 1

        input_t = torch.ones(4, device=self.device)
        out_t = torch.empty(4 * self.world_size, device=self.device)
        compiled = torch.compile(func, fullgraph=True)
        result = compiled(input_t, out_t)
        self.assertEqual(result.shape, (4 * self.world_size,))

        code = run_and_get_triton_code(compiled, input_t, out_t)
        buf = find_buffer_assignments(code)[0]
        (
            FileCheck()
            .check(f"{buf} = empty")
            .check("torch.ops._c10d_functional.all_gather_into_tensor_out.default(")
            .check_same(f"out={buf}")
            .check(f"torch.ops._c10d_functional.wait_tensor.default({buf})")
            .run(code)
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_compile_reduce_scatter_tensor_out(self):
        def func(input, out):
            y = torch.ops._c10d_functional.reduce_scatter_tensor_out(
                input, "sum", self.world_size, "0", out=out
            )
            y = torch.ops._c10d_functional.wait_tensor(y)
            return y + 1

        input_t = torch.ones(4 * self.world_size, device=self.device)
        out_t = torch.empty(4, device=self.device)
        compiled = torch.compile(func, fullgraph=True)
        result = compiled(input_t, out_t)
        self.assertEqual(result.shape, (4,))

        code = run_and_get_triton_code(compiled, input_t, out_t)
        buf = find_buffer_assignments(code)[0]
        (
            FileCheck()
            .check(f"{buf} = empty")
            .check("torch.ops._c10d_functional.reduce_scatter_tensor_out.default(")
            .check_same(f"out={buf}")
            .check(f"torch.ops._c10d_functional.wait_tensor.default({buf})")
            .run(code)
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_inductor_bool_collectives_gpu(self):
        _check_inductor_bool_collectives(self, self.device, self.world_size)

    @unittest.skipIf(
        not HAS_GPU or not hasattr(torch.ops.symm_mem, "one_shot_all_reduce"),
        "requires GPU and symm_mem ops",
    )
    @fresh_cache()
    def test_inductor_symm_mem_no_type_promotion(self):
        import torch.distributed._symmetric_memory as _symm_mem
        from torch._inductor.compile_fx import compile_fx_inner
        from torch.fx.experimental.proxy_tensor import make_fx

        _ = _symm_mem
        symm = torch.ops.symm_mem
        with torch.library._scoped_library("symm_mem", "IMPL") as lib:
            lib.impl("all_to_all_vdev", lambda *args: None, "Meta")
            lib.impl("tile_reduce", lambda *args: None, "Meta")

            inp_bf16 = torch.ones((8, 4), dtype=torch.bfloat16, device=self.device)
            out_bf16 = torch.zeros((8, 4), dtype=torch.bfloat16, device=self.device)
            splits_i64 = torch.tensor([4, 4], dtype=torch.int64, device=self.device)
            splits_off_i64 = torch.zeros((2, 2), dtype=torch.int64, device=self.device)

            def fn_a2a(inp, out, in_splits, out_splits_offsets):
                symm.all_to_all_vdev.default(
                    inp.reshape(-1), out.reshape(-1), in_splits, out_splits_offsets, "0"
                )
                symm.all_to_all_vdev_2d.default(
                    inp, out, in_splits, out_splits_offsets, "0", 8
                )
                symm.all_to_all_vdev_2d_offset.default(
                    inp, out, out_splits_offsets, out_splits_offsets, "0"
                )
                symm.tile_reduce.default(inp, out, 1, "0", "sum")
                return (out,)

            a2a_args = [inp_bf16, out_bf16, splits_i64, splits_off_i64]
            gm_a2a = make_fx(fn_a2a, tracing_mode="fake")(*a2a_args)
            code_a2a = compile_fx_inner(gm_a2a, a2a_args).source_code
            # Split/offset int64 tensors must be passed straight through without
            # being promoted to bfloat16.
            FileCheck().check("torch.ops.symm_mem.all_to_all_vdev.default(").check_same(
                "in_splits_1, out_splits_offsets_1, '0')"
            ).run(code_a2a)
            FileCheck().check(
                "torch.ops.symm_mem.all_to_all_vdev_2d.default("
            ).check_same("in_splits_1, out_splits_offsets_1, '0', 8)").run(code_a2a)
            FileCheck().check(
                "torch.ops.symm_mem.all_to_all_vdev_2d_offset.default("
            ).check_same("out_splits_offsets_1, out_splits_offsets_1, '0')").run(
                code_a2a
            )
            FileCheck().check("torch.ops.symm_mem.tile_reduce.default(").run(code_a2a)

            inp_bool = torch.ones((4, 4), dtype=torch.bool, device=self.device)
            out_bool = torch.zeros((4, 4), dtype=torch.bool, device=self.device)

            def fn_bool_symm(inp, out_tile):
                symm.tile_reduce.default(inp, out_tile, 1, "0", "sum")
                ar = symm.one_shot_all_reduce.default(inp, "sum", "0")
                return (~out_tile, ~ar)

            bool_args = [inp_bool, out_bool]
            gm_bool = make_fx(fn_bool_symm, tracing_mode="fake")(*bool_args)
            code_bool = compile_fx_inner(gm_bool, bool_args).source_code
            self.assertNotIn("torch.int64", code_bool)
            FileCheck().check("torch.ops.symm_mem.tile_reduce.default(").check_same(
                "1, '0', 'sum')"
            ).run(code_bool)
            FileCheck().check("torch.ops.symm_mem.one_shot_all_reduce").run(code_bool)


class ACTCompileTest(TestCase):
    """
    Test that AsyncCollectiveTensor inputs to compiled regions are resolved
    before AOT autograd tracing begins. ACTs are transient eager-mode wrappers
    for async collective overlap; if they leak into the traced graph as input
    types, AOT autograd records them in tangent metadata and then hits a type
    mismatch at runtime because autograd produces plain-tensor tangents.
    """

    def test_act_compile_backward_tangent_mismatch(self):
        """
        When a bare AsyncCollectiveTensor (ACT) enters a torch.compiled
        region and passes through a view op, the output remains an ACT.
        If the ACT is not unwrapped before tracing, AOT autograd
        fakifies it as-is and records it in SubclassCreationMeta. At runtime, autograd
        produces a plain tensor tangent, causing:
            RuntimeError: Expected a AsyncCollectiveTensor tangent
            but got a plain Tensor.

        This occurs in practice when TP async collectives produce a
        DTensor(ACT), an eager caller does to_local() to get a bare ACT,
        and that ACT flows into a compiled sub-module whose forward
        contains view ops (unsqueeze, reshape, transpose, etc.).

        We use unsqueeze (a view op that preserves ACT) to ensure the
        compiled function's output carries ACT type, which is what
        triggers the tangent metadata recording.
        """
        from unittest.mock import patch

        elem = torch.randn(4, 4, requires_grad=True)
        act = AsyncCollectiveTensor(elem)

        compiled_fn = torch.compile(lambda x: x.unsqueeze(0), backend="aot_eager")

        original_trigger_wait = AsyncCollectiveTensor.trigger_wait
        wait_called = False

        def tracked_trigger_wait(self):
            nonlocal wait_called
            wait_called = True
            return original_trigger_wait(self)

        with patch.object(AsyncCollectiveTensor, "trigger_wait", tracked_trigger_wait):
            out = compiled_fn(act)
            # Without ACT unwrapping, this raises:
            #   RuntimeError: Expected a AsyncCollectiveTensor tangent
            #   but got a plain Tensor.
            out.sum().backward()

        self.assertTrue(wait_called, "trigger_wait() was never called")

        # Verify numerics: trigger_wait() must fire so the correct data
        # flows through. ACT wraps elem, so results must match elem directly.
        ref = elem.detach().unsqueeze(0)
        self.assertEqual(out.detach(), ref)

    def test_act_runtime_unwrap(self):
        """
        Verify that ACT inputs are resolved before the compiled graph
        executes.

        With inductor, triton kernels bypass __torch_dispatch__ entirely,
        so an un-waited ACT would silently feed stale data to the kernel.
        The aot_eager backend masks this because it runs graph ops through
        __torch_dispatch__ (which calls trigger_wait). This test uses a
        custom backend that asserts inputs are plain tensors to catch the
        problem regardless of backend.
        """

        def assert_no_act_backend(gm, example_inputs):
            from torch._dynamo.backends.common import aot_autograd

            def inner_compiler(gm, example_inputs):
                def compiled(args):
                    for i, a in enumerate(args):
                        self.assertNotIsInstance(
                            a,
                            AsyncCollectiveTensor,
                            lambda msg: f"{msg}\narg {i} is still an ACT — trigger_wait() "
                            "was not called before the compiled function",
                        )
                    return gm(*args)

                compiled._boxed_call = True
                return compiled

            return aot_autograd(fw_compiler=inner_compiler)(gm, example_inputs)

        compiled_fn = torch.compile(lambda x: x * 2, backend=assert_no_act_backend)

        # First call: triggers compilation.
        elem1 = torch.randn(4, 4)
        act1 = AsyncCollectiveTensor(elem1)
        r1 = compiled_fn(act1)
        self.assertEqual(r1, elem1 * 2)

        # Second call: dynamo reuses cached graph. process_inputs does
        # NOT run again — the runtime wrapper must unwrap ACTs.
        elem2 = torch.randn(4, 4)
        act2 = AsyncCollectiveTensor(elem2)
        r2 = compiled_fn(act2)
        self.assertEqual(r2, elem2 * 2)

    def test_direct_aot_top_level_act_path_accepts_plain_runtime_input(self):
        """
        Unlike torch.compile, direct AOTAutograd entry points do not have
        Dynamo input-type guards to force a recompile when a top-level ACT input
        is later a plain tensor. The runtime wait path must therefore guard
        before calling trigger_wait() on the recorded ACT input path.
        """
        from torch._functorch.aot_autograd import aot_function

        def fw_compiler(gm, example_inputs):
            return gm

        compiled_fn = aot_function(lambda x: x * 2, fw_compiler=fw_compiler)

        elem = torch.randn(4, 4)
        r1 = compiled_fn(AsyncCollectiveTensor(elem))
        self.assertEqual(r1, elem * 2)

        plain = torch.randn(4, 4)
        r2 = compiled_fn(plain)
        self.assertEqual(r2, plain * 2)

    def test_act_guard_recompiles(self):
        """
        Dynamo must recompile when an input switches between plain tensor
        and AsyncCollectiveTensor (or vice versa).
        """
        cnt = torch._dynamo.testing.CompileCounter()
        compiled_fn = torch.compile(lambda x: x * 2, backend=cnt)

        elem = torch.randn(4, 4)

        # Call 1: plain tensor — triggers first compilation.
        r1 = compiled_fn(elem)
        self.assertEqual(r1, elem * 2)
        self.assertEqual(cnt.frame_count, 1)

        # Call 2: ACT — should trigger a recompile because the input
        # type changed from Tensor to AsyncCollectiveTensor.
        act = AsyncCollectiveTensor(elem)
        r2 = compiled_fn(act)
        self.assertEqual(r2, elem * 2)
        self.assertEqual(cnt.frame_count, 2)

        # Call 3: plain tensor again — should reuse the first compiled
        # graph, no new compilation.
        r3 = compiled_fn(elem)
        self.assertEqual(r3, elem * 2)
        self.assertEqual(cnt.frame_count, 2)


if __name__ == "__main__":
    run_tests()
