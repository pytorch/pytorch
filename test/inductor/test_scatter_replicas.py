# Owner(s): ["module: inductor"]
import re
from unittest import mock

import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.choices import InductorChoices
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import (
    needs_fallback_due_to_atomic_add_limitations,
    run_and_get_code,
)
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    skipIfRocm,
)
from torch.testing._internal.triton_utils import requires_cuda_and_triton


DEVICE = "cuda"


class ScatterReplicasTestBase(TestCase):
    def setUp(self):
        super().setUp()
        counters.clear()
        torch.manual_seed(0)

    def compile_and_check(
        self, fn, *args, replicated=True, dynamic=None, atol=1e-3, rtol=1e-4
    ):
        # Atomics add in any order, so fp32 results differ from eager by rounding.
        expected = fn(*args)
        actual, code = run_and_get_code(torch.compile(fn, dynamic=dynamic), *args)
        self.assertEqual(actual, expected, atol=atol, rtol=rtol)
        self.assertEqual(counters["inductor"]["scatter_replicas"] > 0, replicated)
        return code


# Replicas need a small destination with at least 1024 writes per element.
@config.patch(scatter_replicas=True)
@instantiate_parametrized_tests
@requires_cuda_and_triton
@skipIfRocm(msg="replicas are calibrated for CUDA only")
class ScatterReplicasTest(ScatterReplicasTestBase):
    hw_classification = HardwareClassification.CUDA

    def inputs(self, n, rows, cols, dtype=torch.float32):
        index = torch.randint(0, rows, (n,), device=DEVICE)
        # Half of the writes go to one row, as with a default or padding id.
        index[: n // 2] = 3
        values = torch.randn(n, cols, device=DEVICE, dtype=dtype)
        return index, values

    def skip_without_atomics(self, dtype):
        # Such scatters fall back to eager before the replicas are considered.
        if needs_fallback_due_to_atomic_add_limitations(dtype):
            self.skipTest(f"no {dtype} atomics on this device")

    def test_index_put_keeps_producer_fused(self):
        def fn(index, values):
            table = torch.zeros(32, 64, device=index.device)
            return table.index_put((index,), values.sin(), accumulate=True)

        (code,) = self.compile_and_check(fn, *self.inputs(1 << 16, 32, 64))
        # The values are computed in the kernel that adds into the replicas.
        kernels = code.split("@triton.jit")[1:]
        self.assertTrue(any("tl.atomic_add(" in k and ".sin(" in k for k in kernels))

    @parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
    def test_index_add(self, dtype):
        self.skip_without_atomics(dtype)

        def fn(table, index, values):
            return table.index_add(0, index, values)

        index, values = self.inputs(1 << 16, 50, 32, dtype)
        table = torch.randn(50, 32, device=DEVICE, dtype=dtype)
        # Eager adds 16-bit values with 16-bit atomics; compare with the exact sum.
        expected = fn(table.double(), index, values.double()).to(dtype)
        actual = torch.compile(fn)(table, index, values)
        self.assertEqual(actual, expected, atol=1e-3, rtol=1e-2)
        self.assertGreater(counters["inductor"]["scatter_replicas"], 0)

    def test_low_precision_rounds_once(self):
        # The replicas accumulate in fp32 and round once, so the result is
        # closer to the exact sum than that of plain bf16 atomics.
        self.skip_without_atomics(torch.bfloat16)

        def fn(index, values):
            table = torch.zeros(8, 16, device=index.device, dtype=values.dtype)
            return table.index_put((index,), values, accumulate=True)

        index, values = self.inputs(1 << 16, 8, 16, torch.bfloat16)
        exact = fn(index, values.double())
        replicated = torch.compile(fn)(index, values)
        self.assertGreater(counters["inductor"]["scatter_replicas"], 0)
        torch._dynamo.reset()
        with config.patch(scatter_replicas=False):
            atomics = torch.compile(fn)(index, values)
        self.assertEqual(replicated, exact.bfloat16(), atol=0.07, rtol=1e-2)
        self.assertLess(
            (replicated.double() - exact).norm(), (atomics.double() - exact).norm()
        )

    @parametrize("dim", (0, 1))
    def test_scatter_add(self, dim):
        def fn(table, index, values):
            return table.scatter_add(dim, index, values)

        index, values = self.inputs(1 << 15, 16, 32)
        if dim == 1:
            index, values = self.inputs(1 << 20, 16, 1)
            index, values = index.view(32, -1), values.view(32, -1)
            table = torch.randn(32, 16, device=DEVICE)
        else:
            index = index[:, None].expand_as(values)
            table = torch.randn(16, 32, device=DEVICE)
        self.compile_and_check(fn, table, index, values, atol=1e-3, rtol=1e-4)

    def test_embedding_backward(self):
        weight = torch.randn(30, 64, device=DEVICE, requires_grad=True)
        index = torch.randint(0, 30, (512, 128), device=DEVICE)

        def fn(index):
            return F.embedding(index, weight, padding_idx=0).sum(1).square().sum()

        expected = torch.autograd.grad(fn(index), weight)
        actual = torch.autograd.grad(torch.compile(fn)(index), weight)
        self.assertEqual(actual, expected, atol=1e-3, rtol=1e-4)
        self.assertGreater(counters["inductor"]["scatter_replicas"], 0)

    def test_non_adjacent_index_dims(self):
        # The index tensors move to the front of the written positions.
        def fn(table, i, j, values):
            return torch.ops.aten.index_put(table, [i, None, j], values, True)

        i = torch.randint(0, 4, (1 << 15,), device=DEVICE)
        j = torch.randint(0, 5, (1 << 15,), device=DEVICE)
        values = torch.randn(1 << 15, 16, device=DEVICE)
        table = torch.randn(4, 16, 5, device=DEVICE)
        self.compile_and_check(fn, table, i, j, values)

    def test_inplace_on_graph_input(self):
        def fn(table, index, values):
            table.index_put_((index,), values, accumulate=True)

        index, values = self.inputs(1 << 15, 20, 64)
        table = torch.randn(20, 64, device=DEVICE)
        expected = table.clone()
        fn(expected, index, values)
        torch.compile(fn)(table, index, values)
        self.assertEqual(table, expected, atol=1e-3, rtol=1e-4)
        self.assertGreater(counters["inductor"]["scatter_replicas"], 0)

    def test_shared_base(self):
        # Two functional scatters into one base leave the base unchanged.
        def fn(base, i, j, values):
            a = base.index_put((i,), values, accumulate=True)
            b = base.index_put((j,), values * 2, accumulate=True)
            return a, b, base + 1

        i, values = self.inputs(1 << 15, 12, 64)
        j, _ = self.inputs(1 << 15, 12, 64)
        base = torch.randn(12, 64, device=DEVICE)
        self.compile_and_check(fn, base, i, j, values)
        self.assertEqual(counters["inductor"]["scatter_replicas"], 2)

    def test_fused_into_reduction(self):
        # A scatter whose values come from a row reduction, as in a norm
        # backward that also accumulates into a small table.
        def fn(x, w, index):
            y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w
            table = torch.zeros(16, x.shape[1], device=x.device)
            return y, table.index_put((index,), y, accumulate=True)

        x = torch.randn(1 << 15, 128, device=DEVICE)
        w = torch.randn(128, device=DEVICE)
        index = torch.randint(0, 16, (1 << 15,), device=DEVICE)
        self.compile_and_check(fn, x, w, index, atol=1e-3, rtol=1e-4)

    def test_few_writes_per_element_keep_atomics(self):
        def fn(table, index, values):
            return table.index_add(0, index, values)

        index, values = self.inputs(1 << 15, 1 << 14, 32)
        table = torch.randn(1 << 14, 32, device=DEVICE)
        self.compile_and_check(fn, table, index, values, replicated=False)

    @config.patch(combo_kernels=True)
    def test_combo_kernels(self):
        # Two scatters of one value into small tables, with combo kernels on.
        def fn(x, i1, i2):
            v = x * 0.5
            a = torch.zeros(16, 64, device=x.device).index_put(
                (i1,), v, accumulate=True
            )
            b = torch.zeros(24, 64, device=x.device).index_put(
                (i2,), v, accumulate=True
            )
            return a, b

        x = torch.randn(1 << 15, 64, device=DEVICE)
        i1, _ = self.inputs(1 << 15, 16, 64)
        i2, _ = self.inputs(1 << 15, 24, 64)
        (code,) = self.compile_and_check(fn, x, i1, i2, atol=1e-3, rtol=1e-4)
        self.assertEqual(counters["inductor"]["scatter_replicas"], 2)
        kernels = code.split("@triton.jit")[1:]
        # Both scatters add into their replicas in the kernel that computes the
        # value, and combo kernels group the zeroing and summing of replicas.
        self.assertTrue(any(k.count("tl.atomic_add(") == 2 for k in kernels))
        self.assertTrue(any("pid_offset" in k for k in kernels))

    @config.patch(cpp_wrapper=True)
    def test_cpp_wrapper(self):
        def fn(index, values):
            table = torch.zeros(8, 32, device=index.device)
            return table.index_put((index,), values, accumulate=True)

        self.compile_and_check(fn, *self.inputs(1 << 15, 8, 32), dynamic=True)

    def test_disabled(self):
        def fn(table, index, values):
            return table.index_add(0, index, values)

        index, values = self.inputs(1 << 15, 8, 32)
        table = torch.randn(8, 32, device=DEVICE)
        with config.patch(scatter_replicas=False):
            self.compile_and_check(fn, table, index, values, replicated=False)

    def test_deterministic_mode_keeps_fallback(self):
        def fn(table, index, values):
            return table.index_add(0, index, values)

        index, values = self.inputs(1 << 15, 8, 32)
        table = torch.randn(8, 32, device=DEVICE)
        with DeterministicGuard(True):
            self.compile_and_check(fn, table, index, values, replicated=False)

    def test_graph_budget(self):
        # Scatters fused into one kernel keep their replicas live together, so
        # a graph's replicas share one budget, and each scatter takes at most
        # half of what is left.
        budget = 1 << 20

        class SmallBudget(InductorChoices):
            def scatter_replicas(self, device, dtype, numel, writes, committed_bytes):
                l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
                committed_bytes += l2_bytes // 2 - budget
                return super().scatter_replicas(
                    device, dtype, numel, writes, committed_bytes
                )

        def fn(values, *indices):
            y = values.sin()
            return [
                torch.zeros(64, 32, device=y.device).index_put((i,), y, accumulate=True)
                for i in indices
            ]

        values = torch.randn(1 << 16, 32, device=DEVICE)
        indices = [torch.randint(0, 64, (1 << 16,), device=DEVICE) for _ in range(8)]
        with V.set_choices_handler(SmallBudget()):
            (code,) = self.compile_and_check(fn, values, *indices)
        replicas = [int(p) for p in re.findall(r"\(\((\d+), 64, 32\)", code)]
        self.assertEqual(sorted(replicas, reverse=True), [64, 32, 16, 8, 4, 2])
        self.assertLessEqual(sum(replicas) * 64 * 32 * 4, budget)

    def test_policy(self):
        choices = InductorChoices()
        device = torch.device(DEVICE)
        l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
        table_bytes = 1024 * 4
        self.assertEqual(
            choices.scatter_replicas(device, torch.float32, 1024, 1 << 20, 0), 64
        )
        # Rounded down to a power of 2 within half of the remaining budget.
        committed = l2_bytes // 2 - 6 * table_bytes
        self.assertEqual(
            choices.scatter_replicas(device, torch.float32, 1024, 1 << 20, committed), 2
        )
        self.assertEqual(
            choices.scatter_replicas(device, torch.float32, 1024, 1 << 20, l2_bytes), 1
        )

    def test_cudagraph_replay(self):
        # The replicas are zeroed again on every replay.
        def fn(index, values):
            table = torch.zeros(16, 64, device=index.device)
            return table.index_put((index,), values, accumulate=True)

        compiled = torch.compile(fn, mode="reduce-overhead")
        for _ in range(3):
            index, values = self.inputs(1 << 15, 16, 64)
            self.assertEqual(
                compiled(index, values), fn(index, values), atol=1e-3, rtol=1e-4
            )
        self.assertGreater(counters["inductor"]["scatter_replicas"], 0)

    def test_dynamic_writes(self):
        def fn(index, values):
            table = torch.zeros(10, 32, device=index.device)
            return table.index_put((index,), values, accumulate=True)

        compiled = torch.compile(fn, dynamic=True)
        for n in (1 << 15, 1 << 12, 7, 0):
            index, values = self.inputs(n, 10, 32)
            self.assertEqual(
                compiled(index, values), fn(index, values), atol=1e-3, rtol=1e-4
            )
        self.assertGreater(counters["inductor"]["scatter_replicas"], 0)

    def test_dynamic_table_keeps_atomics(self):
        # The limits on the replicas are only checked for static sizes.
        def fn(table, index, values):
            return table.index_add(0, index, values)

        compiled = torch.compile(fn, dynamic=True)
        for rows in (16, 40, 0):
            index, values = self.inputs(1 << 13 if rows else 0, max(rows, 4), 32)
            table = torch.randn(rows, 32, device=DEVICE)
            self.assertEqual(
                compiled(table, index, values),
                fn(table, index, values),
                atol=1e-3,
                rtol=1e-4,
            )
        self.assertEqual(counters["inductor"]["scatter_replicas"], 0)


class ScatterReplicasPolicyTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_declines(self):
        choices = InductorChoices()
        cuda = torch.device("cuda")
        small = (torch.float32, 1024, 1 << 22, 0)
        # Calibrated on CUDA only.
        for device in ("cpu", "xpu", "mps"):
            self.assertEqual(choices.scatter_replicas(torch.device(device), *small), 1)
        with mock.patch.object(torch.version, "hip", "7.0"):
            self.assertEqual(choices.scatter_replicas(cuda, *small), 1)
        # Larger destinations and fewer writes per element lose to atomics on
        # uniform indices.
        for dtype, numel, writes in (
            (torch.float32, 1 << 17, 1 << 34),
            (torch.bfloat16, 8192, 1 << 30),
            (torch.float32, 1024, 1 << 19),
            (torch.float32, 1 << 15, 1 << 27),
            # Uncalibrated, and Triton has no 8- or 16-bit integer atomics.
            (torch.int16, 1024, 1 << 22),
        ):
            self.assertEqual(choices.scatter_replicas(cuda, dtype, numel, writes, 0), 1)


@config.patch(scatter_replicas=True)
class ScatterReplicasCpuTest(ScatterReplicasTestBase):
    hw_classification = HardwareClassification.CPU

    def test_cpu_keeps_atomics(self):
        def fn(table, index, values):
            return table.index_add(0, index, values)

        index = torch.randint(0, 8, (1 << 15,))
        values = torch.randn(1 << 15, 32)
        table = torch.randn(8, 32)
        self.compile_and_check(fn, table, index, values, replicated=False)


if __name__ == "__main__":
    run_tests()
