# Owner(s): ["module: inductor"]

import ast
from unittest.mock import patch

import torch
from torch._dynamo.testing import CompileCounterWithBackend
from torch._inductor import config, row_scatter_scheduling as row_scatter
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
)


MARKER = "# row-scatter: one source per tile"


class TestRowScatter(TestCase):
    hw_classification = HardwareClassification.CUDA

    @parametrize("length", [8, 16])
    def test_launch_count(self, device, length):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")

        def fn(base, *rows):
            for index, row in enumerate(rows):
                base = base.select_scatter(row, 0, index)
            return base

        base = torch.randn(19, 2051, device=device)
        rows = [torch.randn_like(base[0]) for _ in range(length)]
        with (
            config.patch(reinplace_scatter_chain_threshold=1, fx_graph_cache=False),
            patch.object(row_scatter, "profitable", return_value=True),
        ):
            actual, sources = run_and_get_code(
                torch.compile(fn, fullgraph=True), base, *rows
            )
        self.assertEqual(actual, fn(base, *rows), rtol=0, atol=0)
        self.assertTrue(any(MARKER in source for source in sources))
        self.assertEqual(sum(source.count(".run(") for source in sources), 1)

    @parametrize("gate", ["choices", "backend", "memory", "cycle"])
    def test_common_fusion_gates(self, device, gate):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")
        from torch._inductor.choices import InductorChoices
        from torch._inductor.codegen.triton import TritonScheduling
        from torch._inductor.scheduler import Scheduler

        def fn(base, *rows):
            for index, row in enumerate(rows):
                base = base.select_scatter(row.relu(), 0, index)
            return base

        base = torch.randn(19, 71, device=device)
        rows = [torch.randn_like(base[0]) for _ in range(8)]
        owner, method = {
            "choices": (InductorChoices, "can_fuse"),
            "backend": (TritonScheduling, "can_fuse_vertical"),
            "memory": (Scheduler, "can_fusion_increase_peak_memory"),
            "cycle": (Scheduler, "will_fusion_create_cycle"),
        }[gate]
        with (
            config.patch(reinplace_scatter_chain_threshold=1, fx_graph_cache=False),
            patch.object(row_scatter, "profitable", return_value=True),
            patch.object(
                owner, method, return_value=gate in ("memory", "cycle")
            ) as check,
        ):
            actual, source = run_and_get_code(
                torch.compile(fn, fullgraph=True), base, *rows
            )
        self.assertEqual(actual, fn(base, *rows), rtol=0, atol=0)
        self.assertGreater(check.call_count, 0)
        self.assertFalse(any(MARKER in code for code in source))

    def test_common_fusion_creation(self, device):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")
        from torch._inductor.scheduler import BaseScheduling

        groups = []
        original = BaseScheduling.fuse

        def fuse(backend, producer, consumer):
            result = original(backend, producer, consumer)
            if isinstance(result, row_scatter.RowScatterGroup):
                groups.append(len(result.get_nodes()))
            return result

        def fn(base, *rows):
            for index, row in enumerate(rows):
                base = base.select_scatter(row.relu(), 0, index)
            return base + 1

        base = torch.randn(19, 71, device=device)
        rows = [torch.randn_like(base[0]) for _ in range(8)]
        with (
            config.patch(
                reinplace_scatter_chain_threshold=1,
                max_fusion_size=2,
                fx_graph_cache=False,
            ),
            patch.object(row_scatter, "profitable", return_value=True),
            patch.object(BaseScheduling, "fuse", fuse),
        ):
            actual = torch.compile(fn, fullgraph=True)(base, *rows)
        self.assertEqual(actual, fn(base, *rows), rtol=0, atol=0)
        self.assertTrue(groups)
        self.assertLessEqual(max(groups), 2)

    def test_fusion_benchmark(self, device):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")

        def fn(base, *rows):
            for index, row in enumerate(rows):
                base = base.select_scatter(row, 0, index)
            return base

        base = torch.randn(19, 2051, device=device)
        rows = [torch.randn_like(base[0]) for _ in range(8)]
        with (
            config.patch(
                reinplace_scatter_chain_threshold=1,
                benchmark_fusion=True,
                fx_graph_cache=False,
            ),
            patch.object(row_scatter, "profitable", return_value=True),
        ):
            actual = torch.compile(fn, fullgraph=True)(base, *rows)
        self.assertEqual(actual, fn(base, *rows), rtol=0, atol=0)

    @parametrize("threshold", [-1, 1])
    @parametrize(
        "case",
        [
            "bf16",
            "fp16",
            "double",
            "int",
            "boolean",
            "transpose",
            "other_axis",
            "sliced",
            "expanded",
            "cast",
            "rank3",
            "negative",
            "alias",
            "subgraph",
            "duplicate",
            "live",
            "producer",
            "dependent",
            "rank1",
            "unit_dim",
            "cast_int",
            "bits",
            "channels_last",
            "broadcast_base",
        ],
    )
    def test_semantics(self, device, threshold, case):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")
        dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "double": torch.float64,
            "int": torch.int64,
            "boolean": torch.bool,
            "cast": torch.bfloat16,
            "cast_int": torch.int32,
            "bits": torch.float64,
        }.get(case, torch.float32)

        def tensor(shape, dtype=dtype):
            return torch.randint(
                0, 2 if dtype == torch.bool else 119, shape, device=device, dtype=dtype
            )

        x = tensor((17, 29, 71) if case == "rank3" else (17, 2051))
        if case == "channels_last":
            x = tensor((3, 19, 7, 11)).contiguous(memory_format=torch.channels_last)
        if case == "broadcast_base":
            x = tensor((1, 71)).expand(17, 71)
        if case == "rank1":
            x = tensor((71,))
        if case == "unit_dim":
            x = tensor((1, 19, 71))
        if case == "transpose":
            x = x.T
        axis = 1 if case in ("rank3", "other_axis", "unit_dim", "channels_last") else 0
        shape = (*x.shape[:axis], *x.shape[axis + 1 :])
        idx = [3, -1, 0, 7, 2, 8, 4, 9]
        if case == "duplicate":
            idx[-1] = idx[0]
        rows = [tensor(shape) for _ in idx]
        if case == "sliced":
            rows = [tensor((3 * shape[0] + 1,))[1::3] for _ in rows]
        if case == "bits":
            for r in rows:
                r[:4] = r.new_tensor([float("nan"), -0.0, float("inf"), float("-inf")])
        if case in ("cast", "cast_int"):
            rows = [torch.randn(shape, device=device) for _ in rows]
        if case == "expanded":
            rows = [r[:1].expand(shape) for r in rows]
        if case == "alias":
            rows[0], rows[1] = x.select(axis, idx[1]), x.select(axis, idx[0])

        def fn(base, *updates):
            y = base
            for i, (index, update) in enumerate(zip(idx, updates)):
                if case == "dependent" and i == 5:
                    update = y.select(axis, idx[0]).relu()
                y = y.select_scatter(
                    update.relu() if case == "producer" else update, axis, index
                )
                if i == 3:
                    middle = y
            if case == "live":
                return y, middle
            return (y, base.sum()) if case == "subgraph" else (y,)

        original = x.clone()
        expected = fn(x, *rows)
        # Isolate legality from the profitability decision for small shapes.
        with (
            patch.object(row_scatter, "profitable", return_value=True),
            config.patch(
                reinplace_scatter_chain_threshold=threshold, fx_graph_cache=False
            ),
        ):
            got, src = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=False), x, *rows
            )
        self.assertEqual(got, expected, rtol=0, atol=0)
        self.assertEqual(x, original, rtol=0, atol=0)
        if case == "bits":
            self.assertEqual(got[0].view(torch.int64), expected[0].view(torch.int64))
        for a, b in zip(got, expected):
            self.assertEqual(a.stride(), b.stride())
            self.assertEqual(a.storage_offset(), b.storage_offset())
        self.assertNotEqual(got[0].data_ptr(), x.data_ptr())
        hit = any(MARKER in s for s in src)
        if case in ("live", "dependent"):
            # Subchains can legally fuse. The returned versions and reads must survive.
            return
        # A reinplaced chain may fuse the disjoint prefix before a repeated write.
        self.assertEqual(hit, case != "duplicate" or threshold == 1)

    @parametrize("threshold", [-1, 1])
    def test_symbolic_replay(self, device, threshold):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")

        def fn(x, *rows):
            for i, r in enumerate(rows):
                x = x.select_scatter(r, 1, -i - 1)
            return x

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        with (
            config.patch(
                reinplace_scatter_chain_threshold=threshold, fx_graph_cache=False
            ),
            patch.object(row_scatter, "profitable", return_value=True),
        ):
            for i, (h, w, step) in enumerate([(79, 43, 2), (131, 61, 3), (89, 49, 4)]):
                x = torch.randn(w, h, device=device, dtype=torch.float16).T
                rows = [
                    torch.randn(h * step, device=device, dtype=x.dtype)[1::step]
                    for _ in range(8)
                ]
                if i == 0:
                    got, src = run_and_get_code(compiled, x, *rows)
                    self.assertTrue(any(MARKER in s for s in src))
                else:
                    got = compiled(x, *rows)
                self.assertEqual(got, fn(x, *rows), rtol=0, atol=0)
                self.assertEqual(got.stride(), x.stride())
        self.assertEqual(counter.frame_count, 1)

    @parametrize("threshold", [-1, 1])
    def test_observable_writes(self, device, threshold):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")

        def fn(x, source, *rows):
            y = x.select_scatter(source, 0, 1)
            source.add_(11)
            for i, row in enumerate(rows):
                y = y.select_scatter(row, 0, i + 2)
            return y, source

        base = torch.randn(19, 71, device=device)
        rows = [torch.randn_like(base[0]) for _ in range(7)]
        ref = base.clone()
        expected = fn(ref, ref[3], *rows)
        with (
            config.patch(
                reinplace_scatter_chain_threshold=threshold, fx_graph_cache=False
            ),
            patch.object(row_scatter, "profitable", return_value=True),
        ):
            actual = torch.compile(fn, fullgraph=True)(base, base[3], *rows)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(base, ref, atol=0, rtol=0)

    @parametrize("threshold", [-1, 1])
    def test_runtime_index_collision(self, device, threshold):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")

        def fn(x, idx, *rows):
            for i, row in enumerate(rows[:-1]):
                x = x.select_scatter(row, 0, i)
            return x.select_scatter(rows[-1], 0, idx)

        base = torch.randn(19, 71, device=device)
        rows = [torch.randn_like(base[0]) for _ in range(8)]
        with (
            config.patch(
                reinplace_scatter_chain_threshold=threshold, fx_graph_cache=False
            ),
            patch.object(row_scatter, "profitable", return_value=True),
        ):
            compiled = torch.compile(fn, fullgraph=True, dynamic=True)
            first, code = run_and_get_code(compiled, base, 12, *rows)
            self.assertTrue(any(MARKER in s for s in code))
            self.assertEqual(first, fn(base, 12, *rows), atol=0, rtol=0)
            for idx in (13, 3, -1):
                self.assertEqual(
                    compiled(base, idx, *rows), fn(base, idx, *rows), atol=0, rtol=0
                )

    @parametrize("threshold", [-1, 1])
    @parametrize("overlap", [False, True])
    @parametrize("offset", [1, 2])
    def test_backing_storage(self, device, threshold, overlap, offset):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")
        # The existing lowering may lose offset/padding or even values from
        # overlapping views. Never widen this optimization to that case.
        x = torch.arange(4096, device=device).as_strided(
            (17, 71), (1, 1) if overlap else (80, 1), offset
        )
        rows = [torch.full_like(x[0], i + 1) for i in range(8)]

        def fn(x, *rows):
            for i, row in enumerate(rows):
                x = x.select_scatter(row, 0, i)
            return x

        with config.patch(
            fx_graph_cache=False, reinplace_scatter_chain_threshold=threshold
        ):
            with patch.object(row_scatter, "match_plan", return_value=None):
                baseline, baseline_src = run_and_get_code(
                    torch.compile(fn, fullgraph=True), x, *rows
                )
            with patch.object(row_scatter, "profitable", return_value=True):
                actual, src = run_and_get_code(
                    torch.compile(fn, fullgraph=True), x, *rows
                )
        self.assertEqual(any(MARKER in s for s in src), not overlap)
        if overlap:
            # The stock kernel writes overlapping addresses. Comparing two
            # executions of that kernel is not a deterministic reference.
            def kernel_bodies(sources):
                return [
                    [ast.dump(stmt) for stmt in node.body]
                    for source in sources
                    for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.FunctionDef)
                    and node.name.startswith("triton_")
                ]

            self.assertTrue(kernel_bodies(baseline_src))
            self.assertEqual(kernel_bodies(src), kernel_bodies(baseline_src))
            self.assertEqual(actual.stride(), baseline.stride())
        else:
            expected = fn(x, *rows)
            self.assertEqual(actual.stride(), expected.stride())
            self.assertEqual(actual.storage_offset(), expected.storage_offset())
            self.assertEqual(
                actual.untyped_storage().nbytes(), expected.untyped_storage().nbytes()
            )
            # The prefix, row padding and suffix are observable with as_strided.
            self.assertEqual(
                actual.as_strided((4096,), (1,), 0),
                expected.as_strided((4096,), (1,), 0),
                atol=0,
                rtol=0,
            )

    @parametrize("epilogue", [False, True])
    def test_backing_changes_on_replay(self, device, epilogue):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")

        def fn(base, *rows):
            for i, row in enumerate(rows):
                base = base.select_scatter(row, 0, i)
            return base + 1 if epilogue else base

        base = torch.randn(17, 31, device=device)
        rows = [torch.randn_like(base[0]) for _ in range(8)]
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, dynamic=False, fullgraph=True)
        with (
            config.patch(
                fx_graph_cache=False,
                reinplace_scatter_chain_threshold=1 if epilogue else -1,
            ),
            patch.object(row_scatter, "profitable", return_value=True),
        ):
            _, src = run_and_get_code(compiled, base, *rows)
            self.assertTrue(any(MARKER in s for s in src))
            for offset in (0, 1, 31):
                backing = torch.randn(23 * 31, device=device)
                view = backing.as_strided(base.shape, base.stride(), offset)
                actual, expected = compiled(view, *rows), fn(view, *rows)
                self.assertEqual(actual.storage_offset(), expected.storage_offset())
                self.assertEqual(
                    actual.untyped_storage().nbytes(),
                    expected.untyped_storage().nbytes(),
                )
                if epilogue:
                    self.assertEqual(actual, expected, atol=0, rtol=0)
                else:
                    self.assertEqual(
                        actual.as_strided(backing.shape, (1,), 0),
                        expected.as_strided(backing.shape, (1,), 0),
                        atol=0,
                        rtol=0,
                    )
        self.assertEqual(counter.frame_count, 1)

    def test_backward(self, device):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")
        x = torch.randn(17, 129, device=device, requires_grad=True)
        rows = tuple(
            torch.randn(129, device=device, requires_grad=True) for _ in range(8)
        )

        def fn(base, *rows):
            for i, row in enumerate(rows):
                base = base.select_scatter(row, 0, i)
            return base

        tangent = torch.randn_like(x)
        inputs = (x, *rows)
        expected = fn(*inputs)
        grads = torch.autograd.grad(expected, inputs, tangent)
        with (
            config.patch(fx_graph_cache=False),
            patch.object(row_scatter, "profitable", return_value=True),
        ):
            actual = torch.compile(fn, fullgraph=True)(*inputs)
            self.assertEqual(actual, expected, atol=0, rtol=0)
            self.assertEqual(
                torch.autograd.grad(actual, inputs, tangent), grads, atol=0, rtol=0
            )

    @parametrize(
        "height, width, length, hit",
        [(4096, 8193, 8, True), (256, 1024, 8, False), (4096, 8192, 3, False)],
    )
    def test_default_cost(self, device, height, width, length, hit):
        if torch.version.hip:
            self.skipTest("CUDA Triton codegen")

        def fn(x, *rows):
            for i, r in enumerate(rows):
                x = x.select_scatter(r, 0, i)
            return x

        x = torch.randn(height, width, device=device)
        rows = [torch.randn_like(x[0]) for _ in range(length)]
        result, src = run_and_get_code(
            torch.compile(fn, fullgraph=True, dynamic=False), x, *rows
        )
        self.assertEqual(result, fn(x, *rows), rtol=0, atol=0)
        self.assertEqual(any(MARKER in s for s in src), hit)


instantiate_device_type_tests(TestRowScatter, globals(), only_for=("cuda",))
if __name__ == "__main__":
    run_tests()
