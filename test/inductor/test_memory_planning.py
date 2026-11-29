# Owner(s): ["module: inductor"]

import re
import sys
import unittest
from types import SimpleNamespace

from torch.testing._internal.common_utils import IS_CI, IS_WINDOWS
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU, requires_gpu


if IS_WINDOWS and IS_CI:
    sys.stderr.write(
        "Windows CI does not have necessary dependencies for test_memory_planning yet\n"
    )
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("requires sympy/functorch/filelock")

import torch
from torch._C import FileCheck
from torch._dynamo.utils import same
from torch._inductor import config
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code, run_and_get_cpp_code
from torch.export import Dim
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_LINUX,
    parametrize,
    TEST_WITH_ROCM,
    TEST_WITH_SLOW,
)


try:
    from .test_aot_inductor import AOTIRunnerUtil
except ImportError:
    from test_aot_inductor import (  # @manual=fbcode//caffe2/test/inductor:test_aot_inductor-library
        AOTIRunnerUtil,
    )


device_module = torch.get_device_module(GPU_TYPE)


def _planner_pools_by_stream(code):
    """Map each stream context to the memory planning pools allocated from in it."""
    stream, buf_to_pool, pools = None, {}, {}
    for line in map(str.strip, code.splitlines()):
        if m := re.match(r"with (default_stream|stream\d+):", line):
            stream = m[1]
        elif m := re.match(r"(\w+) = alloc_from_pool\((pool\d+),", line):
            buf_to_pool[m[1]] = m[2]
            pools.setdefault(stream, set()).add(m[2])
        elif m := re.match(r"(\w+) = (\w+)\s+# alloc", line):
            buf_to_pool[m[1]] = buf_to_pool[m[2]]
            pools.setdefault(stream, set()).add(buf_to_pool[m[1]])
    return pools


class TestMemoryPlanningOutputGroups(TestCase):
    class FakeBuffer:
        def __init__(self, name):
            self._name = name

        def get_name(self):
            return self._name

    class FakeOutputNode:
        def get_name(self):
            return "OUTPUT"

    @staticmethod
    def make_line(cls, *args):
        line = object.__new__(cls)
        line.wrapper = None
        if cls.__name__ == "AllocateLine":
            (line.node,) = args
            line.comm_buffer = False
        else:
            line.node, line.reused_as = args
            line.delete_old = True
            line.comm_buffer = False
        return line

    def compute_single_group(self, *, graph_outputs=(), scheduler_buffers=None):
        from torch._inductor.codegen.memory_planning import MemoryPlanner
        from torch._inductor.codegen.wrapper import AllocateLine, ReuseLine
        from torch._inductor.virtualized import V

        old = self.FakeBuffer("buf16")
        alias = self.FakeBuffer("buf48")
        fake_graph = SimpleNamespace(
            get_output_names=lambda: list(graph_outputs),
            scheduler=SimpleNamespace(name_to_buf=scheduler_buffers or {}),
        )

        planner = MemoryPlanner(wrapper=None)
        lines = [
            self.make_line(AllocateLine, old),
            self.make_line(ReuseLine, old, alias),
        ]
        with V.set_graph_handler(fake_graph):
            planner.compute_buffer_groups(lines)

        self.assertEqual(len(planner.buffer_groups), 1)
        return planner.buffer_groups[0]

    def test_reused_graph_output_group_is_output(self):
        group = self.compute_single_group(graph_outputs=("buf48",))
        self.assertEqual(group.names, ["buf16", "buf48"])
        self.assertTrue(group.is_output)

    def test_reused_scheduler_output_user_group_is_output(self):
        scheduler_buffers = {
            "buf48": SimpleNamespace(
                users=[SimpleNamespace(node=self.FakeOutputNode())],
            )
        }
        group = self.compute_single_group(scheduler_buffers=scheduler_buffers)
        self.assertEqual(group.names, ["buf16", "buf48"])
        self.assertTrue(group.is_output)


@requires_gpu()
@config.patch(memory_planning=True)
@instantiate_parametrized_tests
class TestMemoryPlanning(TestCase):
    device = GPU_TYPE

    @parametrize("memory_pool", ("none", "intermediates", "outputs", "combined"))
    def test_branched_concat_projection_subgraph(self, memory_pool):
        """
        Two branches over one input, concatenated and projected. The outputs mix a
        graph input, a derived tensor, and a slice of that derived tensor, which is
        the combination that exercises buffer grouping and is_output classification.
        """

        class BranchedConcatProjection(torch.nn.Module):
            def forward(
                self, x, side_input, branch_0_weight, branch_1_weight, out_weight
            ):
                branch_0 = torch.relu(x.matmul(branch_0_weight))
                branch_1 = torch.sigmoid(x.matmul(branch_1_weight))
                concatenated = torch.cat([branch_0, branch_1, side_input], dim=1)
                projected = concatenated.matmul(out_weight)
                updated = (projected + x[:, :20]).view_as(projected)
                return (x, updated, updated[:, :5], projected)

        model = BranchedConcatProjection()
        args = (
            torch.randn((6, 40), device=self.device),
            torch.randn((6, 8), device=self.device),
            torch.randn((40, 12), device=self.device),
            torch.randn((40, 10), device=self.device),
            torch.randn((30, 20), device=self.device),
        )
        expected = model(*args)

        with config.patch(memory_pool=memory_pool):
            compiled = torch.compile(model, fullgraph=True)
            result, code = run_and_get_cpp_code(compiled, *args)

        self.assertTrue(same(expected, result))
        FileCheck().check("alloc_from_pool(pool").run(code)

    @parametrize("memory_pool", ("none", "intermediates", "outputs", "combined"))
    def test_sliced_update_softmax_subgraph(self, memory_pool):
        """
        Repeated split-update-concat over the tail columns of a tensor, then a softmax
        reduction. Each concat produces a short-lived buffer whose slices alias the
        previous one, so the planner sees a chain of overlapping live ranges.
        """

        class SlicedUpdateSoftmax(torch.nn.Module):
            def forward(self, x, side_input, weight, bias):
                logits = torch.nn.functional.linear(x, weight, bias)
                split = 4
                updated = logits[:, split:] + side_input.sum(dim=1, keepdim=True)
                logits = torch.cat([logits[:, :split], updated], dim=1)
                logits = torch.cat([logits[:, :split], logits[:, split:] + 0.25], dim=1)
                probs = torch.nn.functional.softmax(logits, dim=-1)
                pooled = probs[:, split:].sum(dim=1, keepdim=True)
                return pooled, torch.logit(pooled, eps=1e-6), probs

        model = SlicedUpdateSoftmax()
        # Keep the weight small so the softmax stays unsaturated. With unit-variance
        # weights the logits reach a magnitude where the pooled probability rounds to
        # 1.0 in fp32, and torch.logit then returns +/-inf, which makes the
        # eager-vs-compiled comparison flip on a 1e-7 difference. eps is large enough
        # to stay representable in fp32 so the clamp is identical on both sides.
        args = (
            torch.randn((6, 128), device=self.device),
            torch.randn((6, 5), device=self.device),
            torch.randn((10, 128), device=self.device) * 0.1,
            torch.randn((10,), device=self.device),
        )
        expected = model(*args)

        with config.patch(memory_pool=memory_pool):
            compiled = torch.compile(model, fullgraph=True)
            result, code = run_and_get_cpp_code(compiled, *args)

        self.assertTrue(same(expected, result))
        FileCheck().check("alloc_from_pool(pool").run(code)

    @parametrize("memory_pool", ("none", "intermediates", "outputs", "combined"))
    def test_broadcast_gated_slice_subgraph(self, memory_pool):
        """
        A [B, 1] gate broadcast-multiplied into the tail columns, then re-concatenated.
        The gated intermediate is both consumed by the concat and returned as an
        output, so one buffer is simultaneously live as an intermediate and an output.
        """

        class BroadcastGatedSlice(torch.nn.Module):
            def forward(self, x, gate_input_0, gate_input_1, weight, gate_weight):
                logits = x.matmul(weight)
                ones_column = torch.ones(
                    logits.size(0), 1, device=logits.device, dtype=logits.dtype
                )
                gate_input = torch.cat([ones_column, gate_input_0, gate_input_1], dim=1)
                gate = torch.sigmoid(gate_input.matmul(gate_weight))
                split = 4
                updated = logits[:, split:] * gate
                logits = torch.cat([logits[:, :split], updated], dim=1)
                return logits, updated, gate

        model = BroadcastGatedSlice()
        args = (
            torch.randn((6, 128), device=self.device),
            torch.randn((6, 7), device=self.device),
            torch.randn((6, 5), device=self.device),
            torch.randn((128, 10), device=self.device),
            torch.randn((13, 1), device=self.device),
        )
        expected = model(*args)

        with config.patch(memory_pool=memory_pool):
            compiled = torch.compile(model, fullgraph=True)
            result, code = run_and_get_cpp_code(compiled, *args)

        self.assertTrue(same(expected, result))
        FileCheck().check("alloc_from_pool(pool").run(code)

    @parametrize("memory_pool", ("none", "intermediates", "outputs", "combined"))
    def test_cloned_inplace_slice_subgraph(self, memory_pool):
        """
        An in-place slice update applied to a clone while the original is still live as
        an output. The clone is distinct storage that the planner must not alias onto
        the tensor it was cloned from.
        """

        class ClonedInplaceSlice(torch.nn.Module):
            def forward(self, x, weight, bias):
                logits = torch.nn.functional.linear(x, weight, bias)
                cloned = logits.clone().detach()
                split = 4
                cloned[:, split:] += 0.25
                probs = torch.nn.functional.softmax(cloned, dim=-1)
                pooled = probs[:, split:].sum(dim=1, keepdim=True)
                return pooled, torch.logit(pooled, eps=1e-6), logits, probs

        model = ClonedInplaceSlice()
        # See test_sliced_update_softmax_subgraph: the weight is scaled down to keep the
        # softmax unsaturated so torch.logit stays finite.
        args = (
            torch.randn((6, 128), device=self.device),
            torch.randn((10, 128), device=self.device) * 0.1,
            torch.randn((10,), device=self.device),
        )
        expected = model(*args)

        with config.patch(memory_pool=memory_pool):
            compiled = torch.compile(model, fullgraph=True)
            result, code = run_and_get_cpp_code(compiled, *args)

        self.assertTrue(same(expected, result))
        FileCheck().check("alloc_from_pool(pool").run(code)

    def _generate(self, *, device):
        """
        Generate a simple test case that has multiple simultaneously-live intermediate tensors.
        """

        class Foo(torch.nn.Module):
            def forward(self, x, y, z):
                t0 = x.matmul(y)
                t1 = x.matmul(z)
                t0 = x.transpose(0, 1).matmul(t1)
                t1 = x.matmul(t0)
                return t0.sum() + t1.sum()

        x = torch.randn((3, 2), device=device)
        y = torch.randn((2, 4), device=device)
        z = torch.randn((2, 3), device=device)
        return (Foo(), (x, y, z))

    def test_python_wrapper(self):
        f, args = self._generate(device=GPU_TYPE)
        compiled = torch.compile(f, dynamic=True)
        result, code = run_and_get_cpp_code(compiled, *args)

        FileCheck().check(
            "pool1 = empty_strided_"
            + GPU_TYPE
            + "((4*s27*s77 + align(4*s77*s77), ), (1, )"
        ).check_next(
            "buf0 = alloc_from_pool(pool1, 0, torch.float32, (s77, s77), (s77, 1))"
        ).check("buf1 = alloc_from_pool(pool1, align(4*s77*s77),").run(code)
        self.assertTrue(same(f(*args), result))

    def test_cpp_wrapper(self):
        f, args = self._generate(device=GPU_TYPE)
        compiled = torch.compile(f, dynamic=True)
        with config.patch({"cpp_wrapper": True}):
            result, code = run_and_get_cpp_code(compiled, *args)

        FileCheck().check(
            "aoti_torch__alloc_from_pool(pool1, 0, cached_torch_dtype_float32, 2, int_array_2, int_array_3, &tmp_tensor_handle_0)"
        ).check_next("auto buf0 = RAIIAtenTensorHandle(tmp_tensor_handle_0);").check(
            "auto buf1 = RAIIAtenTensorHandle(tmp_tensor_handle_1);"
        ).run(code)
        self.assertTrue(same(f(*args), result))

    def test_aoti(self):
        f, args = self._generate(device=GPU_TYPE)
        dim0_x = Dim("dim0_x", min=1, max=2048)
        dynamic_shapes = ({0: dim0_x}, None, None)
        result, code = run_and_get_cpp_code(
            lambda: AOTIRunnerUtil.run(f, args, dynamic_shapes=dynamic_shapes)
        )

        FileCheck().check(
            "int64_t int_array_0[] = {24L + align(12L*s6), };"
        ).check_next("int64_t int_array_1[] = {1L, };").check_next(
            "AtenTensorHandle pool1_handle;"
        ).check_next(
            "aoti_torch_empty_strided(1, int_array_0, int_array_1,"
        ).check_next("RAIIAtenTensorHandle pool1(pool1_handle);").check_next(
            "int64_t int_array_2[] = {s6, 3L};"
        ).check_next("int64_t int_array_3[] = {3L, 1L};").check_next(
            "AtenTensorHandle tmp_tensor_handle_0;"
        ).check_next("aoti_torch__alloc_from_pool(pool1, 0").run(code)
        self.assertTrue(same(f(*args), result))

    @config.patch(memory_pool="intermediates")
    def test_unbacked_input_dim_pools(self):
        """
        Buffers sized by an unbacked input dim plan like buffers sized by a backed
        dim: the dim is defined before any of them is allocated.
        """

        def f(x, w):
            for _ in range(4):
                x = torch.relu(x @ w)
            return x

        w = torch.randn(64, 64, device=self.device)
        pool_counts = []
        for mark in (
            torch._dynamo.decorators.mark_dynamic,
            torch._dynamo.decorators.mark_unbacked,
        ):
            torch._dynamo.reset()
            x = torch.randn(37, 64, device=self.device)
            mark(x, 0)
            result, code = run_and_get_cpp_code(torch.compile(f, fullgraph=True), x, w)
            self.assertTrue(same(f(x, w), result))
            pool_counts.append(len(re.findall(r"^\s*pool\d+ = ", code, re.MULTILINE)))
        self.assertEqual(pool_counts[0], pool_counts[1])

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_data_dependent_size_pools(self):
        """
        Buffers sized by a data-dependent size only go to pools created after
        that size is computed.
        """

        def f(x, w):
            h = torch.relu(x @ w)
            selected = h[x[:, 0] > 0]
            return torch.relu(torch.relu(selected @ w) @ w).sum(0) + h.sum(0)

        x = torch.randn(37, 64, device=self.device)
        w = torch.randn(64, 64, device=self.device)
        result, code = run_and_get_cpp_code(torch.compile(f, fullgraph=True), x, w)
        self.assertTrue(same(f(x, w), result))

        defined = set()
        pools_with_unbacked_size = 0
        for line in code.splitlines():
            if match := re.match(r"\s*(u\d+) = ", line):
                defined.add(match.group(1))
            elif re.match(r"\s*pool\d+ = ", line):
                symbols = set(re.findall(r"\bu\d+\b", line))
                self.assertLessEqual(symbols, defined, line)
                pools_with_unbacked_size += bool(symbols)
        self.assertGreater(pools_with_unbacked_size, 0)

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_ROCM or TEST_WITH_SLOW,
        "https://github.com/pytorch/pytorch/issues/168171",
    )
    @config.patch({"triton.autotune_at_compile_time": False})
    def test_unbacked_symint(self):
        # when allocation's size has unbacked symints
        # the unbacked symints are only available after computed
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Repro(torch.nn.Module):
            def forward(self, x, y):
                x = x + 1
                u0 = x.item()
                torch._check(u0 >= 1)
                s0 = y.size(0)
                expr = u0 * s0
                sevens = torch.empty_strided(
                    size=(10, expr, 32), stride=(expr * 32, 32, 1), device=x.device
                ).fill_(7)
                return sevens * 3

        example_inputs = (
            torch.scalar_tensor(2, dtype=torch.int, device=self.device),
            torch.ones(8, device=self.device),
        )
        model = Repro().to(self.device)
        result, code = run_and_get_cpp_code(
            lambda: AOTIRunnerUtil.run(model, example_inputs)
        )
        self.assertTrue(same(model(*example_inputs), result))

        def find_code(pattern, pos=0):
            match = re.compile(pattern).search(code, pos)
            if match is None:
                self.fail(f"Expected to find {pattern!r} in generated code")
            return match

        # Check allocation is done after the unbacked symint is computed. The
        # exact int_array_N names are not stable, so capture the emitted names
        # and verify the calls use the matching shape/stride arrays.
        u0_match = find_code(r"auto u0 = u0_raw;")
        pool_shape = find_code(
            r"const int64_t (?P<name>int_array_\d+)\[\] = \{10L, 8L\*u0, 32L\};",
            u0_match.end(),
        )
        pool_stride = find_code(
            r"const int64_t (?P<name>int_array_\d+)\[\] = \{256L\*u0, 32L, 1L\};",
            pool_shape.end(),
        )
        pool_handle = find_code(r"AtenTensorHandle pool0_handle;", pool_stride.end())
        empty_strided = find_code(
            rf"aoti_torch_empty_strided\(3, {pool_shape.group('name')}, {pool_stride.group('name')},",
            pool_handle.end(),
        )
        pool0_raii = find_code(
            r"RAIIAtenTensorHandle pool0\(pool0_handle\);", empty_strided.end()
        )

        # all AtenTensorHandle allocated using aoti_torch__alloc_from_pool are wrapped with RAIIAtenTensorHandle
        # otherwise we'll have memory leak
        FileCheck().check_count(
            "aoti_torch__alloc_from_pool(pool1", 1, exactly=True
        ).check_count("aoti_torch__alloc_from_pool(pool0", 1, exactly=True).run(code)

        array_decls = {
            match.group("name"): match
            for match in re.finditer(
                r"const int64_t (?P<name>int_array_\d+)\[\] = \{(?P<value>[^}]+)\};",
                code,
            )
        }
        pool1_alloc = find_code(
            r"AOTI_TORCH_ERROR_CODE_CHECK\(aoti_torch__alloc_from_pool\(pool1, 0, cached_torch_dtype_int32, 0, int_array_\d+, int_array_\d+, &(?P<handle>tmp_tensor_handle_\d+)\)\);"
        )
        pool1_raii = find_code(
            rf"RAIIAtenTensorHandle\({pool1_alloc.group('handle')}\);",
            pool1_alloc.end(),
        )
        pool0_alloc = find_code(
            r"AOTI_TORCH_ERROR_CODE_CHECK\(aoti_torch__alloc_from_pool\(pool0, 0, cached_torch_dtype_float32, 3, (?P<shape>int_array_\d+), (?P<stride>int_array_\d+), &(?P<handle>tmp_tensor_handle_\d+)\)\);",
            max(pool0_raii.end(), pool1_raii.end()),
        )
        alloc_shape = pool0_alloc.group("shape")
        alloc_stride = pool0_alloc.group("stride")
        self.assertIn(alloc_shape, array_decls)
        self.assertIn(alloc_stride, array_decls)
        self.assertLess(array_decls[alloc_shape].end(), pool0_alloc.start())
        self.assertLess(array_decls[alloc_stride].end(), pool0_alloc.start())
        self.assertEqual(array_decls[alloc_shape].group("value"), "10L, 8L*u0, 32L")
        self.assertEqual(array_decls[alloc_stride].group("value"), "256L*u0, 32L, 1L")
        find_code(
            rf"RAIIAtenTensorHandle\({pool0_alloc.group('handle')}\);",
            pool0_alloc.end(),
        )


@requires_gpu()
@config.patch(memory_planning=True)
class TestMemoryPlanningStreams(TestCase):
    def _compile(self, fn, *args, **options):
        torch._dynamo.reset()
        options = {"reorder_for_locality": False, **options}
        with torch.no_grad(), config.patch(options):
            compiled_fn = torch.compile(fn, fullgraph=True)
            result, (code,) = run_and_get_code(compiled_fn, *args)
        return compiled_fn, result, code

    def _assert_streams_use_separate_pools(self, code):
        pools = _planner_pools_by_stream(code)
        self.assertEqual(set(pools), {"default_stream", "stream1"})
        self.assertEqual(pools["default_stream"] & pools["stream1"], set())

    def test_separates_streams(self):
        # https://github.com/pytorch/pytorch/issues/205705
        side = device_module.Stream()

        def fn(x, y, w):
            start = device_module.current_stream().record_event()
            with device_module.stream(side):
                side.wait_event(start)
                a = (x @ w).sum(1)
                done = side.record_event()
            b = (y @ w).sum(1)
            device_module.current_stream().wait_event(done)
            return a, b

        args = [torch.randn(64, 64, device=GPU_TYPE) for _ in range(3)]
        for memory_pool in ("none", "intermediates", "outputs", "combined"):
            with self.subTest(memory_pool=memory_pool):
                _, result, code = self._compile(fn, *args, memory_pool=memory_pool)
                self._assert_streams_use_separate_pools(code)
                self.assertEqual(result, fn(*args))

    def test_uses_allocation_stream(self):
        side = device_module.Stream()

        def fn(x, y, w):
            start = device_module.current_stream().record_event()
            with device_module.stream(side):
                side.wait_event(start)
                # The wait on `done` renames t to a default stream buffer.
                t = x @ w
                done = side.record_event()
            device_module.current_stream().wait_event(done)
            h = y @ y
            h = h @ y
            return (t + h.mean()).sum(1)

        args = [torch.randn(64, 64, device=GPU_TYPE) for _ in range(3)]
        _, result, code = self._compile(fn, *args)
        self._assert_streams_use_separate_pools(code)
        self.assertEqual(result, fn(*args), atol=1e-2, rtol=1e-4)

    def test_separates_workspaces(self):
        side = device_module.Stream()

        def fn(x, y):
            start = device_module.current_stream().record_event()
            with device_module.stream(side):
                side.wait_event(start)
                a = x.cumsum(0) * 2
                done = side.record_event()
            b = y.cumsum(0) * 3
            device_module.current_stream().wait_event(done)
            return a, b

        args = [torch.randn(1 << 20, device=GPU_TYPE) for _ in range(2)]
        _, _, code = self._compile(fn, *args)
        self.assertIn("workspace_0 = alloc_from_pool", code)
        self._assert_streams_use_separate_pools(code)

    @staticmethod
    def _slow_mean(h, w):
        for _ in range(12):
            h = h @ w
        return h.mean()

    def _check_matches_eager(self, fn, *shapes):
        # Each fn queues a slow read of a buffer, then allocates independent memory.
        args = [torch.randn(*shape, device=GPU_TYPE) for shape in shapes]
        args[-1] /= 45
        with torch.no_grad():
            expected = fn(*args)
        device_module.synchronize()
        compiled_fn, _, _ = self._compile(fn, *args)
        for _ in range(3):
            device_module.synchronize()
            with torch.no_grad():
                result = compiled_fn(*args)
            self.assertEqual(result, expected, atol=1e-1, rtol=1e-4)

    def test_pending_side_stream_read(self):
        side = device_module.Stream()

        def fn(x, y, w):
            start = device_module.current_stream().record_event()
            with device_module.stream(side):
                side.wait_event(start)
                t = x @ w
                a = (t + self._slow_mean(w, w)).sum(1)
                done = side.record_event()
            b = (y @ w).sum(1)
            device_module.current_stream().wait_event(done)
            return a, b

        self._check_matches_eager(fn, (4096, 2048), (4096, 2048), (2048, 2048))

    def test_pending_read_of_view_on_other_stream(self):
        side = device_module.Stream()

        def fn(x, y, w):
            start = device_module.current_stream().record_event()
            with device_module.stream(side):
                side.wait_event(start)
                t = x @ w
                ready = side.record_event()
            device_module.current_stream().wait_event(ready)
            a = (t[1024:3072] + self._slow_mean(w, w)).sum(1)
            with device_module.stream(side):
                b = (y @ w).sum(1)
                done = side.record_event()
            device_module.current_stream().wait_event(done)
            return a, b

        self._check_matches_eager(fn, (4096, 2048), (4096, 2048), (2048, 2048))

    def test_cat_written_by_two_streams(self):
        side = device_module.Stream()

        def fn(x, y, z, w):
            start = device_module.current_stream().record_event()
            with device_module.stream(side):
                side.wait_event(start)
                t = x @ w
                a = (t + self._slow_mean(w, w)).sum(1)
                b = (y @ w).relu()
                done = side.record_event()
            # Written into the cat's memory, without waiting for side.
            c = (z @ w).relu()
            device_module.current_stream().wait_event(done)
            return a, torch.cat([b, c]).sum(1)

        shapes = (4096, 2048), (2048, 2048), (2048, 2048), (2048, 2048)
        self._check_matches_eager(fn, *shapes)

    def test_pools_are_kept_until_return(self):
        # If t's pool were freed after a's kernel is launched, work on side could
        # reuse its memory before that kernel has read it.
        side = device_module.Stream()

        def fn(x, y, w):
            start = device_module.current_stream().record_event()
            with device_module.stream(side):
                side.wait_event(start)
                t = x @ w
                ready = side.record_event()
            device_module.current_stream().wait_event(ready)
            a = (t + (y @ w).mean()).sum(1)
            with device_module.stream(side):
                b = y @ w
                done = side.record_event()
            device_module.current_stream().wait_event(done)
            return a, b

        args = [torch.randn(64, 64, device=GPU_TYPE) for _ in range(3)]
        _, result, code = self._compile(fn, *args)
        self.assertIn("alloc_from_pool", code)
        self.assertNotRegex(code, r"del pool\d")
        self.assertEqual(result, fn(*args), atol=1e-2, rtol=1e-4)


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
