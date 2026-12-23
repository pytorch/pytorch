# Owner(s): ["module: inductor"]

import re
import sys
import unittest
from types import SimpleNamespace

from torch.testing._internal.common_utils import IS_CI, IS_WINDOWS
from torch.utils._triton import has_triton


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
from torch._inductor.utils import run_and_get_cpp_code
from torch.export import Dim
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_LINUX,
    parametrize,
    TEST_WITH_ROCM,
    TEST_WITH_SLOW,
)


try:
    from .test_aot_inductor import AOTIRunnerUtil, INT64_LITERAL_SUFFIX
except ImportError:
    from test_aot_inductor import (  # @manual=fbcode//caffe2/test/inductor:test_aot_inductor-library
        AOTIRunnerUtil,
        INT64_LITERAL_SUFFIX,
    )


class TestMemoryPlanningOutputGroups(TestCase):
    hw_classification = HardwareClassification.GENERIC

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


class TestAllocFromPool(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "scalar_type,size,stride",
        [
            (torch.float32, (4, 8), (8, 1)),
            (torch.float16, (3, 5), (1, 3)),
            (torch.int64, (), ()),
        ],
        # Each test uses a unique dtype, so override test name to only include that.
        name_fn=lambda scalar_type, *_: str(scalar_type).removeprefix("torch."),
    )
    def test_views_pool_bytes(self, device, scalar_type, size, stride):
        pool = torch.randint(256, (1024,), dtype=torch.uint8, device=device)
        offset_bytes = 64
        elem_offset = offset_bytes // scalar_type.itemsize
        expected = pool.view(scalar_type).as_strided(size, stride, elem_offset)

        actual = torch._C._dynamo.guards._alloc_from_pool(
            pool, offset_bytes, scalar_type, size, stride
        )

        self.assertEqual(actual, expected, exact_device=True, exact_stride=True)
        self.assertEqual(actual.data_ptr(), expected.data_ptr())

    def test_rejects_pool_with_storage_offset(self, device):
        pool = torch.empty(1024, dtype=torch.uint8, device=device)[8:]
        with self.assertRaisesRegex(RuntimeError, "storage_offset"):
            torch._C._dynamo.guards._alloc_from_pool(pool, 0, torch.float32, (4,), (1,))


instantiate_device_type_tests(TestAllocFromPool, globals(), allow_xpu=True)


class TestMemoryPlanning(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch(memory_planning=True)
    @parametrize("memory_pool", ("none", "intermediates", "outputs", "combined"))
    def test_branched_concat_projection_subgraph(self, device, memory_pool):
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
            torch.randn((6, 40), device=device),
            torch.randn((6, 8), device=device),
            torch.randn((40, 12), device=device),
            torch.randn((40, 10), device=device),
            torch.randn((30, 20), device=device),
        )
        expected = model(*args)

        with config.patch(memory_pool=memory_pool):
            compiled = torch.compile(model, fullgraph=True)
            result, code = run_and_get_cpp_code(compiled, *args)

        self.assertTrue(same(expected, result))
        FileCheck().check("alloc_from_pool(pool").run(code)

    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch(memory_planning=True)
    @parametrize("memory_pool", ("none", "intermediates", "outputs", "combined"))
    def test_sliced_update_softmax_subgraph(self, device, memory_pool):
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
            torch.randn((6, 128), device=device),
            torch.randn((6, 5), device=device),
            torch.randn((10, 128), device=device) * 0.1,
            torch.randn((10,), device=device),
        )
        expected = model(*args)

        with config.patch(memory_pool=memory_pool):
            compiled = torch.compile(model, fullgraph=True)
            result, code = run_and_get_cpp_code(compiled, *args)

        self.assertTrue(same(expected, result))
        FileCheck().check("alloc_from_pool(pool").run(code)

    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch(memory_planning=True)
    @parametrize("memory_pool", ("none", "intermediates", "outputs", "combined"))
    def test_broadcast_gated_slice_subgraph(self, device, memory_pool):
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
            torch.randn((6, 128), device=device),
            torch.randn((6, 7), device=device),
            torch.randn((6, 5), device=device),
            torch.randn((128, 10), device=device),
            torch.randn((13, 1), device=device),
        )
        expected = model(*args)

        with config.patch(memory_pool=memory_pool):
            compiled = torch.compile(model, fullgraph=True)
            result, code = run_and_get_cpp_code(compiled, *args)

        self.assertTrue(same(expected, result))
        FileCheck().check("alloc_from_pool(pool").run(code)

    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch(memory_planning=True)
    @parametrize("memory_pool", ("none", "intermediates", "outputs", "combined"))
    def test_cloned_inplace_slice_subgraph(self, device, memory_pool):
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
            torch.randn((6, 128), device=device),
            torch.randn((10, 128), device=device) * 0.1,
            torch.randn((10,), device=device),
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

    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch(memory_planning=True)
    def test_python_wrapper(self, device):
        f, args = self._generate(device=device)
        compiled = torch.compile(f, dynamic=True)
        result, code = run_and_get_cpp_code(compiled, *args)

        device_type = torch.device(device).type
        FileCheck().check(
            "pool1 = empty_strided_"
            + device_type
            + "((4*s27*s77 + align(4*s77*s77), ), (1, )"
        ).check_next(
            "buf0 = alloc_from_pool(pool1, 0, torch.float32, (s77, s77), (s77, 1))"
        ).check("buf1 = alloc_from_pool(pool1, align(4*s77*s77),").run(code)
        self.assertTrue(same(f(*args), result))

    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch(memory_planning=True)
    def test_cpp_wrapper(self, device):
        f, args = self._generate(device=device)
        compiled = torch.compile(f, dynamic=True)
        with config.patch({"cpp_wrapper": True}):
            result, code = run_and_get_cpp_code(compiled, *args)

        FileCheck().check(
            "aoti_torch__alloc_from_pool(pool1, 0, cached_torch_dtype_float32, 2, int_array_2, int_array_3, &tmp_tensor_handle_0)"
        ).check_next("auto buf0 = RAIIAtenTensorHandle(tmp_tensor_handle_0);").check(
            "auto buf1 = RAIIAtenTensorHandle(tmp_tensor_handle_1);"
        ).run(code)
        self.assertTrue(same(f(*args), result))

    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch(memory_planning=True)
    def test_aoti(self, device):
        f, args = self._generate(device=device)
        dim0_x = Dim("dim0_x", min=1, max=2048)
        dynamic_shapes = ({0: dim0_x}, None, None)
        result, code = run_and_get_cpp_code(
            lambda: AOTIRunnerUtil.run(f, args, dynamic_shapes=dynamic_shapes)
        )

        sfx = INT64_LITERAL_SUFFIX
        FileCheck().check(
            f"int64_t int_array_0[] = {{24{sfx} + align(12{sfx}*s6), }};"
        ).check_next(f"int64_t int_array_1[] = {{1{sfx}, }};").check_next(
            "AtenTensorHandle pool1_handle;"
        ).check_next(
            "aoti_torch_empty_strided(1, int_array_0, int_array_1,"
        ).check_next("RAIIAtenTensorHandle pool1(pool1_handle);").check_next(
            f"int64_t int_array_2[] = {{s6, 3{sfx}}};"
        ).check_next(f"int64_t int_array_3[] = {{3{sfx}, 1{sfx}}};").check_next(
            "AtenTensorHandle tmp_tensor_handle_0;"
        ).check_next("aoti_torch__alloc_from_pool(pool1, 0").run(code)
        self.assertTrue(same(f(*args), result))

    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch(memory_planning=True)
    @config.patch(memory_pool="intermediates")
    def test_unbacked_input_dim_pools(self, device):
        """
        Buffers sized by an unbacked input dim plan like buffers sized by a backed
        dim: the dim is defined before any of them is allocated.
        """

        def f(x, w):
            for _ in range(4):
                x = torch.relu(x @ w)
            return x

        w = torch.randn(64, 64, device=device)
        pool_counts = []
        for mark in (
            torch._dynamo.decorators.mark_dynamic,
            torch._dynamo.decorators.mark_unbacked,
        ):
            torch._dynamo.reset()
            x = torch.randn(37, 64, device=device)
            mark(x, 0)
            result, code = run_and_get_cpp_code(torch.compile(f, fullgraph=True), x, w)
            self.assertTrue(same(f(x, w), result))
            pool_counts.append(len(re.findall(r"^\s*pool\d+ = ", code, re.MULTILINE)))
        self.assertEqual(pool_counts[0], pool_counts[1])

    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch(memory_planning=True)
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_data_dependent_size_pools(self, device):
        """
        Buffers sized by a data-dependent size only go to pools created after
        that size is computed.
        """

        def f(x, w):
            h = torch.relu(x @ w)
            selected = h[x[:, 0] > 0]
            return torch.relu(torch.relu(selected @ w) @ w).sum(0) + h.sum(0)

        x = torch.randn(37, 64, device=device)
        w = torch.randn(64, 64, device=device)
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
    @unittest.skipUnless(has_triton(), "Triton not available")
    @config.patch({"memory_planning": True, "triton.autotune_at_compile_time": False})
    def test_unbacked_symint(self, device):
        # when allocation's size has unbacked symints
        # the unbacked symints are only available after computed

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
            torch.scalar_tensor(2, dtype=torch.int, device=device),
            torch.ones(8, device=device),
        )
        model = Repro().to(device)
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


instantiate_device_type_tests(
    TestMemoryPlanning, globals(), except_for="cpu", allow_xpu=True
)


if __name__ == "__main__":
    if has_triton():
        run_tests()
