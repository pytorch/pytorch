# Owner(s): ["module: inductor"]

import operator
import unittest

import torch
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import (
    deviceCountAtLeast,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import HardwareClassification
from torch.utils._triton import has_triton


aten = torch.ops.aten


def _check_fn(test_case, func, expect_cpu, *args):
    out_eager = func(*args)

    out_compiled, code = run_and_get_code(torch.compile(func), *args)
    test_case.assertEqual(out_eager, out_compiled)

    if len(code) != 1:
        raise AssertionError
    if expect_cpu:
        FileCheck().check("cpp_fused").run(code[0])
    else:
        FileCheck().check_not("cpp_fused").run(code[0])


class TestMoveConstructorsToGpu(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_simple(self, device):
        def foo(x):
            return x[torch.arange(x.shape[0])]

        inp = torch.rand(32, 77, 512, device=device)

        _check_fn(self, foo, False, inp)

    def test_output_failure(self, device):
        def foo(x):
            tmp1 = torch.arange(x.shape[0])
            return tmp1, x[tmp1]

        inp = torch.rand(32, 77, 512, device=device)

        _check_fn(self, foo, True, inp)

    @torch._inductor.config.patch({"triton.cudagraphs": True, "graph_partition": True})
    def test_output_failure_cudagraphs(self, device):
        # cudagraphs lets the search walk through the output node so that cpu
        # scalar inputs stay movable, but a returned constructor keeps its device
        def returned_and_indexed(x):
            tmp1 = torch.arange(x.shape[0], device="cpu")
            return tmp1, x[tmp1]

        def cpu_chain(x):
            return x * 2, torch.ones(6, device="cpu").mul(3).sum()

        def only_output(x):
            return (x.new_zeros((2, 3), device="cpu"),)

        def scalar_and_constructor(x, scalar):
            # the returned add depends on both a movable cpu scalar input and a
            # constructor that cannot move; x * 2 keeps a gpu op in the graph
            return x * 2, scalar + torch.arange(x.shape[0], device="cpu")

        inp = torch.rand(32, 77, device=device)
        cases = (
            (returned_and_indexed, (inp,)),
            (cpu_chain, (inp,)),
            (only_output, (inp,)),
            (scalar_and_constructor, (inp, torch.tensor(2.0))),
        )
        for fn, args in cases:
            torch._dynamo.reset()
            expected = fn(*args)
            actual = torch.compile(fn)(*args)
            for e, a in zip(expected, actual):
                self.assertEqual(e, a, exact_device=True)

    @torch._inductor.config.patch({"triton.cudagraphs": True, "graph_partition": True})
    def test_non_output_constructor_moves_cudagraphs(self, device):
        def index_with_arange(x):
            return x[torch.arange(x.shape[0])]

        inp = torch.rand(32, 77, device=device)
        out, code = run_and_get_code(torch.compile(index_with_arange), inp)
        self.assertEqual(out, index_with_arange(inp))
        # the arange reaches no output, so it must still move to the device
        FileCheck().check_not("cpp_fused").run(code[0])

    @torch._inductor.config.patch({"triton.cudagraphs": True, "graph_partition": True})
    def test_mixed_dtype_cpu_scalars_cudagraphs(self, device):
        # Float32 must be present alongside int64/bool so aten.cat would
        # otherwise promote int64 (losing precision) and bool to float32.
        def mixed_dtype_cpu_scalars(xf, xi, xb, sf, si, sb):
            a = xf + sf
            b = xi + si
            c = xb & sb
            return torch.where(sb, a, xf), b, c

        xf = torch.zeros(4, device=device, dtype=torch.float32)
        xi = torch.zeros(4, device=device, dtype=torch.int64)
        xb = torch.ones(4, device=device, dtype=torch.bool)
        sf = torch.tensor(1.5, device="cpu", dtype=torch.float32)
        si = torch.tensor((1 << 50) + 1, device="cpu", dtype=torch.int64)
        sb = torch.tensor(True, device="cpu", dtype=torch.bool)

        torch._dynamo.reset()
        expected = mixed_dtype_cpu_scalars(xf, xi, xb, sf, si, sb)
        actual = torch.compile(mixed_dtype_cpu_scalars)(xf, xi, xb, sf, si, sb)
        for e, a in zip(expected, actual):
            self.assertEqual(e, a, exact_device=True, exact_dtype=True)

    def test_non_convertable_op_failure(self, device):
        def foo(x):
            y = torch.arange(x.shape[0])
            return x + y, torch.ones([4], device=device)

        inp = torch.rand([100])

        _check_fn(self, foo, True, inp)

    def test_sets_equiv(self, device):
        @torch.compile()
        def foo(x):
            c1 = torch.ones([4], dtype=torch.long)
            c2 = torch.arange(-1, 3)
            return x[c1 + c2], c2 - 4 * 2

        inp = torch.rand([4]).to(device)
        _, code = run_and_get_code(foo, inp)
        FileCheck().check_not("triton.jit").run(code[0])

        @torch.compile()
        def foo(x):
            c2 = torch.arange(-1, 3)
            c1 = torch.ones([4], dtype=torch.long)
            return x[c1 + c2], c2 - 4 * 2

        _, code = run_and_get_code(foo, inp)
        FileCheck().check_not("triton.jit").run(code[0])

    @deviceCountAtLeast(2)
    @unittest.skip("https://github.com/pytorch/pytorch/issues/139520")
    def test_multi_gpu(self, devices):
        def foo(x):
            return (
                x[torch.arange(x.shape[0])],
                torch.ones([4], device=devices[0]),
                torch.ones([4], device=devices[1]),
            )

        # nyi, multi-gpu
        inp = torch.rand([100], device=devices[0])
        _check_fn(self, foo, True, inp)

    def test_random_constructor_not_moved(self, device):
        from torch._inductor import config

        for random_fn in [torch.randn, torch.rand]:
            torch._dynamo.reset()

            def foo(x, fn=random_fn):
                values = fn(2, x.size(1)).to(x.device)
                indices = torch.tensor([0, 2], dtype=torch.long).to(x.device)
                return torch.index_add(x, 0, indices, values)

            inp = torch.randn(4, 8, device=device)

            with config.patch(fallback_random=True):
                torch.manual_seed(0)
                out_eager = foo(inp)

                torch.manual_seed(0)
                out_compiled = torch.compile(foo)(inp)

            self.assertEqual(out_eager, out_compiled)


class TestMoveConstructorsGeneric(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_multiple_constructors(self):
        def foo(x):
            tmp1 = torch.arange(x.shape[0])
            o1 = x[tmp1]
            tmp2 = torch.arange(x.shape[1]).view([1, x.shape[1]])
            o2 = x[tmp2]
            return o1, o2, o1 + o2

        inp = torch.rand([200, 200])
        _check_fn(self, foo, True, inp)

    def test_no_gpu(self):
        def foo(x):
            return x[torch.arange(x.shape[0])]

        inp = torch.rand([100])
        _check_fn(self, foo, True, inp)

    def test_index_put_mask_cpu_scalar_not_moved(self):
        # Eager index_put_ dispatches to masked_fill_ for a bool or uint8 mask
        # and a cpu scalar value, so moving the value to the gpu would add a
        # host-to-device sync (and, for uint8, change behavior: masked_fill_
        # rejects it). The graph is built by hand rather than traced since
        # eager rejects index_put_ with a uint8 mask and a cpu scalar.
        from torch._inductor.fx_passes.post_grad import (
            is_index_put_and_requires_h2d_sync_for_gpu_value,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode

        for dtype, expected in (
            (torch.bool, True),
            (torch.uint8, True),
            (torch.int32, False),
            (torch.long, False),
        ):
            graph = torch.fx.Graph()
            args = [graph.placeholder(name) for name in ("x", "index", "value")]
            with FakeTensorMode() as mode:
                for arg, val in zip(
                    args,
                    (
                        torch.zeros(4),
                        torch.tensor([1, 0, 1, 0], dtype=dtype),
                        torch.tensor(1.0),
                    ),
                ):
                    arg.meta["val"] = mode.from_tensor(val)
            x, index, value = args
            node = graph.call_function(aten.index_put_.default, (x, [index], value))
            self.assertEqual(
                is_index_put_and_requires_h2d_sync_for_gpu_value(node),
                expected,
                msg=str(dtype),
            )

    def test_cpu_scalar_placeholders_grouped_by_dtype(self):
        # Mixed-dtype 0-D CPU scalar placeholders must not be concatenated
        # together before device_put, or aten.cat type-promotes them (e.g.
        # corrupting int64 precision or turning bool predicates into float/int).
        from torch._inductor.fx_passes.post_grad import ConstructorMoverPass
        from torch._subclasses.fake_tensor import FakeTensorMode

        graph = torch.fx.Graph()
        x_f32 = graph.placeholder("x_f32")
        x_i64 = graph.placeholder("x_i64")
        x_bool = graph.placeholder("x_bool")
        s_f32_a = graph.placeholder("s_f32_a")
        s_i64 = graph.placeholder("s_i64")
        s_f32_b = graph.placeholder("s_f32_b")
        s_bool = graph.placeholder("s_bool")
        s_cpu_out = graph.placeholder("s_cpu_out")

        cuda = torch.device("cuda:0")
        with FakeTensorMode():
            meta_map = {
                x_f32: torch.zeros(4, device=cuda, dtype=torch.float32),
                x_i64: torch.zeros(4, device=cuda, dtype=torch.int64),
                x_bool: torch.zeros(4, device=cuda, dtype=torch.bool),
                s_f32_a: torch.tensor(1.5, device="cpu", dtype=torch.float32),
                s_i64: torch.tensor((1 << 50) + 1, device="cpu", dtype=torch.int64),
                s_f32_b: torch.tensor(2.5, device="cpu", dtype=torch.float32),
                s_bool: torch.tensor(True, device="cpu", dtype=torch.bool),
                s_cpu_out: torch.tensor(3.5, device="cpu", dtype=torch.float32),
            }
            for node, tensor in meta_map.items():
                node.meta["val"] = tensor

            add_f32_a = graph.call_function(aten.add.Tensor, (x_f32, s_f32_a))
            add_f32_a.meta["val"] = torch.zeros(4, device=cuda, dtype=torch.float32)

            dup_put = graph.call_function(
                torch.ops.prims.device_put.default, (s_i64, cuda, True)
            )
            dup_put.meta["val"] = torch.tensor(0, device=cuda, dtype=torch.int64)
            add_i64 = graph.call_function(aten.add.Tensor, (x_i64, dup_put))
            add_i64.meta["val"] = torch.zeros(4, device=cuda, dtype=torch.int64)

            add_f32_b = graph.call_function(aten.add.Tensor, (x_f32, s_f32_b))
            add_f32_b.meta["val"] = torch.zeros(4, device=cuda, dtype=torch.float32)

            where_bool = graph.call_function(
                aten.where.self, (s_bool, add_f32_a, add_f32_b)
            )
            where_bool.meta["val"] = torch.zeros(4, device=cuda, dtype=torch.float32)

            and_bool = graph.call_function(aten.logical_and.default, (x_bool, s_bool))
            and_bool.meta["val"] = torch.zeros(4, device=cuda, dtype=torch.bool)

        # Keep s_cpu_out returned directly to ensure output-only CPU placeholders stay on CPU.
        graph.output((where_bool, add_i64, and_bool, s_cpu_out))

        ConstructorMoverPass("cuda", allow_inputs=True, allow_outputs=True)(graph)
        graph.lint()

        cat_nodes = [n for n in graph.nodes if n.target is aten.cat.default]
        self.assertEqual(len(cat_nodes), 3)

        # Each cat batch must contain only unsqueeze nodes of a single dtype.
        cat_dtypes = {}
        for cat_node in cat_nodes:
            unsqueeze_inputs = cat_node.args[0]
            input_nodes = [u.args[0] for u in unsqueeze_inputs]
            dtypes = {n.meta["val"].dtype for n in input_nodes}
            self.assertEqual(len(dtypes), 1, msg=f"Mixed dtypes in cat: {dtypes}")
            dtype = next(iter(dtypes))
            cat_dtypes[dtype] = input_nodes

        # With allow_outputs=True (matching production), s_cpu_out joins the
        # float32 batch while its direct output use stays on the CPU placeholder.
        self.assertEqual(cat_dtypes[torch.float32], [s_f32_a, s_f32_b, s_cpu_out])
        self.assertEqual(cat_dtypes[torch.int64], [s_i64])
        self.assertEqual(cat_dtypes[torch.bool], [s_bool])

        # Verify each consumer reads from the exact source placeholder via getitem.
        def source_placeholder_of(scalar_node):
            self.assertIs(scalar_node.target, operator.getitem)
            unbind_node = scalar_node.args[0]
            self.assertIs(unbind_node.target, aten.unbind.int)
            device_put_node = unbind_node.args[0]
            self.assertIs(device_put_node.target, torch.ops.prims.device_put.default)
            cat_node = device_put_node.args[0]
            self.assertIs(cat_node.target, aten.cat.default)
            idx = scalar_node.args[1]
            return cat_node.args[0][idx].args[0]

        self.assertIs(source_placeholder_of(add_f32_a.args[1]), s_f32_a)
        self.assertIs(source_placeholder_of(add_f32_b.args[1]), s_f32_b)
        self.assertIs(source_placeholder_of(add_i64.args[1]), s_i64)
        self.assertIs(source_placeholder_of(where_bool.args[0]), s_bool)
        self.assertIs(source_placeholder_of(and_bool.args[1]), s_bool)

        # The redundant device_put for s_i64 must still be eliminated.
        remaining_puts = [
            n for n in graph.nodes if n.target is torch.ops.prims.device_put.default
        ]
        self.assertEqual(len(remaining_puts), 3)

        # The returned CPU placeholder must remain directly referenced by output.
        output_node = next(n for n in graph.nodes if n.op == "output")
        self.assertIs(output_node.args[0][3], s_cpu_out)

    def test_cpu_scalar_placeholders_single_dtype_single_batch(self):
        from torch._inductor.fx_passes.post_grad import ConstructorMoverPass
        from torch._subclasses.fake_tensor import FakeTensorMode

        graph = torch.fx.Graph()
        x_f32 = graph.placeholder("x_f32")
        s_a = graph.placeholder("s_a")
        s_b = graph.placeholder("s_b")

        cuda = torch.device("cuda:0")
        with FakeTensorMode():
            x_f32.meta["val"] = torch.zeros(4, device=cuda, dtype=torch.float32)
            s_a.meta["val"] = torch.tensor(1.0, device="cpu", dtype=torch.float32)
            s_b.meta["val"] = torch.tensor(2.0, device="cpu", dtype=torch.float32)
            out1 = graph.call_function(aten.add.Tensor, (x_f32, s_a))
            out1.meta["val"] = torch.zeros(4, device=cuda, dtype=torch.float32)
            out2 = graph.call_function(aten.add.Tensor, (out1, s_b))
            out2.meta["val"] = torch.zeros(4, device=cuda, dtype=torch.float32)
        graph.output(out2)

        ConstructorMoverPass("cuda", allow_inputs=True)(graph)
        graph.lint()

        cat_nodes = [n for n in graph.nodes if n.target is aten.cat.default]
        self.assertEqual(len(cat_nodes), 1)
        self.assertEqual([u.args[0] for u in cat_nodes[0].args[0]], [s_a, s_b])


instantiate_device_type_tests(
    TestMoveConstructorsToGpu, globals(), except_for="cpu", allow_xpu=True
)


if __name__ == "__main__":
    if has_triton():
        run_tests()
