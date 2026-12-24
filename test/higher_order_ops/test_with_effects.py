# Owner(s): ["module: functorch"]
# ruff: noqa: F841
import unittest
from collections import deque
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch._dynamo
import torch._functorch
from functorch.compile import (
    aot_function,
    default_decompositions,
    min_cut_rematerialization_partition,
    nop,
)
from torch._dynamo.testing import AotEagerAndRecordGraphs
from torch._functorch.aot_autograd import aot_export_module
from torch._guards import tracing, TracingContext
from torch._higher_order_ops.effects import (
    _EffectType,
    _get_effect,
    _register_effectful_op,
    with_effects,
)
from torch._higher_order_ops.torchbind import enable_torchbind_tracing
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.node import has_side_effect
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
    skipCUDAIf,
)
from torch.testing._internal.common_quantization import skipIfNoDynamoSupport
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_MACOS,
    IS_WINDOWS,
    run_tests,
    skipIfTorchDynamo,
    TestCase,
    xfailIfNoAcceleratorTriton,
)
from torch.testing._internal.torchbind_impls import init_torchbind_implementations
from torch.utils._triton import has_triton


_WINDOWS_WITHOUT_TRITON = IS_WINDOWS and not has_triton()


if TYPE_CHECKING:
    from torch.utils.hooks import RemovableHandle

from torch.testing._internal.two_tensor import TwoTensor


def extract_graph(fx_g, _, graph_cell):
    graph_cell[0] = fx_g
    return fx_g


def get_fw_bw_graph(
    f, inps, partitioner=min_cut_rematerialization_partition, dynamic=False
):
    fw_graph_cell = [None]
    bw_graph_cell = [None]
    requires_grad = False

    def fn_req_grad(t):
        nonlocal requires_grad
        requires_grad = requires_grad or t.requires_grad
        return t

    torch.utils._pytree.tree_map_only(torch.Tensor, fn_req_grad, inps)

    out = aot_function(
        f,
        fw_compiler=partial(extract_graph, graph_cell=fw_graph_cell),
        bw_compiler=(
            partial(extract_graph, graph_cell=bw_graph_cell) if requires_grad else nop
        ),
        partition_fn=partitioner,
        decompositions=default_decompositions,
        dynamic=dynamic,
    )(*inps)

    if requires_grad:
        out.sum().backward()

    return (fw_graph_cell[0], bw_graph_cell[0])


def make_inputs_non_leaves(inps):
    return torch.utils._pytree.tree_map_only(torch.Tensor, lambda t: t.add(1), inps)


@unittest.skipIf(not torch._dynamo.is_dynamo_supported(), "dynamo isn't support")
@unittest.skipIf(IS_MACOS, "non-portable load_library call used in test")
class TestWithEffects(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        init_torchbind_implementations()

    def test_print(self):
        class M(torch.nn.Module):
            def forward(self, x):
                torch.ops.aten._print("moo")
                res = x + x
                torch.ops.aten._print("moo")
                return (res,)

        inputs = (torch.randn(3),)

        # Without functionalization, print should just appear in the graph directly
        gm = make_fx(M())(*inputs)
        FileCheck().check_count("torch.ops.aten._print.default", 2, exactly=True).run(
            gm.code
        )

        # With functionalization, it should appear wrapped with with_effects()
        gm, gs = aot_export_module(M(), inputs, trace_joint=False)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    with_effects = torch.ops.higher_order.with_effects(arg0_1, torch.ops.aten._print.default, 'moo');  arg0_1 = None
    getitem = with_effects[0];  with_effects = None
    add = torch.ops.aten.add.Tensor(arg1_1, arg1_1);  arg1_1 = None
    with_effects_1 = torch.ops.higher_order.with_effects(getitem, torch.ops.aten._print.default, 'moo');  getitem = None
    getitem_2 = with_effects_1[0];  with_effects_1 = None
    return (getitem_2, add)""",
        )
        self.assertEqual(len(gs.input_tokens), 1)
        self.assertEqual(len(gs.output_tokens), 1)

        with torch._functorch.config.patch(unlift_effect_tokens=True):
            gm, gs = aot_export_module(M(), inputs, trace_joint=False)
            self.assertExpectedInline(
                str(gm.code).strip(),
                """\
def forward(self, arg1_1):
    _make_token_default = torch.ops.prims._make_token.default()
    with_effects = torch.ops.higher_order.with_effects(_make_token_default, torch.ops.aten._print.default, 'moo');  _make_token_default = None
    getitem = with_effects[0];  with_effects = None
    add = torch.ops.aten.add.Tensor(arg1_1, arg1_1);  arg1_1 = None
    with_effects_1 = torch.ops.higher_order.with_effects(getitem, torch.ops.aten._print.default, 'moo');  getitem = None
    getitem_2 = with_effects_1[0];  with_effects_1 = None
    _sink_tokens_default = torch.ops.prims._sink_tokens.default([getitem_2]);  getitem_2 = _sink_tokens_default = None
    return (add,)""",
            )

    def test_torchbind_custom_op(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr = torch.classes._TorchScriptTesting._Foo(10, 20)

            def forward(self, x):
                return (x + torch.ops._TorchScriptTesting.takes_foo(self.attr, x),)

        with enable_torchbind_tracing():
            gm, gs = aot_export_module(M(), (torch.ones(2, 3),), trace_joint=False)

        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    _torchbind_obj0 = self._torchbind_obj0
    with_effects = torch.ops.higher_order.with_effects(arg0_1, torch.ops._TorchScriptTesting.takes_foo.default, _torchbind_obj0, arg1_1);  arg0_1 = _torchbind_obj0 = None
    getitem = with_effects[0]
    getitem_1 = with_effects[1];  with_effects = None
    add = torch.ops.aten.add.Tensor(arg1_1, getitem_1);  arg1_1 = getitem_1 = None
    return (getitem, add)""",
        )
        self.assertEqual(len(gs.input_tokens), 1)
        self.assertEqual(len(gs.output_tokens), 1)

    def test_print_with_buffer_mutations(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.buf = torch.nn.Buffer(torch.ones(3))

            def forward(self, x):
                torch.ops.aten._print("moo")
                res = x + x
                self.buf.add_(res)
                res = self.buf + x
                torch.ops.aten._print("moo")
                return (res,)

        inputs = (torch.randn(3),)

        # With functionalization, it should appear wrapped with with_effects()
        gm, gs = aot_export_module(M(), inputs, trace_joint=False)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1, arg2_1):
    with_effects = torch.ops.higher_order.with_effects(arg0_1, torch.ops.aten._print.default, 'moo');  arg0_1 = None
    getitem = with_effects[0];  with_effects = None
    add = torch.ops.aten.add.Tensor(arg2_1, arg2_1)
    add_1 = torch.ops.aten.add.Tensor(arg1_1, add);  arg1_1 = add = None
    add_2 = torch.ops.aten.add.Tensor(add_1, arg2_1);  arg2_1 = None
    with_effects_1 = torch.ops.higher_order.with_effects(getitem, torch.ops.aten._print.default, 'moo');  getitem = None
    getitem_2 = with_effects_1[0];  with_effects_1 = None
    return (getitem_2, add_1, add_2)""",
        )
        self.assertEqual(len(gs.input_tokens), 1)
        self.assertEqual(len(gs.output_tokens), 1)
        self.assertEqual(len(gs.buffers_to_mutate), 1)

    def test_print_with_input_mutations(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                torch.ops.aten._print("moo")
                res = x + x
                x.add_(res)
                res = x + x
                torch.ops.aten._print("moo")
                return (res,)

        inputs = (torch.randn(3),)

        # With functionalization, it should appear wrapped with with_effects()
        gm, gs = aot_export_module(M(), inputs, trace_joint=False)
        self.assertEqual(len(gs.input_tokens), 1)
        self.assertEqual(len(gs.output_tokens), 1)
        self.assertEqual(len(gs.user_inputs_to_mutate), 1)

    def test_alias_op(self):
        def f(token, x):
            token, out = with_effects(token, torch.ops.aten.absolute_.default, x)
            return token, out

        with self.assertRaisesRegex(
            AssertionError, r"Ops with aliasing is not supported"
        ):
            make_fx(f)(torch.tensor([]), torch.tensor(4))

    def test_compile_aot_eager(self):
        def f(x):
            torch.ops.aten._print("moo")
            res = x + x
            torch.ops.aten._print("moo")
            return res

        inputs = (torch.randn(2, 3),)

        res = torch.compile(f, backend="aot_eager")(*inputs)
        self.assertTrue(torch.allclose(res, f(*inputs)))

    @skipIfTorchDynamo("test inspects inner torch.compile/AOT backend graph")
    def test_pure_while_loop_empty_carry_with_unrelated_effect(self):
        class M(torch.nn.Module):
            def forward(self, matrix, post, count):
                def cond(empty, i, out):
                    return i < count

                def body(empty, i, out):
                    return empty.clone(), i + 1, out + 1

                carries = (matrix.new_empty(0), torch.zeros_like(count), matrix)
                out = torch.while_loop(cond, body, carries)[2]
                return out + torch.linalg.inv(post)

        inputs = (torch.eye(2), 2 * torch.eye(2), torch.tensor(2))
        expected = inputs[0] + 2 + torch.linalg.inv(inputs[1])

        backend = AotEagerAndRecordGraphs()
        actual = torch.compile(M(), backend=backend, fullgraph=True)(*inputs)
        self.assertEqual(actual, expected)
        loop_op = torch.ops.higher_order.while_loop
        aot_loop = backend.fw_graphs[0].graph.find_nodes(
            op="call_function", target=loop_op
        )[0]
        self.assertEqual(len(aot_loop.args[2]), 3)
        self.assertFalse(aot_loop.is_impure())

        ep = torch.export.export(M(), inputs).run_decompositions()
        self.assertEqual(ep.module()(*inputs), expected)
        export_loop = ep.graph_module.graph.find_nodes(
            op="call_function", target=loop_op
        )[0]
        self.assertEqual(len(export_loop.args[2]), 3)

    def test_effectful_while_loop_aot_eager_and_functionalize(self):
        # aot_eager keeps the outer token lifted. torch.func.functionalize
        # runs effectful ops directly.
        def f(matrix, count):
            def cond(i, out):
                return i < count

            def body(i, out):
                return i + 1, out + torch.linalg.inv(matrix)

            carries = (torch.zeros_like(count), torch.zeros_like(matrix))
            return torch.while_loop(cond, body, carries)[1]

        inputs = (torch.tensor([[2.0, 1.0], [1.0, 3.0]]), torch.tensor(2))
        expected = 2 * torch.linalg.inv(inputs[0])
        compiled = torch.compile(f, backend="aot_eager", fullgraph=True)
        self.assertEqual(compiled(*inputs), expected)
        self.assertEqual(torch.func.functionalize(f)(*inputs), expected)

    def test_nested_alias_check_preserves_failure(self):
        from torch._higher_order_ops.utils import (
            _check_alias_and_mutation,
            _has_potential_branch_input_mutation,
            UnsupportedAliasMutationException,
        )

        def branch(x):
            raise UnsupportedAliasMutationException("nested input mutation")

        with self.assertRaisesRegex(
            UnsupportedAliasMutationException, "nested input mutation"
        ):
            _check_alias_and_mutation(branch, [torch.ones(1)], "body_fn", False)
        with self.assertRaisesRegex(
            UnsupportedAliasMutationException, "nested input mutation"
        ):
            _has_potential_branch_input_mutation(branch, [torch.ones(1)])

    def test_effectful_while_loop_in_hop_subgraph(self):
        # A nested loop needs a local token. Its parent's token belongs to a
        # different graph, even if an effect in the branch already used it.
        from torch._higher_order_ops.map import map as map_hop
        from torch._higher_order_ops.scan import scan

        def loop(m, n):
            def body(i, out):
                return i + 1, out + torch.linalg.inv(m)

            carries = (torch.zeros_like(n), torch.zeros_like(m))
            return torch.while_loop(lambda i, out: i < n, body, carries)[1]

        def effect_then_loop(m, n):
            return (torch.linalg.inv(m) + loop(m, n)).contiguous()

        def nest(hop, branch):
            def in_cond(m, n):
                return torch.cond(n > 0, branch, lambda m, n: m.clone(), (m, n))

            def in_map(m, n):
                return map_hop(branch, torch.stack([m, 2 * m]), n).sum(0)

            def in_scan(m, n):
                def combine(carry, x):
                    return carry + branch(x, n), carry.clone()

                xs = torch.stack([m, 2 * m])
                return scan(combine, torch.zeros_like(m), xs)[0]

            return {"cond": in_cond, "map": in_map, "scan": in_scan}[hop]

        inputs = (torch.tensor([[2.0, 1.0], [1.0, 3.0]]), torch.tensor(2))
        for branch in (loop, effect_then_loop):
            for hop in ("cond", "map", "scan"):
                with self.subTest(hop=hop, branch=branch.__name__):
                    f = nest(hop, branch)
                    torch._dynamo.reset()
                    compiled = torch.compile(f, backend="aot_eager", fullgraph=True)
                    self.assertEqual(compiled(*inputs), f(*inputs))
                    if branch is loop and hop == "cond":
                        singular = torch.zeros_like(inputs[0])
                        with self.assertRaisesRegex(
                            torch.linalg.LinAlgError, "singular"
                        ):
                            compiled(singular, inputs[1])
                        self.assertEqual(compiled(singular, torch.tensor(0)), singular)

    def test_retrace_while_loop_with_none_token(self):
        # AOT passes None at runtime for a lifted token. Retracing must keep
        # the token output at index 0 and the user result at index 1.
        def f(i):
            return with_effects(
                None,
                torch.ops.higher_order.while_loop,
                lambda x: x < 2,
                lambda x: (x + 1,),
                (i,),
                (),
            )

        x = torch.tensor(0)
        gm = make_fx(f, tracing_mode="fake")(x)
        self.assertEqual(gm(x), f(x))

    @skipIfTorchDynamo("test inspects inner torch.compile/AOT backend graph")
    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_effectful_while_loop_after_reused_region(self):
        def loop(m, n):
            def body(i, out):
                return i + 1, out + torch.linalg.inv(m)

            carries = (torch.zeros_like(n), torch.zeros_like(m))
            return torch.while_loop(lambda i, out: i < n, body, carries)[1]

        region = torch.compiler.nested_compile_region(loop)

        def f(a, b, n):
            return region(a, n) + region(b, n) + loop(a, n)

        backend = AotEagerAndRecordGraphs()
        compiled = torch.compile(f, backend=backend, fullgraph=True)
        eye = torch.eye(2)
        self.assertEqual(compiled(eye, 2 * eye, torch.tensor(2)), 5 * eye)
        graph = backend.fw_graphs[0].graph
        first, second = graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.invoke_subgraph
        )
        (wrapped,) = graph.find_nodes(op="call_function", target=with_effects)
        self.assertEqual(second.args[2].args, (first, 0))
        self.assertEqual(wrapped.args[0].args, (second, 0))

        singular = torch.zeros_like(eye)
        self.assertEqual(compiled(eye, singular, torch.tensor(0)), singular)
        with self.assertRaisesRegex(torch.linalg.LinAlgError, "singular"):
            compiled(eye, singular, torch.tensor(1))

    @skipIfTorchDynamo("test inspects inner torch.compile/AOT backend graph")
    def test_effectful_while_loop_force_saved(self):
        from torch._functorch.partitioners import (
            CheckpointPolicy,
            force_save_effectful_ops,
        )

        def f(matrix, count):
            def cond(i, out):
                return i < count

            def body(i, out):
                return i + 1, out + torch.linalg.inv(matrix)

            carries = (torch.zeros_like(count), torch.zeros_like(matrix))
            return torch.while_loop(cond, body, carries)[1]

        backend = AotEagerAndRecordGraphs()
        torch.compile(f, backend=backend, fullgraph=True)(torch.eye(2), torch.tensor(2))
        gm = backend.fw_graphs[0]
        (loop,) = gm.graph.find_nodes(op="call_function", target=with_effects)
        token, op, cond, body, carries, additional = loop.args
        self.assertIs(op, torch.ops.higher_order.while_loop)
        self.assertEqual(token.op, "placeholder")
        self.assertEqual(len(carries), 2)
        self.assertEqual(gm.graph.output_node().args[0][0].args, (loop, 0))

        # Only the wrapper takes the outer token. The condition and body
        # have the original signature and the body has a separate chain.
        for subgraph in (cond, body):
            graph = gm.get_submodule(subgraph.target).graph
            self.assertEqual(
                len(graph.find_nodes(op="placeholder")), len(carries) + len(additional)
            )
        body_graph = gm.get_submodule(body.target).graph
        (effect,) = body_graph.find_nodes(op="call_function", target=with_effects)
        self.assertIs(effect.args[0].target, torch.ops.prims._make_token.default)
        (sink,) = body_graph.find_nodes(
            op="call_function", target=torch.ops.prims._sink_tokens.default
        )
        self.assertEqual(sink.args[0][0].args, (effect, 0))
        self.assertEqual(len(body_graph.output_node().args[0]), len(carries))

        force_save_effectful_ops(gm)
        self.assertTrue(loop.users)
        for user in loop.users:
            self.assertEqual(user.meta.get("recompute"), CheckpointPolicy.MUST_SAVE)

        loop.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
        with self.assertRaisesRegex(RuntimeError, "MUST_RECOMPUTE for effectful"):
            force_save_effectful_ops(gm)

    @unittest.skipIf(IS_WINDOWS, "triton")
    def test_compile_inductor(self):
        def f(x):
            torch.ops.aten._print("moo")
            res = x + x
            torch.ops.aten._print("moo")
            return res

        inputs = (torch.randn(2, 3),)

        res = torch.compile(f, backend="inductor")(*inputs)
        self.assertTrue(torch.allclose(res, f(*inputs)))

    @unittest.skipIf(IS_WINDOWS, "Skipped on Windows!")
    @skipIfNoDynamoSupport
    def test_compile_inductor_external_op_return_none(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::inplace_add",
                "(Tensor input, Tensor(a!) output) -> ()",
                lib=lib,
            )

            def inplace_add(input: torch.Tensor, output: torch.Tensor) -> None:
                if input.device != output.device:
                    raise AssertionError(
                        f"Expected input.device == output.device, "
                        f"got {input.device} vs {output.device}"
                    )
                output.add_(input)

            lib.impl("inplace_add", inplace_add, "CompositeExplicitAutograd")

            def f(x):
                out = torch.empty(3)
                out = torch.zeros_like(out)
                torch.ops.mylib.inplace_add(x, out)
                return out

            inputs = (torch.randn(3),)

            res = torch.compile(f, backend="inductor")(*inputs)
            self.assertTrue(torch.allclose(res, f(*inputs)))

    @unittest.skipIf(IS_WINDOWS, "Skipped on Windows!")
    @skipIfNoDynamoSupport
    def test_inductor_preserves_effect_order_across_kernel_types(self):
        # Two ORDERED-effectful ops must keep program order even when they lower
        # to different inductor kernel types (op_a -> FallbackKernel, op_b ->
        # _CollectiveKernel).
        import torch.utils._pytree as pytree
        from torch._inductor import ir
        from torch._inductor.lowering import lowerings, register_lowering
        from torch._inductor.utils import run_and_get_code

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define("mylib::op_a", "(Tensor x) -> ()", lib=lib)
            torch.library.define("mylib::op_b", "(Tensor x) -> Tensor", lib=lib)
            lib.impl("op_a", lambda x: None, "CompositeExplicitAutograd")
            lib.impl("op_a", lambda x: None, "Meta")
            lib.impl("op_b", lambda x: x + 1, "CompositeExplicitAutograd")
            lib.impl("op_b", lambda x: torch.empty_like(x), "Meta")
            torch.library._register_effectful_op(
                "mylib::op_a", _EffectType.ORDERED, lib=lib
            )
            torch.library._register_effectful_op(
                "mylib::op_b", _EffectType.ORDERED, lib=lib
            )

            op_b = torch.ops.mylib.op_b.default

            def op_b_lowering(*args):
                return pytree.tree_map(
                    lambda t: ir.TensorBox.create(t) if isinstance(t, ir.IRNode) else t,
                    ir._CollectiveKernel.create_out_of_place(op_b, *args),
                )

            register_lowering(op_b)(op_b_lowering)
            try:

                def f(x):
                    torch.ops.mylib.op_a(x)
                    y = torch.ops.mylib.op_b(x)
                    return y * 10

                torch._dynamo.reset()
                _, (code,) = run_and_get_code(
                    torch.compile(f, fullgraph=True, backend="inductor"),
                    torch.ones(8),
                )
                # op_a must be emitted before op_b; a dropped ordering dep lets
                # the scheduler reorder op_b ahead of op_a.
                pos_a = code.find("op_a")
                pos_b = code.find("op_b")
                self.assertNotEqual(pos_a, -1, "op_a missing from generated code")
                self.assertNotEqual(pos_b, -1, "op_b missing from generated code")
                self.assertLess(pos_a, pos_b, "op_a must be emitted before op_b")
            finally:
                del lowerings[op_b]

    @unittest.skipIf(IS_WINDOWS, "Skipped on Windows!")
    @skipIfNoDynamoSupport
    def test_inductor_effect_order_does_not_extend_lifetimes(self):
        # The effect edge between two ORDERED ops is an ordering constraint only.
        # It must not be modelled as a real read of the previous op's output
        # buffer: that would count as a use, keep the buffer live until the
        # later op runs, and suppress its deallocation.
        #
        # keep() produces a real output buffer, and stash() is ordered after it
        # while also consuming a value derived from that buffer, so stash cannot
        # be hoisted above the buffer's last true use. With a weak ordering dep
        # the buffer is freed right after that use; modelling the effect edge as
        # a real read holds it live across the stash call instead.
        from torch._inductor.utils import run_and_get_code

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define("mylib::keep", "(Tensor x) -> Tensor", lib=lib)
            torch.library.define("mylib::stash", "(Tensor x) -> ()", lib=lib)
            lib.impl("keep", lambda x: x.clone(), "CompositeExplicitAutograd")
            lib.impl("keep", lambda x: torch.empty_like(x), "Meta")
            lib.impl("stash", lambda x: None, "CompositeExplicitAutograd")
            lib.impl("stash", lambda x: None, "Meta")
            for name in ("keep", "stash"):
                torch.library._register_effectful_op(
                    f"mylib::{name}", _EffectType.ORDERED, lib=lib
                )

            def f(x):
                y = torch.ops.mylib.keep(x)
                z = y * 2
                torch.ops.mylib.stash(z)
                return z + 1

            x = torch.arange(64, dtype=torch.float32)
            torch._dynamo.reset()
            code = run_and_get_code(
                torch.compile(f, fullgraph=True, backend="inductor"), x
            )[1][0]

            # Both effectful ops still run, in program order.
            FileCheck().check("keep").check("stash").run(code)
            # keep's output buffer is freed before the stash it is ordered
            # before, rather than being held live by the effect edge.
            FileCheck().check("keep").check("del buf0").check("stash").run(code)

    def test_compile_aot_eager_requires_grad(self):
        def f(x):
            torch.ops.aten._print("moo")
            res = x + x
            torch.ops.aten._print("moo")
            return res

        inputs = (torch.randn(2, 3, requires_grad=True),)

        res = torch.compile(f, backend="aot_eager")(*inputs)
        self.assertTrue(torch.allclose(res, f(*inputs)))

        res.sum().backward()

    @skipIfNoDynamoSupport
    def test_effectful_custom_op_with_subclasses(self):
        with torch.library._scoped_library("_mylib", "FRAGMENT") as lib:
            lib.define("zoo(Tensor x) -> Tensor")
            lib.define("zoo2(Tensor x) -> Tensor")

            d = {"fw": 0, "bw": 0}

            def reset_counter():
                d["fw"] = 0
                d["bw"] = 0

            def assert_counter(fw, bw):
                self.assertEqual(d["fw"], fw)
                self.assertEqual(d["bw"], bw)

            def foo_impl(a):
                d["fw"] = d["fw"] + 1
                return 2 * a.clone()

            def foo_meta(a):
                return a.clone()

            def foo2_impl(x):
                d["bw"] = d["bw"] + 1
                return x.clone()

            def foo2_meta(a):
                return a.clone()

            for backend in ["CPU", "CUDA"]:
                lib.impl("zoo", foo_impl, backend)
                lib.impl("zoo2", foo2_impl, backend)
            lib.impl("zoo", foo_meta, "Meta")
            lib.impl("zoo2", foo2_meta, "Meta")

            def foo_bwd(ctx, grad):
                torch.ops._mylib.zoo2(grad)
                return grad.clone()

            torch.library.register_autograd("_mylib::zoo", foo_bwd, lib=lib)

            torch.library._register_effectful_op(
                torch.ops._mylib.zoo.default, _EffectType.ORDERED
            )
            torch.library._register_effectful_op(
                torch.ops._mylib.zoo2.default, _EffectType.ORDERED
            )

            def fn(x, y):
                return torch.ops._mylib.zoo(x) + y

            def ins_sc():
                return (
                    TwoTensor(
                        torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0])
                    ),
                    torch.tensor([4.0, 5.0, 6.0]),
                )

            def ins_dense():
                return torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0, 6.0])

            for ins_fn, expected_fw_count in zip([ins_sc, ins_dense], [2, 1]):
                reset_counter()
                ref_out = fn(*ins_fn())
                assert_counter(expected_fw_count, 0)

                compiled_fn = torch.compile(fn, backend="aot_eager")
                out = compiled_fn(*ins_fn())
                reset_counter()
                out = compiled_fn(*ins_fn())
                assert_counter(expected_fw_count, 0)

                self.assertEqual(ref_out, out)

            def ins_dense_req_grad():
                return (
                    torch.tensor([1.0, 2.0, 3.0], requires_grad=True),
                    torch.tensor([4.0, 5.0, 6.0], requires_grad=True),
                )

            def ins_sc_req_grad():
                return (
                    TwoTensor(
                        torch.tensor([1.0, 2.0, 3.0], requires_grad=True),
                        torch.tensor([4.0, 5.0, 6.0], requires_grad=True),
                    ),
                    TwoTensor(
                        torch.tensor([7.0, 8.0, 9.0], requires_grad=True),
                        torch.tensor([10.0, 11.0, 12.0], requires_grad=True),
                    ),
                )

            for (
                ins_fn_req_grad,
                (
                    expected_fw_count,
                    expected_fw_count_after_bw,
                    expected_bw_count_after_bw,
                ),
            ) in zip([ins_dense_req_grad, ins_sc_req_grad], [(1, 1, 1), (2, 2, 2)]):
                ref_ins = ins_fn_req_grad()
                reset_counter()
                ref_out = fn(*ref_ins)
                assert_counter(expected_fw_count, 0)
                ref_out.sum().backward()
                assert_counter(expected_fw_count_after_bw, expected_bw_count_after_bw)

                compiled_fn = torch.compile(fn, fullgraph=True)

                ins = ins_fn_req_grad()
                out = compiled_fn(*ins)
                reset_counter()
                out = compiled_fn(*ins)
                assert_counter(expected_fw_count, 0)
                self.assertEqual(ref_out, out)
                out.sum().backward()
                assert_counter(expected_fw_count_after_bw, expected_bw_count_after_bw)
                self.assertEqual(ref_ins[1].grad, ins[1].grad)
                self.assertEqual(ref_ins[0].grad, ins[0].grad)

            fw_graph, bw_graph = get_fw_bw_graph(fn, ins_sc_req_grad())
            self.assertExpectedInline(
                fw_graph.code.strip(),
                """\
def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5):
    with_effects = torch.ops.higher_order.with_effects(primals_1, torch.ops._mylib.zoo.default, primals_2);  primals_1 = primals_2 = None
    getitem = with_effects[0]
    getitem_1 = with_effects[1];  with_effects = None
    with_effects_1 = torch.ops.higher_order.with_effects(getitem, torch.ops._mylib.zoo.default, primals_3);  getitem = primals_3 = None
    getitem_2 = with_effects_1[0]
    getitem_3 = with_effects_1[1];  with_effects_1 = None
    add = torch.ops.aten.add.Tensor(getitem_1, primals_4);  getitem_1 = primals_4 = None
    add_1 = torch.ops.aten.add.Tensor(getitem_3, primals_5);  getitem_3 = primals_5 = None
    return (getitem_2, add, add_1)""",
            )
            self.assertExpectedInline(
                bw_graph.code.strip(),
                """\
def forward(self, tangents_1, tangents_2, tangents_token):
    with_effects_2 = torch.ops.higher_order.with_effects(tangents_token, torch.ops._mylib.zoo2.default, tangents_1);  tangents_token = None
    getitem_4 = with_effects_2[0];  with_effects_2 = None
    with_effects_3 = torch.ops.higher_order.with_effects(getitem_4, torch.ops._mylib.zoo2.default, tangents_2);  getitem_4 = None
    getitem_6 = with_effects_3[0];  with_effects_3 = None
    clone = torch.ops.aten.clone.default(tangents_1)
    clone_1 = torch.ops.aten.clone.default(tangents_2)
    return (clone, clone_1, tangents_1, tangents_2, getitem_6)""",
            )

    def test_dce(self):
        # If an operator is marked as side effectful, it should not get DCEd by
        # FX's eliminate_dead_code

        with torch.library._scoped_library("mylib", "FRAGMENT") as m:
            log3 = []

            @torch.library.custom_op(
                "mylib::my_logger3",
                mutates_args=(),
            )
            def my_logger3(s: str, t: torch.Tensor) -> torch.Tensor:
                log3.append(s)
                return torch.zeros(1)

            @my_logger3.register_fake
            def my_logger3(s, t) -> torch.Tensor:
                return torch.zeros(1)

            # Registering an op as being effectful should also prevent FX DCE
            from torch._library.effects import EffectType

            torch.library._register_effectful_op(
                "mylib::my_logger3", EffectType.ORDERED
            )

            def foo(x):
                b = torch.scalar_tensor(x.shape[0])
                torch.ops.mylib.my_logger3("moo", b)
                return x + x

            gm = make_fx(foo, tracing_mode="symbolic")(torch.ones(3, 3))
            gm.graph.eliminate_dead_code()
            gm.recompile()
            gm(torch.ones(3, 3))
            self.assertTrue(len(log3), 1)

    def test_effects_and_input_mutation_return(self):
        def fn(a, b):
            torch.ops.aten._print("effect")
            return torch.sin(a, out=b)

        inp = [torch.randn(3, 3), torch.ones(3, 3)]
        ref_out = fn(*inp)
        out = torch.compile(fn, fullgraph=True)(*inp)
        self.assertEqual(ref_out, out)

        fw_graph, bw_graph = get_fw_bw_graph(fn, inp)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, arg0_1, arg1_1, arg2_1):
    with_effects = torch.ops.higher_order.with_effects(arg0_1, torch.ops.aten._print.default, 'effect');  arg0_1 = None
    getitem = with_effects[0];  with_effects = None
    sin = torch.ops.aten.sin.default(arg1_1);  arg1_1 = None
    return (getitem, sin, sin)""",
        )

    def test_effects_and_input_output_view_simple(self):
        def fn(a):
            return a.view(-1)

        inp = [torch.ones(2, 2, requires_grad=False).add(1)]
        ref_out = fn(*inp)
        out = torch.compile(fn, fullgraph=True)(*inp)
        self.assertEqual(ref_out, out)

        inp = [torch.ones(2, 2, requires_grad=True).add(1)]
        ref_out = fn(*inp)
        out = torch.compile(fn, fullgraph=True)(*inp)
        self.assertEqual(ref_out, out)

        fw_graph, bw_graph = get_fw_bw_graph(fn, inp)

        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, arg0_1):
    view = torch.ops.aten.view.default(arg0_1, [-1]);  arg0_1 = None
    return (view,)""",
        )

    def test_effects_and_aliased_outputs(self):
        def fn(a):
            b = a.mul(2)
            torch.ops.aten._print("effect")
            c = b.view(-1)
            return b, c

        f_compiled = aot_function(fn, nop)
        for req_grad in [True, False]:
            inp = torch.ones(3, requires_grad=req_grad)
            out_ref = fn(inp)
            out_test = f_compiled(inp)
            self.assertEqual(out_ref[0], out_test[0])
            self.assertEqual(out_ref[1], out_test[1])
            # Try mutating one of the outputs, which is aliased.
            out_ref[0].mul_(3)
            out_test[0].mul_(3)
            # Assert that the aliasing relationship was preserved
            self.assertEqual(out_ref[0], out_test[0])
            self.assertEqual(out_ref[1], out_test[1])

    def test_effects_and_input_mutation_is_output(self):
        def fn(a):
            a.mul_(2)
            torch.ops.aten._print("effect")
            return a

        inp = make_inputs_non_leaves([torch.ones(3, 3, requires_grad=True)])
        ref_out = fn(*inp)
        out = torch.compile(fn, backend="aot_eager", fullgraph=True)(*inp)
        self.assertEqual(ref_out, out)

        inp = [torch.ones(3, 3, requires_grad=False)]
        ref_out = fn(*inp)
        out = torch.compile(fn, backend="aot_eager", fullgraph=True)(*inp)
        self.assertEqual(ref_out, out)

        fw_graph, bw_graph = get_fw_bw_graph(fn, inp)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, arg0_1, arg1_1):
    mul = torch.ops.aten.mul.Tensor(arg1_1, 2);  arg1_1 = None
    with_effects = torch.ops.higher_order.with_effects(arg0_1, torch.ops.aten._print.default, 'effect');  arg0_1 = None
    getitem = with_effects[0];  with_effects = None
    return (getitem, mul, mul)""",
        )

    @skipIfTorchDynamo()
    def test_effectful_op_in_backward(self):
        with torch.library._scoped_library("_mylib", "FRAGMENT") as lib:
            lib.define("foo(Tensor x) -> Tensor")

            def foo_impl(a):
                return a.clone()

            def foo_bwd(ctx, grad):
                return torch.ops._mylib.foo(grad)

            for backend in ["CPU", "CUDA", "Meta"]:
                lib.impl("foo", foo_impl, backend)

            torch.library.register_autograd("_mylib::foo", foo_bwd, lib=lib)

            handle = _register_effectful_op(
                torch.ops._mylib.foo.default, _EffectType.ORDERED
            )
            self.assertEqual(
                _get_effect(torch.ops._mylib.foo.default), _EffectType.ORDERED
            )

            try:

                def fn(x, y):
                    return torch.ops._mylib.foo(x) + y

                def ins_dense_req_grad():
                    return (
                        torch.tensor([1.0, 2.0, 3.0], requires_grad=True),
                        torch.tensor([4.0, 5.0, 6.0], requires_grad=True),
                    )

                def ins_sc_req_grad():
                    return (
                        TwoTensor(
                            torch.tensor([1.0, 2.0, 3.0], requires_grad=True),
                            torch.tensor([4.0, 5.0, 6.0], requires_grad=True),
                        ),
                        torch.tensor([4.0, 5.0, 6.0], requires_grad=True),
                    )

                for i, ins_fn in enumerate([ins_dense_req_grad, ins_sc_req_grad]):
                    ref_ins = ins_fn()

                    ref_out = fn(*ref_ins)
                    ref_out.sum().backward()

                    compiled_fn = torch.compile(fn, backend="inductor", fullgraph=True)
                    ins = ins_fn()
                    out = compiled_fn(*ins)
                    self.assertEqual(ref_out, out)
                    out.sum().backward()
                    self.assertEqual(ref_ins[1].grad, ins[1].grad)
                    self.assertEqual(ref_ins[0].grad, ins[0].grad)

                    fw_graph, bw_graph = get_fw_bw_graph(fn, ins)
                    if i == 0:
                        self.assertExpectedInline(
                            fw_graph.code.strip(),
                            """\
def forward(self, primals_1, primals_2, primals_3):
    with_effects = torch.ops.higher_order.with_effects(primals_1, torch.ops._mylib.foo.default, primals_2);  primals_1 = primals_2 = None
    getitem = with_effects[0]
    getitem_1 = with_effects[1];  with_effects = None
    add = torch.ops.aten.add.Tensor(getitem_1, primals_3);  getitem_1 = primals_3 = None
    return (getitem, add)""",
                        )
                        self.assertExpectedInline(
                            bw_graph.code.strip(),
                            """\
def forward(self, tangents_1, tangents_token):
    with_effects_1 = torch.ops.higher_order.with_effects(tangents_token, torch.ops._mylib.foo.default, tangents_1);  tangents_token = None
    getitem_2 = with_effects_1[0]
    getitem_3 = with_effects_1[1];  with_effects_1 = None
    return (getitem_3, tangents_1, getitem_2)""",
                        )
                    elif i == 1:
                        self.assertExpectedInline(
                            fw_graph.code.strip(),
                            """\
def forward(self, primals_1, primals_2, primals_3, primals_4):
    with_effects = torch.ops.higher_order.with_effects(primals_1, torch.ops._mylib.foo.default, primals_2);  primals_1 = primals_2 = None
    getitem = with_effects[0]
    getitem_1 = with_effects[1];  with_effects = None
    with_effects_1 = torch.ops.higher_order.with_effects(getitem, torch.ops._mylib.foo.default, primals_3);  getitem = primals_3 = None
    getitem_2 = with_effects_1[0]
    getitem_3 = with_effects_1[1];  with_effects_1 = None
    add = torch.ops.aten.add.Tensor(getitem_1, primals_4);  getitem_1 = None
    add_1 = torch.ops.aten.add.Tensor(getitem_3, primals_4);  getitem_3 = primals_4 = None
    return (getitem_2, add, add_1)""",
                        )
                        self.assertExpectedInline(
                            bw_graph.code.strip(),
                            """\
def forward(self, tangents_1, tangents_2, tangents_token):
    with_effects_2 = torch.ops.higher_order.with_effects(tangents_token, torch.ops._mylib.foo.default, tangents_1);  tangents_token = None
    getitem_4 = with_effects_2[0]
    getitem_5 = with_effects_2[1];  with_effects_2 = None
    with_effects_3 = torch.ops.higher_order.with_effects(getitem_4, torch.ops._mylib.foo.default, tangents_2);  getitem_4 = None
    getitem_6 = with_effects_3[0]
    getitem_7 = with_effects_3[1];  with_effects_3 = None
    return (getitem_5, getitem_7, tangents_1, tangents_2, getitem_6)""",
                        )
                    else:
                        raise NotImplementedError
            finally:
                handle.destroy()

            self.assertEqual(_get_effect(torch.ops._mylib.foo.default), None)

    @skipIfNoDynamoSupport
    def test_regular_effectful_op_only_in_backward(self):
        handle = _register_effectful_op(torch.ops.aten.cos.default, _EffectType.ORDERED)
        try:

            def fn(x):
                return x.sin()

            def inps_fn():
                return (torch.tensor([1.0, 2.0, 3.0], requires_grad=True),)

            torch.compile(fn, backend="inductor", fullgraph=True)(*inps_fn())

            fw_graph, bw_graph = get_fw_bw_graph(fn, inps_fn())
            self.assertExpectedInline(
                fw_graph.code.strip(),
                """\
def forward(self, primals_1):
    sin = torch.ops.aten.sin.default(primals_1)
    return (sin, primals_1)""",
            )
            self.assertExpectedInline(
                bw_graph.code.strip(),
                """\
def forward(self, primals_1, tangents_1, tangents_token):
    with_effects = torch.ops.higher_order.with_effects(tangents_token, torch.ops.aten.cos.default, primals_1);  tangents_token = primals_1 = None
    getitem = with_effects[0]
    getitem_1 = with_effects[1];  with_effects = None
    mul = torch.ops.aten.mul.Tensor(tangents_1, getitem_1);  tangents_1 = getitem_1 = None
    return (mul, getitem)""",
            )

            def inps_fn_sc():
                return (
                    TwoTensor(
                        torch.tensor([1.0, 2.0, 3.0], requires_grad=True),
                        torch.tensor([4.0, 5.0, 6.0], requires_grad=True),
                    ),
                )

            torch.compile(fn, backend="inductor", fullgraph=True)(*inps_fn_sc())
            fw_graph, bw_graph = get_fw_bw_graph(fn, inps_fn_sc())
            self.assertExpectedInline(
                fw_graph.code.strip(),
                """\
def forward(self, primals_1, primals_2):
    sin = torch.ops.aten.sin.default(primals_1)
    sin_1 = torch.ops.aten.sin.default(primals_2)
    return (sin, sin_1, primals_1, primals_2)""",
            )
            self.assertExpectedInline(
                bw_graph.code.strip(),
                """\
def forward(self, primals_1, primals_2, tangents_1, tangents_2, tangents_token):
    with_effects = torch.ops.higher_order.with_effects(tangents_token, torch.ops.aten.cos.default, primals_1);  tangents_token = primals_1 = None
    getitem = with_effects[0]
    getitem_1 = with_effects[1];  with_effects = None
    with_effects_1 = torch.ops.higher_order.with_effects(getitem, torch.ops.aten.cos.default, primals_2);  getitem = primals_2 = None
    getitem_2 = with_effects_1[0]
    getitem_3 = with_effects_1[1];  with_effects_1 = None
    mul = torch.ops.aten.mul.Tensor(tangents_1, getitem_1);  tangents_1 = getitem_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(tangents_2, getitem_3);  tangents_2 = getitem_3 = None
    return (mul, mul_1, getitem_2)""",
            )
        finally:
            handle.destroy()

    @skipIfNoDynamoSupport
    def test_regular_effectful_op_in_forward_and_backward(self):
        handle = _register_effectful_op(torch.ops.aten.cos.default, _EffectType.ORDERED)
        try:

            def fn(x):
                x = x.cos()
                return x.sin()

            inps = (torch.tensor([1.0, 2.0, 3.0], requires_grad=True),)
            torch.compile(fn, backend="inductor", fullgraph=True)(*inps)

            fw_graph, bw_graph = get_fw_bw_graph(fn, inps)
            self.assertExpectedInline(
                fw_graph.code.strip(),
                """\
def forward(self, primals_1, primals_2):
    with_effects = torch.ops.higher_order.with_effects(primals_1, torch.ops.aten.cos.default, primals_2);  primals_1 = None
    getitem = with_effects[0]
    getitem_1 = with_effects[1];  with_effects = None
    sin = torch.ops.aten.sin.default(getitem_1)
    return (getitem, sin, primals_2, getitem_1)""",
            )
            self.assertExpectedInline(
                bw_graph.code.strip(),
                """\
def forward(self, primals_2, getitem_1, tangents_1, tangents_token):
    with_effects_1 = torch.ops.higher_order.with_effects(tangents_token, torch.ops.aten.cos.default, getitem_1);  tangents_token = getitem_1 = None
    getitem_2 = with_effects_1[0]
    getitem_3 = with_effects_1[1];  with_effects_1 = None
    mul = torch.ops.aten.mul.Tensor(tangents_1, getitem_3);  tangents_1 = getitem_3 = None
    sin_1 = torch.ops.aten.sin.default(primals_2);  primals_2 = None
    neg = torch.ops.aten.neg.default(sin_1);  sin_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(mul, neg);  mul = neg = None
    return (mul_1, getitem_2)""",
            )
        finally:
            handle.destroy()

    @skipIfTorchDynamo()
    def test_effect_autograd_function(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as m:

            @torch.library.custom_op("mylib::log_grad", mutates_args=())
            def log_grad(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            @torch.library.register_fake("mylib::log_grad")
            def log_grad_fake(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            log_grad.register_effect(_EffectType.ORDERED)

            class NoOpWithLoggingBackward(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    return x * x

                @staticmethod
                def backward(ctx, grad_output):
                    logged_grad = torch.ops.mylib.log_grad(grad_output)
                    return logged_grad

            def fn(x):
                y = NoOpWithLoggingBackward.apply(x)
                return y.sum()

            x = torch.randn(3, 4, requires_grad=True)
            x_clone = x.detach().clone().requires_grad_(True)

            backend = AotEagerAndRecordGraphs()
            compiled_fn = torch.compile(fn, backend=backend)
            loss = compiled_fn(x)
            loss.backward()

            loss_ref = fn(x_clone)
            loss_ref.backward()
            self.assertEqual(loss, loss_ref)

            self.assertExpectedInline(
                backend.fw_graphs[0].code.strip(),
                """\
def forward(self, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_1, primals_1);  primals_1 = None
    sum_1 = torch.ops.aten.sum.default(mul);  mul = None
    return (sum_1,)""",
            )

            self.assertExpectedInline(
                backend.bw_graphs[0].code.strip(),
                """\
def forward(self, tangents_1, tangents_token):
    expand = torch.ops.aten.expand.default(tangents_1, [3, 4]);  tangents_1 = None
    with_effects = torch.ops.higher_order.with_effects(tangents_token, torch.ops.mylib.log_grad.default, expand);  tangents_token = expand = None
    getitem = with_effects[0]
    getitem_1 = with_effects[1];  with_effects = None
    return (getitem_1, getitem)""",
            )

    def test_with_effects_through_functional_tensor_mode(self):
        from torch._subclasses.functional_tensor import (
            FunctionalTensor,
            FunctionalTensorMode,
        )

        def fn_with_effects(x, y):
            token = torch.ops.prims._make_token()
            new_token, result = with_effects(
                token,
                torch.ops.aten.add.Tensor,
                x,
                y,
            )
            return result

        x = torch.randn(3, 3)
        y = torch.randn(3, 3)

        with (
            torch._C._ExcludeDispatchKeyGuard(
                torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
            ),
            FunctionalTensorMode(),
        ):
            x_func = FunctionalTensor.to_functional(x)
            y_func = FunctionalTensor.to_functional(y)
            result = fn_with_effects(x_func, y_func)

        expected = x + y
        if isinstance(result, FunctionalTensor):
            result = torch._from_functional_tensor(result.elem)
        self.assertEqual(result, expected)


class TestWithEffectsDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @onlyAccelerator
    @unittest.skipIf(_WINDOWS_WITHOUT_TRITON, "requires Triton on Windows")
    @skipCUDAIf(not PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN, "triton")
    @skipIfNoDynamoSupport
    def test_register_effectful_custom_op(self, device):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch._dynamo.config.capture_scalar_outputs = True
            torch._dynamo.config.capture_dynamic_output_shape_ops = True

            # global variable to store the recorded tensor and prefix.
            recorded_dict = {}

            # Pytorch custom op implementation
            @torch.library.custom_op("mylib::record_scalar_tensor", mutates_args=())
            def record_scalar_tensor(x: torch.Tensor, prefix: str) -> None:
                recorded_dict[prefix] = x.clone()
                return

            # Meta function of the custom op
            @record_scalar_tensor.register_fake
            def record_scalar_tensor_meta(x, prefix):
                return

            record_scalar_tensor.register_effect(_EffectType.ORDERED)

            self.assertEqual(_get_effect(record_scalar_tensor), _EffectType.ORDERED)

            my_config = {}
            my_config["MockModule"] = "mean"
            my_config["MockModule.linear"] = "mean"
            my_config["MockModule.relu"] = "mean"

            class MyLinear(torch.nn.Module):
                def __init__(self, in_features, out_features):
                    super().__init__()
                    self.weight = torch.nn.Parameter(
                        torch.randn(out_features, in_features), requires_grad=True
                    )
                    self.bias = torch.nn.Parameter(
                        torch.randn(out_features), requires_grad=True
                    )

                def forward(self, x):
                    return torch.nn.functional.linear(x, self.weight, self.bias)

            class MockModule(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = MyLinear(10, 10)
                    self.register_buffer(
                        "buf0", torch.randn(10, 10, requires_grad=True)
                    )

                def forward(self, x):
                    return torch.nn.functional.relu(self.linear(x) + self.buf0)

            def forward_hook(
                module: torch.nn.Module,
                inputs: torch.Tensor,
                output: torch.Tensor,
                prefix: str,
                aggregate_method: str,
            ) -> torch.Tensor:
                if aggregate_method == "mean":
                    torch.ops.mylib.record_scalar_tensor(output.mean(), prefix)
                elif aggregate_method == "max":
                    torch.ops.mylib.record_scalar_tensor(output.max(), prefix)
                else:
                    # demo purpose, using "min"
                    torch.ops.mylib.record_scalar_tensor(output.sum(), prefix)
                return output

            def add_hooks(module, config):
                handles: list[RemovableHandle] = []
                q = deque([(module.__class__.__name__, module)])
                while q:
                    name, m = q.pop()
                    children = [(name + "." + n, y) for (n, y) in m.named_children()]
                    q.extend(children)
                    aggregate_method = config.get(name, "mean")
                    prefix = name + ":" + aggregate_method
                    handle = m.register_forward_hook(
                        partial(
                            forward_hook,
                            prefix=prefix,
                            aggregate_method=aggregate_method,
                        )
                    )
                    if handle:
                        handles.append(handle)
                return handles

            x = torch.randn(10, 10, device=device)
            mod = MockModule().to(device)

            add_hooks(mod, my_config)

            opt_mod = torch.compile(backend="inductor")(mod)
            y = opt_mod(x)

            self.assertTrue(torch.allclose(y, mod(x)))
            # Ensure it works well with backward
            y.sum().backward()
            # Ensure the grad is existing
            self.assertTrue(isinstance(opt_mod.linear.weight.grad, torch.Tensor))

            self.assertEqual(len(recorded_dict), 2)
            self.assertTrue("MockModule.linear:mean" in recorded_dict)
            self.assertTrue("MockModule:mean" in recorded_dict)

    @onlyAccelerator
    @xfailIfNoAcceleratorTriton
    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_export_invoke_subgraph(self, device):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            recorded_list = []

            @torch.library.custom_op("mylib::record_memory", mutates_args=())
            def record_memory(prefix: str, module_name: str) -> None:
                torch.accelerator.synchronize()
                mem_alloc = torch.accelerator.memory_allocated() / 1024**2
                mem_reserved = torch.accelerator.memory_reserved() / 1024**2
                memory_str = f"[{prefix}] {module_name}: allocated={mem_alloc:.2f} MB, reserved={mem_reserved:.2f} MB"
                recorded_list.append(memory_str)

            @record_memory.register_fake
            def record_memory_fake(prefix, module_name):
                return

            record_memory.register_effect(_EffectType.ORDERED)
            has_side_effect(torch.ops.mylib.record_memory.default)

            class N(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.linear1 = torch.nn.Linear(1024, 1024)
                    self.relu = torch.nn.ReLU()
                    self.linear2 = torch.nn.Linear(1024, 1024)

                @torch.compiler.nested_compile_region
                def forward(self, x):
                    torch.ops.mylib.record_memory("forward", "N")
                    x = self.linear1(x)
                    x = self.relu(x)
                    x = self.linear2(x)
                    return x

            class M(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.mod_list = torch.nn.ModuleList(N() for _ in range(3))

                def forward(self, x):
                    for m in self.mod_list:
                        x = m(x)
                    torch.ops.mylib.record_memory("forward", "N")
                    return (x,)

            model = M().to(device)
            torch.accelerator.reset_peak_memory_stats()

            x = torch.randn(32, 1024, requires_grad=True, device=device)

            # Test torch.export
            ep = torch.export.export(model, (x,))
            decomp = ep.run_decompositions()
            self.assertEqual(len(list(ep.graph_module.named_modules())), 2)

            self.assertExpectedInline(
                decomp.graph_module.code.strip(),
                """\
def forward(self, token, p_mod_list_0_linear1_weight, p_mod_list_0_linear1_bias, p_mod_list_0_linear2_weight, p_mod_list_0_linear2_bias, p_mod_list_1_linear1_weight, p_mod_list_1_linear1_bias, p_mod_list_1_linear2_weight, p_mod_list_1_linear2_bias, p_mod_list_2_linear1_weight, p_mod_list_2_linear1_bias, p_mod_list_2_linear2_weight, p_mod_list_2_linear2_bias, x):
    repeated_subgraph0 = self.repeated_subgraph0
    invoke_subgraph = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0, 'subgraph_0', token, x, p_mod_list_0_linear1_weight, p_mod_list_0_linear1_bias, p_mod_list_0_linear2_weight, p_mod_list_0_linear2_bias);  repeated_subgraph0 = token = x = p_mod_list_0_linear1_weight = p_mod_list_0_linear1_bias = p_mod_list_0_linear2_weight = p_mod_list_0_linear2_bias = None
    getitem = invoke_subgraph[0]
    getitem_1 = invoke_subgraph[1];  invoke_subgraph = None
    repeated_subgraph0_1 = self.repeated_subgraph0
    invoke_subgraph_1 = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0_1, 'subgraph_0', getitem, getitem_1, p_mod_list_1_linear1_weight, p_mod_list_1_linear1_bias, p_mod_list_1_linear2_weight, p_mod_list_1_linear2_bias);  repeated_subgraph0_1 = getitem = getitem_1 = p_mod_list_1_linear1_weight = p_mod_list_1_linear1_bias = p_mod_list_1_linear2_weight = p_mod_list_1_linear2_bias = None
    getitem_2 = invoke_subgraph_1[0]
    getitem_3 = invoke_subgraph_1[1];  invoke_subgraph_1 = None
    repeated_subgraph0_2 = self.repeated_subgraph0
    invoke_subgraph_2 = torch.ops.higher_order.invoke_subgraph(repeated_subgraph0_2, 'subgraph_0', getitem_2, getitem_3, p_mod_list_2_linear1_weight, p_mod_list_2_linear1_bias, p_mod_list_2_linear2_weight, p_mod_list_2_linear2_bias);  repeated_subgraph0_2 = getitem_2 = getitem_3 = p_mod_list_2_linear1_weight = p_mod_list_2_linear1_bias = p_mod_list_2_linear2_weight = p_mod_list_2_linear2_bias = None
    getitem_4 = invoke_subgraph_2[0]
    getitem_5 = invoke_subgraph_2[1];  invoke_subgraph_2 = None
    with_effects = torch.ops.higher_order.with_effects(getitem_4, torch.ops.mylib.record_memory.default, 'forward', 'N');  getitem_4 = None
    getitem_6 = with_effects[0];  with_effects = None
    return (getitem_6, getitem_5)""",
            )

            self.assertExpectedInline(
                decomp.graph_module.repeated_subgraph0.code.strip(),
                """\
def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1):
    with_effects = torch.ops.higher_order.with_effects(arg0_1, torch.ops.mylib.record_memory.default, 'forward', 'N');  arg0_1 = None
    getitem = with_effects[0];  with_effects = None
    permute = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
    addmm = torch.ops.aten.addmm.default(arg3_1, arg1_1, permute);  arg3_1 = arg1_1 = permute = None
    relu = torch.ops.aten.relu.default(addmm);  addmm = None
    permute_1 = torch.ops.aten.permute.default(arg4_1, [1, 0]);  arg4_1 = None
    addmm_1 = torch.ops.aten.addmm.default(arg5_1, relu, permute_1);  arg5_1 = relu = permute_1 = None
    return (getitem, addmm_1)""",
            )

            recorded_list.clear()
            out2 = ep.module()(x)
            self.assertEqual(len(recorded_list), 4)
            self.assertTrue(torch.allclose(model(x)[0], out2[0]))

            # Test when we unlift the tokens from the graph. This is used in the inductor path.
            with (
                tracing(TracingContext(None)),
                torch._functorch.config.patch(unlift_effect_tokens=True),
            ):
                gm, gs = aot_export_module(ep.module(), (x,), trace_joint=False)
                self.assertExpectedInline(
                    str(gm.code).strip(),
                    """\
def forward(self, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1):
    _make_token_default = torch.ops.prims._make_token.default()
    repeated_subgraph0 = self.repeated_subgraph0
    with_effects_1 = torch.ops.higher_order.with_effects(_make_token_default, torch.ops.higher_order.invoke_subgraph, repeated_subgraph0, 'subgraph_0', arg13_1, arg1_1, arg2_1, arg3_1, arg4_1);  _make_token_default = repeated_subgraph0 = arg13_1 = arg1_1 = arg2_1 = arg3_1 = arg4_1 = None
    getitem = with_effects_1[0]
    getitem_1 = with_effects_1[1];  with_effects_1 = None
    repeated_subgraph0_1 = self.repeated_subgraph0
    with_effects_2 = torch.ops.higher_order.with_effects(getitem, torch.ops.higher_order.invoke_subgraph, repeated_subgraph0_1, 'subgraph_0', getitem_1, arg5_1, arg6_1, arg7_1, arg8_1);  getitem = repeated_subgraph0_1 = getitem_1 = arg5_1 = arg6_1 = arg7_1 = arg8_1 = None
    getitem_2 = with_effects_2[0]
    getitem_3 = with_effects_2[1];  with_effects_2 = None
    repeated_subgraph0_2 = self.repeated_subgraph0
    with_effects_3 = torch.ops.higher_order.with_effects(getitem_2, torch.ops.higher_order.invoke_subgraph, repeated_subgraph0_2, 'subgraph_0', getitem_3, arg9_1, arg10_1, arg11_1, arg12_1);  getitem_2 = repeated_subgraph0_2 = getitem_3 = arg9_1 = arg10_1 = arg11_1 = arg12_1 = None
    getitem_4 = with_effects_3[0]
    getitem_5 = with_effects_3[1];  with_effects_3 = None
    with_effects = torch.ops.higher_order.with_effects(getitem_4, torch.ops.mylib.record_memory.default, 'forward', 'N');  getitem_4 = None
    getitem_6 = with_effects[0];  with_effects = None
    _sink_tokens_default = torch.ops.prims._sink_tokens.default([getitem_6]);  getitem_6 = _sink_tokens_default = None
    return (getitem_5,)""",
                )
                self.assertExpectedInline(
                    str(gm.repeated_subgraph0.code).strip(),
                    """\
def forward(self, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1):
    _make_token_default = torch.ops.prims._make_token.default()
    with_effects = torch.ops.higher_order.with_effects(_make_token_default, torch.ops.mylib.record_memory.default, 'forward', 'N');  _make_token_default = None
    getitem = with_effects[0];  with_effects = None
    t = torch.ops.aten.t.default(arg2_1);  arg2_1 = None
    addmm = torch.ops.aten.addmm.default(arg3_1, arg1_1, t);  arg3_1 = arg1_1 = t = None
    relu = torch.ops.aten.relu.default(addmm);  addmm = None
    t_1 = torch.ops.aten.t.default(arg4_1);  arg4_1 = None
    addmm_1 = torch.ops.aten.addmm.default(arg5_1, relu, t_1);  arg5_1 = relu = t_1 = None
    _sink_tokens_default = torch.ops.prims._sink_tokens.default([getitem]);  getitem = _sink_tokens_default = None
    return (addmm_1,)""",
                )

        recorded_list.clear()
        out2 = torch.compile(model)(x)
        self.assertEqual(len(recorded_list), 4)
        self.assertTrue(torch.allclose(model(x)[0], out2[0], atol=1e-7, rtol=1e-4))

    @onlyAccelerator
    @unittest.skipIf(_WINDOWS_WITHOUT_TRITON, "requires Triton on Windows")
    @skipCUDAIf(not PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN, "triton")
    def test_effectful_op_with_flex_attention(self, device):
        """Test that effectful custom ops work with flex_attention."""
        from torch._library.effects import EffectType
        from torch.nn.attention.flex_attention import flex_attention

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:

            @torch.library.custom_op("mylib::noop", mutates_args=())
            def noop(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            @noop.register_fake
            def noop_fake(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            noop.register_effect(EffectType.ORDERED)

            def score_mod(score, b, h, q_idx, kv_idx):
                return score

            def fn(q, k, v):
                q = torch.ops.mylib.noop(q)
                out = flex_attention(q, k, v, score_mod=score_mod)
                return out

            batch_size, num_heads, seq_len, head_dim = 2, 4, 128, 64
            q = torch.randn(
                batch_size,
                num_heads,
                seq_len,
                head_dim,
                device=device,
                dtype=torch.float16,
            )
            k = torch.randn(
                batch_size,
                num_heads,
                seq_len,
                head_dim,
                device=device,
                dtype=torch.float16,
            )
            v = torch.randn(
                batch_size,
                num_heads,
                seq_len,
                head_dim,
                device=device,
                dtype=torch.float16,
            )

            compiled_fn = torch.compile(fn)
            out = compiled_fn(q, k, v)
            self.assertEqual(out.shape, (batch_size, num_heads, seq_len, head_dim))


instantiate_device_type_tests(
    TestWithEffectsDevice, globals(), only_for=("cuda", "xpu"), allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
