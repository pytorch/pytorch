# Owner(s): ["module: dynamo"]
import functools
from types import SimpleNamespace

import torch
import torch._dynamo.test_case
import torch._functorch.config
import torch.nn as nn
import torch.nn.functional as F
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.source import ConstantSource
from torch._functorch.partitioners import has_recomputable_rng_ops, is_rng_op
from torch.fx.experimental.sym_node import SymNode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.testing._internal.common_utils import HardwareClassification
from torch.utils.checkpoint import checkpoint


def _grad(*args, **kwargs):
    return torch.autograd.grad(*args, **kwargs)


class RematerializeACNodesPassTestBase(torch._dynamo.test_case.TestCase):
    """Tests for AC reordering optimization in full graph (forward+backward in one graph)."""

    def count_op(self, gm, target):
        return sum(1 for n in gm.graph.nodes if n.target == target)

    def _compile_and_capture(self, fn, remat_using_tags_for_fwd_loss_bwd_graph, inputs):
        captured_gm = None

        def compiler(gm, example_inputs):
            nonlocal captured_gm
            captured_gm = gm
            return gm.forward

        backend = aot_autograd(
            fw_compiler=compiler,
            bw_compiler=None,
            partition_fn=None,
        )

        with (
            torch._functorch.config.patch(
                remat_using_tags_for_fwd_loss_bwd_graph=remat_using_tags_for_fwd_loss_bwd_graph
            ),
            torch._dynamo.config.patch(trace_autograd_ops=True),
        ):
            compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)
            result = compiled_fn(*inputs)

        return result, captured_gm


class RematerializeACNodesPassTests(RematerializeACNodesPassTestBase):
    hw_classification = HardwareClassification.GENERIC

    def test_ac_rematerialize_simple_forward_backward(self):
        x = torch.randn(4, 4, requires_grad=True)
        y = torch.randn(4, 4, requires_grad=True)

        def simple_fwd_bwd(x, y):
            z = torch.utils.checkpoint.checkpoint(
                lambda a, b: torch.sigmoid(torch.matmul(a, b)),
                x,
                y,
                use_reentrant=False,
            )
            loss = z.sum()

            dx, dy = _grad(loss, (x, y))

            return dx.detach(), dy.detach()

        (dx1, dy1), gm_without = self._compile_and_capture(
            simple_fwd_bwd, False, (x, y)
        )
        (dx2, dy2), gm_with = self._compile_and_capture(simple_fwd_bwd, True, (x, y))

        self.assertTrue(torch.allclose(dx1, dx2))
        self.assertTrue(torch.allclose(dy1, dy2))

        mm_with = self.count_op(gm_with, torch.ops.aten.mm.default)
        mm_without = self.count_op(gm_without, torch.ops.aten.mm.default)
        sigmoid_with = self.count_op(gm_with, torch.ops.aten.sigmoid.default)
        sigmoid_without = self.count_op(gm_without, torch.ops.aten.sigmoid.default)
        self.assertEqual(mm_with, 4, "mm should be recomputed in backward")
        self.assertEqual(mm_without, 3)
        self.assertEqual(sigmoid_with, 2, "sigmoid should be recomputed in backward")
        self.assertEqual(sigmoid_without, 1)

        self.assertExpectedInline(
            gm_with.code.strip(),
            """\
def forward(self, arg0_1, arg1_1):
    mm = torch.ops.aten.mm.default(arg0_1, arg1_1)
    sigmoid = torch.ops.aten.sigmoid.default(mm);  mm = None
    sum_1 = torch.ops.aten.sum.default(sigmoid);  sigmoid = None
    ones_like = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format);  sum_1 = None
    expand = torch.ops.aten.expand.default(ones_like, [4, 4]);  ones_like = None
    mm_recomputed = torch.ops.aten.mm.default(arg0_1, arg1_1)
    sigmoid_recomputed = torch.ops.aten.sigmoid.default(mm_recomputed);  mm_recomputed = None
    detach_2_recomputed = torch.ops.aten.detach.default(sigmoid_recomputed);  sigmoid_recomputed = None
    detach_4 = torch.ops.aten.detach.default(detach_2_recomputed);  detach_2_recomputed = None
    sigmoid_backward = torch.ops.aten.sigmoid_backward.default(expand, detach_4);  expand = detach_4 = None
    t = torch.ops.aten.t.default(arg0_1);  arg0_1 = None
    mm_2 = torch.ops.aten.mm.default(t, sigmoid_backward);  t = None
    t_1 = torch.ops.aten.t.default(arg1_1);  arg1_1 = None
    mm_3 = torch.ops.aten.mm.default(sigmoid_backward, t_1);  sigmoid_backward = t_1 = None
    detach_5 = torch.ops.aten.detach.default(mm_3);  mm_3 = None
    detach_6 = torch.ops.aten.detach.default(mm_2);  mm_2 = None
    return (detach_5, detach_6)""",
        )

    def test_ac_rematerialize_with_rng_ops_raises_error(self):
        x = torch.randn(4, 4, requires_grad=True)

        def fwd_bwd_with_rng(x):
            z = torch.utils.checkpoint.checkpoint(
                lambda a: torch.sigmoid(a + torch.rand_like(a)), x, use_reentrant=False
            )
            loss = z.sum()

            dx = _grad(loss, x)[0]

            return dx

        with self.assertRaisesRegex(
            torch._dynamo.exc.BackendCompilerFailed,
            "Activation checkpoint rematerialization in `forward-loss-backward` graph does not support RNG ops in recompute regions.",
        ):
            self._compile_and_capture(fwd_bwd_with_rng, True, (x,))

    def test_ac_rematerialize_sdpa_rng_classification(self):
        sdpa_ops = [
            torch.ops.aten.scaled_dot_product_attention.default,
            torch.ops.aten._scaled_dot_product_attention_math_for_mps.default,
            torch.ops.aten._scaled_dot_product_cudnn_attention.default,
            torch.ops.aten._scaled_dot_product_cudnn_attention_backward.default,
            torch.ops.aten._scaled_dot_product_flash_attention.default,
            torch.ops.aten._scaled_dot_product_flash_attention.quantized,
            torch.ops.aten._scaled_dot_product_efficient_attention.default,
            torch.ops.aten._scaled_dot_product_efficient_attention_backward.default,
            torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default,
            torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
            torch.ops.aten._flash_attention_forward.default,
            torch.ops.aten._flash_attention_forward.quantized,
            torch.ops.aten._flash_attention_forward_no_dropout_inplace.default,
            torch.ops.aten._efficient_attention_forward.default,
            torch.ops.aten._cudnn_attention_forward.default,
        ]
        shape_env = ShapeEnv()
        zero_symbol = shape_env.create_symbol(
            0.0,
            source=ConstantSource("dropout_zero"),
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        nonzero_symbol = shape_env.create_symbol(
            0.1,
            source=ConstantSource("dropout_nonzero"),
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        symfloat_zero = torch.SymFloat(SymNode(zero_symbol, shape_env, float, hint=0.0))
        symfloat_nonzero = torch.SymFloat(
            SymNode(nonzero_symbol, shape_env, float, hint=0.1)
        )
        dropout_cases = [
            (0, False),
            (0.0, False),
            (-0.0, False),
            (1e-12, True),
            (0.1, True),
            (float("nan"), True),
        ]

        for op in sdpa_ops:
            dropout_arg_idx = next(
                idx
                for idx, arg in enumerate(op._schema.arguments)
                if arg.name == "dropout_p"
            )
            for dropout_p, expected in dropout_cases:
                with self.subTest(op=op, dropout_p=dropout_p):
                    graph = torch.fx.Graph()
                    q = graph.placeholder("q")
                    args = [q] * (dropout_arg_idx + 1)
                    args[dropout_arg_idx] = dropout_p
                    node = graph.call_function(op, tuple(args), {})
                    node.meta["recompute"] = (
                        torch.utils.checkpoint.CheckpointPolicy.PREFER_RECOMPUTE
                    )
                    graph.output(node)
                    gm = torch.fx.GraphModule({}, graph)

                    self.assertEqual(has_recomputable_rng_ops(gm), expected)

            with self.subTest(op=op, dropout_p="dynamic"):
                graph = torch.fx.Graph()
                q = graph.placeholder("q")
                dropout_p = graph.placeholder("dropout_p")
                args = [q] * (dropout_arg_idx + 1)
                args[dropout_arg_idx] = dropout_p
                node = graph.call_function(op, tuple(args), {})
                node.meta["recompute"] = (
                    torch.utils.checkpoint.CheckpointPolicy.PREFER_RECOMPUTE
                )
                graph.output(node)
                gm = torch.fx.GraphModule({}, graph)

                self.assertTrue(has_recomputable_rng_ops(gm))

            for dropout_p, expected in dropout_cases:
                with self.subTest(op=op, kwarg_dropout_p=dropout_p):
                    graph = torch.fx.Graph()
                    q = graph.placeholder("q")
                    node = graph.call_function(
                        op, tuple([q] * dropout_arg_idx), {"dropout_p": dropout_p}
                    )
                    node.meta["recompute"] = (
                        torch.utils.checkpoint.CheckpointPolicy.PREFER_RECOMPUTE
                    )
                    graph.output(node)
                    gm = torch.fx.GraphModule({}, graph)

                    self.assertEqual(has_recomputable_rng_ops(gm), expected)

            for dropout_p, expected in [
                (symfloat_zero, False),
                (symfloat_nonzero, True),
            ]:
                with self.subTest(op=op, symfloat_dropout_p=dropout_p):
                    args = [None] * (dropout_arg_idx + 1)
                    args[dropout_arg_idx] = dropout_p
                    node = SimpleNamespace(target=op, args=tuple(args), kwargs={})

                    self.assertEqual(is_rng_op(node), expected)

    def test_ac_rematerialize_with_no_annotations(self):
        x = torch.randn(4, 4, requires_grad=True)

        def fwd_bwd(x):
            z = torch.utils.checkpoint.checkpoint(
                lambda a: torch.sigmoid(a + 4), x, use_reentrant=False
            )
            loss = z.sum()
            return _grad(loss, x)[0]

        result_with, gm_with = self._compile_and_capture(fwd_bwd, True, (x,))
        result_without, gm_without = self._compile_and_capture(fwd_bwd, False, (x,))

        self.assertTrue(torch.allclose(result_with, result_without))

        # autograd_backward tagging is automatic now, so remat should still work
        sigmoid_with = self.count_op(gm_with, torch.ops.aten.sigmoid.default)
        sigmoid_without = self.count_op(gm_without, torch.ops.aten.sigmoid.default)
        self.assertEqual(sigmoid_with, 2, "sigmoid should be recomputed in backward")
        self.assertEqual(sigmoid_without, 1)

    def test_ac_rematerialize_with_selective_checkpoint_policy(self):
        x = torch.randn(4, 128, requires_grad=True)
        w1 = torch.randn(128, 128, requires_grad=True)
        b1 = torch.randn(128, requires_grad=True)

        def policy_fn(ctx, op, *args, **kwargs):
            if op == torch.ops.aten.addmm.default:
                return torch.utils.checkpoint.CheckpointPolicy.MUST_SAVE
            return torch.utils.checkpoint.CheckpointPolicy.PREFER_RECOMPUTE

        context_fn = functools.partial(
            torch.utils.checkpoint.create_selective_checkpoint_contexts, policy_fn
        )

        def fwd_bwd_with_policy(x, w1, b1):
            def checkpoint_fn(inp, w, b):
                linear = torch.nn.functional.linear(inp, w, b)
                return torch.relu(linear)

            result = torch.utils.checkpoint.checkpoint(
                checkpoint_fn, x, w1, b1, use_reentrant=False, context_fn=context_fn
            )
            loss = result.sum()

            dx, dw, db = _grad(loss, (x, w1, b1))
            return dx, dw, db

        result_with, gm_with = self._compile_and_capture(
            fwd_bwd_with_policy, True, (x, w1, b1)
        )
        result_without, gm_without = self._compile_and_capture(
            fwd_bwd_with_policy, False, (x, w1, b1)
        )

        torch.testing.assert_close(result_with[0], result_without[0])
        torch.testing.assert_close(result_with[1], result_without[1])
        torch.testing.assert_close(result_with[2], result_without[2])

        addmm_without = self.count_op(gm_without, torch.ops.aten.addmm.default)
        relu_without = self.count_op(gm_without, torch.ops.aten.relu.default)

        addmm_with = self.count_op(gm_with, torch.ops.aten.addmm.default)
        relu_with = self.count_op(gm_with, torch.ops.aten.relu.default)

        self.assertEqual(addmm_without, addmm_with)
        self.assertEqual(relu_with, relu_without + 1)

        recomputed_nodes = [
            n.name for n in gm_with.graph.nodes if "_recomputed" in n.name
        ]
        self.assertNotIn("addmm_recomputed", recomputed_nodes)

        self.assertTrue(
            any("relu" in name for name in recomputed_nodes),
            lambda msg: f"{msg}\nExpected relu_recomputed but got: {recomputed_nodes}",
        )

    def _compile_with_joint_graph_pass_and_capture(self, fn, inputs):
        from torch._inductor.fx_passes.joint_graph import joint_graph_passes

        captured_gm_before = None
        captured_gm_after = None

        def custom_compiler(gm, example_inputs):
            nonlocal captured_gm_before, captured_gm_after
            import copy

            captured_gm_before = copy.deepcopy(gm)
            joint_graph_passes(gm)
            captured_gm_after = gm
            return gm.forward

        backend = aot_autograd(
            fw_compiler=custom_compiler,
            bw_compiler=None,
            partition_fn=None,
        )

        with torch._dynamo.config.patch(trace_autograd_ops=True):
            compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)
            result = compiled_fn(*inputs)

        return result, captured_gm_before, captured_gm_after

    def test_joint_graph_passes_view_optimization(self):
        x = torch.randn(4, 4, requires_grad=True)

        def fwd_bwd_with_views(x):
            def checkpoint_fn(a):
                b = a.view(16)
                c = b.view(4, 4)
                return torch.sigmoid(c)

            z = torch.utils.checkpoint.checkpoint(
                checkpoint_fn,
                x,
                use_reentrant=False,
            )
            loss = z.sum()

            dx = _grad(loss, x)[0]

            return dx.detach()

        result, gm_before, gm_after = self._compile_with_joint_graph_pass_and_capture(
            fwd_bwd_with_views, (x,)
        )

        result_eager = torch.autograd.grad(torch.sigmoid(x).sum(), x)[0]
        self.assertTrue(torch.allclose(result, result_eager, atol=1e-5))

        view_count_before = self.count_op(gm_before, torch.ops.aten.view.default)
        view_count_after = self.count_op(gm_after, torch.ops.aten.view.default)
        self.assertTrue(view_count_after == 0)
        self.assertTrue(view_count_before == 6)

        self.assertExpectedInline(
            gm_after.code.strip(),
            """\
def forward(self, arg0_1):
    sigmoid = torch.ops.aten.sigmoid.default(arg0_1)
    sum_1 = torch.ops.aten.sum.default(sigmoid);  sigmoid = None
    ones_like = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format);  sum_1 = None
    expand = torch.ops.aten.expand.default(ones_like, [4, 4]);  ones_like = None
    sigmoid_recomputed = torch.ops.aten.sigmoid.default(arg0_1);  arg0_1 = None
    detach_3_recomputed = torch.ops.aten.detach.default(sigmoid_recomputed);  sigmoid_recomputed = None
    detach_5 = torch.ops.aten.detach.default(detach_3_recomputed);  detach_3_recomputed = None
    sigmoid_backward = torch.ops.aten.sigmoid_backward.default(expand, detach_5);  expand = detach_5 = None
    detach_6 = torch.ops.aten.detach.default(sigmoid_backward);  sigmoid_backward = None
    return (detach_6,)""",
        )

    def test_joint_graph_passes_permute_optimization(self):
        x = torch.randn(4, 4, requires_grad=True)

        def fwd_bwd_with_permute(x):
            def checkpoint_fn(a):
                b = a.permute(1, 0)
                c = b.permute(1, 0)
                return torch.sigmoid(c)

            z = torch.utils.checkpoint.checkpoint(
                checkpoint_fn,
                x,
                use_reentrant=False,
            )
            loss = z.sum()

            dx = _grad(loss, x)[0]

            return dx.detach()

        result, gm_before, gm_after = self._compile_with_joint_graph_pass_and_capture(
            fwd_bwd_with_permute, (x,)
        )

        result_eager = torch.autograd.grad(torch.sigmoid(x).sum(), x)[0]
        self.assertTrue(torch.allclose(result, result_eager, atol=1e-5))

        permute_count_before = self.count_op(gm_before, torch.ops.aten.permute.default)
        permute_count_after = self.count_op(gm_after, torch.ops.aten.permute.default)
        self.assertTrue(permute_count_after == 0)
        self.assertTrue(permute_count_before == 6)

        self.assertExpectedInline(
            gm_after.code.strip(),
            """\
def forward(self, arg0_1):
    sigmoid = torch.ops.aten.sigmoid.default(arg0_1)
    sum_1 = torch.ops.aten.sum.default(sigmoid);  sigmoid = None
    ones_like = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format);  sum_1 = None
    expand = torch.ops.aten.expand.default(ones_like, [4, 4]);  ones_like = None
    sigmoid_recomputed = torch.ops.aten.sigmoid.default(arg0_1);  arg0_1 = None
    detach_3_recomputed = torch.ops.aten.detach.default(sigmoid_recomputed);  sigmoid_recomputed = None
    detach_5 = torch.ops.aten.detach.default(detach_3_recomputed);  detach_3_recomputed = None
    sigmoid_backward = torch.ops.aten.sigmoid_backward.default(expand, detach_5);  expand = detach_5 = None
    detach_6 = torch.ops.aten.detach.default(sigmoid_backward);  sigmoid_backward = None
    return (detach_6,)""",
        )

    @torch._dynamo.config.patch(skip_fwd_side_effects_in_bwd_under_checkpoint=True)
    def test_attr_compile_submodules_in_checkpoint_wrapper(self):
        """Compiling submodules inside a checkpointed block should not hit the
        recompile limit due to WeakKeyDictionary guards in the pack_hook."""
        from torch.utils.checkpoint import checkpoint

        class Block(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.norm1 = nn.RMSNorm(dim)
                self.linear1 = nn.Linear(dim, dim, bias=False)
                self.norm2 = nn.RMSNorm(dim)
                self.linear2 = nn.Linear(dim, dim, bias=False)
                self.norm3 = nn.RMSNorm(dim)
                self.linear3 = nn.Linear(dim, dim, bias=False)

            def forward(self, x):
                x = x + self.linear1(self.norm1(x))
                x = x + self.linear2(self.norm2(x))
                x = x + self.linear3(self.norm3(x))
                return x

        class CheckpointedBlock(nn.Module):
            def __init__(self, block):
                super().__init__()
                self.block = block

            def forward(self, x):
                return checkpoint(self.block, x, use_reentrant=False)

        dim = 32
        block = Block(dim)

        x_ref = torch.randn(4, dim, requires_grad=True)
        ref = block(x_ref)
        ref.sum().backward()

        block_cp = Block(dim)
        block_cp.load_state_dict(block.state_dict())
        wrapped = CheckpointedBlock(block_cp)

        for _, submod in wrapped.block.named_children():
            submod.compile(backend="aot_eager")

        with torch._dynamo.config.patch(recompile_limit=2):
            x_test = x_ref.detach().clone().requires_grad_(True)
            result = wrapped(x_test)
            result.sum().backward()

        self.assertEqual(ref, result)
        self.assertEqual(x_ref.grad, x_test.grad)

    def test_multiple_user_phase_annotations_errors(self):
        x = torch.randn(4, 4, requires_grad=True)
        w = torch.randn(4, 4, requires_grad=True)

        def fn(x, w):
            z = torch.utils.checkpoint.checkpoint(
                lambda a, b: torch.sin(a @ b), x, w, use_reentrant=False
            )
            loss = z.sum()
            with torch.fx.traceback.annotate({"phase": "backward"}):
                dx, dw = _grad(loss, (x, w))
            # Non-backward computation between two backward annotations
            out = dx + dw
            with torch.fx.traceback.annotate({"phase": "backward"}):
                out = out * 2
            return out.detach()

        with self.assertRaisesRegex(RuntimeError, "backward regions annotated"):
            self._compile_and_capture(fn, True, (x, w))

    def test_user_phase_annotation_with_extra_autograd_grad(self):
        """Only the user-annotated backward region gets rematerialization."""
        x = torch.randn(4, 4, requires_grad=True)
        w1 = torch.randn(4, 4, requires_grad=True)
        w2 = torch.randn(4, 4, requires_grad=True)

        def fn(x, w1, w2):
            z1 = torch.utils.checkpoint.checkpoint(
                lambda a, b: torch.sin(a @ b), x, w1, use_reentrant=False
            )
            z2 = torch.utils.checkpoint.checkpoint(
                lambda a, b: torch.sigmoid(a @ b), x, w2, use_reentrant=False
            )
            loss1 = z1.sum()
            loss2 = z2.sum()
            # Only the first backward is annotated
            with torch.fx.traceback.annotate({"phase": "backward"}):
                dx1 = _grad(loss1, (x,))
            # Second backward NOT annotated — should not get remat
            dx2 = _grad(loss2, (x,))
            return (dx1[0] + dx2[0]).detach()

        _, gm_with = self._compile_and_capture(fn, True, (x, w1, w2))

        self.assertExpectedInline(
            gm_with.code.strip(),
            """\
def forward(self, arg0_1, arg1_1, arg2_1):
    mm = torch.ops.aten.mm.default(arg2_1, arg0_1)
    sin = torch.ops.aten.sin.default(mm);  mm = None
    sum_1 = torch.ops.aten.sum.default(sin);  sin = None
    ones_like = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format);  sum_1 = None
    expand = torch.ops.aten.expand.default(ones_like, [4, 4]);  ones_like = None
    mm_recomputed = torch.ops.aten.mm.default(arg2_1, arg0_1)
    cos = torch.ops.aten.cos.default(mm_recomputed);  mm_recomputed = None
    mul = torch.ops.aten.mul.Tensor(expand, cos);  expand = cos = None
    t = torch.ops.aten.t.default(arg0_1);  arg0_1 = None
    mm_2 = torch.ops.aten.mm.default(mul, t);  mul = t = None
    mm_3 = torch.ops.aten.mm.default(arg2_1, arg1_1);  arg2_1 = None
    sigmoid = torch.ops.aten.sigmoid.default(mm_3);  mm_3 = None
    detach_4 = torch.ops.aten.detach.default(sigmoid)
    sum_2 = torch.ops.aten.sum.default(sigmoid);  sigmoid = None
    ones_like_1 = torch.ops.aten.ones_like.default(sum_2, pin_memory = False, memory_format = torch.preserve_format);  sum_2 = None
    expand_1 = torch.ops.aten.expand.default(ones_like_1, [4, 4]);  ones_like_1 = None
    detach_5 = torch.ops.aten.detach.default(detach_4);  detach_4 = None
    sigmoid_backward = torch.ops.aten.sigmoid_backward.default(expand_1, detach_5);  expand_1 = detach_5 = None
    t_1 = torch.ops.aten.t.default(arg1_1);  arg1_1 = None
    mm_4 = torch.ops.aten.mm.default(sigmoid_backward, t_1);  sigmoid_backward = t_1 = None
    add = torch.ops.aten.add.Tensor(mm_2, mm_4);  mm_2 = mm_4 = None
    detach_6 = torch.ops.aten.detach.default(add);  add = None
    return (detach_6,)""",
        )

    def test_chunked_loss_remat(self):
        """Chunked loss pattern: multiple backward regions from chunk_loss.backward()
        calls, but only the final x.backward() region needs remat. The pass should
        skip the chunk backwards and only rematerialize for the final one."""
        dim = 32
        chunksz = 4

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = nn.Linear(dim, dim, bias=False)
                self.l2 = nn.Linear(dim, dim, bias=False)

            def _fn(self, x):
                return self.l2(F.gelu(self.l1(x), approximate="tanh"))

            def forward(self, x):
                return checkpoint(self._fn, x, use_reentrant=False)

        class ChunkedLoss(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = Block()
                self.head = nn.Linear(dim, dim, bias=False)

            def forward(self, x, y):
                x = self.block(x)
                x_detached = x.detach().requires_grad_()
                total = 0
                for start in range(0, x_detached.shape[0], chunksz):
                    end = start + chunksz
                    chunk_loss = (
                        F.mse_loss(
                            self.head(x_detached[start:end]),
                            y[start:end],
                            reduction="sum",
                        )
                        / x_detached.shape[0]
                    )
                    chunk_loss.backward()
                    total = total + chunk_loss.detach()
                x.backward(x_detached.grad)
                return total

        model = ChunkedLoss()
        x = torch.randn(12, dim)
        y = torch.randn(12, dim)

        result_with, gm_with = self._compile_and_capture(model, True, (x, y))
        result_without, gm_without = self._compile_and_capture(model, False, (x, y))

        torch.testing.assert_close(result_with, result_without)

        # Without remat, gelu appears once (forward only).
        # With remat, gelu is duplicated into the backward region.
        gelu_without = self.count_op(gm_without, torch.ops.aten.gelu.default)
        gelu_with = self.count_op(gm_with, torch.ops.aten.gelu.default)
        self.assertEqual(gelu_without, 1)
        self.assertEqual(gelu_with, 2, "gelu should be recomputed in backward")

    def test_two_backward_regions_needing_remat_errors(self):
        """Two independent backward calls that both need recompute should error."""
        dim = 32

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = nn.Linear(dim, dim, bias=False)
                self.l2 = nn.Linear(dim, dim, bias=False)

            def _fn(self, x):
                return self.l2(F.gelu(self.l1(x), approximate="tanh"))

            def forward(self, x):
                return checkpoint(self._fn, x, use_reentrant=False)

        class TwoBackwards(nn.Module):
            def __init__(self):
                super().__init__()
                self.block1 = Block()
                self.block2 = Block()

            def forward(self, x):
                y = self.block1(x)
                z = self.block2(y)
                z.sum().backward(retain_graph=True)
                y.sum().backward()
                return z.detach()

        x = torch.randn(8, dim, requires_grad=True)

        with self.assertRaisesRegex(
            torch._dynamo.exc.BackendCompilerFailed,
            "require recomputation",
        ):
            self._compile_and_capture(TwoBackwards(), True, (x,))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
