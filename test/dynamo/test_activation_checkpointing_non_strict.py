# Owner(s): ["module: dynamo"]
import functools

import torch
import torch._dynamo.test_case
import torch.nn as nn
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.utils.checkpoint import (
    checkpoint,
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)


class ActivationCheckpointingNonStrictTracerTests(torch._dynamo.test_case.TestCase):
    """Tests for non-strict tracing flag interaction with checkpoint."""

    hw_classification = HardwareClassification.GENERIC

    @staticmethod
    def _count_backward_regions(gm):
        regions = 0
        in_backward = False
        for node in gm.graph.nodes:
            is_backward = bool(node.meta.get("autograd_backward", False))
            if is_backward and not in_backward:
                regions += 1
            in_backward = is_backward
        return regions

    def test_backward_nodes_have_seq_nr_under_non_strict(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                return checkpoint(
                    lambda x: torch.sin(x @ self.w), x, use_reentrant=False
                )

        gm = self._trace_train_step(Model(), torch.randn(2, 4))
        forward_seq_nrs = {
            node.meta["seq_nr"]
            for node in gm.graph.nodes
            if node.op == "call_function"
            and not node.meta.get("autograd_backward", False)
            and "seq_nr" in node.meta
        }
        backward_seq_nrs = {
            node.meta["seq_nr"]
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.meta.get("autograd_backward", False)
            and "seq_nr" in node.meta
        }

        self.assertTrue(forward_seq_nrs)
        self.assertTrue(backward_seq_nrs)
        self.assertSetEqual(backward_seq_nrs, forward_seq_nrs)

    def test_patch_autograd_grad_requires_non_strict_tracing(self):
        x = torch.randn(2, 4, requires_grad=True)
        loss = torch.sin(x).sum()

        with torch.compiler._patch_autograd_grad():
            with self.assertRaisesRegex(
                AssertionError,
                "_patch_autograd_grad\\(\\) must be used under "
                "_non_strict_tracing_context\\(\\)",
            ):
                torch.autograd.grad(loss, (x,))

    def test_patch_engine_backward_requires_non_strict_tracing(self):
        x = torch.randn(2, 4, requires_grad=True)
        loss = torch.sin(x).sum()

        with torch.compiler._patch_engine_backward():
            with self.assertRaisesRegex(
                AssertionError,
                "_patch_engine_backward\\(\\) must be used under "
                "_non_strict_tracing_context\\(\\)",
            ):
                loss.backward()

    def test_patch_autograd_grad_does_not_leak_backward_tag(self):
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.traceback import preserve_node_meta

        x = torch.randn(2, 4, requires_grad=True)

        def fn(x):
            with torch.fx.traceback.annotate({"ac_region_id": 0}):
                y = torch.sin(x)
                torch.autograd.grad(y.sum(), (x,))
                return torch.neg(y)

        with (
            torch.compiler._non_strict_tracing_context(),
            torch.compiler._patch_autograd_grad(),
            preserve_node_meta(),
        ):
            gm = make_fx(fn)(x)

        backward_nodes = [
            node for node in gm.graph.nodes if node.meta.get("autograd_backward", False)
        ]
        self.assertTrue(backward_nodes)

        neg_nodes = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.neg.default
        )
        self.assertEqual(len(neg_nodes), 1)
        self.assertNotIn("autograd_backward", neg_nodes[0].meta)
        self.assertEqual(neg_nodes[0].meta.get("custom", {}), {"ac_region_id": 0})

    def test_patch_engine_backward_does_not_leak_backward_tag(self):
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.traceback import preserve_node_meta

        x = torch.randn(2, 4, requires_grad=True)

        def fn(x):
            with torch.fx.traceback.annotate({"ac_region_id": 0}):
                y = torch.sin(x)
                y.sum().backward()
                return torch.neg(y)

        with (
            torch.compiler._non_strict_tracing_context(),
            torch.compiler._patch_engine_backward(),
            preserve_node_meta(),
        ):
            gm = make_fx(fn)(x)

        backward_nodes = [
            node for node in gm.graph.nodes if node.meta.get("autograd_backward", False)
        ]
        self.assertTrue(backward_nodes)

        neg_nodes = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.neg.default
        )
        self.assertEqual(len(neg_nodes), 1)
        self.assertNotIn("autograd_backward", neg_nodes[0].meta)
        self.assertEqual(neg_nodes[0].meta.get("custom", {}), {"ac_region_id": 0})

    def test_patch_autograd_grad_mlp_has_single_contiguous_backward_region(self):
        class Block(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.fc1 = nn.Linear(dim, dim * 2)
                self.fc2 = nn.Linear(dim * 2, dim)

            def forward(self, x):
                return x + self.fc2(torch.relu(self.fc1(x)))

        class Model(nn.Module):
            def __init__(self, dim=32, depth=6):
                super().__init__()
                self.blocks = nn.ModuleList([Block(dim) for _ in range(depth)])

            def forward(self, x):
                for block in self.blocks:
                    x = block(x)
                return x

        gm = self._trace_train_step(Model(), torch.randn(4, 16, 32))
        self.assertEqual(self._count_backward_regions(gm), 1)

    def _trace_train_step(self, mod, x):
        import torch.utils._pytree as pytree
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.traceback import preserve_node_meta
        from torch.nn.utils import stateless

        params = dict(mod.named_parameters())
        flat_params, params_spec = pytree.tree_flatten(params)
        params_len = len(flat_params)

        def train_step(*all_args):
            p = pytree.tree_unflatten(list(all_args[:params_len]), params_spec)
            with stateless._reparametrize_module(mod, p):
                loss = mod(all_args[params_len]).sum()
                return torch.autograd.grad(loss, all_args[:params_len])

        full_args = (*flat_params, x)

        with (
            torch.compiler._non_strict_tracing_context(),
            torch.compiler._patch_autograd_grad(),
            preserve_node_meta(),
        ):
            return make_fx(train_step)(*full_args)

    def test_checkpoint_traces_through_eager_ac_under_non_strict(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                return checkpoint(
                    lambda x: torch.sin(x @ self.w), x, use_reentrant=False
                )

        gm = self._trace_train_step(Model(), torch.randn(2, 4))

        # Everything is recomputed in backward: mm_1 is the recomputed mm.
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, arg0_1, arg1_1):
    mm = torch.ops.aten.mm.default(arg1_1, arg0_1)
    sin = torch.ops.aten.sin.default(mm);  mm = None
    sum_1 = torch.ops.aten.sum.default(sin);  sin = None
    ones_like = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format);  sum_1 = None
    expand = torch.ops.aten.expand.default(ones_like, [2, 4]);  ones_like = None
    mm_1 = torch.ops.aten.mm.default(arg1_1, arg0_1);  arg0_1 = None
    alias = torch.ops.aten.alias.default(mm_1);  mm_1 = None
    alias_1 = torch.ops.aten.alias.default(alias);  alias = None
    cos = torch.ops.aten.cos.default(alias_1);  alias_1 = None
    mul = torch.ops.aten.mul.Tensor(expand, cos);  expand = cos = None
    t = torch.ops.aten.t.default(arg1_1);  arg1_1 = None
    mm_2 = torch.ops.aten.mm.default(t, mul);  t = mul = None
    return (mm_2,)""",
        )

    def test_sac_traces_through_eager_ac_under_non_strict(self):
        def policy_fn(ctx, func, *args, **kwargs):
            if func == torch.ops.aten.mm.default:
                return CheckpointPolicy.PREFER_RECOMPUTE
            return CheckpointPolicy.MUST_SAVE

        def context_fn():
            return create_selective_checkpoint_contexts(policy_fn)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                def fn(x):
                    return torch.sin(x @ self.w)

                return checkpoint(fn, x, use_reentrant=False, context_fn=context_fn)

        gm = self._trace_train_step(Model(), torch.randn(2, 4))

        # mm is PREFER_RECOMPUTE so it gets recomputed in backward (mm_1).
        # sin is MUST_SAVE so its output is saved via alias under make_fx's
        # default detach decomposition.
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, arg0_1, arg1_1):
    mm = torch.ops.aten.mm.default(arg1_1, arg0_1)
    sin = torch.ops.aten.sin.default(mm);  mm = None
    alias = torch.ops.aten.alias.default(sin);  alias = None
    sum_1 = torch.ops.aten.sum.default(sin);  sin = None
    ones_like = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format);  sum_1 = None
    expand = torch.ops.aten.expand.default(ones_like, [2, 4]);  ones_like = None
    mm_1 = torch.ops.aten.mm.default(arg1_1, arg0_1);  arg0_1 = None
    alias_1 = torch.ops.aten.alias.default(mm_1);  mm_1 = None
    alias_2 = torch.ops.aten.alias.default(alias_1);  alias_1 = None
    cos = torch.ops.aten.cos.default(alias_2);  alias_2 = None
    mul = torch.ops.aten.mul.Tensor(expand, cos);  expand = cos = None
    t = torch.ops.aten.t.default(arg1_1);  arg1_1 = None
    mm_2 = torch.ops.aten.mm.default(t, mul);  t = mul = None
    return (mm_2,)""",
        )

    def test_checkpoint_with_rng_op_under_non_strict(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                def fn(x):
                    return torch.nn.functional.dropout(torch.sin(x @ self.w), p=0.5)

                return checkpoint(fn, x, use_reentrant=False, preserve_rng_state=True)

        mod = Model()
        x = torch.randn(2, 4)

        import torch.utils._pytree as pytree
        from torch.nn.utils import stateless

        params = dict(mod.named_parameters())
        flat_params, params_spec = pytree.tree_flatten(params)
        params_len = len(flat_params)

        def train_step(*all_args):
            p = pytree.tree_unflatten(list(all_args[:params_len]), params_spec)
            with stateless._reparametrize_module(mod, p):
                loss = mod(all_args[params_len]).sum()
                return torch.autograd.grad(loss, all_args[:params_len])

        full_args = (*flat_params, x)

        torch.manual_seed(42)
        with torch.compiler._non_strict_tracing_context():
            gm = make_fx(train_step)(*full_args)

        # The traced graph has two independent bernoulli_ calls (forward and
        # recomputed). At replay time these produce different dropout masks
        # because get/set_rng_state are silently dropped by make_fx, so the
        # traced graph is NOT bitwise equivalent to eager. This is a known
        # limitation of tracing through eager checkpoint.
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, arg0_1, arg1_1):
    mm = torch.ops.aten.mm.default(arg1_1, arg0_1)
    sin = torch.ops.aten.sin.default(mm);  mm = None
    empty_like = torch.ops.aten.empty_like.default(sin)
    bernoulli_ = torch.ops.aten.bernoulli_.float(empty_like);  empty_like = None
    div_ = torch.ops.aten.div_.Scalar(bernoulli_, 0.5);  bernoulli_ = None
    mul = torch.ops.aten.mul.Tensor(sin, div_);  sin = div_ = None
    sum_1 = torch.ops.aten.sum.default(mul);  mul = None
    ones_like = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format);  sum_1 = None
    expand = torch.ops.aten.expand.default(ones_like, [2, 4]);  ones_like = None
    mm_1 = torch.ops.aten.mm.default(arg1_1, arg0_1);  arg0_1 = None
    alias = torch.ops.aten.alias.default(mm_1)
    sin_1 = torch.ops.aten.sin.default(mm_1);  mm_1 = None
    empty_like_1 = torch.ops.aten.empty_like.default(sin_1);  sin_1 = None
    bernoulli__1 = torch.ops.aten.bernoulli_.float(empty_like_1);  empty_like_1 = None
    div__1 = torch.ops.aten.div_.Scalar(bernoulli__1, 0.5);  bernoulli__1 = None
    mul_1 = torch.ops.aten.mul.Tensor(expand, div__1);  expand = div__1 = None
    alias_1 = torch.ops.aten.alias.default(alias);  alias = None
    cos = torch.ops.aten.cos.default(alias_1);  alias_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(mul_1, cos);  mul_1 = cos = None
    t = torch.ops.aten.t.default(arg1_1);  arg1_1 = None
    mm_2 = torch.ops.aten.mm.default(t, mul_2);  t = mul_2 = None
    return (mm_2,)""",
        )

    def test_sac_in_scan_body_under_non_strict(self):
        # scan min-cuts its own body, so the SAC policy must reach min-cut as
        # recompute tags even under non-strict tracing.
        from torch._guards import tracing, TracingContext
        from torch._higher_order_ops.scan import scan
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.traceback import preserve_node_meta

        def policy_fn(ctx, func, *args, **kwargs):
            if func == torch.ops.aten.sin.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.MUST_RECOMPUTE

        def body(c, w):
            y = checkpoint(
                lambda c, w: torch.mm(c, w).sin().cos(),
                c,
                w,
                use_reentrant=False,
                context_fn=functools.partial(
                    create_selective_checkpoint_contexts, policy_fn
                ),
            )
            return y, y.new_zeros(())

        def train_step(init, xs):
            out = scan(body, init, xs)[0]
            return torch.autograd.grad(out.sum(), (init, xs))

        init = torch.randn(2, 4, requires_grad=True)
        xs = torch.randn(3, 4, 4, requires_grad=True)
        fake_mode = FakeTensorMode()
        with (
            fake_mode,
            tracing(TracingContext(fake_mode)),
            torch.compiler._non_strict_tracing_context(),
            torch.compiler._patch_autograd_grad(),
            preserve_node_meta(),
        ):
            fake_args = [fake_mode.from_tensor(t) for t in (init, xs)]
            gm = make_fx(train_step)(*fake_args)

        def source(n):
            # Look through copies and transposes to the node that made the value.
            copies = (
                torch.ops.aten.alias_copy.default,
                torch.ops.aten.clone.default,
                torch.ops.aten.t_copy.default,
            )
            while n.op == "call_function" and n.target in copies:
                n = n.args[0]
            return n

        # The forward body saves only sin and the carry, not mm or xs.
        fw = gm.scan_combine_graph_0
        carry = fw.graph.find_nodes(op="placeholder")[0]
        (sin,) = fw.graph.find_nodes(
            op="call_function", target=torch.ops.aten.sin.default
        )
        saved = fw.graph.output_node().args[0][2:]
        self.assertEqual({source(n) for n in saved}, {carry, sin})
        # The backward body recomputes mm from the carry and xs.
        bw = gm.scan_combine_graph_1
        recomputed = [
            n
            for n in bw.graph.find_nodes(
                op="call_function", target=torch.ops.aten.mm.default
            )
            if all(a.op == "placeholder" for a in n.args)
        ]
        self.assertEqual(len(recomputed), 1)
        self.assertEqual(gm(init, xs), train_step(init, xs))

    @parametrize("preserve", [True, False])
    def test_plain_checkpoint_in_scan_body_under_non_strict(self, preserve):
        # Plain checkpoint in a scan body recomputes its whole region, as under
        # torch.compile, with or without an outer preserve_node_meta().
        import contextlib

        from torch._guards import tracing, TracingContext
        from torch._higher_order_ops.scan import scan
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.traceback import preserve_node_meta

        def body(c, w):
            y = checkpoint(
                lambda c, w: torch.mm(c.relu(), w).tanh(), c, w, use_reentrant=False
            )
            y = torch.mm(y, w).sigmoid()
            return y, y.new_zeros(())

        def train_step(init, xs):
            out = scan(body, init, xs)[0]
            return torch.autograd.grad(out.sum(), (init, xs))

        def source(n):
            # Look through copies to the node that made the value.
            copies = (torch.ops.aten.alias_copy.default, torch.ops.aten.clone.default)
            while n.op == "call_function" and n.target in copies:
                n = n.args[0]
            return n

        init = torch.randn(2, 4, requires_grad=True)
        xs = torch.randn(3, 4, 4, requires_grad=True)
        fake_mode = FakeTensorMode()
        with (
            fake_mode,
            tracing(TracingContext(fake_mode)),
            torch.compiler._non_strict_tracing_context(),
            torch.compiler._patch_autograd_grad(),
            preserve_node_meta() if preserve else contextlib.nullcontext(),
        ):
            fake_args = [fake_mode.from_tensor(t) for t in (init, xs)]
            gm = make_fx(train_step)(*fake_args)
        fw = gm.scan_combine_graph_0
        saved = {
            source(n).target if source(n).op == "call_function" else "carry"
            for n in fw.graph.output_node().args[0][2:]
        }
        # Nothing inside the checkpoint region (relu, mm, tanh) is saved.
        self.assertEqual(saved, {"carry", torch.ops.aten.sigmoid.default})
        self.assertEqual(gm(init, xs), train_step(init, xs))

    @parametrize("sac", [False, True])
    def test_checkpoint_in_eager_scan_body(self, sac):
        # Eager scan compiles its body; checkpoint's recompute tags reach
        # min-cut, so only the policy's saves cross into the backward.
        from unittest import mock

        from torch._higher_order_ops.partitioner import (
            _find_hop_subgraph_outputs,
            HopGraphMinCutPartitioner,
        )
        from torch._higher_order_ops.scan import scan
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            create_selective_checkpoint_contexts,
        )

        def policy(ctx, op, *args, **kwargs):
            if op == torch.ops.aten.tanh.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        kwargs = {}
        if sac:
            kwargs["context_fn"] = functools.partial(
                create_selective_checkpoint_contexts, policy
            )

        def body(c, w):
            y = checkpoint(
                lambda c, w: torch.mm(c.relu(), w).tanh(),
                c,
                w,
                use_reentrant=False,
                **kwargs,
            )
            y = torch.mm(y, w).sigmoid()
            return y, y.new_zeros(())

        graphs = []
        create = HopGraphMinCutPartitioner.create_partitioned_graph

        def record(*args, **kw):
            graphs.append(create(*args, **kw))
            return graphs[-1]

        init = torch.randn(2, 4, requires_grad=True)
        xs = torch.randn(3, 4, 4, requires_grad=True)
        with mock.patch.object(
            HopGraphMinCutPartitioner, "create_partitioned_graph", record
        ):
            out = scan(body, init, xs)[0]
            grads = torch.autograd.grad(out.sum(), (init, xs))

        # Eager scan partitions its body more than once (same graph each time).
        self.assertGreaterEqual(len(graphs), 1)
        hop_graph = graphs[-1]
        fw_outputs = _find_hop_subgraph_outputs(hop_graph.fw_gm)
        outputs = fw_outputs[hop_graph.n_fw_outputs :]
        copies = (torch.ops.aten.alias_copy.default, torch.ops.aten.clone.default)

        def source(n):
            # Look through copies to the node that made the value.
            while n.op == "call_function" and n.target in copies:
                n = n.args[0]
            return n.target if n.op == "call_function" else "input"

        saved = {source(n) for n in outputs}
        expected = {"input", torch.ops.aten.sigmoid.default}
        if sac:
            expected.add(torch.ops.aten.tanh.default)
        self.assertEqual(saved, expected)

        # Same grads as running the body step by step.
        c = init
        for t in range(3):
            c = torch.mm(torch.mm(c.relu(), xs[t]).tanh(), xs[t]).sigmoid()
        self.assertEqual(grads, torch.autograd.grad(c.sum(), (init, xs)))


instantiate_parametrized_tests(ActivationCheckpointingNonStrictTracerTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
