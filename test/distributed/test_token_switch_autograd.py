# Owner(s): ["oncall: distributed"]

from unittest.mock import Mock, patch

import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch._higher_order_ops.effects import has_effects
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed import _token_switch as token_switch
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


def _mock_native():
    native = Mock()

    def create_handle(group, ids, counts, layout, alignment):
        if counts is not None:
            counts.fill_(ids.shape[0])
        return Mock()

    def update_handle(handle, ids, counts):
        if counts is not None:
            counts.fill_(ids.shape[0])

    def dispatch(handle, tokens, weights, out_tokens, out_weights, out_ids):
        n = tokens.shape[0]
        out_tokens[:n].copy_(tokens)
        if out_weights is not None:
            out_weights[:n].copy_(weights)
        if out_ids is not None:
            out_ids[:n].zero_()

    def combine(handle, expert_tokens, out_tokens):
        out_tokens.copy_(expert_tokens[: out_tokens.shape[0]])

    def dispatch_backward(handle, grad_tokens, out_grads):
        out_grads[: grad_tokens.shape[0]].copy_(grad_tokens)

    def combine_backward(
        handle, grad_tokens, grad_weights, out_token_grads, out_weight_grads
    ):
        n = out_token_grads.shape[0]
        out_token_grads.copy_(grad_tokens[:n])
        out_weight_grads.copy_(grad_weights[:n])

    native._NcclEpHandle.create.side_effect = create_handle
    native._nccl_ep_update_handle.side_effect = update_handle
    native._nccl_ep_dispatch.side_effect = dispatch
    native._nccl_ep_combine.side_effect = combine
    native._nccl_ep_dispatch_backward.side_effect = dispatch_backward
    native._nccl_ep_combine_backward.side_effect = combine_backward
    return native


@instantiate_parametrized_tests
class TestTokenSwitchAutograd(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _routing(self):
        return token_switch.Routing(None, torch.zeros(2, 1, dtype=torch.int64))

    def _nccl_routing(self, handle=None):
        return token_switch._NCCLRouting(handle, torch.zeros(2, 1, dtype=torch.int64))

    @parametrize(
        "functional_path,request_weight_grad,received_weights",
        [
            (False, False, False),
            (False, False, True),
            (False, True, True),
            (True, False, True),
            (True, True, True),
        ],
    )
    def test_dispatch_backward_variants(
        self, functional_path, request_weight_grad, received_weights
    ):
        tokens = torch.randn(2, 4, requires_grad=True)
        weights = torch.randn(
            2, 1, dtype=torch.float32, requires_grad=request_weight_grad
        )
        if functional_path:
            native = _mock_native()
            routing = self._nccl_routing()
            with patch.object(token_switch, "_import_nccl_ep", return_value=native):
                received, scores, _ = token_switch._dispatch_sync_op(
                    routing._opaque_handle, tokens, weights, 2, "flat"
                )
                (received.square().sum() + scores.float().sum()).backward()
            self.assertEqual(tokens.grad, 2 * tokens.detach())
            native._nccl_ep_combine.assert_not_called()
            native._nccl_ep_combine_backward.assert_called_once()
            if request_weight_grad:
                self.assertEqual(weights.grad, torch.ones_like(weights))
            else:
                self.assertIsNone(weights.grad)
            return

        routing = self._routing()
        switch = Mock(spec=token_switch.TokenSwitch)
        switch._alloc_dispatch_outputs.return_value = (
            torch.zeros_like(tokens),
            torch.zeros_like(weights) if received_weights else None,
            None,
        )
        switch._dispatch.side_effect = lambda r, t, w, out, sc, ids: (
            out.copy_(t),
            sc.copy_(w) if sc is not None else None,
        )
        switch._combine.side_effect = lambda r, et, out: out.copy_(et)
        switch._dispatch_backward.side_effect = lambda r, gt, gs, ot, os_: (
            ot.copy_(gt),
            os_.copy_(gs),
        )
        received, scores, _ = token_switch._DispatchAutograd.apply(
            switch, routing, tokens, weights, 2
        )
        if received_weights:
            (received.square().sum() + scores.square().sum()).backward()
            self.assertEqual(tokens.grad, 2 * tokens.detach())
            if request_weight_grad:
                self.assertEqual(weights.grad, 2 * weights.detach())
            else:
                self.assertIsNone(weights.grad)
            switch._dispatch_backward.assert_called_once()
            switch._combine.assert_not_called()
        else:
            received.square().sum().backward()
            self.assertEqual(tokens.grad, 2 * tokens.detach())
            self.assertIsNone(weights.grad)
            switch._combine.assert_called_once()
            switch._dispatch_backward.assert_not_called()

    @parametrize("functional_path", [False, True])
    def test_combine_backward_preserves_padded_rows(self, functional_path):
        experts = torch.randn(5, 4, requires_grad=True)
        native = _mock_native()
        with patch.object(token_switch, "_import_nccl_ep", return_value=native):
            if functional_path:
                combined = token_switch._combine_sync_op(
                    self._nccl_routing()._opaque_handle, experts, 2, 2
                )
            else:
                switch = Mock(spec=token_switch.TokenSwitch)
                switch.max_recv_tokens_per_rank = 2
                switch._combine.side_effect = lambda r, et, out: out.copy_(et[:2])
                switch._combine_backward.side_effect = lambda r, gt, out: out[:2].copy_(
                    gt
                )
                combined = token_switch._CombineAutograd.apply(
                    switch, self._routing(), experts
                )
            combined.sum().backward()
        expected = torch.zeros_like(experts)
        expected[:2] = 1
        self.assertEqual(experts.grad, expected)
        grad_buf = (
            native._nccl_ep_dispatch_backward.call_args.args[2]
            if functional_path
            else switch._combine_backward.call_args.args[2]
        )
        self.assertEqual(grad_buf.shape, experts.shape)

    def test_backward_after_routing_update_raises(self):
        handle = Mock()
        routing = self._nccl_routing(handle)
        tokens = torch.randn(2, 4, requires_grad=True)
        native = _mock_native()
        with patch.object(token_switch, "_import_nccl_ep", return_value=native):
            switch = token_switch.TokenSwitchNCCL(Mock(), 2, 2, 2, 128)
            received, _, _ = token_switch._dispatch_sync_op(
                routing._opaque_handle, tokens, torch.ones(2, 1), 2, "flat"
            )
            updated = switch.update_routing(
                routing, torch.ones(2, 1, dtype=torch.int64)
            )
            with self.assertRaisesRegex(RuntimeError, "routing was updated"):
                received.sum().backward()
            with self.assertRaisesRegex(RuntimeError, "routing was updated"):
                _ = routing.handle
            with self.assertRaisesRegex(RuntimeError, "routing was updated"):
                switch.combine(routing, received.detach(), out=torch.empty(2, 4))
            switch.combine(updated, received.detach(), out=torch.empty(2, 4))
            again = switch.update_routing(routing, torch.zeros(2, 1, dtype=torch.int64))
        self.assertIs(again.handle, handle)
        native._nccl_ep_combine.assert_called_once()
        native._nccl_ep_combine_backward.assert_not_called()

    @parametrize("dynamic", [False, True])
    def test_compile_ordered_effects_out_and_fake_tensor(self, dynamic):
        self.addCleanup(torch._dynamo.reset)
        torch._dynamo.reset()
        for name in (
            "create_routing",
            "update_routing",
            "dispatch",
            "combine",
            "dispatch_backward",
            "combine_backward",
        ):
            self.assertTrue(has_effects(getattr(torch.ops._nccl_ep, name).default))
        for removed in (
            "dispatch_out",
            "combine_out",
            "dispatch_backward_out",
            "combine_backward_out",
        ):
            self.assertFalse(hasattr(torch.ops._nccl_ep, removed))

        native = _mock_native()
        fw_ops, bw_ops = [], []

        def collect(dst):
            def compiler(gm, example_inputs):
                dst.extend(
                    n.args[1]
                    for n in gm.graph.nodes
                    if n.op == "call_function"
                    and n.target is torch.ops.higher_order.with_effects
                )
                return make_boxed_func(gm)

            return compiler

        backend = aot_autograd(fw_compiler=collect(fw_ops), bw_compiler=collect(bw_ops))
        with patch.object(token_switch, "_import_nccl_ep", return_value=native):
            switch = token_switch.TokenSwitchNCCL(Mock(), 2, 8, 8, 128)
            ids = torch.zeros(4, 1, dtype=torch.int64)
            counts = torch.zeros(2, dtype=torch.int32)
            tokens = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
            weights = torch.randn(4, 1, dtype=torch.float32, requires_grad=True)

            def fn(t, w, cur_ids):
                created = switch.create_routing(cur_ids, counts, layout="flat")
                updated = switch.update_routing(created, cur_ids, counts)
                received, scores, _ = switch.dispatch(updated, t, w, 8)
                return switch.combine(updated, received), scores

            combined, scores = torch.compile(
                fn, backend=backend, fullgraph=True, dynamic=dynamic
            )(tokens, weights, ids)
            ((combined.float() * 2.0).sum() + (scores * 3.0).sum()).backward()
            self.assertEqual(combined, tokens.detach(), rtol=0, atol=0)
            self.assertEqual(scores[:4], weights.detach(), rtol=0, atol=0)
            self.assertEqual(tokens.grad, torch.full_like(tokens, 2.0), rtol=0, atol=0)
            self.assertEqual(
                weights.grad, torch.full_like(weights, 3.0), rtol=0, atol=0
            )
            self.assertEqual(
                fw_ops,
                [
                    torch.ops._nccl_ep.create_routing.default,
                    torch.ops._nccl_ep.update_routing.default,
                    torch.ops._nccl_ep.dispatch.default,
                    torch.ops._nccl_ep.combine.default,
                ],
            )
            self.assertEqual(
                bw_ops,
                [
                    torch.ops._nccl_ep.dispatch_backward.default,
                    torch.ops._nccl_ep.combine_backward.default,
                ],
            )

            if not dynamic:
                routing = switch.create_routing(ids, layout="flat")
                out_bufs = switch._alloc_dispatch_outputs(
                    routing, tokens.detach(), weights.detach(), 8, 8, 1
                )
                with self.assertRaisesRegex(
                    torch._dynamo.exc.Unsupported, "NotImplementedError.*out="
                ):
                    torch.compile(
                        lambda t, w: switch.dispatch(routing, t, w, out=out_bufs),
                        backend="aot_eager",
                        fullgraph=True,
                    )(tokens.detach(), weights.detach())
                with patch.object(torch.compiler, "is_compiling", return_value=True):
                    with self.assertRaisesRegex(NotImplementedError, "out="):
                        switch.combine(
                            routing, out_bufs[0], out=torch.empty_like(tokens)
                        )
                with FakeTensorMode():
                    fr = switch.create_routing(
                        torch.zeros(4, 1, dtype=torch.int64),
                        torch.zeros(2, dtype=torch.int32),
                        layout="flat",
                    )
                    f_rec, f_sc, f_ids = switch.dispatch(
                        fr,
                        torch.empty(4, 8, dtype=torch.bfloat16),
                        torch.empty(4, 1, dtype=torch.float32),
                        8,
                    )
                    f_comb = switch.combine(fr, f_rec)
                    self.assertEqual(
                        (f_rec.shape, f_sc.shape, f_ids.shape, f_comb.shape),
                        ((8, 8), (8, 1), (8, 1), (4, 8)),
                    )


if __name__ == "__main__":
    run_tests()
