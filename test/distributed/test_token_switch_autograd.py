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


@instantiate_parametrized_tests
class TestTokenSwitchAutograd(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _routing(self):
        return token_switch.Routing(None, torch.zeros(2, 1, dtype=torch.int64))

    def _nccl_routing(self, handle=None):
        return token_switch._NCCLRouting(handle, torch.zeros(2, 1, dtype=torch.int64))

    @parametrize("received_weights", [False, True])
    def test_base_token_only_backward(self, received_weights):
        routing = self._routing()
        tokens = torch.randn(2, 4, requires_grad=True)
        weights = torch.ones(2, 1, dtype=torch.bfloat16)
        switch = Mock(spec=token_switch.TokenSwitch)
        switch._alloc_dispatch_outputs.return_value = (
            torch.zeros_like(tokens),
            torch.zeros_like(weights) if received_weights else None,
            None,
        )

        def dispatch(routing, tokens, weights, output, scores, ids):
            output.copy_(tokens)
            if scores is not None:
                scores.copy_(weights)

        def combine(routing, expert_tokens, output):
            output.copy_(expert_tokens)

        switch._dispatch.side_effect = dispatch
        switch._combine.side_effect = combine
        received, _, _ = token_switch._DispatchAutograd.apply(
            switch, routing, tokens, weights, 2
        )
        received.square().sum().backward()
        self.assertEqual(tokens.grad, 2 * tokens.detach())
        switch._combine.assert_called_once()
        switch._dispatch_backward.assert_not_called()
        self.assertIsNone(weights.grad)

    def test_functional_token_only_backward(self):
        routing = self._nccl_routing()
        tokens = torch.randn(2, 4, requires_grad=True)
        weights = torch.ones(2, 1, dtype=torch.bfloat16)
        native = Mock()

        def dispatch(handle, tokens, weights, output, scores, ids):
            output.copy_(tokens)
            scores.copy_(weights)
            ids.zero_()

        def combine(handle, expert_tokens, output):
            output.copy_(expert_tokens)

        native._nccl_ep_dispatch.side_effect = dispatch
        native._nccl_ep_combine.side_effect = combine
        with patch.object(token_switch, "_import_nccl_ep", return_value=native):
            received, _, _ = token_switch._dispatch_sync_op(
                routing._opaque_handle, tokens, weights, 2, "flat"
            )
            received.square().sum().backward()
        self.assertEqual(tokens.grad, 2 * tokens.detach())
        native._nccl_ep_combine.assert_called_once()
        native._nccl_ep_combine_backward.assert_not_called()
        self.assertIsNone(weights.grad)

    @parametrize("functional_path", [False, True])
    def test_combine_backward_preserves_padded_rows(self, functional_path):
        routing = self._nccl_routing() if functional_path else self._routing()
        experts = torch.randn(5, 4, requires_grad=True)
        native = Mock()

        def combine(handle, expert_tokens, output):
            output.copy_(expert_tokens[:2])

        def dispatch_backward(handle, grad_tokens, output):
            output[:2].copy_(grad_tokens)

        native._nccl_ep_combine.side_effect = combine
        native._nccl_ep_dispatch_backward.side_effect = dispatch_backward
        with patch.object(token_switch, "_import_nccl_ep", return_value=native):
            if functional_path:
                combined = token_switch._combine_sync_op(
                    routing._opaque_handle, experts, 2, 2
                )
            else:
                switch = Mock(spec=token_switch.TokenSwitch)
                switch.max_recv_tokens_per_rank = 2
                switch._combine.side_effect = lambda routing, expert_tokens, output: (
                    output.copy_(expert_tokens[:2])
                )
                switch._combine_backward.side_effect = (
                    lambda routing, grad_tokens, output: output[:2].copy_(grad_tokens)
                )
                combined = token_switch._CombineAutograd.apply(switch, routing, experts)
            combined.sum().backward()
        expected = torch.zeros_like(experts)
        expected[:2] = 1
        self.assertEqual(experts.grad, expected)
        if functional_path:
            self.assertEqual(
                native._nccl_ep_dispatch_backward.call_args.args[2].shape,
                experts.shape,
            )
        else:
            self.assertEqual(
                switch._combine_backward.call_args.args[2].shape, experts.shape
            )

    @parametrize("received_weights", [False, True])
    def test_base_requested_router_gradients(self, received_weights):
        routing = self._routing()
        tokens = torch.randn(2, 4, requires_grad=True)
        weights = torch.randn(2, 1, requires_grad=True)
        switch = Mock(spec=token_switch.TokenSwitch)
        switch._alloc_dispatch_outputs.return_value = (
            torch.zeros_like(tokens),
            torch.zeros_like(weights) if received_weights else None,
            None,
        )

        def dispatch(routing, tokens, weights, output, scores, ids):
            output.copy_(tokens)
            if scores is not None:
                scores.copy_(weights)

        def backward(routing, grad_tokens, grad_scores, out_tokens, out_scores):
            out_tokens.copy_(grad_tokens)
            out_scores.copy_(grad_scores)

        def combine(routing, expert_tokens, output):
            output.copy_(expert_tokens)

        switch._dispatch.side_effect = dispatch
        switch._dispatch_backward.side_effect = backward
        switch._combine.side_effect = combine
        received, scores, _ = token_switch._DispatchAutograd.apply(
            switch, routing, tokens, weights, 2
        )
        if not received_weights:
            received.square().sum().backward()
            self.assertEqual(tokens.grad, 2 * tokens.detach())
            self.assertIsNone(weights.grad)
            switch._dispatch_backward.assert_not_called()
            switch._combine.assert_called_once()
        else:
            (received.square().sum() + scores.square().sum()).backward()
            self.assertEqual(tokens.grad, 2 * tokens.detach())
            self.assertEqual(weights.grad, 2 * weights.detach())
            switch._dispatch_backward.assert_called_once()
            switch._combine.assert_not_called()

    def test_backward_after_routing_update_raises(self):
        handle = Mock()
        routing = self._nccl_routing(handle)
        tokens = torch.randn(2, 4, requires_grad=True)
        weights = torch.ones(2, 1)
        native = Mock()

        def dispatch(handle, tokens, weights, output, scores, ids):
            output.copy_(tokens)

        native._nccl_ep_dispatch.side_effect = dispatch
        with patch.object(token_switch, "_import_nccl_ep", return_value=native):
            switch = token_switch.TokenSwitchNCCL(Mock(), 2, 2, 2, 128)
            received, _, _ = token_switch._dispatch_sync_op(
                routing._opaque_handle, tokens, weights, 2, "flat"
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

    def test_functional_ops_have_ordered_effects_and_out_raises_under_compile(self):
        self.addCleanup(torch._dynamo.reset)
        for name in (
            "create_routing",
            "update_routing",
            "dispatch",
            "combine",
            "dispatch_backward",
            "combine_backward",
        ):
            op = getattr(torch.ops._nccl_ep, name).default
            self.assertTrue(has_effects(op), f"expected ordered effects on {name}")
        for removed in (
            "dispatch_out",
            "combine_out",
            "dispatch_backward_out",
            "combine_backward_out",
        ):
            self.assertFalse(hasattr(torch.ops._nccl_ep, removed))

        native = Mock()
        with patch.object(token_switch, "_import_nccl_ep", return_value=native):
            switch = token_switch.TokenSwitchNCCL(Mock(), 2, 4, 4, 128)
            routing = switch.create_routing(
                torch.zeros(2, 1, dtype=torch.int64), layout="flat"
            )
            tokens = torch.ones(2, 4, dtype=torch.bfloat16)
            weights = torch.ones(2, 1, dtype=torch.float32)
            out_bufs = switch._alloc_dispatch_outputs(routing, tokens, weights, 4, 4, 1)

            @torch.compile(backend="aot_eager", fullgraph=True)
            def compiled_dispatch_out(t, w):
                return switch.dispatch(routing, t, w, out=out_bufs)

            @torch.compile(backend="aot_eager", fullgraph=True)
            def compiled_combine_out(t, out):
                return switch.combine(routing, t, out=out)

            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "NotImplementedError.*out="
            ) as cm:
                compiled_dispatch_out(tokens, weights)
            self.assertIsInstance(
                cm.exception.__cause__, torch._dynamo.exc.ObservedNotImplementedError
            )
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "NotImplementedError.*out="
            ) as cm:
                compiled_combine_out(out_bufs[0], torch.empty_like(tokens))
            self.assertIsInstance(
                cm.exception.__cause__, torch._dynamo.exc.ObservedNotImplementedError
            )
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                with self.assertRaisesRegex(NotImplementedError, "out="):
                    switch.dispatch(routing, tokens, weights, out=out_bufs)
                with self.assertRaisesRegex(NotImplementedError, "out="):
                    switch.combine(routing, out_bufs[0], out=torch.empty_like(tokens))

    @parametrize("dynamic", [False, True])
    def test_aot_eager_fullgraph_compile_and_with_effects_order(self, dynamic):
        self.addCleanup(torch._dynamo.reset)
        torch._dynamo.reset()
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
            out_weights[:n].copy_(weights)
            if out_ids is not None:
                out_ids[:n].zero_()

        def combine(handle, expert_tokens, out_tokens):
            n = out_tokens.shape[0]
            out_tokens.copy_(expert_tokens[:n])

        def dispatch_backward(handle, grad_tokens, out_grads):
            n = grad_tokens.shape[0]
            out_grads[:n].copy_(grad_tokens)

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

        fw_effect_ops = []
        bw_effect_ops = []

        def extract_effect_ops(gm):
            ops = []
            for node in gm.graph.nodes:
                if (
                    node.op == "call_function"
                    and node.target is torch.ops.higher_order.with_effects
                ):
                    ops.append(node.args[1])
            return ops

        def fw_compiler(gm, example_inputs):
            fw_effect_ops.extend(extract_effect_ops(gm))
            return make_boxed_func(gm)

        def bw_compiler(gm, example_inputs):
            bw_effect_ops.extend(extract_effect_ops(gm))
            return make_boxed_func(gm)

        backend = aot_autograd(fw_compiler=fw_compiler, bw_compiler=bw_compiler)

        with patch.object(token_switch, "_import_nccl_ep", return_value=native):
            switch = token_switch.TokenSwitchNCCL(Mock(), 2, 8, 8, 128)
            ids = torch.zeros(4, 1, dtype=torch.int64)
            counts = torch.zeros(2, dtype=torch.int32)

            def fn(tokens, weights, cur_ids):
                created = switch.create_routing(cur_ids, counts, layout="flat")
                updated = switch.update_routing(created, cur_ids, counts)
                received, scores, _ = switch.dispatch(updated, tokens, weights, 8)
                combined = switch.combine(updated, received)
                return combined, scores

            compiled = torch.compile(
                fn, backend=backend, fullgraph=True, dynamic=dynamic
            )
            tokens = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
            weights = torch.randn(4, 1, dtype=torch.float32, requires_grad=True)
            combined, scores = compiled(tokens, weights, ids)
            loss = (combined.float() * 2.0).sum() + (scores * 3.0).sum()
            loss.backward()

            self.assertEqual(combined, tokens.detach(), rtol=0, atol=0)
            self.assertEqual(scores[:4], weights.detach(), rtol=0, atol=0)
            self.assertEqual(
                tokens.grad,
                torch.full_like(tokens, 2.0),
                rtol=0,
                atol=0,
            )
            self.assertEqual(
                weights.grad,
                torch.full_like(weights, 3.0),
                rtol=0,
                atol=0,
            )
            self.assertEqual(
                fw_effect_ops,
                [
                    torch.ops._nccl_ep.create_routing.default,
                    torch.ops._nccl_ep.update_routing.default,
                    torch.ops._nccl_ep.dispatch.default,
                    torch.ops._nccl_ep.combine.default,
                ],
            )
            self.assertEqual(
                bw_effect_ops,
                [
                    torch.ops._nccl_ep.dispatch_backward.default,
                    torch.ops._nccl_ep.combine_backward.default,
                ],
            )

            # Verify FakeTensorMode execution directly for create_routing + functional ops.
            with FakeTensorMode():
                fake_ids = torch.zeros(4, 1, dtype=torch.int64)
                fake_counts = torch.zeros(2, dtype=torch.int32)
                fake_tok = torch.empty(4, 8, dtype=torch.bfloat16)
                fake_wt = torch.empty(4, 1, dtype=torch.float32)
                fake_routing = switch.create_routing(
                    fake_ids, fake_counts, layout="flat"
                )
                fake_recv, fake_sc, fake_out_ids = switch.dispatch(
                    fake_routing, fake_tok, fake_wt, 8
                )
                fake_comb = switch.combine(fake_routing, fake_recv)
                self.assertEqual(fake_recv.shape, (8, 8))
                self.assertEqual(fake_sc.shape, (8, 1))
                self.assertEqual(fake_out_ids.shape, (8, 1))
                self.assertEqual(fake_comb.shape, (4, 8))


if __name__ == "__main__":
    run_tests()
