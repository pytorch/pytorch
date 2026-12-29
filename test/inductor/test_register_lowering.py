# Owner(s): ["module: inductor"]

from unittest.mock import patch

import torch
from torch._inductor.lowering import lowerings, user_lowerings
from torch._inductor.utils import fresh_cache
from torch._inductor.virtualized import V
from torch.compiler import register_lowering
from torch.compiler._lowering import events, graph_keys, LoweringDispatcher
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestLoweringOverrides(TestCase):
    hw_classification = HardwareClassification.CPU
    op = torch.ops.aten.neg.default

    def register(self, name, fn, priority=0):
        handle = register_lowering(
            self.op, fn, name=name, priority=priority, cache_key=lambda device: "v1"
        )
        self.addCleanup(handle.remove)
        return handle

    def check_compile(self, expected):
        torch._dynamo.reset()
        events.clear()
        x = torch.tensor([1.0, 0.0, -3.0])
        got = torch.compile(lambda t: -t, fullgraph=True)(x)
        self.assertEqual(got, -x)
        self.assertEqual([p for op, p, _, _ in events if op == str(self.op)], expected)

    def test_order_and_fallback(self):
        def decline(ctx, call):
            ctx.note("not my shape")
            return NotImplemented

        def accept(ctx, call):
            return lowerings[torch.ops.aten.mul.Tensor](call.args[0], -1.0)

        gm = torch.fx.symbolic_trace(lambda x: torch.ops.aten.neg.default(x))
        unrelated = torch.fx.symbolic_trace(lambda x: torch.ops.aten.sin.default(x))
        self.addCleanup(torch._dynamo.reset)
        self.addCleanup(events.clear)
        self.assertFalse(graph_keys(gm))
        z = self.register("Z", accept)
        a = self.register("A", decline)
        b = self.register("B", decline, 10)
        self.assertTrue(graph_keys(gm))
        self.assertFalse(graph_keys(unrelated))
        slot = user_lowerings[self.op]
        self.assertIsInstance(slot, LoweringDispatcher)
        self.assertEqual([p.name for p in slot.entries], ["B", "A", "Z"])
        self.assertIsNone(slot.previous)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.register("Z", accept)
        with fresh_cache():
            self.check_compile(["B", "A", "Z"])
            z.remove()
            self.check_compile(["B", "A"])
            a.remove()
            b.remove()
            self.assertFalse(graph_keys(gm))
            self.assertNotIn(self.op, user_lowerings)
            self.check_compile([])

    def test_preserve_existing_user_lowering(self):
        calls = []

        def previous(x):
            calls.append("legacy")
            return lowerings[self.op](x)

        def newer(ctx, call):
            calls.append("provider")
            return NotImplemented

        self.addCleanup(torch._dynamo.reset)
        self.addCleanup(events.clear)
        with patch.dict(user_lowerings, {self.op: previous}), fresh_cache():
            handle = self.register("A", newer)
            self.assertIsInstance(user_lowerings[self.op], LoweringDispatcher)
            self.check_compile(["A"])
            self.assertEqual(calls, ["provider", "legacy"])
            handle.remove()
            self.assertIs(user_lowerings[self.op], previous)
            self.check_compile([])
            self.assertEqual(calls, ["provider", "legacy", "legacy"])

    def test_recursion_guard_and_success_skip_legacy(self):
        def previous(x):
            self.fail("a successful provider should bypass the previous lowering")

        def reenter(ctx, call):
            return V.graph.call_function(ctx.op, call.args, dict(call.kwargs))

        self.addCleanup(torch._dynamo.reset)
        self.addCleanup(events.clear)
        with patch.dict(user_lowerings, {self.op: previous}), fresh_cache():
            self.register("Reenter", reenter)
            self.check_compile(["Reenter"])

    def test_legacy_none_falls_back_to_native(self):
        calls = []

        def previous(x):
            calls.append("legacy")
            return None

        self.addCleanup(torch._dynamo.reset)
        self.addCleanup(events.clear)
        with patch.dict(user_lowerings, {self.op: previous}), fresh_cache():
            self.register("A", lambda ctx, call: NotImplemented)
            self.check_compile(["A"])
            self.assertEqual(calls, ["legacy"])

    def test_removal_does_not_clobber_newer_writes(self):
        gm = torch.fx.symbolic_trace(lambda x: torch.ops.aten.neg.default(x))

        def replacement(x):
            return None

        with patch.dict(user_lowerings):
            old = self.register("A", lambda ctx, call: NotImplemented)
            user_lowerings[self.op] = replacement
            self.assertFalse(graph_keys(gm))
            old.remove()
            self.assertIs(user_lowerings[self.op], replacement)
            new = self.register("A", lambda ctx, call: NotImplemented)
            old.remove()
            self.assertTrue(graph_keys(gm))
            new.remove()
            self.assertIs(user_lowerings[self.op], replacement)

    def test_forward_only_registration_keeps_named_backward_strict(self):
        from types import SimpleNamespace

        from torch._inductor import flex_view

        fwd = torch.ops.higher_order.flex_attention
        bwd = torch.ops.higher_order.flex_attention_backward

        def previous(*args, **kwargs):
            return "legacy"

        with patch.dict(user_lowerings, {bwd: previous}):
            handle = register_lowering(
                fwd,
                lambda ctx, call: NotImplemented,
                name="FWD",
                cache_key=lambda d: "v1",
            )
            self.assertIsInstance(user_lowerings[fwd], LoweringDispatcher)
            call = SimpleNamespace(backend="FWD", options={})
            with patch.object(flex_view, "build_flex_call", return_value=call):
                with self.assertRaisesRegex(RuntimeError, "no registered lowering"):
                    user_lowerings[bwd]()
                call.backend = "AUTO"
                self.assertEqual(user_lowerings[bwd](), "legacy")
            handle.remove()
            self.assertNotIn(fwd, user_lowerings)
            self.assertIs(user_lowerings[bwd], previous)

    def test_name_validation_traces_and_tracks_the_live_slot(self):
        from torch.nn.attention.flex_attention import flex_attention

        self.addCleanup(torch._dynamo.reset)
        op = torch.ops.higher_order.flex_attention
        options = {"BACKEND": "NAMED"}
        q = torch.randn(1, 1, 16, 16)
        with patch.dict(user_lowerings), torch.no_grad():
            handle = register_lowering(
                op,
                lambda ctx, call: NotImplemented,
                name="NAMED",
                cache_key=lambda d: "v1",
            )
            # Only test the frontend here. Dynamo must trace through name
            # validation without calling a skipped function from torch.compiler.
            compiled = torch.compile(flex_attention, fullgraph=True, backend="eager")
            result = compiled(q, q, q, kernel_options=options)
            self.assertEqual(result.shape, q.shape)
            user_lowerings[op] = lambda *args, **kwargs: None
            with self.assertRaisesRegex(ValueError, "Invalid BACKEND"):
                flex_attention(q, q, q, kernel_options=options)
            handle.remove()
            self.assertNotIn(torch.ops.higher_order.flex_attention_backward, user_lowerings)

    def test_decline_is_not_an_exception(self):
        def fail(ctx, call):
            raise NotImplementedError("not a decline")

        handle = self.register("bad", lambda ctx, call: None)
        with self.assertRaisesRegex(TypeError, "must return IR"):
            user_lowerings[self.op]()
        handle.remove()
        self.register("error", fail)
        with self.assertRaisesRegex(NotImplementedError, "not a decline"):
            user_lowerings[self.op]()


if __name__ == "__main__":
    run_tests()
