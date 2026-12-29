# Owner(s): ["module: inductor"]

import torch
from torch._inductor.lowering import lowerings
from torch._inductor.utils import fresh_cache
from torch.compiler import register_lowering
from torch.compiler._lowering import dispatch, events, graph_keys
from torch.testing._internal.common_utils import HardwareClassification, run_tests, TestCase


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
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.register("Z", accept)
        with fresh_cache():
            self.check_compile(["B", "A", "Z"])
            z.remove()
            self.check_compile(["B", "A"])
            a.remove()
            b.remove()
            self.assertFalse(graph_keys(gm))
            self.check_compile([])

    def test_decline_is_not_an_exception(self):
        def fail(ctx, call):
            raise NotImplementedError("not a decline")

        handle = self.register("bad", lambda ctx, call: None)
        with self.assertRaisesRegex(TypeError, "must return IR"):
            dispatch(self.op, (), {})
        handle.remove()
        self.register("error", fail)
        with self.assertRaisesRegex(NotImplementedError, "not a decline"):
            dispatch(self.op, (), {})


if __name__ == "__main__":
    run_tests()
