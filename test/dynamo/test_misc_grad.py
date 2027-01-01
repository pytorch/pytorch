# Owner(s): ["module: dynamo"]
import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.testing import same
from torch.testing._internal.common_utils import HardwareClassification


class GradTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_grad(self):
        cnts = torch._dynamo.testing.CompileCounter()

        def fn(a, b):
            out = a * b
            out.sum().backward()
            real_out = torch.sigmoid(a.grad + b)
            return real_out

        inps = [torch.randn(4, requires_grad=True) for _ in range(2)]
        for inp in inps:
            inp.grad = None
        ref = fn(*inps)

        for inp in inps:
            inp.grad = None
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(*inps)

        self.assertTrue(same(ref, res))

    @torch._dynamo.config.patch(graph_break_on_nn_param_ctor=False)
    def test_param_grad_in_forward(self):
        cnts = torch._dynamo.testing.CompileCounter()

        def fn(x):
            w = torch.nn.Parameter(torch.ones(4, 4))
            saw_none = w.grad is None
            if saw_none:
                w.grad = torch.zeros_like(w)
            return saw_none, w.grad + x

        x = torch.randn(4, 4)
        ref = fn(x)

        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x)

        self.assertTrue(res[0])
        self.assertEqual(ref[1], res[1])
        self.assertEqual(cnts.frame_count, 1)

    @torch._dynamo.config.patch(
        graph_break_on_nn_param_ctor=False, trace_autograd_ops=True
    )
    def test_param_autograd_grad_in_forward(self):
        def fn(x):
            w = torch.nn.Parameter(torch.ones(4, 4))
            y = (x @ w).sum()
            (grad,) = torch.autograd.grad(y, w)
            return grad is not None, w.grad is None, grad

        x = torch.randn(4, 4)
        ref = fn(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
        res = opt_fn(x)

        self.assertTrue(res[0])
        self.assertTrue(res[1])
        self.assertEqual(ref[2], res[2])

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_tensor_dot_grad_no_graph_break(self):
        def fn(a, b):
            y = 3 * a**3 - b**2
            y.backward(gradient=torch.tensor([1.0, 1.0]))
            b.grad.zero_()
            return a.grad, b.grad

        a = torch.tensor([2.0, 3.0], requires_grad=True)
        b = torch.tensor([6.0, 4.0], requires_grad=True)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        _, b_grad = opt_fn(a, b)
        self.assertTrue(same(b_grad, torch.tensor([0.0, 0.0])))
        self.assertEqual(cnts.frame_count, 1)

    def test_grad_none(self):
        def fn(x, y):
            x.grad = torch.abs(y)
            x.grad.add_(y)
            return torch.abs(y)

        y = torch.arange(4).reshape(2, 2).to(torch.float)
        x = torch.randn(2, 2)
        x.grad = None

        z = fn(x, y)
        ref_y = torch.clone(z).detach()
        ref_x_grad = torch.clone(x.grad).detach()

        y = torch.arange(4).reshape(2, 2).to(torch.float)
        x = torch.randn(2, 2)
        x.grad = None

        opt_fn = torch.compile(fn, backend="eager")
        z = opt_fn(x, y)
        self.assertEqual(z, ref_y)
        self.assertEqual(x.grad, ref_x_grad)

    def test_grad_non_none(self):
        def fn(x, y):
            x.grad.add_(y)
            return torch.abs(y)

        y = torch.ones(2, 2)
        x = torch.randn(2, 2)
        x.grad = torch.arange(4).reshape(2, 2).to(torch.float)

        z = fn(x, y)
        ref_y = torch.clone(z).detach()
        ref_x_grad = torch.clone(x.grad).detach()

        y = torch.ones(2, 2)
        x = torch.randn(2, 2)
        x.grad = torch.arange(4).reshape(2, 2).to(torch.float)

        cnt = torch._dynamo.testing.CompileCounterWithBackend("eager")
        opt_fn = torch.compile(fn, backend=cnt)
        z = opt_fn(x, y)

        # Ensure that the generated graph returns only one output. We want the
        # add_ on the grad to be part of the graph itself, so that inductor can
        # theoretically move the add_ and resulting copy_ nodes at the right
        # place to free memory.
        self.assertEqual(len(list(cnt.graphs[0].graph.nodes)[-1].all_input_nodes), 1)
        self.assertEqual(z, ref_y)
        self.assertEqual(x.grad, ref_x_grad)

    def test_requires_grad_changes_dynamo_graph(self):
        # requires_grad_() on a graph input graph-breaks, so no fullgraph
        def fn(x):
            x.requires_grad_()
            if x.requires_grad:
                return x * 2
            return x + 1

        x = torch.randn(3, 3)
        opt_fn = torch.compile(fn, backend="eager")
        result = opt_fn(x)
        self.assertEqual(result, x * 2)

    def test_requires_grad_backward_outside_compile(self):
        # requires_grad_() on a graph input graph-breaks, but eager fallback
        # produces correct results.
        def fn(x):
            x.requires_grad_()
            return (x * 2).sum()

        x_ref = torch.randn(3, 3)
        x_test = x_ref.clone()

        fn(x_ref).backward()
        torch.compile(fn, backend="eager")(x_test).backward()

        self.assertEqual(x_ref.grad, x_test.grad)

    def test_detach_inplace_on_intermediate_updates_metadata(self):
        def fn(x):
            y = x * 2
            y.detach_()
            return y + 1, y.requires_grad, y.grad_fn is None

        x = torch.randn(3, 3, requires_grad=True)
        ref = fn(x.clone())
        result = torch.compile(fn, backend="eager", fullgraph=True)(x.clone())

        self.assertEqual(ref, result)
        self.assertFalse(result[1])
        self.assertTrue(result[2])

    def test_requires_grad_on_intermediate(self):
        def fn(x):
            y = x * 2
            y.requires_grad_()
            return y

        x = torch.randn(3, 3)

        # fullgraph=True should error with actionable message
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            r"requires_grad_\(\)(.|\n)*\.detach\(\)",
        ):
            torch.compile(fn, fullgraph=True)(x)  # noqa: UNSPECIFIED_BACKEND

        # Without fullgraph, falls back to eager and is correct
        result = torch.compile(fn, backend="eager")(x)
        self.assertTrue(result.requires_grad)
        self.assertEqual(fn(x), result)

    def test_requires_grad_on_intermediate_derived_returned(self):
        def fn(x):
            y = x * 2
            y.requires_grad_()
            return y * 3

        x = torch.randn(3, 3)

        # Derived tensor also loses requires_grad — should error with message
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            r"requires_grad_\(\)(.|\n)*\.detach\(\)",
        ):
            torch.compile(fn, fullgraph=True)(x)  # noqa: UNSPECIFIED_BACKEND

        # Without fullgraph, falls back to eager and is correct
        result = torch.compile(fn, backend="eager")(x)
        ref = fn(x)
        self.assertTrue(result.requires_grad)
        self.assertEqual(ref, result)

    def test_requires_grad_on_intermediate_partial_graph(self):
        # When requires_grad_() on a source-less intermediate leaks as output,
        # Dynamo should restart and graph break at requires_grad_(), capturing
        # ops before it in a compiled graph (partial acceleration).
        def fn(x):
            a = x.sin()
            b = a.cos()
            b.requires_grad_()
            return b

        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        x = torch.randn(3, 3)
        result = torch.compile(fn, backend=backend)(x)
        self.assertEqual(result, fn(x))
        self.assertTrue(result.requires_grad)
        # The graph should capture the ops before requires_grad_()
        self.assertEqual(len(backend.graphs), 1)
        # Dynamic shapes adds shape guards to the graph, skip the exact check
        if torch._dynamo.config.assume_static_by_default:
            self.assertExpectedInline(
                backend.graphs[0].code.strip(),
                """\
def forward(self, L_x_ : torch.Tensor):
    l_x_ = L_x_
    sin = l_x_.sin();  l_x_ = None
    cos = sin.cos();  sin = None
    return (cos,)""",
            )

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_requires_grad_on_intermediate_not_returned(self):
        def fn(x):
            y = x * 2
            y.requires_grad_()
            loss = (y * 3).sum()
            loss.backward()
            return y.grad

        x = torch.randn(3, 3)

        ref = fn(x.clone())
        result = torch.compile(fn, fullgraph=True, backend="eager")(x.clone())
        self.assertEqual(ref, result)

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_requires_grad_intermediate_backward_grad_used_in_compute(self):
        # Use the grad result in further computation within compile
        def fn(x):
            y = x * 2
            y.requires_grad_()
            loss = (y**2).sum()
            loss.backward()
            return y.grad * 2 + 1

        x = torch.randn(3, 3)

        ref = fn(x.clone())
        result = torch.compile(fn, fullgraph=True, backend="eager")(x.clone())
        self.assertEqual(ref, result)

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_requires_grad_intermediate_chunked_loss_backward(self):
        # Mirrors the TxtUnembedding pattern: forward compute, detach, make
        # new leaf, chunked loss with per-chunk backward, then propagate
        # accumulated grad back to the original input via h.backward().
        def fn(x, targets):
            # Forward computation before detach (e.g. transformer layers)
            h = x * 2 + 1
            x_detached = h.detach().requires_grad_()
            chunksz = x_detached.shape[0] // 2
            total_loss = torch.tensor(0.0)
            for start in range(0, x_detached.shape[0], chunksz):
                chunk = x_detached[start : start + chunksz]
                chunk_targets = targets[start : start + chunksz]
                logits = chunk @ torch.eye(chunk.shape[-1])
                loss = torch.nn.functional.cross_entropy(logits, chunk_targets)
                loss.backward()
                total_loss = total_loss + loss.detach()
            # Propagate chunked grad back through the forward computation
            h.backward(x_detached.grad)
            return x.grad, total_loss

        x_ref = torch.randn(4, 8, requires_grad=True)
        targets = torch.randint(0, 8, (4,))

        x_test = x_ref.clone().detach().requires_grad_(True)
        ref_grad, ref_loss = fn(x_ref, targets)
        compiled_grad, compiled_loss = torch.compile(
            fn, fullgraph=True, backend="eager"
        )(x_test, targets)
        self.assertEqual(ref_grad, compiled_grad)
        self.assertEqual(ref_loss, compiled_loss)
        # Verify grad propagated to the input
        self.assertEqual(x_ref.grad, x_test.grad)

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_requires_grad_intermediate_backward_and_return_detached(self):
        # Returning a detached version of the tainted tensor is safe — detach()
        # strips requires_grad so AOTAutograd functionalization can't lose anything.
        def fn(x):
            y = x * 2
            y.requires_grad_()
            out = y * 3
            loss = out.sum()
            loss.backward()
            return y.grad, out.detach()

        x = torch.randn(3, 3)

        ref_grad, ref_out = fn(x.clone())
        compiled_grad, compiled_out = torch.compile(
            fn, fullgraph=True, backend="eager"
        )(x.clone())
        self.assertEqual(ref_grad, compiled_grad)
        self.assertEqual(ref_out, compiled_out)
        self.assertFalse(compiled_out.requires_grad)

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_requires_grad_intermediate_metadata_checks(self):
        # After requires_grad_() on an intermediate, requires_grad and is_leaf
        # should report correctly and be usable in control flow.
        def fn(x):
            y = x * 2
            y.requires_grad_()
            if y.requires_grad and y.is_leaf:
                loss = (y * 3).sum()
                loss.backward()
                return y.grad
            return y

        x = torch.randn(3, 3)
        ref = fn(x.clone())
        result = torch.compile(fn, fullgraph=True, backend="eager")(x.clone())
        self.assertEqual(ref, result)

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_requires_grad_intermediate_side_effect_global(self):
        # requires_grad_() on intermediate, then store grad in a global
        saved = {}

        def fn(x):
            y = x * 2
            y.requires_grad_()
            loss = (y**2).sum()
            loss.backward()
            saved["grad"] = y.grad
            return y.grad.clone()

        x = torch.randn(3, 3)
        ref = fn(x.clone())
        saved_ref = saved["grad"].clone()
        saved.clear()

        result = torch.compile(fn, fullgraph=True, backend="eager")(x.clone())
        self.assertEqual(ref, result)
        self.assertEqual(saved_ref, saved["grad"])


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
