# Owner(s): ["module: dynamo"]
import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    requires_accelerator,
)


@instantiate_parametrized_tests
class TestStreamsInputMutationGeneric(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_event_record_after_input_mutation_escapes_via_return_set(self):
        # The event is inside a newly-built set returned from the
        # compiled region.  The set is not in id_to_variable, so the
        # event is reachable only through all_stack_values -- and only
        # if the traversal follows HashableTracker dict keys.
        def fn(x):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            return {e}

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    def test_event_record_after_input_mutation_escapes_via_generator_finally(self):
        # The event is created and recorded inside a generator's finally
        # block -- close_local_generators traces the finally bytecode
        # after the first escape scan, so this exercises the second scan
        # at the end of compile_subgraph. Unlike
        # test_event_record_after_input_mutation_non_escaping_generator_finally
        # (same shape but no escape), the finally block here appends the
        # event to a pre-existing list argument, so it does escape and
        # must error.
        def gen(s, holder):
            try:
                yield
            finally:
                e = torch.Event(device="cpu")
                e.record(s)
                holder.append(e)

        def fn(x, holder):
            s = torch.Stream(device="cpu")
            with s:
                x.add_(1)
                g = gen(s, holder)
                next(g)
            return x + 1

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu"), []
            )

    def test_event_record_after_input_mutation_escapes_via_generator_finally_deferred(
        self,
    ):
        # The event is created and recorded in the main function body, so
        # it is pending but not escaping at the first escape scan (before
        # close_local_generators runs). It only escapes afterward, when
        # the generator's finally block appends it to a pre-existing list
        # -- this must be caught by the second scan, not silently dropped
        # by the first.
        def gen(holder, e):
            try:
                yield
            finally:
                holder.append(e)

        def fn(x, holder):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
                g = gen(holder, e)
                next(g)
            return x + 1

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu"), []
            )

    @torch._dynamo.config.patch(reorderable_logging_functions={print})
    def test_event_record_after_input_mutation_escapes_via_debug_locals(self):
        # Verifies the tx.debug_locals root: codegen_suffix always codegens
        # debug_locals as an actual call at subgraph exit, so the event has
        # to be reconstructed there, which the analysis conservatively
        # treats as an escape.  (can_reorder_logs only admits the event
        # wrapped in a StringFormatVariable, so print itself receives a
        # string -- the event is materialized, not handed to user code.)
        def fn(x):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            print("{}".format(e))  # noqa: UP032 (needs .format() to trace as StringFormatVariable)
            return x + 1

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    def test_event_record_after_input_mutation_raises_when_input_stream_waits(self):
        # The event never leaves the region, but s2 waits on it and is
        # therefore ordered after the record point -- and the caller owns s2,
        # so synchronizing it outside observes the same stale input.
        # This errors while tracing rather than through the escape scan: a
        # stream the caller passed in is reachable from outside by
        # construction, so there is nothing to prove about reachability.
        def fn(x, s2):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            e.wait(s2)
            return x + 1

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu"), torch.Stream(device="cpu")
            )

    def test_event_record_after_input_mutation_escapes_via_returned_waiting_stream(
        self,
    ):
        # s2 waits on the event and is then returned, so synchronizing it
        # outside observes the pre-mutation input.  Here s2 is created inside
        # the region and has no source, so only the escape scan can catch it.
        def fn(x):
            s = torch.Stream(device="cpu")
            s2 = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            return s2

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    def test_event_record_after_input_mutation_escapes_via_event_on_waiting_stream(
        self,
    ):
        # Neither the original event nor the waiting stream escapes, but a
        # second event recorded on that stream does.  It is ordered after
        # e.record(), which is still before the epilogue copy updates x, so
        # synchronizing on it outside observes the stale input.
        def fn(x):
            s = torch.Stream(device="cpu")
            s2 = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            e2 = torch.Event(device="cpu")
            e2.record(s2)
            return e2

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    @parametrize("second_mutation", (False, True))
    def test_event_record_after_input_mutation_escapes_via_recording_stream(
        self, second_mutation
    ):
        # Returning the stream the event was recorded on.  Synchronizing that
        # stream from outside is ordered after x is updated only while it is
        # also the last stream to write x, because the epilogue copy is
        # scheduled onto the last writer: without the second mutation it does
        # cover the copy, and with it the copy follows s2 instead, so a sync
        # on s lands after the record but before x is updated.
        #
        # Both must raise.  Which stream ends up owning the copy is decided
        # when the backend schedules the graph, long after this check runs --
        # with an eager backend there is no epilogue copy at all -- so the
        # two cases are indistinguishable here and the first is a deliberate
        # over-approximation.  main rejects both at record time.
        def fn(x):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            if second_mutation:
                s2 = torch.Stream(device="cpu")
                with s2:
                    x.add_(1)
            return s

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    def test_event_record_after_input_mutation_escapes_via_waited_on_stream(self):
        # Ordering is transitive: s2 waits on the event, s3 waits on s2, so s3
        # is ordered after the record point as well.  Only s3 is returned, so
        # synchronizing it outside observes the stale input even though neither
        # the event nor s2 ever leaves the region.
        def fn(x):
            s = torch.Stream(device="cpu")
            s2 = torch.Stream(device="cpu")
            s3 = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            s3.wait_stream(s2)
            return s3

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )


@requires_accelerator
class TestStreamsInputMutation(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_event_record_after_input_mutation_errors(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            return e

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )

    def test_event_record_after_input_mutation_stack_traces(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            return e

        try:
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )
            self.fail("Expected RuntimeError")
        except RuntimeError as e:
            msg = str(e)
            self.assertIn("Input mutation occurred here:", msg)
            self.assertIn("x.add_(1)", msg)
            self.assertIn("Event record occurred here:", msg)
            self.assertIn("e.record()", msg)

    def test_event_record_after_input_mutation_record_event(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            with s:
                x.add_(1)
                e = s.record_event()
            return e

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )

    @parametrize("record_via", ("explicit_event", "no_arg"))
    def test_event_record_after_input_mutation_escapes_via_stream_record_event(
        self, device, record_via
    ):
        # A second event recorded on the waiting stream is ordered after the
        # record point as well, so returning it observes the stale input even
        # though neither the original event nor the waiting stream ever leaves
        # the region.  Parametrized over stream.record_event(event) and the
        # no-argument form that creates the event itself, which are separate
        # implementations.
        # Accelerator-only: the no-argument form calls the real record_event()
        # while tracing, which CPU rejects before the check is ever reached.
        def fn(x):
            s = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            if record_via == "no_arg":
                return s2.record_event()
            e2 = torch.Event(device=device)
            s2.record_event(e2)
            return e2

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )

    def test_event_record_after_input_mutation_through_view(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            v = x.view(-1)
            with s:
                v.add_(1)
                e.record()
            return e

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )

    def test_event_record_after_input_mutation_input_event(self, device):
        def fn(x, e):
            s = torch.Stream(device=device)
            with s:
                x.add_(1)
                e.record()
            return x

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device),
                torch.Event(device=device),
            )

    def test_event_record_after_input_mutation_non_escaping_cross_stream_wait(
        self, device
    ):
        # An in-graph wait is safe because downstream ops read the
        # functionalized buffer rather than x's real storage, so the pending
        # epilogue copy cannot make them stale.  That is only genuinely
        # exercised when the wait is issued from a stream other than the
        # recording one, hence passing s2 explicitly -- a no-argument wait()
        # would resolve to whatever stream happens to be current instead.
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def fn(x):
            s = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            e.wait(s2)
            return x

        # fn returns the mutated input, so comparing results checks the
        # mutation; separate inputs because fn mutates in place.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(expected, actual)

        self.assertEqual(len(backend.graphs), 1)
        nodes = list(backend.graphs[0].graph.nodes)
        record_node = next(
            n for n in nodes if n.target is torch.ops.streams.record_event
        )
        wait_node = next(n for n in nodes if n.target is torch.ops.streams.wait_event)
        # args are (event_index, stream_index); same event, different
        # streams -- this is what makes the wait a genuine cross-stream
        # wait rather than the ambient-stream wait _get_stream_arg would
        # resolve a no-arg wait() to.
        self.assertEqual(record_node.args[0], wait_node.args[0])
        self.assertNotEqual(record_node.args[1], wait_node.args[1])

    @parametrize("propagate_via", ("wait_event", "wait_stream", "record_event"))
    def test_event_record_after_input_mutation_non_escaping_propagated(
        self, device, propagate_via
    ):
        # Each variant adds another object ordered after the record point: a
        # stream waiting on the event, a stream waiting on that stream, an
        # event recorded on it.  None of them leaves the region, so nothing
        # outside can observe the stale input and all three must compile.
        # This is the guard against the propagation over-firing.
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def fn(x):
            s = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            if propagate_via == "wait_stream":
                torch.Stream(device=device).wait_stream(s2)
            elif propagate_via == "record_event":
                s2.record_event(torch.Event(device=device))
            return x

        # fn returns the mutated input, so comparing results checks the
        # mutation; separate inputs because fn mutates in place.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(expected, actual)

        self.assertEqual(len(backend.graphs), 1)
        # Compiling at all is the real assertion; comparing the full sequence
        # is what keeps the three variants distinguishable, since they share
        # the same record/wait prefix.
        stream_ops = [
            node.target
            for node in backend.graphs[0].graph.nodes
            if node.target
            in (
                torch.ops.streams.record_event,
                torch.ops.streams.wait_event,
                torch.ops.streams.wait_stream,
            )
        ]
        expected_ops = [torch.ops.streams.record_event, torch.ops.streams.wait_event]
        if propagate_via == "wait_stream":
            expected_ops.append(torch.ops.streams.wait_stream)
        elif propagate_via == "record_event":
            expected_ops.append(torch.ops.streams.record_event)
        self.assertEqual(stream_ops, expected_ops)

    def test_event_record_after_input_mutation_non_escaping_generator_finally(
        self, device
    ):
        # The event is created and recorded inside a generator's finally
        # block and never escapes -- close_local_generators traces the
        # finally bytecode after the first escape scan, so this exercises
        # the second scan at the end of compile_subgraph.
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def gen(s):
            try:
                yield
            finally:
                e = torch.Event(device=device)
                e.record(s)

        def fn(x):
            s = torch.Stream(device=device)
            with s:
                x.add_(1)
                g = gen(s)
                next(g)
            return x

        # fn returns the mutated input, so comparing results checks the
        # mutation; separate inputs because fn mutates in place.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(expected, actual)

        self.assertEqual(len(backend.graphs), 1)
        nodes = list(backend.graphs[0].graph.nodes)
        self.assertTrue(
            any(node.target is torch.ops.streams.record_event for node in nodes),
            "record_event op not found in graph",
        )

    @parametrize("container", ("set", "dict"))
    def test_event_record_after_input_mutation_non_escaping_removed_from_container(
        self, device, container
    ):
        # The event goes into a container and is taken back out again. Only the
        # current contents get reconstructed, so nothing outside can reach it;
        # the container's construction-time snapshot must not count as an
        # escape.
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            if container == "set":
                holder = {e}
                holder.remove(e)
            else:
                holder = {"a": e}
                holder.pop("a")
            return holder

        # Separate inputs because fn mutates its argument.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        out = torch.compile(fn, backend="eager", fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(len(out), 0)
        self.assertEqual(out, expected)
        self.assertEqual(x_eager, x_compiled)

    def test_event_record_after_input_mutation_non_escaping_generator_local_holder(
        self, device
    ):
        # The finally block records an event on a stream, then stores it on an
        # object it also creates and drops. That object outlives pruning only
        # so the generator can be closed, so it must not be treated as a
        # surviving escape root.
        class Holder:
            pass

        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def gen(s):
            try:
                yield
            finally:
                e = torch.Event(device=device)
                e.record(s)
                h = Holder()
                h.evt = e

        def fn(x):
            s = torch.Stream(device=device)
            with s:
                x.add_(1)
                g = gen(s)
                next(g)
            return x

        # fn returns the mutated input, so comparing results checks the
        # mutation; separate inputs because fn mutates in place.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(expected, actual)

        self.assertEqual(len(backend.graphs), 1)
        nodes = list(backend.graphs[0].graph.nodes)
        self.assertTrue(
            any(node.target is torch.ops.streams.record_event for node in nodes),
            "record_event op not found in graph",
        )

    def test_event_record_before_input_mutation_no_error(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                e.record()
                x.add_(1)
            return e

        torch.compile(fn, backend="eager", fullgraph=True)(
            torch.ones(2, 2, device=device)
        )

    def test_event_record_on_different_stream_no_error(self, device):
        def fn(x):
            s0 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s0:
                x.add_(1)
            with s1:
                e.record()
            return e

        torch.compile(fn, backend="eager", fullgraph=True)(
            torch.ones(2, 2, device=device)
        )


instantiate_device_type_tests(
    TestStreamsInputMutation, globals(), allow_xpu=True, except_for=("cpu",)
)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
