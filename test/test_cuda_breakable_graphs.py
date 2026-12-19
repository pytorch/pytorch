# Owner(s): ["module: cuda graphs"]

import contextlib
import contextvars
import functools
import gc
import os
import subprocess
import sys
import textwrap
import threading
import unittest
import warnings
import weakref
from unittest.mock import MagicMock, Mock, patch

import torch
from torch.cuda import (
    _graph_annotations,
    breakable_graph,
    breakable_graphs,
    BreakableCUDAGraph,
    force_no_graph,
    no_graph,
)
from torch.cuda.breakable_graphs import _is_in_breakable_graph
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfRocm,
    TEST_CUDA_GRAPH,
    TestCase,
)
from torch.testing._internal.logging_utils import log_api, log_settings
from torch.testing._internal.two_tensor import TwoTensor
from torch.utils._python_dispatch import TorchDispatchMode


class TestBreakableGraphAPI(TestCase):
    # Tests a torch.cuda API, though without needing a GPU.
    hw_classification = HardwareClassification.CUDA

    def test_exports(self):
        for name in breakable_graphs.__all__:
            self.assertIn(name, torch.cuda.__all__)
            self.assertIs(getattr(torch.cuda, name), getattr(breakable_graphs, name))

    def test_no_graph_outside_capture(self):
        @no_graph
        def double(x):
            x.mul_(2)

        x = torch.ones(2)
        self.assertIsNone(double(x))
        self.assertEqual(x, torch.full_like(x, 2))
        self.assertEqual(double.__name__, "double")
        self.assertFalse(_is_in_breakable_graph())
        force_no_graph()

        @no_graph
        def identity(x):
            return x

        with self.assertRaisesRegex(TypeError, "identity.*must return None"):
            identity(x)

    def test_disabled_decorator(self):
        def fn(x):
            return x

        self.assertIs(no_graph(enabled=False)(fn), fn)

    @parametrize("inherit", [False, True])
    def test_capture_state_is_context_local(self, inherit):
        ctx = breakable_graph(BreakableCUDAGraph())
        token = breakable_graphs._current_breakable_graph_ctx.set(ctx)
        ctx._token = token  # Mark active, as __enter__ does.
        states = []
        try:
            active = _is_in_breakable_graph
            context = contextvars.copy_context() if inherit else contextvars.Context()
            thread = threading.Thread(
                target=context.run, args=(lambda: states.append(active()),)
            )
            thread.start()
            thread.join()
            self.assertTrue(_is_in_breakable_graph())
            self.assertEqual(states, [inherit])
        finally:
            breakable_graphs._current_breakable_graph_ctx.reset(token)

    def test_invalid_on_capture(self):
        with self.assertRaisesRegex(TypeError, "on_capture.*must be callable"):
            no_graph(on_capture=1)

    def test_replay_and_pool_require_capture(self):
        graph = BreakableCUDAGraph()
        with self.assertRaisesRegex(RuntimeError, r"replay\(\) without a preceding"):
            graph.replay()
        with self.assertRaisesRegex(RuntimeError, r"pool\(\) without a preceding"):
            graph.pool()
        with self.assertRaisesRegex(RuntimeError, r"pools\(\) without a preceding"):
            graph.pools()
        graph.reset()

    @parametrize("unjoined", [False, True])
    def test_capture_error_attribution(self, unjoined):
        graph = BreakableCUDAGraph()
        ctx = breakable_graph(graph)
        error = torch.AcceleratorError("unrelated failure")
        error.error_code = 904 if unjoined else 1
        ctx._graph_ctx = Mock()
        ctx._graph_ctx.__exit__ = Mock(side_effect=error)
        ctx._current_graph = Mock()
        with self.assertRaises(torch.AcceleratorError) as cm:
            ctx._end_segment()
        # Re-raised as is, with an explanation only for unjoined streams.
        self.assertIs(cm.exception, error)
        notes = getattr(error, "__notes__", [])
        if unjoined:
            self.assertIn("side stream was not joined", notes[0])
        else:
            self.assertEqual(notes, [])
        self.assertIsNone(ctx._graph_ctx)
        # A segment whose capture failed is not added to the sequence.
        self.assertEqual(graph._segments, [])

    def test_initial_capture_failure(self):
        graph = BreakableCUDAGraph()
        stream = Mock(spec=torch.cuda.Stream, device=torch.device("cuda"))
        ctx = breakable_graph(graph, pool=object(), stream=stream)
        graph_ctx = Mock()
        graph_ctx.__enter__ = Mock(side_effect=RuntimeError("failed entry"))
        stream_ctx = MagicMock()
        with (
            patch.object(torch.cuda, "CUDAGraph"),
            patch.object(torch.cuda, "graph", return_value=graph_ctx),
            patch.object(torch.cuda, "stream", return_value=stream_ctx),
        ):
            with self.assertRaisesRegex(RuntimeError, "failed entry"):
                with ctx:
                    pass
        self.assertIsNone(ctx._graph_ctx)
        self.assertFalse(_is_in_breakable_graph())
        # __exit__ does not run when __enter__ raises; entry undoes its own setup.
        stream_ctx.__enter__.assert_called_once()
        stream_ctx.__exit__.assert_called_once()
        self.assertEqual(graph._segments, [])
        self.assertEqual(breakable_graphs._active_captures, set())

    def test_cleanup_failure_policy(self):
        ctx = breakable_graph(BreakableCUDAGraph())
        ctx._exit_stack = contextlib.ExitStack()
        ctx._graph_ctx, ctx._current_graph = Mock(), Mock()
        ctx._graph_ctx.__exit__ = Mock(side_effect=RuntimeError("cleanup"))
        # An Exception from cleanup becomes a note on the original exception.
        original = ValueError("original")
        ctx.__exit__(ValueError, original, None)
        self.assertEqual(
            original.__notes__,
            ["breakable_graph cleanup also failed: RuntimeError('cleanup')"],
        )
        ctx._exit_stack = contextlib.ExitStack()
        ctx._graph_ctx, ctx._current_graph = Mock(), Mock()
        ctx._graph_ctx.__exit__ = Mock(side_effect=KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            ctx.__exit__(ValueError, ValueError("original"), None)

    def test_debug_fork_tracking(self):
        ctx = breakable_graph(BreakableCUDAGraph())
        ctx._capture_stream_id = 1
        ctx._owner_thread = threading.get_ident()
        token = breakable_graphs._current_breakable_graph_ctx.set(ctx)
        ctx._token = token  # Mark active, as __enter__ does.
        try:
            with patch.object(ctx, "_debug_log", Mock()):
                # Events from threads that inherited the context are ignored.
                errors = []

                def record():
                    try:
                        breakable_graphs._on_event_record(9, 1)
                    except Exception as e:
                        errors.append(e)

                thread = threading.Thread(
                    target=contextvars.copy_context().run, args=(record,)
                )
                thread.start()
                thread.join()
                self.assertEqual(errors, [])
                self.assertEqual(ctx._event_stream_ids, {})
                breakable_graphs._on_event_record(10, 1)
                breakable_graphs._on_event_wait(10, 2)
                breakable_graphs._on_event_wait(10, 3)
                self.assertEqual(ctx._forked_stream_ids, {2, 3})
                breakable_graphs._on_event_record(11, 2)
                breakable_graphs._on_event_wait(11, 1)
                self.assertEqual(ctx._forked_stream_ids, {3})
                breakable_graphs._on_event_record(12, 1)
                breakable_graphs._on_event_wait(12, 2)
                self.assertEqual(ctx._forked_stream_ids, {2, 3})
        finally:
            breakable_graphs._current_breakable_graph_ctx.reset(token)

    def test_successful_segment_end_clears_forked_streams(self):
        ctx = breakable_graph(BreakableCUDAGraph())
        ctx._graph_ctx, ctx._current_graph = Mock(), Mock(_tracker=None)
        ctx._graph_ctx.__exit__ = Mock()
        ctx._forked_stream_ids = {5}
        ctx._end_segment()
        # The capture ended, so every fork was joined.
        self.assertEqual(ctx._forked_stream_ids, set())

    def test_debug_nested_fork_tracking(self):
        ctx = breakable_graph(BreakableCUDAGraph())
        ctx._capture_stream_id = 1
        ctx._owner_thread = threading.get_ident()
        token = breakable_graphs._current_breakable_graph_ctx.set(ctx)
        ctx._token = token  # Mark active, as __enter__ does.

        def wait(event_id, from_stream, to_stream):
            breakable_graphs._on_event_record(event_id, from_stream)
            breakable_graphs._on_event_wait(event_id, to_stream)

        try:
            with patch.object(ctx, "_debug_log", Mock()):
                # Stream 3 forks from side stream 2 and never joins back.
                wait(10, 1, 2)
                wait(11, 2, 3)
                wait(12, 2, 1)
                self.assertEqual(ctx._forked_stream_ids, {3})
                # Stream 5 forks from side stream 4 and joins back through it.
                wait(20, 1, 4)
                wait(21, 4, 5)
                wait(22, 5, 4)
                wait(23, 4, 1)
                self.assertEqual(ctx._forked_stream_ids, {3})
        finally:
            breakable_graphs._current_breakable_graph_ctx.reset(token)


@unittest.skipIf(not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs")
class TestBreakableCUDAGraph(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        # A graph freed by GC during a capture invalidates it, e.g. one kept
        # alive by an earlier test's exception cycle.
        gc.collect()
        # Keeps a capture leaked by one failing test from failing later ones.
        self.addCleanup(breakable_graphs._active_captures.clear)
        token = breakable_graphs._current_breakable_graph_ctx.set(None)
        self.addCleanup(breakable_graphs._current_breakable_graph_ctx.reset, token)

    def assertNotCapturing(self):
        self.assertFalse(_is_in_breakable_graph())
        self.assertEqual(breakable_graphs._active_captures, set())
        # A failed capture would leave the capture stream, not the ambient one,
        # capturing.
        self.assertIsNotNone(torch.cuda.graph.default_capture_stream)
        with torch.cuda.stream(torch.cuda.graph.default_capture_stream):
            self.assertFalse(torch.cuda.is_current_stream_capturing())

    def warmup(self, fn):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(stream)

    def test_no_breaks(self, device):
        x = torch.ones(8, device=device)
        out = torch.empty_like(x)

        def fn():
            out.copy_(x * 2 + 1)

        self.warmup(fn)
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            fn()
        self.assertEqual(len(graph._segments), 1)
        self.assertIsInstance(graph._segments[0], torch.cuda.CUDAGraph)
        x.fill_(3)
        graph.replay()
        self.assertEqual(out, x * 2 + 1)

    @parametrize("position", [0, 1, 2])
    @parametrize("enabled", [False, True])
    def test_eager_break_placement(self, device, position, enabled):
        x = torch.ones(8, device=device)
        out = torch.empty_like(x)

        @no_graph(enabled=enabled)
        def eager():
            out.add_(3)

        def fn():
            out.copy_(x)
            for i in range(3):
                if i == position:
                    eager()
                else:
                    out.mul_(2)

        self.warmup(fn)
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            fn()
        self.assertEqual(len(graph._segments), 3 if enabled else 1)
        x.fill_(5)
        graph.replay()
        expected = torch.full_like(x, 5)
        for i in range(3):
            if i == position:
                expected.add_(3)
            else:
                expected.mul_(2)
        self.assertEqual(out, expected)

    def test_force_no_graph(self, device):
        x = torch.ones(8, device=device)

        def fn():
            x.mul_(2)
            force_no_graph()
            x.add_(1)
            force_no_graph()
            x.mul_(3)

        self.warmup(fn)
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            fn()
        self.assertEqual(len(graph._segments), 5)
        x.fill_(2)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 15))

    def test_capture_records_without_running(self, device):
        x = torch.zeros(8, device=device)
        scalar = torch.zeros(1, device=device)
        out = torch.zeros(8, device=device)
        calls = []

        @no_graph
        def read_scalar(src, dst):
            calls.append("eager")
            dst.copy_(src[:1])

        def fn():
            x.fill_(2)
            read_scalar(x, scalar)
            out.copy_(scalar.expand_as(out))

        self.warmup(fn)
        for t in (x, scalar, out):
            t.zero_()
        calls.clear()
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            fn()
        torch.cuda.synchronize()
        # Neither the graph segments nor the eager function ran during capture.
        self.assertEqual(calls, [])
        for t in (x, scalar, out):
            self.assertEqual(t, torch.zeros_like(t))
        graph.replay()
        self.assertEqual(calls, ["eager"])
        self.assertEqual(out, torch.full_like(out, 2))

    def test_on_capture(self, device):
        x = torch.ones(8, device=device)
        calls = []

        def on_capture(buf):
            calls.append(("on_capture", _is_in_breakable_graph()))

        @no_graph(on_capture=on_capture)
        def eager(buf):
            calls.append(("eager", _is_in_breakable_graph()))
            buf.mul_(3)

        def fn():
            x.add_(1)
            eager(x)
            x.add_(2)

        self.warmup(fn)
        calls.clear()
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            fn()
        self.assertEqual(calls, [("on_capture", True)])
        calls.clear()
        x.fill_(2)
        graph.replay()
        self.assertEqual(calls, [("eager", False)])
        self.assertEqual(x, torch.full_like(x, 11))

    def test_on_capture_changes_not_recorded(self, device):
        x = torch.ones(8, device=device)
        other = torch.ones_like(x)

        def on_capture(bufs):
            bufs[0] = other

        @no_graph(on_capture=on_capture)
        def eager(bufs):
            bufs[0].mul_(3)

        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            x.add_(1)
            eager([x])
        x.fill_(2)
        other.fill_(2)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 9))
        self.assertEqual(other, torch.full_like(x, 2))

    @parametrize("value", ["cuda_tensor", "cuda_tuple", "cpu_tensor", "scalar"])
    def test_non_none_returns_rejected(self, device, value):
        x = torch.ones(8, device=device)
        results = {
            "cuda_tensor": lambda: x * 2,
            "cuda_tuple": lambda: (x * 2,),
            "cpu_tensor": lambda: torch.ones(1),
            "scalar": lambda: 3,
        }

        @no_graph
        def eager(buf):
            return results[value]()

        # Rejected in eager calls, so warmup catches it before capture.
        with self.assertRaisesRegex(TypeError, "must return None"):
            eager(x)
        # The function does not run during capture, so replay rejects it.
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            eager(x)
        with self.assertRaisesRegex(TypeError, "must return None"):
            graph.replay()
        graph.reset()

    def test_on_capture_non_none_return_rejected(self, device):
        x = torch.ones(8, device=device)

        @no_graph(on_capture=lambda buf: 1)
        def eager(buf):
            buf.add_(1)

        self.warmup(lambda: eager(x))
        graph = BreakableCUDAGraph()
        with self.assertRaisesRegex(TypeError, "<lambda>.*must return None"):
            with breakable_graph(graph):
                eager(x)
        self.assertNotCapturing()
        graph.reset()

    def test_nested_args_and_view_metadata(self, device):
        base = torch.arange(48, device=device, dtype=torch.float32).reshape(6, 8)
        x = base[1::2, 1::2].t()
        out = torch.empty_like(x)
        cpu_arg = torch.ones(1)
        metadata = []

        @no_graph
        def eager(args, *, outputs, scale):
            src = args["input"][0]
            metadata.append((src.shape, src.stride(), src.storage_offset()))
            outputs[0].copy_(src * scale)
            self.assertIs(args["cpu"], cpu_arg)

        def fn():
            eager({"input": [x], "cpu": cpu_arg}, outputs=(out,), scale=2)
            out.add_(3)

        self.warmup(fn)
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            fn()
        base.add_(10)
        graph.replay()
        self.assertEqual(out, x * 2 + 3)
        self.assertEqual(metadata[-1], (x.shape, x.stride(), x.storage_offset()))

    @parametrize("conjugate", [False, True])
    @parametrize("negative", [False, True])
    def test_lazy_view_bits(self, device, conjugate, negative):
        base = torch.tensor([1 + 2j, 3 + 4j], device=device)
        x = base.conj() if conjugate else base
        x = x._neg_view() if negative else x
        out = torch.empty_like(x)

        @no_graph
        def eager(src, dst):
            dst.copy_(src)

        self.warmup(lambda: eager(x, out))
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            eager(x, out)
        base.add_(1 + 1j)
        graph.replay()
        self.assertEqual(out, x)

    def test_nested_decorators_and_capture_state(self, device):
        x = torch.ones(8, device=device)
        states = []

        @no_graph
        def inner(buf):
            states.append(_is_in_breakable_graph())
            buf.mul_(2)

        @no_graph
        def outer(buf):
            inner(buf)
            buf.add_(1)

        self.warmup(lambda: outer(x))
        states.clear()
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            self.assertTrue(_is_in_breakable_graph())
            outer(x)
        # Capture records outer without running it, so inner does not run.
        self.assertEqual(states, [])
        self.assertEqual(len(graph._segments), 3)
        self.assertFalse(_is_in_breakable_graph())
        states.clear()
        x.fill_(3)
        graph.replay()
        self.assertEqual(states, [False])
        self.assertEqual(x, torch.full_like(x, 7))

    def test_reset_recapture_and_pool_sharing(self, device):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            x.add_(1)
            force_no_graph()
            x.mul_(2)
        pool = graph.pool()
        # Not from graph_pool_handle(), which cudaMallocAsync ignores.
        self.assertNotEqual(pool[0], 0)
        self.assertEqual(pool[1], 0)
        segments = [g for g in graph._segments if isinstance(g, torch.cuda.CUDAGraph)]
        self.assertEqual([g.pool() for g in segments], [pool, pool])
        self.assertEqual(graph.pools(), [pool])
        # Like CUDAGraph, capturing again requires a reset.
        with self.assertRaisesRegex(RuntimeError, "already owns a captured sequence"):
            with breakable_graph(graph):
                x.add_(5)
        x.fill_(1)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 4))
        graph.reset()
        self.assertEqual(graph._segments, [])
        with self.assertRaisesRegex(RuntimeError, "replay"):
            graph.replay()
        with self.assertRaisesRegex(RuntimeError, "pool"):
            graph.pool()
        with breakable_graph(graph):
            x.add_(3)
        other = BreakableCUDAGraph()
        with breakable_graph(other, pool=graph.pool()):
            x.mul_(2)
        self.assertEqual(other.pool(), graph.pool())
        x.fill_(1)
        graph.replay()
        other.replay()
        self.assertEqual(x, torch.full_like(x, 8))

    def test_reset_during_capture_rejected(self, device):
        graph = BreakableCUDAGraph()
        with self.assertRaisesRegex(RuntimeError, r"reset\(\) during capture"):
            with breakable_graph(graph):
                graph.reset()
        graph.reset()

    def test_overlapping_captures_rejected(self, device):
        errors = []

        def capture_in_thread():
            try:
                with breakable_graph(BreakableCUDAGraph()):
                    pass
            except RuntimeError as e:
                errors.append(str(e))

        with breakable_graph(BreakableCUDAGraph()):
            thread = threading.Thread(
                target=contextvars.Context().run, args=(capture_in_thread,)
            )
            thread.start()
            thread.join()
        self.assertEqual(len(errors), 1)
        self.assertIn("cannot overlap", errors[0])
        self.assertEqual(breakable_graphs._active_captures, set())

    def test_graph_options_forwarded(self, device):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        stream = torch.cuda.Stream()
        init = torch.cuda.graph.__init__
        # Patching __init__ also covers the subclass used after breaks.
        with patch.object(
            torch.cuda.graph, "__init__", autospec=True, side_effect=init
        ) as graph_init:
            with breakable_graph(
                BreakableCUDAGraph(),
                stream=stream,
                capture_error_mode="thread_local",
                check_input_liveness=True,
            ):
                x.add_(1)
                force_no_graph()
                x.mul_(2)
        self.assertEqual(graph_init.call_count, 2)
        options = {
            "capture_error_mode": "thread_local",
            "enable_annotations": False,
            "annotation_config": None,
        }
        for call in graph_init.call_args_list:
            self.assertEqual({k: call.kwargs[k] for k in options}, options)
            # One tracker spans the capture instead.
            self.assertNotIn("check_input_liveness", call.kwargs)

    def test_breaks_do_not_synchronize(self, device):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        cuda = torch.cuda
        with (
            patch.object(cuda, "synchronize", wraps=cuda.synchronize) as sync,
            patch.object(cuda, "empty_cache", wraps=cuda.empty_cache) as empty,
        ):
            with breakable_graph(BreakableCUDAGraph()):
                x.add_(1)
                force_no_graph()
                x.mul_(2)
                force_no_graph()
                x.add_(1)
        # Only the first segment frees memory, like a single torch.cuda.graph.
        self.assertEqual(sync.call_count, 1)
        self.assertEqual(empty.call_count, 1)

    def test_input_liveness_across_breaks(self, device):
        x = torch.ones(8, device=device)
        out = torch.empty_like(x)
        graph = BreakableCUDAGraph()

        def fn():
            y = x * 2
            force_no_graph()
            out.copy_(y + 1)
            return y.data_ptr()

        with breakable_graph(graph, check_input_liveness=True):
            y_ptr = fn()
        # y comes from the first segment, so it is internal to the capture, not
        # an input that must stay alive.
        self.assertIn(x.data_ptr(), graph._tracker._external_inputs)
        self.assertNotIn(y_ptr, graph._tracker._external_inputs)
        out.zero_()
        graph.replay()
        self.assertEqual(out, torch.full_like(out, 3))

    @parametrize("check_input_liveness", [False, True])
    def test_dispatch_mode_spanning_break(self, device, check_input_liveness):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        graph = BreakableCUDAGraph()
        with breakable_graph(graph, check_input_liveness=check_input_liveness):
            with Mode():
                x.add_(1)
                force_no_graph()
                x.mul_(2)
            force_no_graph()
            x.add_(1)
        self.assertIsNone(torch.utils._python_dispatch._get_current_dispatch_mode())
        x.fill_(1)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 5))

    def test_plain_cuda_graph_rejected(self, device):
        with self.assertRaisesRegex(TypeError, "needs a BreakableCUDAGraph"):
            breakable_graph(torch.cuda.CUDAGraph())

    def test_dead_input_detected_before_replay(self, device):
        x = torch.ones(8, device=device)
        y = torch.ones(8, device=device)
        out = torch.empty_like(x)
        calls = []

        @no_graph
        def eager():
            calls.append(None)

        graph = BreakableCUDAGraph()
        with breakable_graph(graph, check_input_liveness=True):
            x.add_(1)
            eager()
            out.copy_(y)
        del y
        gc.collect()
        with self.assertRaisesRegex(RuntimeError, "dead tensor"):
            graph.replay()
        # Checked up front, like CUDAGraph.replay.
        self.assertEqual(calls, [])

    @parametrize("freed_by_eager_step", [False, True])
    def test_dead_eager_argument_detected(self, device, freed_by_eager_step):
        holder = [torch.ones(8, device=device)]
        calls = []

        @no_graph
        def drop():
            if freed_by_eager_step:
                holder.clear()

        @no_graph
        def eager(buf):
            calls.append(None)

        graph = BreakableCUDAGraph()
        with breakable_graph(graph, check_input_liveness=True):
            drop()
            eager(holder[0])
        if not freed_by_eager_step:
            holder.clear()
        with self.assertRaisesRegex(RuntimeError, "dead tensor"):
            graph.replay()
        self.assertEqual(calls, [])

    def test_compile_graph_breaks(self, device):
        x = torch.ones(8, device=device)

        @no_graph
        def eager(buf):
            buf.add_(1)

        @torch.compile(backend="eager", fullgraph=True)
        def fn(buf):
            eager(buf)

        # Compiling the record-or-run decision into a graph would be wrong.
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "marked as skipped"):
            fn(x)

    def test_capture_without_cuda_work(self, device):
        graph = BreakableCUDAGraph()
        # Without breaks, warns like torch.cuda.graph.
        with self.assertWarnsRegex(UserWarning, "The CUDA Graph is empty"):
            with breakable_graph(graph):
                pass
        graph.replay()

    def test_empty_segments_do_not_warn(self, device):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        graph = BreakableCUDAGraph()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with breakable_graph(graph):
                force_no_graph()
                x.add_(1)
                force_no_graph()
                force_no_graph()
        x.fill_(1)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 2))

    def test_annotation_scope_spanning_break_rejected(self, device):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        graph = BreakableCUDAGraph()
        with breakable_graph(graph, enable_annotations=True):
            x.add_(1)
            # The region both mark_kernels backends open for their scope.
            with _graph_annotations._annotation_region({"name": "s"}, False):
                with self.assertRaisesRegex(RuntimeError, "annotation scope"):
                    force_no_graph()
            force_no_graph()
            x.mul_(2)
        x.fill_(1)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 4))

    def test_mem_pool(self, device):
        pool = torch.cuda.MemPool()
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        graph = BreakableCUDAGraph()
        with breakable_graph(graph, pool=pool):
            x.add_(1)
            force_no_graph()
            x.mul_(2)
        self.assertEqual(graph.pool(), pool.id)
        x.fill_(2)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 6))

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs 2 GPUs")
    def test_replay_on_capture_device(self, device):
        devices = []

        @no_graph
        def eager(buf):
            devices.append(torch.cuda.current_device())
            buf.add_(1)

        graph = BreakableCUDAGraph()
        with torch.cuda.device(1):
            x = torch.ones(8, device="cuda")
            self.warmup(lambda: x.mul_(2))
            with breakable_graph(graph, stream=torch.cuda.Stream()):
                x.mul_(2)
                eager(x)
        x.fill_(1)
        with torch.cuda.device(0):
            graph.replay()
        self.assertEqual(devices, [1])
        self.assertEqual(x, torch.full_like(x, 3))

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs 2 GPUs")
    def test_break_from_other_thread_does_not_create_context(self, device):
        # Subprocess, so that device 0 starts without a CUDA context.
        script = textwrap.dedent(
            """
            import contextvars
            import threading
            import torch
            from torch.cuda import BreakableCUDAGraph, breakable_graph, no_graph

            torch.cuda.set_device(1)
            x = torch.ones(8, device="cuda:1")
            errors = []

            @no_graph
            def eager():
                pass

            def run():
                try:
                    eager()
                except BaseException as e:
                    errors.append(e)

            with breakable_graph(BreakableCUDAGraph()):
                x.add_(1)
                # A new thread starts on device 0, outside the capture. A fresh
                # context, as threads may inherit the caller's.
                thread = threading.Thread(target=contextvars.Context().run, args=(run,))
                thread.start()
                thread.join()
            print(errors, torch._C._cuda_hasPrimaryContext(0))
            """
        )
        proc = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", script],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(proc.stdout.strip(), "[] False", msg=proc.stderr)

    @skipIfRocm(msg="ROCm uses user-created pools under cudaMallocAsync")
    def test_user_pool_under_cuda_malloc_async(self, device):
        # Subprocess, since the allocator backend is fixed at startup.
        script = textwrap.dedent(
            """
            import torch
            from torch.cuda import BreakableCUDAGraph, breakable_graph, force_no_graph

            assert torch.cuda.get_allocator_backend() == "cudaMallocAsync"
            x = torch.ones(8, device="cuda")
            graph = BreakableCUDAGraph()
            requested = torch.cuda.graph_pool_handle()
            with breakable_graph(graph, pool=requested):
                x.add_(1)
                force_no_graph()
                x.mul_(2)
            segments = [g for g in graph._segments if isinstance(g, torch.cuda.CUDAGraph)]
            pools = {g.pool() for g in segments}
            print(pools == {graph.pool()} and graph.pool() != requested)
            """
        )
        env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"}
        proc = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        # The allocator ignores the requested pool, so all segments and pool()
        # use the first segment's.
        self.assertEqual(proc.stdout.strip(), "True", msg=proc.stderr)

    @parametrize("explicit", [False, True])
    def test_capture_stream_is_current(self, device, explicit):
        stream = torch.cuda.Stream() if explicit else None
        seen = []

        @no_graph(on_capture=lambda: seen.append(torch.cuda.current_stream()))
        def eager():
            pass

        ambient = torch.cuda.current_stream()
        graph = BreakableCUDAGraph()
        with breakable_graph(graph, stream=stream):
            seen.append(torch.cuda.current_stream())
            eager()
            seen.append(torch.cuda.current_stream())
        expected = stream if explicit else torch.cuda.graph.default_capture_stream
        self.assertEqual(seen, [expected] * 3)
        self.assertNotEqual(expected, ambient)
        self.assertEqual(torch.cuda.current_stream(), ambient)

    @parametrize("eager_failure", [False, True])
    def test_capture_exception_cleanup(self, device, eager_failure):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        ambient = torch.cuda.current_stream()

        def fail():
            raise RuntimeError("intentional failure")

        @no_graph(on_capture=fail)
        def failing():
            pass

        graph = BreakableCUDAGraph()
        with self.assertRaisesRegex(RuntimeError, "intentional failure"):
            with breakable_graph(graph):
                x.add_(1)
                if eager_failure:
                    failing()
                else:
                    raise RuntimeError("intentional failure")
        self.assertNotCapturing()
        self.assertEqual(torch.cuda.current_stream(), ambient)
        with self.assertRaisesRegex(RuntimeError, "replay"):
            graph.replay()
        if eager_failure:
            # The segment before the failed break was kept, so reset first.
            with self.assertRaisesRegex(RuntimeError, "already owns"):
                with breakable_graph(graph):
                    pass
        graph.reset()
        with breakable_graph(graph):
            x.add_(2)
        x.zero_()
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 2))

    def test_later_segment_start_failure(self, device):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        graph = BreakableCUDAGraph()
        stream = torch.cuda.Stream()
        # The first segment is real; the one after the break fails to start.
        failing = Mock(side_effect=RuntimeError("failed entry"))
        with patch.object(breakable_graphs._SegmentGraph, "__enter__", failing):
            with self.assertRaisesRegex(RuntimeError, "failed entry"):
                with breakable_graph(graph, stream=stream):
                    x.add_(1)
                    force_no_graph()
        failing.assert_called_once()
        self.assertFalse(_is_in_breakable_graph())
        with torch.cuda.stream(stream):
            self.assertFalse(torch.cuda.is_current_stream_capturing())
        self.assertEqual(breakable_graphs._active_captures, set())
        with self.assertRaisesRegex(RuntimeError, "replay"):
            graph.replay()
        graph.reset()
        with breakable_graph(graph):
            x.add_(1)
            force_no_graph()
            x.mul_(2)
        x.fill_(1)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 4))

    def test_cleanup_error_does_not_mask_body_exception(self, device):
        x = torch.ones(8, device=device)
        graph = BreakableCUDAGraph()
        graph_exit = torch.cuda.graph.__exit__

        def failing_exit(self, exc_type, *args):
            graph_exit(self, exc_type, *args)
            if exc_type is not None:
                raise RuntimeError("cleanup")

        with (
            warnings.catch_warnings(),
            patch.object(torch.cuda.graph, "__exit__", failing_exit),
        ):
            # A cleanup warning would become an error and mask the body's.
            warnings.simplefilter("error")
            with self.assertRaisesRegex(ValueError, "body") as cm:
                with breakable_graph(graph):
                    x.add_(1)
                    force_no_graph()
                    raise ValueError("body")
        self.assertEqual(
            cm.exception.__notes__,
            ["breakable_graph cleanup also failed: RuntimeError('cleanup')"],
        )
        self.assertNotCapturing()
        graph.reset()
        with breakable_graph(graph):
            x.add_(1)
        x.zero_()
        graph.replay()
        self.assertEqual(x, torch.ones_like(x))

    def test_cleanup_step_failure_still_unregisters(self, device):
        x = torch.ones(8, device=device)
        graph = BreakableCUDAGraph()
        ambient = torch.cuda.current_stream()

        def interrupt():
            raise KeyboardInterrupt

        ctx = breakable_graph(graph)
        with self.assertRaises(KeyboardInterrupt):
            with ctx:
                # Runs first on exit; the remaining cleanup steps still run.
                ctx._exit_stack.callback(interrupt)
                x.add_(1)
        self.assertFalse(_is_in_breakable_graph())
        self.assertEqual(breakable_graphs._active_captures, set())
        self.assertEqual(torch.cuda.current_stream(), ambient)
        graph.reset()
        with breakable_graph(graph):
            x.add_(1)
        x.zero_()
        graph.replay()
        self.assertEqual(x, torch.ones_like(x))

    def test_caught_exception_fails_capture(self, device):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))

        def fail():
            raise ValueError("hook failed")

        @no_graph(on_capture=fail)
        def failing():
            pass

        graph = BreakableCUDAGraph()
        ctx = breakable_graph(graph)
        with self.assertRaisesRegex(
            RuntimeError, "caught inside the capture context"
        ) as cm:
            with ctx:
                x.add_(1)
                try:
                    failing()
                except ValueError:
                    pass
                with self.assertRaisesRegex(RuntimeError, "capture failed"):
                    force_no_graph()
        self.assertIsInstance(cm.exception.__cause__, ValueError)
        self.assertFalse(_is_in_breakable_graph())
        with self.assertRaisesRegex(RuntimeError, "replay"):
            graph.replay()
        graph.reset()
        with ctx:
            x.add_(2)
            force_no_graph()
            x.mul_(3)
        x.zero_()
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 6))

    def test_nested_captures_rejected(self, device):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            x.add_(1)
            with self.assertRaisesRegex(RuntimeError, "nested breakable_graph"):
                with breakable_graph(BreakableCUDAGraph()):
                    pass
        x.zero_()
        graph.replay()
        self.assertEqual(x, torch.ones_like(x))

    def test_joined_side_stream(self, device):
        capture, side = torch.cuda.Stream(), torch.cuda.Stream()
        self.assertNotEqual(capture.cuda_stream, side.cuda_stream)
        x = torch.ones(8, device=device)

        @no_graph
        def eager(buf):
            buf.mul_(3)

        def fn():
            x.add_(1)
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                x.add_(2)
            torch.cuda.current_stream().wait_stream(side)
            eager(x)
            x.add_(4)

        self.warmup(fn)
        graph = BreakableCUDAGraph()
        with breakable_graph(graph, stream=capture):
            fn()
        x.fill_(2)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 19))

    @parametrize("at_exit", [False, True])
    @parametrize("check_input_liveness", [False, True])
    def test_unjoined_side_stream(self, device, at_exit, check_input_liveness):
        capture, side = torch.cuda.Stream(), torch.cuda.Stream()
        self.assertNotEqual(capture.cuda_stream, side.cuda_stream)
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        ambient = torch.cuda.current_stream()
        graph = BreakableCUDAGraph()
        try:
            with breakable_graph(
                graph, stream=capture, check_input_liveness=check_input_liveness
            ):
                x.add_(1)
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    x.add_(2)
                if not at_exit:
                    force_no_graph()
        except torch.AcceleratorError as e:
            self.assertIn("side stream was not joined", e.__notes__[0])
            # Even while the traceback keeps the failed capture alive, its
            # liveness tracker is no longer pushed.
            self.assertIsNone(torch.utils._python_dispatch._get_current_dispatch_mode())
        else:
            self.fail("expected the unjoined side stream to fail the capture")
        self.assertFalse(_is_in_breakable_graph())
        self.assertEqual(breakable_graphs._active_captures, set())
        self.assertEqual(torch.cuda.current_stream(), ambient)
        graph.reset()
        with breakable_graph(graph, stream=capture):
            x.add_(3)
        x.zero_()
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 3))

    def test_debug_logging(self, device):
        x = torch.ones(8, device=device)

        def fn():
            x.add_(1)
            force_no_graph()
            x.mul_(2)

        self.warmup(fn)
        name = "torch.cuda.breakable_graphs.__breakable_cuda_graphs"
        # Patched so the test process does not keep GPU tracing on.
        with patch.object(breakable_graphs, "_ensure_gpu_trace") as trace:
            # Not enabled by log levels, only explicitly.
            with log_settings("+all"):
                with breakable_graph(BreakableCUDAGraph()):
                    fn()
            trace.assert_not_called()
            with patch.dict(os.environ):
                # TORCH_LOGS takes precedence over set_logs.
                os.environ.pop("TORCH_LOGS", None)
                with log_api(breakable_cuda_graphs=True):
                    with self.assertLogs(name, level="DEBUG") as logs:
                        with breakable_graph(BreakableCUDAGraph()):
                            fn()
            trace.assert_called_once()
        self.assertEqual(
            [r.getMessage() for r in logs.records],
            ["graph break at force_no_graph", "captured 3 segments"],
        )

    def test_debug_logging_names_unjoined_streams(self, device):
        # Subprocess, since GPU tracing cannot be turned off again.
        script = textwrap.dedent(
            """
            import torch
            from torch.cuda import BreakableCUDAGraph, breakable_graph

            x = torch.ones(8, device="cuda")
            capture, side = torch.cuda.Stream(), torch.cuda.Stream()
            try:
                with breakable_graph(BreakableCUDAGraph(), stream=capture):
                    x.add_(1)
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        x.add_(2)
            except torch.AcceleratorError as e:
                print(side.cuda_stream, e.__notes__[0])
            """
        )
        env = {**os.environ, "TORCH_LOGS": "breakable_cuda_graphs"}
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        lines = proc.stdout.strip().splitlines()
        self.assertTrue(proc.returncode == 0 and lines, msg=proc.stdout + proc.stderr)
        stream_id, msg = lines[-1].split(" ", 1)
        self.assertIn(f"Unjoined side-stream id(s): [{stream_id}]", msg)

    @parametrize("inference", [False, True])
    def test_replay_alias_keeps_inference_flag(self, device, inference):
        with torch.inference_mode(inference):
            x = torch.ones(8, device=device)
        # Made under the opposite mode, it still matches the original.
        with torch.inference_mode(not inference):
            alias = breakable_graphs._make_replay_tensor_alias(x)
        self.assertEqual(alias.is_inference(), inference)

    @parametrize("bits", ["conj", "neg", "conj_neg"])
    def test_replay_with_dead_original(self, device, bits):
        base = torch.arange(48, device=device, dtype=torch.complex64).reshape(6, 8)
        out = torch.empty(4, 3, device=device, dtype=torch.complex64)
        seen = []

        def view():
            v = base[1::2, 1::2].t()
            if "conj" in bits:
                v = v.conj()
            if "neg" in bits:
                v = v._neg_view()
            return v

        def metadata(t):
            return (
                t.shape,
                t.stride(),
                t.storage_offset(),
                t.is_conj(),
                t.is_neg(),
                t.untyped_storage().nbytes(),
            )

        @no_graph
        def eager(src, dst):
            seen.append(metadata(src))
            dst.copy_(src)

        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            original = view()
            eager(original, out)
        original = weakref.ref(original)
        gc.collect()
        # Dead, so replay passes an alias.
        self.assertIsNone(original())
        base.add_(1)
        graph.replay()
        self.assertEqual(seen, [metadata(view())])
        self.assertEqual(out, view().resolve_conj().resolve_neg())

    def test_eager_arguments_do_not_retain_storage(self, device):
        @no_graph
        def consume(buf):
            buf.add_(1)

        graph = BreakableCUDAGraph()
        x = torch.empty(4099, device=device)
        self.warmup(lambda buf=x: consume(buf))
        with breakable_graph(graph):
            consume(x)
        tensor_ref = weakref.ref(x)
        storage_ref = weakref.ref(x.untyped_storage())
        torch.cuda.synchronize()
        del x
        gc.collect()
        self.assertIsNone(tensor_ref())
        self.assertIsNone(storage_ref())

    def test_forward_backward_with_eager_break(self, device):
        x = torch.ones(8, device=device, requires_grad=True)
        grad = torch.ones_like(x)
        side = torch.empty_like(x)

        @no_graph
        def eager(buf):
            buf.mul_(2)

        def fn():
            x.grad = None
            out = x * 3
            side.copy_(out.detach())
            eager(side)
            out.backward(grad)

        with torch.autograd.set_multithreading_enabled(False):
            self.warmup(fn)
            graph = BreakableCUDAGraph()
            with breakable_graph(graph):
                fn()
            x.data.fill_(2)
            grad.fill_(2)
            graph.replay()
        self.assertEqual(x.grad, torch.full_like(x, 6))
        self.assertEqual(side, torch.full_like(x, 12))

    def test_break_from_other_thread_rejected(self, device):
        x = torch.ones(8, device=device)
        errors = []

        @no_graph
        def eager(buf):
            buf.mul_(3)

        def call_in_thread():
            try:
                eager(x)
            except RuntimeError as e:
                errors.append(str(e))

        def fn():
            x.add_(1)
            eager(x)
            x.add_(2)

        self.warmup(fn)
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            x.add_(1)
            # The child thread inherits the context but must not touch the capture.
            thread = threading.Thread(
                target=contextvars.copy_context().run, args=(call_in_thread,)
            )
            thread.start()
            thread.join()
            eager(x)
            x.add_(2)
        self.assertEqual(len(errors), 1)
        self.assertIn("thread other than the one that entered", errors[0])
        self.assertEqual(len(graph._segments), 3)
        x.fill_(2)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 11))

    def test_break_under_plain_cuda_graph_runs_inline(self, device):
        x = torch.ones(8, device=device)

        @no_graph
        def eager(buf):
            buf.mul_(3)

        def fn():
            x.add_(1)
            eager(x)

        self.warmup(fn)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        x.fill_(2)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 9))

    @skipIfRocm(
        msg="hipBLASLt exits the process with HIP error 906: the thread's capture "
        "creates a handle that touches the legacy stream during the outer capture."
    )
    def test_break_under_concurrent_plain_cuda_graph_runs_inline(self, device):
        x = torch.ones(8, device=device)
        y = torch.ones(8, device=device)
        errors = []

        @no_graph
        def eager(buf):
            buf.mul_(3)

        def plain_capture(graph, stream):
            # Not torch.cuda.graph, whose entry syncs the device and so would
            # invalidate the outer capture.
            try:
                with torch.cuda.stream(stream):
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        y.add_(1)
                        eager(y)
                    finally:
                        graph.capture_end()
            except Exception as e:
                errors.append(e)

        plain = torch.cuda.CUDAGraph()
        with breakable_graph(BreakableCUDAGraph(), capture_error_mode="thread_local"):
            x.add_(1)
            thread = threading.Thread(
                target=contextvars.Context().run,
                args=(plain_capture, plain, torch.cuda.Stream()),
            )
            thread.start()
            thread.join()
        self.assertEqual(errors, [])
        y.fill_(2)
        plain.replay()
        self.assertEqual(y, torch.full_like(y, 9))

    def test_break_in_autograd_worker_rejected(self, device):
        x = torch.ones(8, device=device, requires_grad=True)
        grad = torch.ones_like(x)
        side = torch.zeros_like(x)

        @no_graph
        def eager(buf):
            buf.add_(1)

        def fn():
            x.grad = None
            out = x * 3
            out.register_hook(lambda g: eager(side))
            out.backward(grad)

        self.warmup(fn)
        graph = BreakableCUDAGraph()
        # Backward runs CUDA nodes on an autograd worker thread, which does not
        # see the capture context.
        with torch.autograd.set_multithreading_enabled(True):
            with self.assertRaisesRegex(RuntimeError, "from a thread that did not"):
                with breakable_graph(graph):
                    fn()
        self.assertNotCapturing()

    @parametrize(
        "kind",
        [
            "subclass",
            "wrapper_subclass",
            "wrapper_parameter",
            "sparse",
            "nested",
            "zero",
            "quantized",
            "functional",
            "batched",
            "legacy_batched",
        ],
    )
    def test_unsupported_tensor_arguments_rejected(self, device, kind):
        class Subclass(torch.Tensor):
            pass

        @no_graph
        def eager(buf):
            pass

        x = torch.ones(8, device=device)
        arg = None
        if kind == "subclass":
            arg = x.as_subclass(Subclass)
        elif kind == "wrapper_subclass":
            arg = TwoTensor(x, x.clone())
        elif kind == "wrapper_parameter":
            arg = torch.nn.Parameter(TwoTensor(x, x.clone()), requires_grad=False)
        elif kind == "nested":
            arg = torch.nested.nested_tensor([x, x], layout=torch.strided)
        elif kind == "zero":
            arg = torch._efficientzerotensor(8, device=device)
        elif kind == "quantized":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # Quantized tensors are deprecated.
                arg = torch.quantize_per_tensor(x, 0.1, 0, torch.quint8)
        elif kind == "functional":
            arg = torch._to_functional_tensor(x)
        elif kind == "sparse":
            arg = x.to_sparse()

        def call():
            if kind == "batched":
                torch.vmap(lambda t: (eager(t), t)[1])(x.view(2, 4))
            elif kind == "legacy_batched":
                torch._vmap_internals.vmap(lambda t: (eager(t), t)[1])(x.view(2, 4))
            else:
                eager(arg)

        description = {
            "subclass": "Subclass",
            "wrapper_subclass": "TwoTensor",
            "wrapper_parameter": "TwoTensor",
            "sparse": "sparse_coo",
            "nested": "nested",
            "zero": "zero tensor",
            "quantized": "quantized",
        }.get(kind, "wrapper tensor without storage")
        graph = BreakableCUDAGraph()
        with self.assertRaisesRegex(
            TypeError, f"unsupported CUDA tensor \\([^)]*{description}.*plain strided"
        ):
            with breakable_graph(graph):
                x.add_(1)
                call()
        self.assertNotCapturing()

    @parametrize("reason", ["type", "grad", "signature"])
    def test_rejected_break_keeps_capture_valid(self, device, reason):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))

        @no_graph
        def eager(buf):
            buf.mul_(3)

        if reason == "type":
            bad, error, msg = (x.to_sparse(),), TypeError, "unsupported CUDA tensor"
        elif reason == "grad":
            bad = (torch.ones(8, device=device, requires_grad=True),)
            error, msg = RuntimeError, "requires grad"
        else:
            bad, error, msg = (x, x), TypeError, "invalid arguments"
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            x.add_(1)
            # Rejected before the segment ends, so the capture continues.
            with self.assertRaisesRegex(error, msg):
                eager(*bad)
            eager(x)
        x.fill_(1)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 6))

    def test_parameter_attributes_kept(self, device):
        class Weight(torch.nn.Parameter):
            pass

        out = torch.zeros(8, device=device)
        w = Weight(torch.ones(8, device=device), requires_grad=False)
        w.scale = 10.0

        @no_graph
        def eager(weight, dst):
            dst.copy_(weight * getattr(weight, "scale", 1.0))

        self.warmup(lambda: eager(w, out))
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            eager(w, out)
        out.zero_()
        graph.replay()
        self.assertEqual(out, torch.full_like(out, 10))

    def test_generic_stream(self, device):
        cuda_stream = torch.cuda.Stream()
        stream = torch.Stream(
            stream_id=cuda_stream.stream_id,
            device_index=cuda_stream.device_index,
            device_type=cuda_stream.device_type,
        )
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))
        ambient = torch.cuda.current_stream()
        graph = BreakableCUDAGraph()
        with breakable_graph(graph, stream=stream):
            x.add_(1)
            force_no_graph()
            x.mul_(2)
            used = torch.cuda.current_stream().cuda_stream
        self.assertEqual(used, cuda_stream.cuda_stream)
        self.assertEqual(torch.cuda.current_stream(), ambient)
        with self.assertRaisesRegex(ValueError, "needs a CUDA stream"):
            with breakable_graph(BreakableCUDAGraph(), stream=torch.Stream("cpu")):
                pass
        self.assertEqual(breakable_graphs._active_captures, set())
        x.fill_(1)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 4))

    def test_parameter_arguments(self, device):
        class Weight(torch.nn.Parameter):
            pass

        out = torch.zeros(8, device=device)
        w = torch.nn.Parameter(torch.ones(8, device=device))
        v = Weight(torch.full((8,), 2.0, device=device))

        @no_graph
        def eager(a, b, dst):
            dst.copy_(a * b)

        with torch.no_grad():
            self.warmup(lambda: eager(w, v, out))
            graph = BreakableCUDAGraph()
            with breakable_graph(graph):
                eager(w, v, out)
            w.fill_(3)
            graph.replay()
        self.assertEqual(out, torch.full_like(out, 6))

    @parametrize("grad_mode", [False, True])
    @parametrize("src_device", ["cuda", "cpu"])
    def test_differentiable_break_rejected(self, device, grad_mode, src_device):
        x = torch.ones(8, device=src_device, requires_grad=True)
        out = torch.empty(8, device=device)

        @no_graph
        def eager(src, *, dst):
            dst.copy_(src.detach() * 2)

        def fn():
            eager(x, dst=out)

        with torch.set_grad_enabled(grad_mode):
            self.warmup(fn)
            graph = BreakableCUDAGraph()
            if grad_mode:
                with self.assertRaisesRegex(RuntimeError, "not differentiable"):
                    with breakable_graph(graph):
                        fn()
                self.assertNotCapturing()
                return
            with breakable_graph(graph):
                fn()
        x.data.fill_(2)
        graph.replay()
        self.assertEqual(out, torch.full_like(out, 4))

    def test_break_in_backward(self, device):
        x = torch.ones(8, device=device, requires_grad=True)
        grad = torch.ones_like(x)
        side = torch.zeros_like(x)

        @no_graph
        def eager(buf):
            buf.add_(1)

        def fn():
            x.grad = None
            out = x * 3
            out.register_hook(lambda g: eager(side))
            out.backward(grad)

        with torch.autograd.set_multithreading_enabled(False):
            self.warmup(fn)
            side.zero_()
            graph = BreakableCUDAGraph()
            with breakable_graph(graph):
                fn()
            self.assertEqual(len(graph._segments), 3)
            grad.fill_(2)
            graph.replay()
        self.assertEqual(x.grad, torch.full_like(x, 6))
        self.assertEqual(side, torch.ones_like(x))

    def test_break_in_autograd_worker_on_side_stream_rejected(self, device):
        x = torch.ones(8, device=device, requires_grad=True)
        grad = torch.ones_like(x)
        buf = torch.zeros_like(x)
        side = torch.cuda.Stream()

        @no_graph
        def eager(b):
            b.add_(1)

        def fn():
            x.grad = None
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = x * 3
                out.register_hook(lambda g: eager(buf))
            torch.cuda.current_stream().wait_stream(side)
            out.backward(grad)

        self.warmup(fn)
        with torch.autograd.set_multithreading_enabled(True):
            with self.assertRaisesRegex(RuntimeError, "from a thread that did not"):
                with breakable_graph(BreakableCUDAGraph()):
                    fn()
        self.assertNotCapturing()

    def test_break_on_side_stream_rejected(self, device):
        x = torch.ones(8, device=device)
        side = torch.cuda.Stream()
        self.warmup(lambda: x.add_(1))
        graph = BreakableCUDAGraph()
        with self.assertRaisesRegex(RuntimeError, "on the breakable_graph capture"):
            with breakable_graph(graph):
                x.add_(1)
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    force_no_graph()
        self.assertNotCapturing()
        graph.reset()
        with breakable_graph(graph):
            x.add_(1)
        x.zero_()
        graph.replay()
        self.assertEqual(x, torch.ones_like(x))

    def test_context_copied_during_capture(self, device):
        x = torch.ones(8, device=device)
        self.warmup(lambda: x.add_(1))

        @no_graph
        def eager(buf):
            buf.mul_(2)

        with breakable_graph(BreakableCUDAGraph()):
            copied = contextvars.copy_context()
        # After the capture ends, the copied context sees no capture.
        self.assertFalse(copied.run(_is_in_breakable_graph))
        x.fill_(1)
        copied.run(eager, x)
        self.assertEqual(x, torch.full_like(x, 2))

    def test_on_capture_calling_a_break(self, device):
        x = torch.ones(8, device=device)
        calls = []

        @no_graph
        def inner():
            calls.append("inner")

        @no_graph(on_capture=lambda buf: inner())
        def outer(buf):
            buf.mul_(2)

        self.warmup(lambda: outer(x))
        calls.clear()
        graph = BreakableCUDAGraph()
        with breakable_graph(graph):
            outer(x)
        # Called directly at capture, not recorded for replay.
        self.assertEqual(calls, ["inner"])
        self.assertEqual(len(graph._segments), 3)
        calls.clear()
        x.fill_(1)
        graph.replay()
        self.assertEqual(calls, [])
        self.assertEqual(x, torch.full_like(x, 2))

    def test_callables_without_qualname(self, device):
        x = torch.ones(8, device=device)

        def scale(factor, buf):
            buf.mul_(factor)

        fn = functools.partial(scale, 3)
        eager = no_graph(fn)
        self.warmup(lambda: eager(x))
        graph = BreakableCUDAGraph()
        logger = Mock()
        with (
            patch.object(breakable_graphs, "_debug_logger", return_value=logger),
            patch.object(breakable_graphs, "_ensure_gpu_trace"),
        ):
            with breakable_graph(graph):
                eager(x)
        logger.debug.assert_any_call("graph break at %s", repr(fn))
        x.fill_(1)
        graph.replay()
        self.assertEqual(x, torch.full_like(x, 3))

        # functools.wraps exposes the inner signature; the call binds to the
        # wrapper's.
        @functools.wraps(scale)
        def triple(buf):
            scale(3, buf)

        eager = no_graph(triple)
        with breakable_graph(BreakableCUDAGraph()):
            eager(x)

        bad = no_graph(functools.partial(scale, 2), on_capture=functools.partial(len))
        with self.assertRaisesRegex(TypeError, "partial.*must return None"):
            with breakable_graph(BreakableCUDAGraph()):
                bad(x)


instantiate_parametrized_tests(TestBreakableGraphAPI)
instantiate_device_type_tests(TestBreakableCUDAGraph, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
