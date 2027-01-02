# Owner(s): ["module: inductor"]
"""Tests for user-annotated stream support in Inductor.

This module tests the infrastructure for supporting user-annotated CUDA stream
assignments on nodes, including stream utilities, event management, and codegen.
"""

from __future__ import annotations

import ast
import re
import unittest
import unittest.mock
from types import SimpleNamespace

import torch
import torch._inductor.config as inductor_config
import torch._inductor.metrics
from torch._dynamo.testing import CompileCounterWithBackend, extract_graph, normalize_gm
from torch._inductor.codegen.cuda.device_op_overrides import CUDADeviceOpOverrides
from torch._inductor.codegen.wrapper import (
    EnterCudaStreamContextLine,
    EnterDeviceContextManagerWithStreamInfoLine,
    ExitCudaStreamContextLine,
    ExitDeviceContextManagerWithStreamInfoLine,
    PythonWrapperCodegen,
    SubgraphPythonWrapperCodegen,
)
from torch._inductor.codegen.xpu.device_op_overrides import XPUDeviceOpOverrides
from torch._inductor.stream_constants import (
    DEFAULT_STREAM,
    DEFAULT_STREAM_IDX,
    STREAM_NAME_TEMPLATE,
)
from torch._inductor.stream_utils import get_raw_stream_name, get_stream_name
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import IndentedBuffer, run_and_get_code
from torch._inductor.virtualized import V
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import SM90OrLater, TEST_CUDA
from torch.testing._internal.common_utils import (
    get_cycles_per_ms,
    instantiate_parametrized_tests,
    parametrize,
    skipIfXpu,
    TEST_WITH_ROCM,
    TEST_XPU,
    xfailIfNoAcceleratorTriton,
)
from torch.testing._internal.common_xpu import Xe2_Or_Later
from torch.testing._internal.inductor_utils import GPU_TYPE


TEST_GPU = TEST_CUDA or TEST_XPU
# Device module for the detected accelerator (torch.cuda or torch.xpu), so tests
# can drive stream/event APIs generically instead of hardcoding torch.cuda.
device_module = torch.get_device_module(GPU_TYPE)


def _extract_wrapper_body(code):
    """Extract and normalize the call method body from generated wrapper code.

    Strips noise (comments, assert_size_stride, del statements, args.clear())
    and normalizes triton kernel names, leaving just structural code:
    stream declarations, context switches, event ops, kernel calls, buffer allocations.
    """
    lines = code.split("\n")

    # Find the call function body
    call_start = None
    call_indent = 0
    for i, line in enumerate(lines):
        if "def call(" in line:
            call_indent = len(line) - len(line.lstrip())
            call_start = i + 1
            break

    if call_start is None:
        return ""

    # Extract body until next definition at same indent level or end
    body_lines = []
    for i in range(call_start, len(lines)):
        line = lines[i]
        stripped = line.strip()
        if stripped:
            current_indent = len(line) - len(line.lstrip())
            if current_indent <= call_indent:
                break
        body_lines.append(line)

    # Filter out noise
    filtered = []
    for line in body_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            continue
        if "assert_size_stride" in stripped:
            continue
        if stripped.startswith("del "):
            continue
        if "args.clear()" in stripped:
            continue
        # Strip inline comments (e.g., "# reuse")
        line = re.sub(r"\s+#\s.*", "", line)
        if not line.strip():
            continue
        filtered.append(line)

    if not filtered:
        return ""

    # Dedent
    min_indent = min(
        len(line) - len(line.lstrip()) for line in filtered if line.strip()
    )
    dedented = [line[min_indent:] for line in filtered]
    body = "\n".join(dedented)

    # Normalize triton kernel names
    body = re.sub(r"triton_\w+", "triton_kernel", body)

    return body


def _count_generated_stream_contexts(code):
    return len(re.findall(r"(?m)^\s*with (?:default_stream|stream\d+):", code))


def _kernel_stream_contexts(code, kernel_name):
    """Enclosing `with <stream>:` line (or None) of each launch of kernel_name in call()."""
    ctx = None
    contexts = []
    for line in code[code.find("def call(") :].split("\n"):
        match = re.match(r"\s*(with (?:default_stream|stream\d+)):", line)
        if match:
            ctx = match.group(1)
        if kernel_name in line and ".run(" in line:
            contexts.append(ctx)
    return contexts


class TestStreamUtils(InductorTestCase):
    """Tests for stream_utils module."""

    def test_constants(self):
        """Test stream utility constants are defined correctly."""
        self.assertEqual(DEFAULT_STREAM, "default_stream")
        self.assertEqual(DEFAULT_STREAM_IDX, 0)
        self.assertEqual(STREAM_NAME_TEMPLATE, "stream{stream_idx:d}")

    def test_get_stream_name_default(self):
        """Test get_stream_name returns default stream for index 0."""
        self.assertEqual(get_stream_name(0), DEFAULT_STREAM)

    def test_get_stream_name_side_streams(self):
        """Test get_stream_name returns formatted names for side streams."""
        self.assertEqual(get_stream_name(1), "stream1")
        self.assertEqual(get_stream_name(2), "stream2")
        self.assertEqual(get_stream_name(10), "stream10")

    def test_get_raw_stream_name(self):
        self.assertEqual(get_raw_stream_name(0), "raw_stream0")
        self.assertEqual(get_raw_stream_name(1), "raw_stream1")

    def test_get_stream_name_cached(self):
        """Test that get_stream_name results are cached."""
        # Call twice and verify we get the same object (cached)
        name1 = get_stream_name(5)
        name2 = get_stream_name(5)
        self.assertIs(name1, name2)


class TestWrapperCodegenStreams(InductorTestCase):
    """Tests for stream-related wrapper codegen classes."""

    def test_enter_device_context_with_stream_info(self):
        """Test EnterDeviceContextManagerWithStreamInfoLine has num_streams param."""
        line = EnterDeviceContextManagerWithStreamInfoLine(
            device_idx=0,
            last_seen_device_guard_index=None,
            num_streams=4,
        )
        self.assertEqual(line.num_streams, 4)
        self.assertEqual(line.device_idx, 0)

    def test_exit_device_context_with_stream_info(self):
        """Test ExitDeviceContextManagerWithStreamInfoLine has num_streams param."""
        line = ExitDeviceContextManagerWithStreamInfoLine(num_streams=4)
        self.assertEqual(line.num_streams, 4)

    def test_enter_cuda_stream_context(self):
        """Test EnterCudaStreamContextLine creation."""
        line = EnterCudaStreamContextLine(stream_idx=1)
        self.assertEqual(line.stream_idx, 1)

    def test_exit_cuda_stream_context(self):
        """Test ExitCudaStreamContextLine creation."""
        line = ExitCudaStreamContextLine()
        self.assertIsNotNone(line)


class TestStreamCodegen(InductorTestCase):
    """End-to-end tests for stream code generation."""

    def test_enter_cuda_stream_context_codegen(self):
        """Test code generation for entering a CUDA stream context."""
        code = IndentedBuffer()
        code.writeline("def call(args):")
        code.do_indent()
        code.do_indent()  # Simulate being inside device guard

        line = EnterCudaStreamContextLine(stream_idx=1)
        line.codegen(code)

        generated = code.getvalue()
        # Should have stream context
        self.assertIn("with stream1", generated)

    def test_stream_codegen_uses_device_ops(self):
        cases = [
            (
                "cuda",
                CUDADeviceOpOverrides(),
                """\
with torch.cuda._DeviceGuard(0):
    torch._C._cuda_setDevice(0)
    default_stream = torch.cuda.current_stream()
    stream1 = _get_stream_by_index(3)
    with stream1:
""",
            ),
            (
                "xpu",
                XPUDeviceOpOverrides(),
                """\
with torch.xpu._DeviceGuard(0):
    torch._C._xpu_setDevice(0)
    default_stream = torch.xpu.current_stream()
    stream1 = _get_stream_by_index(3)
    with stream1:
""",
            ),
        ]

        for device, device_ops, expected in cases:
            with self.subTest(device=device):
                graph = SimpleNamespace(
                    cpp_wrapper=False,
                    device_ops=device_ops,
                    device_type=device,
                )

                code = IndentedBuffer()
                with V.set_graph_handler(graph):
                    EnterDeviceContextManagerWithStreamInfoLine(
                        device_idx=0,
                        last_seen_device_guard_index=None,
                        num_streams=2,
                        stream_idx_to_user_obj_idx={1: 3},
                    ).codegen(code)
                    EnterCudaStreamContextLine(stream_idx=1).codegen(code)

                self.assertEqual(code.getvalue(), expected)

    def test_device_exchange_codegen_uses_device_ops(self):
        for device, device_ops in (
            ("cuda", CUDADeviceOpOverrides()),
            ("xpu", XPUDeviceOpOverrides()),
        ):
            with self.subTest(device=device):
                graph = SimpleNamespace(
                    cpp_wrapper=False, device_ops=device_ops, device_type=device
                )
                code = IndentedBuffer()
                with V.set_graph_handler(graph):
                    EnterDeviceContextManagerWithStreamInfoLine(
                        device_idx=0,
                        last_seen_device_guard_index=None,
                        prev_device_var="_prev_device_0",
                        num_streams=1,
                    ).codegen(code)
                    code.writeline("body()")
                    ExitDeviceContextManagerWithStreamInfoLine(
                        prev_device_var="_prev_device_0"
                    ).codegen(code)

                self.assertEqual(
                    code.getvalue(),
                    f"""\
_prev_device_0 = _exchange_device(0)
try:
    torch._C._{device}_setDevice(0)
    default_stream = torch.{device}.current_stream()
    body()
finally:
    _maybe_exchange_device(_prev_device_0)
""",
                )

    def test_subgraph_raw_stream_uses_device_ops_stream_handle(self):
        cases = [
            ("cuda", CUDADeviceOpOverrides(), "stream1_raw = stream1.native_handle\n"),
            ("xpu", XPUDeviceOpOverrides(), "stream1_raw = stream1.native_handle\n"),
        ]

        for device, device_ops, expected in cases:
            with self.subTest(device=device):
                code = IndentedBuffer()
                graph = SimpleNamespace(
                    device_ops=device_ops,
                    scheduler=SimpleNamespace(current_stream_name="stream1"),
                )
                wrapper = SimpleNamespace(
                    write_triton_header_once=lambda: None,
                    writeline=code.writeline,
                )

                with V.set_graph_handler(graph):
                    name = SubgraphPythonWrapperCodegen._write_get_raw_stream(
                        wrapper, device_idx=0
                    )

                self.assertEqual(name, "stream1_raw")
                self.assertEqual(code.getvalue(), expected)

    def test_exit_cuda_stream_context_codegen(self):
        """Test code generation for exiting a CUDA stream context."""
        code = IndentedBuffer()
        code.do_indent()

        line = ExitCudaStreamContextLine()
        line.codegen(code)

        # The exit just unindents, verify no error
        self.assertIsNotNone(code.getvalue())

    def test_default_stream_setup_only_once_per_device(self):
        """default_stream capture should only run once per device entry."""
        from torch._inductor.codegen.wrapper import (
            EnterDeviceContextManagerWithStreamInfoLine,
        )

        last_device = None
        stream_map = {1: 10}

        def make_line(device_idx):
            nonlocal last_device
            setup = last_device != device_idx
            last_device = device_idx
            return EnterDeviceContextManagerWithStreamInfoLine(
                device_idx=device_idx,
                last_seen_device_guard_index=None,
                num_streams=2,
                stream_idx_to_user_obj_idx=stream_map,
                setup_stream_cache=setup,
            )

        self.assertTrue(make_line(0).setup_stream_cache)
        self.assertFalse(make_line(0).setup_stream_cache)
        self.assertTrue(make_line(1).setup_stream_cache)
        self.assertTrue(make_line(0).setup_stream_cache)

    @unittest.skipIf(not TEST_GPU, "requires GPU")
    @xfailIfNoAcceleratorTriton
    def test_generated_code_uses_get_stream_by_index(self):
        """Generated inductor code should use _get_stream_by_index."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = torch.Stream(device=GPU_TYPE)
            with s:
                return x + 1

        x = torch.ones(4, 4, device=GPU_TYPE)
        # fn's side stream does not wait for the default stream that produced x.
        torch.accelerator.synchronize()
        result, code = run_and_get_code(torch.compile(fn), x)
        FileCheck().check("_get_stream_by_index").run(code[0])
        expected = fn(x)
        torch.accelerator.synchronize()
        torch.testing.assert_close(result, expected)


@unittest.skipIf(not TEST_GPU, "requires GPU")
@xfailIfNoAcceleratorTriton
class TestUserStreamCompile(InductorTestCase):
    """End-to-end tests for torch.compile with user stream contexts."""

    @unittest.skipUnless(TEST_CUDA, "requires CUDA")
    def test_reused_subgraph_stream(self):
        seen = []

        @torch.library.custom_op("stream_test::observe_stream", mutates_args=())
        def observe(x: torch.Tensor) -> torch.Tensor:
            seen.append(torch.cuda.current_stream().cuda_stream)
            return x.sin()

        @observe.register_fake
        def _(x):
            return torch.empty_like(x)

        @torch.compiler.nested_compile_region
        def region(x):
            return observe(x)

        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()

        def fn(x):
            s1.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s1):
                y = region(x)
            s2.wait_stream(s1)
            with torch.cuda.stream(s2):
                z = region(y)
            torch.cuda.current_stream().wait_stream(s2)
            return y, z

        x = torch.randn(128, device="cuda")
        y, z = torch.compile(fn, fullgraph=True)(x)
        self.assertEqual(seen, [s1.cuda_stream, s2.cuda_stream])
        self.assertEqual((y, z), (x.sin(), x.sin().sin()))

    def test_backward_streams_weak_only_input(self):
        # The backward stream syncs read saved activations only as control_deps
        # ordering deps, which memory planning used to reject.
        def model(x, y):
            stream_1 = torch.Stream(device=GPU_TYPE)
            stream_2 = torch.Stream(device=GPU_TYPE)
            current = device_module.current_stream()
            stream_1.wait_stream(current)
            stream_2.wait_stream(current)
            with stream_1:
                output_1 = 2 * x + y
            with stream_2:
                output_2 = 2 * x + y
            current.wait_stream(stream_2)
            return output_1, output_2

        compiled_model = torch.compile(model, backend="inductor", fullgraph=True)
        x = torch.ones((2, 2), device=GPU_TYPE, requires_grad=True)
        y = torch.ones((2, 2), device=GPU_TYPE, requires_grad=True)
        _, output = compiled_model(x, y)
        output.sum().backward()

        self.assertEqual(x.grad, torch.full((2, 2), 2.0, device=GPU_TYPE))
        self.assertEqual(y.grad, torch.ones((2, 2), device=GPU_TYPE))

    def test_compile_with_user_stream_context(self):
        """Test that user code with stream context compiles and runs correctly."""
        from torch._inductor.utils import run_and_get_code

        def fn(x, y):
            # Create a side stream
            s = device_module.Stream()
            # Perform operation on default stream
            z = x + y
            # Order the side stream after the default-stream producer before reading z.
            s.wait_stream(device_module.current_stream())
            # Perform operation on side stream
            with device_module.stream(s):
                w = z * 2
            # Synchronize before using result
            s.synchronize()
            return w + 1

        x = torch.randn(1024, device=GPU_TYPE)
        y = torch.randn(1024, device=GPU_TYPE)

        # Get expected result from eager execution
        expected = fn(x, y)

        # Compile and run
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x, y)

        # Verify correctness
        self.assertEqual(result, expected)

        # Verify generated code contains stream handling and synchronize survives
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 1)
        self.assertIn("synchronize_stream", code)

    @unittest.skipIf(
        not TEST_GPU or device_module.device_count() < 2,
        "requires at least two GPU devices",
    )
    def test_raw_stream_name_does_not_clobber_user_stream_on_gpu_1(self):
        from torch._inductor.utils import run_and_get_code

        device = torch.device(f"{GPU_TYPE}:1")
        aux = device_module.Stream(device=device)
        ev0 = device_module.Event()
        ev1 = device_module.Event()

        def fn(x, w):
            ev0.record()
            with device_module.stream(aux):
                ev0.wait()
                a = torch.mm(x, w)
                ev1.record()

            ev1.wait()
            c = (a.sin() * a.cos() + 0.1).relu()

            with device_module.stream(aux):
                d = torch.mm(c, w.t())

            return d

        x = torch.randn(64, 128, device=device)
        w = torch.randn(128, 64, device=device)

        expected = fn(x, w)
        device_module.synchronize()

        actual, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x, w)
        device_module.synchronize()

        self.assertEqual(actual, expected)
        self.assertIn("stream1 = _get_stream_by_index", code)
        self.assertIn("raw_stream1 = get_raw_stream(1)", code)
        self.assertNotRegex(code, r"(?m)^\s*stream1 = get_raw_stream\(1\)")

    def test_compile_preserves_stream_semantics(self):
        """Test that compiled code preserves stream execution semantics."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()
            # Work on default stream
            a = x * 2
            # Work on side stream
            with device_module.stream(s):
                b = x * 3
            s.synchronize()
            return a + b

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify stream context and synchronize survive
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 1)
        self.assertIn("synchronize_stream", code)

    @inductor_config.patch({"triton.autotune_at_compile_time": True})
    def test_user_stream_context_autotune_at_compile_time(self):
        def fn(x):
            s = device_module.Stream()
            s.wait_stream(device_module.current_stream())
            with device_module.stream(s):
                y = x * 3
            device_module.current_stream().wait_stream(s)
            return x * 2 + y

        from torch._inductor.utils import run_and_get_code

        blocks = []
        run_block = PythonWrapperCodegen.generate_and_run_autotune_block

        def spy(self):
            blocks.append(self.kernel_autotune_calls.getvalue())
            return run_block(self)

        x = torch.randn(1024, device=GPU_TYPE)
        with unittest.mock.patch.object(
            PythonWrapperCodegen, "generate_and_run_autotune_block", spy
        ):
            result, (code,) = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(result, fn(x))
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 1)
        self.assertIn("raw_stream = get_raw_stream(", "".join(blocks))

    def test_multiple_stream_contexts(self):
        """Test compilation with multiple stream context switches."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()

            a = x + 1  # default stream

            with device_module.stream(s1):
                b = x * 2  # stream 1

            with device_module.stream(s2):
                c = x * 3  # stream 2

            s1.synchronize()
            s2.synchronize()
            return a + b + c

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify stream contexts and synchronization survive
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 1)
        self.assertIn("synchronize_stream", code)

    def test_nested_stream_contexts(self):
        """Test compilation with nested stream contexts."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()

            with device_module.stream(s1):
                a = x * 2
                with device_module.stream(s2):
                    b = x * 3
                c = a + 1  # back on s1

            s1.synchronize()
            s2.synchronize()
            return a + b + c

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify nested stream contexts and synchronization survive
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 1)
        self.assertIn("synchronize_stream", code)

    def test_stream_context_with_data_dependency(self):
        """Test stream contexts with data flowing between streams."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()

            # Compute on default stream
            a = x * 2

            # Use result on side stream
            s.wait_stream(device_module.current_stream())
            with device_module.stream(s):
                b = a + 1  # depends on 'a' from default stream

            s.synchronize()
            return b

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify stream context and synchronize survive
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 1)
        self.assertIn("synchronize_stream", code)

    def test_event_record_and_wait(self):
        """Test compilation with explicit event record and wait."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()
            event = device_module.Event()

            # Compute on default stream
            a = x * 2
            # Record event on default stream
            event.record()

            with device_module.stream(s):
                # Wait for event before using 'a'
                event.wait()
                b = a + 1

            s.synchronize()
            return b

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify event operations survive compilation as custom ops
        self.assertIn("record_event", code)
        self.assertIn("wait_event", code)

    def test_event_record_on_stream(self):
        """Test event recording on a specific stream."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            event = device_module.Event()

            with device_module.stream(s1):
                a = x * 2
                # Record on s1
                event.record(s1)

            with device_module.stream(s2):
                # Wait for s1's work before proceeding
                event.wait(s2)
                b = a + 1

            s1.synchronize()
            s2.synchronize()
            return b

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify event operations survive compilation as custom ops
        self.assertIn("record_event", code)
        self.assertIn("wait_event", code)

    def test_multiple_events_multiple_streams(self):
        """Test multiple events synchronizing multiple streams."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            event1 = device_module.Event()
            event2 = device_module.Event()

            # Work on s1
            with device_module.stream(s1):
                a = x * 2
                event1.record(s1)

            # Work on s2, depends on s1
            with device_module.stream(s2):
                event1.wait(s2)
                b = a + 1
                event2.record(s2)

            # Back to default stream, wait for s2
            event2.wait()
            c = b + x

            s1.synchronize()
            s2.synchronize()
            return c

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify multiple events and streams survive as custom ops
        self.assertGreaterEqual(code.count("record_event"), 2)
        self.assertGreaterEqual(code.count("wait_event"), 2)

    def test_event_wait_without_record(self):
        """Test that waiting on unrecorded event works (no-op)."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()
            event = device_module.Event()

            # Record the event first
            event.record()

            with device_module.stream(s):
                # Wait is valid after record
                event.wait()
                a = x * 2

            s.synchronize()
            return a

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify event operations survive compilation as custom ops
        self.assertIn("record_event", code)
        self.assertIn("wait_event", code)

    def test_stream_wait_event(self):
        """Test stream.wait_event() method."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()
            event = device_module.Event()

            a = x * 2
            event.record()

            # Use stream.wait_event instead of event.wait
            s.wait_event(event)
            with device_module.stream(s):
                b = a + 1

            s.synchronize()
            return b

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify stream.wait_event survives compilation as custom op
        self.assertIn("wait_event", code)

    def test_bidirectional_stream_sync(self):
        """Test bidirectional synchronization between streams."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            event_s1 = device_module.Event()
            event_s2 = device_module.Event()

            # s1 does work
            with device_module.stream(s1):
                a = x * 2
                event_s1.record(s1)

            # s2 waits for s1, does work, signals back
            with device_module.stream(s2):
                event_s1.wait(s2)
                b = a + 1
                event_s2.record(s2)

            # s1 waits for s2
            with device_module.stream(s1):
                event_s2.wait(s1)
                c = b * 2

            s1.synchronize()
            s2.synchronize()
            return c

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify bidirectional sync - multiple records and waits as custom ops
        self.assertGreaterEqual(code.count("record_event"), 2)
        self.assertGreaterEqual(code.count("wait_event"), 2)

    def test_three_streams_pipeline(self):
        """Test pipeline pattern with three streams."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            s3 = device_module.Stream()
            e1 = device_module.Event()
            e2 = device_module.Event()

            # Stage 1 on s1
            with device_module.stream(s1):
                a = x * 2
                e1.record(s1)

            # Stage 2 on s2, depends on s1
            with device_module.stream(s2):
                e1.wait(s2)
                b = a + 1
                e2.record(s2)

            # Stage 3 on s3, depends on s2
            with device_module.stream(s3):
                e2.wait(s3)
                c = b * 3

            s1.synchronize()
            s2.synchronize()
            s3.synchronize()
            return c

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify three-stage pipeline with 3 streams
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 3)
        self.assertGreaterEqual(code.count("record_event"), 2)
        self.assertGreaterEqual(code.count("wait_event"), 2)

    def test_parallel_streams_join(self):
        """Test parallel work on multiple streams joining at the end."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            s3 = device_module.Stream()
            e1 = device_module.Event()
            e2 = device_module.Event()
            e3 = device_module.Event()

            # Parallel work on three streams
            with device_module.stream(s1):
                a = x * 2
                e1.record(s1)

            with device_module.stream(s2):
                b = x * 3
                e2.record(s2)

            with device_module.stream(s3):
                c = x * 4
                e3.record(s3)

            # Join all results on default stream
            e1.wait()
            e2.wait()
            e3.wait()
            result = a + b + c

            s1.synchronize()
            s2.synchronize()
            s3.synchronize()
            return result

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify parallel streams joining
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 3)
        self.assertGreaterEqual(code.count("record_event"), 3)
        self.assertGreaterEqual(code.count("wait_event"), 3)

    def test_fan_out_fan_in(self):
        """Test fan-out from one stream to multiple, then fan-in."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            e_start = device_module.Event()
            e1 = device_module.Event()
            e2 = device_module.Event()

            # Initial work on default stream
            a = x * 2
            e_start.record()

            # Fan out to s1 and s2
            with device_module.stream(s1):
                e_start.wait(s1)
                b = a + 1
                e1.record(s1)

            with device_module.stream(s2):
                e_start.wait(s2)
                c = a + 2
                e2.record(s2)

            # Fan in on default stream
            e1.wait()
            e2.wait()
            result = b + c

            s1.synchronize()
            s2.synchronize()
            return result

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify fan-out/fan-in pattern
        self.assertGreaterEqual(code.count("record_event"), 3)
        self.assertGreaterEqual(code.count("wait_event"), 4)

    def test_four_streams_diamond(self):
        """Test diamond pattern: one start, two parallel, one end."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            s3 = device_module.Stream()
            e_start = device_module.Event()
            e1 = device_module.Event()
            e2 = device_module.Event()

            # Start on default stream
            a = x + 1
            e_start.record()

            # Parallel branches on s1 and s2
            with device_module.stream(s1):
                e_start.wait(s1)
                b = a * 2
                e1.record(s1)

            with device_module.stream(s2):
                e_start.wait(s2)
                c = a * 3
                e2.record(s2)

            # Join on s3
            with device_module.stream(s3):
                e1.wait(s3)
                e2.wait(s3)
                d = b + c

            s1.synchronize()
            s2.synchronize()
            s3.synchronize()
            return d

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify diamond pattern
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 3)
        self.assertGreaterEqual(code.count("record_event"), 3)
        self.assertGreaterEqual(code.count("wait_event"), 4)

    def test_stream_reuse_across_iterations(self):
        """Test that streams can be reused across loop iterations."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()
            event = device_module.Event()
            result = x

            for _ in range(3):
                with device_module.stream(s):
                    result = result * 2
                    event.record(s)
                event.wait()

            s.synchronize()
            return result

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify stream reuse in loop — events survive compilation
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 1)
        self.assertIn("record_event", code)
        self.assertIn("wait_event", code)

    def test_no_fusion_across_streams(self):
        """Test that operations on different streams are not fused together."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            e1 = device_module.Event()
            e2 = device_module.Event()

            # These could be fused if on same stream, but should NOT be fused
            # since they're on different streams
            with device_module.stream(s1):
                # Multiple pointwise ops that would normally fuse
                a = x * 2
                b = a + 1
                c = b * 3
                e1.record(s1)

            with device_module.stream(s2):
                # Another set of pointwise ops
                d = x * 4
                e = d + 2
                f = e * 5
                e2.record(s2)

            e1.wait()
            e2.wait()
            return c + f

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        torch._inductor.metrics.reset()
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # 3 kernels: s1 pointwise, s2 pointwise, and the final add on
        # the default stream (which is a third stream context).
        self.assertEqual(torch._inductor.metrics.generated_kernel_count, 3)

    def test_no_fusion_across_streams_with_dependency(self):
        """Test no fusion when there's a data dependency across streams."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()
            event = device_module.Event()

            # Work on default stream
            a = x * 2
            b = a + 1
            event.record()

            # Work on side stream - depends on default stream
            with device_module.stream(s):
                event.wait()
                c = b * 3  # depends on b from default stream
                d = c + 1

            s.synchronize()
            return d

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        torch._inductor.metrics.reset()
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        self.assertEqual(torch._inductor.metrics.generated_kernel_count, 2)

    def test_fusion_within_same_stream(self):
        """Test that fusion still works for operations within the same stream."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()

            with device_module.stream(s):
                # Multiple pointwise ops on same stream - should fuse
                a = x * 2
                b = a + 1
                c = b * 3
                d = c + 2

            s.synchronize()
            return d

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        torch._inductor.metrics.reset()
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # All pointwise ops on same stream should fuse into 1 kernel
        self.assertEqual(torch._inductor.metrics.generated_kernel_count, 1)

    def test_no_fusion_simple_dependency_across_streams(self):
        """Regression: a single pointwise consumed across a stream boundary must not fuse."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()

            with device_module.stream(s1):
                a = x + 1
            e = s1.record_event()
            s2.wait_event(e)
            with device_module.stream(s2):
                b = a * 2
            s1.synchronize()
            s2.synchronize()
            return b

        x = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        torch._inductor.metrics.reset()
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Must be 2 separate kernels on 2 streams, not fused into 1
        self.assertEqual(torch._inductor.metrics.generated_kernel_count, 2)

    @torch._inductor.config.patch(combo_kernels=True)
    def test_no_combo_kernel_fusion_across_streams(self):
        """Combo kernels must not group nodes on different streams."""
        from torch._inductor.utils import run_and_get_code

        def fn(x, y, z, w):
            s = device_module.Stream()
            event = device_module.Event()

            # Independent pointwise ops on different streams at the same
            # topological level — combo kernels must not merge them.
            a = x + y
            event.record()
            with device_module.stream(s):
                event.wait()
                b = z + w
            s.synchronize()
            return a, b

        x = torch.randn(1024, device=GPU_TYPE)
        y = torch.randn(1024, device=GPU_TYPE)
        z = torch.randn(1024, device=GPU_TYPE)
        w = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x, y, z, w)
        compiled_fn = torch.compile(fn)
        torch._inductor.metrics.reset()
        result, (code,) = run_and_get_code(compiled_fn, x, y, z, w)

        self.assertEqual(result, expected)
        # 2 kernels: one per stream. Without the stream-aware fix, combo
        # kernels would merge them into 1.
        self.assertEqual(torch._inductor.metrics.generated_kernel_count, 2)

    @torch._inductor.config.patch(combo_kernels=True)
    def test_combo_kernel_fusion_within_same_stream(self):
        """Combo kernels should still group independent nodes on the same stream."""
        from torch._inductor.utils import run_and_get_code

        def fn(x, y):
            s = device_module.Stream()

            with device_module.stream(s):
                # Two independent pointwise ops on the same stream — eligible
                # for combo kernel fusion.
                a = x * 2
                b = y * 3

            s.synchronize()
            return a + b

        x = torch.randn(1024, device=GPU_TYPE)
        y = torch.randn(1024, device=GPU_TYPE)

        expected = fn(x, y)
        compiled_fn = torch.compile(fn)
        torch._inductor.metrics.reset()
        result, (code,) = run_and_get_code(compiled_fn, x, y)

        self.assertEqual(result, expected)
        # With combo kernels, the two independent ops on the same stream
        # should be combined, yielding fewer kernels than without.
        self.assertLessEqual(torch._inductor.metrics.generated_kernel_count, 2)

    def test_cross_stream_stride_copy(self):
        """A contiguous copy forced by a non-contiguous slice across streams
        must run on the consumer's stream, not the producer's."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()

            s1.wait_stream(torch.accelerator.current_stream())
            with device_module.stream(s1):
                a = x + 1
                b = a[:, ::2]  # non-contiguous slice
            e = s1.record_event()
            s2.wait_event(e)
            with device_module.stream(s2):
                c = b.contiguous()
                d = c + 1
            s2.synchronize()
            return d

        x = torch.randn(64, 64, device=GPU_TYPE)

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        torch._inductor.metrics.reset()
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)
        self.assertEqual(torch._inductor.metrics.generated_kernel_count, 2)

        # Verify: s1 gets the pointwise (x+1), s2 gets the fused copy + add.
        # The contiguous copy is fused into the s2 triton kernel (which reads
        # from the s1 output buffer with strided indexing).  If the copy were
        # incorrectly placed on s1, we'd see 2 kernels on s1 instead of 1.
        wrapper = _extract_wrapper_body(code)
        lines = wrapper.split("\n")
        current_stream = None
        stream_kernels: dict[str | None, list[str]] = {}
        for line in lines:
            stripped = line.strip()
            if re.match(r"with (?:default_stream|stream\d+):", stripped):
                if "stream1" in stripped:
                    current_stream = "s1"
                elif "stream2" in stripped:
                    current_stream = "s2"
                elif "default_stream" in stripped:
                    current_stream = "default"
            elif ".run(" in stripped:
                stream_kernels.setdefault(current_stream, []).append(stripped)

        self.assertEqual(
            len(stream_kernels.get("s1", [])),
            1,
            lambda msg: f"{msg}\nExpected 1 kernel on s1, got: {stream_kernels}",
        )
        self.assertEqual(
            len(stream_kernels.get("s2", [])),
            1,
            lambda msg: f"{msg}\nExpected 1 kernel on s2, got: {stream_kernels}",
        )

    def test_no_buffer_reuse_across_streams(self):
        """Buffer produced on one stream must not be reused in-place on another."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            with device_module.stream(s1):
                a = x + 1
            e = s1.record_event()
            s2.wait_event(e)
            with device_module.stream(s2):
                b = a + 2
            s2.synchronize()
            return b

        x = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)
        self.assertEqual(result, expected)
        # The second kernel should allocate a fresh buffer, not reuse
        # the one produced on the other stream
        wrapper = _extract_wrapper_body(code)
        self.assertIn("record_event", wrapper)
        self.assertIn("wait_event", wrapper)
        self.assertNotIn("buf0; del buf0", wrapper)

    @unittest.skipIf(TEST_XPU and not Xe2_Or_Later, "torch.xpu._sleep is not supported")
    def test_no_buffer_reuse_across_streams_before_wait(self):
        """A side-stream buffer written before a wait_event must not reuse
        memory freed on the default stream, which may still be read there."""
        from torch._inductor.utils import run_and_get_code

        s1 = device_module.Stream()

        def fn(x, w, t):
            m = x.tanh() @ w
            e1 = device_module.Event()
            e1.record()
            with device_module.stream(s1):
                u = t * 0.5
                s1.wait_event(e1)
                r = m + u
                e2 = device_module.Event()
                e2.record()
            device_module.current_stream().wait_event(e2)
            return r

        x, w, t = (torch.randn(64, 64, device=GPU_TYPE) for _ in range(3))
        device_module.synchronize()
        expected = fn(x, w, t)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x, w, t)
        self.assertEqual(result, expected)
        # u must not take over buf0 (x.tanh()), which the default stream frees
        self.assertNotIn("= buf0; del buf0", _extract_wrapper_body(code))
        # Let s1 run ahead of the default stream so a shared buffer corrupts r.
        device_module._sleep(int(100 * get_cycles_per_ms(GPU_TYPE)))
        self.assertEqual(compiled_fn(x, w, t), expected)

    def test_stream_record_wait_event_not_dropped(self):
        """stream.record_event() and stream.wait_event() must survive compilation."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            with device_module.stream(s1):
                a = x + 1
            e = s1.record_event()
            s2.wait_event(e)
            with device_module.stream(s2):
                b = a * 2
            s2.synchronize()
            return b

        x = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)
        self.assertEqual(result, expected)
        self.assertIn("record_event", code)
        self.assertIn("wait_event", code)
        self.assertIn("synchronize_stream", code)

    def test_stream_synchronize_not_dropped(self):
        """stream.synchronize() must survive compilation and appear in wrapper code."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()
            with device_module.stream(s):
                a = x + 1
            s.synchronize()
            b = a * 2
            return b

        x = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)
        self.assertEqual(result, expected)
        self.assertIn("synchronize_stream", code)

    def test_stream_wait_stream_not_dropped(self):
        """stream.wait_stream() must survive compilation and appear in wrapper code."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            with device_module.stream(s1):
                a = x + 1
            s2.wait_stream(s1)
            with device_module.stream(s2):
                b = a * 2
            s2.synchronize()
            return b

        x = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)
        self.assertEqual(result, expected)
        self.assertIn("wait_stream", code)
        self.assertIn("synchronize_stream", code)

    def test_wait_stream_ordering_preserved(self):
        """wait_stream must not be reordered before the work it synchronizes."""
        from torch._inductor.utils import run_and_get_code

        side = device_module.Stream()

        def fn(x):
            a = x * 2
            side.wait_stream(device_module.current_stream())
            with device_module.stream(side):
                b = a + 1
            device_module.current_stream().wait_stream(side)
            return b

        x = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)
        self.assertEqual(result, expected)

        # Both wait_stream calls must survive
        self.assertIn("wait_stream", code)

        # The first wait_stream(1, 0) must appear AFTER the mul kernel,
        # not before it. Find positions in the generated code.
        mul_pos = code.find("fused_mul")
        wait_1_0_pos = code.find("wait_stream.default(1, 0)")
        wait_0_1_pos = code.find("wait_stream.default(0, 1)")
        self.assertGreater(mul_pos, -1, "mul kernel not found in code")
        self.assertGreater(wait_1_0_pos, -1, "wait_stream(1, 0) not found")
        self.assertGreater(wait_0_1_pos, -1, "wait_stream(0, 1) not found")
        # wait_stream(1, 0) must come after mul (side waits for default's work)
        self.assertGreater(wait_1_0_pos, mul_pos)
        # wait_stream(0, 1) must come after wait_stream(1, 0)
        self.assertGreater(wait_0_1_pos, wait_1_0_pos)

    def test_wait_stream_ordering_independent_inputs(self):
        """wait_stream must order subsequent waiting-stream work even with independent inputs."""
        from torch._inductor.utils import run_and_get_code

        side = device_module.Stream()

        def fn(x, y):
            a = x * 2
            side.wait_stream(device_module.current_stream())
            with device_module.stream(side):
                b = y + 1
            device_module.current_stream().wait_stream(side)
            return a + b

        x = torch.randn(1024, device=GPU_TYPE)
        y = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x, y)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x, y)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5, rtol=1e-5))

        # Search within the call method only to avoid matching kernel
        # definitions at the top of the generated file.
        call_code = code[code.find("def call(") :]

        # wait_stream(1, 0) must come BEFORE the add kernel on stream 1.
        # This tests that even when the waiting-stream computation (y + 1)
        # uses an independent input (y), it is still ordered after wait_stream.
        wait_1_0_pos = call_code.find("wait_stream.default(1, 0)")
        wait_0_1_pos = call_code.find("wait_stream.default(0, 1)")
        self.assertGreater(wait_1_0_pos, -1, "wait_stream(1, 0) not found")
        self.assertGreater(wait_0_1_pos, -1, "wait_stream(0, 1) not found")

        # Find the stream1 add kernel call (fused_add*.run)
        add_kernel_pos = call_code.find("fused_add")
        self.assertGreater(add_kernel_pos, -1, "add kernel not found")

        # Correct ordering: wait_stream(1,0) before add kernel (on stream 1),
        # add kernel before wait_stream(0,1)
        self.assertGreater(
            add_kernel_pos,
            wait_1_0_pos,
            "add kernel (stream 1) must come after wait_stream(1, 0)",
        )
        self.assertGreater(
            wait_0_1_pos,
            add_kernel_pos,
            "wait_stream(0, 1) must come after add kernel (stream 1)",
        )

    def test_pattern_replacement_preserves_stream(self):
        """A post-grad pattern replacement (online softmax) must preserve the
        stream annotation of the intermediate nodes it introduces. Regression
        test: the pattern matcher's percolate_tags dropped the "custom" (stream)
        meta, so prepare_softmax_online landed on the default stream instead of
        the side stream it was computed on. The softmax must feed a downstream
        op (here the second matmul) so prepare_softmax_online is a non-output
        intermediate -- output nodes get correct meta via _transfer_meta and
        would not exercise the percolate_tags path."""
        from torch._inductor.utils import run_and_get_code

        def fn(q, k, v):
            s = device_module.Stream()
            e = device_module.Event()
            with device_module.stream(s):
                e.wait()
                attn = (q @ k.transpose(-2, -1)).softmax(dim=-1) @ v
            s.synchronize()
            return attn.sum()

        q = torch.randn(8, 64, 32, device=GPU_TYPE)
        k = torch.randn(8, 64, 32, device=GPU_TYPE)
        v = torch.randn(8, 64, 32, device=GPU_TYPE)
        # fn's side stream does not wait for the default stream that produced q, k, v.
        torch.accelerator.synchronize()
        expected = fn(q, k, v)
        result, (code,) = run_and_get_code(torch.compile(fn), q, k, v)
        self.assertEqual(result, expected)

        # Find the stream context the prepare_softmax_online kernel call is
        # emitted under. Without the fix it lands under default_stream; with it,
        # under the side stream. A plain FileCheck ordering is too loose here --
        # a later default_stream block would satisfy it -- so track the enclosing
        # context explicitly.
        call_body = code[code.find("def call(") :]
        ctx = None
        softmax_ctx = None
        for line in call_body.split("\n"):
            stripped = line.strip()
            if stripped.startswith(("with stream", "with default_stream")):
                ctx = stripped
            if "prepare_softmax_online" in line and ".run(" in line:
                softmax_ctx = ctx
        self.assertIsNotNone(softmax_ctx, "prepare_softmax_online kernel not found")
        self.assertTrue(
            softmax_ctx.startswith("with stream"),
            f"prepare_softmax_online must run on the side stream, got: {softmax_ctx}",
        )

    def test_codegen_structure_single_stream(self):
        """Verify wrapper structure for pointwise ops with one side stream."""
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s = device_module.Stream()
            a = x * 2
            with device_module.stream(s):
                b = x * 3
            s.synchronize()
            return a + b

        x = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x)
        counter = CompileCounterWithBackend("inductor")
        compiled_fn = torch.compile(fn, backend=counter)
        result, (code,) = run_and_get_code(compiled_fn, x)
        self.assertEqual(result, expected)

        self.assertExpectedInline(
            normalize_gm(counter.graphs[0].print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[1024]"):
        l_x_ = L_x_

        get_external_object_by_index = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(1);  get_external_object_by_index = None

        mul: "f32[1024]" = l_x_ * 2

        mul_1: "f32[1024]" = l_x_ * 3;  l_x_ = None

        synchronize_stream = torch.ops.streams.synchronize_stream(1);  synchronize_stream = None

        add: "f32[1024]" = mul + mul_1;  mul = mul_1 = None
        return (add,)
""",
        )

        wrapper_body = _extract_wrapper_body(code)
        self.assertGreaterEqual(wrapper_body.count("triton_kernel.run("), 2)
        (
            FileCheck()
            .check(f"default_stream = torch.{GPU_TYPE}.current_stream()")
            .check("stream1 = _get_stream_by_index(1)")
            .check("with stream1:")
            .check("triton_kernel.run(")
            .check("synchronize_stream")
            .check("return (")
            .run(wrapper_body)
        )

    def test_codegen_structure_pipeline(self):
        """Verify wrapper structure for two-stage matmul pipeline."""
        from torch._inductor.utils import run_and_get_code

        def fn(x, w1, w2):
            s = device_module.Stream()
            event = device_module.Event()
            a = x @ w1
            event.record()
            with device_module.stream(s):
                event.wait()
                b = a @ w2
            s.synchronize()
            return b

        x = torch.randn(32, 32, device=GPU_TYPE)
        w1 = torch.randn(32, 32, device=GPU_TYPE)
        w2 = torch.randn(32, 32, device=GPU_TYPE)
        expected = fn(x, w1, w2)
        counter = CompileCounterWithBackend("inductor")
        compiled_fn = torch.compile(fn, backend=counter)
        result, (code,) = run_and_get_code(compiled_fn, x, w1, w2)
        self.assertEqual(result, expected)

        self.assertExpectedInline(
            normalize_gm(counter.graphs[0].print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_w1_: "f32[32, 32]", L_w2_: "f32[32, 32]", L_x_: "f32[32, 32]"):
        l_w1_ = L_w1_
        l_w2_ = L_w2_
        l_x_ = L_x_

        get_external_object_by_index = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(1);  get_external_object_by_index = None

        get_external_object_by_index_1 = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(2);  get_external_object_by_index_1 = None

        matmul: "f32[32, 32]" = l_x_ @ l_w1_;  l_x_ = l_w1_ = None

        get_external_object_by_index_2 = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(0);  get_external_object_by_index_2 = None
        record_event = torch.ops.streams.record_event(2, 0);  record_event = None

        wait_event = torch.ops.streams.wait_event(2, 1);  wait_event = None

        matmul_1: "f32[32, 32]" = matmul @ l_w2_;  matmul = l_w2_ = None

        synchronize_stream = torch.ops.streams.synchronize_stream(1);  synchronize_stream = None
        return (matmul_1,)
""",
        )

        wrapper_body = _extract_wrapper_body(code)
        FileCheck().run(
            """\
# CHECK: with default_stream:
# CHECK: copy_if_misaligned
# CHECK: extern_kernels.mm(
# CHECK: record_event
# CHECK: with stream1:
# CHECK: wait_event
# CHECK: copy_if_misaligned
# CHECK: extern_kernels.mm(
# CHECK: with default_stream:
# CHECK: synchronize_stream""",
            wrapper_body,
        )

    def test_codegen_structure_three_stream_pipeline(self):
        """Verify wrapper structure for three-stage matmul pipeline."""
        from torch._inductor.utils import run_and_get_code

        def fn(x, w1, w2, w3):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            s3 = device_module.Stream()
            e1 = device_module.Event()
            e2 = device_module.Event()
            with device_module.stream(s1):
                a = x @ w1
                e1.record(s1)
            with device_module.stream(s2):
                e1.wait(s2)
                b = a @ w2
                e2.record(s2)
            with device_module.stream(s3):
                e2.wait(s3)
                c = b @ w3
            s1.synchronize()
            s2.synchronize()
            s3.synchronize()
            return c

        x = torch.randn(32, 32, device=GPU_TYPE)
        w1 = torch.randn(32, 32, device=GPU_TYPE)
        w2 = torch.randn(32, 32, device=GPU_TYPE)
        w3 = torch.randn(32, 32, device=GPU_TYPE)
        expected = fn(x, w1, w2, w3)
        counter = CompileCounterWithBackend("inductor")
        compiled_fn = torch.compile(fn, backend=counter)
        result, (code,) = run_and_get_code(compiled_fn, x, w1, w2, w3)
        self.assertEqual(result, expected)

        self.assertExpectedInline(
            normalize_gm(counter.graphs[0].print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_w1_: "f32[32, 32]", L_w2_: "f32[32, 32]", L_w3_: "f32[32, 32]", L_x_: "f32[32, 32]"):
        l_w1_ = L_w1_
        l_w2_ = L_w2_
        l_w3_ = L_w3_
        l_x_ = L_x_

        get_external_object_by_index = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(1);  get_external_object_by_index = None

        get_external_object_by_index_1 = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(2);  get_external_object_by_index_1 = None

        get_external_object_by_index_2 = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(3);  get_external_object_by_index_2 = None

        get_external_object_by_index_3 = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(4);  get_external_object_by_index_3 = None

        get_external_object_by_index_4 = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(5);  get_external_object_by_index_4 = None

        matmul: "f32[32, 32]" = l_x_ @ l_w1_;  l_x_ = l_w1_ = None

        record_event = torch.ops.streams.record_event(4, 1);  record_event = None

        wait_event = torch.ops.streams.wait_event(4, 2);  wait_event = None

        matmul_1: "f32[32, 32]" = matmul @ l_w2_;  matmul = l_w2_ = None

        record_event_1 = torch.ops.streams.record_event(5, 2);  record_event_1 = None

        wait_event_1 = torch.ops.streams.wait_event(5, 3);  wait_event_1 = None

        matmul_2: "f32[32, 32]" = matmul_1 @ l_w3_;  matmul_1 = l_w3_ = None

        synchronize_stream = torch.ops.streams.synchronize_stream(1);  synchronize_stream = None

        synchronize_stream_1 = torch.ops.streams.synchronize_stream(2);  synchronize_stream_1 = None

        synchronize_stream_2 = torch.ops.streams.synchronize_stream(3);  synchronize_stream_2 = None
        return (matmul_2,)
""",
        )

        wrapper_body = _extract_wrapper_body(code)
        FileCheck().run(
            """\
# CHECK: with stream1:
# CHECK: copy_if_misaligned
# CHECK: extern_kernels.mm(
# CHECK: record_event
# CHECK: with stream2:
# CHECK: wait_event
# CHECK: copy_if_misaligned
# CHECK: extern_kernels.mm(
# CHECK: record_event
# CHECK: with stream3:
# CHECK: wait_event
# CHECK: copy_if_misaligned
# CHECK: extern_kernels.mm(
# CHECK: with default_stream:
# CHECK: synchronize_stream
# CHECK: synchronize_stream
# CHECK: synchronize_stream""",
            wrapper_body,
        )

    def test_codegen_structure_parallel_matmuls(self):
        """Verify wrapper structure for parallel matmuls with join."""
        from torch._inductor.utils import run_and_get_code

        def fn(x, w1, w2):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            e1 = device_module.Event()
            e2 = device_module.Event()
            with device_module.stream(s1):
                a = x @ w1
                e1.record(s1)
            with device_module.stream(s2):
                b = x @ w2
                e2.record(s2)
            e1.wait()
            e2.wait()
            c = a + b
            s1.synchronize()
            s2.synchronize()
            return c

        x = torch.randn(32, 32, device=GPU_TYPE)
        w1 = torch.randn(32, 32, device=GPU_TYPE)
        w2 = torch.randn(32, 32, device=GPU_TYPE)
        expected = fn(x, w1, w2)
        counter = CompileCounterWithBackend("inductor")
        compiled_fn = torch.compile(fn, backend=counter)
        result, (code,) = run_and_get_code(compiled_fn, x, w1, w2)
        self.assertEqual(result, expected)

        self.assertExpectedInline(
            normalize_gm(counter.graphs[0].print_readable(print_output=False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_w1_: "f32[32, 32]", L_w2_: "f32[32, 32]", L_x_: "f32[32, 32]"):
        l_w1_ = L_w1_
        l_w2_ = L_w2_
        l_x_ = L_x_

        get_external_object_by_index = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(1);  get_external_object_by_index = None

        get_external_object_by_index_1 = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(2);  get_external_object_by_index_1 = None

        get_external_object_by_index_2 = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(3);  get_external_object_by_index_2 = None

        get_external_object_by_index_3 = torch__dynamo_graph_bytecode_inputs_get_external_object_by_index(4);  get_external_object_by_index_3 = None

        matmul: "f32[32, 32]" = l_x_ @ l_w1_;  l_w1_ = None

        record_event = torch.ops.streams.record_event(3, 1);  record_event = None

        matmul_1: "f32[32, 32]" = l_x_ @ l_w2_;  l_x_ = l_w2_ = None

        record_event_1 = torch.ops.streams.record_event(4, 2);  record_event_1 = None

        wait_event = torch.ops.streams.wait_event(3, 0);  wait_event = None

        wait_event_1 = torch.ops.streams.wait_event(4, 0);  wait_event_1 = None

        add: "f32[32, 32]" = matmul + matmul_1;  matmul = matmul_1 = None

        synchronize_stream = torch.ops.streams.synchronize_stream(1);  synchronize_stream = None

        synchronize_stream_1 = torch.ops.streams.synchronize_stream(2);  synchronize_stream_1 = None
        return (add,)
""",
        )

        wrapper_body = _extract_wrapper_body(code)
        FileCheck().run(
            """\
# CHECK: with stream1:
# CHECK: copy_if_misaligned
# CHECK: extern_kernels.mm(
# CHECK: record_event
# CHECK: with stream2:
# CHECK: copy_if_misaligned
# CHECK: extern_kernels.mm(
# CHECK: record_event
# CHECK: with default_stream:
# CHECK: wait_event
# CHECK: triton_kernel.run(
# CHECK: synchronize_stream
# CHECK: synchronize_stream""",
            wrapper_body,
        )

    def test_codegen_per_stream_alignment_copy_multi_stream(self):
        """Regression test for per-stream alignment fixups read by many streams.

        When an input is read on more than one stream, its ``x =
        copy_if_misaligned(x)`` rewrite must be emitted once per consuming
        stream, so every stream is ordered after its own aligned clone.  A
        single shared copy is hard to manage due to the synchronization
        requirements that would impose.

        Here ``x`` is read on both ``s1`` and ``s2`` (``w1`` only on ``s1``,
        ``w2`` only on ``s2``), so ``x`` must get two copies, one inside each
        side-stream context, both cloning the same preserved original.
        """
        from torch._inductor.utils import run_and_get_code

        def fn(x, w1, w2):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            e1 = device_module.Event()
            e2 = device_module.Event()
            with device_module.stream(s1):
                a = x @ w1
                e1.record(s1)
            with device_module.stream(s2):
                b = x @ w2
                e2.record(s2)
            e1.wait()
            e2.wait()
            c = a + b
            s1.synchronize()
            s2.synchronize()
            return c

        x = torch.randn(32, 32, device=GPU_TYPE)
        w1 = torch.randn(32, 32, device=GPU_TYPE)
        w2 = torch.randn(32, 32, device=GPU_TYPE)
        expected = fn(x, w1, w2)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x, w1, w2)
        self.assertEqual(result, expected)

        wrapper_body = _extract_wrapper_body(code)

        # x is read on two streams: it is preserved once (`<x>_orig = <x>`)
        # and cloned from that _orig inside each side-stream context, then
        # freed after its last reader.
        FileCheck().check_count("_orig = ", 1, exactly=True).run(wrapper_body)
        FileCheck().check_count("_orig)", 2, exactly=True).run(wrapper_body)
        # the clones live inside a side-stream context (not hoisted before the
        # fork): a `with stream` precedes the first clone of the original.
        FileCheck().check("with stream").check("_orig)").run(wrapper_body)
        # the preserved original is freed on the normal codegen_free path;
        # the multistream input's arg index is not stable across graphs, so
        # match the free by pattern rather than a hardcoded name.
        FileCheck().check_regex(r"del arg\d+_1_orig").run(code)

    def test_codegen_per_stream_alignment_copy_one_per_stream(self):
        """An input read multiple times on one stream gets a single copy there.

        The per-stream alignment copy should be keyed on the consuming stream,
        not on each use, so an input used several times within one
        ``torch.cuda.stream`` block is cloned once per block.

        Here ``x`` is read once on ``s1`` and twice on ``s2``, and we verify
        that there are exactly two ``copy_if_misaligned`` clones of the
        preserved original (one per stream), not three.
        """
        from torch._inductor.utils import run_and_get_code

        def fn(x, w1, w2, w3):
            s1 = device_module.Stream()
            s2 = device_module.Stream()
            e1 = device_module.Event()
            e2 = device_module.Event()
            with device_module.stream(s1):
                a = x @ w1
                e1.record(s1)
            with device_module.stream(s2):
                b = x @ w2
                c = x @ w3
                e2.record(s2)
            e1.wait()
            e2.wait()
            out = a + b + c
            s1.synchronize()
            s2.synchronize()
            return out

        x = torch.randn(32, 32, device=GPU_TYPE)
        w1 = torch.randn(32, 32, device=GPU_TYPE)
        w2 = torch.randn(32, 32, device=GPU_TYPE)
        w3 = torch.randn(32, 32, device=GPU_TYPE)
        torch.accelerator.synchronize()
        expected = fn(x, w1, w2, w3)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x, w1, w2, w3)
        self.assertEqual(result, expected)

        wrapper_body = _extract_wrapper_body(code)

        # x is read 3 times (once on s1, twice on s2) but is cloned once per
        # consuming stream, not once per use: exactly two clones (`_orig)`) of
        # the one preserved original (`_orig = `).
        FileCheck().check_count("_orig = ", 1, exactly=True).run(wrapper_body)
        FileCheck().check_count("_orig)", 2, exactly=True).run(wrapper_body)

    def test_synchronize_threads_all_prior_sync_data(self):
        """Both intermediates must be threaded through synchronize_stream."""
        import operator

        def fn(x, w1, w2):
            s1 = device_module.Stream()
            e1 = device_module.Event()
            e2 = device_module.Event()
            with device_module.stream(s1):
                a = x @ w1
                e1.record()
                b = a @ w2
                e2.record()
            s1.synchronize()
            return a.sum(), b.sum()

        x = torch.randn(32, 32, device=GPU_TYPE)
        w1 = torch.randn(32, 32, device=GPU_TYPE)
        w2 = torch.randn(32, 32, device=GPU_TYPE)
        expected = fn(x, w1, w2)
        result, _, fw_graphs, _ = extract_graph(fn, x, w1, w2)
        self.assertEqual(result, expected)

        graph = fw_graphs[0].graph
        sync_cd = None
        for node in graph.nodes:
            if (
                node.op == "call_function"
                and "control_deps" in str(node.target)
                and isinstance(node.args[1], torch.fx.Node)
                and "synchronize_stream" in node.args[1].name
            ):
                sync_cd = node
        self.assertIsNotNone(sync_cd, "no synchronize_stream control_deps node found")
        sums = [
            node
            for node in graph.nodes
            if node.op == "call_function" and node.target is torch.ops.aten.sum.default
        ]
        self.assertEqual(len(sums), 2)
        for sum_node in sums:
            inp = sum_node.args[0]
            self.assertTrue(
                inp.op == "call_function"
                and inp.target is operator.getitem
                and inp.args[0] is sync_cd,
                f"sum consumer {inp} does not route through synchronize_stream barrier",
            )

    def test_synchronize_event_threads_all_prior_sync_data(self):
        """Both intermediates must be threaded through synchronize_event."""
        import operator

        def fn(x, w1, w2):
            s = device_module.Stream()
            e0 = device_module.Event()
            e1 = device_module.Event()
            with device_module.stream(s):
                a = x @ w1
                e0.record()
                b = a @ w2
                e1.record()
            e1.synchronize()
            return a.sum(), b.sum()

        x = torch.randn(32, 32, device=GPU_TYPE)
        w1 = torch.randn(32, 32, device=GPU_TYPE)
        w2 = torch.randn(32, 32, device=GPU_TYPE)
        expected = fn(x, w1, w2)
        result, _, fw_graphs, _ = extract_graph(fn, x, w1, w2)
        self.assertEqual(result, expected)

        graph = fw_graphs[0].graph
        sync_cd = None
        for node in graph.nodes:
            if (
                node.op == "call_function"
                and "control_deps" in str(node.target)
                and isinstance(node.args[1], torch.fx.Node)
                and "synchronize_event" in node.args[1].name
            ):
                sync_cd = node
        self.assertIsNotNone(sync_cd, "no synchronize_event control_deps node found")
        sums = [
            node
            for node in graph.nodes
            if node.op == "call_function" and node.target is torch.ops.aten.sum.default
        ]
        self.assertEqual(len(sums), 2)
        for sum_node in sums:
            inp = sum_node.args[0]
            self.assertTrue(
                inp.op == "call_function"
                and inp.target is operator.getitem
                and inp.args[0] is sync_cd,
                f"sum consumer {inp} does not route through synchronize_event barrier",
            )

    @skipIfXpu(msg="intel/torch-xpu-ops/issues/5178")
    def test_barrier_deps_exclude_nodes_defined_after_sync(self):
        """A get_attr constant first used after the barrier is not a barrier dep.

        The constant is materialized at its first user, which is below the
        barrier, so listing it as a dep would make the control_deps node
        reference a value that is not yet defined.
        """

        def fn(x, w):
            s = device_module.Stream()
            with device_module.stream(s):
                a = x @ w
            s.synchronize()
            return a.sum() + torch.tensor([1.0, 2.0, 3.0], device=GPU_TYPE).sum()

        x = torch.randn(32, 32, device=GPU_TYPE)
        w = torch.randn(32, 32, device=GPU_TYPE)

        expected = fn(x, w)
        result, _, fw_graphs, _ = extract_graph(fn, x, w)
        self.assertEqual(result, expected)

        graph = fw_graphs[0].graph
        order = {node: i for i, node in enumerate(graph.nodes)}
        cds = [
            node
            for node in graph.nodes
            if node.op == "call_function" and "control_deps" in str(node.target)
        ]
        self.assertGreater(len(cds), 0, "no control_deps node found")

        # Guard against a vacuous pass. The ordering assertions below only
        # exercise the fix while a tensor constant is still materialized
        # *below* the barrier -- that is the whole failure condition. If
        # constant lifting ever hoists the constant above the sync or turns it
        # into a placeholder, the scenario stops reproducing and this test
        # would silently stop guarding the regression, so fail loudly instead.
        # Every control_deps carries its own get_attr for its subgraph, so
        # those are excluded; only real constants count.
        subgraph_attrs = {
            cd.args[1] for cd in cds if isinstance(cd.args[1], torch.fx.Node)
        }
        sync_cd = None
        for cd in cds:
            attr = cd.args[1]
            if isinstance(attr, torch.fx.Node) and "synchronize" in attr.name:
                sync_cd = cd
        self.assertIsNotNone(sync_cd, "no synchronize control_deps node found")

        constants_after_sync = [
            node
            for node in graph.nodes
            if node.op == "get_attr"
            and node not in subgraph_attrs
            and order[node] > order[sync_cd]
        ]
        self.assertTrue(
            constants_after_sync,
            "scenario no longer reproduces: no tensor constant is materialized "
            "after the synchronize barrier, so the ordering checks below cannot "
            "fail. Rework the graph so a constant is first used after the sync.",
        )

        for cd in cds:
            for dep in (*cd.args[0], *cd.args[2:]):
                if isinstance(dep, torch.fx.Node):
                    self.assertLess(
                        order[dep],
                        order[cd],
                        f"dep {dep} of {cd} is defined after it is used",
                    )

    def test_view_mutation_in_side_stream_stays_on_side_stream(self):
        # The slice_scatter nodes that functionalization synthesizes for
        # b[:, :8].mul_() are rewritten by reinplacing and must keep the side
        # stream annotation, or they race with the side stream (#205697).
        from torch._inductor.utils import run_and_get_code

        s = device_module.Stream()

        def fn(x, w1, w2):
            a = (x @ w1).clone()
            ev = device_module.Event()
            ev.record()
            with device_module.stream(s):
                s.wait_event(ev)
                b = (x @ w2).clone()
                b[:, :8].mul_(2.0).add_(0.5)
                ev2 = device_module.Event()
                ev2.record()
            a[:, 8:].add_(x[:, 8:].sin())
            device_module.current_stream().wait_event(ev2)
            return a + b, b[:, :8]

        x, w1, w2 = (torch.randn(16, 16, device=GPU_TYPE) for _ in range(3))
        compiled_fn = torch.compile(fn)
        _, (code,) = run_and_get_code(compiled_fn, x, w1, w2)
        for i in range(3):
            xi = x + i * 0.1
            expected = fn(xi, w1, w2)
            device_module.synchronize()
            actual = compiled_fn(xi, w1, w2)
            device_module.synchronize()
            self.assertEqual(actual, expected)
        # default -> side stream -> default; the bug added extra switches.
        self.assertEqual(_count_generated_stream_contexts(code), 3)

    def test_foreach_in_side_stream_stays_on_side_stream(self):
        # Foreach kernels are grouped before stream assignment and must still
        # run on the side stream (#205704).
        from torch._inductor.utils import run_and_get_code

        s = device_module.Stream()

        def fn(a, b, c, d):
            x = a @ b
            ev = device_module.Event()
            ev.record()
            with device_module.stream(s):
                s.wait_event(ev)
                t1, t2 = (c @ d).clone(), (c + d).clone()
                torch._foreach_mul_([t1, t2], 2.0)
                torch._foreach_add_([t1, t2], 0.5)
                ev2 = device_module.Event()
                ev2.record()
            device_module.current_stream().wait_event(ev2)
            return x + t1 + t2

        args = [torch.randn(16, 16, device=GPU_TYPE) for _ in range(4)]
        expected = fn(*args)
        device_module.synchronize()
        actual, (code,) = run_and_get_code(torch.compile(fn), *args)
        device_module.synchronize()
        self.assertEqual(actual, expected)

        # Small inputs rarely expose the race in the output, so check where the
        # foreach kernels are emitted: under the side stream, not default_stream.
        contexts = _kernel_stream_contexts(code, "triton_for_fused")
        self.assertTrue(contexts, "no foreach kernel launch found")
        for ctx in contexts:
            self.assertTrue(
                ctx is not None and ctx.startswith("with stream"),
                f"foreach kernel must run on the side stream, got: {ctx}",
            )


@unittest.skipUnless(TEST_CUDA, "requires CUDA")
@xfailIfNoAcceleratorTriton
class TestStreamOrderingStress(InductorTestCase):
    """Stress tests verifying that interleaved event record/wait ops
    produce correct ordering under compilation.  Each test uses large
    matmuls so there is real GPU work, and repeats many iterations so
    that race conditions (if ordering is wrong) surface reliably."""

    N = 4096  # matrix size — big enough for real GPU work
    ITERS = 20  # repetitions per test

    def _check_compiled_matches_eager(self, fn, *args):
        """Run fn eagerly and compiled, assert results match over ITERS runs."""
        compiled_fn = torch.compile(fn)
        for _ in range(self.ITERS):
            expected = fn(*args)
            actual = compiled_fn(*args)
            # Full device sync as a safety net to ensure all stream work
            # is visible before comparing results.
            torch.cuda.synchronize()
            if not isinstance(expected, (tuple, list)):
                expected, actual = [expected], [actual]
            for e, a in zip(expected, actual):
                self.assertEqual(a, e)

    @staticmethod
    def _heavy_matmul_chain(x, w, depth=8):
        """Chain of matmuls to create substantial GPU work (~ms).
        Used to widen the race window between streams so that missing
        synchronization is observable."""
        h = x
        for _ in range(depth):
            h = h @ w
        return h

    # ------------------------------------------------------------------
    # 1. Race: producer does heavy work, consumer reads the result.
    #    Without the event.wait() the consumer would launch immediately
    #    and read stale memory because the producer chain hasn't finished.
    # ------------------------------------------------------------------
    def test_race_producer_consumer(self):
        N = self.N

        def fn(x, w):
            s = torch.cuda.Stream()
            e = torch.cuda.Event()

            # Heavy producer on default stream — takes real GPU time
            a = TestStreamOrderingStress._heavy_matmul_chain(x, w)
            e.record()

            with torch.cuda.stream(s):
                e.wait()  # removing this would cause a race
                b = a + 1

            s.synchronize()
            return b

        x = torch.randn(N, N, device="cuda")
        w = torch.eye(N, device="cuda") * 0.9  # use scaled identity for stability
        self._check_compiled_matches_eager(fn, x, w)

    # ------------------------------------------------------------------
    # 2. Race: ping-pong where each direction has heavy work.
    #    Both event.wait() calls are load-bearing.
    # ------------------------------------------------------------------
    def test_race_ping_pong(self):
        N = self.N

        def fn(x, w):
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            e1 = torch.cuda.Event()
            e2 = torch.cuda.Event()

            with torch.cuda.stream(s1):
                a = TestStreamOrderingStress._heavy_matmul_chain(x, w)
                e1.record(s1)

            with torch.cuda.stream(s2):
                e1.wait(s2)
                b = TestStreamOrderingStress._heavy_matmul_chain(a, w)
                e2.record(s2)

            with torch.cuda.stream(s1):
                e2.wait(s1)
                c = b + a

            s1.synchronize()
            s2.synchronize()
            return c

        x = torch.randn(N, N, device="cuda")
        w = torch.eye(N, device="cuda") * 0.9
        self._check_compiled_matches_eager(fn, x, w)

    # ------------------------------------------------------------------
    # 3. Race: fan-out where the producer is slow.
    #    All three consumers depend on the producer finishing.
    # ------------------------------------------------------------------
    def test_race_fan_out(self):
        N = self.N

        def fn(x, w):
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            s3 = torch.cuda.Stream()
            e = torch.cuda.Event()
            e1 = torch.cuda.Event()
            e2 = torch.cuda.Event()
            e3 = torch.cuda.Event()

            # Slow producer
            a = TestStreamOrderingStress._heavy_matmul_chain(x, w)
            e.record()

            with torch.cuda.stream(s1):
                e.wait()
                r1 = a * 2
                e1.record(s1)

            with torch.cuda.stream(s2):
                e.wait()
                r2 = a * 3
                e2.record(s2)

            with torch.cuda.stream(s3):
                e.wait()
                r3 = a * 4
                e3.record(s3)

            e1.wait()
            e2.wait()
            e3.wait()
            result = r1 + r2 + r3

            s1.synchronize()
            s2.synchronize()
            s3.synchronize()
            return result

        x = torch.randn(N, N, device="cuda")
        w = torch.eye(N, device="cuda") * 0.9
        self._check_compiled_matches_eager(fn, x, w)

    # ------------------------------------------------------------------
    # 4. Race: diamond pattern with heavy work on both branches.
    #    The join must wait for both branches.
    # ------------------------------------------------------------------
    def test_race_diamond(self):
        N = self.N

        def fn(x, w):
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            e_fork = torch.cuda.Event()
            e1 = torch.cuda.Event()
            e2 = torch.cuda.Event()

            base = x @ w
            e_fork.record()

            with torch.cuda.stream(s1):
                e_fork.wait()
                branch1 = TestStreamOrderingStress._heavy_matmul_chain(
                    torch.relu(base), w
                )
                e1.record(s1)

            with torch.cuda.stream(s2):
                e_fork.wait()
                branch2 = TestStreamOrderingStress._heavy_matmul_chain(
                    torch.sigmoid(base), w
                )
                e2.record(s2)

            e1.wait()
            e2.wait()
            result = branch1 + branch2

            s1.synchronize()
            s2.synchronize()
            return result

        x = torch.randn(N, N, device="cuda")
        w = torch.eye(N, device="cuda") * 0.5
        self._check_compiled_matches_eager(fn, x, w)

    # ------------------------------------------------------------------
    # 5. Race: 4-stage pipeline where each stage is heavy.
    #    Every event.wait() is load-bearing.
    # ------------------------------------------------------------------
    def test_race_pipeline(self):
        N = self.N

        def fn(x, w):
            streams = [torch.cuda.Stream() for _ in range(4)]
            events = [torch.cuda.Event() for _ in range(3)]

            with torch.cuda.stream(streams[0]):
                h = TestStreamOrderingStress._heavy_matmul_chain(x, w, depth=4)
                events[0].record(streams[0])

            with torch.cuda.stream(streams[1]):
                events[0].wait(streams[1])
                h = TestStreamOrderingStress._heavy_matmul_chain(h, w, depth=4)
                events[1].record(streams[1])

            with torch.cuda.stream(streams[2]):
                events[1].wait(streams[2])
                h = TestStreamOrderingStress._heavy_matmul_chain(h, w, depth=4)
                events[2].record(streams[2])

            with torch.cuda.stream(streams[3]):
                events[2].wait(streams[3])
                h = h + x  # quick consumer — races if wait is missing

            for s in streams:
                s.synchronize()
            return h

        x = torch.randn(N, N, device="cuda")
        w = torch.eye(N, device="cuda") * 0.9
        self._check_compiled_matches_eager(fn, x, w)

    # ------------------------------------------------------------------
    # 6. Race: back-to-back sync, both directions carry heavy work
    # ------------------------------------------------------------------
    def test_race_back_to_back(self):
        N = self.N

        def fn(x, w):
            s = torch.cuda.Stream()
            e1 = torch.cuda.Event()
            e2 = torch.cuda.Event()

            a = TestStreamOrderingStress._heavy_matmul_chain(x, w)
            e1.record()

            with torch.cuda.stream(s):
                e1.wait()
                b = TestStreamOrderingStress._heavy_matmul_chain(a, w)
                e2.record(s)

            e2.wait()
            c = b + 1

            s.synchronize()
            return c

        x = torch.randn(N, N, device="cuda")
        w = torch.eye(N, device="cuda") * 0.9
        self._check_compiled_matches_eager(fn, x, w)

    # ------------------------------------------------------------------
    # 7. Race: triton kernel on user stream.
    #    Without the triton stream fix the kernel launches on the default
    #    stream and reads stale/in-progress data from the user stream.
    # ------------------------------------------------------------------
    def test_race_triton_on_user_stream(self):
        N = self.N

        def fn(x, w):
            s = torch.cuda.Stream()
            e = torch.cuda.Event()

            with torch.cuda.stream(s):
                # Heavy matmul chain produces data on user stream
                a = TestStreamOrderingStress._heavy_matmul_chain(x, w)
                # Triton pointwise on the same user stream — without fix
                # this launches on the default stream
                b = torch.relu(a)
                e.record(s)

            e.wait()
            s.synchronize()
            return b

        x = torch.randn(N, N, device="cuda")
        w = torch.eye(N, device="cuda") * 0.9
        self._check_compiled_matches_eager(fn, x, w)


@unittest.skipUnless(TEST_CUDA, "requires CUDA")
@xfailIfNoAcceleratorTriton
class TestGenericStreamCompile(InductorTestCase):
    """Tests for torch.compile with device-agnostic torch.Stream API."""

    def test_generic_stream_basic(self):
        """Test compilation with torch.Stream (device-agnostic API)."""
        from torch._inductor.utils import run_and_get_code

        # Create stream outside compiled function
        stream = torch.Stream("cuda")

        def fn(x):
            stream.wait_stream(torch.cuda.current_stream())
            with stream:
                a = x * 2
                b = a + 1

            stream.synchronize()
            return b

        x = torch.randn(1024, device="cuda")

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify stream context is present
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 1)

    def test_generic_stream_with_event(self):
        """Test compilation with torch.Stream and torch.Event."""
        from torch._inductor.utils import run_and_get_code

        # Create stream and event outside compiled function
        stream = torch.Stream("cuda")
        event = torch.Event("cuda")
        cuda_stream = torch.cuda.Stream(
            stream_id=stream.stream_id,
            device_index=stream.device_index,
            device_type=stream.device_type,
        )

        def fn(x):
            # Work on default stream
            a = x * 2
            event.record()

            with torch.cuda.stream(cuda_stream):
                event.wait()
                b = a + 1

            cuda_stream.synchronize()
            return b

        x = torch.randn(1024, device="cuda")

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify event operations survive compilation as custom ops
        self.assertIn("record_event", code)

    def test_generic_stream_multiple(self):
        """Test compilation with multiple torch.Stream instances."""
        from torch._inductor.utils import run_and_get_code

        # Create streams and event outside compiled function
        stream1 = torch.Stream("cuda")
        stream2 = torch.Stream("cuda")
        event = torch.Event("cuda")
        cuda_stream1 = torch.cuda.Stream(
            stream_id=stream1.stream_id,
            device_index=stream1.device_index,
            device_type=stream1.device_type,
        )
        cuda_stream2 = torch.cuda.Stream(
            stream_id=stream2.stream_id,
            device_index=stream2.device_index,
            device_type=stream2.device_type,
        )

        def fn(x):
            with torch.cuda.stream(cuda_stream1):
                a = x * 2
                event.record()

            with torch.cuda.stream(cuda_stream2):
                event.wait()
                b = a + 1

            cuda_stream1.synchronize()
            cuda_stream2.synchronize()
            return b

        x = torch.randn(1024, device="cuda")

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify stream handling and event ops survive
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 2)
        self.assertIn("record_event", code)
        self.assertIn("wait_event", code)

    def test_generic_event_record_on_stream(self):
        """Test torch.Event.record() with explicit stream argument."""
        from torch._inductor.utils import run_and_get_code

        # Create stream and event outside compiled function
        stream = torch.Stream("cuda")
        event = torch.Event("cuda")
        cuda_stream = torch.cuda.Stream(
            stream_id=stream.stream_id,
            device_index=stream.device_index,
            device_type=stream.device_type,
        )

        def fn(x):
            cuda_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cuda_stream):
                a = x * 2
                # Record event with explicit stream (using cuda_stream)
                event.record(cuda_stream)

            event.wait()
            b = a + 1

            cuda_stream.synchronize()
            return b

        x = torch.randn(1024, device="cuda")

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)

        self.assertEqual(result, expected)

        # Verify event operations survive compilation as custom ops
        self.assertIn("record_event", code)


@unittest.skipUnless(TEST_CUDA, "requires CUDA")
@xfailIfNoAcceleratorTriton
class TestStreamIdentity(InductorTestCase):
    """Verify that compiled code uses the user's original stream objects."""

    def test_single_stream_identity(self):
        """Codegen should retrieve the user's stream via _get_stream_by_index."""
        from torch._inductor.utils import run_and_get_code

        user_stream = torch.cuda.Stream()

        def fn(x):
            with torch.cuda.stream(user_stream):
                return x * 2

        x = torch.randn(1024, device="cuda")
        # fn's side stream does not wait for the default stream that produced x.
        torch.cuda.synchronize()
        result, (code,) = run_and_get_code(torch.compile(fn), x)
        expected = fn(x)
        torch.cuda.synchronize()

        self.assertEqual(result, expected)
        self.assertIn("_get_stream_by_index", code)
        self.assertNotIn("torch.cuda.Stream(device=", code)

    def test_multiple_stream_identity(self):
        """Each stream context should retrieve a different user stream object."""
        from torch._inductor.utils import run_and_get_code

        stream_a = torch.cuda.Stream()
        stream_b = torch.cuda.Stream()

        def fn(x):
            event = torch.cuda.Event()
            with torch.cuda.stream(stream_a):
                a = x * 2
                event.record()
            with torch.cuda.stream(stream_b):
                event.wait()
                b = a + 1
            stream_b.synchronize()
            return b

        x = torch.randn(1024, device="cuda")
        result, (code,) = run_and_get_code(torch.compile(fn), x)

        self.assertEqual(result, fn(x))
        # Should have two distinct _get_stream_by_index calls
        matches = re.findall(r"_get_stream_by_index\((\d+)\)", code)
        self.assertEqual(len(matches), 2)
        self.assertNotEqual(matches[0], matches[1])
        self.assertNotIn("torch.cuda.Stream(device=", code)


@xfailIfNoAcceleratorTriton
@unittest.skipUnless(TEST_CUDA, "requires CUDA")
class TestPDLWithMultiStream(InductorTestCase):
    """Tests that PDL (Programmatic Dependent Launch) composes safely with
    user-annotated multi-stream code under torch.compile.

    PDL's GDC intrinsics are stream-local: gdc_wait/gdc_launch_dependents
    only govern the overlap between consecutive kernels on the *same* CUDA
    stream.  Cross-stream ordering is handled entirely by CUDA events at the
    wrapper level.  These tests verify that enabling PDL in the presence of
    multi-stream code doesn't break correctness, doesn't interfere with
    stream-level invariants (no cross-stream fusion, event ops preserved),
    and still applies within each stream's own kernel sequence.
    """

    @unittest.skipIf(not SM90OrLater or TEST_WITH_ROCM, "PDL requires NVIDIA sm90+")
    @inductor_config.patch({"triton.enable_pdl": True})
    def test_pdl_single_side_stream(self):
        """PDL metadata is emitted for a kernel on a side stream."""
        from torch._inductor.utils import run_and_get_code, run_and_get_triton_code

        def fn(x):
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                a = x * 2
                b = a + 1
            s.synchronize()
            return b

        x = torch.randn(1024, device="cuda")
        expected = fn(x)

        compiled_fn = torch.compile(fn)
        result, (wrapper_code,) = run_and_get_code(compiled_fn, x)
        self.assertEqual(result, expected)

        self.assertGreaterEqual(_count_generated_stream_contexts(wrapper_code), 1)
        self.assertIn("synchronize_stream", wrapper_code)

        triton_code = run_and_get_triton_code(torch.compile(fn), x)
        (
            FileCheck()
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
        ).run(triton_code)

    @unittest.skipIf(not SM90OrLater or TEST_WITH_ROCM, "PDL requires NVIDIA sm90+")
    @inductor_config.patch({"triton.enable_pdl": True})
    def test_pdl_correctness_with_multiple_streams(self):
        """Enabling PDL with independent side streams produces correct results."""
        from torch._inductor.utils import run_and_get_triton_code

        def fn(x):
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            e1 = torch.cuda.Event()
            e2 = torch.cuda.Event()

            with torch.cuda.stream(s1):
                a = x * 2 + 1
                e1.record(s1)

            with torch.cuda.stream(s2):
                b = x * 3 + 2
                e2.record(s2)

            e1.wait()
            e2.wait()
            return a + b

        x = torch.randn(1024, device="cuda")
        expected = fn(x)
        compiled_fn = torch.compile(fn)
        self.assertEqual(compiled_fn(x), expected)

        triton_code = run_and_get_triton_code(torch.compile(fn), x)
        # s1 kernel, s2 kernel, and default-stream add kernel
        (
            FileCheck()
            # s1 kernel
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
            # s2 kernel
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
            # default stream add
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
        ).run(triton_code)

    @unittest.skipIf(not SM90OrLater or TEST_WITH_ROCM, "PDL requires NVIDIA sm90+")
    @inductor_config.patch({"triton.enable_pdl": True})
    def test_pdl_cross_stream_events_preserved(self):
        """Event record/wait for cross-stream sync must survive with PDL on.

        PDL is stream-local so it cannot replace event-based cross-stream
        ordering.  Verify the events are still in the generated code."""
        from torch._inductor.utils import run_and_get_code, run_and_get_triton_code

        def fn(x):
            s = torch.cuda.Stream()
            event = torch.cuda.Event()

            a = x * 2 + 1
            event.record()

            with torch.cuda.stream(s):
                event.wait()
                b = a + 3

            s.synchronize()
            return b

        x = torch.randn(1024, device="cuda")
        expected = fn(x)

        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)
        self.assertEqual(result, expected)

        self.assertIn("record_event", code)
        self.assertIn("wait_event", code)

        # Both kernels (default + side stream) get PDL intrinsics
        triton_code = run_and_get_triton_code(torch.compile(fn), x)
        (
            FileCheck()
            # default stream kernel
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
            # side stream kernel
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
        ).run(triton_code)

    @unittest.skipIf(not SM90OrLater or TEST_WITH_ROCM, "PDL requires NVIDIA sm90+")
    @inductor_config.patch({"triton.enable_pdl": True})
    def test_pdl_same_stream_consecutive_kernels(self):
        """Two consecutive kernels on the same side stream should both get PDL.

        This is the case where PDL is actually useful: the second kernel can
        overlap with the first via GDC intrinsics because they share a stream."""
        from torch._inductor.utils import run_and_get_triton_code

        def fn(x, y):
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                # Two separate fused groups on the same stream
                a = x**2 + x
                y.copy_(a)
            s.synchronize()
            return y

        x = torch.randn(1024, device="cuda")
        y = torch.empty(1024, device="cuda")
        expected = fn(x, y.clone())
        compiled_fn = torch.compile(fn)
        self.assertEqual(compiled_fn(x, y.clone()), expected)

        triton_code = run_and_get_triton_code(torch.compile(fn), x, y.clone())
        (
            FileCheck()
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
        ).run(triton_code)

    @unittest.skipIf(not SM90OrLater or TEST_WITH_ROCM, "PDL requires NVIDIA sm90+")
    @inductor_config.patch({"triton.enable_pdl": True})
    def test_pdl_no_fusion_across_streams(self):
        """PDL must not cause cross-stream ops to be fused."""
        from torch._inductor.utils import run_and_get_triton_code

        def fn(x):
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            e1 = torch.cuda.Event()
            e2 = torch.cuda.Event()

            with torch.cuda.stream(s1):
                a = x * 2
                b = a + 1
                e1.record(s1)

            with torch.cuda.stream(s2):
                c = x * 3
                d = c + 2
                e2.record(s2)

            e1.wait()
            e2.wait()
            return b + d

        x = torch.randn(1024, device="cuda")
        expected = fn(x)

        compiled_fn = torch.compile(fn)
        torch._inductor.metrics.reset()
        result = compiled_fn(x)
        self.assertEqual(result, expected)

        # 3 kernels: s1 pointwise, s2 pointwise, default stream add
        self.assertEqual(torch._inductor.metrics.generated_kernel_count, 3)

        # All 3 kernels should have PDL with GDC intrinsics
        triton_code = run_and_get_triton_code(torch.compile(fn), x)
        (
            FileCheck()
            # s1 kernel
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
            # s2 kernel
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
            # default stream add
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
        ).run(triton_code)

    @unittest.skipIf(not SM90OrLater or TEST_WITH_ROCM, "PDL requires NVIDIA sm90+")
    @inductor_config.patch({"triton.enable_pdl": True})
    def test_pdl_stress_multistream_correctness(self):
        """Stress test: heavy work across streams with PDL must produce
        correct results over many iterations to surface any races.

        Uses 4096x4096 matmuls (matching TestStreamOrderingStress) so the
        GPU work is long enough that a missing event.wait() would cause
        the consumer to read stale data."""
        from torch._inductor.utils import run_and_get_code

        N = 4096
        ITERS = 20

        def fn(x, w):
            s = torch.cuda.Stream()
            e = torch.cuda.Event()

            h = x
            for _ in range(4):
                h = h @ w
            e.record()

            with torch.cuda.stream(s):
                e.wait()
                out = torch.relu(h) + 1.0

            s.synchronize()
            return out

        x = torch.randn(N, N, device="cuda")
        w = torch.eye(N, device="cuda") * 0.9

        # Verify codegen once before the stress loop
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x, w)
        # Wrapper must have stream context and event sync
        self.assertGreaterEqual(_count_generated_stream_contexts(code), 1)
        self.assertIn("wait_event", code)
        # The relu+add pointwise kernel should have PDL
        (
            FileCheck()
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
        ).run(code)

        for _ in range(ITERS):
            expected = fn(x, w)
            actual = compiled_fn(x, w)
            torch.cuda.synchronize()
            self.assertEqual(actual, expected)

    @unittest.skipIf(not SM90OrLater or TEST_WITH_ROCM, "PDL requires NVIDIA sm90+")
    @inductor_config.patch({"triton.enable_pdl": True})
    def test_pdl_mutation_across_streams(self):
        """Buffer mutation on one stream, read on another, with PDL enabled.

        The mutation is on a locally-created buffer (not an input) to avoid
        the dynamo guard that forbids event.record() after input mutation."""
        from torch._inductor.utils import run_and_get_code, run_and_get_triton_code

        def fn(x):
            s = torch.cuda.Stream()
            event = torch.cuda.Event()

            # Produce a new buffer (not input mutation) then record
            a = x * 2
            event.record()

            with torch.cuda.stream(s):
                event.wait()
                # In-place add on side stream
                a.add_(1)

            s.synchronize()
            return a

        x = torch.randn(1024, device="cuda")

        expected = fn(x)
        compiled_fn = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled_fn, x)
        self.assertEqual(result, expected)

        self.assertIn("record_event", code)
        self.assertIn("wait_event", code)

        # Both kernels (default + side stream) get PDL intrinsics
        triton_code = run_and_get_triton_code(torch.compile(fn), x)
        (
            FileCheck()
            # default stream kernel
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
            # side stream kernel
            .check("'launch_pdl': True")
            .check("gdc_wait")
            .check("gdc_launch")
        ).run(triton_code)


@unittest.skipIf(not TEST_GPU, "requires GPU")
@xfailIfNoAcceleratorTriton
class TestAOTIUserStreams(InductorTestCase):
    @staticmethod
    def _runtime_name(cuda_name):
        if TEST_WITH_ROCM:
            return cuda_name.replace("cuda", "hip", 1)
        return cuda_name

    def _compile_and_run(self, model, inputs):
        from torch._inductor.utils import fresh_cache, run_and_get_cpp_code

        with fresh_cache():
            ep = torch.export.export(model, inputs, strict=True)

            def _compile():
                return torch._inductor.aoti_compile_and_package(ep)

            package_path, code = run_and_get_cpp_code(_compile)
            loaded = torch._inductor.aoti_load_package(package_path)
            result = loaded(*inputs)
        return result, code

    def assert_stream_guards(self, code):
        # The parent alone already declares a guard. Check both child scopes.
        blocks = code.split("// subgraph: ")
        self.assertGreaterEqual(len(blocks), 3)
        for block in blocks[:3]:
            self.assertIn("_aoti_current_stream_guard;", block)

    @unittest.skipUnless(TEST_CUDA, "requires CUDA")
    @inductor_config.patch({"triton.force_cooperative_reductions": True})
    def test_while_loop_workspace_scope(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.while_loop(
                    lambda t: t.sum() < 1,
                    lambda t: (t + t.sum() + 1,),
                    (x,),
                )

        x = torch.zeros(2**20, device="cuda")
        (y,), code = self._compile_and_run(Model(), (x,))
        self.assertIn("semaphores_", code)
        self.assertEqual(y, torch.ones_like(x))

    @unittest.skipUnless(TEST_CUDA, "requires CUDA")
    def test_cond_preserves_parent_stream(self):
        caller = torch.cuda.current_stream().cuda_stream

        @torch.library.custom_op("aoti_stream_test::on_side_stream", mutates_args=())
        def on_side_stream(x: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x, torch.cuda.current_stream().cuda_stream != caller)

        @on_side_stream.register_fake
        def _(x):
            return torch.empty_like(x)

        class Model(torch.nn.Module):
            def forward(self, x, pred):
                side = torch.cuda.Stream()
                ready = torch.cuda.current_stream().record_event()
                with torch.cuda.stream(side):
                    side.wait_event(ready)
                    y = torch.cond(pred, torch.sin, torch.cos, (x,))
                    result = on_side_stream(y)
                    done = side.record_event()
                done.wait()
                return result

        inputs = (torch.randn(32, device="cuda"), torch.tensor(True, device="cuda"))
        result, code = self._compile_and_run(Model(), inputs)
        self.assert_stream_guards(code)
        self.assertEqual(result, torch.ones_like(inputs[0]))

    @unittest.skipUnless(TEST_CUDA, "requires CUDA")
    def test_while_loop_preserves_parent_stream(self):
        caller = torch.cuda.current_stream().cuda_stream

        @torch.library.custom_op(
            "aoti_stream_test::on_side_stream_while", mutates_args=()
        )
        def on_side_stream_while(x: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x, torch.cuda.current_stream().cuda_stream != caller)

        @on_side_stream_while.register_fake
        def _(x):
            return torch.empty_like(x)

        class Model(torch.nn.Module):
            def forward(self, x):
                side = torch.cuda.Stream()
                ready = torch.cuda.current_stream().record_event()
                with torch.cuda.stream(side):
                    side.wait_event(ready)
                    (y,) = torch.while_loop(
                        lambda t: (t.sum() < 10.0),
                        lambda t: (t + 1.0,),
                        (x,),
                    )
                    result = on_side_stream_while(y)
                    done = side.record_event()
                done.wait()
                return y, result

        inputs = (torch.zeros(4, device="cuda"),)
        (y, result), code = self._compile_and_run(Model(), inputs)
        self.assert_stream_guards(code)
        self.assertEqual(y, torch.full_like(inputs[0], 3.0))
        self.assertEqual(result, torch.ones_like(inputs[0]))

    @unittest.skipUnless(TEST_CUDA, "requires CUDA")
    @inductor_config.patch({"triton.autotune_at_compile_time": False})
    def test_while_loop_mixed_device_guard_scope(self):
        class Model(torch.nn.Module):
            def forward(self, count, x):
                # The CPU operand comes first so each subgraph enters CUDA itself.
                return torch.while_loop(
                    lambda count, x: x.sum() < 10.0,
                    lambda count, x: (count + 1, x + 1.0),
                    (count, x),
                )

        inputs = (torch.tensor(0, device="cpu"), torch.zeros(4, device="cuda"))
        (count, y), code = self._compile_and_run(Model(), inputs)
        # The JIT pass enters the device separately in the two loop scopes.
        blocks = code.split("// subgraph: ")
        self.assertGreaterEqual(len(blocks), 3)
        for block in blocks[1:3]:
            self.assertIn("device_guard(", block)
        self.assertEqual(count, torch.full_like(inputs[0], 3))
        self.assertEqual(y, torch.full_like(inputs[1], 3.0))

    @skipIfXpu(msg="intel/torch-xpu-ops/issues/5177")
    def test_record_wait_event_basic(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                s = device_module.Stream()
                with device_module.stream(s):
                    y = x + 1
                event = s.record_event()
                event.wait()
                return y * 2

        model = Model().to(GPU_TYPE)
        inputs = (torch.randn(1024, device=GPU_TYPE),)
        expected = model(*inputs)

        result, code = self._compile_and_run(model, inputs)

        self.assertEqual(result, expected)
        # XPU AOTI relies on SYCL in-order queues for event ordering, so the
        # CUDA/HIP event helper symbols are not emitted into the generated code.
        if TEST_CUDA:
            self.assertIn(self._runtime_name("cudaEventRecord"), code)
            self.assertIn(self._runtime_name("cudaStreamWaitEvent"), code)
            self.assertIn("AOTIPerThreadStreamCache", code)

    @skipIfXpu(msg="intel/torch-xpu-ops/issues/5177")
    def test_two_stream_dependency(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                s1 = device_module.Stream()
                s2 = device_module.Stream()
                with device_module.stream(s1):
                    a = x + 1
                event = s1.record_event()
                s2.wait_event(event)
                with device_module.stream(s2):
                    b = a * 2
                final = s2.record_event()
                final.wait()
                return b

        model = Model().to(GPU_TYPE)
        inputs = (torch.randn(1024, device=GPU_TYPE),)
        expected = model(*inputs)

        result, code = self._compile_and_run(model, inputs)

        self.assertEqual(result, expected)
        if TEST_CUDA:
            self.assertGreaterEqual(
                code.count(self._runtime_name("cudaEventRecord")), 2
            )
            self.assertGreaterEqual(
                code.count(self._runtime_name("cudaStreamWaitEvent")), 2
            )
            self.assertIn("_aoti_aux_stream_cache.get(2", code)

    @skipIfXpu(msg="intel/torch-xpu-ops/issues/5177")
    def test_stream_synchronize_raises(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                s = device_module.Stream()
                with device_module.stream(s):
                    y = x + 1
                s.synchronize()
                return y * 2

        model = Model().to(GPU_TYPE)
        inputs = (torch.randn(1024, device=GPU_TYPE),)

        with self.assertRaisesRegex(Exception, "synchronize_stream"):
            self._compile_and_run(model, inputs)


@unittest.skipUnless(TEST_CUDA, "requires CUDA MemPool")
@xfailIfNoAcceleratorTriton
@instantiate_parametrized_tests
class TestStreamMemPool(InductorTestCase):
    def assert_allocated_in_pool(self, pool, *tensors):
        addresses = {
            block["address"]
            for segment in pool.snapshot()
            for block in segment["blocks"]
        }
        for tensor in tensors:
            self.assertIn(tensor.data_ptr(), addresses)

    @parametrize(
        "hop_kind", ["cond", "while_loop", "invoke_subgraph", "inline_invoke_subgraph"]
    )
    def test_hop_side_stream_with_mem_pool(self, hop_kind):
        """The HOP and its caller must allocate in the active user pool."""

        @torch.compiler.nested_compile_region
        def region_fn(a, p):
            return torch.nn.functional.silu(a @ p)

        stream = torch.cuda.Stream()
        pool = torch.cuda.MemPool()

        def fn(x, w):
            with torch.cuda.use_mem_pool(pool):
                event = torch.cuda.Event()
                event.record()
                with torch.cuda.stream(stream):
                    stream.wait_event(event)
                    if hop_kind == "cond":
                        b = torch.cond(
                            x.detach().sum() > 0,
                            lambda a, p: torch.nn.functional.silu(a @ p),
                            lambda a, p: torch.nn.functional.gelu(a @ p),
                            (x, w),
                        )
                    elif hop_kind == "while_loop":
                        _, b = torch.while_loop(
                            lambda i, acc: i < 2,
                            lambda i, acc: (i + 1, torch.nn.functional.silu(acc @ w)),
                            (torch.zeros((), device="cuda", dtype=torch.int64), x),
                        )
                    else:
                        b = region_fn(x, w)
                    done = torch.cuda.Event()
                    done.record()
                a = torch.sin(x @ w) + 0.1
                torch.cuda.current_stream().wait_event(done)
                b.record_stream(torch.cuda.current_stream())
                return a + b, b.detach()

        x0 = torch.randn(16, 32, device="cuda") * 0.1
        w0 = torch.randn(32, 32, device="cuda") * 0.1
        # Exercise the retained call in inference and the inlined region in training.
        requires_grad = hop_kind in ("cond", "inline_invoke_subgraph")
        xe = x0.clone().requires_grad_(requires_grad)
        we = w0.clone().requires_grad_(requires_grad)
        expected = fn(xe, we)
        if requires_grad:
            expected[0].sum().backward()

        xc = x0.clone().requires_grad_(requires_grad)
        wc = w0.clone().requires_grad_(requires_grad)
        with (
            inductor_config.patch(graph_partition=True),
            torch._dynamo.config.patch(
                inline_single_use_invoke_subgraph=hop_kind != "invoke_subgraph"
            ),
        ):
            compiled = torch.compile(fn, fullgraph=True)
            actual = compiled(xc, wc)
        self.assertEqual(actual, expected)
        # Both the HOP result and the final addition must allocate in the user pool.
        self.assert_allocated_in_pool(pool, *actual)
        if requires_grad:
            actual[0].sum().backward()
            self.assertEqual((xc.grad, wc.grad), (xe.grad, we.grad))

    def test_reused_subgraph_mem_pool(self):
        @torch.compiler.nested_compile_region
        def region(x):
            return x.sin() + 2

        def fn(x, trace_pool, pool_a, pool_b):
            # Trace the shared body under a pool whose invocation will be eliminated.
            with torch.cuda.use_mem_pool(trace_pool):
                region(x)
            with torch.cuda.use_mem_pool(pool_a):
                first = region(x)
            bridge = torch.cond(first.sum() > 0, torch.cos, torch.sin, (first,))
            with torch.cuda.use_mem_pool(pool_b):
                second = region(bridge)
            return first, second

        x = torch.randn(32, device="cuda")
        trace_pool, a, b = (torch.cuda.MemPool() for _ in range(3))
        with inductor_config.patch(graph_partition=True):
            compiled = torch.compile(fn, fullgraph=True)
            first, second = compiled(x, trace_pool, a, b)
        self.assertEqual((first, second), fn(x, trace_pool, a, b))
        self.assert_allocated_in_pool(a, first)
        self.assert_allocated_in_pool(b, second)

    @parametrize("use_loop", [False, True])
    @inductor_config.patch(force_layout_optimization=True)
    def test_stride_copy_in_pool(self, use_loop):
        pool = torch.cuda.MemPool()

        def fn(x, w, pred):
            with torch.cuda.use_mem_pool(pool):
                if use_loop:
                    return torch.while_loop(
                        lambda i, y: i < 1,
                        lambda i, y: (i + 1, torch.conv2d(y, w, padding=1)),
                        (torch.zeros((), device="cuda", dtype=torch.int64), x),
                    )[1]
                return torch.cond(
                    pred,
                    lambda x, w: torch.conv2d(x, w),
                    lambda x, w: torch.conv2d(x, w) + 1,
                    (x, w),
                )

        x = torch.randn(4, 8, 32, 32, device="cuda")
        w = torch.randn(8, 8, 3, 3, device="cuda")
        args = (x, w, torch.tensor(True, device="cuda"))
        expected = fn(*args)
        actual = torch.compile(fn, fullgraph=True)(*args)
        self.assertEqual(actual, expected, exact_stride=True)
        self.assert_allocated_in_pool(pool, actual)

    def test_reused_subgraph_explicit_pool(self):
        inner = torch.cuda.MemPool()
        outer = torch.cuda.MemPool()

        @torch.compiler.nested_compile_region
        def region(x):
            with torch.cuda.use_mem_pool(inner):
                return x.sin()

        def fn(x, first_pool):
            with torch.cuda.use_mem_pool(first_pool):
                y = region(x)
            with torch.cuda.use_mem_pool(outer):
                return y, region(y)

        x = torch.randn(32, device="cuda")
        compiled = torch.compile(fn, fullgraph=True)
        # A first caller using the explicit inner pool must not suppress it.
        for call in (fn, compiled):
            with self.assertRaisesRegex(
                RuntimeError, "already recording to mempool_id"
            ):
                call(x, inner)
        actual = compiled(x, torch.cuda.MemPool())
        self.assertEqual(actual, fn(x, outer))
        self.assert_allocated_in_pool(inner, *actual)


@unittest.skipIf(not TEST_GPU, "requires GPU")
@torch._inductor.config.patch({"triton.cudagraphs": True})
@xfailIfNoAcceleratorTriton
class TestStreamCudagraphInteraction(InductorTestCase):
    """Tests for user streams under cudagraph capture (reduce-overhead mode)."""

    def test_partition_stream_scope(self):
        """Graph partitions share Runner.call's device guard while binding and
        closing stream contexts per generated function (gh-205797, gh-206053).
        """
        stream = device_module.Stream()

        def fn(x, w):
            stream.wait_stream(device_module.current_stream())
            with device_module.stream(stream):
                pred = x.detach().sum() > 0
                b = torch.cond(
                    pred,
                    lambda a, p: torch.nn.functional.silu(a @ p),
                    lambda a, p: torch.nn.functional.gelu(a @ p),
                    (x, w),
                )
            a = torch.sin(x @ w) + 0.1
            device_module.current_stream().wait_stream(stream)
            return a + b

        x = torch.randn(16, 32, device=GPU_TYPE)
        w = torch.randn(32, 32, device=GPU_TYPE)
        expected = fn(x, w)

        with inductor_config.patch(graph_partition=True):
            compiled = torch.compile(fn, mode="reduce-overhead", fullgraph=True)
            actual, codes = run_and_get_code(compiled, x, w)
            self.assertEqual(actual, expected)
            del actual
            # Warmup, capture, and replay across multiple steps.
            for _ in range(3):
                torch.compiler.cudagraph_mark_step_begin()
                self.assertEqual(compiled(x, w), expected)

        (source,) = codes
        module = ast.parse(source)
        partitions = [
            f
            for f in module.body
            if isinstance(f, ast.FunctionDef) and f.name.startswith("partition_")
        ]
        self.assertTrue(partitions)
        used_streams = set()
        for partition in partitions:
            body = ast.unparse(partition)
            self.assertNotIn("_DeviceGuard", body)
            self.assertNotIn("_exchange_device(", body)
            for name in re.findall(r"with (default_stream|stream[0-9]+):", body):
                used_streams.add(name)
                FileCheck().check(f"{name} = ").check(f"with {name}:").run(body)
        self.assertIn("default_stream", used_streams)
        FileCheck().check("def call(self, args):").check("= _exchange_device(").check(
            "try:"
        ).check("default_stream =").check("stream1 = _get_stream_by_index(").check(
            "finally:"
        ).check("_maybe_exchange_device(").run(source)

    def test_implicit_current_stream_with_cudagraphs(self):
        """Event record/wait with implicit current stream must work under cudagraph capture.

        The implicit current stream resolves at runtime to the current stream,
        which correctly returns the cudagraph capture stream during recording.
        """
        s1 = device_module.Stream()
        ev = device_module.Event()
        ev2 = device_module.Event()

        def fn(x, y):
            ev.record()
            with device_module.stream(s1):
                ev.wait()
                z = x * 2
                ev2.record()
            ev2.wait()
            return z + y

        x = torch.randn(100, 100, device=GPU_TYPE)
        y = torch.randn(100, 100, device=GPU_TYPE)

        expected = fn(x, y)
        compiled_fn = torch.compile(fn)
        # Warmup + capture + replay
        for _ in range(3):
            result = compiled_fn(x, y)
        self.assertEqual(result, expected)

    def test_explicit_current_stream_with_cudagraphs(self):
        """Passing the current stream explicitly must also work under capture.

        Recording an event on the current stream explicitly is
        semantically identical to ev.record() — both should resolve to the
        capture stream during cudagraph recording, not the stale default stream.
        """
        s1 = device_module.Stream()
        ev = device_module.Event()
        ev2 = device_module.Event()

        def fn(x, y):
            cur = device_module.current_stream()
            ev.record(cur)
            with device_module.stream(s1):
                ev.wait()
                z = x * 2
                ev2.record()
            ev2.wait(cur)
            return z + y

        x = torch.randn(100, 100, device=GPU_TYPE)
        y = torch.randn(100, 100, device=GPU_TYPE)

        expected = fn(x, y)
        compiled_fn = torch.compile(fn)
        for _ in range(3):
            result = compiled_fn(x, y)
        self.assertEqual(result, expected)

    def test_wait_stream_fork_join_with_cudagraphs(self):
        """wait_stream fork-join pattern must work under cudagraph capture.

        Regression test for https://github.com/pytorch/pytorch/issues/185546.
        CUDA graph capture requires all forked streams to be rejoined before
        capture ends. If wait_stream(default, side) is incorrectly reordered
        before the side-stream work, capture fails with StreamCaptureUnjoined.
        """
        side = device_module.Stream()

        def fn(x):
            a = x * 2
            side.wait_stream(device_module.current_stream())
            with device_module.stream(side):
                b = a + 1
            device_module.current_stream().wait_stream(side)
            return b

        x = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x)
        compiled_fn = torch.compile(fn)
        # Warmup + capture + replay
        for _ in range(3):
            result = compiled_fn(x)
        self.assertEqual(result, expected)

    def test_wait_stream_independent_inputs_with_cudagraphs(self):
        """wait_stream with independent inputs must work under cudagraph capture.

        When the waiting-stream computation uses an input independent of the
        waited-on stream, it must still be ordered after wait_stream.
        """
        side = device_module.Stream()

        def fn(x, y):
            a = x * 2
            side.wait_stream(device_module.current_stream())
            with device_module.stream(side):
                b = y + 1
            device_module.current_stream().wait_stream(side)
            return a + b

        x = torch.randn(1024, device=GPU_TYPE)
        y = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x, y)
        compiled_fn = torch.compile(fn, mode="reduce-overhead")
        # Warmup + capture + replay
        for _ in range(3):
            result = compiled_fn(x, y)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5, rtol=1e-5))


instantiate_parametrized_tests(TestStreamUtils)
instantiate_parametrized_tests(TestWrapperCodegenStreams)
instantiate_parametrized_tests(TestStreamCodegen)
instantiate_parametrized_tests(TestUserStreamCompile)
instantiate_parametrized_tests(TestStreamOrderingStress)
instantiate_parametrized_tests(TestGenericStreamCompile)
instantiate_parametrized_tests(TestStreamIdentity)
instantiate_parametrized_tests(TestPDLWithMultiStream)
instantiate_parametrized_tests(TestAOTIUserStreams)


@unittest.skipIf(not TEST_GPU, "requires GPU")
class TestStreamExternalObjectRestore(InductorTestCase):
    @xfailIfNoAcceleratorTriton
    def test_restore_external_objects_before_backward(self):
        """Forward snapshots external object registry, backward restores it."""
        from torch._dynamo.graph_bytecode_inputs import store_user_object_weakrefs

        def fn(x):
            s = torch.Stream(device=GPU_TYPE)
            with s:
                return x * 2 + 1

        compiled_fn = torch.compile(fn)
        x = torch.randn(4, 4, device=GPU_TYPE, requires_grad=True)
        out = compiled_fn(x)
        store_user_object_weakrefs(device_module.Stream())
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


if __name__ == "__main__":
    from torch.testing._internal.common_utils import run_tests

    run_tests()
