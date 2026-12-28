# Owner(s): ["module: inductor"]
"""
Test the FX IR backend.
"""

import functools
import itertools
import operator
import unittest
from collections.abc import Callable
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import call, MagicMock

import sympy

import torch
import torch._inductor.codegen.common as common
import torch.utils._pytree as pytree
from torch._C._dynamo.guards import assert_alignment, assert_size_stride
from torch._dynamo.utils import same
from torch._higher_order_ops.compiled_kernel_wrap import (
    compiled_kernel_side_table,
    compiled_kernel_wrapper_functional,
    compiled_kernel_wrapper_mutation,
)
from torch._higher_order_ops.triton_kernel_wrap import (
    kernel_side_table,
    triton_kernel_wrapper_mutation,
)
from torch._inductor import config
from torch._inductor.async_compile import AsyncCompile, shutdown_compile_workers
from torch._inductor.codecache import LambdaFuture, PyCodeCache
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.codegen.wrapper import (
    CompiledKernelCall,
    FxKernelCall,
    PythonWrapperCodegen,
    UnbackedSymbolDefsLine,
)
from torch._inductor.codegen.wrapper_fxir import (
    FxConverter,
    replace_floor_div,
    WrapperFxCodegen,
)
from torch._inductor.exc import InductorError
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import fresh_cache
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.export import Dim
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU,
    patch_custom_fallback_pass,
    requires_gpu,
)
from torch.testing._internal.triton_utils import requires_gpu_and_triton
from torch.utils._sympy.functions import FloorDiv


aten = torch.ops.aten


try:
    from .test_control_flow import CondModels, SwitchModels
except ImportError:
    from test_control_flow import (
        CondModels,  # @manual=fbcode//caffe2/test/inductor:control_flow-library
        SwitchModels,  # @manual=fbcode//caffe2/test/inductor:control_flow-library
    )

if HAS_GPU:
    import triton
    import triton.language as tl

    from torch.testing._internal.triton_utils import add_kernel, add_kernel_2d_autotuned

test_config = {
    "compile_threads": 1,
    "alignment_asserts": False,
    "size_asserts": False,
    "scalar_asserts": False,
    "nan_asserts": False,
}


class FxirTestCaseBase(InductorTestCase):
    def _count_ops(self, gm: torch.fx.GraphModule, target: Callable) -> int:
        return len(gm.graph.find_nodes(op="call_function", target=target))

    @staticmethod
    def _get_assert_nodes(gm: torch.fx.GraphModule) -> set[torch.fx.Node]:
        """Collect assertion nodes and all their transitive input dependencies
        that are used exclusively by assertion subgraphs."""
        assert_nodes: set[torch.fx.Node] = set(
            gm.graph.find_nodes(op="call_function", target=torch._check)
        )
        for target in (
            torch._assert,
            aten._assert_async.msg,
            aten._assert_scalar.default,
            assert_alignment,
            assert_size_stride,
            assert_tensor_metadata,
        ):
            assert_nodes.update(gm.graph.find_nodes(op="call_function", target=target))
        changed = True
        while changed:
            changed = False
            for node in list(assert_nodes):
                for arg in node.args:
                    if (
                        hasattr(arg, "op")
                        and arg.op == "call_function"
                        and arg not in assert_nodes
                        and all(u in assert_nodes for u in arg.users)
                    ):
                        assert_nodes.add(arg)
                        changed = True
        return assert_nodes

    def _run_and_capture_graphs(self, opt, args) -> list[torch.fx.GraphModule]:
        gms = []

        orig_generate = FxConverter.generate

        def generate(self) -> torch.fx.GraphModule:
            nonlocal gms
            gm = orig_generate(self)
            gms.append(gm)
            return gm

        with unittest.mock.patch.object(
            torch._inductor.codegen.wrapper_fxir.FxConverter, "generate", generate
        ):
            opt(*args)

        return gms

    def _compile_and_check(
        self,
        func,
        args,
        expected_num_triton_kernels: int = 1,
        metadata_only: bool = False,
        compile_kwargs: dict | None = None,
        check_assertions: bool = False,
    ):
        if compile_kwargs is None:
            compile_kwargs = {}

        opt = torch.compile(func, **compile_kwargs)

        # Get the FX graph from the backend.
        gms = self._run_and_capture_graphs(opt, args)

        # Check the code for triton kernels.
        num_kernels = sum(
            self._count_ops(gm, triton_kernel_wrapper_mutation) for gm in gms
        )
        self.assertEqual(num_kernels, expected_num_triton_kernels)

        # Check accuracy.
        result = opt(*args)
        ref = func(*args)
        if metadata_only:
            # When we only want to check metadata, fill in zeros for tensor data.
            ref, result = tuple(
                pytree.tree_map(torch.zeros_like, x) for x in (ref, result)
            )

        self.assertTrue(same(ref, result))

        # Mutating kernel launches write into output buffers and return no value.
        kernel_hops = (triton_kernel_wrapper_mutation, compiled_kernel_wrapper_mutation)
        for gm in gms:
            assert_nodes = self._get_assert_nodes(gm) if check_assertions else set()
            for node in gm.graph.nodes:
                if (
                    node.op == "call_function"
                    and node.target not in kernel_hops
                    and node not in assert_nodes
                ):
                    self.assertTrue(node.meta.get("val", None) is not None)

        return gms


@requires_gpu_and_triton
@config.patch(test_config)
@instantiate_parametrized_tests
class FxirTestCase(FxirTestCaseBase):
    device = GPU_TYPE

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

        # Register the FX backend, storing the default for later.
        common.init_backend_registration()
        cls._default_backend = common.device_codegens[cls.device]
        common.register_backend_for_device(
            cls.device, TritonScheduling, WrapperFxCodegen
        )

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()

        # Restore the default backend.
        common.device_codegens[cls.device] = cls._default_backend

    def test_basic(self):
        args = [torch.randn(8, device=self.device) for _ in range(2)]
        self._compile_and_check(torch.add, args)

    def test_standard_kernel_omits_empty_launch_kwargs(self):
        args = [torch.randn(8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(torch.add, args)
        (triton_node,) = gm.graph.find_nodes(
            op="call_function", target=triton_kernel_wrapper_mutation
        )

        # launch_kwargs is only needed when user Triton backend options must be
        # replayed. Omitting the empty case keeps standard FXIR HOP calls
        # compatible with downstream py_impls that have fixed keyword-only
        # signatures matching the original HOP payload.
        self.assertNotIn("launch_kwargs", triton_node.kwargs)

    @config.patch(size_asserts=True)
    def test_size_assert_check_nodes(self):
        args = [torch.randn(4, 8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(torch.add, args, check_assertions=True)

        self.assertEqual(self._count_ops(gm, assert_size_stride), 2)

    @config.patch(size_asserts=True)
    @parametrize("invalid_input", (0, 1))
    @parametrize("invalid", ("extra_rank", "missing_rank", "size", "stride"))
    def test_size_assert_rejects_invalid_metadata(self, invalid_input, invalid):
        args = [torch.randn(4, 8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(torch.add, args, check_assertions=True)
        self.assertEqual(gm(*args), torch.add(*args))
        args[invalid_input] = {
            "extra_rank": torch.randn(4, 8, 1, device=self.device),
            "missing_rank": torch.tensor(1.0, device=self.device),
            "size": torch.randn(4, 16, device=self.device),
            "stride": torch.randn(4, 16, device=self.device)[:, ::2],
        }[invalid]
        with self.assertRaisesRegex(AssertionError, "input"):
            gm(*args)

    @config.patch(size_asserts=True)
    def test_size_assert_ignores_size_one_strides(self):
        """Like assert_size_stride, the stride of a size-1 dim is not checked."""
        args = [torch.randn(1, 8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(torch.add, args, check_assertions=True)

        restrided = [torch.randn(8, 1, device=self.device).t() for _ in range(2)]
        (out,) = gm(*restrided)
        self.assertEqual(out.flatten(), torch.add(*restrided).flatten())

    @config.patch(size_asserts=True)
    def test_size_assert_skips_empty_inputs(self):
        args = [torch.randn(0, 8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(
            torch.add, args, expected_num_triton_kernels=0, check_assertions=True
        )
        self.assertEqual(self._count_ops(gm, assert_size_stride), 0)

    @config.patch(size_asserts=True)
    def test_extern_size_assert_checks_output_metadata(self):
        args = (torch.randn(8, device=self.device),)
        with patch_custom_fallback_pass(lambda node: node.target == aten.sin.default):
            (gm,) = self._compile_and_check(
                torch.sin, args, expected_num_triton_kernels=0, check_assertions=True
            )
        self.assertEqual(self._count_ops(gm, assert_tensor_metadata), 1)

    @config.patch(nan_asserts=True)
    def test_nan_assert_check_nodes(self):
        """
        Test that nan_asserts generates isnan/isinf -> torch._assert nodes
        in the FX graph. Like PythonWrapperCodegen.codegen_input_nan_asserts(),
        nan_asserts checks for both NaN and Inf.
        """
        args = [torch.randn(4, 8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(torch.add, args, check_assertions=True)

        self.assertGreaterEqual(self._count_ops(gm, aten.isnan.default), 2)
        self.assertGreaterEqual(self._count_ops(gm, aten.isinf.default), 2)
        self.assertGreaterEqual(self._count_ops(gm, aten.any.default), 4)

    @config.patch(nan_asserts=True)
    def test_nan_assert_precedes_kernel(self):
        """NaN checks stay in program order instead of moving to the graph end."""
        args = [torch.randn(8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(torch.add, args, check_assertions=True)

        order = {node: idx for idx, node in enumerate(gm.graph.nodes)}
        (kernel,) = gm.graph.find_nodes(
            op="call_function", target=triton_kernel_wrapper_mutation
        )
        isnan_order = [
            order[node]
            for node in gm.graph.find_nodes(
                op="call_function", target=aten.isnan.default
            )
        ]
        # Input checks precede the kernel; per-kernel argument checks follow it.
        self.assertLess(min(isnan_order), order[kernel])
        self.assertGreater(max(isnan_order), order[kernel])

    @config.patch(nan_asserts=True)
    def test_nan_assert_fails_on_nan(self):
        args = [torch.randn(8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(torch.add, args, check_assertions=True)

        nan_input = torch.full((8,), float("nan"), device=self.device)
        with self.assertRaises(AssertionError):
            gm(nan_input, args[1])

    @config.patch(nan_asserts=True)
    def test_nan_assert_fails_on_inf(self):
        args = [torch.randn(8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(torch.add, args, check_assertions=True)

        inf_input = torch.full((8,), float("inf"), device=self.device)
        with self.assertRaises(AssertionError):
            gm(inf_input, args[1])

    @config.patch(nan_asserts=True)
    def test_nan_assert_checks_extern_output(self):
        args = [torch.ones(2, 2, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(
            torch.mm, args, expected_num_triton_kernels=0, check_assertions=True
        )
        overflowing = torch.full((2, 2), 1e38, device=self.device)
        self.assertTrue(torch.isinf(torch.mm(overflowing, overflowing)).all())
        with self.assertRaises(AssertionError):
            gm(overflowing, overflowing)

    @config.patch(alignment_asserts_inputs=True)
    def test_alignment_assert_accepts_aligned_rejects_unaligned(self):
        args = (torch.randn(8, device=self.device),)
        (gm,) = self._compile_and_check(torch.sin, args, check_assertions=True)
        self.assertEqual(self._count_ops(gm, assert_alignment), 1)
        self.assertEqual(gm(*args), torch.sin(*args))
        unaligned = torch.randn(9, device=self.device)[1:]
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        with self.assertRaisesRegex(AssertionError, "input"):
            gm(unaligned)

    @config.patch(nan_asserts=True)
    @parametrize("value, kind", ((float("nan"), "NaN"), (float("inf"), "Inf")))
    def test_nan_assert_precedes_input_mutation(self, value, kind):
        def foo(x):
            x.zero_()
            return x

        args = (torch.ones(8, device=self.device),)
        (gm,) = self._compile_and_check(foo, args, check_assertions=True)
        invalid = torch.full((8,), value, device=self.device)
        with self.assertRaises(AssertionError):
            gm(invalid)
        check = torch.isnan if kind == "NaN" else torch.isinf
        self.assertTrue(check(invalid).all())

    @config.patch(scalar_asserts=True)
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_scalar_assert_check_nodes(self):
        def foo(x):
            indices = torch.nonzero(x)
            return indices.new_ones((indices.size(0), 2))

        args = (torch.tensor([0, 1, 0, 1], device=self.device),)
        gms = self._run_and_capture_graphs(torch.compile(foo), args)

        self.assertTrue(
            any(self._count_ops(gm, aten._assert_scalar.default) for gm in gms)
        )

    def test_assert_async_fallback_is_emitted(self):
        def fallback_assert_async(node: torch.fx.Node) -> bool:
            return node.target == aten._assert_async.msg

        def foo(condition, value):
            aten._assert_async.msg(condition, "condition must be true")
            return value + 1

        args = (
            torch.tensor(True, device=self.device),
            torch.randn(8, device=self.device),
        )
        with patch_custom_fallback_pass(fallback_assert_async):
            (gm,) = self._compile_and_check(foo, args, check_assertions=True)

        self.assertEqual(self._count_ops(gm, aten._assert_async.msg), 1)

    def test_device_type(self):
        """
        Test that we allocate on a device type instead of a specific index.
        """
        # Pass in a tensor on an indexed device.
        device_runtime = getattr(torch, self.device)
        indexed_device = torch.device(self.device, device_runtime.current_device())
        args = [torch.randn(8, device=indexed_device) for _ in range(2)]
        (gm,) = self._compile_and_check(torch.add, args)
        (empty_strided,) = gm.graph.find_nodes(
            op="call_function", target=torch.empty_strided
        )

        # Check that the device of the output allocation is not indexed.
        output_device = torch.device(empty_strided.kwargs["device"])
        self.assertIs(output_device.index, None)
        self.assertEqual(output_device.type, indexed_device.type)

    def test_multiple_kernels(self):
        def foo(x, y):
            return x.sum() + y.sum()

        args = [torch.randn(length, device=self.device) for length in [517, 1029]]
        self._compile_and_check(foo, args, expected_num_triton_kernels=2)

    def test_free(self):
        """
        Test a program that frees a buffer which is no longer in use.
        """

        def foo(x, y, z):
            w = x.sum() + y
            return z.sum() + w.sum()

        args = [torch.randn(length, device=self.device) for length in [517, 1029, 123]]
        (gm,) = self._compile_and_check(foo, args, expected_num_triton_kernels=3)

        # Check the generated code for frees.
        num_frees = gm.code.count("= None")
        self.assertGreater(num_frees, 0)

    def test_extern(self):
        """
        Test a program that calls an extern kernel.
        """

        def foo(x, y):
            return x @ y + y.sum()

        args = [
            torch.randn(size, device=self.device) for size in [(129, 129), (129, 1)]
        ]
        (gm,) = self._compile_and_check(foo, args, expected_num_triton_kernels=1)

        # Check for the extern kernel
        num_extern = self._count_ops(gm, torch.ops.aten.addmm.out)
        self.assertEqual(num_extern, 1)

    @config.patch(
        {
            "trace.provenance_tracking_level": 2,
            "trace.provenance_profiler_markers": True,
        }
    )
    def test_provenance_profiler_markers(self):
        def foo(x, y):
            return x @ y + y.sum()

        args = [
            torch.randn(size, device=self.device) for size in [(129, 129), (129, 1)]
        ]
        self._compile_and_check(foo, args, expected_num_triton_kernels=1)

    def test_fallback(self):
        """
        Test a program that calls aten fallbacks.
        """

        def foo(x):
            batch1 = torch.randn(2, 3, 5, device=self.device)
            batch2 = torch.randn(2, 5, 4, device=self.device)
            return torch.addbmm(x, batch1, batch2)

        args = (torch.randn(3, 4, device=self.device),)

        # Since the program has a random output, just check metadata.
        # Don't check for an exact value.
        (gm,) = self._compile_and_check(
            foo, args, expected_num_triton_kernels=2, metadata_only=True
        )

        # Check for the fallback kernel.
        num_fallback = self._count_ops(
            gm, torch.ops.aten.randint.low_out
        ) + self._count_ops(gm, torch.ops.aten.addbmm.default)
        self.assertEqual(num_fallback, 2)

    def test_fallback_symbolic_kwarg(self):
        def foo(x, repeats, y):
            out = torch.repeat_interleave(x, repeats, dim=0, output_size=y.shape[0])
            return out + y

        args = (
            torch.randn(4, 8, device=self.device),
            torch.tensor([1, 2, 3, 4], device=self.device),
            torch.randn(10, 8, device=self.device),
        )
        (gm,) = self._compile_and_check(foo, args, compile_kwargs={"dynamic": True})

        (fallback,) = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.repeat_interleave.Tensor
        )
        self.assertIsInstance(fallback.kwargs["output_size"], torch.fx.Node)

    def test_cat_inputs(self):
        """
        Test concatenation of graph inputs.
        """

        def foo(x, y):
            return torch.cat((x, y)) + 1

        args = [torch.randn(8, device=self.device) for _ in range(2)]
        self._compile_and_check(foo, args, expected_num_triton_kernels=1)

    def test_cat_views(self):
        """
        Test concatenation with multiple kernels writing to the same buffer.
        """

        def foo(x, y):
            a = x - 2
            b = y.sum(0, keepdim=True)
            c = torch.cat((a, b)).clone()
            return a, b, c

        args = [torch.randn(8, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(foo, args, expected_num_triton_kernels=2)

        def get_offset(node: torch.fx.Node) -> int:
            (input_, shape, stride, offset) = node.args
            if not isinstance(offset, int):
                raise AssertionError
            return offset

        # Check for 2 views, one of which is offset.
        as_strided_nodes = list(
            gm.graph.find_nodes(op="call_function", target=torch.as_strided)
        )
        self.assertEqual(len(as_strided_nodes), 2)
        num_offset_views = sum(get_offset(node) > 0 for node in as_strided_nodes)
        self.assertEqual(num_offset_views, 1)

    def test_cat_to_alloc(self):
        """
        Test concatenation that's optimized out to an allocation.
        """
        length = 8

        def foo(x):
            y, z = tuple(
                torch.arange(length // 2, device=self.device) for _ in range(2)
            )
            return x + torch.cat((y, z))

        args = [torch.randn(length, device=self.device)]
        (gm,) = self._compile_and_check(foo, args, expected_num_triton_kernels=1)

        # Expect a single allocation, even though eager mode would use 2.
        num_allocs = self._count_ops(gm, torch.empty_strided)
        self.assertEqual(num_allocs, 1)

    def test_cat_reinterpret_view(self):
        """
        Test torch.cat using ReinterpretView.
        """
        length = 8

        def foo(x):
            y, z = tuple(torch.randn(length // 2, device=self.device) for _ in range(2))
            return x + torch.cat((y, z))

        args = [torch.randn(length, device=self.device)]

        # Since this test generates random numbers, check metadata only.
        (gm,) = self._compile_and_check(
            foo, args, expected_num_triton_kernels=3, metadata_only=True
        )

        # Check for as_strided. We map ReinterpretView to this.
        num_as_strided = self._count_ops(gm, torch.as_strided)
        self.assertEqual(num_as_strided, 2)

    def test_reshape_output(self):
        """
        Test reshaping the output, which maps to a ReinterpretView.
        """

        def foo(x, y):
            return torch.reshape(x + y, (8,))

        args = [torch.randn((2, 4), device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(foo, args, expected_num_triton_kernels=1)

        # Check for as_strided. We map ReinterpretView to this.
        num_as_strided = self._count_ops(gm, torch.as_strided)
        self.assertEqual(num_as_strided, 1)

    def test_reinterpret_view_floordiv_offset_dynamic(self):
        """
        Test that ReinterpretView with a FloorDiv offset emits valid FX IR
        with SymInt metadata when dynamic shapes are enabled.
        """

        def foo(x):
            n = x.shape[0]
            return x.narrow(0, n // 2, n // 2).contiguous() + 1

        args = [torch.randn(16, 4, device=self.device)]
        (gm,) = self._compile_and_check(
            foo, args, compile_kwargs={"dynamic": True}, metadata_only=True
        )

        as_strided_nodes = gm.graph.find_nodes(
            op="call_function", target=torch.as_strided
        )
        for node in as_strided_nodes:
            offset = node.args[3] if len(node.args) > 3 else None
            if offset is not None and isinstance(offset, torch.fx.Node):
                val = offset.meta.get("val")
                if val is not None:
                    self.assertNotIsInstance(
                        val,
                        torch.SymFloat,
                        "ReinterpretView offset should be SymInt, not SymFloat",
                    )

    def test_reshape_fallback(self):
        """
        Test falling back to aten.reshape. This uses a custom pass to enable more fallbacks.
        """

        def always_fallback(node: torch.fx.Node) -> bool:
            return True

        def foo(x):
            return x.reshape((2, 5))

        args = (torch.randn(10, device=self.device),)
        with patch_custom_fallback_pass(always_fallback):
            (gm,) = self._compile_and_check(foo, args, expected_num_triton_kernels=0)

        # Check for the reshape.
        (reshape_node,) = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.reshape.default
        )

    def test_extern_multi_output(self):
        """
        Test an extern kernel with multiple outputs.
        Also test a graph with multiple outputs.
        """

        def foo(x):
            # largest=False keeps topk an extern kernel (small-k topk with
            # largest=True is decomposed into Triton on CUDA).
            top, idx = torch.topk(x, 2, largest=False)
            return top + 1, idx * 2

        args = [torch.randn(8, device=self.device)]
        (gm,) = self._compile_and_check(foo, args, expected_num_triton_kernels=2)

        # Check for multiple kernel outputs via getitems.
        num_getitems = self._count_ops(gm, operator.getitem)
        self.assertEqual(num_getitems, 2)

        # Check for multiple graph outputs.
        output_node = gm.graph.find_nodes(op="output")[0]
        self.assertEqual(len(output_node.args[0]), 2)

    def test_duplicate_input(self):
        """
        Test duplicated inputs. This will collapse into a single input in the GM.
        """

        args = [torch.randn(4, device=self.device)] * 2
        (gm,) = self._compile_and_check(torch.add, args, expected_num_triton_kernels=1)

        num_placeholders = len(gm.graph.find_nodes(op="placeholder"))
        self.assertEqual(num_placeholders, 1)

    def test_backward(self):
        """
        Test a program with a backward pass.
        """

        x = torch.ones(5, device=self.device)  # input tensor
        y = torch.zeros(3, device=self.device)  # expected output
        w = torch.randn(5, 3, requires_grad=True, device=self.device)
        b = torch.randn(3, requires_grad=True, device=self.device)

        def foo(x, y):
            z = torch.matmul(x, w) + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
            loss.backward()
            return w.grad, b.grad

        # Expect separate forward and backward graphs.
        (forward_gm, backward_gm) = self._compile_and_check(
            foo, (x, y), expected_num_triton_kernels=4
        )

    def test_custom_compiler(self):
        """
        Test a derived backend with a custom compiler.
        """
        offset = 1

        class CustomWrapperCodegen(WrapperFxCodegen):
            def compile_graph(self, gm):
                def compiled_fn(*args):
                    # Adds an offset to the program's outputs.
                    outputs = gm(*args)
                    return pytree.tree_map(lambda x: x + 1, outputs)

                return compiled_fn

        args = [torch.randn(8, device=self.device) for _ in range(2)]
        custom_backend = common.DeviceCodegen(
            TritonScheduling, CustomWrapperCodegen, None
        )
        with unittest.mock.patch.dict(
            common.device_codegens, {self.device: custom_backend}
        ):
            func = torch.add
            opt = torch.compile(func)
            result = opt(*args)

        # Check the output is offset from eager mode.
        ref = func(*args)
        self.assertFalse(same(result, ref))
        self.assertNotEqual(offset, 0)
        self.assertTrue(same(result - offset, ref))

    def test_dynamic_shapes_and_strides(self):
        """
        Test a graph with dynamic shapes and strides.
        """

        static_dims = (8, 8)

        def get_input():
            full_size = (16, 8)
            full = torch.randn(full_size, device=self.device)
            view = torch.as_strided(full, static_dims, full.stride())
            return view

        func = torch.add
        args = [get_input() for _ in range(2)]
        (gm,) = self._compile_and_check(func, args, compile_kwargs={"dynamic": True})

        # Check for a symbolic output shape.
        (empty_strided,) = gm.graph.find_nodes(
            op="call_function", target=torch.empty_strided
        )
        example_tensor = empty_strided.meta["val"]
        symbolic_dims = example_tensor.shape
        self.assertEqual(len(symbolic_dims), len(static_dims))

        # Check for symbolic output strides.
        (stride, one) = example_tensor.stride()
        self.assertEqual(one, sympy.S.One)

        # Find the size symbols, and check for a corresponding placeholders defining them.
        for symbol in itertools.chain(symbolic_dims, [stride]):
            self.assertTrue(isinstance(symbol, torch.SymInt))
            (placeholder,) = [
                node
                for node in gm.graph.find_nodes(op="placeholder")
                if node.name == str(symbol)
            ]
            self.assertEqual(placeholder.meta["val"], symbol)

    @parametrize(
        "shape",
        [
            (20,),
            (50, 30),
            (50, 30, 40),
        ],
    )
    @torch._inductor.config.patch(
        {
            "pad_dynamic_shapes": True,
            "comprehensive_padding": True,
            "padding_alignment_bytes": 32,
            "pad_outputs": True,
        }
    )
    def test_dynamic_shapes_with_padding(self, shape):
        """
        Test a graph with dynamic shapes with padding.
        """

        def get_input(shape):
            pad_size = list(shape)
            pad_size[-1] = ((shape[-1] + 7) // 8) * 8
            pad = torch.randn(pad_size, dtype=torch.float32, device=self.device)
            view = torch.as_strided(pad, shape, pad.stride())
            return view

        args = [get_input(shape) for _ in range(2)]
        (gm,) = self._compile_and_check(
            torch.add, args, compile_kwargs={"dynamic": True}
        )

        # Check for a symbolic output shape.
        (empty_strided,) = gm.graph.find_nodes(
            op="call_function", target=torch.empty_strided
        )
        example_tensor = empty_strided.meta["val"]
        symbolic_dims = example_tensor.shape
        symbolic_strides = example_tensor.stride()

        align_elems = 32 // args[0].dtype.itemsize
        expected_strides = [1 for _ in range(len(shape))]
        for i in range(len(shape) - 1, 0, -1):
            expected_strides[i - 1] = align_elems * (
                ((expected_strides[i] * symbolic_dims[i]) + align_elems - 1)
                // align_elems
            )
        for i, j in zip(symbolic_strides, expected_strides):
            self.assertEqual(i, j)

    def test_dynamic_shapes_precomputed_size(self):
        """
        Test dynamic shapes where a kernel's size arg is precomputed.
        """
        func = torch.add
        args = [
            torch.randn(shape, device=self.device) for shape in [(7, 12, 9), (7, 1, 1)]
        ]
        (gm,) = self._compile_and_check(func, args, compile_kwargs={"dynamic": True})

        # Check for the precomputed size arg.
        (triton_node,) = gm.graph.find_nodes(
            op="call_function", target=triton_kernel_wrapper_mutation
        )
        self.assertIn("ks0", triton_node.kwargs["kwargs"])

    def test_dynamic_launch_grid_calc(self):
        """
        Test the dynamic launch grid calculation.
        """

        func = torch.add
        args = [torch.randn(shape, device=self.device) for shape in [(7, 12), (7, 1)]]
        (gm,) = self._compile_and_check(func, args, compile_kwargs={"dynamic": True})

        # Check for the precomputed size arg.
        (triton_node,) = gm.graph.find_nodes(
            op="call_function", target=triton_kernel_wrapper_mutation
        )
        self.assertIn("grid", triton_node.kwargs)
        self.assertIn("xnumel", triton_node.kwargs["kwargs"])
        self.assertIn("XBLOCK", triton_node.kwargs["kwargs"])
        grid = triton_node.kwargs["grid"][0]
        xnumel = triton_node.kwargs["kwargs"]["xnumel"].meta["val"]
        xblock = triton_node.kwargs["kwargs"]["XBLOCK"]
        self.assertEqual(grid[0].meta["val"], -(-xnumel // xblock))
        self.assertEqual(grid[1], 1)
        self.assertEqual(grid[2], 1)

    @config.patch({"trace.enabled": True})
    @unittest.mock.patch("torch._inductor.debug.DebugFormatter.output_code")
    def test_debug(self, mock_output_code):
        # Compile in debug mode.
        args = [torch.randn(11, device=self.device) for _ in range(2)]
        self._compile_and_check(torch.sub, args)

        # Check the output code for a Triton kernel call.
        mock_output_code.assert_called_once()
        (output_filename,) = mock_output_code.call_args.args
        with open(output_filename) as f:
            output_code = f.read()
        self.assertIn("triton_kernel_wrapper_mutation", output_code)

    @parametrize(
        "const",
        (1, 1.5, True, False),
    )
    def test_export_const_placeholder(self, const):
        """
        Test that we can compile a graph coming from torch.export with a constant input.
        """

        class TestModule(torch.nn.Module):
            def forward(self, x, y):
                return x + y + 1

        args = (torch.randn(8, device=self.device), const)
        mod = TestModule()
        export_gm = torch.export.export(mod, args).module()

        def compile_module(*inps):
            torch._inductor.compile(export_gm, inps)

        (inductor_gm,) = self._run_and_capture_graphs(compile_module, args)
        result = inductor_gm(*args)
        ref = mod(*args)

        self.assertTrue(same(ref, result))

    def test_scatter_fallback_scalar_src(self):
        """
        Test a special case where ScatterFallback takes a scalar 'src' argument.
        """

        def foo(input_):
            dim = 0
            src = 1.5
            return torch.ops.aten.scatter(input_, dim, index, src)

        length = 8
        index = torch.randint(length, (length,), device=self.device)
        input_ = torch.randn(length, device=self.device)
        with DeterministicGuard(True):
            (gm,) = self._compile_and_check(
                foo,
                (input_,),
            )

        # Check for the fallback op.
        num_fallback = self._count_ops(gm, torch.ops.aten.scatter_.value)
        self.assertEqual(num_fallback, 1)

    @config.patch("partitioned_scatter_enabled", False)
    def test_index_put_fallback(self):
        """
        Test the deterministic fallback for index_put.
        """
        length = 8
        out, values = [torch.randn(length, device=self.device) for _ in range(2)]
        indices = (torch.randint(length, (length,), device=self.device),)
        accumulate = True
        with DeterministicGuard(True):
            (gm,) = self._compile_and_check(
                torch.index_put,
                (out, indices, values, accumulate),
                expected_num_triton_kernels=1,
            )

        # Check for the fallback op.
        self.assertEqual(self._count_ops(gm, torch.ops.aten.index_put_.default), 1)

    def test_scatter_reduce_fallback(self):
        """
        Test the customized wrapper codegen for ScatterFallback ops.
        """
        fallback_op = torch.ops.aten.scatter_reduce_.two

        def foo(out, index, src):
            dim = 0
            out = fallback_op(out, dim, index, src, reduce="amax", include_self=False)
            return out + 1

        length = 8
        out, src = [torch.randn(length, device=self.device) for _ in range(2)]
        index = torch.randint(length, (length,), device=self.device)
        (gm,) = self._compile_and_check(
            foo, (out, index, src), expected_num_triton_kernels=2
        )

        # Check for the fallback.
        self.assertEqual(self._count_ops(gm, fallback_op), 1)

    @parametrize("pred", (False, True))
    def test_cond_subgraph(self, pred: bool):
        """
        Test a model with subgraphs.
        """

        def foo(pred, x):
            return torch.cond(pred, torch.cos, torch.sin, [x]) + 1

        x = torch.randn((2, 3), device=self.device)
        pred_tensor = torch.tensor([pred], device=self.device)
        gm = self._compile_and_check(
            foo, [pred_tensor, x], expected_num_triton_kernels=3
        )[-1]

        # Check for subgraphs.
        subgm_getattrs = list(gm.graph.find_nodes(op="get_attr"))
        self.assertEqual(len(subgm_getattrs), 2)
        for subgm_getattr in subgm_getattrs:
            target = subgm_getattr.name
            self.assertTrue(isinstance(getattr(gm, target), torch.fx.GraphModule))

    @parametrize("idx", (0, 1, 2))
    def test_switch_subgraph(self, idx: int):
        x = torch.randn((2, 3), device=self.device)
        idx_tensor = torch.tensor(idx, device=self.device)
        model = SwitchModels.Simple()
        gm = self._compile_and_check(
            model, [idx_tensor, x], expected_num_triton_kernels=4
        )[-1]

        # The FX graph should call torch.ops.higher_order.switch (not cond).
        switch_nodes = list(
            gm.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.switch
            )
        )
        self.assertEqual(len(switch_nodes), 1)

        # Each branch should be a subgraph GraphModule attached as an attribute.
        subgm_getattrs = list(gm.graph.find_nodes(op="get_attr"))
        self.assertEqual(len(subgm_getattrs), 3)
        for subgm_getattr in subgm_getattrs:
            target = subgm_getattr.name
            self.assertTrue(isinstance(getattr(gm, target), torch.fx.GraphModule))

    @parametrize("pred", (False, True))
    def test_cond_no_operands(self, pred: bool):
        """
        Test torch.cond when the subgraphs take no inputs.
        """

        length = 8

        def true_fn():
            return torch.zeros(length, device=self.device)

        def false_fn():
            return true_fn() + 5

        def foo(pred):
            return torch.cond(pred, true_fn, false_fn, ())

        pred_tensor = torch.tensor([pred], device=self.device)
        self._compile_and_check(foo, [pred_tensor], expected_num_triton_kernels=2)

    @parametrize("enable_tuning", (False, True))
    @parametrize("use_dynamic_shapes", (False, True))
    def test_autotune(self, use_dynamic_shapes: bool, enable_tuning: bool):
        orig_run = torch._inductor.runtime.triton_heuristics.CachingAutotuner.run
        called = False

        def run(*args, **kwargs):
            nonlocal called
            called = True
            return orig_run(*args, **kwargs)

        args = [torch.randn(8, device=self.device) for _ in range(2)]

        with (
            config.patch("triton.autotune_at_compile_time", enable_tuning),
            unittest.mock.patch.object(
                torch._inductor.runtime.triton_heuristics.CachingAutotuner, "run", run
            ),
        ):
            # Compile and check that the tuner was called.
            self.assertFalse(called)
            (gm,) = self._compile_and_check(
                torch.mul, args, compile_kwargs={"dynamic": use_dynamic_shapes}
            )
            self.assertEqual(called, enable_tuning)

        # Check for a symbolic output shape.
        (empty_strided,) = gm.graph.find_nodes(
            op="call_function", target=torch.empty_strided
        )
        (shape, stride) = empty_strided.args
        if use_dynamic_shapes:
            self.assertEqual(type(shape[0]), torch.fx.Node)

    @config.patch("triton.autotune_at_compile_time", True)
    def test_autotune_skips_kernels_with_device_asserts(self):
        # Tuning runs kernels on zeros. There the gather reads row 64 of 64, and
        # launching it would trip its device-side bounds assert.
        w = torch.randn(64, 32, device=self.device)
        idx = torch.full((128,), -64, device=self.device)
        tuner = torch._inductor.runtime.triton_heuristics.CachingAutotuner
        with unittest.mock.patch.object(
            tuner, "run", autospec=True, side_effect=tuner.run
        ) as tuned:
            self._compile_and_check(lambda w, idx: w[idx + 64] * 2, [w, idx])
        tuned.assert_not_called()

    def test_custom_triton(self):
        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=16)
            return output

        args = [torch.randn(32, device=self.device) for _ in range(2)]
        self._compile_and_check(add, args)

    @parametrize("constexpr_first", (False, True))
    def test_custom_triton_constexpr_launch_grid(self, constexpr_first: bool):
        """
        Test a user kernel whose constexpr arg is smaller than its grid.
        The launcher omits constexprs, so they must not displace the other
        args or the grid read from the end of the args.
        """

        @triton.jit
        def add_kernel_constexpr_last(
            in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr
        ):
            offsets = tl.program_id(axis=0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            tl.store(out_ptr + offsets, x + y, mask=mask)

        @triton.jit
        def add_kernel_constexpr_first(
            BLOCK_SIZE: tl.constexpr, in_ptr0, in_ptr1, out_ptr, n_elements
        ):
            offsets = tl.program_id(axis=0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            tl.store(out_ptr + offsets, x + y, mask=mask)

        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()
            grid = (triton.cdiv(n_elements, 4),)
            if constexpr_first:
                add_kernel_constexpr_first[grid](4, x, y, output, n_elements)
            else:
                add_kernel_constexpr_last[grid](x, y, output, n_elements, BLOCK_SIZE=4)
            return output

        args = [torch.randn(32, device=self.device) for _ in range(2)]
        (gm,) = self._compile_and_check(add, args)
        (triton_node,) = gm.graph.find_nodes(
            op="call_function", target=triton_kernel_wrapper_mutation
        )
        self.assertEqual(triton_node.kwargs["grid"], [(8, 1, 1)])

    def test_custom_triton_constexpr_between_args(self):
        """
        Test a user kernel with constexprs between its regular args.
        """

        @triton.autotune(configs=[triton.Config({"BLOCK_SIZE": 16})], key=["n"])
        @triton.jit
        def scale_kernel(
            in_ptr,
            out_ptr,
            n,
            HAS_LIMIT: tl.constexpr,
            limit,
            BLOCK_SIZE: tl.constexpr,
            bias_ptr,
            scale,
        ):
            offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n
            x = tl.load(in_ptr + offsets, mask=mask)
            if HAS_LIMIT:
                x = tl.where(offsets < limit, x, 0.0)
            if bias_ptr is not None:
                x += tl.load(bias_ptr + offsets, mask=mask)
            tl.store(out_ptr + offsets, x * scale, mask=mask)

        def scale(x: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n = output.numel()

            def grid(meta):
                return (triton.cdiv(n, meta["BLOCK_SIZE"]),)

            scale_kernel[grid](x, output, n, True, 24, bias_ptr=None, scale=0.5)
            return output

        args = [torch.randn(32, device=self.device)]
        (gm,) = self._compile_and_check(scale, args)

        # Check the launch grid and the args that follow a constexpr.
        (triton_node,) = gm.graph.find_nodes(
            op="call_function", target=triton_kernel_wrapper_mutation
        )
        self.assertEqual(triton_node.kwargs["grid"][0], (2, 1, 1))
        kwargs = triton_node.kwargs["kwargs"] | kernel_side_table.get_constant_args(
            triton_node.kwargs["constant_args_idx"]
        )
        self.assertEqual(kwargs["n"], 32)
        self.assertEqual(kwargs["limit"], 24)
        self.assertIsNone(kwargs["bias_ptr"])
        self.assertEqual(kwargs["scale"], 0.5)

    def test_output_slice_view(self):
        """
        Test when the output is a view of the input.
        The sliced strides create a TensorBox in the output IR.
        """

        def foo(x):
            return x[0:2:2].T[3:].squeeze(0)

        args = [torch.rand([4, 4, 4, 4], device=self.device)]
        self._compile_and_check(foo, args, expected_num_triton_kernels=0)

    def test_fallback_tuple_constant_arg(self):
        """
        Test a fallback op with tuple constant argument.
        Check that tuple arguments are not flattened during codegen.
        """

        def foo(x):
            # permute with a tuple argument
            return torch.permute(x, (0, 2, 1))

        # Use complex64 to force permute to become a fallback op
        args = [torch.randn(2, 3, 4, dtype=torch.complex64, device=self.device)]

        (gm,) = self._compile_and_check(foo, args, expected_num_triton_kernels=0)

        # Check for the fallback kernel with permute
        num_fallback = self._count_ops(gm, torch.ops.aten.permute.default)
        self.assertEqual(num_fallback, 1)

        # Verify the permute node has the correct tuple argument
        permute_node = next(
            iter(
                gm.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.permute.default
                )
            )
        )

        # The second argument should be the permutation (0, 2, 1)
        # Check that it's not flattened
        perm_arg = permute_node.args[1]
        self.assertIsInstance(
            perm_arg, list, "Permutation argument should not be flattened"
        )
        self.assertEqual(len(perm_arg), 3)
        self.assertEqual(tuple(perm_arg), (0, 2, 1))


@requires_gpu_and_triton
@instantiate_parametrized_tests
class AOTFxirTestCase(InductorTestCase):
    device = GPU_TYPE

    def check(
        self,
        model,
        inp,
        dynamic_shapes=None,
        strict=False,
        check_fn=same,
        options=None,
        check_assertions=False,
    ) -> torch.fx.GraphModule:
        with torch.no_grad():
            ep = torch.export.export(
                model, inp, dynamic_shapes=dynamic_shapes, strict=strict
            )
            gm = torch._inductor.aot_compile(
                ep.module(),
                inp,
                options={"fx_wrapper": True, **test_config, **(options or {})},
            )
            # Flatten args for fx_wrapper gm
            flat_args, _ = pytree.tree_flatten(inp)
            self.assertTrue(check_fn(model(*inp), gm(*flat_args)))

            assert_nodes = (
                FxirTestCase._get_assert_nodes(gm) if check_assertions else set()
            )
            for node in gm.graph.nodes:
                if (
                    node.op == "call_function"
                    and node.target != triton_kernel_wrapper_mutation
                    and node not in assert_nodes
                ):
                    self.assertTrue(node.meta.get("val", None) is not None)

            return gm

    @parametrize("flag", (True, False))
    def test_bool_placeholder(self, flag):
        class M(torch.nn.Module):
            def forward(self, x, flag, y):
                return x + y if flag else x - y

        args = (
            torch.randn(8, device=self.device),
            flag,
            torch.randn(8, device=self.device),
        )
        gm = self.check(M(), args)
        placeholders = list(gm.graph.find_nodes(op="placeholder"))
        self.assertEqual(len(placeholders), len(args))
        self.assertIs(placeholders[1].meta["val"], flag)

    def test_size_assert_rejects_invalid_metadata(self):
        class M(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        inp = tuple(torch.ones(4, 8, device=self.device) for _ in range(2))
        gm = self.check(M(), inp, options={"size_asserts": True}, check_assertions=True)
        self.assertEqual(gm(*inp), M()(*inp))
        for index in range(2):
            with self.subTest(index=index):
                invalid = list(inp)
                invalid[index] = torch.ones(4, 16, device=self.device)
                with self.assertRaisesRegex(AssertionError, "input"):
                    gm(*invalid)

    def test_extern_size_assert_preserves_dtype_check(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.sin(x)

        x = torch.randn(8, device=self.device)
        with patch_custom_fallback_pass(lambda node: node.target == aten.sin.default):
            gm = self.check(
                M(), (x,), options={"size_asserts": True}, check_assertions=True
            )
        gm.graph.eliminate_dead_code()
        gm.recompile()
        self.assertEqual(gm(x), M()(x))
        with self.assertRaisesRegex(RuntimeError, "expected dtype"):
            gm(x.double())

    def test_extern_size_assert_preserves_symbolic_expressions(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.sin(torch.cat((x, x, x[:1])))

        with patch_custom_fallback_pass(lambda node: node.target == aten.sin.default):
            gm = self.check(
                M(),
                (torch.randn(4, device=self.device),),
                dynamic_shapes=({0: Dim("length", min=2)},),
                options={"size_asserts": True},
                check_assertions=True,
            )
        for size in (3, 7):
            x = torch.randn(size, device=self.device)
            self.assertEqual(gm(x), M()(x))

    @parametrize("value", (0x7FC00000, 0x7F800000))
    def test_output_nan_assert_without_input_or_kernel_check(self, value):
        class M(torch.nn.Module):
            def forward(self, x):
                return x.view(torch.float32)

        x = torch.full((8,), 0x3F800000, dtype=torch.int32, device=self.device)
        gm = self.check(M(), (x,), options={"nan_asserts": True}, check_assertions=True)
        self.assertFalse(
            gm.graph.find_nodes(
                op="call_function", target=triton_kernel_wrapper_mutation
            )
        )
        gm.graph.eliminate_dead_code()
        gm.recompile()
        self.assertEqual(gm(x), M()(x))
        invalid = torch.full((8,), value, dtype=torch.int32, device=self.device)
        with self.assertRaises(AssertionError):
            gm(invalid)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_scalar_assert_rejects_negative_count(self):
        class M(torch.nn.Module):
            def forward(self, x, count):
                n = count.item()
                torch._check(n >= 0)
                return x + n

        x = torch.ones(8, device=self.device)
        count = torch.tensor(2, device=self.device)
        gm = self.check(
            M(),
            (x, count),
            options={"scalar_asserts": True},
            check_assertions=True,
        )
        self.assertEqual(gm(x, count), M()(x, count))
        with self.assertRaisesRegex(RuntimeError, r"u\d+ >= 0"):
            gm(x, torch.tensor(-1, device=self.device))

    def test_aoti_fx_add(self):
        class M(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        inp = (torch.ones(3, device=self.device), torch.ones(3, device=self.device))
        self.check(M(), inp)

    @requires_gpu()
    @parametrize(
        "input_dtype,dtype",
        (
            (torch.uint8, torch.float8_e4m3fn),
            (torch.float16, torch.bfloat16),
            (torch.uint8, torch.uint8),
        ),
    )
    @parametrize("offset", (0, 16))
    def test_reinterpret_dtype_view(self, input_dtype, dtype, offset):
        class M(torch.nn.Module):
            def forward(self, x):
                return x.view(dtype)[offset : offset + 32].reshape(2, 16)

        # Citrine C3: create inputs directly on the test device.
        x = torch.arange(64, dtype=input_dtype, device=self.device)
        model = M()
        gm = self.check(
            model, (x,), check_fn=lambda ref, res: same(ref.float(), res.float())
        )
        result = gm(x)
        expected = model(x)

        self.assertEqual(result.dtype, expected.dtype)
        self.assertEqual(result.device, x.device)
        self.assertEqual(result.shape, expected.shape)
        self.assertEqual(result.stride(), expected.stride())
        self.assertEqual(result.storage_offset(), expected.storage_offset())
        self.assertEqual(result.view(torch.uint8), expected.view(torch.uint8))
        self.assertEqual(
            result.untyped_storage().data_ptr(), x.untyped_storage().data_ptr()
        )
        (output,) = gm.graph.find_nodes(op="output")
        self.assertEqual(output.args[0].meta["val"].dtype, dtype)

    @requires_gpu()
    @parametrize("offset", (0, 16))
    def test_reinterpret_dtype_view_extern_kernel(self, offset):
        class M(torch.nn.Module):
            def forward(self, x, y):
                view = x.view(torch.bfloat16)[offset : offset + 32].reshape(2, 16)
                return torch.mm(view, y)

        x = torch.arange(64, dtype=torch.float16, device=self.device)
        y = torch.ones(16, 16, dtype=torch.bfloat16, device=self.device)
        gm = self.check(M(), (x, y))

        (mm,) = gm.graph.find_nodes(op="call_function", target=torch.ops.aten.mm.out)
        self.assertEqual(mm.args[0].meta["val"].dtype, torch.bfloat16)

    @requires_gpu()
    def test_aoti_fx_parallel_compile_reloads_triton_kernel(self):
        class M(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        shutdown_compile_workers()
        try:
            with config.patch(worker_start_method="subprocess", compile_threads=4):
                with fresh_cache():
                    AsyncCompile.wait_pool_ready()
                    self.assertTrue(AsyncCompile.use_process_pool())

                    inp = (
                        torch.ones(3, device=self.device),
                        torch.ones(3, device=self.device),
                    )
                    with torch.no_grad():
                        ep = torch.export.export(M(), inp)
                        gm = torch._inductor.aot_compile(
                            ep.module(),
                            inp,
                            options={
                                "fx_wrapper": True,
                                **test_config,
                                "compile_threads": 4,
                            },
                        )

                    triton_nodes = [
                        node
                        for node in gm.graph.nodes
                        if (
                            node.op == "call_function"
                            and node.target == triton_kernel_wrapper_mutation
                        )
                    ]
                    self.assertEqual(len(triton_nodes), 1)
                    kernel = kernel_side_table.get_kernel(
                        triton_nodes[0].kwargs["kernel_idx"]
                    )
                    self.assertIsNotNone(kernel.fn)

                    flat_args, _ = pytree.tree_flatten(inp)
                    self.assertTrue(same(M().to(self.device)(*inp), gm(*flat_args)))
        finally:
            shutdown_compile_workers()

    def test_aoti_fx_const(self):
        class M(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.device = device
                self.a = torch.nn.Parameter(torch.ones(3, device=self.device))
                self.b = torch.ones(3, device=self.device)

            def forward(self, x, y):
                return x + y + self.a + self.b + torch.tensor(3, device=self.device)

        inp = (torch.ones(3, device=self.device), torch.ones(3, device=self.device))
        self.check(M(self.device), inp)

    def test_aoti_fx_linear(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 3)

            def forward(self, x):
                return self.linear(x)

        inp = (torch.ones(3, 3, device=self.device),)
        self.check(M().to(self.device), inp)

    def test_aoti_fx_dynamic(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                return x + y

        inp = (torch.ones(3, device=self.device), torch.ones(3, device=self.device))
        self.check(
            M().to(device=self.device),
            inp,
            dynamic_shapes=({0: Dim.DYNAMIC}, {0: Dim.DYNAMIC}),
        )

    def test_custom_triton_view_arg(self):
        # The mm output's halves reach the kernel as reinterpret_tensor(...) views.
        n = 8

        class Model(torch.nn.Module):
            def forward(self, x, w):
                t = torch.mm(x, w).view(-1)
                output = torch.zeros(n, device=x.device)
                add_kernel[(1,)](t[:n], t[n:], output, n, BLOCK_SIZE=n)
                return output

        inp = (
            torch.randn(2 * n, 4, device=self.device),
            torch.randn(4, 1, device=self.device),
        )
        self.check(Model().to(device=self.device), inp, strict=True)

    def test_custom_triton_autotune_dynamic(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                output = torch.zeros_like(x)
                x_elements = output.size()[0]
                y_elements = output.size()[1]

                def grid(meta):
                    return (
                        triton.cdiv(x_elements, meta["BLOCK_SIZE_X"]),
                        triton.cdiv(y_elements, meta["BLOCK_SIZE_Y"]),
                    )

                add_kernel_2d_autotuned[grid](x, y, output, x_elements, y_elements)

                return output

        num_dims = 2
        dims = [10] * num_dims
        x = torch.randn(*dims, device=self.device)
        y = torch.randn(*dims, device=self.device)
        dim0_x = Dim("dim0_x", min=1, max=10)
        dim0_y = Dim("dim0_y", min=1, max=10)
        dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_y}}
        self.check(
            Model().to(device=self.device),
            (x, y),
            dynamic_shapes=dynamic_shapes,
            strict=True,
        )

    def test_custom_backend(self):
        """
        Test registering a custom FX backend.
        """
        called = False

        class CustomWrapperCodegen(WrapperFxCodegen):
            def compile_graph(self, gm):
                """
                Simply records whether this override was called.
                """
                nonlocal called
                called = True
                return super().compile_graph(gm)

        class M(torch.nn.Module):
            def forward(self, x):
                return x + 1

        # Register a custom FX backend.
        custom_backend = common.DeviceCodegen(
            TritonScheduling,
            PythonWrapperCodegen,
            fx_wrapper_codegen=CustomWrapperCodegen,
        )
        with unittest.mock.patch.dict(
            common.device_codegens, {self.device: custom_backend}
        ):
            # The backend should not have been called yet.
            self.assertFalse(called)

            inp = (torch.randn(8, device=self.device),)
            self.check(M().to(self.device), inp)

        # Now the backend should have been called.
        self.assertTrue(called)

    @parametrize(
        "expr",
        [
            (2 * Dim("x") + 1),
            (Dim("x", min=3) - 3),
        ],
    )
    def test_dynamic_input_expr(self, expr: sympy.Expr):
        """
        Test dynamic shapes with a nontrivial input expression.
        """

        class M(torch.nn.Module):
            def forward(self, x):
                return x.reshape(x.shape[0] * x.shape[1]) + x.shape[1]

        dynamic_shapes = {"x": {0: expr}}
        inp = (torch.randn((5, 4), device=self.device),)
        gm = self.check(M().to(self.device), inp, dynamic_shapes=dynamic_shapes)

        # Check for dynamic size ops.
        self.assertEqual(
            len(
                gm.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.sym_size.int
                )
            ),
            1,
        )

    @parametrize("pred", (False, True))
    def test_cond_multi_inputs_and_outputs(self, pred):
        """
        Test torch.cond and check the output graphs.
        """

        class M(torch.nn.Module):
            def forward(self, pred, x, y):
                def true_fn(x, y):
                    return torch.tanh(x), torch.relu(y)

                def false_fn(x, y):
                    return tuple(t / 2 for t in true_fn(x, y))

                return torch.cond(pred, true_fn, false_fn, (x, y))

        pred = torch.tensor([True], device=self.device)
        (x, y) = [torch.randn(8, device=self.device) for _ in range(2)]
        gm = self.check(M(), (pred, x, y))

        # Check the graph.
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, arg0_1, arg1_1, arg2_1):
    false_graph_0 = self.false_graph_0
    true_graph_0 = self.true_graph_0
    cond = torch.ops.higher_order.cond(arg0_1, true_graph_0, false_graph_0, (arg1_1, arg2_1));  arg0_1 = true_graph_0 = false_graph_0 = arg1_1 = arg2_1 = None
    buf1 = cond[0]
    buf2 = cond[1];  cond = None
    return [buf1, buf2]""",
        )

    def test_dims_dynamic_outer_static_padded_inner(self):
        """
        Test padding on inner dimensions, with dynamic outer dimensions.
        """

        class M(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        def get_input_padded_inner(shape):
            full_shape = shape[:-1] + (shape[-1] * 2,)
            full = torch.randn(full_shape, dtype=torch.float32, device=self.device)
            view = torch.as_strided(full, shape, full.stride())
            return view

        shape = (4, 4, 4)
        args = tuple(get_input_padded_inner(shape) for _ in range(2))
        self.check(
            M(),
            args,
            dynamic_shapes=({0: Dim.DYNAMIC, 1: Dim.DYNAMIC, 2: Dim.STATIC},) * 2,
        )

    @parametrize("length", (4, 8))
    def test_cond_dynamic_shape_pred_scalar_closure(self, length: int):
        """
        Test cond using a predicate computed from dynamic shapes.
        Also test a dynamic scalar computed outside the branches.
        """

        class M(torch.nn.Module):
            def forward(self, x, y):
                z = x.reshape(-1)
                a = y.shape[0]

                def true_fn(x):
                    return x + a

                def false_fn(x):
                    return true_fn(x) / 2

                return torch.cond(x.shape[0] > 5, true_fn, false_fn, (z,))

        (x, y) = [
            torch.randn(shape, device=self.device)
            for shape in [(length // 2,) * 2, (length,)]
        ]
        dynamic_shapes = {
            "x": {0: Dim.DYNAMIC},
            "y": {0: Dim.DYNAMIC},
        }
        self.check(M(), (x, y), dynamic_shapes=dynamic_shapes)

    def test_dynamic_scalar_output(self):
        """
        Test an output scalar from dynamic shapes.
        """

        class M(torch.nn.Module):
            def forward(self, x):
                return x.shape[0] * 3

        x = torch.randn(7, device=self.device)
        self.check(M(), (x,), dynamic_shapes=({0: Dim.DYNAMIC},))

    @parametrize("dynamic", (False, True))
    @parametrize("input_", (1.5, 2, False))
    def test_item(self, input_, dynamic: bool):
        """
        Test calling Tensor.item.
        """

        class M(torch.nn.Module):
            def forward(self, x):
                return x[1].item()

        x = torch.tensor((input_,) * 10)
        d = Dim("s0", min=1)
        dynamic_shapes = ({0: 2 * d},) if dynamic else None
        self.check(M(), (x,), dynamic_shapes=dynamic_shapes)

    @parametrize("pred", (False, True))
    def test_mismatched_branch_dynamic(self, pred: bool):
        """
        Test cond branches with mismatched dynamic shapes.
        """

        # Apply an offset to guarantee the truith of the predicate.
        pred_offset = 1 if pred else -1

        inputs = [
            torch.tensor([pred], device=self.device),
        ] + [torch.randn(10, 20, device=self.device) + pred_offset for _ in range(3)]
        dim0_a = Dim("s0", min=4, max=1024)
        dim0_b = Dim("s1", min=4, max=1024)
        dynamic_shapes = {
            "p": {},
            "x": {0: dim0_a, 1: None},
            "y": {0: dim0_b, 1: None},
            "z": {0: dim0_a, 1: None},
        }

        self.check(
            CondModels.MismatchedOutputSize(),
            tuple(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    def test_const_folded_subgraph(self):
        """
        If a graph only contains a call_module node to a subgraph,
        where the subgraph can be const-folded away,
        validate the fake mode used in FXConverter generation is not None.
        """
        device = self.device
        shape = (5, 10)

        class Submodule(torch.nn.Module):
            def forward(self):
                return torch.randn(*shape, device=device) + 1

        # Create a parent graph with this module as a subgraph and output
        ep = torch.export.export(Submodule(), ())
        parent_graph = torch.fx.Graph()
        call_mod = parent_graph.call_module("sub", args=())
        get_item = parent_graph.call_function(
            operator.getitem, args=(call_mod, slice(None))
        )
        parent_graph.output((get_item,))
        parent = torch.fx.GraphModule({"sub": ep.module()}, parent_graph)

        # Verify FXConverter.generate uses non-null fake mode
        # Intercept _set_node_metadata_hook to ensure fake_mode is not None
        orig_set_hook = torch._inductor.codegen.wrapper_fxir._set_node_metadata_hook
        called = False

        def mock_set_hook(gm: torch.fx.GraphModule, fn):
            nonlocal called
            called = True
            # Please update this check if `fake_mode` is
            # no longer used in FXConverter call to _node_metadata_hook
            self.assertTrue("fake_mode" in fn.keywords)
            self.assertIsNotNone(fn.keywords["fake_mode"])
            return orig_set_hook(gm, fn)

        self.assertFalse(called)
        with unittest.mock.patch.object(
            torch._inductor.codegen.wrapper_fxir,
            "_set_node_metadata_hook",
            mock_set_hook,
        ):
            args = ()
            compiled = torch._inductor.aot_compile(
                parent, args, options={"fx_wrapper": True}
            )
            self.assertTrue(called)

            compiled_out = compiled(*args)
            self.assertEqual(compiled_out.shape, shape)

    def test_reshape_dynamic_ph(self):
        """
        Test dynamic scalars using SymInts placeholder
        """

        class TestModule(torch.nn.Module):
            def forward(self, x, shape):
                return torch.reshape(x, shape) + 2

        ds = {
            "x": (torch.export.Dim.AUTO, torch.export.Dim.AUTO),
            "shape": [torch.export.Dim.AUTO, torch.export.Dim.AUTO],
        }
        args = (torch.randn((12, 14), device=self.device), [6, 28])
        self.check(TestModule(), args, ds)

    def test_reshape_dynamic_tmd(self):
        """
        Test dynamic reshape using shape dependent information
        """

        class TestModule(torch.nn.Module):
            def forward(self, x):
                new_shape = [x.shape[0] // 2, x.shape[1] * 2]
                return torch.reshape(x, new_shape) + 2

        ds = {
            "x": (torch.export.Dim.AUTO, torch.export.Dim.AUTO),
        }
        args = (torch.randn((12, 14), device=self.device),)
        self.check(TestModule(), args, ds)

    def test_extern_kernel_irnode_kwargs(self):
        """
        Test that IR nodes passed as kwargs to extern kernels are properly materialized.
        """

        class TestModule(torch.nn.Module):
            def forward(self, data, offsets):
                return torch.segment_reduce(data, "sum", offsets=offsets)

        length = 10
        data = torch.randn(length, device=self.device)
        offsets = torch.tensor([0, 3, 7, length], dtype=torch.int64, device=self.device)

        self.check(TestModule(), (data, offsets))

    def test_compound_symint_graph_input(self):
        """A compound symbolic graph input binds to a single placeholder.

        The branches close over 2 * y.shape[0] + 1, so the lifted argument
        reaches the converter as a sympy.Add rather than a single Symbol.
        """

        class M(torch.nn.Module):
            def forward(self, x, y):
                a = 2 * y.shape[0] + 1

                def true_fn(t):
                    return t + a

                # Identical branches would share one Triton kernel between
                # two separately converted subgraphs, which FX conversion
                # cannot resolve.
                def false_fn(t):
                    return t + a + 1

                return torch.cond(x.shape[0] > 5, true_fn, false_fn, (x,))

        inp = tuple(torch.randn(numel, device=self.device) for numel in (8, 4))
        gm = self.check(M(), inp, dynamic_shapes=({0: Dim.DYNAMIC}, {0: Dim.DYNAMIC}))

        # The lifted argument is a placeholder of the branch subgraphs, not of
        # the parent graph. Check each branch on its own: one symbolic
        # placeholder holding the whole expression, so neither branch fell back
        # to taking the constituent symbol instead.
        branches = [
            submod
            for name, submod in gm.named_modules()
            if name and isinstance(submod, torch.fx.GraphModule)
        ]
        self.assertEqual(len(branches), 2, "expected the two cond subgraphs")
        for branch in branches:
            symbolic = [
                node.meta["val"]
                for node in branch.graph.find_nodes(op="placeholder")
                if isinstance(node.meta.get("val"), torch.SymInt)
            ]
            self.assertEqual(len(symbolic), 1)
            expr = symbolic[0].node.expr
            (sym,) = expr.free_symbols
            self.assertEqual(expr, 2 * sym + 1)

    def test_nonlinear_compound_input_rejected(self):
        """A compound input the solver cannot invert fails with a clear error.

        y.shape[0] * y.shape[0] lifts as s**2, which the solver does not invert
        to recover s.
        """

        class M(torch.nn.Module):
            def forward(self, x, y):
                a = y.shape[0] * y.shape[0]

                def true_fn(t):
                    return t + a

                def false_fn(t):
                    return t + a + 1

                return torch.cond(x.shape[0] > 5, true_fn, false_fn, (x,))

        inp = tuple(torch.randn(numel, device=self.device) for numel in (8, 4))
        with self.assertRaisesRegex(InductorError, "Cannot solve input expression"):
            self.check(M(), inp, dynamic_shapes=({0: Dim.DYNAMIC}, {0: Dim.DYNAMIC}))

    def test_underdetermined_compound_input_rejected(self):
        """A compound input holding two unknowns fails with a clear error.

        The branches close over y.shape[0] + z.shape[0] but take neither
        tensor, so one bound value would have to determine both symbols.
        """

        class M(torch.nn.Module):
            def forward(self, x, y, z):
                a = y.shape[0] + z.shape[0]

                def true_fn(t):
                    return t + a

                def false_fn(t):
                    return t + a + 1

                return torch.cond(x.shape[0] > 5, true_fn, false_fn, (x,))

        inp = tuple(torch.randn(numel, device=self.device) for numel in (8, 4, 6))
        with self.assertRaisesRegex(InductorError, "leaves these symbols undefined"):
            self.check(
                M(),
                inp,
                dynamic_shapes=({0: Dim.DYNAMIC}, {0: Dim.DYNAMIC}, {0: Dim.DYNAMIC}),
            )


class TestReplaceFloorDiv(InductorTestCase):
    """
    Tests for floor -> FloorDiv conversion.
    """

    def _check(self, expr: sympy.Expr) -> sympy.Expr:
        # Check that we started with floor's.
        num_floors = expr.count(sympy.floor)
        self.assertGreater(num_floors, 0)

        replaced = replace_floor_div(expr)

        # Check that all floor's were replaced.
        # We should have no more new FloorDiv's than floor's in the original expression,
        # although we can have less due to simplification.
        self.assertEqual(replaced.count(sympy.floor), 0)
        self.assertLessEqual(
            replaced.count(FloorDiv) - expr.count(FloorDiv), num_floors
        )

        def expand_floor_div(
            numerator: sympy.Expr, denominator: sympy.Expr
        ) -> sympy.Expr:
            return sympy.floor(numerator / denominator)

        # Expand FloorDiv back into floor and check for equality.
        self.assertEqual(
            *[
                sympy.simplify(e.replace(FloorDiv, expand_floor_div))
                for e in (replaced, expr)
            ]
        )

        return replaced

    def test_rewrite_floor_div_mul_pow(self):
        x, y = sympy.symbols("x y")
        expr = sympy.floor(x / y)
        self.assertEqual(expr.count(FloorDiv), 0)
        self.assertEqual(expr.count(sympy.core.mul.Mul), 1)
        self.assertEqual(expr.count(sympy.Pow), 1)

        rewritten = self._check(expr)
        self.assertTrue(isinstance(rewritten, FloorDiv))
        self.assertEqual(rewritten.args, (x, y))

    def test_rewrite_floor_div_mul_rational(self):
        x = sympy.Symbol("x")
        expr = sympy.floor(x / 5)
        self.assertEqual(expr.count(FloorDiv), 0)
        self.assertEqual(expr.count(sympy.core.mul.Mul), 1)
        self.assertEqual(expr.count(sympy.Rational), 1)

        rewritten = self._check(expr)
        self.assertTrue(isinstance(rewritten, FloorDiv))
        self.assertEqual(rewritten.args, (x, 5))

    def test_no_rewrite_div(self):
        x, y = sympy.symbols("x y")
        expr = x / y
        self.assertEqual(expr.count(FloorDiv), 0)

        rewritten = replace_floor_div(expr)
        self.assertEqual(rewritten, expr)

    def test_rewrite_floor_div_nested(self):
        x, y = sympy.symbols("x y")
        expr = sympy.floor((sympy.floor(x / 5) + 1) / y)
        self.assertEqual(expr.count(FloorDiv), 0)

        rewritten = self._check(expr)
        self.assertEqual(rewritten.count(FloorDiv), 2)

    def test_rewrite_floor_div_rational_const(self):
        expr = sympy.floor(sympy.S.One / 5, evaluate=False)
        self.assertEqual(expr.count(FloorDiv), 0)
        self.assertEqual(expr.count(sympy.Mul), 0)
        self.assertEqual(expr.count(sympy.Rational), 1)

        # Expression evaluates to a compile time constant
        rewritten = self._check(expr)
        self.assertEqual(rewritten, sympy.S.Zero)

    def test_no_distribute_mul_floordiv(self):
        """
        Test that multiplication doesn't distribute with floor division.
        """
        x = sympy.Symbol("x")
        expr = 2 * sympy.floor(x / 2)
        rewritten = self._check(expr)
        self.assertEqual(rewritten.count(sympy.Mul), 1)
        self.assertEqual(rewritten.count(FloorDiv), 1)

    def test_rational_multi_pows(self):
        """
        Test an expression with a rational and multiple pows.
        """
        x, y, z = sympy.symbols("x y z")
        expr = sympy.floor((x / 5) * (y**2) * (z**3))
        mul = expr.args[0]
        self.assertTrue(isinstance(mul, sympy.Mul))
        self.assertTrue(isinstance(mul.args[0], sympy.Rational))
        self.assertEqual(expr.count(sympy.Pow), 2)
        rewritten = self._check(expr)
        self.assertEqual(rewritten.count(FloorDiv), 1)

    def test_variable_exp(self):
        """
        Test pow when the exponent is a variable.
        """
        x = sympy.Symbol("x", positive=True)
        expr = sympy.floor(2**-x)
        replaced = self._check(expr)

        # Check that x went to the denominator.
        self.assertEqual(replaced.args, (1, 2**x))

    def test_launch_grid_dynamic_padding(self):
        """
        Test a complex launch grid expression arising from padding with dynamic shapes.
        """
        x, y = sympy.symbols("x y")
        expr = sympy.floor(-FloorDiv(x * y, 2) / FloorDiv(-x * y, 131070))
        self._check(expr)


class TestFxKernelCall(InductorTestCase):
    def test_call_controls_launcher_reuse(self):
        get_stream = MagicMock()

        class RunCall(FxKernelCall):
            @staticmethod
            @functools.cache
            def launcher(kernel):
                return lambda *args: kernel.run(*args, stream=get_stream())

            def make_launcher(self, kernel, line):
                return self.launcher(kernel)

        class SymbolCall(FxKernelCall):
            def make_launcher(self, kernel, line):
                name, device = line.kernel_name, line.device
                return lambda *args: getattr(kernel, name)(*args, get_stream(device))

        device = torch.device("cuda", 0)
        run, gemm = MagicMock(), MagicMock()
        library = Future()
        library.set_result(SimpleNamespace(gemm=gemm))
        module = SimpleNamespace(dsl=MagicMock(run=run), gemm=library)
        with V.set_graph_handler(MagicMock()), V.set_fake_mode(FakeTensorMode()):
            wrapper = WrapperFxCodegen()
            wrapper.define_kernel("dsl", "load_dsl()")
            wrapper.define_kernel("gemm", "load_library()")
            wrapper.generate_kernel_call("triton", [], device=device, triton=True)
            for arg in (1, 2):
                # A .run() kernel uses triton=True in the text wrapper.
                wrapper.generate_kernel_call(
                    "dsl", [arg], device=device, triton=True, fx_call=RunCall(())
                )
                wrapper.generate_kernel_call(
                    "gemm",
                    [arg],
                    device=torch.device("cuda", arg - 1),
                    triton=False,
                    fx_call=SymbolCall(()),
                )
            converter = FxConverter(wrapper.lines, "", {}, [], {}, False)
            with (
                unittest.mock.patch.object(PyCodeCache, "load", return_value=module),
                unittest.mock.patch.object(converter, "_generate_triton_call") as emit,
            ):
                gm = converter.generate()

        emit.assert_called_once()
        self.assertEqual(emit.call_args.args[0].kernel_name, "triton")
        launches = gm.graph.find_nodes(
            op="call_function", target=compiled_kernel_wrapper_mutation
        )
        dsl, gemm_idx, dsl_again, gemm_again = (
            node.kwargs["kernel_idx"] for node in launches
        )
        self.assertEqual(dsl, dsl_again)
        self.assertNotEqual(gemm_idx, gemm_again)
        get_stream.assert_not_called()
        get_stream.side_effect = [41, 41, 42, 42]
        gm()
        get_stream.assert_has_calls(
            [call(), call(device), call(), call(torch.device("cuda", 1))]
        )
        run.assert_has_calls([call(1, stream=41), call(2, stream=42)])
        gemm.assert_has_calls([call(1, 41), call(2, 42)])

    def test_compiled_calls_share_callable_but_track_writes_per_call(self):
        with V.set_graph_handler(MagicMock()):
            wrapper = WrapperFxCodegen()
            wrapper.define_kernel("kernel", "load_kernel()")
            for index in (0, 1):
                wrapper.generate_kernel_call(
                    "kernel",
                    ["x", "y", index],
                    triton=False,
                    fx_call=CompiledKernelCall(mutated_arg_indices=(index,)),
                )

        converter = FxConverter(wrapper.lines, "", {}, [], {}, False)
        graph = converter.gm.graph
        x = converter.buffer_to_node["x"] = graph.placeholder("x")
        y = converter.buffer_to_node["y"] = graph.placeholder("y")
        kernel = MagicMock()
        module = MagicMock(kernel=LambdaFuture(lambda: kernel))
        with unittest.mock.patch.object(PyCodeCache, "load", return_value=module):
            for line in wrapper.lines:
                line.codegen_fx(converter)(line)

        first, second = graph.find_nodes(
            op="call_function", target=compiled_kernel_wrapper_mutation
        )
        kernel_idx = first.kwargs["kernel_idx"]
        self.assertIs(compiled_kernel_side_table.get_kernel(kernel_idx), kernel)
        self.assertEqual(second.kwargs["kernel_idx"], kernel_idx)
        self.assertEqual(first.kwargs["args"], (x, y, 0))
        self.assertEqual(second.kwargs["args"], (x, y, 1))
        self.assertEqual(first.kwargs["mutated_arg_indices"], (0,))
        self.assertEqual(second.kwargs["mutated_arg_indices"], (1,))

    def test_unsupported_call_is_rejected_before_loading_definitions(self):
        with V.set_graph_handler(MagicMock()):
            wrapper = WrapperFxCodegen()
            wrapper.define_kernel("unsupported", "load_kernel()")
            wrapper.generate_kernel_call("unsupported", [], triton=False)
        converter = FxConverter(wrapper.lines, "", {}, [], {}, False)
        with unittest.mock.patch.object(PyCodeCache, "load") as load:
            with self.assertRaisesRegex(
                NotImplementedError, "FxKernelCall.*unsupported"
            ):
                converter.generate()
            load.assert_not_called()

    def test_compiled_call_requires_callable(self):
        with V.set_graph_handler(MagicMock()):
            wrapper = WrapperFxCodegen()
            wrapper.define_kernel("kernel", "None")
            wrapper.generate_kernel_call(
                "kernel", [], triton=False, fx_call=CompiledKernelCall(())
            )
            converter = FxConverter(wrapper.lines, "", {}, [], {}, False)
            with self.assertRaisesRegex(NotImplementedError, "callable for kernel"):
                converter.generate()

    def test_cpp_template_call_preserves_argument_roles(self):
        from torch._inductor.codegen.cpp_template_kernel import CppTemplateKernel

        graph = MagicMock()
        graph.fx_wrapper = False
        graph.scheduler.mutation_real_name = {}
        graph.get_dtype.return_value = torch.float32
        with V.set_graph_handler(graph):
            graph.wrapper_code = WrapperFxCodegen()
            kernel = CppTemplateKernel("cpp_fused_0", num_threads=1)
            args = kernel.args
            args.make_inplace("old", "buf0")
            args.input("buf1")
            args.output("buf1")
            args.output_buffers["dead"] = common.REMOVED
            size = sympy.Symbol("s0", integer=True, positive=True)
            args.size(size)
            _, binding_args, _ = args.cpp_argdefs()
            kernel.call_kernel("cpp_fused_0", MagicMock())

        (line,) = graph.wrapper_code.lines
        self.assertEqual([str(arg) for arg in line.call_args], binding_args)
        self.assertEqual(line.call_args[-1], size)
        self.assertEqual(line.fx_call, CompiledKernelCall(mutated_arg_indices=(0, 2)))


class TestUnbackedSymbolDefs(InductorTestCase):
    """Tests for FxConverter._generate_unbacked_symbol_defs."""

    def test_empty_bindings_returns_before_buffer_lookup(self):
        # A line with no unbacked symbols must return before the output-buffer
        # lookup: such kernels are not recorded in buffer_to_node, so the lookup
        # would KeyError. Fails without the early-return guard, passes with it.
        conv = MagicMock(spec=FxConverter)
        conv.gm = MagicMock()
        conv.buffer_to_node = {}
        line = MagicMock(spec=UnbackedSymbolDefsLine)
        # output_name is set so that, absent the guard, the buffer_to_node lookup
        # is actually reached and raises KeyError (its documented failure mode).
        line.output_name = "buf0"
        line.unbacked_bindings = {}
        self.assertIsNone(FxConverter._generate_unbacked_symbol_defs(conv, line))


@config.patch({**test_config, "fx_wrapper": True})
class FxirCpuCompiledKernelTestCase(FxirTestCaseBase):
    """The FX backend embeds non-Triton CPU cpp_fused_* kernels as
    compiled_kernel_wrapper_mutation HOP nodes instead of raising on them."""

    def test_cpp_kernel_shared_by_parent_and_branches(self):
        def foo(pred, x):
            return torch.cond(pred, torch.sin, torch.sin, (x.sin(),))

        gms = self._compile_and_check(
            foo, (torch.tensor(True), torch.randn(13)), expected_num_triton_kernels=0
        )
        indices = [
            node.kwargs["kernel_idx"]
            for gm in gms
            for node in gm.graph.find_nodes(
                op="call_function", target=compiled_kernel_wrapper_mutation
            )
        ]
        self.assertEqual(len(indices), 3)
        self.assertEqual(len(set(indices)), 1)

    def test_cpp_fused_kernel(self):
        def foo(x, y):
            return (x + y).relu() * 2.0

        args = [torch.randn(8, 8, device="cpu") for _ in range(2)]
        (gm,) = self._compile_and_check(foo, args, expected_num_triton_kernels=0)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        (mutation,) = gm.graph.find_nodes(
            op="call_function", target=compiled_kernel_wrapper_mutation
        )
        self.assertEqual(gm(*args), foo(*args))
        hop_fields = {"kernel_idx", "args", "mutated_arg_indices"}
        self.assertEqual(set(mutation.kwargs), hop_fields)

        functional = torch.func.functionalize(gm)
        functional_gm = make_fx(functional, tracing_mode="fake")(*args)
        (functional_node,) = functional_gm.graph.find_nodes(
            op="call_function", target=compiled_kernel_wrapper_functional
        )
        self.assertFalse(functional_node.is_impure())
        self.assertEqual(set(functional_node.kwargs) - {"tensor_bases"}, hop_fields)
        self.assertEqual(
            functional_node.kwargs["mutated_arg_indices"],
            mutation.kwargs["mutated_arg_indices"],
        )
        self.assertEqual(functional_gm(*args), gm(*args))

    def test_cpp_fused_kernel_with_extern(self):
        # a @ b stays an aten extern; the pointwise tail fuses into a cpp kernel.
        def foo(a, b):
            return torch.relu(a @ b + a) * 2.0

        args = [torch.randn(16, 16, device="cpu") for _ in range(2)]
        gms = self._compile_and_check(foo, args, expected_num_triton_kernels=0)
        self.assertTrue(
            any(self._count_ops(gm, compiled_kernel_wrapper_mutation) for gm in gms)
        )

    def test_cpp_fused_kernel_dynamic_shapes(self):
        # Dynamic shapes add sizevar args, which must reach the HOP as graph nodes.
        def foo(x, y):
            return (x + y).relu() * 2.0

        args = [torch.randn(8, 8, device="cpu") for _ in range(2)]
        gms = self._compile_and_check(
            foo, args, expected_num_triton_kernels=0, compile_kwargs={"dynamic": True}
        )
        hop_nodes = [
            node
            for gm in gms
            for node in gm.graph.find_nodes(
                op="call_function", target=compiled_kernel_wrapper_mutation
            )
        ]

        hop_args = [arg for node in hop_nodes for arg in node.kwargs["args"]]
        self.assertEqual(
            [arg for arg in hop_args if isinstance(arg, sympy.Expr)],
            [],
            "symbolic kernel args must be lifted to fx nodes, not embedded as exprs",
        )
        # Not vacuous: a sizevar really did reach the kernel.
        self.assertTrue(
            any(
                isinstance(arg, torch.fx.Node)
                and isinstance(arg.meta.get("val"), torch.SymInt)
                for arg in hop_args
            )
        )


class TestAOTFxirCpp(InductorTestCase):
    @torch.no_grad()
    def test_dynamic_size_from_tensor(self, device):
        class AddOne(torch.nn.Module):
            def forward(self, x):
                return x + 1

        model = AddOne()
        x = torch.randn(8, device=device)
        ep = torch.export.export(model, (x,), dynamic_shapes=({0: Dim.DYNAMIC},))
        gm = torch._inductor.aot_compile(
            ep.module(), (x,), options={"fx_wrapper": True, **test_config}
        )
        (launch,) = gm.graph.find_nodes(
            op="call_function", target=compiled_kernel_wrapper_mutation
        )
        self.assertEqual(launch.kwargs["mutated_arg_indices"], (1,))
        self.assertIsInstance(launch.kwargs["args"][-1], torch.fx.Node)
        self.assertEqual(gm(x), model(x))
        y = torch.randn(19, device=device)
        self.assertEqual(gm(y), model(y))


instantiate_device_type_tests(TestAOTFxirCpp, globals(), only_for="cpu")


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests(needs="filelock")
