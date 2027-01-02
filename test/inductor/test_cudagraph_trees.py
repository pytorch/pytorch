# Owner(s): ["module: inductor"]
# ruff: noqa: F841
import contextlib
import functools
import gc
import importlib
import itertools
import os
import re
import sys
import unittest
import warnings
import weakref
from collections import defaultdict
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from unittest import mock

import torch
import torch._dynamo.config as dynamo_config
import torch.nn as nn
from torch._dynamo.backends.debugging import aot_eager_decomp_partition_with_mode
from torch._dynamo.utils import counters
from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache
from torch._inductor import config, lowering
from torch._inductor.codecache import FxGraphCache
from torch._inductor.compile_fx import compile_fx_inner
from torch._inductor.cudagraph_trees import (
    AliasesPriorGraphOutput,
    cudagraphify_impl as tree_cudagraphify_impl,
    ExecutionState,
)
from torch._inductor.cudagraph_utils import (
    check_for_mutation,
    check_multiple_devices_or_any_cpu_nodes,
    FunctionID,
    PlaceholderInfo,
    WrappedFunction,
)
from torch._inductor.graph import GraphLowering
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import (
    _unstable_customized_partition_wrapper,
    GraphPartitionMode,
    GraphPartitionPlan,
    run_and_get_code,
)
from torch._ops import OpOverload
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.immutable_collections import immutable_dict
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import (
    blas_library_context,
    PLATFORM_SUPPORTS_FLASH_ATTENTION,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_ARM64,
    IS_CI,
    IS_LINUX,
    IS_WINDOWS,
    IS_X86,
    parametrize,
    skipIfRocm,
    TEST_CUDA_GRAPH,
    TEST_XPU,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_CUDA_AND_TRITON,
    HAS_MULTIGPU,
    HAS_XPU_AND_TRITON,
)
from torch.testing._internal.logging_utils import logs_to_string
from torch.utils._mode_utils import no_dispatch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._triton import (
    has_triton_cuda_tma_device,
    has_triton_tensor_descriptor_host_tma,
)
from torch.utils.checkpoint import checkpoint


if IS_WINDOWS and IS_CI:
    sys.stderr.write(
        "Windows CI does not have necessary dependencies for test_torchinductor yet\n"
    )
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("requires sympy/functorch/filelock")

importlib.import_module("functorch")
importlib.import_module("filelock")


aten = torch.ops.aten
requires_multigpu = functools.partial(
    unittest.skipIf, not HAS_MULTIGPU, "requires multiple GPU devices"
)
from io import StringIO

from torch._library.opaque_object import CustomClassBase, register_custom_class


class _CudagraphTestScaleFactor(CustomClassBase):
    def __init__(self, factor):
        self.factor = factor


register_custom_class(_CudagraphTestScaleFactor, typ="symbolic")


def get_compile_fn(backend):
    if backend == "cudagraphs":
        return functools.partial(torch.compile, backend="cudagraphs")
    else:
        return functools.partial(torch.compile, mode="reduce-overhead")


def get_num_partitions(code):
    """Get the number of cudagraph partitions from generated code."""
    code = "".join(code)
    found = re.search(r"partitions=\[(.*)\]", code)
    if found is None:
        raise AssertionError("Could not find partitions in generated code")
    partitions = found.group(1)
    return len([p for p in partitions.split(",") if p])


class capture_stderr(list):
    """
    Replace sys.stderr with a temporary StringIO
    """

    def __enter__(self):
        self.sys_stderr = sys.stderr
        self.stringio = StringIO()
        sys.stderr = self.stringio
        return self

    def __exit__(self, *args):
        self.append(str(self.stringio.getvalue()))
        del self.stringio
        sys.stderr = self.sys_stderr


class _GraphPartitionCompileRecord:
    """What the fw/bw compilers saw for a graph-partitioned compile."""

    def __init__(self) -> None:
        self.bw_graph = None
        self.bw_static_input_idxs = None
        self.forward_is_cudagraph_partitioned = None
        self.fw_captured_partitions = None
        self.fw_has_uncaptured_partition = None


@contextlib.contextmanager
def record_graph_partition_compiles():
    """Capture the state the backward's static-input classification depends on.

    partition_maps holds only captured partitions, so fw_captured_partitions with
    fw_has_uncaptured_partition describes the shape the classification derives from.
    """
    record = _GraphPartitionCompileRecord()
    orig_fw = torch._inductor.compile_fx.compile_fx_forward
    orig_bw = torch._inductor.compile_fx.compile_fx_backward

    def intercept_fw(*args, **kwargs):
        result = orig_fw(*args, **kwargs)
        partition_maps = getattr(result, "partition_maps", None)
        if partition_maps is not None:
            record.fw_captured_partitions = len(partition_maps)
            record.fw_has_uncaptured_partition = result.has_uncaptured_partition
        return result

    def intercept_bw(
        gm, example_inputs, compiler_config_extra, inner_compile, **kwargs
    ):
        def capture_inner_compile(*args, **inner_kwargs):
            record.bw_static_input_idxs = inner_kwargs["static_input_idxs"]
            return inner_compile(*args, **inner_kwargs)

        record.bw_graph = gm
        record.forward_is_cudagraph_partitioned = (
            compiler_config_extra.forward_is_cudagraph_partitioned.value
        )
        return orig_bw(
            gm,
            example_inputs,
            compiler_config_extra,
            inner_compile=capture_inner_compile,
            **kwargs,
        )

    with (
        mock.patch("torch._inductor.compile_fx.compile_fx_forward", intercept_fw),
        mock.patch("torch._inductor.compile_fx.compile_fx_backward", intercept_bw),
    ):
        yield record


def train_steps(model, inputs, steps=1):
    """Run classification-style fwd/bwd/step iterations against `model`."""
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(steps):
        loss = criterion(
            model(inputs),
            torch.randint(0, 10, (inputs.shape[0],), device=inputs.device),
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def cdata(t):
    return t.untyped_storage()._cdata


@contextlib.contextmanager
def fresh_graph_tree_backend():
    from torch._inductor import graph_tree_backend

    with unittest.mock.patch.multiple(
        graph_tree_backend,
        _registered_device_type=None,
        _graph_interface=None,
        _allocator_interface=None,
        _initialized=False,
    ):
        yield graph_tree_backend


class TestCase(InductorTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._stack = contextlib.ExitStack()
        cls._stack.enter_context(
            config.patch(
                {
                    "debug": True,
                    "cpp.min_chunk_size": 1,
                    "triton.autotune_pointwise": False,  # too slow
                    "implicit_fallbacks": False,
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._stack.close()
        super().tearDownClass()

    def setUp(self):
        torch._dynamo.reset()
        super().setUp()

    def tearDown(self):
        super().tearDown()
        torch._dynamo.reset()


class CUDAGraphAPIOnlyTests(TestCase):
    def test_mark_warmup_incomplete_without_cudagraphs(self):
        cudagraph_trees = torch._inductor.cudagraph_trees
        containers = cudagraph_trees.get_obj(
            cudagraph_trees.local, "tree_manager_containers"
        )
        existing_devices = tuple(containers)
        torch.compiler.cudagraph_mark_warmup_incomplete()
        self.assertEqual(tuple(containers), existing_devices)

    def test_check_for_mutation_counts_a_user_input_without_trees(self):
        # Input 0 is a user input, 1 a static one; both are mutated, the static
        # one listed first, so its trace would be the one reported.
        func = WrappedFunction(
            model=lambda inputs: inputs,
            static_input_idxs=[1],
            id=FunctionID(0),
            constants=(),
            placeholders=[
                PlaceholderInfo(f"arg{i}", None, [], f"mutates arg{i}") for i in (0, 1)
            ],
            mutated_input_idxs=[1, 0],
            cudagraph_managed_input_rerecord_limit=0,
            cudagraph_managed_input_rerecord_action="copy",
        )
        inputs = [torch.ones(4), torch.ones(4)]
        with config.patch("triton.cudagraph_trees", False):
            reason = check_for_mutation(func, inputs, lambda t: False)
            self.assertIn("mutated inputs (1 instances)", reason)
            self.assertIn("mutates arg0", reason)
            self.assertNotIn("mutates arg1", reason)
            # A tensor a CUDA graph recorded may mutate.
            self.assertIsNone(check_for_mutation(func, inputs, lambda t: True))

    @parametrize(
        "devices,cpu_nodes_partitioned_out,expected",
        [
            ((), False, "no GPU ops"),
            (("meta",), False, "no GPU ops"),
            # The cpu entry is tolerated and popped, leaving nothing to capture.
            (("cpu",), True, "no GPU ops"),
            (("cuda:0", "meta"), False, None),
            (("cuda:0",), False, None),
            (("cuda:0", "cpu"), True, None),
            (("cuda:0", "cuda:1"), False, "multiple devices"),
            (("cpu",), False, "cpu device"),
        ],
        name_fn=lambda devices, partitioned, _: "_".join(
            [d.replace(":", "") for d in devices or ("none",)]
            + (["partitioned"] if partitioned else [])
        ),
    )
    # The ambient config would tolerate cpu nodes; only the argument may.
    @config.patch({"graph_partition": True, "triton.cudagraphs": True})
    def test_check_multiple_devices_or_any_cpu_nodes(
        self, devices, cpu_nodes_partitioned_out, expected
    ):
        graph = torch.fx.Graph()
        mapping = {
            torch.device(d): graph.placeholder(f"x{i}") for i, d in enumerate(devices)
        }
        reason = check_multiple_devices_or_any_cpu_nodes(
            mapping, cpu_nodes_partitioned_out=cpu_nodes_partitioned_out
        )
        if expected is None:
            self.assertIsNone(reason)
        else:
            self.assertIsNotNone(reason)
            self.assertIn(expected, reason)

    def test_graph_partition_plan_requires_split(self):
        with self.assertRaisesRegex(ValueError, "requires partitioning"):
            GraphPartitionPlan(cudagraphs_per_partition=True)


instantiate_parametrized_tests(CUDAGraphAPIOnlyTests)


@contextlib.contextmanager
def _force_partition_plan(plan):
    class ForcedGraphLowering(GraphLowering):
        def __init__(self, *args, **kwargs):
            kwargs["partition_plan"] = plan
            super().__init__(*args, **kwargs)

    with mock.patch.object(
        torch._inductor.compile_fx, "GraphLowering", ForcedGraphLowering
    ):
        yield


class GraphTreeBackendTests(TestCase):
    def test_graph_tree_backend_registration(self):
        with fresh_graph_tree_backend() as backend:
            graph_interface = backend.CUDAGraphTreeGraphInterface()
            allocator_interface = backend.CUDAGraphTreeAllocatorInterface()

            with unittest.mock.patch.object(
                torch.accelerator,
                "current_accelerator",
                return_value=torch.device("privateuseone"),
            ):
                backend.register_graph_tree_backend(
                    "privateuseone",
                    graph_interface,
                    allocator_interface,
                )

                with self.assertRaisesRegex(RuntimeError, "already registered"):
                    backend.register_graph_tree_backend(
                        "privateuseone",
                        graph_interface,
                        allocator_interface,
                    )

                self.assertTrue(backend.is_graph_tree_backend_available())
                self.assertIs(backend.get_graph_interface(), graph_interface)
                self.assertIs(backend.get_allocator_interface(), allocator_interface)
                self.assertEqual(backend.get_device_type(), "privateuseone")

                with self.assertRaisesRegex(RuntimeError, "already been initialized"):
                    backend.register_graph_tree_backend(
                        "privateuseone",
                        graph_interface,
                        allocator_interface,
                    )


class TestGroupedMMCudagraphPredicate(TestCase):
    """CPU-only tests for the `_grouped_mm` CUDA graph predicate.

    `grouped_mm_needs_offsets_on_host` and
    `_extern_grouped_mm_needs_offsets_on_host` only inspect hand-built FX nodes
    and their tensor metadata, so their case table does not need a CUDA device
    once the capability/version queries are mocked.
    """

    @contextlib.contextmanager
    def _mock_cuda(self, capability=(9, 0), compiled_version=13030):
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch.object(torch.version, "hip", None),
            mock.patch(
                "torch.cuda.get_device_capability", return_value=capability
            ) as mock_cap,
            mock.patch.object(
                torch._C,
                "_cuda_getCompiledVersion",
                return_value=compiled_version,
                create=True,
            ),
        ):
            yield mock_cap

    @staticmethod
    def _fake_cuda_tensor(shape, dtype):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            return torch.empty(shape, dtype=dtype, device="cuda")

    def _grouped_mm_stub(
        self, target, dtype, num_groups, *, out_dtype=None, with_out=False
    ):
        """An FX node calling `target`, with `meta["val"]` set on its operands."""
        graph = torch.fx.Graph()
        inp = graph.placeholder("input")
        inp.meta["val"] = self._fake_cuda_tensor((8, 16), dtype)
        mat2 = graph.placeholder("mat2")
        args = (inp, mat2)
        if num_groups is not None:
            offs = graph.placeholder("offs")
            offs.meta["val"] = self._fake_cuda_tensor((num_groups,), torch.int32)
            args += (offs,)
        kwargs = {}
        if out_dtype is not None:
            kwargs["out_dtype"] = out_dtype
        if with_out:
            kwargs["out"] = graph.placeholder("out")
        node = graph.call_function(target, args, kwargs)
        return SimpleNamespace(op_overload=target, fx_node=node)

    def test_grouped_mm_needs_offsets_on_host_table(self):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.utils import grouped_mm_needs_offsets_on_host
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        target_dev = torch.device("cuda", 1)

        # Without CUDA, or on ROCm, the predicate never claims a host sync.
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.float32, device=target_dev, num_groups=4
                )
            )
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch.object(torch.version, "hip", "6.3"),
        ):
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.float32, device=target_dev, num_groups=4
                )
            )

        # Non-CUDA device never queries CUDA capability or triggers fallback.
        with self._mock_cuda() as mock_cap:
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=torch.device("cpu"), num_groups=4
                )
            )
            mock_cap.assert_not_called()

        # Device argument is forwarded to get_device_capability.
        with self._mock_cuda(capability=(9, 0), compiled_version=13030) as mock_cap:
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=1024
                )
            )
            mock_cap.assert_called_with(target_dev)

            # cuBLASLt [1, 1024] boundary for fp16 on sm90 + CUDA 13.3.
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=0
                )
            )
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=1
                )
            )
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=1025
                )
            )
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=None
                )
            )
            # bf16 on sm90 selects CUTLASS regardless of num_groups; ATen's
            # GroupMM.cu TORCH_CHECK(group_count < 1024) raises in eager too.
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.bfloat16, device=target_dev, num_groups=1025
                )
            )
            # out_dtype mismatch: ATen currently rejects this in
            # `_resolve_grouped_mm_out_dtype`, so the predicate is only
            # expected to stay conservative (True) for a future fp32 output.
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.bfloat16,
                    device=target_dev,
                    num_groups=4,
                    out_dtype=torch.float32,
                )
            )
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.float16,
                    device=target_dev,
                    num_groups=4,
                    out_dtype=torch.float32,
                )
            )
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.float16,
                    device=target_dev,
                    num_groups=4,
                    out_dtype=torch.float16,
                )
            )

        # sm80 has no fused grouped GEMM path at all.
        with self._mock_cuda(capability=(8, 0), compiled_version=13030):
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=4
                )
            )
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.bfloat16, device=target_dev, num_groups=4
                )
            )

        # CUDA < 13.3 has no cuBLASLt grouped GEMM for fp16 on sm90.
        with self._mock_cuda(capability=(9, 0), compiled_version=13000):
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=4
                )
            )
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.bfloat16, device=target_dev, num_groups=4
                )
            )

        # sm110 bf16 has no CUTLASS: depends on prefer_cublaslt_grouped_gemm
        # and [1, 1024] group count. The global flag is process-wide (not
        # thread-local), so restore it in `finally`.
        orig_prefer = torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm
        try:
            with self._mock_cuda(capability=(11, 0), compiled_version=13030):
                torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = False
                self.assertTrue(
                    grouped_mm_needs_offsets_on_host(
                        torch.bfloat16, device=target_dev, num_groups=4
                    )
                )
                torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = True
                self.assertFalse(
                    grouped_mm_needs_offsets_on_host(
                        torch.bfloat16, device=target_dev, num_groups=1024
                    )
                )
                self.assertTrue(
                    grouped_mm_needs_offsets_on_host(
                        torch.bfloat16, device=target_dev, num_groups=1025
                    )
                )
        finally:
            torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = orig_prefer

        # Symbolic num_groups on sm90 + CUDA 13.3 (fp16): statically_known_true
        # is conservative unless the SymInt (backed or unbacked) is statically
        # proven within [1, 1024].
        with self._mock_cuda(capability=(9, 0), compiled_version=13030):
            shape_env = ShapeEnv()
            s_backed = shape_env.create_symintnode(
                shape_env.create_symbol(4, source=ConstantSource("num_groups")),
                hint=4,
            )
            # Backed SymInt with hint 4 but no upper bound <= 1024 stays
            # conservatively unsafe without adding a shape guard.
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=s_backed
                )
            )
            torch._check(s_backed >= 1)
            torch._check(s_backed <= 1024)
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=s_backed
                )
            )

            u_unbounded = shape_env.create_unbacked_symint()
            self.assertTrue(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=u_unbounded
                )
            )
            u_bounded = shape_env.create_unbacked_symint()
            torch._check(u_bounded >= 1)
            torch._check(u_bounded <= 1024)
            self.assertFalse(
                grouped_mm_needs_offsets_on_host(
                    torch.float16, device=target_dev, num_groups=u_bounded
                )
            )

    def test_extern_grouped_mm_metadata_cases(self):
        from torch._inductor.utils import _extern_grouped_mm_needs_offsets_on_host

        target = torch.ops.aten._grouped_mm.default
        with self._mock_cuda(capability=(9, 0), compiled_version=13030):
            # cuBLASLt [1, 1024] group count read from the `offs` node metadata.
            for num_groups, expected in (
                (4, False),
                (1024, False),
                (1025, True),
                (0, True),
            ):
                stub = self._grouped_mm_stub(target, torch.float16, num_groups)
                self.assertEqual(
                    _extern_grouped_mm_needs_offsets_on_host(stub), expected
                )
            # bf16 on sm90 takes CUTLASS regardless of group count.
            self.assertFalse(
                _extern_grouped_mm_needs_offsets_on_host(
                    self._grouped_mm_stub(target, torch.bfloat16, 1025)
                )
            )
            # out_dtype must be read off the FX node and forwarded.
            self.assertTrue(
                _extern_grouped_mm_needs_offsets_on_host(
                    self._grouped_mm_stub(
                        target, torch.float16, 4, out_dtype=torch.float32
                    )
                )
            )
            self.assertTrue(
                _extern_grouped_mm_needs_offsets_on_host(
                    self._grouped_mm_stub(
                        target, torch.bfloat16, 4, out_dtype=torch.float32
                    )
                )
            )
            self.assertFalse(
                _extern_grouped_mm_needs_offsets_on_host(
                    self._grouped_mm_stub(
                        target, torch.float16, 4, out_dtype=torch.float16
                    )
                )
            )

        with self._mock_cuda(capability=(9, 0), compiled_version=13000):
            # CUDA < 13.3 has no cuBLASLt grouped GEMM: fp16 falls back, bf16
            # still selects CUTLASS.
            self.assertTrue(
                _extern_grouped_mm_needs_offsets_on_host(
                    self._grouped_mm_stub(target, torch.float16, 4)
                )
            )
            self.assertFalse(
                _extern_grouped_mm_needs_offsets_on_host(
                    self._grouped_mm_stub(target, torch.bfloat16, 4)
                )
            )

    def test_extern_grouped_mm_without_offs(self):
        from torch._inductor.utils import _extern_grouped_mm_needs_offsets_on_host

        target = torch.ops.aten._grouped_mm.default
        # 3D x 3D has no `offs` (ATen falls through to `bmm`), so the answer is
        # False even where a ragged call would need the host-syncing path.
        with self._mock_cuda(capability=(8, 0), compiled_version=13030):
            self.assertTrue(
                _extern_grouped_mm_needs_offsets_on_host(
                    self._grouped_mm_stub(target, torch.float32, 4)
                )
            )
            self.assertFalse(
                _extern_grouped_mm_needs_offsets_on_host(
                    self._grouped_mm_stub(target, torch.float32, None)
                )
            )

    def test_extern_grouped_mm_out_overload(self):
        from torch._inductor.utils import (
            _extern_grouped_mm_needs_offsets_on_host,
            _grouped_mm_ops,
        )

        self.assertIn(torch.ops.aten._grouped_mm.out, _grouped_mm_ops())
        with self._mock_cuda(capability=(9, 0), compiled_version=13030):
            for num_groups, expected in ((4, False), (1025, True)):
                stub = self._grouped_mm_stub(
                    torch.ops.aten._grouped_mm.out,
                    torch.float16,
                    num_groups,
                    with_out=True,
                )
                self.assertEqual(
                    _extern_grouped_mm_needs_offsets_on_host(stub), expected
                )

    def test_extern_grouped_mm_metadata_fallbacks(self):
        from torch._inductor.utils import _extern_grouped_mm_needs_offsets_on_host

        target = torch.ops.aten._grouped_mm.default
        graph = torch.fx.Graph()
        inp = graph.placeholder("input")
        inp.meta["val"] = self._fake_cuda_tensor((8, 16), torch.float16)
        mat2 = graph.placeholder("mat2")
        inp_no_meta = graph.placeholder("input")
        offs_no_meta = graph.placeholder("offs")
        offs_int4 = graph.placeholder("offs")
        offs_int4.meta["val"] = self._fake_cuda_tensor((4,), torch.int32)
        # A 0-D `offs` leaves num_groups=None, so the predicate stays safe.
        offs_scalar = graph.placeholder("offs")
        offs_scalar.meta["val"] = self._fake_cuda_tensor((), torch.int32)
        const_offs_4 = self._fake_cuda_tensor((4,), torch.int32)
        const_offs_1025 = self._fake_cuda_tensor((1025,), torch.int32)

        def stub(*args):
            node = graph.call_function(target, args)
            return SimpleNamespace(op_overload=target, fx_node=node)

        with self._mock_cuda(capability=(9, 0), compiled_version=13030):
            # Missing metadata on either input or offs assumes the fallback.
            self.assertTrue(
                _extern_grouped_mm_needs_offsets_on_host(stub(inp, mat2, offs_no_meta))
            )
            self.assertTrue(
                _extern_grouped_mm_needs_offsets_on_host(
                    stub(inp_no_meta, mat2, offs_int4)
                )
            )
            # Constant tensor `offs` is classified by its shape.
            self.assertFalse(
                _extern_grouped_mm_needs_offsets_on_host(stub(inp, mat2, const_offs_4))
            )
            self.assertTrue(
                _extern_grouped_mm_needs_offsets_on_host(
                    stub(inp, mat2, const_offs_1025)
                )
            )
            self.assertTrue(
                _extern_grouped_mm_needs_offsets_on_host(stub(inp, mat2, offs_scalar))
            )

    def test_extern_grouped_mm_non_fx_node(self):
        from torch._inductor.utils import _extern_grouped_mm_needs_offsets_on_host

        target = torch.ops.aten._grouped_mm.default
        with self._mock_cuda(capability=(8, 0), compiled_version=13030):
            self.assertTrue(
                _extern_grouped_mm_needs_offsets_on_host(
                    self._grouped_mm_stub(target, torch.float32, 1025)
                )
            )
            for stub in (
                SimpleNamespace(op_overload=target),
                SimpleNamespace(op_overload=target, fx_node=None),
                SimpleNamespace(op_overload=target, fx_node=object()),
            ):
                self.assertFalse(_extern_grouped_mm_needs_offsets_on_host(stub))

    def test_extern_grouped_mm_other_ops(self):
        from torch._inductor.utils import _extern_grouped_mm_needs_offsets_on_host

        target = torch.ops.aten._grouped_mm.default
        grouped = self._grouped_mm_stub(target, torch.float32, 1025)
        graph = torch.fx.Graph()
        inp = graph.placeholder("input")
        inp.meta["val"] = self._fake_cuda_tensor((8, 16), torch.float32)
        mat2 = graph.placeholder("mat2")
        # Invalid kwargs make normalize_function return None, so dropping the
        # target check would flip this stub to True.
        mm_node = graph.call_function(
            torch.ops.aten.mm.default, (inp, mat2), {"not_a_mm_arg": 1}
        )

        with self._mock_cuda(capability=(8, 0), compiled_version=13030):
            self.assertTrue(_extern_grouped_mm_needs_offsets_on_host(grouped))
            for stub in (
                SimpleNamespace(
                    op_overload=torch.ops.aten.mm.default, fx_node=grouped.fx_node
                ),
                SimpleNamespace(
                    op_overload=torch.ops.aten._grouped_mm, fx_node=grouped.fx_node
                ),
                SimpleNamespace(op_overload=target, fx_node=mm_node),
            ):
                self.assertFalse(_extern_grouped_mm_needs_offsets_on_host(stub))

    def test_extern_grouped_mm_normalize_failure(self):
        from torch._inductor.utils import _extern_grouped_mm_needs_offsets_on_host

        target = torch.ops.aten._grouped_mm.default
        graph = torch.fx.Graph()
        inp = graph.placeholder("input")
        inp.meta["val"] = self._fake_cuda_tensor((8, 16), torch.float16)
        mat2 = graph.placeholder("mat2")
        with self._mock_cuda(capability=(9, 0), compiled_version=13030):
            for kwargs in ({"self": inp}, {"not_a_grouped_mm_arg": 1}):
                node = graph.call_function(target, (inp, mat2), kwargs)
                self.assertTrue(
                    _extern_grouped_mm_needs_offsets_on_host(
                        SimpleNamespace(op_overload=target, fx_node=node)
                    )
                )


if HAS_CUDA_AND_TRITON or HAS_XPU_AND_TRITON:

    def get_all_cudagraph_segments():
        segments = torch.get_device_module(GPU_TYPE).memory_snapshot()
        return [segment for segment in segments if segment["segment_pool_id"] != (0, 0)]

    def all_live_blocks():
        blocks_addrs = []
        for segment in get_all_cudagraph_segments():
            addr = segment["address"]
            for block in segment["blocks"]:
                if block["state"] == "active_allocated":
                    blocks_addrs.append(addr)
                addr += block["size"]

        return blocks_addrs

    def all_live_block_count():
        return len(all_live_blocks())

    class CudaGraphTreeTests(TestCase):
        def setUp(self):
            super().setUp()
            self.graph_stack = contextlib.ExitStack()
            self.graph_stack.enter_context(
                config.patch(
                    {
                        "triton.cudagraphs": True,
                        "triton.cudagraph_trees": True,
                        "triton.fast_path_cudagraph_asserts": True,  # too slow
                        "triton.slow_path_cudagraph_asserts": True,
                    }
                )
            )
            self.graph_stack.enter_context(
                dynamo_config.patch(automatic_dynamic_shapes=True)
            )
            self.device_idx = torch.rand([0], device=self.device_type).device.index
            warnings.filterwarnings("ignore")

        def tearDown(self):
            super().tearDown()
            torch._dynamo.reset()
            gc.collect()
            torch.get_device_module(self.device_type).empty_cache()
            self.graph_stack.close()

            self.assertIsNone(self.get_manager())
            self.assertEqual(all_live_block_count(), 0)
            self.assertEqual(len(get_all_cudagraph_segments()), 0)
            warnings.resetwarnings()

        def _spy_on_backward_generation(self):
            # Counts the backwards passed to maybe_handle_backward_generation, which
            # post-compile wraps to mark the manager when they run.
            spy = mock.patch.object(
                torch._inductor.output_code,
                "maybe_handle_backward_generation",
                wraps=torch._inductor.output_code.maybe_handle_backward_generation,
            )
            handled = self.enterContext(spy)
            return lambda: sum(
                c.args[0].fx_kwargs["is_backward"] for c in handled.call_args_list
            )

        def get_manager(self, device_index=None):
            return torch._inductor.cudagraph_trees.get_container(
                self.device_idx if device_index is None else device_index
            ).tree_manager

        def get_roots(self):
            return self.get_manager().get_roots()

        def curr_node(self):
            return self.get_manager().current_node

        def get_root_children(self):
            return [root.num_descendants() for root in self.get_roots()]

        def cudagraphify_impl(
            self, *args, is_inference=True, is_backward=False, **kwargs
        ):
            return tree_cudagraphify_impl(
                *args,
                **kwargs,
                device_index=self.device_idx,
                is_inference=is_inference,
                is_backward=is_backward,
            )

        @staticmethod
        def run_twc(fn, *args, **kwargs):
            fn(*args, **kwargs)
            return fn(*args, **kwargs)

        @staticmethod
        def run_next_generation(fn, *args, **kwargs):
            torch.compiler.cudagraph_mark_step_begin()
            return fn(*args, **kwargs)

        def replay_next_generation(self, fn, *args, **kwargs):
            out = self.run_next_generation(fn, *args, **kwargs)
            self.assertEqual(self.get_manager().path_state, ExecutionState.EXECUTION)
            return out

        def _iter_tensor_outputs(self, outputs):
            if isinstance(outputs, torch.Tensor):
                yield outputs
                return
            if isinstance(outputs, (list, tuple)):
                for out in outputs:
                    yield from self._iter_tensor_outputs(out)
                return
            if outputs is not None:
                raise AssertionError(f"expected tensor output, got {type(outputs)}")

        def save_live_outputs(self, live_outputs, *outputs):
            for out in self._iter_tensor_outputs(outputs):
                live_outputs.append((out, out.detach().clone()))
            for out, expected in live_outputs:
                self.assertEqual(out, expected)

        def num_checkpoints(self):
            return self.get_manager().debug_checkpointing_counter

        def test_run_simple(self, device):
            def foo(x):
                return x * x * x

            foo_opt = torch.compile(foo)
            ones = torch.ones([4, 4], device=device)
            zeros = torch.zeros([5, 5], device=device)
            self.run_twc(foo_opt, ones)
            self.run_twc(foo_opt, zeros)
            self.assertEqual(self.get_root_children(), [0, 0])

        def test_cached_tensor_refcount_signatures(self, device):
            # Canary for the exact counting arithmetic the cached-tensor
            # liveness check depends on. If CPython refcount baselines or the
            # PyObject-preservation coupling (C++ holder => induced Python
            # incref) ever change, this fails at the source instead of the
            # liveness check silently misbehaving.
            import sys

            @torch.compile(mode="reduce-overhead")
            def f_nograd(x):
                return (x * 2.0).relu()

            # Phase 1: no autograd anywhere -- pure cache-only baseline.
            with torch.no_grad():
                x = torch.randn(64, 64, device=device)
                for _ in range(3):
                    out = f_nograd(x)
                    del out
            node = next(iter(self.get_manager().get_roots()))
            cached = node.cached_tensor_outputs
            idxs = [i for i, tn in enumerate(cached) if tn is not None]
            self.assertTrue(idxs)
            for i in idxs:
                # cache list entry + getrefcount's own argument
                self.assertEqual(sys.getrefcount(cached[i]), 2)
                # only the Python wrapper holds the impl
                self.assertEqual(cached[i]._use_count(), 1)
            # do not hold references into the manager across phases
            del node, cached, idxs

            @torch.compile(mode="reduce-overhead")
            def f(x, w):
                return torch.tanh(x * w).sum()

            x = torch.randn(64, 64, device=device, requires_grad=True)
            w = torch.nn.Parameter(torch.randn(64, 64, device=device))
            # warm/record with the same liveness pattern phase 2 uses (loss
            # dropped before backward), so replay invariants match
            for _ in range(3):
                loss = f(x, w)
                total = loss + 0.0
                del loss
                (g,) = torch.autograd.grad(total, x)
                del total, g

            # Phase 2: pending backward -- one C++ holder (SavedVariable).
            loss = f(x, w)
            total = loss + 0.0
            del loss
            node = self.get_manager().current_node
            cached = node.cached_tensor_outputs
            saved_idxs = [
                i
                for i, tn in enumerate(cached)
                if tn is not None and tn._use_count() > 1
            ]
            self.assertTrue(saved_idxs, "expected a SavedVariable-held output")
            for i in saved_idxs:
                # wrapper + SavedVariable
                self.assertEqual(cached[i]._use_count(), 2)
                # cache + getrefcount arg + preservation-induced incref
                self.assertEqual(sys.getrefcount(cached[i]), 3)
            # implication the detach's safety rests on:
            # refcount == 2 (cache-only) => no C++ holder exists
            # (index-only loop: binding the tensor to a local would inflate
            # every measured refcount past 2 and skip the assert vacuously)
            implication_checked = 0
            for i in range(len(cached)):
                if cached[i] is not None and sys.getrefcount(cached[i]) == 2:
                    self.assertEqual(cached[i]._use_count(), 1)
                    implication_checked += 1
            self.assertGreater(implication_checked, 0)

            # backward releases the SavedVariable: counts return to baseline
            (g,) = torch.autograd.grad(total, x)
            del total, g
            for i in saved_idxs:
                self.assertEqual(cached[i]._use_count(), 1)
                self.assertEqual(sys.getrefcount(cached[i]), 2)

            # Phase 3: a Python holder -- refcount rises, use_count does not.
            out = f(x, w)
            node = self.get_manager().current_node
            cached = node.cached_tensor_outputs
            held = [i for i, tn in enumerate(cached) if tn is not None and tn is out]
            self.assertTrue(held)
            for i in held:
                # cache + getrefcount arg + the user's `out` variable
                self.assertEqual(sys.getrefcount(cached[i]), 3)
                self.assertEqual(cached[i]._use_count(), 1)

        def test_held_output_backward_after_other_call(self, device):
            # A user-held compiled output must keep its grad_fn across other
            # compiled calls (which trigger cached-tensor liveness checks and
            # the stale-autograd-meta detach): backward through it afterwards
            # must work and be numerically exact.
            @torch.compile(mode="reduce-overhead")
            def f(x, w):
                return torch.tanh(x * w).sum()

            @torch.compile(mode="reduce-overhead")
            def b(y):
                return y.sum()

            x = torch.randn(64, 64, device=device, requires_grad=True)
            w = torch.nn.Parameter(torch.randn(64, 64, device=device))
            y = torch.randn(8, device=device)

            for _ in range(3):
                out = f(x, w)
                (g,) = torch.autograd.grad(out, x)
                del out, g
                out_b = b(y)
                del out_b

            out = f(x, w)
            out_b = b(y)
            del out_b
            self.assertIsNotNone(out.grad_fn)
            (g,) = torch.autograd.grad(out, x)
            x_ref = x.detach().clone().requires_grad_(True)
            (g_ref,) = torch.autograd.grad(torch.tanh(x_ref * w).sum(), x_ref)
            self.assertEqual(g, g_ref)

        def test_cross_graph_stale_grad_fn_bounded_growth(self, device):
            # Graph-2's stale grad_fn pins graph-1's output (depth 0); the
            # liveness sweep must still collapse the pin and keep recordings
            # bounded in forgot-no_grad inference.
            @torch.compile(mode="reduce-overhead")
            def f1(x, w):
                return torch.tanh(x @ w)

            @torch.compile(mode="reduce-overhead")
            def f2(y, w2):
                return torch.tanh(y @ w2).mean()

            w = torch.nn.Parameter(torch.randn(128, 128, device=device))
            w2 = torch.nn.Parameter(torch.randn(128, 128, device=device))
            x = torch.randn(32, 128, device=device)

            for _ in range(4):
                out = f2(f1(x, w), w2)
                del out

            graphs_before = self.get_manager().new_graph_id().id
            for _ in range(8):
                out = f2(f1(x, w), w2)
                del out
            self.assertEqual(self.get_manager().new_graph_id().id, graphs_before + 1)

        def test_severed_backward_rerecord_repro(self, device):
            # Production repro: another root fn runs the liveness sweep while
            # a backward is pending, then a static-input move forces that
            # backward to re-record. Saved activations must keep the forward
            # path alive; historically it was abandoned, raising "Detected N
            # tensor(s) in the cudagraph pool not tracked as outputs" (or
            # silently corrupting gradients).
            @torch.compile(mode="reduce-overhead")
            def a(x, w):
                return torch.tanh(x * w).sum()

            # b must not allocate pool blocks that could land on a's freed
            # activation addresses: a pure reduction on a tiny tensor
            @torch.compile(mode="reduce-overhead")
            def b(y):
                return y.sum()

            # a uses the large-block pool while b stays in the small-block
            # pool, so their segments never overlap and b cannot clobber
            # a severed saved activations
            x = torch.randn(1024, 512, device=device, requires_grad=True)
            w = torch.nn.Parameter(torch.randn(1024, 512, device=device))
            y = torch.randn(8, device=device)

            def a_iter(move_w=False):
                loss = a(x, w)
                total = loss + 0.0
                del loss
                if move_w:
                    # b's invocation abandons a's path (its saved activations
                    # are refcount-discounted), then the static input move
                    # forces a's backward to re-record off its forward's tree
                    out_b = b(y)
                    del out_b
                    w.data = w.data.clone()
                (g,) = torch.autograd.grad(total, x)
                del total
                return g

            for _ in range(3):
                a_iter()
            for _ in range(3):
                out_b = b(y)
                del out_b
                a_iter()

            skips_before = counters["inductor"]["cudagraph_skips"]
            g = a_iter(move_w=True)
            # the pending backward's SavedVariable preserves liveness, so the
            # forward path is never abandoned mid-generation: no severing, no
            # cudagraph skip
            self.assertEqual(counters["inductor"]["cudagraph_skips"], skips_before)
            # the eager fallback must be numerically correct
            x_ref = x.detach().clone().requires_grad_(True)
            (g_ref,) = torch.autograd.grad(torch.tanh(x_ref * w).sum(), x_ref)
            self.assertEqual(g, g_ref)
            # and no backward may have recorded as a fresh root
            from torch._inductor.cudagraph_trees import CompilationMode

            mgr = self.get_manager()
            for fid, nodes in mgr.roots.items():
                for nd in nodes:
                    self.assertNotEqual(
                        mgr.id_to_mode[fid],
                        CompilationMode.BACKWARD,
                        msg=f"backward recorded as root node {nd.id.id}",
                    )

        def test_mark_step_overrides_pending_backward(self, device):
            # an explicit generation advance declares prior outputs dead even
            # with a backward pending (user override beats SavedVariable
            # liveness): the next replay rebinds the cached output impl to the
            # new invocation, so differentiating the stale handle raises
            # rather than the pending backward pinning the old path alive
            @torch.compile(mode="reduce-overhead")
            def f(x, w):
                return torch.tanh(x * w).sum()

            x = torch.randn(64, 64, device=device, requires_grad=True)
            w = torch.nn.Parameter(torch.randn(64, 64, device=device))
            for _ in range(3):
                loss = f(x, w)
                (g,) = torch.autograd.grad(loss, x)
                del loss, g

            loss = f(x, w)
            torch.compiler.cudagraph_mark_step_begin()
            x2 = torch.randn(64, 64, device=device, requires_grad=True)
            loss2 = f(x2, w)
            with self.assertRaisesRegex(
                RuntimeError, "not have been used in the graph"
            ):
                torch.autograd.grad(loss, x)
            # the new invocation's backward is intact and exact
            (g2,) = torch.autograd.grad(loss2, x2)
            x_ref = x2.detach().clone().requires_grad_(True)
            (g_ref,) = torch.autograd.grad(torch.tanh(x_ref * w).sum(), x_ref)
            self.assertEqual(g2, g_ref)

        @parametrize("square_loss", [False, True])
        @parametrize("graph_partition", [False, True])
        def test_checkpoint_recompute_in_backward(
            self, device, square_loss, graph_partition
        ):
            lin = nn.Linear(64, 64, device=device)
            inner = torch.compile(torch.sin, options={"triton.cudagraphs": False})

            def block(x):
                x = lin(x).relu()
                torch._dynamo.graph_break()
                return inner(lin(x))

            def f(x):
                x = lin(x) * 2
                x = checkpoint(block, x, use_reentrant=False)
                x = checkpoint(block, x, use_reentrant=False)
                return (x * x).sum() if square_loss else x.sum()

            f_c = torch.compile(f, mode="reduce-overhead")
            x = torch.randn(8, 64, device=device, requires_grad=True)
            (g_ref,) = torch.autograd.grad(f(x), x)
            for i in range(6):
                if i == 3:
                    skips = counters["inductor"]["cudagraph_skips"]
                    graphs = self.get_manager().new_graph_id().id
                with config.patch(graph_partition=graph_partition):
                    (g,) = torch.autograd.grad(f_c(x), x)
                self.assertEqual(g, g_ref)
            self.assertEqual(counters["inductor"]["cudagraph_skips"], skips)
            self.assertEqual(self.get_manager().new_graph_id().id, graphs + 1)

        @torch._dynamo.config.patch("compiled_autograd", True)
        def test_compiled_autograd_live_grads_new_generation(self, device):
            @torch.compile(mode="reduce-overhead")
            def bwd(loss):
                loss.backward()

            model = torch.nn.Linear(10, 10, bias=False, device=device)
            x = torch.randn(10, 10, device=device)
            for i in range(6):
                if i == 3:
                    graphs = self.get_manager().new_graph_id().id
                bwd(model(x).sum())
                prev_grad = model.weight.grad
                model.weight.grad = None
            self.assertEqual(self.get_manager().path_state, ExecutionState.EXECUTION)
            self.assertEqual(self.get_manager().new_graph_id().id, graphs + 1)

        def test_backward_hook_live_outputs_new_generation(self, device):
            g = torch.compile(lambda t: t * 2, mode="reduce-overhead")
            x = torch.randn(8, 8, device=device, requires_grad=True)
            outs = []
            for i in range(6):
                if i == 3:
                    graphs = self.get_manager().new_graph_id().id
                y = x.sin()
                y.register_hook(lambda grad: outs.append(g(grad)))
                y.sum().backward()
                del outs[:-1]
            self.assertEqual(self.get_manager().path_state, ExecutionState.EXECUTION)
            self.assertEqual(self.get_manager().new_graph_id().id, graphs + 1)

        def test_grad_accumulation_microbatch_numerics(self, device):
            # within one generation, each microbatch's pending backward keeps
            # its saved activations alive (tree growth, never severing):
            # accumulated grads must match eager exactly
            @torch.compile(mode="reduce-overhead")
            def f(x, w):
                return torch.tanh(x * w).sum()

            w = torch.nn.Parameter(torch.randn(64, 64, device=device))
            xs = [torch.randn(64, 64, device=device) for _ in range(2)]
            for _ in range(3):
                losses = [f(x, w) for x in xs]
                for loss in losses:
                    loss.backward()
                del losses, loss
                w.grad = None

            losses = [f(x, w) for x in xs]
            for loss in losses:
                loss.backward()
            del losses, loss
            w_ref = w.detach().clone().requires_grad_(True)
            for x in xs:
                torch.tanh(x * w_ref).sum().backward()
            self.assertEqual(w.grad, w_ref.grad)

        @onlyCUDA
        def test_registered_cuda_backend_smoke(self):
            from torch._inductor import graph_tree_backend as backend

            class RecordingGraphInterface(backend.CUDAGraphTreeGraphInterface):
                def __init__(self):
                    self.capture_modes = []

                @contextlib.contextmanager
                def capture(self, graph, *, stream, pool, mode):
                    self.capture_modes.append(mode)
                    with super().capture(
                        graph,
                        stream=stream,
                        pool=pool,
                        mode=mode,
                    ):
                        yield

            class RecordingAllocatorInterface(backend.CUDAGraphTreeAllocatorInterface):
                def __init__(self):
                    self.checkpoint_count = 0

                def get_checkpoint_state(self, device, pool):
                    self.checkpoint_count += 1
                    return super().get_checkpoint_state(device, pool)

            with fresh_graph_tree_backend():
                graph_interface = RecordingGraphInterface()
                allocator_interface = RecordingAllocatorInterface()
                backend.register_graph_tree_backend(
                    "cuda",
                    graph_interface,
                    allocator_interface,
                )

                run = None
                try:

                    def fn(inputs):
                        x = inputs[0]
                        inputs.clear()
                        return [torch.sin(x)]

                    x = torch.randn(16, device="cuda")
                    run = self.cudagraphify_impl(fn, [x], ())

                    for _ in range(3):
                        self.assertEqual(run([x])[0], torch.sin(x))

                    self.assertEqual(
                        graph_interface.capture_modes,
                        [
                            backend.GraphTreeCaptureMode.POOL_INITIALIZATION,
                            backend.GraphTreeCaptureMode.MODEL,
                        ],
                    )
                    self.assertGreaterEqual(allocator_interface.checkpoint_count, 1)
                finally:
                    del run
                    torch._dynamo.reset()

        def test_multithreaded_cudagraph_trees(self, device):
            import queue
            import threading
            import traceback

            def foo(x, y):
                return torch.sin(x) + torch.cos(y)

            opt_foo = torch.compile(foo, mode="reduce-overhead")
            num_threads = 3
            barrier = threading.Barrier(num_threads)
            errors = queue.Queue()
            results = queue.Queue()

            def run_once(
                check_manager: bool, start_barrier: threading.Barrier | None = None
            ) -> None:
                try:
                    x = torch.rand(4, 4, device=device)
                    y = torch.rand(4, 4, device=device)
                    expected = foo(x, y)
                    if start_barrier is not None:
                        start_barrier.wait()
                    opt_foo(x, y)
                    result = opt_foo(x, y)
                    if check_manager:
                        manager = torch._inductor.cudagraph_trees.get_manager(
                            x.device.index, create_if_none_exists=False
                        )
                        self.assertIsNotNone(manager)
                    results.put((result, expected))
                except Exception:
                    errors.put(traceback.format_exc())

            owner_thread = threading.Thread(target=run_once, args=(True,))
            owner_thread.start()
            owner_thread.join()

            def check_errors() -> None:
                if not errors.empty():
                    messages = []
                    while not errors.empty():
                        messages.append(errors.get())
                    self.fail("\n".join(messages))

            check_errors()
            result, expected = results.get()
            torch.testing.assert_close(result, expected)
            del result, expected

            def worker() -> None:
                run_once(True, barrier)

            threads = [threading.Thread(target=worker) for _ in range(num_threads)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            check_errors()
            while not results.empty():
                result, expected = results.get()
                torch.testing.assert_close(result, expected)
                del result, expected

        def check_rng(self):
            @torch.compile(mode="reduce-overhead")
            def foo():
                return torch.rand([20])

            torch.manual_seed(0)

            out = foo()
            out2 = foo()
            out3 = foo()

            torch.manual_seed(0)

            self.assertEqual(out, foo())
            self.assertEqual(out2, foo())
            self.assertEqual(out3, foo())

        @torch._inductor.config.patch("fallback_random", True)
        def test_rng_trees(self):
            self.check_rng()

        @onlyCUDA
        @torch._inductor.config.patch("triton.cudagraph_trees", False)
        @torch._inductor.config.patch("fallback_random", True)
        def test_rng_non_trees(self):
            self.check_rng()

            from torch._inductor.compile_fx import cudagraphify_impl

            def fn(args):
                x, *states = args
                args.clear()
                noise = sum(torch.rand(1, device=x.device, generator=g) for g in states)
                return [x + noise]

            x = torch.ones(1, device="cuda")
            generators = [torch.Generator(device="cuda") for _ in range(9)]
            with config.patch("size_asserts", True):
                graphed = cudagraphify_impl(fn, [x, *generators], ())
            for generator in generators:
                generator.manual_seed(0)
            expected = fn([x, *generators])
            for generator in generators:
                generator.manual_seed(0)
            self.assertEqual(graphed([x, *generators]), expected)

        def test_mutation_reinplaced(self, device):
            import torch.nn as nn

            class Model(nn.Module):
                def __init__(self) -> None:
                    super().__init__()

                def forward(self, input, other, out):
                    input = torch.logical_xor(input=input, other=other, out=out)
                    return input

            x = torch.rand([1, 2, 1, 4, 9, 7], dtype=torch.float32).to(device)
            y = torch.rand([1, 2, 1, 4, 9, 7], dtype=torch.float32).to(device)
            z = torch.rand([1, 2, 1, 4, 9, 7], dtype=torch.float16).to(device)

            model = Model().to(device)
            eag = model(x, y, z)
            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                opt = torch.compile(model.forward, mode="reduce-overhead")(x, y, z)

            FileCheck().check(
                "skipping cudagraphs due to mutated inputs (1 instances). Found from"
            ).check("torch.logical_xor").run(log_stream.getvalue())
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

        @requires_multigpu()
        @parametrize("backend", ("inductor", "cudagraphs"))
        def test_multiple_devices_msg(self, backend):
            def foo(x, y):
                return (x + 1, y + 2)

            foo = get_compile_fn(backend)(foo)
            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                foo(torch.ones([10], device=self.device_type), torch.ones([20]))

            # graph partition splits on cpu ops; the cudagraphs backend never
            # partitions
            partitioned = backend == "inductor" and config.graph_partition
            if partitioned:
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            else:
                FileCheck().check(
                    "skipping cudagraphs due to cpu device (arg1_1). Found from"
                ).check("y + 2").run(log_stream.getvalue())
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                foo(
                    torch.ones([10], device=torch.device(self.device_type, 0)),
                    torch.ones([10], device=torch.device(self.device_type, 1)),
                )

            FileCheck().check("skipping cudagraphs due to multiple devices").run(
                log_stream.getvalue()
            )
            self.assertEqual(
                counters["inductor"]["cudagraph_skips"], 1 if partitioned else 2
            )

        @parametrize("customized_wrapper", [False, True])
        @config.patch(
            {
                "graph_partition": True,
                "force_disable_caches": True,
                "alignment_asserts_inputs": True,
            }
        )
        def test_graph_lowering_partition_decision_overrides_config(
            self, device, customized_wrapper
        ):
            # An unsplit graph gets whole-graph handling under graph_partition:
            # the input asserts stay in call(), the whole graph is captured and
            # there is no partition for a customized wrapper.
            wrapped = []

            def wrapper(fn, metadata):
                wrapped.append(metadata)
                return fn

            def f(x):
                return x.sin() + 1

            compiled = torch.compile(f)
            x = torch.randn(8, device=device)
            with (
                _force_partition_plan(GraphPartitionPlan.no_partition()),
                mock.patch.object(
                    _unstable_customized_partition_wrapper,
                    "wrapper",
                    wrapper if customized_wrapper else None,
                ),
            ):
                out, (code,) = run_and_get_code(compiled, x)
                self.assertEqual(out, f(x))
                for _ in range(2):
                    self.assertEqual(compiled(x), f(x))
            self.assertNotIn("class Runner", code)
            self.assertNotIn("partition_0", code)
            FileCheck().check("def call(").check("assert_alignment(arg0_1").check(
                "assert_size_stride(arg0_1"
            ).run(code)
            self.assertEqual(wrapped, [])
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            self.assertIsNotNone(self.get_manager())
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @parametrize("cudagraphs_per_partition", [False, True])
        @config.patch(
            {
                "graph_partition": True,
                "force_disable_caches": True,
                "alignment_asserts_inputs": True,
            }
        )
        def test_graph_lowering_cudagraphs_per_partition_overrides_config(
            self, device, cudagraphs_per_partition
        ):
            # The scheduler splits per op only when the partitions are for CUDA
            # Graphs, whatever triton.cudagraphs says. Otherwise everything,
            # input asserts included, stays in call() and the whole graph is
            # captured, as the post-lowering checks assumed.
            def f(x):
                return x.sin() + 1

            x = torch.randn(8, device=device)
            with (
                config.patch("triton.cudagraphs", not cudagraphs_per_partition),
                _force_partition_plan(
                    GraphPartitionPlan(
                        GraphPartitionMode.FROM_CONFIG,
                        cudagraphs_per_partition=cudagraphs_per_partition,
                    )
                ),
            ):
                compiled = torch.compile(f)
                out, (code,) = run_and_get_code(compiled, x)
                self.assertEqual(out, f(x))
                for _ in range(2):
                    self.assertEqual(compiled(x), f(x))
            runner_call = code[code.index("class Runner") :]
            if cudagraphs_per_partition:
                FileCheck().check("def partition_0(").check(
                    "assert_alignment(arg0_1"
                ).check("assert_size_stride(arg0_1").check("class Runner").run(code)
                # Only partitions read this input, so call() has no size assert;
                # alignment and NaN checks are also left to the partitions.
                self.assertNotIn("assert_size_stride", runner_call)
                self.assertNotIn("assert_alignment", runner_call)
            else:
                self.assertNotIn("def partition_0", code)
                FileCheck().check("assert_alignment(arg0_1").check(
                    "assert_size_stride(arg0_1"
                ).run(runner_call)
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
                self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @parametrize(
            "uses_graph_partition,cudagraphs_per_partition",
            [(False, False), (True, False), (True, True)],
        )
        @parametrize("cudagraphs", [False, True])
        @parametrize("graph_partition", [False, True])
        @config.patch(
            {
                "triton.reorder_for_reducing_graph_partitions": True,
                "force_disable_caches": True,
            }
        )
        def test_partition_reorder_follows_graph_lowering(
            self,
            device,
            uses_graph_partition,
            cudagraphs_per_partition,
            cudagraphs,
            graph_partition,
        ):
            # Partition reordering remains a CUDA Graph optimization, not an
            # optimization for customized partition wrappers alone.
            from torch._inductor.scheduler import Scheduler

            def f(x, y):
                return (x + 1).sin(), y.cos()

            reorder = Scheduler.reorder_for_partition_with_simple_dependency
            x, y = torch.randn(8, device=device), torch.randn(8, device=device)
            with (
                config.patch(
                    {
                        "triton.cudagraphs": cudagraphs,
                        "graph_partition": graph_partition,
                    }
                ),
                _force_partition_plan(
                    GraphPartitionPlan(
                        GraphPartitionMode.FROM_CONFIG
                        if uses_graph_partition
                        else GraphPartitionMode.NONE,
                        cudagraphs_per_partition=cudagraphs_per_partition,
                    )
                ),
                mock.patch.object(
                    Scheduler,
                    "reorder_for_partition_with_simple_dependency",
                    autospec=True,
                    side_effect=reorder,
                ) as spy,
            ):
                self.assertEqual(torch.compile(f)(x, y), f(x, y))
            self.assertEqual(
                spy.called,
                graph_partition and cudagraphs_per_partition and cudagraphs,
            )

        @torch._inductor.config.patch("triton.cudagraph_skip_dynamic_graphs", True)
        def test_skip_symbolic(self, device):
            @torch.compile(dynamic=True)
            def foo(x, y):
                return x + y

            scheduler_log_stream, scheduler_ctx = logs_to_string(
                "torch._inductor.scheduler", "cudagraphs"
            )
            utils_log_stream, utils_ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with scheduler_ctx(), utils_ctx():
                foo(torch.rand([10], device=device), torch.rand([10], device=device))

            if config.graph_partition:
                FileCheck().check("reason=dynamic shape ops").check("x + y").run(
                    scheduler_log_stream.getvalue()
                )
            else:
                FileCheck().check(
                    "skipping cudagraphs due to graph with symbolic shapes inputs"
                ).run(utils_log_stream.getvalue())

        @torch._inductor.config.patch(
            {
                "graph_partition": True,
                "triton.cudagraph_skip_dynamic_graphs": True,
            }
        )
        def test_skip_symbolic_static_shapes(self, device):
            @torch.compile
            def foo(x, y):
                return x + y

            scheduler_log_stream, scheduler_ctx = logs_to_string(
                "torch._inductor.scheduler", "cudagraphs"
            )
            with scheduler_ctx():
                actual = self.run_twc(
                    foo,
                    torch.rand([10], device=device),
                    torch.rand([10], device=device),
                )

            self.assertEqual(actual.shape, (10,))
            FileCheck().check_not("reason=dynamic shape ops").check(
                "Created 1 graph partitions: 1 cudagraphable"
            ).run(scheduler_log_stream.getvalue())

        @torch._inductor.config.patch(
            {
                "graph_partition": True,
                "triton.cudagraph_skip_dynamic_graphs": True,
            }
        )
        def test_skip_symbolic_precomputed_size(self, device):
            @torch.compile(fullgraph=True)
            def fn(x, y):
                p = y.shape[0] // 2
                return torch.nn.functional.pad(x, (p, -p))

            x = torch.randn(32, device=device)
            y = torch.randn(8, device=device)
            torch._dynamo.mark_static(x)
            torch._dynamo.mark_dynamic(y, 0)

            self.assertEqual(fn(x, y), torch.nn.functional.pad(x, (4, -4)))

        # Not cudagraphs with trees off after the build: the backend's static
        # inputs exclude an inlined module's tensor, so its mutation skips with
        # trees on, before they turn off.
        @parametrize(
            "backend,trees_off_after_build",
            [("inductor", False), ("inductor", True), ("cudagraphs", False)],
        )
        @torch._dynamo.config.patch("cudagraph_backend_keep_input_mutation", True)
        @torch._dynamo.config.patch("cudagraph_backend_support_input_mutation", True)
        @torch._inductor.config.patch("triton.cudagraph_support_input_mutation", True)
        def test_mutation_on_inp(self, device, backend, trees_off_after_build):
            def foo(x):
                x.add_(2)
                return x

            foo = get_compile_fn(backend)(foo)

            def inp():
                return torch.ones([10], device=device)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                foo(inp())

            FileCheck().check(
                "skipping cudagraphs due to mutated inputs (1 instances). Found from"
            ).check(".add_(2)").run(log_stream.getvalue())
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

            # mutation on inp doesn't hit cudagraphs
            self.assertEqual(len(self.get_manager().roots), 0)

            # mutation on parameters/buffers hits cudagraphs
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.buf = torch.ones([10], device=device)

                def forward(self, x):
                    self.buf.add_(x)
                    return self.buf + x

            def foo(mod, x):
                return mod(x)

            foo = get_compile_fn(backend)(foo)
            mod = Mod()
            mod2 = Mod()

            for i in range(3):
                if i == 1 and trees_off_after_build:
                    # A tree wrapper is built once, so it keeps the tree rule.
                    trees_off = config.patch("triton.cudagraph_trees", False)
                    self.graph_stack.enter_context(trees_off)
                self.assertEqual(foo(mod, inp()), mod2(inp()))
                self.assertEqual(mod.buf, mod2.buf)

            self.assertIsNotNone(self.get_manager())
            # Under inductor the buffer is a static input, whose mutation never
            # skips; the cudagraphs backend skips it once.
            skips = 1 if backend == "inductor" else 2
            self.assertEqual(counters["inductor"]["cudagraph_skips"], skips)

        def test_input_storage_mutation_skips_cudagraphs(self, device):
            class Mod(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.weight = nn.Parameter(torch.randn(4, 4, device=device))
                    self.register_buffer(
                        "mask",
                        torch.tril(torch.ones(4, 4, device=device)),
                    )

                def forward(self, x):
                    with torch.no_grad():
                        self.weight.data *= self.mask
                    return x @ self.weight

            torch.manual_seed(0)
            model = Mod().eval()
            x = torch.randn(4, 4, device=device)

            with torch.no_grad():
                expected = model(x)

            counters.clear()
            compiled_model = torch.compile(
                model,
                mode="reduce-overhead",
                dynamic=True,
            )
            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx(), torch.no_grad():
                actual = compiled_model(x)
                actual_again = compiled_model(x)

            self.assertEqual(expected, actual)
            self.assertEqual(expected, actual_again)
            FileCheck().check("skipping cudagraphs due to input storage mutation").run(
                log_stream.getvalue()
            )
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)
            self.assertIsNone(self.get_manager())

        @parametrize("backend", ("inductor", "cudagraphs"))
        @torch._dynamo.config.patch("cudagraph_backend_keep_input_mutation", True)
        @torch._dynamo.config.patch("cudagraph_backend_support_input_mutation", False)
        @torch._inductor.config.patch("triton.cudagraph_support_input_mutation", False)
        def test_mutation_cudagraph_managed_tensors_config(self, device, backend):
            def foo(x):
                return x + 1

            def mut(x):
                x.add_(2)
                return x

            def non_mut(x):
                return x.add(2)

            mut = get_compile_fn(backend)(mut)
            foo = get_compile_fn(backend)(foo)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                for _ in range(3):
                    torch.compiler.cudagraph_mark_step_begin()
                    inp = torch.rand([4], device=device)

                    tmp = foo(inp)
                    mut_out = mut(tmp)
                    self.assertEqual(mut_out, non_mut(foo(inp)))
            FileCheck().check_count(
                "skipping cudagraphs due to mutated inputs (1 instances). Found from",
                1,
                exactly=True,
            ).run(log_stream.getvalue())

        @parametrize("trees_off_after_build", (False, True))
        @parametrize("backend", ("inductor", "cudagraphs"))
        @torch._dynamo.config.patch("cudagraph_backend_keep_input_mutation", True)
        @torch._dynamo.config.patch("cudagraph_backend_support_input_mutation", True)
        @torch._inductor.config.patch("triton.cudagraph_support_input_mutation", True)
        def test_mutation_cudagraph_managed_tensors(
            self, device, backend, trees_off_after_build
        ):
            def foo(x):
                return x + 1

            def mut(x):
                x.add_(2)
                return x

            def non_mut(x):
                return x.add(2)

            mut = get_compile_fn(backend)(mut)
            foo = get_compile_fn(backend)(foo)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                for i in range(3):
                    if i == 1 and trees_off_after_build:
                        # A tree wrapper (the cudagraphs backend builds only those)
                        # is built once, so it keeps the tree rule.
                        trees_off = config.patch("triton.cudagraph_trees", False)
                        self.graph_stack.enter_context(trees_off)
                    torch.compiler.cudagraph_mark_step_begin()
                    inp = torch.rand([4], device=device)

                    tmp = foo(inp)
                    mut_out = mut(tmp)
                    self.assertEqual(mut_out, non_mut(foo(inp)))
            FileCheck().check_count(
                "skipping cudagraphs due to mutated inputs (1 instances). Found from",
                0,
                exactly=True,
            ).run(log_stream.getvalue())
            self.assertTrue("cudagraph_skips" not in counters["inductor"])

            torch.compiler.cudagraph_mark_step_begin()
            inp = torch.rand([4], device=device)
            tmp = foo(inp)
            mut_inp = tmp.clone()
            # in this case, what previously a mutated cudagraph managed tensor is no longer,
            # now its an input from eager we should fallback to inductor without cudagraphs
            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                mut(mut_inp)
            FileCheck().check(
                "skipping cudagraphs due to mutated inputs (1 instances). Found from"
            ).check("x.add_(2)").run(log_stream.getvalue())
            self.assertEqual(mut_inp, non_mut(foo(inp)))
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

        @parametrize("backend", ("inductor", "cudagraphs"))
        @torch._dynamo.config.patch("cudagraph_backend_keep_input_mutation", True)
        @torch._dynamo.config.patch("cudagraph_backend_support_input_mutation", True)
        @torch._inductor.config.patch("triton.cudagraph_support_input_mutation", True)
        def test_mutation_cudagraph_managed_tensor_warn(self, device, backend):
            def foo(x):
                return x.add_(1)

            def fee(y, z):
                return z.add(3)

            def inp():
                return torch.rand([4], device=device)

            foo = get_compile_fn(backend)(foo)
            fee = get_compile_fn(backend)(fee)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                for _ in range(3):
                    torch.compiler.cudagraph_mark_step_begin()
                    fee(inp(), foo(inp()))
            FileCheck().check_count(
                "skipping cudagraphs due to mutated inputs (1 instances). Found from",
                1,
                exactly=True,
            ).run(log_stream.getvalue())
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

        @parametrize("backend", ("inductor", "cudagraphs"))
        @torch._dynamo.config.patch("cudagraph_backend_keep_input_mutation", True)
        @torch._dynamo.config.patch("cudagraph_backend_support_input_mutation", True)
        @torch._inductor.config.patch("triton.cudagraph_support_input_mutation", True)
        def test_mutation_cudagraph_managed_tensor_warn_only_once(
            self, device, backend
        ):
            def foo(x):
                return x + 1

            def mut(x):
                x.add_(2)
                return x

            def inp():
                return torch.rand([4], device=device)

            mut = get_compile_fn(backend)(mut)
            foo = get_compile_fn(backend)(foo)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                # Should warn for current_node=None
                mut(inp())

                for _ in range(3):
                    torch.compiler.cudagraph_mark_step_begin()
                    tmp = foo(inp())
                    mut(tmp)  # should not warn

                mut_inp = tmp.clone()
                mut(mut_inp)  # should not warn since mut has warned

            FileCheck().check_count(
                "skipping cudagraphs due to mutated inputs (1 instances). Found from",
                1,
                exactly=True,
            ).run(log_stream.getvalue())
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

        def test_index_put(self, device):
            def fn(x, y, z):
                x = torch.zeros_like(x)
                return x.index_put_([y], z, True)

            fn_c = torch.compile(mode="reduce-overhead")(fn)

            for i in range(3):

                def args():
                    x = torch.zeros((512, 512), dtype=torch.bool, device=device)
                    y = torch.arange(512, dtype=torch.int64, device=device)
                    z = torch.ones((512, 512), dtype=torch.bool, device=device)
                    return x, y, z

                if i == 0:
                    out, code = run_and_get_code(fn_c, *args())
                    FileCheck().check("aten.index_put_").check_same("True").run(code[0])
                else:
                    out = fn_c(*args())

                self.assertEqual(fn(*args()), out)

        def test_index_put_boolean_fallback_partitions_cudagraphs(self, device):
            """
            Test that index_put_ with boolean indices (which uses fallback path)
            properly partitions around the unsafe op. This tests the fix for
            GitHub issue #169951.
            """

            def fn(x, mask, values):
                result = x.clone() + 2
                result.index_put_([mask], values)
                return result

            fn_c = torch.compile(mode="reduce-overhead")(fn)
            x = torch.randn(4, 8, device=device)
            mask = torch.tensor([True, False, True, False], device=device)
            values = torch.randn(2, 8, device=device)

            if config.graph_partition:
                # Check that we partition (unsafe op runs inline, cudagraphable parts are partitioned)
                _, code = run_and_get_code(fn_c, x, mask, values)
                self.assertGreaterEqual(get_num_partitions(code), 1)

                # Verify correctness
                for _ in range(3):
                    x = torch.randn(4, 8, device=device)
                    mask = torch.tensor([True, False, True, False], device=device)
                    values = torch.randn(2, 8, device=device)
                    out = fn_c(x, mask, values)
                    expected = fn(x, mask, values)
                    self.assertEqual(out, expected)

                # Should not skip cudagraphs entirely
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            else:
                # Without partitioning, cudagraphs are skipped due to the unsafe op
                log_stream, ctx = logs_to_string(
                    "torch._inductor.cudagraph_utils", "cudagraphs"
                )
                with ctx():
                    fn_c(x, mask, values)
                FileCheck().check("skipping cudagraphs due to").run(
                    log_stream.getvalue()
                )
                self.assertGreater(counters["inductor"]["cudagraph_skips"], 0)

        @parametrize("graph_partition", [False, True])
        def test_masked_scatter_backward(self, device, graph_partition):
            def fn(x, mask, source):
                return ((x * 2).masked_scatter(mask, source * 3) ** 2).sum()

            mask = torch.zeros(2, 16, 32, dtype=torch.bool, device=device)
            mask[:, 4:8] = True

            with config.patch(graph_partition=graph_partition):
                fn_c = torch.compile(fn, mode="reduce-overhead")
                for _ in range(3):
                    torch.compiler.cudagraph_mark_step_begin()
                    x = torch.randn(2, 16, 32, device=device, requires_grad=True)
                    source = torch.randn(8, 32, device=device, requires_grad=True)
                    expected = torch.autograd.grad(fn(x, mask, source), (x, source))
                    actual = torch.autograd.grad(fn_c(x, mask, source), (x, source))
                    self.assertEqual(actual, expected)

            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

        @torch._inductor.config.patch("graph_partition", True)
        def test_index_put_boolean_mutation_across_partitions(self, device):
            """
            Test that index_put_ with boolean indices correctly passes the mutated
            buffer to subsequent partitions. This tests the fix for mutation buffers
            with NoneLayout (like IndexPutFallback) being correctly tracked across
            partition boundaries.

            The key scenario is:
            1. A buffer is created in partition 0
            2. index_put_ (with boolean mask) mutates it - this creates a partition split
            3. The mutated buffer is used in partition 1
            """

            def fn(x, mask, values):
                # Create a buffer in partition 0
                result = x.clone() + 2
                # index_put_ with boolean mask causes partition split
                result.index_put_([mask], values)
                # Use the mutated buffer in partition 1
                return result * 2 + result.sum()

            fn_c = torch.compile(mode="reduce-overhead")(fn)
            x = torch.randn(4, 8, device=device)
            mask = torch.tensor([True, False, True, False], device=device)
            values = torch.randn(2, 8, device=device)

            # Verify we get multiple partitions
            _, code = run_and_get_code(fn_c, x, mask, values)
            self.assertGreaterEqual(get_num_partitions(code), 2)

            # Verify correctness across multiple runs (tests cudagraph replay)
            for _ in range(3):
                x = torch.randn(4, 8, device=device)
                mask = torch.tensor([True, False, True, False], device=device)
                values = torch.randn(2, 8, device=device)
                out = fn_c(x, mask, values)
                expected = fn(x, mask, values)
                self.assertEqual(out, expected)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_custom_op_mutation_with_cudagraph_unsafe(self, device):
            """
            Test that custom ops with mutations work correctly with cudagraph-unsafe
            ops that cause partition splits. This tests that mutated buffers from
            custom ops are correctly passed across partition boundaries.
            """

            @torch.library.custom_op(
                "mylib::mutating_op",
                mutates_args=["x"],
                schema="(Tensor(a!)? x) -> (Tensor, Tensor)",
                device_types=self.device_type,
            )
            def mutating_op(x) -> tuple[torch.Tensor, torch.Tensor]:
                x.add_(1)
                return (x + 1, x + 2)

            @mutating_op.register_fake
            def _(x) -> tuple[torch.Tensor, torch.Tensor]:
                return (torch.empty_like(x), torch.empty_like(x))

            @torch.library.custom_op(
                "mylib::cudagraph_unsafe_combine",
                mutates_args=[],
                schema="(Tensor x, Tensor y, Tensor x1, Tensor y1) -> Tensor",
                device_types=self.device_type,
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def cudagraph_unsafe_combine(x0, x1, y0, y1) -> torch.Tensor:
                return x0 + x1 + y0 + y1

            @cudagraph_unsafe_combine.register_fake
            def _(x0, x1, y0, y1) -> torch.Tensor:
                return torch.empty_like(x0)

            def f(x):
                x = x + 1
                x = mutating_op(x)
                x0, x1 = x[0], x[1]
                y0 = x0 + 1
                y1 = x1 + 1
                y = cudagraph_unsafe_combine(x0, x1, y0, y1)
                z = y + x0 + x1
                z += 1
                return y + z

            f_compiled = torch.compile(f, mode="reduce-overhead")

            x = torch.randn((2, 4, 8), device=device)

            # Verify we get multiple partitions
            _, code = run_and_get_code(f_compiled, x.clone())
            self.assertGreaterEqual(get_num_partitions(code), 2)

            # Verify correctness across multiple runs (tests cudagraph replay)
            for _ in range(5):
                x = torch.randn((2, 4, 8), device=device)
                x_cloned = x.clone()
                eager_out = f(x)
                compiled_out = f_compiled(x_cloned)
                self.assertEqual(eager_out, compiled_out)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cat_across_partitions(self, device):
            # cat inputs are written in place into the cat buffer. When they are
            # computed in different partitions, the cat buffer must be allocated
            # once and passed across partitions.
            @torch.library.custom_op(
                "mylib::unsafe_clone",
                mutates_args=(),
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def unsafe_clone(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            @unsafe_clone.register_fake
            def _(x: torch.Tensor) -> torch.Tensor:
                return torch.empty_like(x)

            # The middle partition writes c but holds neither the first writer
            # nor the ConcatKernel node.
            def f(x, y):
                a = (x.sin() * 2).sum(0, keepdim=True)
                b = unsafe_clone(y * a)
                c = (b.cos() * 3).sum(0, keepdim=True)
                d = unsafe_clone(y * c)
                e = (d.sin() * 4).sum(0, keepdim=True)
                return torch.cat([a, c, e])

            f_compiled = torch.compile(f, mode="reduce-overhead")
            x = torch.randn(64, 128, device=device)
            y = torch.randn(64, 128, device=device)

            _, code = run_and_get_code(f_compiled, x, y)
            self.assertGreaterEqual(get_num_partitions(code), 3)
            FileCheck().check_count(
                f"empty_strided_{self.device_type}((3, 128)", 1, exactly=True
            ).run(code[0])
            # Each partition writes its slice in place into the single cat
            # buffer, which later partitions take as an input.
            cat_buf = re.search(
                rf"(\w+) = empty_strided_{self.device_type}\(\(3, 128\)", code[0]
            )[1]
            for i, partition in enumerate(code[0].split("def partition_")[1:4]):
                self.assertIn(f"reinterpret_tensor({cat_buf}, ", partition)
                if i > 0:
                    args = re.search(r"(.*) = args\n", partition)[1]
                    self.assertIn(cat_buf, args.replace(" ", "").split(","))

            for _ in range(3):
                self.assertEqual(f_compiled(x, y), f(x, y), atol=1e-2, rtol=1e-2)

        @unittest.skipIf(
            not (
                has_triton_cuda_tma_device() and has_triton_tensor_descriptor_host_tma()
            ),
            "requires host-side TMA support",
        )
        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_tma_tensor_from_other_partition(self, device):
            # TMA descriptors alias their tensor via NonOwningLayout but only read
            # it, so the tensor must stay owned by its producer or graph input.
            from torch.testing._internal.triton_utils import (
                add_kernel_with_tma_1d_new_api,
                create_tensor_descriptor_shim,
            )

            @torch.library.custom_op(
                "mylib::unsafe_clone_tma",
                mutates_args=(),
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def unsafe_clone(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            @unsafe_clone.register_fake
            def _(x: torch.Tensor) -> torch.Tensor:
                return torch.empty_like(x)

            def tma_add(a, b):
                out = torch.zeros_like(a)
                descs = [create_tensor_descriptor_shim(t, [256]) for t in (a, b, out)]
                add_kernel_with_tma_1d_new_api[(a.numel() // 256,)](
                    *descs, BLOCK_SIZE=256
                )
                return out

            def f(x, y):
                a = x.sin()
                c = unsafe_clone(a).cos()
                return tma_add(a, c), tma_add(y, c)

            f_compiled = torch.compile(f, mode="reduce-overhead", fullgraph=True)
            x = torch.randn(1024, device=device)
            y = torch.randn(1024, device=device)

            _, code = run_and_get_code(f_compiled, x, y)
            self.assertGreaterEqual(get_num_partitions(code), 2)
            for _ in range(3):
                self.assertEqual(f_compiled(x, y), f(x, y))

        def test_function_compiled_multiple_times(self, device):
            def foo(x):
                y = foo2(x)
                y2 = foo2(y)
                return y + y2

            def foo2(x):
                torch._dynamo.graph_break()
                return x * x * x

            foo_opt = torch.compile(foo)
            ones = torch.ones([4, 4], device=device)
            foo(ones)
            foo_opt(ones)
            foo_opt(ones)
            self.assertEqual(foo_opt(ones), foo(ones))
            # paths
            children = self.get_root_children()
            self.assertEqual(children, [1])

        def test_end_recording_early(self, device):
            def foo(x):
                y = x * x * x
                torch._dynamo.graph_break()
                z = x + y
                return z

            @torch.compile
            def foo2(x):
                return x + 4

            foo_opt = torch.compile(foo)

            for _ in range(3):
                out = foo_opt(torch.ones([4, 4], device=device))
                del out

                # when I tried inducing separate recordings via graph break,
                # the frame kept interfering by keeping outputs alive
                # this isn't great by simulates the logic.
                from torch._dynamo.mutation_guard import GenerationTracker

                GenerationTracker.generation -= 1

                out = foo2(torch.ones([4, 4], device=device))
                del out

            foo_opt(torch.ones([4, 4], device=device))

            # Two separate traces - one has a child, one doesn't
            self.assertEqual(self.get_root_children(), [1, 0])

        def test_execution_into_recording(self, device):
            def foo(x):
                y = x + x

                if y.sum() > 0:
                    return y + 10
                else:
                    return y - 10

            foo_opt = torch.compile(foo)
            inp = torch.zeros([4, 4], dtype=torch.float, device=device)
            self.assertEqual(foo_opt(inp), foo(inp))
            self.assertEqual(foo_opt(inp), foo(inp))

            inp.add_(1)
            out_eager = foo(inp)
            out_warmup = foo_opt(inp)
            self.assertEqual(out_warmup, out_eager)
            # warmup should be have storage deallocator hooked on
            self.assertEqual(all_live_block_count(), 1)

            out_live = foo_opt(inp)
            self.assertEqual(out_live, out_eager)

            # should be in recording mode, with storage deallocator hooked on
            self.assertEqual(all_live_block_count(), 1)
            # warmup should have been freed
            del out_warmup
            # should be in recording mode, with storage deallocator hooked on
            self.assertEqual(all_live_block_count(), 1)

            del out_live
            self.assertEqual(all_live_block_count(), 0)

            out = foo_opt(inp)
            self.assertEqual(foo(inp), out)

            # should be in execution mode
            self.assertEqual(all_live_block_count(), 0)

        def test_forward_with_skipped_cudagraphed_backward(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x * x * x

            for _ in range(3):
                inp = torch.rand([20, 20], device=device, requires_grad=True)
                out = foo(inp)

                with config.patch(force_disable_cudagraph_TESTING_ONLY=True):
                    back_inp = torch.empty_strided([20, 20], [0, 1], device=device)
                    out.backward(back_inp)

            # we should not have cudagraph'd the backwards
            new_id = self.get_manager().new_graph_id().id
            self.assertEqual(new_id, 1)

            self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)

        @torch._functorch.config.patch(
            {
                "enable_autograd_cache": True,
                "autograd_cache_allow_custom_autograd_functions": True,
            }
        )
        @torch._inductor.config.patch(
            {"fx_graph_cache": True, "fx_graph_remote_cache": False}
        )
        @parametrize("aliased", (False, True))
        @parametrize("graph_partition", (False, True))
        def test_input_mutated_in_backward(self, device, graph_partition, aliased):
            # The backward writes to buf, which the forward reads (when aliased,
            # through the synthetic base of buf and y). The compiled forward
            # returns a static copy of that input, so the write has to go to the
            # caller's buf instead, also on an AOTAutogradCache hit.
            class Fn(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x, buf, y):
                    ctx.save_for_backward(buf)
                    return x * 2 + buf.sum() + y.sum()

                @staticmethod
                def backward(ctx, grad):
                    (buf,) = ctx.saved_tensors
                    buf.add_(1)
                    return grad * 2, None, None

            def f(x, buf, y):
                return Fn.apply(x, buf, y)

            def other_input(buf):
                return buf.view(-1) if aliased else torch.ones(4, device=device)

            counters.clear()
            AOTAutogradCache.clear()
            FxGraphCache.clear()
            with config.patch(graph_partition=graph_partition):
                opt_f = torch.compile(f, mode="reduce-overhead")
                buf, opt_buf = (torch.zeros(4, device=device) for _ in range(2))
                for _ in range(2):
                    torch._dynamo.reset()
                    for _ in range(3):
                        x, opt_x = (
                            torch.ones(4, device=device, requires_grad=True)
                            for _ in range(2)
                        )
                        out = f(x, buf, other_input(buf))
                        opt_out = opt_f(opt_x, opt_buf, other_input(opt_buf))
                        out.sum().backward()
                        opt_out.sum().backward()
                        self.assertEqual(out, opt_out)
                        self.assertEqual(buf, opt_buf)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
            # The forward ran under cudagraphs.
            self.assertFalse(self.get_manager().new_graph_id().id == 0)

        @torch._functorch.config.patch(
            {
                "enable_autograd_cache": True,
                "autograd_cache_allow_custom_autograd_functions": True,
            }
        )
        @torch._inductor.config.patch(
            {
                "fx_graph_cache": True,
                "fx_graph_remote_cache": False,
                "triton.cudagraph_support_input_mutation": False,
            }
        )
        @parametrize("graph_partition", (False, True))
        def test_forward_with_backward_input_mutation_skip(
            self, device, graph_partition
        ):
            # Reproduces the fbcode default (cudagraph_support_input_mutation=False):
            # only the backward mutates buf, so it skips cudagraphs via
            # disabled_cudagraphs_reason. It must still mark backward execution so
            # the cudagraphed forward can advance generations and record a graph.
            class Fn(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x, buf):
                    ctx.save_for_backward(buf)
                    return x * 2 + buf.sum()

                @staticmethod
                def backward(ctx, grad):
                    (buf,) = ctx.saved_tensors
                    buf.add_(1)
                    return grad * 2, None

            def f(x, buf):
                return Fn.apply(x, buf)

            counters.clear()
            AOTAutogradCache.clear()
            FxGraphCache.clear()
            with config.patch(graph_partition=graph_partition):
                opt_f = torch.compile(f, mode="reduce-overhead")
                buf = torch.zeros(4, device=device)
                for hits in (0, 1):
                    torch._dynamo.reset()
                    for _ in range(3):
                        x = torch.ones(4, device=device, requires_grad=True)
                        out = opt_f(x, buf)
                        out.sum().backward()
                    self.assertEqual(
                        counters["aot_autograd"]["autograd_cache_hit"], hits
                    )
                    self.assertEqual(
                        counters["aot_autograd"]["autograd_cache_bypass"], 0
                    )
                    manager = self.get_manager()
                    self.assertIsNotNone(manager)
                    self.assertFalse(manager.running_forwards_with_pending_backwards)
                    self.assertEqual(manager.new_graph_id().id, 1)

        @torch._functorch.config.patch("enable_autograd_cache", True)
        @torch._inductor.config.patch("fx_graph_cache", True)
        @torch._inductor.config.patch("fx_graph_remote_cache", False)
        # Currently fx graph cache is turned off for specialize_float=False
        @torch._dynamo.config.patch("specialize_float", True)
        def test_cache_hit_forward_miss_backward(self, device):
            # Test that we don't cache cudagraphs, skipping cudagraphs on backward on a cache miss

            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x * x * x

            # Run forwards, fx graph should cache miss
            for _ in range(3):
                torch._dynamo.reset()
                counters.clear()
                FxGraphCache.clear()
                AOTAutogradCache.clear()

                with config.patch(force_disable_cudagraph_TESTING_ONLY=True):
                    inp = torch.rand([20, 20], device=device, requires_grad=True)
                    out = foo(inp)
                    self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

                    # Reset dynamo and related caches except for FXGraphCache
                    torch._dynamo.reset()
                    # Forwards should be a cache hit now, we still skip cudagraphs
                    inp = torch.rand([20, 20], device=device, requires_grad=True)
                    out = foo(inp)
                    self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
                    self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

                # Run the backward without the force-disable knob; cache should
                # miss for the backward, but cudagraphs should not run because
                # the forward already skipped.
                back_inp = torch.empty_strided([20, 20], [0, 1], device=device)
                out.backward(back_inp)
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)

            # Run it one more time, this time AOTAutogradCache will hit
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

            torch._dynamo.reset()
            inp = torch.rand([20, 20], device=device, requires_grad=True)
            out = foo(inp)
            back_inp = torch.empty_strided([20, 20], [0, 1], device=device)
            out.backward(back_inp)

            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

            # we should not have cudagraph'd anything
            if self.get_manager() is not None:
                raise AssertionError

        @torch._functorch.config.patch("enable_autograd_cache", True)
        @torch._inductor.config.patch("fx_graph_cache", True)
        @torch._inductor.config.patch("fx_graph_remote_cache", False)
        # Currently fx graph cache is turned off for specialize_float=False
        @torch._dynamo.config.patch("specialize_float", True)
        @requires_multigpu()
        def test_cached_boxed_forward_device_index(self):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x * x * x

            # Run with device index 1 so that we can see
            # on a cache hit we stay on device index 1
            device = torch.device(self.device_type, 1)
            with torch.accelerator.device_index(1):
                inp = torch.rand([20, 20], device=device, requires_grad=True)
                out = foo(inp)
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
                # Compile the backward and save to cache
                back_inp = torch.empty_strided([20, 20], [0, 1], device=device)
                out.backward(back_inp)
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

                # Reset dynamo and rerun a few times
                for i in range(3):
                    torch._dynamo.reset()

                    inp = torch.rand([20, 20], device=device, requires_grad=True)
                    out = foo(inp)
                    # Should cache hit each time; boxed_forward_device_index should still be set properly to 1
                    self.assertEqual(
                        counters["aot_autograd"]["autograd_cache_hit"], i + 1
                    )
                    back_inp = torch.empty_strided([20, 20], [0, 1], device=device)
                    out.backward(back_inp)

            # After everything, we should have cudagraphs on device 1
            self.assertTrue(self.get_manager(device_index=0) is None)
            self.assertFalse(self.get_manager(device_index=1) is None)

        @torch._functorch.config.patch("enable_autograd_cache", True)
        @torch._inductor.config.patch("fx_graph_cache", True)
        @torch._inductor.config.patch("fx_graph_remote_cache", False)
        # Currently fx graph cache is turned off for specialize_float=False
        @torch._dynamo.config.patch("specialize_float", True)
        def test_backward_gets_cached_cudagraphs(self):
            # We pass cpu tensors to foo and save that into the cache
            # On a subsequent run in a new process, cudagraphs should be
            # disabled properly on both forward and backwards runs.

            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x * x * x

            torch._dynamo.reset()
            counters.clear()
            FxGraphCache.clear()
            AOTAutogradCache.clear()

            # Use cpu device to disable cudagraphs during compilation
            inp = torch.rand([20, 20], device="cpu", requires_grad=True)
            out = foo(inp)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

            back_inp = torch.empty_strided([20, 20], [0, 1], device="cpu")
            out.backward(back_inp)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)

            # Run again on new process
            torch._dynamo.reset()

            # Forward and backward should also disable cudagraphs without compilation
            inp = torch.rand([20, 20], device="cpu", requires_grad=True)
            out = foo(inp)
            # AOTAutogradCache will load the forward and the backward from cache immediately, so fx_graph_cache_hit will equal 2
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
            torch._dynamo.reset()

            back_inp = torch.empty_strided([20, 20], [0, 1], device="cpu")
            out.backward(back_inp)

            # we should not have cudagraph'd anything
            if self.get_manager() is not None:
                raise AssertionError

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        @torch._functorch.config.patch("enable_autograd_cache", True)
        @torch._inductor.config.patch("fx_graph_cache", True)
        @torch._inductor.config.patch("fx_graph_remote_cache", False)
        # Currently fx graph cache is turned off for specialize_float=False
        @torch._dynamo.config.patch("specialize_float", True)
        def test_cached_forward_backward(self, device):
            counters.clear()
            AOTAutogradCache.clear()
            FxGraphCache.clear()

            @torch.compile
            def foo(x):
                torch.manual_seed(0)
                y = x * 2
                return torch.sin(y) * torch.nn.functional.dropout(x, p=0.4)

            inp = torch.rand([4, 4], requires_grad=True, device=device)
            inp2 = inp.detach().clone().requires_grad_(True)
            out = foo(inp)

            out.sum().backward()

            self.assertEqual(self.get_root_children(), [1])

            # the three saved tensors should die in the backward
            # we kept alive the output
            self.assertEqual(self.curr_node().expected_dead_indices_before_graph, [])
            if torch._inductor.config.graph_partition:
                self.assertEqual(
                    self.curr_node().expected_dead_indices_after_graph,
                    [(0, 0), (0, 2)],
                )
            else:
                self.assertEqual(
                    self.curr_node().expected_dead_indices_after_graph,
                    [(0, 1), (0, 2)],
                )
            self.assertFalse(self.get_manager().new_graph_id().id == 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)

            # Reset dynamo and rerun. We should see a cache hit now
            torch._dynamo.reset()

            out2 = foo(inp2)
            out2.sum().backward()
            self.assertEqual(out, out2)
            self.assertEqual(inp.grad, inp2.grad)

            self.assertEqual(self.get_root_children(), [1])
            self.assertFalse(self.get_manager().new_graph_id().id == 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

        @parametrize("backend", ("inductor", "cudagraphs"))
        def test_forward_backward_not_called(self, device, backend):
            def foo(x, y):
                x_out = x * x * x
                torch._dynamo.graph_break()
                y_out = y * y * y
                return x_out, y_out

            foo = get_compile_fn(backend)(foo)

            for _ in range(3):
                inps = [
                    torch.rand([20, 20], requires_grad=True, device=device)
                    for _ in range(2)
                ]
                x_out, y_out = foo(inps[0], inps[1])
                x_out.sum().backward()

            self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)

            # we should not have cudagraph'd the y backward
            new_id = self.get_manager().new_graph_id().id
            self.assertEqual(new_id, 3)

        def _test_unaligned_static_input_impl(self, expected_clones):
            device = self.device_type

            def fn(x, y):
                return (x + y,)

            def get_aligned_inputs():
                return [torch.rand([5, 5], device=device) for _ in range(2)]

            mod = make_fx(fn)(*get_aligned_inputs())

            mode = torch._subclasses.FakeTensorMode()

            with mode:
                inps = [torch.rand([6, 5], device=device)[1:] for _ in range(2)]

            compiled_f = compile_fx_inner(
                mod, inps, static_input_idxs=[0], cudagraphs=True
            )

            def get_unaligned_inputs():
                return [torch.rand([6, 5], device=device)[1:] for _ in range(2)]

            class CloneCounterMode(TorchDispatchMode):
                def __init__(self) -> None:
                    self.count = 0

                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    kwargs = {} if kwargs is None else kwargs
                    self.count += func is torch.ops.aten.clone.default
                    return func(*args, **kwargs)

            for _ in range(3):
                with CloneCounterMode() as m:
                    compiled_f(get_unaligned_inputs())
                    self.assertEqual(m.count, expected_clones)

                    compiled_f(get_aligned_inputs())
                    self.assertEqual(m.count, expected_clones)

        def test_unaligned_static_input_trees(self):
            self._test_unaligned_static_input_impl(expected_clones=0)

        @onlyCUDA
        @torch._inductor.config.patch("triton.cudagraph_trees", False)
        def test_unaligned_static_input_non_trees(self):
            self._test_unaligned_static_input_impl(expected_clones=0)

        @torch._inductor.config.patch("triton.cudagraphs", False)
        def test_unaligned_static_input_no_cudagraphs(self):
            self._test_unaligned_static_input_impl(expected_clones=0)

        @torch._inductor.config.patch("graph_partition", True)
        @torch._inductor.config.patch("implicit_fallbacks", True)
        def test_graph_partition_custom_rule(self, device):
            @torch.library.custom_op("mylib::bar", mutates_args=())
            def bar(x: torch.Tensor, flag: int) -> torch.Tensor:
                return x.clone()

            @bar.register_fake
            def _(x, flag):
                return x.clone()

            def f(x, flag):
                x = x + 1
                x = bar(x, flag)
                x = x + 1
                return x

            x = torch.randn(2, device=device)
            f_compiled = torch.compile(f, mode="reduce-overhead", fullgraph=True)
            _, code = run_and_get_code(f_compiled, x, True)
            num_partitions = get_num_partitions(code)
            self.assertEqual(num_partitions, 1)

            @torch.library.custom_op("mylib::baz", mutates_args=())
            def baz(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            @baz.register_fake
            def _(x):
                return x.clone()

            # custom_should_partition_ops takes effect which lead to 2 partitions
            torch._inductor.config.custom_should_partition_ops = ["mylib::baz"]

            def f(x):
                x = x + 1
                x = baz(x)
                x = x + 1
                return x

            f_compiled = torch.compile(f, mode="reduce-overhead", fullgraph=True)
            _, code = run_and_get_code(f_compiled, x)
            num_partitions = get_num_partitions(code)
            self.assertEqual(num_partitions, 2)

            # update the config should NOT force recompile
            torch._inductor.config.custom_should_partition_ops = []
            with torch.compiler.set_stance("fail_on_recompile"):
                f_compiled(x)

            # run_and_get_code forces recompile. Now we should cache miss, recompile, and
            # only have 1 partition.
            _, code = run_and_get_code(f_compiled, x)
            num_partitions = get_num_partitions(code)
            self.assertEqual(num_partitions, 1)

            # test that op_overload name takes effect which lead to 2 partitions
            torch._inductor.config.custom_should_partition_ops = ["mylib::baz.default"]

            f_compiled = torch.compile(f, mode="reduce-overhead", fullgraph=True)
            _, code = run_and_get_code(f_compiled, x)
            num_partitions = get_num_partitions(code)
            self.assertEqual(num_partitions, 2)

        @torch._inductor.config.patch("graph_partition", True)
        @torch._inductor.config.patch("implicit_fallbacks", True)
        @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
        def test_cudagraph_unsafe_unbacked_ops(self, device):
            @torch.library.custom_op("mylib::get_size", mutates_args=())
            def get_size(x: torch.Tensor) -> int:
                return x.shape[0] // 2

            @get_size.register_fake
            def _(x):
                ctx = torch.library.get_ctx()
                return ctx.new_dynamic_size(min=0, max=x.shape[0])

            x = torch.randn(8, 8, device=device)
            W1 = torch.randn(8, 8, device=device)
            W2 = torch.randn(8, 8, device=device)

            def f(q):
                # input q is on gpu. Here, we have 1 cuda addition op followed by cpu <> gpu device copy
                # to enforce 1 graph partition. `torch._inductor.config.cudagraph_unsafe_unbacked_ops`
                # will decide whether we have 1 more graph partition (i.e., 1 graph partition
                # or 2 graph partitions in total).
                q = q + 1
                q_cpu = q.cpu()
                q = q_cpu.to(device)

                num_decode = torch.ops.mylib.get_size(q)  # Returns unbacked SymInt

                torch._check(num_decode >= 0)
                torch._check(num_decode <= q.shape[0])

                num_prefill = q.shape[0] - num_decode

                decode_q = q.narrow(0, 0, num_decode)
                prefill_q = q.narrow(0, num_decode, num_prefill)

                prefill_out = prefill_q @ W1
                prefill_out2 = prefill_out @ W2

                decode_out = decode_q @ W1

                return prefill_out2, decode_out

            f_compiled = torch.compile(f, mode="reduce-overhead", fullgraph=True)
            _, code = run_and_get_code(f_compiled, x)
            num_partitions_before = get_num_partitions(code)
            # 2 partition since ops using unbacked symints are kept in graph partitions
            self.assertEqual(num_partitions_before, 2)

            # With config, ops using the unbacked symint should be partitioned out
            torch._inductor.config.cudagraph_unsafe_unbacked_ops = ["mylib::get_size"]

            f_compiled = torch.compile(f, mode="reduce-overhead", fullgraph=True)
            _, code = run_and_get_code(f_compiled, x)
            num_partitions_after = get_num_partitions(code)
            # 1 partition since ops using unbacked symints are excluded from graph partitions
            self.assertEqual(num_partitions_after, 1)

            # Test with op_overload name (with .default suffix)
            torch._inductor.config.cudagraph_unsafe_unbacked_ops = [
                "mylib::get_size.default"
            ]

            f_compiled = torch.compile(f, mode="reduce-overhead", fullgraph=True)
            _, code = run_and_get_code(f_compiled, x)
            num_partitions_overload = get_num_partitions(code)
            # 1 partition since ops using unbacked symints are excluded from graph partitions
            self.assertEqual(num_partitions_overload, 1)

        # Pin graph_partition=False so the "disabling cudagraphs due to
        # incompatible op ..." log line is actually emitted. With
        # graph_partition=True (OSS default), incompatible ops are handled
        # by partitioning rather than disabling cudagraphs, and the FileCheck
        # pattern below never appears.
        @torch._inductor.config.patch("graph_partition", False)
        def test_topk_skips_cudagraph_on_hip(self, device):
            # rocm workaround: topk kernels fault under cudagraph trees
            # on the 2nd replay of a recorded graph.
            BEAM_SIZE = 64
            VOCAB_SIZE = 512

            @torch.no_grad()
            def generate(h0):
                scores, _ = torch.topk(h0, k=BEAM_SIZE, dim=-1)
                return scores

            compiled = torch.compile(generate, fullgraph=True, mode="reduce-overhead")

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                for _ in range(3):
                    torch.compiler.cudagraph_mark_step_begin()
                    h0 = torch.randn(
                        8,
                        BEAM_SIZE * VOCAB_SIZE,
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    compiled(h0)
                    torch.get_device_module(device).synchronize()

            if torch.version.hip is not None:
                FileCheck().check(
                    "skipping cudagraphs due to disabling cudagraphs due to "
                    "incompatible op aten.topk.default"
                ).run(log_stream.getvalue())

        @torch._inductor.config.patch("graph_partition", True)
        @torch._inductor.config.patch("implicit_fallbacks", True)
        def test_graph_partition_with_memory_plan_reuse(self, device):
            BATCH_SIZE = 16
            MLP_SIZE = 128
            HIDDEN_SIZE = 128
            RANDOM_SEED = 0

            @torch.library.custom_op(
                "silly::attention",
                mutates_args=["out"],
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def attention(
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor
            ) -> None:
                out.copy_(q + k + v)

            @attention.register_fake
            def _(q, k, v, out):
                return None

            class ParentModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return x

            class Attention(torch.nn.Module):
                def __init__(self, mlp_size: int, hidden_size: int) -> None:
                    super().__init__()
                    self.pre_attn = torch.nn.Linear(mlp_size, hidden_size, bias=False)
                    self.post_attn = torch.nn.Linear(hidden_size, mlp_size, bias=False)
                    self.rms_norm_weight = torch.nn.Parameter(torch.ones(hidden_size))

                def rms_norm_ref(self, x: torch.Tensor) -> torch.Tensor:
                    x_f32 = x.float()
                    return (
                        x_f32
                        * torch.rsqrt(
                            torch.mean(x_f32.square(), dim=-1, keepdim=True) + 1e-6
                        )
                        * self.rms_norm_weight
                    ).to(x.dtype)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    x = self.pre_attn(x)
                    x = self.rms_norm_ref(x)
                    attn_output = torch.empty_like(x)
                    torch.ops.silly.attention(x, x, x, attn_output)
                    x = attn_output
                    x = self.rms_norm_ref(x)
                    x = self.post_attn(x)
                    return x

            class CompiledAttention(torch.nn.Module):
                def __init__(
                    self,
                    *,
                    mlp_size: int,
                    hidden_size: int,
                ) -> None:
                    super().__init__()
                    self.attn = Attention(mlp_size, hidden_size)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.attn(x)

            class CompiledAttentionTwo(CompiledAttention):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.attn(x) + x

            class SimpleModelWithTwoGraphs(ParentModel):
                def __init__(
                    self,
                    *,
                    mlp_size: int,
                    hidden_size: int,
                ) -> None:
                    super().__init__()
                    self.attn_one = CompiledAttention(
                        mlp_size=mlp_size,
                        hidden_size=hidden_size,
                    )
                    self.attn_two = CompiledAttentionTwo(
                        mlp_size=mlp_size,
                        hidden_size=hidden_size,
                    )

                    self.hidden_states = torch.zeros((BATCH_SIZE, MLP_SIZE)).to(device)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    bsz = x.shape[0]
                    # CUDAGraph expects same tensor addresses for each run
                    self.hidden_states[:bsz].copy_(x)
                    x = self.attn_one(self.hidden_states[:bsz])
                    self.hidden_states[:bsz].copy_(x)
                    x = self.attn_two(self.hidden_states[:bsz])
                    return x

            eager_model = (
                SimpleModelWithTwoGraphs(
                    mlp_size=MLP_SIZE,
                    hidden_size=HIDDEN_SIZE,
                )
                .eval()
                .to(device)
            )

            compiled_model = torch.compile(eager_model, mode="reduce-overhead")

            inputs = torch.randn(BATCH_SIZE, MLP_SIZE).to(device)

            for _ in range(3):
                eager_out = eager_model(inputs)
                compiled_out = compiled_model(inputs)
                self.assertEqual(eager_out, compiled_out)

        @onlyCUDA
        @torch._inductor.config.patch("graph_partition", True)
        @torch._inductor.config.patch("triton.cudagraph_trees", False)
        def test_graph_partition_gc(self):
            def _test_dummy():
                def foo(x):
                    return x + 1

                foo = torch.compile(foo)
                for _ in range(3):
                    foo(torch.randn(2, 3, device="cuda"))

            _test_dummy()
            gc.collect()
            self.assertIsNone(self.get_manager())

        def test_sparsity(self, device):
            def foo(view_6, buf31):
                return aten._sparse_coo_tensor_with_dims_and_tensors(
                    1,
                    1,
                    [1000000, 64],
                    view_6,
                    buf31,
                    dtype=torch.float32,
                    layout=torch.sparse_coo,
                    device=device,
                    pin_memory=None,
                )

            foo_opt = torch.compile(foo)

            view_6 = torch.zeros([1, 102397], dtype=torch.int64, device=device)
            buf31 = torch.rand([102397, 64], device=device)

            for _ in range(3):
                self.assertEqual(foo_opt(view_6, buf31), foo(view_6, buf31))

        def test_accumulate_multiple_recordings(self, device):
            def foo(x):
                y = x + x + x
                torch._dynamo.graph_break()
                if y.sum() <= 0:
                    return y
                else:
                    return y * 10

            foo_opt = torch.compile(foo)

            # two separate compilations & recordings
            out1 = self.run_twc(foo_opt, torch.zeros([5], device=device))

            # out1 gets manually freed
            out2 = self.run_twc(foo_opt, torch.zeros([6], device=device))

            self.assertEqual(all_live_block_count(), 1)

            out3 = self.run_twc(foo_opt, torch.ones([5], device=device))

            self.assertEqual(out3, foo(torch.ones([5], device=device)))

            self.assertEqual(all_live_block_count(), 1)
            del out1, out2
            self.assertEqual(all_live_block_count(), 1)

            del out3
            gc.collect()
            self.assertEqual(all_live_block_count(), 0)

        @torch._inductor.config.patch("freezing", True)
        def test_constant_output(self, device):
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.param = torch.nn.Parameter(
                        torch.tensor([float(i) for i in range(10)], device=device)
                    )

                def forward(self, inp):
                    return self.param, self.param[0:2], inp + 2

            inp = torch.tensor([2], device=device)
            m = Mod()
            with torch.no_grad():
                out_eager = m(inp)

                m_comp = torch.compile(m)
                for _ in range(3):
                    self.assertEqual(out_eager, m_comp(inp))

        def test_live_outputs_multiple_graphs(self, device):
            def foo(x):
                x = x + x + x
                y = x + 1
                torch._dynamo.graph_break()
                z = x * x
                if z.sum() > 0:
                    return y + 1
                else:
                    return y

            foo_opt = torch.compile(foo)

            self.run_twc(foo_opt, torch.zeros([5], device=device))
            self.assertEqual(self.num_checkpoints(), 0)
            out = self.run_twc(foo_opt, torch.ones([5], device=device))

            self.assertEqual(all_live_block_count(), 1)

            del out
            self.assertEqual(all_live_block_count(), 0)

            # we need to checkpoint from function to warmup y + 1,
            # and then again to record it
            self.assertEqual(self.num_checkpoints(), 2)

        def test_expanded_inputs(self, device):
            x = torch.rand(1, 512, device=device).expand(4, 512)

            def foo(x):
                return x + 4 + torch.ones([4, 512], device=device)

            foo_opt = torch.compile()(foo)

            for _ in range(3):
                self.assertEqual(foo_opt(x), foo(x))

            self.assertFalse(self.get_manager().new_graph_id().id == 0)

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_tensor_dies_between_checkpoint(self, device):
            def foo(args):
                x = args[0]
                args.clear()
                return x + torch.rand_like(x), x + 2

            inp = torch.rand([4], device=device)
            original_input = inp
            inp_list = [inp]
            foo_cg = self.cudagraphify_impl(foo, inp_list, ())
            foo_cg(inp_list)
            foo_cg([inp])

            out1, out2 = foo_cg([inp])
            inp = [out1]

            del out1, out2

            def foo2(args):
                x = args[0]
                args.clear()
                return [x * x * x]

            self.assertEqual(self.num_checkpoints(), 0)
            foo2_cg = self.cudagraphify_impl(foo2, inp, ())

            x = foo2_cg(inp)[0]

            self.assertEqual(self.num_checkpoints(), 1)
            # out2 dies between the previous recording and the new one,
            # need to be manually deallocated after the checkpoint

            self.assertEqual(all_live_block_count(), 1)
            del x
            self.assertEqual(all_live_block_count(), 0)

            # Replay the original RNG graph after restoring its pool checkpoint.
            torch.get_device_module(device).manual_seed(123)
            expected = original_input + torch.rand_like(original_input)
            torch.get_device_module(device).manual_seed(123)
            actual, _ = self.replay_next_generation(foo_cg, [original_input])
            self.assertEqual(actual, expected)

        def test_aliased_storage_single_weakref(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                x = x * 20
                x_alias = x[0]
                y = x * 10
                y_alias = y[0]
                torch._dynamo.graph_break()
                ind = torch.tensor(4, device=device)
                x_alias2 = x[ind:]
                y_alias2 = y[ind:]
                return x, x_alias, x_alias2, y_alias, y_alias2

            for _ in range(4):
                outs = foo(torch.rand([20, 20], device=device))

                ptr_to_ref = {
                    out.untyped_storage().data_ptr(): out.untyped_storage()._cdata
                    for out in outs
                }

                self.assertEqual(len(ptr_to_ref), 2)
                for out in outs:
                    self.assertEqual(
                        ptr_to_ref[out.untyped_storage().data_ptr()],
                        out.untyped_storage()._cdata,
                    )
                del outs
                del out

            node = self.get_manager().current_node
            self.assertEqual(len(list(node.path_live_weakrefs())), 0)
            self.assertFalse(self.get_manager().new_graph_id().id == 0)

        def _test_aliasing_static_ref(self):
            device = self.device_type

            class Mod(torch.nn.Linear):
                def forward(self, x):
                    return self.weight.T @ x, self.weight.T, self.weight[0:4]

            m = Mod(10, 10).to(device)

            @torch.compile(mode="reduce-overhead")
            def foo(mod, x):
                return mod(x)

            @torch.compile(mode="reduce-overhead")
            def foo2(x):
                return x[2:]

            param_c = cdata(m.weight)
            for _ in range(3):
                x = torch.rand([10, 10], device=device, requires_grad=True)
                torch.compiler.cudagraph_mark_step_begin()
                out1, alias_1, alias_2 = foo(m, x)
                self.assertEqual(len({param_c, cdata(alias_1), cdata(alias_2)}), 1)

                out2 = foo2(out1)
                out2.sum().backward()
                self.assertEqual(cdata(out1), cdata(out2))
                m.weight.grad = None
                m.bias.grad = None

            node = self.curr_node()
            first_node = next(node._path_from_root)
            if torch._inductor.config.graph_partition:
                # graph partition may changed the order of outputs
                self.assertFalse(first_node.unaliased_in_all_paths[1])
                self.assertTrue(first_node.cached_tensor_outputs[1] is None)
            else:
                self.assertFalse(first_node.unaliased_in_all_paths[0])
                self.assertTrue(first_node.cached_tensor_outputs[0] is None)

        def test_aliasing_static_ref(self):
            self._test_aliasing_static_ref()

        @torch._inductor.config.patch("graph_partition", False)
        def test_aliasing_static_ref_no_graph_partition(self):
            self._test_aliasing_static_ref()

        @torch._inductor.config.patch("implicit_fallbacks", True)
        def test_multinomial(self, device):
            def sample_multinomial(probs, num_samples, replacement=True):
                return torch.multinomial(probs, num_samples, replacement=replacement)

            # Create and prepare probability tensor on GPU
            probs = torch.tensor([0.1, 0.2, 0.3, 0.4]).to(device)
            probs = probs / probs.sum()

            # Sample using the function
            num_skipped = counters["inductor"]["cudagraph_skips"]

            with torch._dynamo.utils.preserve_rng_state():
                samples = self.run_twc(
                    sample_multinomial, probs, num_samples=5, replacement=True
                )

            with torch._dynamo.utils.preserve_rng_state():
                samples_compiled = self.run_twc(
                    torch.compile(sample_multinomial),
                    probs,
                    num_samples=5,
                    replacement=True,
                )

            self.assertEqual(samples, samples_compiled)
            self.assertEqual(num_skipped, counters["inductor"]["cudagraph_skips"])

        def test_checkpointing_resets_persistent_refs(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x @ x

            def inp():
                return torch.rand([20, 20], device=device, requires_grad=False)

            for _ in range(3):
                foo(inp())

            self.assertEqual(self.num_checkpoints(), 0)

            out = foo(inp())
            out_ref = weakref.ref(out)
            del out
            self.assertIs(foo(inp()), out_ref())

            @torch.compile(mode="reduce-overhead")
            def foo2(x):
                return x[0], x @ x

            for i in range(2):
                out = foo(inp())

                from torch._dynamo.mutation_guard import GenerationTracker

                GenerationTracker.generation -= 1

                out_alias, out2 = foo2(out)
                del out_alias

                self.assertEqual(all_live_block_count(), 2)
                del out
                self.assertEqual(all_live_block_count(), 1)
                del out2
                self.assertEqual(all_live_block_count(), 0)

                self.assertEqual(self.num_checkpoints(), i + 1)

            new_out = foo(inp())
            curr_node = self.curr_node()
            self.assertFalse(curr_node.unaliased_in_all_paths[0])
            self.assertIsNot(new_out, out_ref())

        def test_aliased_static_parameter(self, device):
            inp = torch.rand([20, 20], device=device)

            def foo(args):
                x = args[0]
                args.clear()
                return (x[0],)

            foo_cg = self.cudagraphify_impl(foo, [inp], (0,))

            for _ in range(3):
                out = foo_cg([inp])[0]
                self.assertEqual(cdata(inp), cdata(out))

            node = self.curr_node()
            self.assertEqual(node.cached_tensor_outputs, [None])
            self.assertEqual(node.unaliased_in_all_paths, [False])

        def test_warmup_stream_sync(self, device):
            def foo(args):
                x = args[0]
                args.clear()
                x_orig = x
                for _ in range(100):
                    x = x @ x
                return (x,)

            inp = torch.rand([4096, 4096], device=device)
            ref = foo([inp])[0]
            torch.get_device_module(device).synchronize()

            user_stream = torch.get_device_module(device).Stream()
            with torch.get_device_module(device).stream(user_stream):
                foo_cg = self.cudagraphify_impl(foo, [inp], (0,))
                out = foo_cg([inp])[0]
                y = out + 1
                self.assertEqual(y, ref + 1)

        def test_unaligned_static_parameter(self, device):
            def gen_inp():
                inp = torch.ones([20], device=device)
                return [inp[1:]]

            def foo(args):
                x = args[0]
                args.clear()
                return (x + x,)

            foo_cg = self.cudagraphify_impl(foo, gen_inp(), (0,))

            for _ in range(3):
                out = foo_cg(gen_inp())
                self.assertEqual(out, foo(gen_inp()))
                del out

            node = self.curr_node()
            self.assertEqual(node.static_input_data_ptrs, [None])

        def test_amp_cache_disabled(self, device):
            @torch.compile()
            def foo(x):
                return x + x

            for _ in range(3):
                out = foo(torch.rand([4, 4], device=device, requires_grad=True))

            # amp cache for cudagraph outputs should be disabled
            t2 = torch.rand([4, 4], device=device)

            with torch.autocast(device_type=self.device_type, dtype=torch.float16):
                run_once = out @ t2

                out.detach().zero_()

                run_twice = out @ t2

                self.assertNotEqual(run_once, run_twice)

        def test_remove_hooks_on_cached_tensors(self, device):
            @torch.compile()
            def foo(x):
                return x * x

            inp = torch.rand([4], device=device, requires_grad=True)

            for _ in range(5):
                out = foo(inp)
                self.assertIsNone(out._backward_hooks)
                out.register_hook(lambda: None)

            # today, torch.compile never outputs a leaf tensor which is the only
            # tensor that can register _post_accumulate_grad_hooks
            # add this as a preventative test

            @torch.compile()
            def foo(x):
                return torch.rand([4], device=device, requires_grad=True)

            for _ in range(5):
                out = foo(inp)
                self.assertIsNone(out._post_accumulate_grad_hooks)
                out.register_post_accumulate_grad_hook(lambda: None)

        def test_multiple_insert_removal_caching(self, device):
            torch._C._set_cached_tensors_enabled(True)
            try:
                x = torch.rand([4], device=device)

                torch._C._add_cached_tensor(x)
                self.assertTrue(torch._C._is_cached_tensor(x))

                torch._C._add_cached_tensor(x)
                torch._C._remove_cached_tensor(x)

                self.assertFalse(torch._C._is_cached_tensor(x))
            finally:
                torch._C._set_cached_tensors_enabled(False)

        def test_accumulate_grad(self, device):
            # cudagraph trees shouldn't interfere with accumulation logic

            def compute_grad(grad_output, create_graph):
                x = torch.randn(5, 5, requires_grad=True, device=device)

                @torch.compile()
                def foo(x):
                    return x + 2

                y = foo(x)
                y.backward(grad_output, retain_graph=True)
                x_grad = x.grad
                x_grad_clone = x.grad.clone()
                y.backward(grad_output, create_graph=create_graph)
                return x_grad, x_grad_clone

            for _ in range(3):
                grad_output = torch.ones(5, 5, device=device)

                # Accumulate in-place when create_graph is False
                x_grad, x_grad_clone = compute_grad(grad_output, create_graph=False)
                self.assertEqual(x_grad, x_grad_clone * 2)

                # Accumulate out-of-place when create_graph is False
                x_grad, x_grad_clone = compute_grad(grad_output, create_graph=True)
                self.assertEqual(x_grad, x_grad_clone)

        def test_frozen_fn(self, device):
            @torch.compile()
            def foo(x):
                return x @ x

            for _ in range(3):
                out = foo(torch.rand([10, 10], device=device))

            self.assertTrue(self.get_manager().new_graph_id().id == 1)
            frozen = torch._dynamo.run(foo)

            for _ in range(3):
                out = frozen(torch.rand([10, 10], device=device))

            # didn't do additional recordings
            self.assertTrue(self.get_manager().new_graph_id().id == 2)

        def test_empty_cpu_tensor(self, device):
            def foo(x):
                return x @ x, torch.tensor([])

            foo_opt = torch.compile(foo)
            x = torch.rand([4], device=device)

            for _ in range(3):
                out_opt = foo_opt(x)
                self.assertEqual(foo(x), out_opt)

            self.assertTrue(self.get_manager().new_graph_id().id == 1)

        def test_output_alias(self, device):
            inp = torch.rand([20, 20], device=device)

            def foo(args):
                x = args[0]
                args.clear()
                out = x + x
                return (x, x[0])

            foo_cg = self.cudagraphify_impl(foo, [inp], ())

            for _ in range(3):
                out_1, out_2 = foo_cg([inp])
                self.assertEqual(cdata(out_1), cdata(out_2))
                del out_1, out_2
                self.assertEqual(len(list(self.curr_node().path_live_weakrefs())), 0)

            self.assertEqual(self.curr_node().cached_tensor_outputs, [None, None])

        def test_empty_storage(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return (
                    (x + x + x),
                    torch.zeros([0], device=device),
                    torch.zeros([100], device=device)[0:0],
                )

            inp = torch.rand([4], device=device)
            for _ in range(3):
                out = foo(inp)
                node = self.curr_node()
                self.assertEqual(len(list(node.path_live_weakrefs())), 1)

            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return (x + x + x), torch.rand([4], device=device) + 10

            inp = torch.rand([0], device=device)
            for _ in range(3):
                out = foo(inp)
                node = self.curr_node()
                self.assertEqual(len(list(node.path_live_weakrefs())), 1)

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_aliased_output_checkpoint(self, device):
            def foo(args):
                x = args[0]
                args.clear()
                y = x + 2
                return x + 1, y, y[0]

            inp = torch.rand([4, 4], device=device)
            foo_cg = self.cudagraphify_impl(foo, [inp], ())
            foo_cg([inp])
            foo_cg([inp])

            out1, out2, out3 = foo_cg([inp])
            inp = [out1]

            del out1, out2, out3

            def foo2(args):
                x = args[0]
                args.clear()
                return [x * x * x]

            self.assertEqual(self.num_checkpoints(), 0)
            foo2_cg = self.cudagraphify_impl(foo2, inp, ())

            x = foo2_cg(inp)[0]

            self.assertEqual(self.num_checkpoints(), 1)
            # out2 and out3 dies between the previous recording and the new one,
            # need to be manually deallocated after the checkpoint

            self.assertEqual(all_live_block_count(), 1)
            del x
            self.assertEqual(all_live_block_count(), 0)

        @onlyCUDA
        @unittest.skipUnless(
            (IS_X86 or IS_ARM64) and IS_LINUX, "cpp contexts are linux x86/aarch64 only"
        )
        @torch._inductor.config.patch("triton.cudagraph_trees_history_recording", True)
        @blas_library_context("cublas")
        @unittest.mock.patch.dict(os.environ, {"TORCH_DISABLE_ADDR2LINE": "0"})
        @unittest.skipUnless(
            os.environ.get("TORCH_CUBLAS_WORKSPACE_CACHE") == "1",
            "persistent BLAS workspace caching is disabled",
        )
        def test_workspace_allocation_error(self):
            from torch._inductor import graph_tree_backend

            torch._C._cuda_clearCublasWorkspaces()

            prev = graph_tree_backend.clear_cublas_manager

            try:
                graph_tree_backend.clear_cublas_manager = contextlib.nullcontext

                @torch.compile()
                def foo(x, y):
                    return x @ x

                inps = [torch.rand([400, 400], device="cuda") for _ in range(2)]

                thrown = False
                try:
                    foo(*inps)
                except Exception as e:
                    thrown = True
                    if not IS_ARM64:
                        # CUDA uses gemm/gemm_internal_cublas, ROCm uses bgemm_internal_cublaslt
                        self.assertTrue(
                            "at::cuda::blas::gemm<float, float>" in str(e)
                            or "at::cuda::blas::gemm_internal_cublas<float, float>"
                            in str(e)
                            or "at::cuda::blas::bgemm_internal_cublaslt<float, float>"
                            in str(e)
                        )
                        # CUDA and ROCm allocate BLAS workspaces through the
                        # shared allocation helper.
                        self.assertTrue(
                            "getCurrentCUDABlasHandle" in str(e)
                            or "allocateCUDABlasWorkspace" in str(e)
                            or "CUDABlasLtWorkspace" in str(e)
                        )

                self.assertTrue(thrown)

            finally:
                torch._C._cuda_clearCublasWorkspaces()
                graph_tree_backend.clear_cublas_manager = prev
                torch._inductor.cudagraph_trees.get_container(
                    self.device_idx
                ).tree_manager = None

        def test_peristed_output_livenes(self, device):
            @torch.compile
            def foo(x):
                return x + x

            for _ in range(3):
                foo(torch.rand([2, 2], device=device))

            node = self.get_manager().current_node
            self.assertEqual(len(list(node.path_live_weakrefs())), 0)

            out = foo(torch.rand([2, 2], device=device))
            self.assertTrue(out is node.cached_tensor_outputs[0])
            self.assertEqual(len(list(node.path_live_weakrefs())), 1)

            out_ref = out[0:]
            del out
            self.assertEqual(len(list(node.path_live_weakrefs())), 1)

            del out_ref
            self.assertEqual(len(list(node.path_live_weakrefs())), 0)

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_tensor_no_longer_in_pool(self, device):
            def foo(args):
                x = args[0]
                args.clear()
                return x + 1, x + 2

            inp = torch.rand([4], device=device)
            inp_list = [inp]
            foo_cg = self.cudagraphify_impl(foo, inp_list, ())
            x1, x2 = foo_cg(inp_list)

            def foo2(args):
                x = args[0]
                args.clear()
                return [x * x * x]

            inp_list = [x1]
            foo2_cg = self.cudagraphify_impl(foo2, inp_list, ())
            foo2_cg(inp_list)

            del x1, x2
            # TODO make configurable

            x1, x2 = foo_cg([inp])
            self.assertEqual(self.num_checkpoints(), 0)

            # input location has changed, should force recompile and checkpointing
            foo2_cg([torch.zeros_like(x1)])

            self.assertEqual(self.num_checkpoints(), 1)
            self.assertEqual(self.get_root_children(), [2])

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        @torch._inductor.config.patch(
            "triton.cudagraph_managed_input_rerecord_limit", 2
        )
        @torch._inductor.config.patch(
            "triton.cudagraph_managed_input_rerecord_action", "copy"
        )
        def test_demote_only_changing_cudagraph_managed_input(self, device):
            def producer(args):
                x = args[0]
                args.clear()
                return tuple(x + i for i in range(4))

            def consumer(args):
                changing, stable = args
                args.clear()
                return [changing + stable]

            inp = torch.rand([4], device=device)
            producer_cg = self.cudagraphify_impl(producer, [inp], ())
            consumer_cg = self.cudagraphify_impl(consumer, [inp, inp], ())

            def run_pair(idx):
                torch.compiler.cudagraph_mark_step_begin()
                producer_outputs = producer_cg([inp])
                consumer_inputs = [producer_outputs[idx], producer_outputs[-1]]
                result = consumer_cg(consumer_inputs)[0]
                self.assertEqual(
                    result, consumer([producer_outputs[idx], producer_outputs[-1]])[0]
                )
                del result, producer_outputs

            run_pair(0)
            run_pair(1)

            root = next(self.get_roots())
            children = next(iter(root.children.values()))
            self.assertEqual(len(children), 2)
            self.assertEqual(children[-1].cudagraph_managed_idxs, [0, 1])
            self.assertEqual(children[-1].input_copy_idxs, [])

            run_pair(2)
            self.assertEqual(len(children), 3)
            self.assertEqual(children[-1].cudagraph_managed_idxs, [1])
            self.assertEqual(children[-1].input_copy_idxs, [0])
            self.assertEqual(children[-1].non_static_input_idx, [])
            self.assertTrue(0 in children[-1].static_input_idxs)

            run_pair(3)
            self.assertEqual(len(children), 3)

        @config.patch(
            {
                "triton.skip_cudagraph_warmup": True,
                "triton.cudagraph_managed_input_rerecord_limit": 1,
            }
        )
        def test_demoted_input_alias_lifetime(self, device):
            def producer(args):
                x = args[0]
                args.clear()
                return tuple(x + i for i in range(3))

            def consumer(args):
                x, y = args
                args.clear()
                return [x + y]

            inp = torch.ones(4, device=device)
            producer_cg = self.cudagraphify_impl(producer, [inp], ())
            consumer_cg = self.cudagraphify_impl(consumer, [inp, inp], ())
            child = None
            for idx in range(3):
                torch.compiler.cudagraph_mark_step_begin()
                outputs = producer_cg([inp])
                args = [outputs[idx], outputs[-1]]
                del outputs
                consumer_cg(args)
                if idx == 1:
                    child = self.curr_node()
                    self.assertIn((0, 1), child.expected_dead_indices_after_graph)
            self.assertIs(self.curr_node(), child)

        @torch._inductor.config.patch(
            {
                "triton.skip_cudagraph_warmup": True,
                "triton.cudagraph_managed_input_rerecord_limit": 3,
            }
        )
        def test_does_not_demote_stabilized_cudagraph_managed_input(self, device):
            def producer(args):
                x = args[0]
                args.clear()
                return tuple(x + i for i in range(6))

            def consumer(args):
                x, y = args
                args.clear()
                return [x + y]

            inp = torch.rand(4, device=device)
            producer_cg = self.cudagraphify_impl(producer, [inp], ())
            consumer_cg = self.cudagraphify_impl(consumer, [inp, inp], ())
            for stable, changing in ((0, 2), (1, 3), (1, 4), (1, 5)):
                torch.compiler.cudagraph_mark_step_begin()
                outputs = producer_cg([inp])
                result = consumer_cg([outputs[stable], outputs[changing]])[0]
                self.assertEqual(result, outputs[stable] + outputs[changing])
                del result, outputs

            root = next(self.get_roots())
            children = next(iter(root.children.values()))
            self.assertEqual(children[-1].input_copy_idxs, [1])
            self.assertEqual(children[-1].cudagraph_managed_idxs, [0])

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        @torch._inductor.config.patch(
            "triton.cudagraph_managed_input_rerecord_limit", 1
        )
        @torch._inductor.config.patch(
            "triton.cudagraph_managed_input_rerecord_action", "skip"
        )
        def test_skip_changing_cudagraph_managed_input(self, device):
            def producer(args):
                x = args[0]
                args.clear()
                return tuple(x + i for i in range(3))

            consumer_calls = 0

            def consumer(args):
                nonlocal consumer_calls
                consumer_calls += 1
                x = args[0]
                args.clear()
                return [x + 1]

            inp = torch.rand([4], device=device)
            producer_cg = self.cudagraphify_impl(producer, [inp], ())
            consumer_cg = self.cudagraphify_impl(consumer, [inp], ())

            def run_pair(idx):
                torch.compiler.cudagraph_mark_step_begin()
                producer_outputs = producer_cg([inp])
                consumer_input = producer_outputs[idx]
                expected = consumer_input + 1
                result = consumer_cg([consumer_input])[0]
                self.assertEqual(result, expected)
                del consumer_input, expected, result, producer_outputs

            run_pair(0)

            root = next(self.get_roots())
            children = next(iter(root.children.values()))
            self.assertEqual(len(children), 1)
            self.assertEqual(consumer_calls, 1)

            run_pair(1)
            self.assertEqual(len(children), 1)
            self.assertEqual(consumer_calls, 2)
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

            # A pointer matching the recorded child still takes the persistent skip.
            run_pair(0)
            self.assertEqual(len(children), 1)
            self.assertEqual(consumer_calls, 3)
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

        def test_managed_input_rerecord_compile_options(self, device):
            def fn(x):
                return x + 1

            compiled = torch.compile(
                fn,
                options={
                    "triton.cudagraphs": True,
                    "triton.cudagraph_managed_input_rerecord_limit": 7,
                    "triton.cudagraph_managed_input_rerecord_action": "skip",
                },
            )
            actual = compiled(torch.ones(4, device=device))
            self.assertEqual(actual, torch.full((4,), 2.0, device=device))

            wrapped_functions = list(self.get_manager().ids_to_funcs.values())
            self.assertEqual(len(wrapped_functions), 1)
            self.assertEqual(
                wrapped_functions[0].cudagraph_managed_input_rerecord_limit, 7
            )
            self.assertEqual(
                wrapped_functions[0].cudagraph_managed_input_rerecord_action, "skip"
            )

        @parametrize("compile_options", (False, True))
        def test_initial_mempool_allocation(self, device, compile_options):
            def foo(args):
                x = args[0]
                args.clear()
                return [x + 1]

            inp = torch.rand([2 * (1 << 20)], device=device)
            option = {"triton.cudagraph_initial_mempool_allocation_gb": 40 / 1024}
            if compile_options:
                foo_cg = torch.compile(
                    lambda x: x + 1, options={"triton.cudagraphs": True, **option}
                )
                self.assertEqual(foo_cg(inp), inp + 1)
            else:
                with torch._inductor.config.patch(option):
                    foo_cg = self.cudagraphify_impl(foo, [inp], ())
                    self.assertEqual(foo_cg([inp])[0], inp + 1)

            # The 8 MiB output should be carved out of the primed 40 MiB
            # segment rather than growing the pool with a new large segment.
            # Sub-1MiB allocations still go to separate 2 MiB small-pool
            # segments, so only check large segments.
            large_segments = [
                s
                for s in get_all_cudagraph_segments()
                if s["total_size"] > 2 * (1 << 20)
            ]
            self.assertEqual(len(large_segments), 1)
            self.assertEqual(large_segments[0]["total_size"], 40 * (1 << 20))

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        @torch._inductor.config.patch(
            "triton.cudagraph_managed_input_rerecord_limit", 1
        )
        def test_does_not_demote_static_cudagraph_pool_input(self, device):
            def producer(args):
                x = args[0]
                args.clear()
                return tuple(x + i for i in range(3))

            def consumer(args):
                x = args[0]
                args.clear()
                return [x * 2]

            inp = torch.rand([4], device=device)
            producer_cg = self.cudagraphify_impl(producer, [inp], ())
            consumer_cg = self.cudagraphify_impl(consumer, [inp], (0,))

            def run_pair(idx):
                torch.compiler.cudagraph_mark_step_begin()
                producer_outputs = producer_cg([inp])
                result = consumer_cg([producer_outputs[idx]])[0]
                self.assertEqual(result, producer_outputs[idx] * 2)
                del result, producer_outputs

            for idx in range(3):
                run_pair(idx)

            root = next(self.get_roots())
            children = next(iter(root.children.values()))
            self.assertEqual(len(children), 3)
            for child in children:
                self.assertEqual(child.input_copy_idxs, [])
                self.assertEqual(child.non_static_input_idx, [])
                self.assertTrue(0 in child.static_input_idxs)

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        @torch._inductor.config.patch(
            "triton.cudagraph_managed_input_rerecord_limit", 1
        )
        def test_does_not_demote_input_aliasing_mutated_managed_input(self, device):
            def producer(args):
                x = args[0]
                args.clear()
                return tuple(x + i for i in range(3))

            def consumer(args):
                x, y = args
                args.clear()
                y.add_(1)
                return [x + y]

            inp = torch.rand([4], device=device)
            producer_cg = self.cudagraphify_impl(producer, [inp], ())
            consumer_cg = self.cudagraphify_impl(
                consumer,
                [inp, inp],
                (),
                mutated_input_idxs=(1,),
            )

            def run_pair(idx):
                torch.compiler.cudagraph_mark_step_begin()
                producer_outputs = producer_cg([inp])
                x = producer_outputs[idx]
                y = producer_outputs[-1]
                x_expected = x.detach().clone()
                y_expected = y.detach().clone() + 1
                if x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr():
                    x_expected = y_expected
                expected = x_expected + y_expected
                result = consumer_cg([x, y])[0]
                self.assertEqual(result, expected)
                self.assertEqual(y, y_expected)
                del result, producer_outputs

            run_pair(0)
            run_pair(1)

            root = next(self.get_roots())
            children = next(iter(root.children.values()))
            self.assertEqual(len(children), 2)
            self.assertEqual(children[-1].cudagraph_managed_idxs, [0, 1])
            self.assertEqual(children[-1].input_copy_idxs, [])
            self.assertEqual(children[-1].non_static_input_idx, [])

            run_pair(-1)

        @parametrize("action", ("copy", "skip"))
        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        @torch._inductor.config.patch(
            "triton.cudagraph_managed_input_rerecord_limit", 1
        )
        def test_does_not_demote_or_skip_aliased_cudagraph_managed_input(
            self, device, action
        ):
            with torch._inductor.config.patch(
                "triton.cudagraph_managed_input_rerecord_action", action
            ):

                def producer(args):
                    x = args[0]
                    args.clear()
                    return tuple(x + i for i in range(3))

                def consumer(args):
                    x = args[0]
                    args.clear()
                    return [x]

                inp = torch.rand([4], device=device)
                producer_cg = self.cudagraphify_impl(producer, [inp], ())
                consumer_cg = self.cudagraphify_impl(consumer, [inp], ())

                def run_pair(idx):
                    torch.compiler.cudagraph_mark_step_begin()
                    producer_outputs = producer_cg([inp])
                    result = consumer_cg([producer_outputs[idx]])[0]
                    self.assertEqual(result, producer_outputs[idx])
                    del result, producer_outputs

                for idx in range(3):
                    run_pair(idx)

                root = next(self.get_roots())
                children = next(iter(root.children.values()))
                self.assertEqual(len(children), 3)
                for child in children:
                    self.assertEqual(child.cudagraph_managed_idxs, [0])
                    self.assertEqual(child.input_copy_idxs, [])
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_rerecording_logs_reason(self, device):
            import logging

            from torch.testing._internal.logging_utils import log_settings

            def foo(args):
                x = args[0]
                args.clear()
                return x + 1, x + 2

            inp = torch.rand([4], device=device)
            inp_list = [inp]
            # Create placeholder info for the input
            foo_placeholders = (PlaceholderInfo("arg0", None, [], None),)
            foo_cg = self.cudagraphify_impl(
                foo, inp_list, (), placeholders=foo_placeholders
            )
            x1, x2 = foo_cg(inp_list)

            def foo2(args):
                x = args[0]
                args.clear()
                return [x * x * x]

            inp_list = [x1]
            foo2_placeholders = (PlaceholderInfo("arg0", None, [], None),)
            foo2_cg = self.cudagraphify_impl(
                foo2, inp_list, (), placeholders=foo2_placeholders
            )
            foo2_cg(inp_list)

            del x1, x2

            x1, x2 = foo_cg([inp])

            # With cudagraphs logging enabled, we should see the re-recording debug log
            with log_settings("cudagraphs"):
                with self.assertLogs(
                    logger="torch._inductor.cudagraph_trees", level=logging.DEBUG
                ) as log:
                    foo2_cg([torch.zeros_like(x1)])

            self.assertTrue(
                any("Re-recording" in record.getMessage() for record in log.records)
            )

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_checkpoint_shared_output_storage_deallocation(self, device):
            def foo(args):
                x = args[0]
                args.clear()
                x_tmp = x + 1
                return x[0], x[1]

            inp = torch.rand([2, 2], device=device)
            inp_list = [inp]
            foo_cg = self.cudagraphify_impl(foo, inp_list, ())
            foo_cg(inp_list)
            foo_cg([inp])

            x1, x2 = foo_cg([inp])
            inp = [x1]

            def foo2(args):
                x = args[0]
                args.clear()
                y = x * x
                return y[0], y[1]

            foo2_cg = self.cudagraphify_impl(foo2, inp, ())
            foo2_cg(inp)

            self.assertEqual(self.num_checkpoints(), 1)
            self.assertEqual(
                x1.untyped_storage().data_ptr(), x2.untyped_storage().data_ptr()
            )
            self.assertEqual(all_live_block_count(), 1)
            del x1
            self.assertEqual(all_live_block_count(), 1)
            del x2
            self.assertEqual(all_live_block_count(), 0)

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_cleanup(self, device):
            def test_closure():
                @torch.compile
                def foo(x):
                    return x + 1 + 2, x * 10

                foo(torch.rand([4], device=device))
                return foo(torch.rand([4], device=device))

            out1, out2 = test_closure()
            torch._dynamo.reset()

            # TODO - deallocate on tensor deallocation
            # self.assertTrue(self.get_manager() is not None)
            # del out1
            # self.assertTrue(self.get_manager() is not None)
            # del out2
            self.assertTrue(self.get_manager() is None)

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_forward_backward(self, device):
            @torch.compile
            def foo(x):
                y = x * 2
                return torch.sin(y) * torch.nn.functional.dropout(x, p=0.4)

            inp = torch.rand([4, 4], requires_grad=True, device=device)
            out = foo(inp)
            out.sum().backward()

            self.assertEqual(self.get_root_children(), [1])

            # the three saved tensors should die in the backward
            # we kept alive the output
            self.assertEqual(self.curr_node().expected_dead_indices_before_graph, [])
            if torch._inductor.config.graph_partition:
                self.assertEqual(
                    self.curr_node().expected_dead_indices_after_graph,
                    [(0, 0), (0, 2)],
                )
            else:
                self.assertEqual(
                    self.curr_node().expected_dead_indices_after_graph,
                    [(0, 1), (0, 2)],
                )
            self.assertFalse(self.get_manager().new_graph_id().id == 0)

        def test_separate_recordings(self, device):
            def foo_unopt(x, y):
                return (x + 1) @ y

            foo = torch.compile(foo_unopt)

            foo_unopt(
                torch.ones([20, 20], device=device), torch.ones([20, 20], device=device)
            )

            inps = [
                torch.ones([20, 20], device=device, requires_grad=False)
                for _ in range(2)
            ]

            out = foo(*inps)
            torch.get_device_module(device).synchronize()
            foo(*inps)
            torch.get_device_module(device).synchronize()
            foo(*inps)
            torch.get_device_module(device).synchronize()

            foo_unopt(
                torch.ones([20, 20], device=device), torch.ones([20, 20], device=device)
            )

            inps2 = [
                torch.rand([40, 40], device=device, requires_grad=False)
                for _ in range(2)
            ]

            foo(*inps2)
            foo(*inps2)
            foo(*inps2)

            # two separate roots
            self.assertEqual(self.get_root_children(), [0, 0])

        def test_alias_of_parameter(self, device):
            class AliasMod(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.param = torch.nn.Parameter(torch.rand([20, 20], device=device))

                def forward(self, x):
                    return self.param[0], self.param, self.param + x

            @torch.compile(mode="reduce-overhead")
            def foo(mod, inp):
                return mod(inp)

            inp = torch.rand([20, 20], device=device)
            mod = AliasMod()

            storage_ref = torch.multiprocessing.reductions.StorageWeakRef(
                mod.param.untyped_storage()
            )

            for _ in range(3):
                outs = foo(mod, inp)

            self.assertEqual(mod(inp), outs)

            self.assertFalse(storage_ref.expired())

            node = self.get_manager().current_node
            self.assertEqual(len(list(node.path_live_weakrefs())), 1)

        @requires_multigpu()
        def test_manager_per_device(self):
            def test():
                def foo(args):
                    x = args[0]
                    args.clear()
                    return (x + 3,)

                device = torch.device(self.device_type, self.device_idx)
                inp = torch.rand([20, 20], device=device)

                inp_list = [inp]
                foo_cg = self.cudagraphify_impl(foo, inp_list, ())
                for _ in range(3):
                    self.assertEqual(foo_cg([inp]), foo([inp]))

                next_idx = (self.device_idx + 1) % torch.accelerator.device_count()
                self.assertTrue(self.get_manager(device_index=next_idx) is None)
                self.assertFalse(self.get_manager(device_index=self.device_idx) is None)

            test()
            self.assertTrue(self.get_manager(device_index=self.device_idx) is None)

        def test_error_on_dealloc_use(self, device):
            @torch.compile()
            def foo(x):
                return x * x * x

            inp = torch.rand([4], device=device)
            out = foo(inp)
            out2 = foo(inp)

            with self.assertRaisesRegex(Exception, "overwritten by a subsequent"):
                out + out

            foo(inp)

            with self.assertRaisesRegex(Exception, "overwritten by a subsequent"):
                out2 + out2

        def test_error_on_dealloc_use2(self, device):
            @torch.compile()
            def foo(x):
                return x * x * x

            inp = torch.rand([4], device=device)
            out = foo(inp).detach()
            out2 = foo(inp).detach()

            with self.assertRaises(Exception) as exc:
                out + out

            FileCheck().check("overwritten").check("x * x * x").check(
                "cudagraph_mark_step_begin"
            ).check("manually clone").check("cudagraph_trees_generation_cloning").check(
                "clone all user-visible tensors that persist"
            ).run(repr(exc.exception))

            foo(inp)

            with self.assertRaises(Exception) as exc:
                out2 + out2

            FileCheck().check("overwritten").check("x * x * x").check(
                "cudagraph_mark_step_begin"
            ).check("manually clone").check("cudagraph_trees_generation_cloning").check(
                "clone all user-visible tensors that persist"
            ).run(repr(exc.exception))

        @torch._inductor.config.patch(
            "triton.cudagraph_trees_generation_cloning", "user_visible"
        )
        @parametrize(
            "variant", ("default", "no_graph_partition", "no_keep_output_stride")
        )
        def test_clone_live_output_on_new_generation(self, device, variant):
            from torch._inductor.graph_tree_backend import get_allocator_interface

            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x * x * x

            patches = {
                "no_graph_partition": {"graph_partition": False},
                "no_keep_output_stride": {"keep_output_stride": False},
            }.get(variant, {})
            with config.patch(patches):
                inputs = [
                    torch.randn(4, device=device, dtype=torch.float32) + i
                    for i in range(4)
                ]
                live_outputs = []
                free_calls = 0
                allocator = get_allocator_interface()
                orig_free = allocator.free_and_remove_deleter

                def spy_free(storage_ptr):
                    nonlocal free_calls
                    self.assertTrue(allocator.has_standard_deleter(storage_ptr))
                    free_calls += 1
                    return orig_free(storage_ptr)

                with unittest.mock.patch.object(
                    allocator, "free_and_remove_deleter", spy_free
                ):
                    out = self.run_next_generation(foo, inputs[0])
                    expected = out.detach().clone()
                    old_data_ptr = out.untyped_storage().data_ptr()
                    self.save_live_outputs(live_outputs, out)

                    record_out = self.run_next_generation(foo, inputs[1])
                    record_expected = record_out.detach().clone()
                    record_old_data_ptr = record_out.untyped_storage().data_ptr()
                    self.save_live_outputs(live_outputs, record_out)
                    self.assertEqual(free_calls, 1)
                    self.assertTrue(allocator.has_standard_deleter(cdata(out)))

                    replay_out = self.replay_next_generation(foo, inputs[2])
                    node = self.curr_node()
                    self.assertEqual(free_calls, 2)
                    self.assertTrue(allocator.has_standard_deleter(cdata(record_out)))
                    self.assertIs(replay_out, node.cached_tensor_outputs[0])
                    self.assertTrue(torch._C._is_cached_tensor(replay_out))
                    replay_old_data_ptr = replay_out.untyped_storage().data_ptr()
                    self.save_live_outputs(live_outputs, replay_out)
                    # Exercise a second replay after cloning live outputs.
                    next_out = self.replay_next_generation(foo, inputs[3])
                    self.save_live_outputs(live_outputs, next_out)
                    self.assertEqual(free_calls, 2)
                    self.assertTrue(allocator.has_standard_deleter(cdata(replay_out)))

            self.assertEqual(out, expected)
            self.assertEqual(out + out, expected + expected)
            self.assertNotEqual(out.untyped_storage().data_ptr(), old_data_ptr)
            self.assertEqual(record_out, record_expected)
            self.assertNotEqual(
                record_out.untyped_storage().data_ptr(), record_old_data_ptr
            )
            self.assertNotEqual(
                replay_out.untyped_storage().data_ptr(), replay_old_data_ptr
            )
            self.assertEqual(replay_out, inputs[2] * inputs[2] * inputs[2])
            self.assertEqual(next_out, inputs[3] * inputs[3] * inputs[3])
            self.assertIsNone(node.cached_tensor_outputs[0])
            self.assertFalse(torch._C._is_cached_tensor(replay_out))
            self.assertIsNot(out, replay_out)

        @torch._inductor.config.patch(
            "triton.cudagraph_trees_generation_cloning", "user_visible"
        )
        def test_clone_live_output_keeps_cache_when_output_dead(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x * x * x

            inputs = [
                torch.randn(4, device=device, dtype=torch.float32) + i for i in range(4)
            ]
            out = self.run_next_generation(foo, inputs[0])
            del out

            self.run_next_generation(foo, inputs[1])
            replay_out = self.replay_next_generation(foo, inputs[2])
            node = self.curr_node()
            self.assertIs(replay_out, node.cached_tensor_outputs[0])
            self.assertTrue(torch._C._is_cached_tensor(replay_out))
            cached_id = id(replay_out)
            cached_data_ptr = replay_out.untyped_storage().data_ptr()
            del replay_out

            next_out = self.replay_next_generation(foo, inputs[3])
            self.assertIs(next_out, node.cached_tensor_outputs[0])
            self.assertEqual(id(next_out), cached_id)
            self.assertEqual(next_out.untyped_storage().data_ptr(), cached_data_ptr)
            self.assertTrue(torch._C._is_cached_tensor(next_out))
            self.assertEqual(next_out, inputs[3] * inputs[3] * inputs[3])

        @torch._inductor.config.patch(
            "triton.cudagraph_trees_generation_cloning", "user_visible"
        )
        def test_clone_live_aliased_output_storage_on_new_generation(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                y = x * x
                return y, y[1:]

            inputs = [
                torch.randn(4, 4, device=device, dtype=torch.float32) + i
                for i in range(4)
            ]
            live_outputs = []
            out, out_view = self.run_next_generation(foo, inputs[0])
            expected = out.detach().clone()
            expected_view = out_view.detach().clone()
            old_data_ptr = out.untyped_storage().data_ptr()
            view_size = out_view.size()
            view_stride = out_view.stride()
            view_storage_offset = out_view.storage_offset()
            self.assertEqual(cdata(out), cdata(out_view))
            self.save_live_outputs(live_outputs, out, out_view)

            record_out, record_view = self.run_next_generation(foo, inputs[1])
            self.save_live_outputs(live_outputs, record_out, record_view)
            replay_out, replay_view = self.replay_next_generation(foo, inputs[2])
            self.save_live_outputs(live_outputs, replay_out, replay_view)
            next_out, next_view = self.replay_next_generation(foo, inputs[3])
            self.save_live_outputs(live_outputs, next_out, next_view)

            self.assertEqual(out, expected)
            self.assertEqual(out_view, expected_view)
            self.assertEqual(cdata(out), cdata(out_view))
            self.assertNotEqual(out.untyped_storage().data_ptr(), old_data_ptr)
            self.assertEqual(out_view.size(), view_size)
            self.assertEqual(out_view.stride(), view_stride)
            self.assertEqual(out_view.storage_offset(), view_storage_offset)
            self.assertEqual(replay_out, inputs[2] * inputs[2])
            self.assertEqual(replay_view, (inputs[2] * inputs[2])[1:])
            self.assertEqual(next_out, inputs[3] * inputs[3])
            self.assertEqual(next_view, (inputs[3] * inputs[3])[1:])

        @torch._inductor.config.patch(
            "triton.cudagraph_trees_generation_cloning", "user_visible"
        )
        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_clone_live_retargets_non_user_visible_output_alias(self, device):
            def foo(args):
                x = args[0]
                args.clear()
                y = x * x
                return y, y[1:]

            inputs = [
                torch.randn(4, 4, device=device, dtype=torch.float32) + i
                for i in range(4)
            ]
            live_outputs = []
            foo_cg = self.cudagraphify_impl(
                foo,
                [inputs[0]],
                (),
                stack_traces=[None, None],
                user_visible_output_idxs=(0,),
            )
            out, out_view = self.run_next_generation(foo_cg, [inputs[0]])
            expected_view = out_view.detach().clone()
            old_data_ptr = out_view.untyped_storage().data_ptr()
            self.save_live_outputs(live_outputs, out, out_view)

            replay_out, replay_view = self.replay_next_generation(foo_cg, [inputs[1]])
            replay_expected_view = replay_view.detach().clone()
            replay_old_data_ptr = replay_view.untyped_storage().data_ptr()
            self.save_live_outputs(live_outputs, replay_out, replay_view)
            next_out, next_view = self.replay_next_generation(foo_cg, [inputs[2]])
            self.save_live_outputs(live_outputs, next_out, next_view)
            steady_out, steady_view = self.replay_next_generation(foo_cg, [inputs[3]])
            self.save_live_outputs(live_outputs, steady_out, steady_view)

            self.assertEqual(cdata(out), cdata(out_view))
            self.assertEqual(out_view, expected_view)
            self.assertNotEqual(out_view.untyped_storage().data_ptr(), old_data_ptr)
            self.assertEqual(cdata(replay_out), cdata(replay_view))
            self.assertEqual(replay_view, replay_expected_view)
            self.assertNotEqual(
                replay_view.untyped_storage().data_ptr(), replay_old_data_ptr
            )
            self.assertEqual(cdata(next_out), cdata(next_view))
            self.assertEqual(cdata(steady_out), cdata(steady_view))

        @torch._inductor.config.patch(
            "triton.cudagraph_trees_generation_cloning", "user_visible"
        )
        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_clone_live_prior_graph_output_alias(self, device):
            def foo(args):
                x = args[0]
                args.clear()
                return (x * x,)

            def foo2(args):
                x = args[0]
                args.clear()
                return (x[1:],)

            inputs = [
                torch.randn(4, 4, device=device, dtype=torch.float32) + i
                for i in range(4)
            ]
            live_outputs = []
            foo_cg = self.cudagraphify_impl(foo, [inputs[0]], (), stack_traces=[None])
            foo2_cg = self.cudagraphify_impl(
                foo2,
                [inputs[0]],
                (),
                stack_traces=[None],
                user_visible_output_idxs=(0,),
            )

            def run_pair(x):
                torch.compiler.cudagraph_mark_step_begin()
                base = foo_cg([x])[0]
                view = foo2_cg([base])[0]
                return base, view

            out, out_view = run_pair(inputs[0])
            self.assertIsInstance(
                self.curr_node().output_storage_alias[0], AliasesPriorGraphOutput
            )

            expected = out.detach().clone()
            expected_view = out_view.detach().clone()
            old_data_ptr = out.untyped_storage().data_ptr()
            self.save_live_outputs(live_outputs, out, out_view)

            record_out, record_view = run_pair(inputs[1])
            self.save_live_outputs(live_outputs, record_out, record_view)
            replay_out, replay_view = run_pair(inputs[2])
            self.save_live_outputs(live_outputs, replay_out, replay_view)
            next_out, next_view = run_pair(inputs[3])
            self.save_live_outputs(live_outputs, next_out, next_view)

            self.assertEqual(out, expected)
            self.assertEqual(out_view, expected_view)
            self.assertEqual(cdata(out), cdata(out_view))
            self.assertNotEqual(out.untyped_storage().data_ptr(), old_data_ptr)
            self.assertEqual(replay_view, replay_out[1:])
            self.assertEqual(next_view, next_out[1:])

        @torch._inductor.config.patch(
            "triton.cudagraph_trees_generation_cloning", "user_visible"
        )
        def test_clone_live_output_storage_with_only_user_view_live(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x * x

            inputs = [
                torch.randn(4, 4, device=device, dtype=torch.float32) + i
                for i in range(4)
            ]
            live_outputs = []
            out = self.run_next_generation(foo, inputs[0])
            out_view = out[1:]
            expected_view = out_view.detach().clone()
            old_data_ptr = out_view.untyped_storage().data_ptr()
            del out
            self.save_live_outputs(live_outputs, out_view)

            record_out = self.run_next_generation(foo, inputs[1])
            self.save_live_outputs(live_outputs, record_out)
            replay_out = self.replay_next_generation(foo, inputs[2])
            self.save_live_outputs(live_outputs, replay_out)
            next_out = self.replay_next_generation(foo, inputs[3])
            self.save_live_outputs(live_outputs, next_out)

            self.assertEqual(out_view, expected_view)
            self.assertNotEqual(out_view.untyped_storage().data_ptr(), old_data_ptr)
            self.assertEqual(replay_out, inputs[2] * inputs[2])
            self.assertEqual(next_out, inputs[3] * inputs[3])

        def test_clone_live_output_used_as_next_generation_input(self, device):
            @torch.compile(mode="reduce-overhead")
            def step(x, bias):
                return x * 0.99 + bias

            @torch.compile(mode="reduce-overhead")
            def producer(x):
                return x * x + 1

            @torch.compile(mode="reduce-overhead")
            def consumer(x):
                return x * 2 - 3

            with config.patch(
                "triton.cudagraph_trees_generation_cloning", "user_visible"
            ):
                live_outputs = []
                inp = torch.randn(4, device=device, dtype=torch.float32)
                biases = [
                    torch.randn(4, device=device, dtype=torch.float32) * 0.01 + i
                    for i in range(5)
                ]
                x = inp
                expected = inp
                old_data_ptr = None
                for i in range(3):
                    x = self.run_next_generation(step, x, biases[i])
                    expected = expected * 0.99 + biases[i]
                    old_data_ptr = x.untyped_storage().data_ptr()
                    self.save_live_outputs(live_outputs, x)

                out = self.replay_next_generation(step, x, biases[3])
                expected_out = expected * 0.99 + biases[3]
                out_data_ptr = out.untyped_storage().data_ptr()
                self.save_live_outputs(live_outputs, out)
                next_out = self.replay_next_generation(step, out, biases[4])
                self.save_live_outputs(live_outputs, next_out)

                self.assertEqual(x, expected)
                self.assertNotEqual(x.untyped_storage().data_ptr(), old_data_ptr)
                self.assertEqual(out, expected_out)
                self.assertNotEqual(out.untyped_storage().data_ptr(), out_data_ptr)
                self.assertEqual(next_out, expected_out * 0.99 + biases[4])

                producer_inputs = [
                    torch.randn(8, device=device, dtype=torch.float32) + i
                    for i in range(5)
                ]
                for i in range(3):
                    torch.compiler.cudagraph_mark_step_begin()
                    producer_out = producer(producer_inputs[i])
                    producer_out_data_ptr = producer_out.untyped_storage().data_ptr()
                    consumer_out = consumer(producer_out)
                    self.assertEqual(
                        producer_out.untyped_storage().data_ptr(),
                        producer_out_data_ptr,
                    )
                    self.save_live_outputs(live_outputs, producer_out, consumer_out)

                torch.compiler.cudagraph_mark_step_begin()
                producer_out = producer(producer_inputs[3])
                producer_out_data_ptr = producer_out.untyped_storage().data_ptr()
                self.save_live_outputs(live_outputs, producer_out)

                torch.compiler.cudagraph_mark_step_begin()
                consumer_out = consumer(producer_out)
                self.save_live_outputs(live_outputs, consumer_out)
                self.assertNotEqual(
                    producer_out.untyped_storage().data_ptr(), producer_out_data_ptr
                )

                torch.compiler.cudagraph_mark_step_begin()
                self.save_live_outputs(live_outputs, producer(producer_inputs[4]))

        @torch._inductor.config.patch(
            "triton.cudagraph_trees_generation_cloning", "user_visible"
        )
        @parametrize("graph_partition", (True, False))
        def test_clone_live_output_saved_for_backward_on_mark_step(
            self, device, graph_partition
        ):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return torch.sigmoid(x)

            with config.patch("graph_partition", graph_partition):
                live_outputs = []
                inp = torch.randn(
                    4, device=device, dtype=torch.float32
                ).requires_grad_()
                out = self.run_next_generation(foo, inp)
                expected = out.detach().clone()
                expected_grad = expected * (1 - expected)
                old_data_ptr = out.untyped_storage().data_ptr()
                self.save_live_outputs(live_outputs, out)

                inp2 = (
                    torch.randn(4, device=device, dtype=torch.float32) + 1
                ).requires_grad_()
                out2 = self.run_next_generation(foo, inp2)
                self.save_live_outputs(live_outputs, out2)
                inp3 = (
                    torch.randn(4, device=device, dtype=torch.float32) + 2
                ).requires_grad_()
                out3 = self.replay_next_generation(foo, inp3)
                self.save_live_outputs(live_outputs, out3)
                inp4 = (
                    torch.randn(4, device=device, dtype=torch.float32) + 3
                ).requires_grad_()
                out4 = self.replay_next_generation(foo, inp4)
                self.save_live_outputs(live_outputs, out4)

            self.assertEqual(out, expected)
            self.assertNotEqual(out.untyped_storage().data_ptr(), old_data_ptr)
            out.sum().backward()
            self.assertEqual(inp.grad, expected_grad)

        @torch._inductor.config.patch(
            "triton.cudagraph_trees_generation_cloning", "user_visible"
        )
        def test_clone_live_output_saved_for_backward_with_only_user_view_live(
            self, device
        ):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return torch.sigmoid(x)

            live_outputs = []
            inp = torch.randn(4, device=device, dtype=torch.float32).requires_grad_()
            out = self.run_next_generation(foo, inp)
            out_view = out[1:]
            expected_view = out_view.detach().clone()
            old_data_ptr = out_view.untyped_storage().data_ptr()
            del out
            self.save_live_outputs(live_outputs, out_view)

            inp2 = (
                torch.randn(4, device=device, dtype=torch.float32) + 1
            ).requires_grad_()
            out2 = self.run_next_generation(foo, inp2)
            self.save_live_outputs(live_outputs, out2)
            inp3 = (
                torch.randn(4, device=device, dtype=torch.float32) + 2
            ).requires_grad_()
            out3 = self.replay_next_generation(foo, inp3)
            self.save_live_outputs(live_outputs, out3)
            inp4 = (
                torch.randn(4, device=device, dtype=torch.float32) + 3
            ).requires_grad_()
            out4 = self.replay_next_generation(foo, inp4)
            self.save_live_outputs(live_outputs, out4)

            self.assertEqual(out_view, expected_view)
            self.assertNotEqual(out_view.untyped_storage().data_ptr(), old_data_ptr)

        @torch._inductor.config.patch(
            "triton.cudagraph_trees_generation_cloning", "user_visible"
        )
        def test_clone_live_view_output_saved_for_backward_on_mark_step(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return torch.sigmoid(x)[1:]

            live_outputs = []
            inp = torch.randn(4, device=device, dtype=torch.float32).requires_grad_()
            out = self.run_next_generation(foo, inp)
            expected = out.detach().clone()
            old_data_ptr = out.untyped_storage().data_ptr()
            self.save_live_outputs(live_outputs, out)

            inp2 = (
                torch.randn(4, device=device, dtype=torch.float32) + 1
            ).requires_grad_()
            out2 = self.run_next_generation(foo, inp2)
            self.save_live_outputs(live_outputs, out2)
            inp3 = (
                torch.randn(4, device=device, dtype=torch.float32) + 2
            ).requires_grad_()
            out3 = self.replay_next_generation(foo, inp3)
            self.save_live_outputs(live_outputs, out3)
            inp4 = (
                torch.randn(4, device=device, dtype=torch.float32) + 3
            ).requires_grad_()
            out4 = self.replay_next_generation(foo, inp4)
            self.save_live_outputs(live_outputs, out4)

            self.assertEqual(out, expected)
            self.assertNotEqual(out.untyped_storage().data_ptr(), old_data_ptr)

        @parametrize("generation_cloning", (None, "user_visible"))
        def test_grad_accumulation_dealloc_error_message(
            self, device, generation_cloning
        ):
            model = torch.nn.Linear(10, 1, device=device)
            compiled_model = torch.compile(
                model, fullgraph=True, mode="reduce-overhead"
            )

            def run_iter():
                torch.compiler.cudagraph_mark_step_begin()
                x = torch.randn(
                    (10,), dtype=torch.float32, requires_grad=True, device=device
                )
                loss = compiled_model(x).clone().sum().clone()
                loss.backward()

            with config.patch(
                {
                    "triton.cudagraph_trees_generation_cloning": generation_cloning,
                }
            ):
                run_iter()

                with self.assertRaises(RuntimeError) as exc:
                    run_iter()

            FileCheck().check("gradient tensor output of CUDAGraphs").check(
                "gradient accumulation"
            ).check(".grad tensor").run(str(exc.exception))

        def test_output_node_has_stack_traces_inference(self, device):
            """Test that output_stack_traces on the output node provides
            stack traces even when a post-grad pass strips them from arg nodes
            in inference mode."""

            def strip_stack_traces(graph):
                for node in graph.nodes:
                    if node.op not in ("placeholder", "output"):
                        node.meta.pop("stack_trace", None)

            with config.patch(post_grad_custom_post_pass=strip_stack_traces):

                @torch.compile(mode="reduce-overhead")
                def foo(x):
                    return x * x * x

                inp = torch.rand([4], device=device)
                out = foo(inp).detach()
                out2 = foo(inp).detach()

                with self.assertRaises(Exception) as exc:
                    out + out

                self.assertIn("x * x * x", repr(exc.exception))

        def test_output_node_has_stack_traces_training(self, device):
            """Test that output_stack_traces on the output node provides
            stack traces even when a post-grad pass strips them from arg nodes
            in training mode (fwd/bwd graph split via partitioner)."""

            def strip_stack_traces(graph):
                for node in graph.nodes:
                    if node.op not in ("placeholder", "output"):
                        node.meta.pop("stack_trace", None)

            with config.patch(post_grad_custom_post_pass=strip_stack_traces):

                @torch.compile(mode="reduce-overhead")
                def foo(x):
                    return x * x * x

                inp = torch.rand([4], device=device, requires_grad=True)
                # Complete fwd+bwd to compile both graphs
                torch.compiler.cudagraph_mark_step_begin()
                foo(inp).sum().backward()

                # Now trigger the dealloc error
                torch.compiler.cudagraph_mark_step_begin()
                out = foo(inp).detach()
                torch.compiler.cudagraph_mark_step_begin()
                out2 = foo(inp).detach()

                with self.assertRaises(Exception) as exc:
                    out + out

                self.assertIn("x * x * x", repr(exc.exception))

        @unittest.skipIf(not torch.backends.cudnn.is_available(), "requires cudnn")
        def test_conv_benchmark(self, device):
            with torch.backends.cudnn.flags(
                enabled=True, benchmark=True, deterministic=False
            ):
                m = torch.nn.Conv2d(5, 6, [3, 3]).to(device)
                inp = torch.randn([2, 5, 16, 16]).to(device)

                @torch.compile()
                def foo(m, inp):
                    return m(inp)

                foo(m, inp)

        def test_single_stream_use(self, device):
            @torch.compile()
            def foo(x):
                return (x * x * x).relu()

            inp = torch.rand([4], device=device, requires_grad=True)
            streams = set()
            streams_init = {seg["stream"] for seg in get_all_cudagraph_segments()}
            for _ in range(4):
                foo(inp).sum().backward()
                inp.grad = None

            streams = {
                seg["stream"] for seg in get_all_cudagraph_segments()
            } - streams_init
            self.assertEqual(len(streams), 1)
            self.assertFalse(self.get_manager().new_graph_id().id == 0)

        @torch._dynamo.config.patch("assume_static_by_default", False)
        def test_dynamic_backward(self, device):
            def foo(x):
                x = torch.cat([x, x])
                return torch.addmm(x, x, x).relu(), x.size(0)

            opt_foo = torch.compile(mode="reduce-overhead")(foo)

            def run_test(foo, inp):
                r, s = foo(inp)
                r.sum().backward()
                g = inp.grad.clone()
                inp.grad = None
                r = r.clone()
                return r, s, g

            def run_big_test(inp):
                r0, s0, g0 = run_test(foo, inp)
                r1, s1, g1 = run_test(opt_foo, inp)
                r2, s2, g2 = run_test(opt_foo, inp)
                self.assertEqual(r0, r1)
                self.assertEqual(r0, r2)
                self.assertEqual(s0, s1)
                self.assertEqual(s0, s2)
                self.assertEqual(g0, g1)
                self.assertEqual(g0, g2)

            inp = torch.randn(2, 4, device=device, requires_grad=True)
            run_big_test(inp)

            inp = torch.randn(3, 6, device=device, requires_grad=True)
            run_big_test(inp)

        def test_dynamic_warmup(self, device):
            COUNTER = 0

            def f(inps):
                i, x = inps
                inps.clear()
                nonlocal COUNTER
                COUNTER += 1
                return x * 2

            x = torch.randn(2, device=device)
            inp_list = [2, x]
            foo_cg = self.cudagraphify_impl(f, inp_list, ())
            foo_cg(inp_list)  # warmup
            foo_cg([2, x])  # record
            foo_cg([2, x])  # replay
            self.assertEqual(COUNTER, 2)

            # Switching the size will require a warmup again
            x = torch.randn(3, device=device)
            inp_list = [3, x]
            foo_cg(inp_list)  # warmup
            foo_cg([3, x])  # record
            foo_cg([3, x])  # replay
            self.assertEqual(COUNTER, 4)

        def test_mark_warmup_incomplete(self, device):
            mark_warmup_incomplete = torch.compiler.cudagraph_mark_warmup_incomplete
            mark_warmup_incomplete()
            self.assertIsNone(self.get_manager())

            def stable(inps):
                x = inps[0]
                inps.clear()
                return (x + 1,)

            x = torch.randn(2, device=device)
            stable_cg = self.cudagraphify_impl(stable, [x], ())
            stable_out = stable_cg([x])
            manager = self.get_manager()
            stable_functions = manager.warmed_up_functions.copy()
            self.assertEqual(len(stable_functions), 1)
            del stable_out

            calls = 0

            def f(inps):
                nonlocal calls
                calls += 1
                x = inps[0]
                inps.clear()
                if calls < 3 or calls == 4:
                    mark_warmup_incomplete()
                return (x + 1,)

            foo_cg = self.cudagraphify_impl(f, [x], ())

            for _ in range(2):
                out = foo_cg([x])
                self.assertEqual(manager.warmed_up_functions, stable_functions)
                del out

            out = foo_cg([x])
            warmed_functions = manager.warmed_up_functions.copy()
            self.assertEqual(len(warmed_functions), 2)
            mark_warmup_incomplete()
            self.assertEqual(manager.warmed_up_functions, warmed_functions)
            del out

            out = foo_cg([x])
            self.assertEqual(manager.path_state, ExecutionState.RECORDING)
            self.assertEqual(manager.warmed_up_functions, warmed_functions)
            del out

            out = foo_cg([x])
            self.assertEqual(manager.path_state, ExecutionState.EXECUTION)
            self.assertEqual(calls, 4)
            mark_warmup_incomplete()
            self.assertEqual(manager.warmed_up_functions, warmed_functions)
            del out

        def test_forward_generation(self, device):
            def foo(x):
                return x * x * x

            def foo2(x):
                return x * 12

            foo_opt = torch.compile(foo)
            foo2_opt = torch.compile(foo2)
            ones = torch.ones([4, 4], device=device, requires_grad=True)

            out = foo_opt(ones)
            out2 = foo2_opt(out)

            self.assertEqual(all_live_block_count(), 2)

            self.assertTrue(self.get_manager().running_forwards_with_pending_backwards)

            out2.sum().backward()
            self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)

            ones.grad = None
            del out
            del out2

            foo2_opt(foo_opt(ones)).sum().backward()

            out = foo_opt(ones.detach())
            self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)
            self.assertFalse(self.get_manager().new_graph_id().id == 0)

        def test_warn_on_pending_backward(self, device):
            @torch.compile
            def foo(x):
                return x * x * x

            out = foo(torch.rand([4, 4], device=device, requires_grad=True))
            out = foo(torch.rand([4, 4], device=device, requires_grad=True))

            warnings.resetwarnings()
            with warnings.catch_warnings(record=True) as w:
                out = foo(torch.rand([4, 4], device=device, requires_grad=True))

            # Match substring only; scan all warnings in case another warning fires first.
            msgs = [str(x.message) for x in w]
            self.assertTrue(
                any("require backward" in m for m in msgs),
                lambda msg: f"{msg}\nexpected CUDAGraph pending-backward warning; got: {msgs}",
            )
            self.assertTrue(self.get_manager().new_graph_id().id == 0)

        def test_mark_step(self, device):
            @torch.compile
            def foo(x):
                return x * x * x

            torch.compiler.cudagraph_mark_step_begin()
            out = foo(torch.rand([4, 4], device=device, requires_grad=True))

            torch.compiler.cudagraph_mark_step_begin()
            out = foo(torch.rand([4, 4], device=device, requires_grad=True))
            self.assertFalse(self.get_manager().new_graph_id().id == 0)

        @torch._dynamo.config.patch("capture_scalar_outputs", True)
        def test_incompatible_cudagraph_ops_item(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x.item()

            # NB: This doesn't work with float, because float unbacked codegen
            # is currently broken.  But testing the float case here is also
            # awkward, because we plan to Tensor-ify the float compute, and as
            # a result we'd actually expect this to work with cuda graphs!
            scheduler_log_stream, scheduler_ctx = logs_to_string(
                "torch._inductor.scheduler", "cudagraphs"
            )
            utils_log_stream, utils_ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with scheduler_ctx(), utils_ctx():
                self.assertEqual(foo(torch.tensor(3, device=device)), 3)
                self.assertEqual(foo(torch.tensor(6, device=device)), 6)

            if config.graph_partition:
                FileCheck().check(
                    "reason=cpu ops, ir=DynamicScalar",
                ).run(scheduler_log_stream.getvalue())
            else:
                FileCheck().check(
                    "skipping cudagraphs due to disabling cudagraphs due to incompatible op"
                ).run(utils_log_stream.getvalue())

        @torch._dynamo.config.patch("compiled_autograd", True)
        def test_compiled_autograd_static_input_params(self, device):
            @torch.compile(mode="reduce-overhead")
            def bwd(loss):
                loss.backward()

            model = torch.nn.Linear(10, 10, bias=False, device=device)
            x = torch.randn(10, 10, device=device)
            for _ in range(5):
                out = model(x)
                bwd(out.sum())
                model.weight.grad = None

            # i=0, 0 copies (warmup)
            # i=1, 2 copies (record, 1/3 inputs marked as static)
            # i>1, 0 copies (run)
            self.assertEqual(
                counters["inductor"]["cudagraph_recorded_non_static_inputs"], 2
            )

        @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
        def test_incompatible_cudagraph_ops_nonzero(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x.nonzero()

            scheduler_log_stream, scheduler_ctx = logs_to_string(
                "torch._inductor.scheduler", "cudagraphs"
            )
            utils_log_stream, utils_ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with scheduler_ctx(), utils_ctx():
                self.assertEqual(
                    foo(torch.tensor([1, 0, 2], device=device)),
                    torch.tensor([[0], [2]]),
                )
                self.assertEqual(
                    foo(torch.tensor([1, 0, 0], device=device)), torch.tensor([[0]])
                )

            if config.graph_partition:
                FileCheck().check("reason=unbacked binding ops").check("foo").run(
                    scheduler_log_stream.getvalue()
                )
            else:
                FileCheck().check(
                    "skipping cudagraphs due to disabling cudagraphs due to incompatible op"
                ).run(utils_log_stream.getvalue())

        @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
        def test_incompatible_cudagraph_ops_nonzero_graph_breaks(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                y = x.nonzero()  # skip
                torch._dynamo.graph_break()
                return y.nonzero()  # skip 2 times (due to recompile)

            foo(torch.tensor([1, 0, 2], device=device))
            foo(torch.tensor([1, 0, 0], device=device))

            if config.graph_partition:
                self.assertEqual(counters["inductor"]["cudagraph_partitions"], 0)
            else:
                # Without graph partitioning, cudagraphs are skipped entirely
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 3)

        @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
        def test_incompatible_cudagraph_ops_nonzero_backend(self, device):
            @torch.compile(backend="cudagraphs")
            def foo(x):
                return x.nonzero()

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                self.assertEqual(
                    foo(torch.tensor([1, 0, 2], device=device)),
                    torch.tensor([[0], [2]]),
                )
                self.assertEqual(
                    foo(torch.tensor([1, 0, 0], device=device)), torch.tensor([[0]])
                )

            FileCheck().check(
                "skipping cudagraphs due to incompatible op (nonzero)"
            ).run(log_stream.getvalue())
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

        @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
        @torch._inductor.config.patch({"cpp_wrapper": True, "graph_partition": True})
        def test_skip_cpp_wrapper(self, device):
            def foo(x):
                return x + 1

            foo_c = torch.compile(mode="reduce-overhead")(foo)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                t = torch.rand([32], device=device)
                self.assertEqual(foo(t), foo_c(t))

            FileCheck().check(
                "skipping cudagraphs due to cpp-wrapper does not support graph partition yet"
            ).run(log_stream.getvalue())
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

        @parametrize("cudagraphs", [False, True])
        @parametrize("wrapper", ["cpp_wrapper", "fx_wrapper"])
        @torch._inductor.config.patch("graph_partition", True)
        def test_wrapper_refuses_override_cudagraphs(self, device, cudagraphs, wrapper):
            # An annotation must not undo the wrapper's refusal. Ignoring it is
            # a warning, but only a refused triton.cudagraphs=True counts as a skip.
            @torch._dynamo.override_cudagraphs(fwd=True)
            def foo(x):
                return x.sin() + 1

            foo_c = torch.compile(foo)
            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with (
                config.patch({"triton.cudagraphs": cudagraphs, wrapper: True}),
                ctx(),
                self.assertLogs("torch._inductor.compile_fx", "WARNING") as warned,
            ):
                for _ in range(3):
                    t = torch.rand([32], device=device)
                    self.assertEqual(foo(t), foo_c(t))

            skip_reason = (
                f"{wrapper.replace('_', '-')} does not support graph partition yet"
            )
            self.assertIsNone(self.get_manager())
            self.assertEqual(counters["inductor"]["cudagraph_skips"], int(cudagraphs))
            FileCheck().check(
                f"ignoring override_cudagraphs annotation: {skip_reason}"
            ).run("\n".join(warned.output))
            if cudagraphs:
                FileCheck().check(f"skipping cudagraphs due to {skip_reason}").run(
                    log_stream.getvalue()
                )

        @torch._inductor.config.patch(
            {"graph_partition": True, "triton.cudagraphs": True}
        )
        def test_annotation_disable_skips_cudagraph_partitions(self, device):
            # override_cudagraphs(fwd=False) turns capture off for this compile
            # only, so its lowering must not split the graph for CUDA Graphs.
            @torch._dynamo.override_cudagraphs(fwd=False)
            def foo(x):
                return x.sin() + 1

            x = torch.rand([32], device=device)
            out, (code,) = run_and_get_code(torch.compile(foo), x)
            self.assertEqual(out, foo(x))
            self.assertNotIn("def partition_0", code)
            self.assertIsNone(self.get_manager())

        def test_storage_access_error(self, device):
            x = torch.rand([4], device=device)
            torch._C._set_storage_access_error_msg(x, "custom error msg")

            with self.assertRaisesRegex(Exception, "custom error msg"):
                device = x.untyped_storage()

        def test_clear_storage_data_ptr_access_error(self, device):
            x = torch.rand([4], device=device)
            storage = x.untyped_storage()
            storage_ptr = storage.data_ptr()
            storage_impl_ptr = storage._cdata

            storage.resize_(0)

            torch._C._set_storage_data_ptr_access_error_msg(
                storage_impl_ptr, "storage is dead"
            )
            with self.assertRaisesRegex(Exception, "storage is dead"):
                storage.data_ptr()

            torch._C._clear_storage_data_ptr_access_error_msg(storage_impl_ptr)
            storage.resize_(4 * x.element_size())
            # Should not raise
            storage.data_ptr()

        def test_side_stream_memory_allocation(self, device):
            def multi_stream_allocation(args):
                side_stream = torch.get_device_module(device).Stream()
                side_stream.wait_stream(
                    torch.get_device_module(device).current_stream()
                )
                with torch.get_device_module(device).stream(side_stream):
                    side_stream_buffer = torch.ones(
                        *args, device=device, dtype=torch.float32
                    )
                torch.get_device_module(device).current_stream().wait_stream(
                    side_stream
                )

                main_stream_buffer = torch.ones(
                    *args, device=device, dtype=torch.float32
                )

                if isinstance(args, list):
                    args.clear()

                return main_stream_buffer, side_stream_buffer

            graphed_multi_stream_func = tree_cudagraphify_impl(
                multi_stream_allocation,
                inputs=[],
                static_input_idxs=[],
                is_backward=False,
                is_inference=False,
                device_index=self.device_idx,
                stack_traces=["dummy stack trace1", "dummy stack trace2"],
            )

            ref_out = torch.ones((2, 3), device=device, dtype=torch.float32)

            for _ in range(3):
                torch.compiler.cudagraph_mark_step_begin()
                main_stream_buffer, side_stream_buffer = graphed_multi_stream_func(
                    [2, 3]
                )
                self.assertEqual(main_stream_buffer, ref_out)
                self.assertEqual(side_stream_buffer, ref_out)

            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        def _run_iter(self, param, fn):
            fwd_output = fn(torch.ones(2, 2), param)
            fwd_output.sum().backward()
            grad_output = param.grad.detach().clone()
            param.grad = None
            return fwd_output, grad_output

        def _assert_equal_multi_loop(self, param, fn_eager, fn_compiled):
            exp_output, exp_grad = self._run_iter(param, fn_eager)
            for _ in range(5):
                compiled_output, compiled_grad = self._run_iter(param, fn_compiled)
                self.assertEqual(exp_output, compiled_output)
                self.assertEqual(exp_grad, compiled_grad)

        def run_static_input_param_test(self, fn_eager, num_graphs):
            device = self.device_type
            with torch.device(device):
                fn_compiled = torch.compile(fn_eager, mode="reduce-overhead")

                p1 = torch.nn.Parameter(torch.rand([2, 2]))
                self._assert_equal_multi_loop(p1, fn_eager, fn_compiled)

                p2 = torch.nn.Parameter(torch.rand([2, 2]))
                self._assert_equal_multi_loop(p2, fn_eager, fn_compiled)

                # Run p1 again to ensure we reuse the previous recording
                self._assert_equal_multi_loop(p1, fn_eager, fn_compiled)

                self.assertEqual(self.get_manager().new_graph_id().id, num_graphs)

        def _module_test(self, mod, name="weight", param_wrapping=True):
            device = self.device_type
            with torch.device(device):

                def fn(x, mod):
                    return mod(x)

                fn_compiled = torch.compile(fn, mode="reduce-overhead", fullgraph=True)

                def run_test_iter(mod, fn):
                    fwd_output = fn(torch.ones(2, 2), mod)
                    fwd_output.sum().backward()
                    grad_output = mod.weight.grad.detach().clone()
                    mod.zero_grad()
                    return fwd_output, grad_output

                def run_test():
                    exp_output, exp_grad = run_test_iter(mod, fn)
                    for _ in range(5):
                        compiled_output, compiled_grad = run_test_iter(mod, fn_compiled)
                        self.assertEqual(exp_output, compiled_output)
                        self.assertEqual(exp_grad, compiled_grad)

                run_test()
                old_attr = getattr(mod, name)
                modified_attr = torch.rand_like(old_attr)
                if param_wrapping:
                    modified_attr = torch.nn.Parameter(modified_attr)
                setattr(mod, name, modified_attr)
                run_test()
                # Run original version to verify we reuse the other recording
                setattr(mod, name, old_attr)
                run_test()

                # Fwd + bwd graphs for each version of the function => 4 graphs
                self.assertEqual(self.get_manager().new_graph_id().id, 4)

        @torch._dynamo.config.patch("error_on_recompile", True)
        def test_multi_dispatch_single_compile_param_inputs(self):
            # Verify that we can record multiple cudagraphs for a single
            # compiled function with param inputs
            def fn(x, y):
                return x * y

            # Fwd + bwd graphs for each version of the function => 4 graphs
            self.run_static_input_param_test(fn, 4)

        @torch._dynamo.config.patch("error_on_recompile", True)
        def test_multi_dispatch_single_compile_builtin_module(self, device):
            # Verify that we don't recompile when changing the param of a builtin module
            # and that we record another cudagraph
            # Note: Linear is a builtin module so we enable that config setting above
            self._module_test(torch.nn.Linear(2, 3, device=device))

        @torch._dynamo.config.patch("error_on_recompile", True)
        def test_multi_dispatch_single_compile_builtin_module_buffers(self, device):
            # Verify that we don't recompile when changing the buffer of a builtin module
            # and that we record another cudagraph
            self._module_test(
                torch.nn.BatchNorm1d(2, device=device),
                name="running_mean",
                param_wrapping=False,
            )

        @torch._inductor.config.patch("triton.cudagraphs", True)
        @torch._dynamo.config.patch("error_on_recompile", True)
        def test_multi_dispatch_custom_module(self, device):
            # Test that we can correctly dispatch multiple graphs
            # if params of a custom module change
            class TestModule(torch.nn.Module):
                def __init__(self, param) -> None:
                    super().__init__()
                    self.weight = param

                def forward(self, x):
                    return self.weight * x

            self._module_test(
                TestModule(torch.nn.Parameter(torch.rand([2, 2], device=device)))
            )

        @torch._dynamo.config.patch("error_on_recompile", True)
        def test_multi_dispatch_custom_module_buffer(self, device):
            # Test that we can correctly dispatch multiple graphs
            # if buffers of a custom module change
            class TestModule(torch.nn.Module):
                def __init__(self, param, buf) -> None:
                    super().__init__()
                    self.weight = param
                    self.buf = torch.nn.Buffer(buf)

                def forward(self, x):
                    return x * self.weight + self.buf

            self._module_test(
                TestModule(
                    torch.nn.Parameter(torch.rand([2, 2], device=device)),
                    torch.rand([2, 2], device=device),
                ),
                name="buf",
                param_wrapping=False,
            )

        @torch._inductor.config.patch("triton.cudagraphs", True)
        @torch._dynamo.config.patch("error_on_recompile", True)
        def test_multi_dispatch_child_node(self):
            # Test that we can correctly dispatch multiple graphs if a child node
            # in the tree has stable input pointers change
            def fn(x, p):
                # Graph 1
                y = x * x
                torch._dynamo.graph_break()
                # Graph 2
                return y * p

            # We have 5 graphs here
            #            Graph 1
            #       /                \
            # Graph 2 w/ p1     Graph 2 w/ p2
            # and then two backward graphs
            self.run_static_input_param_test(fn, 5)

        @torch._dynamo.config.patch("error_on_recompile", True)
        def test_multi_dispatch_parent_node(self):
            def fn(x, p):
                # Graph 1
                y = x * p
                torch._dynamo.graph_break()
                # Graph 2
                return y + x

            # We have 6 graphs here
            #    Graph 1 w/ p1    Graph 1 w/ p2
            #          |                |
            #     Graph 2 (v1)     Graph 2 (v2)
            # There are two versions of graph 2 because
            # we re-record due to different memory state after running the
            # two versions of Graph 1
            # and then two backward graphs
            self.run_static_input_param_test(fn, 6)

        @torch._dynamo.config.patch("error_on_recompile", True)
        @torch._inductor.config.patch("triton.cudagraph_unexpected_rerecord_limit", 1)
        def test_not_fallback_to_eager_if_have_not_recompiling_too_many_times(self):
            def fn(x, y):
                return x * y

            # We have 4 graphs here
            #             None
            #       /                           \
            # (fwd w/ p1, Graph 0)            (fwd w/p2, Graph2)
            # (bwd w/ p1, Graph 1)            (bwd w/p2, Graph3)
            self.run_static_input_param_test(fn, 4)
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

        @torch._dynamo.config.patch("error_on_recompile", True)
        @torch._inductor.config.patch("triton.cudagraph_unexpected_rerecord_limit", 1)
        def test_param_ptr_churn_does_not_count_toward_rerecord_limit(self, device):
            # Distinct nn parameter pointers across calls trigger
            # StaticInputIdxMismatch each time. Those mismatches re-record but
            # must not count against cudagraph_unexpected_rerecord_limit, since
            # parameter identity churn is expected under inline_inbuilt_nn_modules.
            def fn(x, y):
                return x * y

            with torch.device(device):
                fn_compiled = torch.compile(fn, mode="reduce-overhead")
                # Burn through more distinct params than the limit (1) allows
                # if they were counted.
                for _ in range(5):
                    p = torch.nn.Parameter(torch.rand([2, 2]))
                    self._assert_equal_multi_loop(p, fn, fn_compiled)

            # No fallback to eager triggered by re-record limit.
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            # Counter never bumped for any (node, function).
            for fn_to_count in self.get_manager().num_rerecord.values():
                for count in fn_to_count.values():
                    self.assertEqual(count, 0)

        @torch._dynamo.config.patch("error_on_recompile", True)
        def test_no_rerecord_with_mark_static_address(self, device):
            class Mod(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.linear = nn.Linear(2, 2)

                def forward(self, x):
                    return self.linear(x)

            mod = Mod().to(device)

            def fn_eager(x, marked_static_y):
                return torch.cos(x) + mod(marked_static_y)

            with torch.device(device):
                fn_compiled = torch.compile(fn_eager, mode="reduce-overhead")

                # y is marked static
                y = torch.randn(2, 2)
                torch._dynamo.mark_static_address(y)

                # Chanhing pointer of x should not lead to re-records
                for _ in range(5):
                    x = torch.randn(2, 2, requires_grad=True)
                    res = fn_compiled(x, y)
                    res.sum().backward()
                    x.grad = None
                    mod.linear.weight.grad = None
                    mod.linear.bias.grad = None
                # One forward and one backward
                self.assertEqual(self.get_manager().new_graph_id().id, 2)

        def test_cudagraph_annotation_disable(self, device):
            @torch._dynamo.override_cudagraphs(fwd=False, bwd=False)
            def helper(x):
                return x + 1

            def fn(x):
                return helper(x)

            inp = torch.randn(4, 4, device=device)
            fn_compiled = torch.compile(fn, mode="reduce-overhead")
            result = fn_compiled(inp)

            self.assertEqual(result, inp + 1)
            self.assertIsNone(self.get_manager())

        def test_cudagraph_annotation_disable_fwd_bwd(self, device):
            @torch._dynamo.override_cudagraphs(fwd=False, bwd=False)
            def helper(x):
                return (x * x).sin()

            def fn(x):
                return helper(x)

            inp = torch.randn(4, 4, device=device, requires_grad=True)
            fn_compiled = torch.compile(fn, mode="reduce-overhead")
            out = fn_compiled(inp)
            out.sum().backward()

            self.assertEqual(out, inp.detach().pow(2).sin())
            self.assertIsNone(self.get_manager())

        def test_cudagraph_annotation_disable_bwd_only(self, device):
            @torch._dynamo.override_cudagraphs(bwd=False)
            def helper(x):
                return (x * x).sin()

            def fn(x):
                return helper(x)

            fn_compiled = torch.compile(fn, mode="reduce-overhead")

            # Run forward+backward pair for cudagraph warmup and recording
            for _ in range(3):
                inp = torch.randn(4, 4, device=device, requires_grad=True)
                torch.compiler.cudagraph_mark_step_begin()
                out = fn_compiled(inp)
                out.sum().backward()

            self.assertEqual(out, inp.detach().pow(2).sin())
            # Forward is eligible for cudagraphs (manager created)
            self.assertIsNotNone(self.get_manager())
            # One graph for forward (backward is disabled)
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._functorch.config.patch("enable_autograd_cache", True)
        @torch._inductor.config.patch("fx_graph_cache", True)
        @torch._inductor.config.patch("fx_graph_remote_cache", False)
        @torch._dynamo.config.patch("specialize_float", True)
        def test_cudagraph_annotation_disable_bwd_only_cache_hit(self, device):
            # A cache hit gives the backward a cudagraphs box of its own, as the
            # compile did.
            @torch._dynamo.override_cudagraphs(bwd=False)
            def helper(x):
                return (x * x).sin()

            def fn(x):
                return helper(x)

            AOTAutogradCache.clear()
            for hits in (0, 1):
                torch._dynamo.reset()
                counters.clear()
                fn_compiled = torch.compile(fn, mode="reduce-overhead")
                for _ in range(3):
                    inp = torch.randn(4, 4, device=device, requires_grad=True)
                    torch.compiler.cudagraph_mark_step_begin()
                    out = fn_compiled(inp)
                    out.sum().backward()
                self.assertEqual(out, inp.detach().pow(2).sin())
                self.assertEqual(inp.grad, 2 * inp.detach() * inp.detach().pow(2).cos())
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], hits)
                # The override is reported once, on a hit as on a compile.
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)
                # One graph for forward (backward is disabled)
                self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._functorch.config.patch("enable_autograd_cache", True)
        @torch._inductor.config.patch("fx_graph_cache", True)
        @torch._inductor.config.patch("fx_graph_remote_cache", False)
        @torch._dynamo.config.patch("specialize_float", True)
        @parametrize("overridden_first", (True, False))
        def test_cudagraph_annotation_disable_bwd_only_cache_key(
            self, device, overridden_first
        ):
            # A backward kept out and one that was not are different cache
            # entries: neither compile is served the other's.
            def helper(x):
                return (x * x).sin()

            overridden = torch._dynamo.override_cudagraphs(bwd=False)(helper)

            AOTAutogradCache.clear()
            for override in (overridden_first, not overridden_first):
                torch._dynamo.reset()
                counters.clear()

                def fn(x):
                    return overridden(x) if override else helper(x)

                fn_compiled = torch.compile(fn, mode="reduce-overhead")
                for _ in range(3):
                    inp = torch.randn(4, 4, device=device, requires_grad=True)
                    torch.compiler.cudagraph_mark_step_begin()
                    out = fn_compiled(inp)
                    out.sum().backward()
                self.assertEqual(inp.grad, 2 * inp.detach() * inp.detach().pow(2).cos())
                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
                # The backward is a CUDA graph unless the override keeps it out.
                graphs = 1 if override else 2
                self.assertEqual(self.get_manager().new_graph_id().id, graphs)

        def test_cudagraph_annotation_disable_fwd_only(self, device):
            @torch._dynamo.override_cudagraphs(fwd=False)
            def helper(x):
                return (x * x).sin()

            def fn(x):
                return helper(x)

            inp = torch.randn(4, 4, device=device, requires_grad=True)
            fn_compiled = torch.compile(fn, mode="reduce-overhead")
            out = fn_compiled(inp)
            out.sum().backward()

            self.assertEqual(out, inp.detach().pow(2).sin())
            # fwd override also disables bwd since the BoxedBool is shared
            self.assertIsNone(self.get_manager())

        def test_cudagraph_annotation_graph_break_selective(self, device):
            """Annotated function only disables cudagraphs for graph segments
            that inline it. Other segments after a graph break are unaffected."""

            @torch._dynamo.override_cudagraphs(fwd=False, bwd=False)
            def disabled_fn(x):
                return x + 1

            def model(x):
                # g1: disabled_fn inlined -> cudagraphs OFF
                y = disabled_fn(x)
                torch._dynamo.graph_break()
                # g2: no annotation -> cudagraphs ON
                z = y * 2
                torch._dynamo.graph_break()
                # g3: disabled_fn inlined -> cudagraphs OFF
                w = disabled_fn(z)
                return w

            inp = torch.randn(4, 4, device=device)
            compiled = torch.compile(model, mode="reduce-overhead")
            # Warmup + record
            out = compiled(inp)
            out = compiled(inp)

            expected = (inp + 1) * 2 + 1
            self.assertEqual(out, expected)
            # Only g2 uses cudagraphs (1 graph recorded)
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        def test_cudagraph_annotation_multiple_functions(self, device):
            """Multiple annotated functions each disable their containing graph."""

            @torch._dynamo.override_cudagraphs(fwd=False, bwd=False)
            def no_cg_add(x):
                return x + 1

            @torch._dynamo.override_cudagraphs(fwd=False, bwd=False)
            def no_cg_mul(x):
                return x * 3

            def model(x):
                y = no_cg_add(x)
                torch._dynamo.graph_break()
                z = no_cg_mul(y)
                return z

            inp = torch.randn(4, 4, device=device)
            compiled = torch.compile(model, mode="reduce-overhead")
            out = compiled(inp)
            out = compiled(inp)

            expected = (inp + 1) * 3
            self.assertEqual(out, expected)
            # Both segments disabled, no cudagraphs
            self.assertIsNone(self.get_manager())

        def test_cudagraph_annotation_deeply_nested(self, device):
            """Annotation on an innermost function propagates through
            nested inlining to disable cudagraphs for the whole graph."""

            @torch._dynamo.override_cudagraphs(fwd=False, bwd=False)
            def inner(x):
                return x + 1

            def middle(x):
                return inner(x) * 2

            def outer(x):
                return middle(x).sin()

            def model(x):
                return outer(x)

            inp = torch.randn(4, 4, device=device)
            compiled = torch.compile(model, mode="reduce-overhead")
            out = compiled(inp)

            self.assertEqual(out, ((inp + 1) * 2).sin())
            self.assertIsNone(self.get_manager())

        def test_cudagraph_annotation_context_manager(self, device):
            """Context manager disables cudagraphs for all graphs within block,
            including across graph breaks."""

            def model(x):
                y = x + 1  # g1: outside context, cudagraphs ON
                torch._dynamo.graph_break()
                with torch._dynamo.override_cudagraphs(fwd=False, bwd=False):
                    z = y * 2  # g2: inside context, cudagraphs OFF
                    torch._dynamo.graph_break()
                    w = z - 1  # g3: still inside context, cudagraphs OFF
                torch._dynamo.graph_break()
                return w + 3  # g4: outside context, cudagraphs ON

            inp = torch.randn(4, 4, device=device)
            compiled = torch.compile(model, mode="reduce-overhead")
            out = compiled(inp)
            out = compiled(inp)

            expected = ((inp + 1) * 2 - 1) + 3
            self.assertEqual(out, expected)
            # g1 and g4 use cudagraphs (2 graphs recorded)
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        def test_cudagraph_annotation_module_forward(self, device):
            """Annotation on a module's forward method disables cudagraphs
            when that module is called inside a compiled function."""

            class MyModule(torch.nn.Module):
                @torch._dynamo.override_cudagraphs(fwd=False, bwd=False)
                def forward(self, x):
                    return x + 1

            mod = MyModule().to(device)

            def model(x):
                # g1: mod.forward has annotation -> cudagraphs OFF
                y = mod(x)
                return y * 2

            inp = torch.randn(4, 4, device=device)
            compiled = torch.compile(model, mode="reduce-overhead")
            out = compiled(inp)
            out = compiled(inp)

            self.assertEqual(out, (inp + 1) * 2)
            self.assertIsNone(self.get_manager())

        @torch._inductor.config.patch("triton.cudagraphs", False)
        def test_cudagraph_annotation_enable(self, device):
            """override_cudagraphs(fwd=True, bwd=True) force-enables cudagraphs
            even when config.triton.cudagraphs is False."""

            @torch._dynamo.override_cudagraphs(fwd=True, bwd=True)
            def helper(x):
                return x + 1

            def fn(x):
                return helper(x)

            fn_compiled = torch.compile(fn)

            for _ in range(3):
                inp = torch.randn(4, 4, device=device)
                torch.compiler.cudagraph_mark_step_begin()
                out = fn_compiled(inp)

            self.assertEqual(out, inp + 1)
            self.assertIsNotNone(self.get_manager())
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @parametrize("bwd", (True, False))
        @torch._inductor.config.patch(
            {"triton.cudagraphs": False, "graph_partition": True}
        )
        def test_cudagraph_annotation_enable_with_compile_options(self, device, bwd):
            """override_cudagraphs(fwd=True) still enables cudagraphs, and graph
            partition still splits off the CPU op, when torch.compile is given
            options={"triton.cudagraphs": False}. bwd=False keeps backward out."""

            @torch._dynamo.override_cudagraphs(fwd=True, bwd=bwd)
            def helper(x, y):
                return (x * x).sin(), y * 2

            def fn(x, y):
                return helper(x, y)

            fn_compiled = torch.compile(fn, options={"triton.cudagraphs": False})

            for _ in range(3):
                x = torch.randn(4, 4, device=device, requires_grad=True)
                y = torch.randn(4)
                torch.compiler.cudagraph_mark_step_begin()
                out = fn_compiled(x, y)
                out[0].sum().backward()

            self.assertEqual(out, (x.detach().pow(2).sin(), y * 2))
            # bwd=False only adds the bwd-disable skip
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0 if bwd else 1)
            self.assertIsNotNone(self.get_manager())
            # Forward, plus backward when bwd=True
            self.assertEqual(self.get_manager().new_graph_id().id, 2 if bwd else 1)

        @torch._inductor.config.patch(
            {"triton.cudagraphs": False, "graph_partition": True, "freezing": True}
        )
        def test_cudagraph_annotation_enable_freezing(self, device):
            """override_cudagraphs(fwd=True) enables cudagraphs, and graph
            partition splits off the CPU op, on the freezing inference path."""

            @torch._dynamo.override_cudagraphs(fwd=True)
            def helper(x, w, y):
                return (x @ w).sin(), y * 2

            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.param = torch.nn.Parameter(torch.randn(4, 4, device=device))

                def forward(self, x, y):
                    return helper(x, self.param, y)

            mod = Mod()
            mod_compiled = torch.compile(mod)

            with torch.no_grad():
                for _ in range(3):
                    x = torch.randn(4, 4, device=device)
                    y = torch.randn(4)
                    torch.compiler.cudagraph_mark_step_begin()
                    out = mod_compiled(x, y)

                self.assertEqual(out, ((x @ mod.param).sin(), y * 2))
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            self.assertIsNotNone(self.get_manager())
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("triton.cudagraphs", False)
        def test_cudagraph_annotation_enable_fwd_bwd(self, device):
            """override_cudagraphs(fwd=True, bwd=True) force-enables cudagraphs
            for both forward and backward when config disables them."""

            @torch._dynamo.override_cudagraphs(fwd=True, bwd=True)
            def helper(x):
                return (x * x).sin()

            def fn(x):
                return helper(x)

            fn_compiled = torch.compile(fn)

            for _ in range(3):
                inp = torch.randn(4, 4, device=device, requires_grad=True)
                torch.compiler.cudagraph_mark_step_begin()
                out = fn_compiled(inp)
                out.sum().backward()

            self.assertEqual(out, inp.detach().pow(2).sin())
            self.assertIsNotNone(self.get_manager())
            # One forward and one backward
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @torch._inductor.config.patch("triton.cudagraphs", False)
        def test_cudagraph_annotation_enable_fwd_only(self, device):
            """override_cudagraphs(fwd=True) force-enables cudagraphs for
            forward. Backward is also enabled since the BoxedBool is shared."""

            @torch._dynamo.override_cudagraphs(fwd=True)
            def helper(x):
                return (x * x).sin()

            def fn(x):
                return helper(x)

            fn_compiled = torch.compile(fn)

            for _ in range(3):
                inp = torch.randn(4, 4, device=device, requires_grad=True)
                torch.compiler.cudagraph_mark_step_begin()
                out = fn_compiled(inp)
                out.sum().backward()

            self.assertEqual(out, inp.detach().pow(2).sin())
            self.assertIsNotNone(self.get_manager())
            # fwd override also enables bwd since the BoxedBool is shared
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @torch._inductor.config.patch(
            {"triton.cudagraphs": False, "graph_partition": True, "freezing": True}
        )
        @dynamo_config.patch(capture_dynamic_output_shape_ops=True)
        def test_cudagraph_annotation_enable_freezing_nonzero(self, device):
            """override_cudagraphs(fwd=True) applies to a frozen inference graph
            as to any other: the nonzero is split off into call() and the
            linear's partition is captured."""

            import torch._inductor.compile_fx as compile_fx

            mod = nn.Linear(8, 8).to(device).eval()

            @torch._dynamo.override_cudagraphs(fwd=True)
            def fn(x):
                y = mod(x)
                return y, y.nonzero()

            fn_compiled = torch.compile(fn)
            with (
                torch.no_grad(),
                mock.patch.object(
                    compile_fx,
                    "fw_compiler_freezing",
                    wraps=compile_fx.fw_compiler_freezing,
                ) as freezing_spy,
            ):
                inp = torch.randn(4, 8, device=device)
                out, (code,) = run_and_get_code(fn_compiled, inp)
                self.assertEqual(out, fn(inp))
                for _ in range(2):
                    inp = torch.randn(4, 8, device=device)
                    self.assertEqual(fn_compiled(inp), fn(inp))

            self.assertEqual(freezing_spy.call_count, 1)
            # The linear is the only partition; the nonzero runs in call().
            FileCheck().check("def partition_0(").check_not("def partition_1(").check(
                "class Runner"
            ).check("nonzero").run(code)
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("triton.cudagraphs", False)
        def test_cudagraph_annotation_enable_context_manager(self, device):
            """Context manager force-enables cudagraphs for segments within
            the block when config disables them."""

            def model(x):
                y = x + 1  # g1: no annotation, config off -> no cudagraphs
                torch._dynamo.graph_break()
                with torch._dynamo.override_cudagraphs(fwd=True, bwd=True):
                    z = y * 2  # g2: annotation on -> cudagraphs
                    torch._dynamo.graph_break()
                    w = z - 1  # g3: annotation on -> cudagraphs
                torch._dynamo.graph_break()
                return w + 3  # g4: no annotation, config off -> no cudagraphs

            compiled = torch.compile(model)
            for _ in range(3):
                inp = torch.randn(4, 4, device=device)
                torch.compiler.cudagraph_mark_step_begin()
                out = compiled(inp)

            expected = ((inp + 1) * 2 - 1) + 3
            self.assertEqual(out, expected)
            # g2 and g3 use cudagraphs (2 graphs recorded)
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @torch._inductor.config.patch("triton.cudagraphs", False)
        def test_cudagraph_annotation_enable_nested_callee_graph_break(self, device):
            """Context manager enables cudagraphs across a graph break that
            occurs inside a nested callee, even though the `with` block lives
            in the caller's frame and the callee is compiled as a separate
            frame (it cannot be inlined because it contains a graph break)."""

            def callee(x):
                y = x + 1  # segment 1 (inside override) -> cudagraphs
                torch._dynamo.graph_break()
                return y * 2  # segment 2 (inside override) -> cudagraphs

            def model(x):
                with torch._dynamo.override_cudagraphs(fwd=True, bwd=True):
                    return callee(x)

            compiled = torch.compile(model)
            for _ in range(3):
                inp = torch.randn(4, 4, device=device)
                torch.compiler.cudagraph_mark_step_begin()
                out = compiled(inp)

            self.assertEqual(out, (inp + 1) * 2)
            self.assertIsNotNone(self.get_manager())
            # both callee segments use cudagraphs (2 graphs recorded)
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @torch._inductor.config.patch("triton.cudagraphs", False)
        def test_cudagraph_annotation_enable_module_forward_graph_break(self, device):
            """Decorator on a module's forward enables cudagraphs for every
            segment even when the forward contains a graph break (the forward
            is compiled as a separate frame from its caller)."""

            class MyModule(torch.nn.Module):
                @torch._dynamo.override_cudagraphs(fwd=True, bwd=True)
                def forward(self, x):
                    y = x + 1  # segment 1 -> cudagraphs
                    torch._dynamo.graph_break()
                    return y * 2  # segment 2 -> cudagraphs

            mod = MyModule().to(device)

            def model(x):
                return mod(x)

            compiled = torch.compile(model)
            for _ in range(3):
                inp = torch.randn(4, 4, device=device)
                torch.compiler.cudagraph_mark_step_begin()
                out = compiled(inp)

            self.assertEqual(out, (inp + 1) * 2)
            self.assertIsNotNone(self.get_manager())
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        def test_cudagraph_annotation_disable_nested_callee_graph_break(self, device):
            """Context manager disables cudagraphs across a graph break inside a
            nested callee compiled as a separate frame, even though the default
            (reduce-overhead) config would otherwise record cudagraphs."""

            def callee(x):
                y = x + 1  # segment 1 (inside override) -> no cudagraphs
                torch._dynamo.graph_break()
                return y * 2  # segment 2 (inside override) -> no cudagraphs

            def model(x):
                with torch._dynamo.override_cudagraphs(fwd=False, bwd=False):
                    return callee(x)

            inp = torch.randn(4, 4, device=device)
            compiled = torch.compile(model, mode="reduce-overhead")
            out = compiled(inp)

            self.assertEqual(out, (inp + 1) * 2)
            # No callee segment is recorded despite reduce-overhead default.
            self.assertIsNone(self.get_manager())

        def test_cudagraph_annotation_disable_bwd_nested_callee_graph_break(
            self, device
        ):
            """Asymmetric override (fwd=True, bwd=False) propagates across a
            graph break in a separately-compiled callee: both forward segments
            record cudagraphs while the backward is disabled."""

            def callee(x):
                y = (x * x).sin()  # forward segment 1
                torch._dynamo.graph_break()
                return y + 1  # forward segment 2

            def model(x):
                with torch._dynamo.override_cudagraphs(fwd=True, bwd=False):
                    return callee(x)

            compiled = torch.compile(model, mode="reduce-overhead")
            for _ in range(3):
                inp = torch.randn(4, 4, device=device, requires_grad=True)
                torch.compiler.cudagraph_mark_step_begin()
                out = compiled(inp)
                out.sum().backward()

            self.assertEqual(out, (inp.detach().pow(2).sin()) + 1)
            self.assertIsNotNone(self.get_manager())
            # Two forward segments record; backward is disabled (no bwd graphs),
            # matching the forward-only count of the enable variant above.
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        def test_cudagraph_min_partition_size_skip_small(self, device):
            """Partitions with fewer kernels than the threshold are skipped."""

            # Simple function with few kernels
            def fn(x):
                return x * 2

            inp = torch.randn(4, 4, device=device)

            # Set threshold high enough to skip this simple function
            with torch._inductor.config.patch(
                {"triton.cudagraph_min_partition_size": 10, "graph_partition": True}
            ):
                fn_compiled = torch.compile(fn, mode="reduce-overhead")
                for _ in range(3):
                    out = fn_compiled(inp)

            self.assertEqual(out, inp * 2)
            # Partition was too small, so no cudagraph recorded
            self.assertIsNone(self.get_manager())

        def test_cudagraph_min_partition_size_allow_large(self, device):
            """Partitions with enough kernels pass the threshold."""

            # Function with multiple operations -> more kernels
            def fn(x):
                y = x * 2
                y = y + 1
                y = y.sin()
                y = y.cos()
                y = y * x
                return y @ y

            inp = torch.randn(4, 4, device=device)

            # Set threshold low enough to allow this function
            with torch._inductor.config.patch(
                {"triton.cudagraph_min_partition_size": 2}
            ):
                fn_compiled = torch.compile(fn, mode="reduce-overhead")
                for _ in range(3):
                    out = fn_compiled(inp)

            # Partition was large enough, cudagraph should be recorded
            self.assertIsNotNone(self.get_manager())
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        def test_tensor_constant_mutation(self, device):
            class Foo(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.tensor_constant = torch.ones((2, 3), device=device)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    self.tensor_constant += 1
                    return x + self.tensor_constant

            foo = Foo()
            foo = torch.compile(foo, mode="reduce-overhead")
            inp = torch.rand((2, 3), device=device)
            for _ in range(3):
                foo(inp)

        @torch._inductor.config.patch("triton.cudagraph_support_input_mutation", True)
        def test_rerecord_if_static_input_address_changed(self, device):
            # By setting triton.cudagraph_support_input_mutation=True, we force re-record
            # if static tensor addresses changed.
            class Goo(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(2, 2, device=device)

                def forward(self, x) -> torch.Tensor:
                    return self.linear(x)

            class Foo(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.register_buffer(
                        "static_tensor", torch.zeros((2, 2), device=device)
                    )
                    self.goo = Goo()

                def forward(self, x) -> torch.Tensor:
                    self.static_tensor.add_(torch.ones((2, 2), device=device))
                    return self.static_tensor + x + self.goo(x)

            foo = Foo()
            foo = torch.compile(foo, mode="reduce-overhead")
            inp = torch.rand((2, 2), device=device)

            for _ in range(3):
                foo(inp)

            # mutates static input tensors' addresses
            foo.static_tensor = torch.ones((2, 2), device=device)
            foo.goo.linear.bias = torch.nn.Parameter(torch.ones((2,), device=device))

            for _ in range(3):
                foo(inp)

            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @torch._inductor.config.patch(
            "triton.cudagraph_dynamic_shape_rerecord_limit", 2
        )
        def test_dynamic_shape_rerecord_limit_stops_recording_new_shapes(self, device):
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(3, 3, device=device)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.linear(x)

            mod = Mod()
            # dynamic=True keeps every batch size on one compiled graph, so all
            # four shapes share the fn_cache the limit is counted against.
            compiled = torch.compile(mod, mode="reduce-overhead", dynamic=True)

            inps = [
                torch.rand((batch_size, 3), device=device)
                for batch_size in (10, 20, 30, 40)
            ]
            # warning_once caches globally on its args; clear it so this test
            # does not depend on what ran before it.
            torch._logging._internal.warning_once.cache_clear()
            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_trees", "cudagraphs"
            )
            with ctx(), torch.no_grad():
                for inp in inps:
                    for _ in range(3):
                        out = compiled(inp).clone()
                    # Shapes past the limit run eager, and must still be correct.
                    self.assertEqual(out, mod(inp))

                # An already-recorded shape keeps replaying its graph rather than
                # falling back to eager or re-recording.
                for _ in range(3):
                    compiled(inps[0])

            # Only the first two distinct shapes recorded a cudagraph.
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

            FileCheck().check(
                "inference graph hit cudagraph_dynamic_shape_rerecord_limit=2"
            ).run(log_stream.getvalue())

        @torch._inductor.config.patch(
            "triton.cudagraph_dynamic_shape_rerecord_limit", 2
        )
        def test_dynamic_shape_rerecord_limit_training(self, device):
            mod = torch.nn.Linear(3, 3, device=device)
            compiled = torch.compile(mod, mode="reduce-overhead", dynamic=True)

            def inp(batch_size):
                return torch.rand((batch_size, 3), device=device)

            torch._logging._internal.warning_once.cache_clear()
            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_trees", "cudagraphs"
            )
            with ctx():
                # Forward-only A, then B and C with backward: the forward cache
                # fills with {A, B} and the backward cache with {B, C}, so A's
                # backward runs eager after a cudagraphed forward.
                for _ in range(3):
                    compiled(inp(10))
                for batch_size in (20, 30):
                    for _ in range(3):
                        mod.zero_grad()
                        compiled(inp(batch_size)).sum().backward()

                # Keep the previous iteration's cudagraph output alive.
                prev_out = None
                for _ in range(5):
                    out = compiled(inp(10))
                    mod.zero_grad()
                    out.sum().backward()
                    prev_out = out

            # fwd A, fwd B, bwd B, bwd C; A's forward must not re-record.
            self.assertEqual(self.get_manager().new_graph_id().id, 4)

            # Forward and backward share compile_id; each must warn on its own.
            msg = "graph hit cudagraph_dynamic_shape_rerecord_limit=2"
            logs = log_stream.getvalue()
            FileCheck().check(f"forward {msg}").check(f"backward {msg}").run(logs)

        @torch._inductor.config.patch("triton.cudagraph_dynamic_shape_warn_limit", 1)
        def test_skip_if_dynamic_shape_limit_reached1(self, device):
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(3, 3, device=device)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.linear(x)

            def iter(batch_size: int, mod: torch.nn.Module):
                x = torch.rand((batch_size, 3), device=device)
                for _ in range(3):
                    mod(x)

            mod = torch.compile(Mod(), mode="reduce-overhead")

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                for batch_size in range(10, 40, 10):
                    iter(batch_size, mod)

            FileCheck().check(
                "CUDAGraph supports dynamic shapes by recording a new graph for each "
                "distinct input size. Recording too many CUDAGraphs may lead to "
                "extra overhead. We have observed 2 distinct sizes. "
                "Please consider the following options for better performance: "
                "a) padding inputs to a few fixed number of shapes; or b) set "
                "torch._inductor.config.triton.cudagraph_skip_dynamic_graphs=True. "
                "Set torch._inductor.config.triton.cudagraph_dynamic_shape_warn_limit=None "
                "to silence this warning."
            ).run(log_stream.getvalue())

        @torch._inductor.config.patch("triton.cudagraph_dynamic_shape_warn_limit", 1)
        def test_skip_if_dynamic_shape_limit_reached2(self, device):
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.attn = torch.nn.MultiheadAttention(
                        embed_dim=3, num_heads=3, device=device
                    )

                def forward(
                    self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
                ) -> torch.Tensor:
                    return self.attn(q, k, v)

            mod = torch.compile(Mod(), mode="reduce-overhead")

            def iter(batch_size: int, length: int):
                q = torch.rand((batch_size, length, 3), device=device)
                k = torch.rand((batch_size, length, 3), device=device)
                v = torch.rand((batch_size, length, 3), device=device)
                for _ in range(3):
                    mod(q, k, v)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                for batch_size in range(10, 40, 10):
                    for length in range(10, 30, 10):
                        iter(batch_size, length)

            FileCheck().check(
                "CUDAGraph supports dynamic shapes by recording a new graph for each "
                "distinct input size. Recording too many CUDAGraphs may lead to "
                "extra overhead. We have observed 2 distinct sizes. "
                "Please consider the following options for better performance: "
                "a) padding inputs to a few fixed number of shapes; or b) set "
                "torch._inductor.config.triton.cudagraph_skip_dynamic_graphs=True. "
                "Set torch._inductor.config.triton.cudagraph_dynamic_shape_warn_limit=None "
                "to silence this warning."
            ).run(log_stream.getvalue())

        @torch._inductor.config.patch("triton.cudagraph_dynamic_shape_warn_limit", 1)
        def test_warn_once_if_dynamic_shape_limit_reached(self, device):
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(3, 3, device=device)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.linear(x)

            def iter(batch_size: int, mod: torch.nn.Module):
                x = torch.rand((batch_size, 3), device=device)
                for _ in range(3):
                    mod(x)

            mod = torch.compile(Mod(), mode="reduce-overhead")

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                for batch_size in range(10, 200, 10):
                    iter(batch_size, mod)

            FileCheck().check_count(
                "CUDAGraph supports dynamic shapes by recording a new graph for each "
                "distinct input size. Recording too many CUDAGraphs may lead to "
                "extra overhead. We have observed 2 distinct sizes. "
                "Please consider the following options for better performance: "
                "a) padding inputs to a few fixed number of shapes; or b) set "
                "torch._inductor.config.triton.cudagraph_skip_dynamic_graphs=True. "
                "Set torch._inductor.config.triton.cudagraph_dynamic_shape_warn_limit=None "
                "to silence this warning.",
                1,
                exactly=True,
            ).run(log_stream.getvalue())

        @torch._inductor.config.patch("cpp_wrapper", 1)
        def test_cpp_wrapper(self, device):
            def f(x):
                return torch.sin(x)

            compiled = torch.compile(f, mode="reduce-overhead")
            example_input = torch.randn(10, device=device)
            compiled_result = self.run_twc(compiled, example_input)
            eager_result = f(example_input)
            self.assertEqual(compiled_result, eager_result)

        # cpp_wrapper skips cudagraphs with graph partitioning on.
        @torch._inductor.config.patch({"cpp_wrapper": True, "graph_partition": False})
        def test_cpp_wrapper_cpu_constant(self, device):
            # The CPU constant is folded into a CUDA constant, so nothing runs
            # on the CPU and the graph is still captured.
            def f(x):
                return x + torch.arange(16.0).view(4, 4).to(x.device)

            compiled = torch.compile(f, mode="reduce-overhead")
            x = torch.randn(4, 4, device=device)
            self.assertEqual(self.run_twc(compiled, x), f(x))
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition(self, device):
            def f(x, y):
                x1 = x + 1
                y1 = y + 1
                y_cpu = y1.cpu() + 1
                z = x @ y
                return x1 + y1 + z + y_cpu.to(device)

            x, y = [torch.randn(2, 2, device=device) for _ in range(2)]
            x_cloned, y_cloned = [tmp.clone() for tmp in [x, y]]
            eager_out = f(x, y)

            f_compiled = torch.compile(f, mode="reduce-overhead")

            for _ in range(5):
                compiled_out = f_compiled(x_cloned, y_cloned)
                self.assertEqual(eager_out, compiled_out)

            # 2 graph partitions lead to 2 cudagraph
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @torch._inductor.config.patch("graph_partition", True)
        @parametrize("split", (False, True))
        def test_graph_partition_input_asserts(self, device, split):
            def f(x, y, c):
                a = x.sin()
                if split:
                    a = (a.cpu() + c).to(device)
                return (a * y,)

            inps = [
                torch.randn(8, 8, device=device),
                torch.randn(8, 8, device=device),
                torch.randn(8, 8),
            ]
            out, (code,) = run_and_get_code(
                torch.compile(f, mode="reduce-overhead"), *inps
            )
            self.assertEqual(out, f(*inps))

            # Each partition checks the inputs it reads before its first kernel;
            # call() checks only the cpu input its own kernel reads.
            if split:
                checks = [
                    "def partition_0(",
                    "assert_size_stride(",
                    ".run(",
                    "def partition_1(",
                    "assert_size_stride(",
                    ".run(",
                    "def call(self, args)",
                    "assert_size_stride(",
                    "cpp_fused",
                ]
            else:
                checks = [
                    "def partition_0(",
                    "assert_size_stride",
                    ".run(",
                    "def call(self, args)",
                ]
            asserts = re.findall(r"assert_size_stride(?:_grouped)?\(", code)
            self.assertEqual(len(asserts), 3 if split else 1)
            file_check = FileCheck()
            for check in checks:
                file_check.check(check)
            file_check.check_not("assert_size_stride").run(code)

            # standalone_compile output has no Dynamo guards, so an input with
            # unexpected strides reaches the compiled code and its input asserts.
            gm = torch.fx.symbolic_trace(f)
            compiled = torch._inductor.standalone_compile(
                gm, inps, dynamic_shapes="from_example_inputs"
            )
            for i in range(3 if split else 2):
                bad = list(inps)
                bad[i] = bad[i].t().contiguous().t()
                with self.assertRaisesRegex(AssertionError, "expected size"):
                    compiled(*bad)

        @torch._inductor.config.patch("graph_partition", True)
        @lowering.force_fallback(torch.ops.prims.device_put.default)
        def test_graph_partition_device_put_fallback(self, device):
            def f(x):
                return (x + 1).cpu().to(device)

            compiled_f = torch.compile(f, mode="reduce-overhead")

            for i in range(3):
                x = torch.full((2,), i, dtype=torch.int32, device=device)
                eager_out = f(x)
                compiled_out = compiled_f(x)
                self.assertEqual(eager_out, compiled_out)

            # Without partitioning the H2D fallback, it forms a second graph.
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cross_device_custom_op_fallback(self, device):
            device = torch.device(device)

            @torch.library.custom_op("mylib::cpu_to_device", mutates_args=())
            def cpu_to_device(x: torch.Tensor) -> torch.Tensor:
                return x.to(device)

            @cpu_to_device.register_fake
            def _(x):
                return torch.empty_like(x, device=device)

            def f(x):
                return cpu_to_device(x) + 1

            compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

            for i in range(3):
                x = torch.full((2,), i, dtype=torch.int32)
                eager_out = f(x)
                compiled_out = compiled_f(x)
                self.assertEqual(eager_out, compiled_out)

            # Only the downstream add should be recorded.
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cross_device_out_variant_custom_op(self, device):
            # With a Tag.out overload, the op lowers to ExternKernelOut rather
            # than FallbackKernel.
            device = torch.device(device)

            def to_device(x):
                return x.to(device)

            def to_device_out(x, *, out):
                return out.copy_(x)

            with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
                lib.define("to_device(Tensor x) -> Tensor")
                lib.define(
                    "to_device.out(Tensor x, *, Tensor(a!) out) -> Tensor(a!)",
                    tags=(torch.Tag.out,),
                )
                lib.impl("to_device", to_device, "CompositeExplicitAutograd")
                lib.impl("to_device.out", to_device_out, "CompositeExplicitAutograd")

                @torch.library.register_fake("mylib::to_device", lib=lib)
                def _(x):
                    return torch.empty_like(x, device=device)

                def f(x):
                    return torch.ops.mylib.to_device(x) + 1

                compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

                for i in range(3):
                    x = torch.full((2,), i, dtype=torch.int32)
                    eager_out = f(x)
                    compiled_out = compiled_f(x)
                    self.assertEqual(eager_out, compiled_out)

                # Only the downstream add should be recorded.
                self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cross_device_multi_output_custom_op(self, device):
            # The op's MultiOutput children have to be split out with it.
            @torch.library.custom_op("mylib::scale_both", mutates_args=())
            def scale_both(
                x: torch.Tensor, s: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return x * s.item(), x + s.item()

            @scale_both.register_fake
            def _(x, s):
                return torch.empty_like(x), torch.empty_like(x)

            def f(x, s):
                a, b = scale_both(x * 2, s)
                return a + b + 1

            compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

            for i in range(3):
                x = torch.ones(4, device=device)
                s = torch.tensor(float(i + 1))
                eager_out = f(x, s)
                compiled_out = compiled_f(x, s)
                self.assertEqual(eager_out, compiled_out)

            # The ops before and after the split custom op form two graphs.
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cross_device_output_custom_op(self, device):
            # The op reads only CUDA tensors but writes one of its outputs to the CPU.
            @torch.library.custom_op("mylib::with_cpu_sum", mutates_args=())
            def with_cpu_sum(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                return x + 1, x.sum().cpu()

            @with_cpu_sum.register_fake
            def _(x):
                return torch.empty_like(x), torch.empty((), dtype=x.dtype, device="cpu")

            def f(x):
                a, s = with_cpu_sum(x * 3)
                return a * 2, s + 1

            compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

            for i in range(3):
                x = torch.full((4,), float(i), device=device)
                eager_out = f(x)
                compiled_out = compiled_f(x)
                self.assertEqual(eager_out, compiled_out)

            # The ops before and after the split custom op form two graphs.
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_index_put_cpu_indices(self, device):
            def f(x, idx):
                y = torch.ops.aten.index_put(x * 2, [idx], torch.ones(2, device=device))
                return y + 1

            compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

            for i in range(3):
                x = torch.full((8,), float(i), device=device)
                idx = torch.tensor([1, 3 + i])
                eager_out = f(x, idx)
                compiled_out = compiled_f(x, idx)
                self.assertEqual(eager_out, compiled_out)

            # index_put reads CPU indices, so it runs between two graphs.
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @config.patch("graph_partition", True)
        @parametrize("dtype", (torch.complex64, torch.complex128))
        @parametrize("copy_to_cpu", (False, True))
        def test_graph_partition_index_put_output(self, device, dtype, copy_to_cpu):
            def fn(x, index):
                out = torch.zeros_like(x)
                out[:, index] = x
                return out.cpu() if copy_to_cpu else out

            fn_c = torch.compile(fn, mode="reduce-overhead", fullgraph=True)
            index = torch.arange(16, device=device).flip(0)
            for i in range(3):
                x = torch.randn(4, 16, device=device, dtype=dtype)
                if i == 0:
                    actual, code = run_and_get_code(fn_c, x, index)
                    self.assertIn(
                        "= torch.ops.aten.index_put_.default(", "\n".join(code)
                    )
                    self.assertEqual(get_num_partitions(code), 1)
                else:
                    actual = fn_c(x, index)
                self.assertEqual(actual, fn(x, index), exact_device=True)
                del actual
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("graph_partition", True)
        @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "needs flash attention")
        def test_graph_partition_sdpa_dropout_not_split(self, device):
            # Flash attention returns RNG state that its backward reads. Its meta
            # kernel creates those tensors on the meta device, and FakeTensorMode
            # gives them the inputs' device. If they came out on the CPU, the
            # cross-device rule would split attention out of both CUDA graphs.
            def f(q, k, v):
                attn = torch.nn.functional.scaled_dot_product_attention
                out = attn(q * 2, k, v, dropout_p=0.1)
                return (out * 2).float().sum()

            def make_input():
                x = torch.randn(2, 4, 128, 64, device=device, dtype=torch.half)
                return x.requires_grad_()

            compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

            log_stream, ctx = logs_to_string("torch._inductor.scheduler", "cudagraphs")
            with ctx(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                for _ in range(3):
                    compiled_f(make_input(), make_input(), make_input()).backward()

            logs = log_stream.getvalue()
            partitions = re.findall(r"Created \d+ graph partitions: .*", logs)
            whole = "Created 1 graph partitions: 1 cudagraphable, 0 non-cudagraphable"
            self.assertEqual(partitions, [whole] * 2)
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @torch._inductor.config.patch("graph_partition", True)
        @skipIfRocm
        def test_graph_partition_max_autotune_skips_linalg_eigh(self, device):
            from torch._inductor.utils import is_cudagraph_unsafe_fx_node

            def f(x):
                affinity = torch.matmul(x, x.transpose(-2, -1))
                return torch.linalg.eigh(affinity)

            gen = torch.Generator(device=device).manual_seed(0)
            x = torch.randn(2, 6, 4, device=device, generator=gen)
            affinity = torch.matmul(x, x.transpose(-2, -1))
            gm = make_fx(lambda a: torch.ops.aten._linalg_eigh.default(a))(affinity)
            eigh_node = next(
                node
                for node in gm.graph.nodes
                if node.target is torch.ops.aten._linalg_eigh.default
            )
            self.assertTrue(is_cudagraph_unsafe_fx_node(eigh_node))

            expected = f(x)
            compiled_f = torch.compile(f, mode="max-autotune")

            log_stream, ctx = logs_to_string("torch._inductor.scheduler", "cudagraphs")
            with ctx():
                for _ in range(3):
                    actual = compiled_f(x)

            self.assertEqual(actual[0], expected[0], atol=1e-4, rtol=1e-4)
            self.assertEqual(actual[1].shape, expected[1].shape)
            FileCheck().check(
                "Created 2 graph partitions: 1 cudagraphable, 1 non-cudagraphable"
            ).run(log_stream.getvalue())

        @onlyCUDA
        @torch._inductor.config.patch("graph_partition", True)
        @skipIfRocm
        @parametrize(
            "dtype,num_groups",
            [
                (torch.bfloat16, 4),
                (torch.float32, 4),
                (torch.float16, 1024),
                (torch.float16, 1025),
            ],
        )
        def test_graph_partition_skips_grouped_mm_offsets_on_host(
            self, device, dtype, num_groups
        ):
            # `_grouped_mm` with `offs` copies `offs` to the host in ATen's
            # fallback (GroupedMMUtils.h), which a CUDA graph cannot record.
            # The op has to land in a non-cudagraphable partition while the
            # pointwise op next to it stays captured.
            import torch.nn.functional as F
            import torch.profiler
            from torch._inductor.utils import (
                grouped_mm_needs_offsets_on_host,
                is_cudagraph_unsafe_fx_node,
            )

            weight = torch.randn(num_groups, 64, 32, device=device, dtype=dtype)
            x = torch.randn(num_groups * 2, 64, device=device, dtype=dtype)
            offs = torch.arange(
                2, num_groups * 2 + 1, 2, device=device, dtype=torch.int32
            )

            def f(x, offs):
                return F.grouped_mm(x, weight, offs=offs) * 2.0

            # Ground truth from ATen, not from the predicate under test: the
            # fallback is the only path that issues a device-to-host copy here.
            def copies_offs_to_host():
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    torch._grouped_mm(x, weight, offs=offs)
                    torch.cuda.synchronize()
                events = prof.key_averages()
                self.assertTrue(
                    any(
                        event.device_type == torch.autograd.DeviceType.CUDA
                        and event.count > 0
                        for event in events
                    ),
                    "Expected CUDA profiler to record at least one device event",
                )
                return any("DtoH" in event.key for event in events)

            needs_host_copy = copies_offs_to_host()

            gm = make_fx(f)(x, offs)
            grouped_node = next(
                node
                for node in gm.graph.nodes
                if node.target is torch.ops.aten._grouped_mm.default
            )
            # Safety is checked post-selection (ATen extern only), not on the
            # raw FX node, so Triton template lowerings remain cudagraphable;
            # CuTeDSL templates (host reads of device tensors, #199909) are not
            # covered by this check.
            self.assertFalse(is_cudagraph_unsafe_fx_node(grouped_node))
            self.assertEqual(
                grouped_mm_needs_offsets_on_host(
                    dtype, device=x.device, num_groups=num_groups
                ),
                needs_host_copy,
            )

            expected = f(x, offs)
            compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)
            log_stream, ctx = logs_to_string("torch._inductor.scheduler", "cudagraphs")
            with ctx():
                for _ in range(3):
                    actual = compiled_f(x, offs)
                    self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)

            if needs_host_copy:
                # This is the case that used to raise "Cannot copy between CPU
                # and CUDA tensors during CUDA graph capture".
                FileCheck().check(
                    "Created 2 graph partitions: 1 cudagraphable, 1 non-cudagraphable"
                ).run(log_stream.getvalue())
            else:
                FileCheck().check(
                    "Created 1 graph partitions: 1 cudagraphable, 0 non-cudagraphable"
                ).run(log_stream.getvalue())

        @onlyCUDA
        @torch._inductor.config.patch("graph_partition", False)
        @skipIfRocm
        @parametrize("fallback_by_default", [False, True])
        def test_grouped_mm_whole_graph_cudagraph_disables_on_aten_fallback(
            self, device, fallback_by_default
        ):
            import torch.nn.functional as F

            # ATen fallback (fp32 always copies offs to host): whole-graph mode
            # must disable CUDA graphs cleanly instead of crashing capture, both
            # when selected via tuned_grouped_mm (ExternKernelAlloc) and when
            # lowered via make_fallback / fallback_by_default (FallbackKernel).
            num_groups = 4
            weight_fp32 = torch.randn(
                num_groups, 64, 32, device=device, dtype=torch.float32
            )
            x_fp32 = torch.randn(num_groups * 2, 64, device=device, dtype=torch.float32)
            offs = torch.arange(
                2, num_groups * 2 + 1, 2, device=device, dtype=torch.int32
            )

            def f_fp32(x, offs):
                return F.grouped_mm(x, weight_fp32, offs=offs) * 2.0

            expected_fp32 = f_fp32(x_fp32, offs)
            counters.clear()
            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with (
                torch._inductor.config.patch(
                    "fallback_by_default", fallback_by_default
                ),
                ctx(),
            ):
                # torch.compile is lazy; lowering (which reads
                # fallback_by_default) happens on the first call below.
                compiled_fp32 = torch.compile(
                    f_fp32, mode="reduce-overhead", fullgraph=True
                )
                for _ in range(3):
                    actual_fp32 = compiled_fp32(x_fp32, offs)
                    self.assertEqual(actual_fp32, expected_fp32, atol=1e-2, rtol=1e-2)

            FileCheck().check("aten._grouped_mm fallback copies offsets to host").run(
                log_stream.getvalue()
            )
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

        @onlyCUDA
        @torch._inductor.config.patch("graph_partition", False)
        @skipIfRocm
        def test_grouped_mm_whole_graph_cudagraph_triton_stays_capturable(self, device):
            from unittest import mock

            import torch.nn.functional as F
            from torch._inductor.kernel.mm_grouped import has_grouped_mm_triton_support

            if not has_grouped_mm_triton_support():
                self.skipTest("Requires Triton grouped_mm support (sm90+)")

            # Triton template selection: even when ATen would need a host copy
            # (e.g. fp16 with CUDA < 13.3), choosing the Triton template keeps
            # whole-graph CUDA graphs enabled.
            num_groups = 4
            weight_fp16 = torch.randn(
                num_groups, 64, 64, device=device, dtype=torch.float16
            )
            x_fp16 = torch.randn(
                num_groups * 32, 64, device=device, dtype=torch.float16
            )
            offs_fp16 = torch.arange(
                32, num_groups * 32 + 1, 32, device=device, dtype=torch.int32
            )

            def f_fp16(x, offs):
                return F.grouped_mm(x, weight_fp16, offs=offs) * 2.0

            expected_fp16 = f_fp16(x_fp16, offs_fp16)
            counters.clear()
            with (
                torch._inductor.config.patch({"max_autotune_gemm_backends": "TRITON"}),
                mock.patch("torch._C._cuda_getCompiledVersion", return_value=12080),
            ):
                compiled_fp16 = torch.compile(
                    f_fp16, mode="max-autotune", fullgraph=True
                )
                for _ in range(3):
                    actual_fp16 = compiled_fp16(x_fp16, offs_fp16)
                    self.assertEqual(actual_fp16, expected_fp16, atol=1e-1, rtol=1e-1)

            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            self.assertIsNotNone(self.get_manager())
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @onlyCUDA
        @skipIfRocm
        def test_grouped_mm_needs_offsets_on_host_matches_device(self, device):
            from torch._inductor.utils import grouped_mm_needs_offsets_on_host

            # Pure-mock case table lives in TestGroupedMMCudagraphPredicate;
            # this exercises the real device capability query with `device=`.
            with_device = grouped_mm_needs_offsets_on_host(
                torch.float32, device=device, num_groups=4
            )
            self.assertTrue(with_device)
            self.assertEqual(
                with_device,
                grouped_mm_needs_offsets_on_host(torch.float32, num_groups=4),
            )

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_log_message(self, device):
            def foo(x, y):
                return (x + 1, y + 2)

            foo = torch.compile(foo, mode="reduce-overhead")

            log_stream, ctx = logs_to_string("torch._inductor.scheduler", "cudagraphs")
            with ctx():
                foo(torch.ones([10], device=device), torch.ones([20]))

            FileCheck().check_count(
                "Created 2 graph partitions: 1 cudagraphable, 1 non-cudagraphable",
                1,
                exactly=True,
            ).check_count("reason=cpu ops", 1, exactly=True).run(log_stream.getvalue())

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_trees", "cudagraphs"
            )
            with ctx():
                # trigger recording
                foo(torch.ones([10], device=device), torch.ones([20]))
                foo(torch.ones([10], device=device), torch.ones([20]))

            FileCheck().check_count(
                "Recording function=partition_0, mode=INFERENCE, cuda_graph_id=0,",
                1,
                exactly=True,
            ).run(log_stream.getvalue())

        @config.patch("graph_partition", True)
        @config.patch("triton.cudagraph_support_input_mutation", True)
        @config.patch(implicit_fallbacks=True)
        @parametrize(
            "case",
            ("buffer", "add_first", "input", "constructor", "mutated", "mutated_tmp"),
        )
        def test_graph_partition_cpu_scalar_fill(self, device, case):
            # A custom op keeps the mutation visible to the scheduler.
            @torch.library.custom_op("mylib::inc_fill_value", mutates_args=["v"])
            def inc(v: torch.Tensor) -> None:
                v.add_(1)

            @inc.register_fake
            def _(v):
                return None

            class Mod(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.register_buffer("value", torch.tensor(3.0))

                def forward(self, x, scalar):
                    v = scalar if case == "input" else self.value
                    if case in ("constructor", "mutated_tmp"):
                        v = torch.arange(4, dtype=torch.float32, device="cpu").sum()
                        if case == "mutated_tmp":
                            v = v + self.value
                    if case in ("mutated", "mutated_tmp"):
                        inc(v)
                    y = x + v if case == "add_first" else None
                    b = torch.full((16,), v, dtype=torch.float16, device=device)
                    return (y, b) if y is not None else b + v

            mod, ref = Mod(), Mod()
            compiled = torch.compile(mod, mode="reduce-overhead", fullgraph=True)
            x = torch.ones(16, device=device)
            scalar = torch.tensor(3.0)
            for v in (3.0, 4.0, 5.0):  # warmup, capture, replay
                mod.value.fill_(v)
                ref.value.fill_(v)
                scalar.fill_(v)
                self.assertEqual(compiled(x, scalar), ref(x, scalar), atol=0, rtol=0)
                self.assertEqual(mod.value, ref.value)

            if case == "add_first":
                # The fill broadcast can still replay when the add runs outside capture.
                self.assertEqual(self.get_manager().new_graph_id().id, 2)
                self.assertIs(self.get_manager().path_state, ExecutionState.EXECUTION)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_scalar1(self, device):
            def f(x, y):
                return x + y

            compiled_f = torch.compile(f, mode="reduce-overhead")

            inputs = (torch.ones(2, 2, device=device), torch.ones((), device="cpu"))
            for i in range(3):
                if i == 0:
                    _, code = run_and_get_code(compiled_f, *inputs)
                    FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
                else:
                    compiled_f(*inputs)
            self.assertEqual(compiled_f(*inputs), f(*inputs))
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_scalar2(self, device):
            def f(x, y, z):
                return x + y, x + z

            compiled_f = torch.compile(f, mode="reduce-overhead")

            inputs = (
                torch.ones((), device="cpu"),
                torch.ones(2, 2, device=device),
                torch.ones(2, 2, device=device),
            )
            for i in range(3):
                if i == 0:
                    _, code = run_and_get_code(compiled_f, *inputs)
                    FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
                else:
                    compiled_f(*inputs)
            self.assertEqual(compiled_f(*inputs), f(*inputs))
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_scalar3(self, device):
            def f(x, y, cpu_scalar_tensor):
                z = x + y
                z = z + cpu_scalar_tensor
                return z

            compiled_f = torch.compile(f, mode="reduce-overhead")

            inputs = (
                torch.randn(2, 2, device=device),
                torch.randn(2, 2, device=device),
                torch.tensor(1, device="cpu"),
            )
            for i in range(3):
                if i == 0:
                    _, code = run_and_get_code(compiled_f, *inputs)
                    FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
                else:
                    compiled_f(*inputs)
            self.assertEqual(compiled_f(*inputs), f(*inputs))
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_scalar4(self, device):
            # cpu_scalar_tensor is accessed by cpu_scalar2 which is
            # added with a gpu tensor z. This test checks the cpu
            # scalar tensors are still moved in this case.
            def f(x, y, cpu_scalar_tensor):
                cpu_scalar2 = cpu_scalar_tensor + 1
                z = x + y
                z = z + cpu_scalar2
                return z

            compiled_f = torch.compile(f, mode="reduce-overhead")

            inputs = (
                torch.randn(2, 2, device=device),
                torch.randn(2, 2, device=device),
                torch.tensor(1, device="cpu"),
            )
            for i in range(3):
                if i == 0:
                    _, code = run_and_get_code(compiled_f, *inputs)
                    FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
                else:
                    compiled_f(*inputs)
            self.assertEqual(compiled_f(*inputs), f(*inputs))
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("graph_partition", True)
        # turn on input mutation support to avoid skipping cudagraph at dynamo level
        @torch._inductor.config.patch("triton.cudagraph_support_input_mutation", True)
        def test_graph_partition_cpu_scalar_mutation(self, device):
            # tests that input mutation on a cpu scalar tensor x is correctly
            # handled when moving x to gpu at the beginning of the graph.

            @torch.compile(mode="reduce-overhead")
            def foo(x, y):
                return x.copy_(y)

            x = torch.tensor(1)
            y = torch.tensor(2, device=device)

            for _ in range(3):
                foo(x, y)

            self.assertEqual(x, torch.tensor(2, device="cpu"))
            self.assertEqual(y, torch.tensor(2, device=device))
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_scalar_device_put(self, device):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                y = x.to(device)
                z = y.to("cpu")
                return z

            x = torch.tensor(1)
            for _ in range(3):
                foo(x)

            self.assertEqual(x, torch.tensor(1, device="cpu"))

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_scalar_multiple(self, device):
            def f(x, y, z):
                return x + y, x + z

            compiled_f = torch.compile(f, mode="reduce-overhead")

            inputs = (
                torch.ones((), device="cpu"),
                torch.ones((), device="cpu"),
                torch.ones(2, 2, device=device),
            )
            for i in range(3):
                if i == 0:
                    _, code = run_and_get_code(compiled_f, *inputs)
                    FileCheck().check_regex(r".copy_.*True").run(code[0])
                    FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
                else:
                    compiled_f(*inputs)
            self.assertEqual(compiled_f(*inputs), f(*inputs))
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("graph_partition", True)
        @torch._inductor.config.patch("triton.cudagraphs", False)
        def test_graph_partition_reduce_overhead_mode_effectiveness(self, device):
            # test that `mode="reduce-overhead"` still controls whether
            # cudagraph is applied. i.e., cudagraph is not applied when
            # mode="default".
            def f(x, y):
                x1 = x + 1
                y1 = y + 1
                y_cpu = y1.cpu() + 1
                z = x @ y
                return x1 + y1 + z + y_cpu.to(device)

            x, y = [torch.randn(2, 2, device=device) for _ in range(2)]

            f_compiled = torch.compile(f)
            for _ in range(5):
                _out = f_compiled(x, y)
            self.assertEqual(self.get_manager() is None, True)

        @torch._inductor.config.patch("graph_partition", False)
        def test_view_only_cuda_graph_suppresses_empty_warning(self, device):
            counters.clear()

            def fn(x):
                return x.reshape(1, -1, 4)

            x = torch.randn(6, 4, device=device)
            compiled_fn = torch.compile(fn, fullgraph=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for _ in range(3):
                    actual = compiled_fn(x)
                    torch.get_device_module(device).synchronize()

            self.assertEqual(actual, fn(x))
            self.assertFalse(
                any(
                    f"{self.device_type.upper()} Graph is empty" in str(w.message)
                    for w in caught
                )
            )
            self.assertEqual(
                counters["inductor"]["cudagraph_recorded_non_static_inputs"], 1
            )
            self.assertIsNotNone(self.get_manager())

        @torch._inductor.config.patch("triton.slow_path_cudagraph_asserts", True)
        def test_kernel_free_allocation_uses_cudagraph_pool(self, device):
            def fn(x):
                return torch.empty_like(x)

            for graph_partition in (False, True):
                torch._dynamo.reset()
                x = torch.randn(6, 4, device=device)
                with (
                    torch._inductor.config.patch("graph_partition", graph_partition),
                    warnings.catch_warnings(record=True) as caught,
                ):
                    warnings.simplefilter("always")
                    compiled_fn = torch.compile(fn, fullgraph=True)
                    for _ in range(3):
                        actual = compiled_fn(x)
                        torch.get_device_module(device).synchronize()

                self.assertEqual(actual.shape, x.shape)
                self.assertFalse(
                    any(
                        f"{self.device_type.upper()} Graph is empty" in str(w.message)
                        for w in caught
                    )
                )

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_forward_backward(self, device):
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(16, 16)

                def forward(self, x):
                    x1 = x + 1
                    y1 = x + 2
                    y_cpu = y1.cpu() + 1
                    z = x @ y1
                    inp = x1 + y1 + z + y_cpu.to(device)
                    return self.linear(inp)

            model = Mod().to(device)

            input_data = torch.randn(16, 16).to(device)

            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

            compiled_model = torch.compile(model, mode="reduce-overhead")

            for _ in range(5):
                output = compiled_model(input_data)
                loss = criterion(output, torch.randint(0, 10, (16,)).to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # 2 graph partitions lead to 2 fwd cudagraphs and 1 bwd cudagraphs
            self.assertEqual(self.get_manager().new_graph_id().id, 3)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_scalar_used_in_cpu_op(self, device):
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(4, 4, device=device)
                    self.cpu_scale = torch.nn.Parameter(torch.tensor(1.0))

                def forward(self, x):
                    y = self.linear(x)
                    cpu_val = y.sum().cpu() * self.cpu_scale
                    return y + cpu_val.to(device)

            model = Mod()
            x = torch.randn(4, 4, device=device)

            compiled_model = torch.compile(model, mode="reduce-overhead")

            # Verify graph_partition produces the expected partitions.
            log_stream, ctx = logs_to_string("torch._inductor.scheduler", "cudagraphs")
            with ctx():
                compiled_model(x)
            FileCheck().check("2 cudagraphable, 1 non-cudagraphable").run(
                log_stream.getvalue()
            )

            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

            for _ in range(5):
                output = compiled_model(x)
                loss = criterion(output, torch.randint(0, 4, (4,)).to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            eager_out = model(x)
            compiled_out = compiled_model(x)
            self.assertEqual(compiled_out, eager_out)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_scalar_as_output(self, device):
            """
            When a CPU scalar placeholder is moved to GPU by ConstructorMoverPass,
            the forward graph's output must NOT replace the CPU placeholder with
            the GPU copy.
            """

            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(4, 4, device=device)
                    self.cpu_scale = torch.nn.Parameter(torch.tensor(1.0))

                def forward(self, x):
                    return self.linear(x) * self.cpu_scale

            model = Mod()
            x = torch.randn(4, 4, device=device)

            compiled_model = torch.compile(model, mode="reduce-overhead")
            compiled_model(x)

            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

            for _ in range(5):
                output = compiled_model(x)
                loss = criterion(output, torch.randint(0, 4, (4,)).to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            eager_out = model(x)
            compiled_out = compiled_model(x)
            self.assertEqual(compiled_out, eager_out)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_saved_activation_not_static(self, device):
            # When the forward is partitioned, saved activations produced
            # by inline code between partitions (e.g., DeviceCopy) are
            # NOT at fixed addresses. The backward must not mark them as
            # static inputs, or it would re-record on every iteration.
            # Primals (params/buffers) should still be marked static.
            from torch._inductor.utils import count_tangents, get_static_bw_input_idxs

            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(16, 16)

                def forward(self, x):
                    a = x * 2
                    # CPU round-trip creates a DeviceCopy partition boundary.
                    # The .cuda() result is an activation saved for backward.
                    b = a.cpu().to(device)
                    c = b * b
                    return self.linear(c)

            model = Mod().to(device)
            input_data = torch.randn(16, 16, device=device)

            with record_graph_partition_compiles() as compiles:
                compiled_model = torch.compile(model, mode="reduce-overhead")
                train_steps(compiled_model, input_data)

            bw_graph = compiles.bw_graph
            self.assertIsNotNone(bw_graph)
            # count_tangents marks ALL saved tensors as static (old behavior)
            all_static = list(range(count_tangents(bw_graph)))
            # get_static_bw_input_idxs only marks primals as static
            primal_static = get_static_bw_input_idxs(bw_graph)
            # With a partitioned forward, only primals should be static,
            # so primal_static should be a strict subset of all_static.
            self.assertTrue(len(primal_static) < len(all_static))
            for idx in primal_static:
                self.assertIn(idx, all_static)

            # Run a few more iterations to confirm stability
            train_steps(compiled_model, input_data, steps=4)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_single_captured_partition_not_static(self, device):
            from torch._inductor.utils import count_tangents

            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(16, 16)

                def forward(self, x):
                    # Leading CPU round-trip: everything after it is one captured
                    # partition, and the mul it feeds is saved for backward.
                    b = x.cpu().to(device)
                    c = b * b
                    return self.linear(c)

            model = Mod().to(device)
            input_data = torch.randn(16, 16, device=device)

            with record_graph_partition_compiles() as compiles:
                compiled_model = torch.compile(model, mode="reduce-overhead")
                train_steps(compiled_model, input_data, steps=5)

            bw_graph = compiles.bw_graph
            self.assertIsNotNone(bw_graph)
            self.assertIsNotNone(compiles.bw_static_input_idxs)
            self.assertEqual(compiles.fw_captured_partitions, 1)
            self.assertTrue(compiles.fw_has_uncaptured_partition)
            names = [n.name for n in bw_graph.graph.find_nodes(op="placeholder")]
            static_names = {names[i] for i in compiles.bw_static_input_idxs}
            self.assertFalse({n for n in static_names if n.startswith("tangents")})
            self.assertNotIn("mul", static_names)
            # Non-vacuous: "mul" is a static-input candidate that the fix excludes.
            self.assertIn("mul", names[: count_tangents(bw_graph)])
            self.assertTrue(compiles.forward_is_cudagraph_partitioned)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_no_partition_keeps_static(self, device):
            # When graph_partition is enabled but the forward has no unsafe
            # ops, forward_is_cudagraph_partitioned should be False and all saved
            # tensors remain static in the backward.
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(16, 16)

                def forward(self, x):
                    return self.linear(x * x + 1)

            model = Mod().to(device)
            input_data = torch.randn(16, 16, device=device)

            with record_graph_partition_compiles() as compiles:
                compiled_model = torch.compile(model, mode="reduce-overhead")
                train_steps(compiled_model, input_data)

            self.assertFalse(compiles.forward_is_cudagraph_partitioned)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_only(self):
            class Mod(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = torch.nn.Linear(16, 16)

                def forward(self, x):
                    x1 = x + 1
                    y1 = x + 2
                    y_cpu = y1 + 1
                    z = x @ y1
                    inp = x1 + y1 + z + y_cpu
                    return self.linear(inp)

            model = Mod().cpu()

            input_data = torch.randn(16, 16).cpu()

            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

            compiled_model = torch.compile(model, mode="default")

            for _ in range(5):
                output = compiled_model(input_data)
                loss = criterion(output, torch.randint(0, 10, (16,)).cpu())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # 0 cudagraph since all ops are on cpu
            self.assertEqual(self.get_manager() is None, True)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_forward_with_skipped_cudagraphed_backward(
            self, device
        ):
            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x * x * x

            for _ in range(3):
                inp = torch.rand([20, 20], device=device, requires_grad=True)
                out = foo(inp)

                with config.patch(force_disable_cudagraph_TESTING_ONLY=True):
                    back_inp = torch.empty_strided([20, 20], [0, 1], device=device)
                    out.backward(back_inp)

            # we should not have cudagraph'd the backwards
            new_id = self.get_manager().new_graph_id().id
            self.assertEqual(new_id, 1)

            self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)

        @torch._inductor.config.patch("graph_partition", True)
        @torch._functorch.config.patch("force_non_lazy_backward_lowering", True)
        def test_graph_partition_forward_with_eagerly_lowered_skipped_backward(
            self, device
        ):
            # The backward is an expand with no kernel, so it runs without a CUDA
            # graph, and it is lowered before the forward's first call creates the
            # manager.
            w = torch.rand([20], device=device, requires_grad=True)

            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x.sin().sum() + w.sum()

            backwards = self._spy_on_backward_generation()
            out = foo(torch.rand([20], device=device))
            # Lowered with the forward, before the forward's first call.
            self.assertEqual(backwards(), 1)
            out.backward()
            for _ in range(2):
                foo(torch.rand([20], device=device)).backward()

            self.assertEqual(w.grad, torch.full_like(w, 3))
            self.assertEqual(self.get_manager().new_graph_id().id, 1)
            self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)

        @torch._functorch.config.patch("enable_autograd_cache", True)
        @torch._inductor.config.patch("fx_graph_cache", True)
        @torch._inductor.config.patch("fx_graph_remote_cache", False)
        @torch._inductor.config.patch("graph_partition", True)
        # Currently fx graph cache is turned off for specialize_float=False
        @torch._dynamo.config.patch("specialize_float", True)
        def test_cache_hit_forward_with_skipped_backward(self, device):
            # An AOTAutogradCache hit post-compiles the backward with the forward,
            # before the forward's first call, under the default lazy lowering.
            w = torch.rand([20], device=device, requires_grad=True)

            def foo(x):
                return x.sin().sum() + w.sum()

            FxGraphCache.clear()
            AOTAutogradCache.clear()
            for hits in range(2):
                torch._dynamo.reset()
                counters.clear()
                compiled = torch.compile(foo, mode="reduce-overhead")
                for _ in range(3):
                    w.grad = None
                    compiled(torch.rand([20], device=device)).backward()
                    self.assertEqual(w.grad, torch.ones_like(w))
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], hits)
                # Before the fix the hit's post-compile raised, which the cache
                # caught as a bypass.
                self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)
                # The backward told the manager it ran: one graph, none pending.
                manager = self.get_manager()
                self.assertEqual(manager.new_graph_id().id, 1)
                self.assertFalse(manager.running_forwards_with_pending_backwards)

        @torch._inductor.config.patch("graph_partition", True)
        @torch._inductor.config.patch("triton.cudagraph_capture_sizes", (2,))
        def test_skipped_backward_of_a_forward_that_recorded_no_graph(self, device):
            # The forward has no int input, so capture sizes run it eagerly and
            # no manager exists when its kernel-free backward runs.
            w = torch.rand([20], device=device, requires_grad=True)

            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x.sin().sum() + w.sum()

            backwards = self._spy_on_backward_generation()
            for _ in range(3):
                foo(torch.rand([20], device=device)).backward()
            self.assertEqual(w.grad, torch.full_like(w, 3))
            self.assertEqual(backwards(), 1)
            self.assertIsNone(self.get_manager())

        @torch._inductor.config.patch("graph_partition", False)
        @torch._inductor.config.patch("triton.cudagraph_capture_sizes", (2,))
        def test_skipped_backward_without_partition_of_a_forward_without_graph(
            self, device
        ):
            # Lazily lowered, without partition: capture sizes run the forward
            # eagerly (no manager), and the backward's own fail reason takes
            # post-compile's skip branch, which wraps it to mark a manager.
            w = torch.rand([20], device=device, requires_grad=True)

            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return (x.sin() * w).sum()

            backwards = self._spy_on_backward_generation()
            for _ in range(3):
                x = torch.rand([20], device=device)
                out = foo(x)
                w.grad = None
                with config.patch(force_disable_cudagraph_TESTING_ONLY=True):
                    out.backward()
                self.assertEqual(w.grad, x.sin())
            self.assertEqual(backwards(), 1)
            self.assertIsNone(self.get_manager())

        # Under graph partition the backend ignores CPU ops when it checks for skips.
        @torch._inductor.config.patch("graph_partition", False)
        @torch._functorch.config.patch("force_non_lazy_backward_lowering", True)
        def test_cudagraphs_backend_with_eagerly_lowered_skipped_backward(self, device):
            # The backward round-trips through the CPU, so it runs without a CUDA
            # graph, and it is lowered before the forward creates the manager.
            class Double(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    return x * 2

                @staticmethod
                def backward(ctx, grad):
                    return grad.cpu().to(device) * 2

            def foo(x):
                return Double.apply(x).sin().sum()

            x = torch.rand([20], device=device, requires_grad=True)
            expected = 2 * torch.cos(2 * x.detach())
            compiled = torch.compile(foo, backend="cudagraphs")
            out = compiled(x)
            # The backward was skipped when it was lowered, with the forward.
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)
            out.backward()
            self.assertEqual(x.grad, expected)
            for _ in range(2):
                x.grad = None
                compiled(x).backward()
                self.assertEqual(x.grad, expected)
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)
            self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_forward_backward_not_called(self, device):
            # tests saved tensor is handled correctly
            def foo(x, y):
                x_out = x * x * x
                torch._dynamo.graph_break()
                y_out = y * y * y
                return x_out, y_out

            foo = torch.compile(foo, mode="reduce-overhead")

            for _ in range(3):
                inps = [
                    torch.rand([20, 20], requires_grad=True, device=device)
                    for _ in range(2)
                ]
                x_out, y_out = foo(inps[0], inps[1])
                x_out.sum().backward()

            self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)

            # we should not have cudagraph'd the y backward
            new_id = self.get_manager().new_graph_id().id
            self.assertEqual(new_id, 3)

        @requires_multigpu()
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_multiple_devices_msg(self):
            def foo(x, y):
                return (x + 1, y + 2)

            foo = torch.compile(foo, mode="reduce-overhead")
            for _ in range(3):
                foo(torch.ones([10], device=self.device_type), torch.ones([20]))

            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                for _ in range(3):
                    foo(
                        torch.ones([10], device=torch.device(self.device_type, 0)),
                        torch.ones([10], device=torch.device(self.device_type, 1)),
                    )

            FileCheck().check("skipping cudagraphs due to multiple devices").run(
                log_stream.getvalue()
            )
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)
            new_id = self.get_manager().new_graph_id().id
            self.assertEqual(new_id, 1)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_dynamic_shapes(self, device):
            def foo(x):
                return x + 1

            compiled_foo = torch.compile(foo, mode="reduce-overhead", fullgraph=True)

            for input_shape in range(1, 4):
                for _ in range(3):
                    compiled_foo(torch.randn(input_shape, device=device))

            # 3 cudagraphs for 3 input shapes
            self.assertEqual(self.get_manager().new_graph_id().id, 3)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_op_and_dynamic_shapes(self, device):
            def f(x, y):
                x1 = x + 1
                y1 = y + 1
                y_cpu = y1.cpu() + 1
                z = x @ y
                return x1 + y1 + z + y_cpu.to(device)

            f_compiled = torch.compile(f)
            x, y = torch.ones(3, 3, device=device), torch.randn(3, 3, device=device)
            for _ in range(3):
                compiled_out = f_compiled(x, y)
                self.assertEqual(compiled_out, f(x, y))

            x, y = torch.ones(4, 4, device=device), torch.randn(4, 4, device=device)
            for _ in range(3):
                compiled_out = f_compiled(x, y)
                self.assertEqual(compiled_out, f(x, y))

            # 4 cudagraphs, due to (2 dynamic shapes) x (2 graph partitions)
            self.assertEqual(self.get_manager().new_graph_id().id, 4)

        @config.patch(implicit_fallbacks=True)
        @config.patch("graph_partition", False)
        def test_skip_cudagraph_unsafe_ops(self, device):
            @torch.library.custom_op(
                "mylib::mysin",
                mutates_args=["out_list"],
                schema="(Tensor x, Tensor(a!)[]? out_list) -> Tensor",
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def mysin(x, out_list) -> torch.Tensor:
                r = x.sin()
                if out_list is not None:
                    out_list[0].copy_(r)
                return r

            @mysin.register_fake
            def _(x, out_list) -> torch.Tensor:
                return torch.empty_like(x)

            def fn(x):
                x = x * 3
                s = [torch.empty_like(x)]
                x = mysin(x, s)
                x = x / 3
                return x, s[0]

            x = torch.randn(3, requires_grad=False, device=device)
            expected = fn(x)
            compiled_f = torch.compile(fn, mode="reduce-overhead", fullgraph=True)

            log_stream, ctx = logs_to_string(
                "torch._inductor.cudagraph_utils", "cudagraphs"
            )
            with ctx():
                for _ in range(3):
                    result = compiled_f(x)
                    self.assertEqual(result, expected)

            FileCheck().check("incompatible op mylib.mysin.default").run(
                log_stream.getvalue()
            )
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 1)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_custom_op(self, device):
            @torch.library.custom_op(
                "mylib::movement",
                mutates_args=(),
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def movement(pic: torch.Tensor) -> torch.Tensor:
                img = pic.cpu()
                cropped_img = (img + 1) * 2
                return cropped_img.to(device) / 255.0

            @movement.register_fake
            def _(pic):
                return torch.empty_like(pic)

            @torch.library.custom_op(
                "mylib::modify",
                mutates_args=(),
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def modify(pic: torch.Tensor) -> torch.Tensor:
                pic1 = pic + 1
                pic1_cpu = (pic1.cpu() + 1) * 2
                return pic1_cpu.to(device) + pic

            @modify.register_fake
            def _(pic):
                return torch.empty_like(pic)

            @torch.library.custom_op("mylib::transform", mutates_args=())
            def transform(pic: torch.Tensor) -> torch.Tensor:
                return (pic + 1) * 2

            @transform.register_fake
            def _(pic):
                return torch.empty_like(pic)

            img = torch.randn(3, 64, 64, device=device)

            def f(img):
                x = (img + 10) * 2
                y = movement(x)
                z = y + 1
                u = transform(z)
                v = 2 * u + 1
                out = modify(v)
                return out + 1

            compiled_f = torch.compile(f, fullgraph=True)

            eager_out = f(img)
            compiled_out = compiled_f(img)

            self.assertEqual(eager_out, compiled_out)

            compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

            eager_out = f(img)

            for _ in range(3):
                compiled_out = compiled_f(img)
                self.assertEqual(eager_out, compiled_out)

            # splitting on 2 custom gives 3 cudagraphs
            self.assertEqual(self.get_manager().new_graph_id().id, 3)

        @config.patch(implicit_fallbacks=True)
        @config.patch("graph_partition", True)
        def test_graph_partition_custom_op_mutation(self, device):
            @torch.library.custom_op(
                "mylib::mysin",
                mutates_args=["out_list"],
                schema="(Tensor x, Tensor(a!)[]? out_list) -> Tensor",
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def mysin(x, out_list) -> torch.Tensor:
                r = x.sin()
                if out_list is not None:
                    out_list[0].copy_(r)
                return r

            @mysin.register_fake
            def _(x, out_list) -> torch.Tensor:
                return torch.empty_like(x)

            def fn(x):
                x = x * 3
                s = [torch.empty_like(x)]
                x = mysin(x, s)
                x = x / 3
                return x, s[0]

            x = torch.randn(3, requires_grad=False, device=device)
            expected = fn(x)
            compiled_f = torch.compile(fn, mode="reduce-overhead", fullgraph=True)
            for _ in range(3):
                result = compiled_f(x)
                self.assertEqual(result, expected)

            # splitting on 1 custom gives 2 cudagraphs
            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_custom_op_mutation_late_free(self, device):
            @torch.library.custom_op(
                "mylib::op1",
                mutates_args=["x"],
                schema="(Tensor(a!)?  x) -> (Tensor, Tensor)",
                device_types=self.device_type,
            )
            def op1(x) -> tuple[torch.Tensor, torch.Tensor]:
                x = x + 1
                return (x + 1, x + 2)

            @op1.register_fake
            def _(x) -> tuple[torch.Tensor, torch.Tensor]:
                return (torch.empty_like(x), torch.empty_like(x))

            @torch.library.custom_op(
                "mylib::cg_unsafe_op",
                mutates_args=[],
                schema="(Tensor x, Tensor y, Tensor x1, Tensor y1) -> Tensor",
                device_types=self.device_type,
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def cg_unsafe_op(x0, x1, y0, y1) -> torch.Tensor:
                return x0 + x1 + y0 + y1

            @cg_unsafe_op.register_fake
            def _(x0, x1, y0, y1) -> torch.Tensor:
                return torch.empty_like(x0)

            def f(x):
                x = x + 1
                x = op1(x)
                x0, x1 = x[0], x[1]
                y0 = x0 + 1
                y1 = x1 + 1
                y = cg_unsafe_op(x0, x1, y0, y1)
                z = y + x0 + x1
                z0, z1 = op1(z)
                z2 = z0 + z1
                res = cg_unsafe_op(z2, z2, y, y)
                return res

            x = torch.randn(2, 2, device=device)
            x_cloned = x.clone()
            eager_out = f(x)

            f_compiled = torch.compile(f, mode="reduce-overhead")

            for _ in range(5):
                compiled_out = f_compiled(x_cloned)
                self.assertEqual(eager_out, compiled_out)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_custom_op_dynamoc_shapes(self, device):
            @torch.library.custom_op(
                "mylib::movement",
                mutates_args=(),
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def movement(pic: torch.Tensor) -> torch.Tensor:
                img = pic.cpu()
                cropped_img = (img + 1) * 2
                return cropped_img.to(device) / 255.0

            @movement.register_fake
            def _(pic):
                return torch.empty_like(pic)

            def f(img):
                x = (img + 10) * 2
                y = movement(x)
                z = y + 1
                v = 2 * z + 1
                return v + 1

            compiled_f = torch.compile(f, fullgraph=True)

            compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

            def run(size):
                img = torch.randn(3, size, size, device=device)
                eager_out = f(img)
                for _ in range(3):
                    compiled_out = compiled_f(img)
                    self.assertEqual(eager_out, compiled_out)

            run(64)
            run(17)
            run(42)

            # 2 (from splitting on 1 custom op) x 3 (dynamic shapes) = 6
            self.assertEqual(self.get_manager().new_graph_id().id, 6)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_custom_op_no_split(self, device):
            @torch.library.custom_op(
                "mylib::modify",
                mutates_args=(),
            )
            def modify(x: torch.Tensor) -> torch.Tensor:
                return (x + 1) * 2

            @modify.register_fake
            def _(pic):
                return torch.empty_like(pic)

            def f(img):
                x = (img + 10) * 2
                y = modify(x)
                z = y + 1
                v = 2 * z + 1
                return v + 1

            compiled_f = torch.compile(f, fullgraph=True)

            compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

            def run(size):
                img = torch.randn(3, size, size, device=device)
                eager_out = f(img)
                for _ in range(3):
                    compiled_out = compiled_f(img)
                    self.assertEqual(eager_out, compiled_out)

            run(64)
            run(17)
            run(42)

            # 1 (from not splitting on custom op) x 3 (dynamic shapes) = 3
            self.assertEqual(self.get_manager().new_graph_id().id, 3)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_cpu_tensor_symints(self, device):
            def f(x, y):
                return x + 1, y + 1

            compiled_f = torch.compile(f, mode="reduce-overhead")

            def run(shape_x, shape_y):
                x = torch.randn(shape_x, device=device)
                y = torch.randn(shape_y, device="cpu")
                for _ in range(3):
                    compiled_f(x, y)

            # static shape. record a NEW cudagraph
            run(shape_x=(2, 3), shape_y=(4, 4))

            # shape_y becomes dynamic shape leading to a new dynamo graph.
            # This new dynamo graph forces a NEW cudagraph although tensor y is on cpu
            run(shape_x=(2, 3), shape_y=(5, 6))

            # tensor y is on cpu so NO new cudagraph is recorded
            run(shape_x=(2, 3), shape_y=(7, 8))

            # shape_x becomes dynamic shape, leading to a new dynamo graph
            # this new dynamo graph forces a NEW cudagraph
            run(shape_x=(3, 4), shape_y=(4, 4))

            # tensor y is on cpu so NO new cudagraph is recorded
            run(shape_x=(3, 4), shape_y=(10, 11))

            self.assertEqual(self.get_manager().new_graph_id().id, 3)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_reorder_cpu_and_gpu(self, device):
            def f(x_cuda, y_cpu, z_cuda, weight_cuda, weight_cpu):
                x_cuda0 = x_cuda + 1
                x_cuda1 = x_cuda0 @ weight_cuda
                x_cuda2 = 2 * (x_cuda1 + x_cuda)

                y_cpu0 = y_cpu + 1
                y_cpu1 = y_cpu0 @ weight_cpu

                z_cuda0 = z_cuda + 1
                z_cuda1 = z_cuda0 @ weight_cuda
                z_cuda2 = 2 * (z_cuda1 + z_cuda)

                return x_cuda2, y_cpu1, z_cuda2

            x_cuda = torch.randn(3, 3, device=device)
            y_cpu = torch.randn(3, 3, device="cpu")
            z_cuda = torch.randn(3, 3, device=device)
            weight_cuda = torch.randn(3, 3, device=device)
            weight_cpu = torch.randn(3, 3, device="cpu")

            eager_out = f(x_cuda, y_cpu, z_cuda, weight_cuda, weight_cpu)

            compiled_f = torch.compile(f, mode="reduce-overhead")
            for _ in range(3):
                compiled_out = compiled_f(
                    x_cuda, y_cpu, z_cuda, weight_cuda, weight_cpu
                )
                self.assertEqual(eager_out, compiled_out)

            # reorder merges ops on cuda into 1 graph partition
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_reorder_cpu_and_gpu_interleave(self, device):
            def f(x_cuda, y_cpu, z_cuda, bias_cuda, weight_cuda, weight_cpu):
                # partition 1 on cuda, no dependency
                x_cuda0 = x_cuda + 1
                x_cuda1 = x_cuda0 @ weight_cuda
                x_cuda2 = 2 * (x_cuda1 + bias_cuda)

                # partition 2 on cpu w/ dependency on partition 1
                y_cpu0 = y_cpu + 1
                x_cuda2_cpu = x_cuda2.cpu()  # adds dependency on gpu computations
                y_cpu1 = y_cpu0 @ weight_cpu + x_cuda2_cpu

                # partition 3 on cuda w/o dependency
                z_cuda0 = z_cuda + 1
                z_cuda1 = z_cuda0 @ weight_cuda
                z_cuda2 = 2 * (z_cuda1 + bias_cuda)

                # partition 4 on cpu w/o dependency
                y_cpu2 = y_cpu + 5
                y_cpu3 = y_cpu2 @ weight_cpu

                # partition 5 on cuda w/o dependency
                u_cuda0 = z_cuda + 3
                u_cuda1 = u_cuda0 @ weight_cuda
                u_cuda2 = 2 * (u_cuda1 + bias_cuda)

                return x_cuda2, y_cpu1, z_cuda2, y_cpu3, u_cuda2

            x_cuda = torch.randn(3, 3, device=device)
            y_cpu = torch.randn(3, 3, device="cpu")
            z_cuda = torch.randn(3, 3, device=device)
            # Keep the CUDA adds pointwise so this test continues to exercise
            # graph partition reordering instead of addmm fusion.
            bias_cuda = torch.randn(1, 3, device=device)
            weight_cuda = torch.randn(3, 3, device=device)
            weight_cpu = torch.randn(3, 3, device="cpu")

            eager_out = f(x_cuda, y_cpu, z_cuda, bias_cuda, weight_cuda, weight_cpu)

            compiled_f = torch.compile(f, mode="reduce-overhead")
            for _ in range(3):
                compiled_out = compiled_f(
                    x_cuda, y_cpu, z_cuda, bias_cuda, weight_cuda, weight_cpu
                )
                self.assertEqual(eager_out, compiled_out)

            # the optimal order is
            # [[partition 4 on cpu], [partition 1,3,5 on cuda], [partition 2 on cpu]]
            # since partition2 depends on partition1. So we have 1 cudagraph in total.
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_reorder_custom_op_with_no_dependency(self, device):
            # Two reasons for this:
            # 1. We want to reuse the same mask for many masked_fill calls
            # 2. Prevent inductor from fusing this op into other ops (e.g. masked_fill)
            #    so we can still reorder in scheduler
            @torch.library.custom_op(
                "mylib::create_mask",
                mutates_args=(),
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def create_mask(
                padded_size: int, original_size: int, device: torch.device
            ) -> torch.Tensor:
                mask = torch.zeros((padded_size,), dtype=torch.bool, device=device)
                mask[original_size:] = True
                return mask

            @create_mask.register_fake
            def _(padded_size, original_size, device):
                return torch.empty((padded_size,), dtype=torch.bool, device=device)

            def f(padded_tensor, original_tensor, weight):
                original_size = original_tensor.size()[0]
                padded_size = padded_tensor.size()[0]

                # element wise op so we don't care padding value
                padded_tensor = padded_tensor + 1
                padded_tensor = torch.nn.functional.relu(padded_tensor)

                # dot product requires padding with 0
                dot_res = padded_tensor.dot(weight)
                padded_tensor += dot_res

                # min requires padding with inf, so we create mask now
                mask = create_mask(padded_size, original_size, padded_tensor.device)
                min_res = torch.min(
                    torch.ops.aten.masked_fill(padded_tensor, mask, float("inf"))
                )

                # max requires padding with inf. we can reuse previous mask
                max_res = torch.max(
                    torch.ops.aten.masked_fill(padded_tensor, mask, -float("inf"))
                )

                return min_res + max_res + padded_tensor

            compiled_f = torch.compile(f, mode="reduce-overhead")

            def run(padded_size, original_size):
                padded_tensor = torch.randn(padded_size, device=device)
                padded_tensor[original_size:] = 0
                original_tensor = torch.randn(original_size, device="meta")

                weight = torch.randn(padded_size, device=device)
                eager_out = f(padded_tensor, original_tensor, weight)
                for _ in range(3):
                    compiled_out = compiled_f(padded_tensor, original_tensor, weight)
                    self.assertEqual(eager_out, compiled_out)

            # although custom op `create_mask` happens at the middle of function, reorder
            # moves it to the front so we only have 1 partition. This leads to 1 cudagraph
            run(8, 4)

            # recompilation leads to 1 NEW cudagraph
            run(8, 6)

            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_reorder_custom_op_with_no_dependency1(self, device):
            # wrap with custom op so this is not fused into other ops
            @torch.library.custom_op(
                "mylib::create_size_tensor",
                mutates_args=(),
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def create_size_tensor(
                tensor: torch.Tensor, device: torch.device
            ) -> torch.Tensor:
                size = tensor.size()[0]
                zero = torch.zeros((), device=device)
                return zero + size

            @create_size_tensor.register_fake
            def _(tensor, device):
                size = tensor.size()[0]
                zero = torch.zeros((), device=device, dtype=torch.int64)
                return zero + size

            def fill(
                padded_tensor: torch.Tensor, original_size: torch.Tensor, value
            ) -> torch.Tensor:
                padded_size = padded_tensor.size()[0]
                size_range = torch.arange(padded_size, device=padded_tensor.device)
                padded_tensor = torch.where(
                    size_range >= original_size, value, padded_tensor
                )
                return padded_tensor

            def f(padded_tensor, original_tensor, weight):
                # element wise op so we don't care padding value
                padded_tensor = padded_tensor + 1
                padded_tensor = torch.nn.functional.relu(padded_tensor)

                # dot product requires padding with 0
                dot_res = padded_tensor.dot(weight)
                padded_tensor += dot_res

                # min requires padding with inf, so we create mask now
                original_size_cuda = create_size_tensor(original_tensor, device)
                padded_tensor = fill(padded_tensor, original_size_cuda, float("inf"))
                min_res = torch.min(padded_tensor)

                # max requires padding with inf. we can reuse previous mask
                padded_tensor = fill(padded_tensor, original_size_cuda, -float("inf"))
                max_res = torch.max(padded_tensor)

                return min_res + max_res + padded_tensor

            compiled_f = torch.compile(f, mode="reduce-overhead")

            def run(padded_size, original_size):
                padded_tensor = torch.randn(padded_size, device=device)
                padded_tensor[original_size:] = 0
                original_tensor = torch.randn(original_size, device="meta")
                weight = torch.randn(padded_size, device=device)
                eager_out = f(padded_tensor, original_tensor, weight)
                for _ in range(3):
                    compiled_out = compiled_f(padded_tensor, original_tensor, weight)
                    if not torch.allclose(eager_out, compiled_out):
                        raise AssertionError

            # although custom op `create_mask` happens at the middle of function, reorder
            # moves it to the front so we only have 1 partition. This leads to 1 cudagraph
            run(8, 4)

            # recompilation leads to 1 NEW cudagraph
            run(8, 6)

            # reuse previous cudagraph
            run(8, 7)

            self.assertEqual(self.get_manager().new_graph_id().id, 2)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_simple(self, device):
            def f(x, y):
                x1 = x + 1
                y1 = y + 1
                y_cpu = y1.cpu() + 1
                z = x @ y
                return x1 + y1 + z + y_cpu.to(device)

            x, y = [torch.ones(2, 2, device=device) for _ in range(2)]
            x_cloned, y_cloned = [tmp.clone() for tmp in [x, y]]
            eager_out = f(x, y)

            f_compiled = torch.compile(f)
            compiled_out = f_compiled(x_cloned, y_cloned)
            self.assertEqual(eager_out, compiled_out)

            _, code = run_and_get_code(f_compiled, x_cloned, y_cloned)

            if not config.cpp_wrapper:
                FileCheck().check("def partition_0(args):").check(
                    "recursively_apply_fns = runner.recursively_apply_fns"
                ).run(code[0])

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_foreach_op(self, device):
            def fn(a0, a1):
                c = torch._foreach_abs([a0, a1])
                return torch.mul(c[0], a0)

            compiled_fn = torch.compile(fn)

            a0 = torch.randn(2, 3, device=device)
            a1 = torch.randn(2, 3, device=device)
            eager_out = fn(a0, a1)
            compiled_out = compiled_fn(a0, a1)
            self.assertEqual(eager_out, compiled_out)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_condition_op(self, device):
            def f(p, b):
                def true_fn(x):
                    return torch.cos(x)

                def false_fn(x):
                    return torch.sin(x)

                return torch.cond(p, true_fn, false_fn, [b])

            compiled_f = torch.compile(f)

            # static shape
            p = torch.tensor([True], device=device)
            a = torch.ones([2, 3], device=device)
            eager_out = f(p, a)
            compiled_out = compiled_f(p, a)
            self.assertEqual(eager_out, compiled_out)

            # dynamic shape with backed symint
            p = torch.tensor([True], device=device)
            a = torch.ones([4, 5], device=device)
            eager_out = f(p, a)
            compiled_out = compiled_f(p, a)
            self.assertEqual(eager_out, compiled_out)

        @torch._inductor.config.patch("graph_partition", True)
        @torch._dynamo.config.patch("capture_scalar_outputs", True)
        def test_graph_partition_unbacked_symint_multi_output_layout(self, device):
            def f(p, size_tensor):
                size_val = size_tensor.item()
                b = torch.ones([size_val, 3], device=device)

                def true_fn(x):
                    return torch.cos(x), torch.cos(x) + 1

                def false_fn(x):
                    return torch.sin(x), torch.sin(x) + 1

                cond_out = torch.cond(p, true_fn, false_fn, [b])
                return cond_out[0] + cond_out[1]

            compiled_f = torch.compile(f)
            p = torch.tensor([True], device=device)
            size_tensor = torch.tensor(2, device=device)
            eager_out = f(p, size_tensor)
            compiled_out = compiled_f(p, size_tensor)
            self.assertEqual(eager_out, compiled_out)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_symint(self, device):
            def f(x, y):
                x1 = x + 1
                y1 = y + 1
                y_cpu = y1.cpu() + 1
                z = x @ y
                return x1 + y1 + z + y_cpu.to(device)

            f_compiled = torch.compile(f)
            x, y = (
                torch.ones(3, 3, device=device),
                torch.randn(3, 3, device=device),
            )
            compiled_out = f_compiled(x, y)
            self.assertEqual(compiled_out, f(x, y))

            x, y = (
                torch.ones(4, 4, device=device),
                torch.randn(4, 4, device=device),
            )
            compiled_out = f_compiled(x, y)
            self.assertEqual(compiled_out, f(x, y))

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_symint_cat_backward(self, device):
            def f(x, w):
                y = torch.cat((x, x), dim=0)
                z = y @ w
                return z @ z.T

            compiled_f = torch.compile(f)

            for shape in (2, 3):
                torch.manual_seed(42)
                eager_x = torch.randn(shape, 2, device=device)
                eager_w = torch.randn(2, 2, device=device, requires_grad=True)
                torch.manual_seed(42)
                compiled_x = torch.randn(shape, 2, device=device)
                compiled_w = torch.randn(2, 2, device=device, requires_grad=True)

                f(eager_x, eager_w).sum().backward()
                compiled_f(compiled_x, compiled_w).sum().backward()
                self.assertEqual(eager_w.grad, compiled_w.grad)

        @dynamo_config.patch("capture_dynamic_output_shape_ops", True)
        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_symint_from_nested_indirect_indexing(self, device):
            def nested(x, repeats):
                rank = torch.arange(repeats.numel(), device=x.device)
                index = rank.repeat_interleave(repeats, dim=0)
                return torch.index_select(x, index=index, dim=0)

            example_inputs = (
                torch.randn((32, 64), device=device),
                repeats := torch.tensor([5, 10, 15], device=device),
            )
            torch._dynamo.mark_dynamic(repeats, 0)  # create backed symint

            nested_opt = torch.compile(nested, backend="inductor")

            expect = nested(*example_inputs)
            actual = nested_opt(*example_inputs)
            self.assertEqual(expect, actual)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_symint_from_mutation_index(self, device):
            x = torch.zeros(7, device=device)

            def fn(n, a):
                a[n] = -1
                return a

            opt_fn = torch.compile(fn, fullgraph=True)

            for n in range(2, x.shape[0]):
                opt_fn(n, x)
                self.assertEqual(x[n], -1)

            # Negative index triggers new compilation.
            opt_fn(-x.shape[0], x)

            self.assertEqual(x[0], -1)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_symint_in_scatter_index(self, device):
            # index_copy_ lowers to a Scatter that computes the write position
            # (`% size`) in its output_indexer. Once size is a dynamic int, the
            # cudagraph partition launching the scatter kernel must receive it
            # as an input.
            def fn(keys, new, offset, size):
                # clone so there is no input mutation, which would skip cudagraphs
                keys = keys.clone()
                slots = (torch.arange(new.shape[-2], device=device) + offset) % size
                keys.index_copy_(2, slots, new)
                return keys

            opt_fn = torch.compile(fn)
            offset = torch.tensor(3, device=device)
            # The second size recompiles with size as a dynamic int input; later
            # sizes reuse that graph and revisit a previously recorded size.
            for size in (8, 12, 16, 12):
                keys = torch.zeros(1, 2, size, 4, device=device)
                new = torch.randn(1, 2, 1, 4, device=device)
                expect = fn(keys, new, offset, size)
                for _ in range(3):
                    actual = opt_fn(keys, new, offset, size)
                self.assertEqual(expect, actual)
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

        @torch._inductor.config.patch("graph_partition", True)
        @parametrize("op", ("sort", "cummax", "bucketize"))
        def test_graph_partition_symint_in_kernel_args(self, device, op):
            # k is only used inside the kernel: as the length of the slice that
            # is indexed and then sorted/scanned, or of bucketize's boundaries.
            # The cudagraph partition launching the kernel must still receive it.
            base = torch.sort(torch.randn(32, device=device)).values

            def fn(x, idx, k):
                if op == "bucketize":
                    return torch.bucketize(x, base[:k])
                vals = base[:k][idx]
                if op == "sort":
                    return torch.sort(vals, stable=True).indices
                return torch.cummax(vals, dim=-1).indices

            opt_fn = torch.compile(fn)
            x = torch.randn(4, 16, device=device)
            idx = torch.randint(0, 4, (4, 16), device=device)
            # The second k recompiles with k as a dynamic int input.
            for k in (4, 6, 5):
                expect = fn(x, idx, k)
                for _ in range(3):
                    actual = opt_fn(x, idx, k)
                self.assertEqual(expect, actual)
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_unbacked_symint(self, device):
            def f(x, y):
                x1 = x + 1
                y1 = y + 1
                y_cpu = y1.cpu() + 1
                z = x @ y
                return x1 + y1 + z + y_cpu.to(device)

            f_compiled = torch.compile(f)
            x, y = (
                torch.ones(3, 3, device=device),
                torch.randn(3, 3, device=device),
            )

            torch._dynamo.decorators.mark_unbacked(x, 0)
            torch._dynamo.decorators.mark_unbacked(y, 1)

            compiled_out = f_compiled(x, y)
            eager_out = f(x, y)
            self.assertEqual(compiled_out, eager_out)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_dynamic_scalar_inputs(self, device):
            def f(x, y, integer):
                x1 = x + 1
                y1 = y + 1
                y_cpu = y1.cpu() + 1
                z = x @ y
                z += integer
                return x1 + y1 + z + y_cpu.to(device)

            f_compiled = torch.compile(f)
            x, y = (
                torch.ones(3, 3, device=device),
                torch.randn(3, 3, device=device),
            )

            torch._dynamo.decorators.mark_unbacked(x, 0)
            torch._dynamo.decorators.mark_unbacked(y, 1)

            compiled_out = f_compiled(x, y, 5)
            self.assertEqual(compiled_out, f(x, y, 5))

            compiled_out = f_compiled(x, y, 6)
            self.assertEqual(compiled_out, f(x, y, 6))

        @torch._inductor.config.patch("graph_partition", True)
        @torch._dynamo.config.patch("capture_scalar_outputs", True)
        def test_graph_partition_item(self, device):
            def f(x):
                y = x + 1
                scalar = y.item()
                return x + y + scalar

            compiled_f = torch.compile(f)
            compiled_out = compiled_f(torch.tensor(1, device=device))
            self.assertEqual(compiled_out, f(torch.tensor(1, device=device)))

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_buffer_reuse(self, device):
            def f(x, y):
                x1 = x + 1
                y1 = y + 1
                y_cpu = y1.cpu() + 1
                z = x1 + y1 + x @ y
                u = (y_cpu.to(device) + 2) @ y + 3
                u_cpu = u.cpu() + 2
                return z + u_cpu.to(device)

            x, y = [torch.ones(2, 2, device=device) for _ in range(2)]
            x_cloned, y_cloned = [tmp.clone() for tmp in [x, y]]
            eager_out = f(x, y)

            f_compiled = torch.compile(f)
            compiled_out = f_compiled(x_cloned, y_cloned)

            self.assertEqual(eager_out, compiled_out)

        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_fused_scheduler_node(self, device):
            def foo(x):
                x = x * 20
                x_alias = x[0]
                y = x * 10
                y_alias = y[0]
                torch._dynamo.graph_break()
                ind = torch.tensor(4, device=device)
                x_alias2 = x[ind:]
                y_alias2 = y[ind:]
                return x, x_alias, x_alias2, y_alias, y_alias2

            compiled_foo = torch.compile(foo)
            x = torch.rand([20, 20], device=device)

            eager_out = foo(x)
            compiled_out = compiled_foo(x)
            self.assertEqual(eager_out, compiled_out)

        # Use autotune_at_compile_time=True to test standalone_compile
        @parametrize("autotune_at_compile_time", [True, False])
        @config.patch("graph_partition", True)
        def test_graph_partition_kernel_reuse(self, device, autotune_at_compile_time):
            def foo(x):
                # partition 1
                x1 = x @ x
                y1 = x1 + 1
                z_cpu = y1.cpu() + 1
                # partition 2
                # partition 2 should reuse the fused triton kernel generated
                # in partition 1
                x2 = z_cpu.to(device) @ z_cpu.to(device)
                y2 = x2 + 1
                return y1, y2

            log_stream, ctx = logs_to_string("torch._inductor.codecache", "output_code")
            cfg = {"triton.autotune_at_compile_time": autotune_at_compile_time}
            with config.patch(cfg), ctx():
                compiled_foo = torch.compile(foo)
                x = torch.randn((20, 20), device=device)
                eager_out = foo(x)
                compiled_out, code = run_and_get_code(compiled_foo, x)
                self.assertEqual(eager_out, compiled_out)

            # Each kernel is defined once: partition 2 reuses partition 1's triton
            # kernel, and the module has no compile-time autotune block.
            module = code[0]
            self.assertNotIn("Compile-time auto-tuning block", module)
            self.assertEqual(module.count("def triton_poi_fused_add_"), 1)
            self.assertEqual(module.count("cpp_fused__to_copy_add_1 = "), 1)
            # The kernels of the root and of both partitions are tuned in one block,
            # which runs once.
            prefix = "Auto-tuning code written to "
            paths = [
                line.removeprefix(prefix)
                for line in log_stream.getvalue().splitlines()
                if line.startswith(prefix)
            ]
            self.assertEqual(len(paths), 1 if autotune_at_compile_time else 0, paths)
            for path in paths:
                with open(path) as f:
                    src = f.read()
                # The block reuses the kernel too, and tunes no CPU kernel.
                self.assertEqual(src.count("def triton_poi_fused_add_"), 1)
                self.assertNotIn("cpp_fused__to_copy_add_1", src)

        @unittest.skipUnless(
            config.graph_partition, "Test requires graph_partition to be enabled"
        )
        @config.patch("graph_partition", True)
        @skipIfRocm
        def test_graph_partition_user_defined_triton_kernel_reuse(self, device):
            from torch.testing._internal.triton_utils import add_kernel

            def foo(x, y):
                n_elements = 128
                BLOCK_SIZE = 16
                grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
                # partition 1
                output1 = torch.empty_like(x)
                add_kernel[grid](
                    x, y, output1, n_elements=n_elements, BLOCK_SIZE=BLOCK_SIZE
                )
                output1_cpu = output1.cpu() + 1
                # partition 2 should reuse the user-defined kernel
                x2 = output1_cpu.to(device)
                output2 = torch.empty_like(x)
                add_kernel[grid](
                    x2, y, output2, n_elements=n_elements, BLOCK_SIZE=BLOCK_SIZE
                )
                return output1, output2

            compiled_foo = torch.compile(foo)
            x = torch.randn(128, device=device)
            y = torch.randn(128, device=device)
            eager_out = foo(x, y)
            compiled_out, code = run_and_get_code(compiled_foo, x, y)
            self.assertEqual(eager_out, compiled_out)
            defs = re.findall(r"^def add_kernel\w*\(", code[0], re.MULTILINE)
            self.assertEqual(len(defs), 1, code[0])

        def test_meta_tensor(self, device):
            def foobar(x, y):
                return x * 2, y * 3

            foo_c = torch.compile(mode="reduce-overhead")(foobar)
            t = torch.empty((1, 16, 128, 128), device="meta")
            y = torch.rand([64], device=device)

            eager_out = foobar(t, y)

            for _ in range(3):
                compiled_out = foo_c(t, y)

            compiled_out = foo_c(t, y)
            self.assertEqual(eager_out, compiled_out)
            self.assertEqual(self.get_manager().new_graph_id().id, 1)

        @torch._inductor.config.patch("triton.cudagraph_capture_sizes", (2, 5, 7))
        def test_cudagraph_capture_sizes(self, device):
            def f(x):
                return x + 1

            f = torch.compile(f, mode="reduce-overhead")

            def run(shape):
                x = torch.randn((shape, 5), device=device)
                torch._dynamo.mark_dynamic(x, 0)
                for _ in range(3):
                    f(x)

            for i in range(1, 10):
                run(i)

            self.assertEqual(self.get_manager().new_graph_id().id, 3)

        @torch._inductor.config.patch(
            "triton.cudagraph_capture_sizes",
            (
                (2, 3),
                (4, 5),
                (6, 2),
                (7, 3),
            ),
        )
        def test_cudagraph_capture_sizes1(self, device):
            def f(x):
                return x + 1

            f = torch.compile(f, mode="reduce-overhead")

            def run(batch_size, seq_len, d):
                x = torch.randn((batch_size, seq_len, d), device=device)
                torch._dynamo.mark_dynamic(x, 0)
                torch._dynamo.mark_dynamic(x, 1)
                for _ in range(3):
                    f(x)

            for i in range(2, 10):
                for j in range(2, 10):
                    run(i, j, 8)

            self.assertEqual(self.get_manager().new_graph_id().id, 4)

        @torch._inductor.config.patch(
            "triton.cudagraph_capture_sizes",
            (
                (2, 3, 4),
                (4, 4, 3),
                (3, 4, 4),
                (4, 2, 3),
            ),
        )
        def test_cudagraph_capture_sizes2(self, device):
            def f(x):
                return x + 1

            f = torch.compile(f, mode="reduce-overhead")

            def run(batch_size, seq_len, d):
                x = torch.randn((batch_size, seq_len, d), device=device)
                torch._dynamo.mark_dynamic(x, 0)
                torch._dynamo.mark_dynamic(x, 1)
                torch._dynamo.mark_dynamic(x, 2)
                for _ in range(3):
                    f(x)

            for i in range(2, 5):
                for j in range(2, 5):
                    for k in range(2, 5):
                        run(i, j, k)

            self.assertEqual(self.get_manager().new_graph_id().id, 4)

        @torch._inductor.config.patch("triton.cudagraph_or_error", True)
        def test_cudagraph_or_error(self, device):
            def f(x):
                x.add_(1)
                return x

            f = torch.compile(f, mode="reduce-overhead")

            with self.assertRaises(RuntimeError):
                f(torch.tensor(1, device=device))

        @config.patch(implicit_fallbacks=True)
        @torch._inductor.config.patch("graph_partition", True)
        def test_graph_partition_input_layout_symints(self, device):
            """
            Test that partition functions receive symint args derived from input
            tensor layouts, even when the op's output shape is static.
            Regression test for symbol_inputs being silently dropped due to
            OrderedSet.union() (returns new set) instead of .update() (in-place).
            """

            @torch.library.custom_op(
                "mylib::identity_unsafe",
                mutates_args=(),
                tags=(torch._C.Tag.cudagraph_unsafe,),
            )
            def identity_unsafe(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            @identity_unsafe.register_fake
            def _identity_fake(x):
                return torch.empty_like(x)

            @torch.library.custom_op(
                "mylib::pad_to_fixed",
                mutates_args=(),
            )
            def pad_to_fixed(x: torch.Tensor) -> torch.Tensor:
                n = x.shape[0]
                result = torch.zeros(32, x.shape[1], device=x.device, dtype=x.dtype)
                result[:n] = x
                return result

            @pad_to_fixed.register_fake
            def _pad_fake(x):
                return torch.empty(32, x.shape[1], device=x.device, dtype=x.dtype)

            def f(x):
                y = torch.ops.mylib.identity_unsafe(x)
                z = torch.ops.mylib.pad_to_fixed(y)
                return z + 1

            compiled_f = torch.compile(f, mode="reduce-overhead")

            def run(n):
                x = torch.randn(n, 16, device=device)
                torch._dynamo.mark_dynamic(x, 0)
                eager_out = f(x)
                for _ in range(3):
                    compiled_out = compiled_f(x)
                    self.assertEqual(eager_out, compiled_out)

            run(20)
            run(10)
            run(25)

        def test_dealloc_handles_tensor_weakrefs_stack_traces_mismatch(self, device):
            """Verify dealloc_current_path_weakrefs handles tensor_weakrefs /
            stack_traces length mismatch without asserting.

            This injects the mismatch directly so the deallocation path is
            deterministic. The fix replaces the hard assert with a warning and
            relies on zip(), matching the existing defensive pattern for
            outputs_weakrefs in the same function.
            """

            @torch.compile(mode="reduce-overhead")
            def foo(x):
                return x + 1

            inp = torch.rand([4], device=device)

            # First call: warmup phase creates and runs a CUDAWarmupNode.
            torch.compiler.cudagraph_mark_step_begin()
            foo(inp)

            # Simulate the tensor_weakrefs / stack_traces length divergence.
            node = self.curr_node()
            self.assertEqual(len(node.tensor_weakrefs), len(node.stack_traces))
            node.tensor_weakrefs.append(None)

            # Second call: transitions warmup -> recording, which invokes
            # try_end_curr_warmup -> dealloc_current_path_weakrefs.
            # cudagraph_mark_step_begin ensures can_start_new_generation()
            # returns True so dealloc is actually called.
            # Without the fix, this would hit:
            #   assert len(node.tensor_weakrefs) == len(node.stack_traces)
            # With the fix, zip() safely truncates to the shorter list.
            torch.compiler.cudagraph_mark_step_begin()
            foo(inp)

        @torch._inductor.config.patch("triton.skip_cudagraph_warmup", True)
        def test_opaque_value_input_cudagraph(self, device):
            """Opaque reference-type objects (e.g. DeviceMesh, ProcessGroup)
            passed alongside tensors must be marked "static" so they are
            excluded from the tensor-copy path (non_static_input_idx).
            "Static" here just means "don't copy as a tensor", not that
            the object is semantically immutable."""

            sf = _CudagraphTestScaleFactor(3.0)

            def foo(args):
                obj = args[0]
                x = args[1]
                args.clear()
                return (x * obj.factor,)

            inp = torch.rand([4], device=device)
            foo_cg = self.cudagraphify_impl(foo, [sf, inp], ())
            result = foo_cg([sf, inp])
            self.assertEqual(result[0], inp * 3.0)

            result2 = foo_cg([sf, inp])
            self.assertEqual(result2[0], inp * 3.0)

    class TestCUDAGraphPolicy(TestCase):
        def setUp(self):
            super().setUp()
            counters.clear()
            self._stack = contextlib.ExitStack()
            self._stack.enter_context(
                config.patch(
                    {
                        "triton.cudagraphs": True,
                        "triton.cudagraph_trees": True,
                    }
                )
            )
            torch._dynamo.reset()

        def tearDown(self):
            super().tearDown()
            torch._dynamo.reset()
            self._stack.close()

        def test_policy_cudagraphify_called(self, device):
            """Custom policy's cudagraphify is called instead of the default."""
            from torch._inductor.cudagraph_utils import CUDAGraphPolicy

            calls = []

            class RecordingPolicy(CUDAGraphPolicy):
                def cudagraphify(self, model, inputs, static_input_idxs, **kwargs):
                    calls.append(
                        {
                            "static_input_idxs": static_input_idxs,
                            "device_index": kwargs.get("device_index"),
                        }
                    )
                    return model

            def foo(x):
                return x * x + 1

            with config.patch("cudagraph_policy", RecordingPolicy()):
                compiled = torch.compile(foo)
                x = torch.randn(4, device=device)
                compiled(x)
                compiled(x)

            self.assertGreater(len(calls), 0)

        def test_should_wrap_false_skips_cudagraph(self, device):
            """When should_wrap returns False, cudagraph wrapping is skipped."""
            from torch._inductor.cudagraph_utils import CUDAGraphPolicy

            class NoWrapPolicy(CUDAGraphPolicy):
                def should_wrap(self, compiled_graph):
                    return False

            def foo(x):
                return x + 1

            with config.patch("cudagraph_policy", NoWrapPolicy()):
                compiled = torch.compile(foo)
                x = torch.randn(4, device=device)
                result = compiled(x)
                result = compiled(x)

            self.assertEqual(result, x + 1)
            self.assertGreater(counters["inductor"]["cudagraph_skips"], 0)

        def test_wrap_output_called(self, device):
            """Policy's wrap_output is called in BundledOutputCodeLoadable."""
            from torch._inductor.cudagraph_utils import CUDAGraphPolicy

            wrapped = []

            class WrapPolicy(CUDAGraphPolicy):
                def wrap_output(self, output_code):
                    wrapped.append(type(output_code).__name__)
                    return output_code

            def foo(x):
                return x * 2

            with config.patch("cudagraph_policy", WrapPolicy()):
                compiled = torch.compile(foo)
                x = torch.randn(4, device=device)
                result = compiled(x)
                result = compiled(x)

            self.assertEqual(result, x * 2)
            self.assertGreater(len(wrapped), 0)
            self.assertIn("CompiledFxGraph", wrapped)

        def test_default_policy_matches_builtin(self, device):
            """Default CUDAGraphPolicy produces same results as no policy."""
            from torch._inductor.cudagraph_utils import CUDAGraphPolicy

            def foo(x):
                return x * x + x

            x = torch.randn(4, device=device)

            compiled_default = torch.compile(foo)
            ref = compiled_default(x)
            ref = compiled_default(x)

            torch._dynamo.reset()

            with config.patch("cudagraph_policy", CUDAGraphPolicy()):
                compiled_policy = torch.compile(foo)
                out = compiled_policy(x)
                out = compiled_policy(x)

            self.assertEqual(ref, out)

        @torch._inductor.config.patch("graph_partition", True)
        def test_default_policy_matches_builtin_partition(self, device):
            """Default CUDAGraphPolicy matches builtin when graph_partition=True."""
            from torch._inductor.cudagraph_utils import CUDAGraphPolicy

            def foo(x):
                return x * x + x

            x = torch.randn(4, device=device)

            compiled_default = torch.compile(foo)
            ref = compiled_default(x)
            ref = compiled_default(x)

            torch._dynamo.reset()

            with config.patch("cudagraph_policy", CUDAGraphPolicy()):
                compiled_policy = torch.compile(foo)
                out = compiled_policy(x)
                out = compiled_policy(x)

            self.assertEqual(ref, out)

        @torch._inductor.config.patch("graph_partition", True)
        def test_policy_cudagraphify_partition(self, device):
            """Custom policy's cudagraphify is called when graph_partition is enabled."""
            from torch._inductor.cudagraph_utils import CUDAGraphPolicy

            calls = []

            class RecordingPolicy(CUDAGraphPolicy):
                def cudagraphify(self, model, inputs, static_input_idxs, **kwargs):
                    calls.append(
                        {
                            "static_input_idxs": static_input_idxs,
                            "device_index": kwargs.get("device_index"),
                        }
                    )
                    return model

            def foo(x):
                return x * x + 1

            with config.patch("cudagraph_policy", RecordingPolicy()):
                compiled = torch.compile(foo)
                x = torch.randn(4, device=device)
                compiled(x)
                compiled(x)

            self.assertGreater(len(calls), 0)

        def test_should_wrap_false_with_wrap_output(self, device):
            """should_wrap=False skips inner wrapping; wrap_output does outer wrapping."""
            from torch._inductor.cudagraph_utils import CUDAGraphPolicy

            wrap_calls = []

            class OuterOnlyPolicy(CUDAGraphPolicy):
                def should_wrap(self, compiled_graph):
                    return False

                def wrap_output(self, output_code):
                    wrap_calls.append(type(output_code).__name__)
                    return output_code

            def foo(x):
                return x * x + 1

            with config.patch("cudagraph_policy", OuterOnlyPolicy()):
                compiled = torch.compile(foo)
                x = torch.randn(4, device=device)
                result = compiled(x)
                result = compiled(x)

            self.assertEqual(result, x * x + 1)
            self.assertGreater(counters["inductor"]["cudagraph_skips"], 0)
            self.assertGreater(len(wrap_calls), 0)

    class TestSAC(TestCase):
        def _make_observer_mode(self):
            class ObserverMode(TorchDispatchMode):
                def __init__(self):
                    super().__init__()
                    self.curr_run = 0
                    self.op_outputs = defaultdict(list)

                def __torch_dispatch__(
                    self,
                    func: OpOverload,
                    types: Sequence[type],
                    args: Sequence[object] = (),
                    kwargs: Mapping[str, object] = immutable_dict(),
                ) -> object:
                    return func(*args, **kwargs)

            return ObserverMode

        def test_simple(self, device):
            from torch._prims.rng_prims import graphsafe_run_with_rng_state

            ObserverMode = self._make_observer_mode()

            @graphsafe_run_with_rng_state.py_impl(ObserverMode)
            def _(mode, op, *args, **kwargs):
                with no_dispatch():
                    out = graphsafe_run_with_rng_state(op, *args, **kwargs)

                mode.op_outputs[op].append(out)
                return out

            obs = ObserverMode()

            x = torch.randn(4, 4, device=device, requires_grad=True)
            y = torch.randn(4, 4, device=device, requires_grad=True)

            for _ in range(2):
                torch._dynamo.reset()

                def gn(x, y):
                    return torch.sigmoid(torch.rand_like(x) * y) * x

                def fn(x, y):
                    x = torch.sin(x)
                    x = torch.utils.checkpoint.checkpoint(gn, x, y, use_reentrant=True)
                    x = torch.sin(x)
                    return x

                aot_eager_decomp_partition = functools.partial(
                    aot_eager_decomp_partition_with_mode, mode=obs
                )

                fn = torch.compile(fn, backend=aot_eager_decomp_partition)

                fn(x, y).sum().backward()

            self.assertEqual(len(obs.op_outputs[aten.rand.default]), 4)
            for i in range(2):
                self.assertEqual(
                    obs.op_outputs[aten.rand.default][0 + 2 * i],
                    obs.op_outputs[aten.rand.default][1 + 2 * i],
                )
            self.assertNotEqual(
                obs.op_outputs[aten.rand.default][0],
                obs.op_outputs[aten.rand.default][2],
            )

        def test_cudagraph_uneven_forward_backward(self, device):
            # torch.compile cudagraphs are difficult to test
            # the rng updating bc is sensitive to duration of pending backwards, etc.
            # this is a short repro to mimic the runtime wrappers integration
            # and show that updating the backward rng state with cudagraphs works:
            def forward():
                state = torch.get_device_module(device).get_rng_state()
                perm = torch.randperm(10, device=device)
                return state, perm

            def backward(rng_state):
                current_state = torch.get_device_module(device).get_rng_state()
                torch.get_device_module(device).set_rng_state(rng_state.cpu())
                perm = torch.randperm(10, device=device)
                torch.get_device_module(device).set_rng_state(current_state)
                return perm

            def normal_test():
                state, perm = forward()
                repro_perm = backward(state)
                return perm, repro_perm

            def graphsafe_forward():
                perm = torch.randperm(10, device=device)
                return perm

            def graphsafe_backward(generator, new_state):
                current_state = generator.graphsafe_get_state()
                generator.graphsafe_set_state(new_state)
                perm = torch.randperm(10, device=device)
                generator.graphsafe_set_state(current_state)
                return perm

            def graph_test(generator, capture_cuda_graph):
                if capture_cuda_graph:
                    graph = (
                        torch.cuda.CUDAGraph()
                        if self.device_type == "cuda"
                        else torch.xpu.XPUGraph()
                    )

                # state should be cloned before the graph
                old_state = generator.graphsafe_get_state()
                new_state = old_state.clone_state()

                if capture_cuda_graph:
                    # only capturing the backward
                    with torch.get_device_module(device).graph(graph):
                        repro_perm = graphsafe_backward(generator, new_state)

                # some number of uneven forwards
                graphsafe_forward()
                graphsafe_forward()
                graphsafe_forward()

                # state prior to rng invocation
                state = generator.get_state()
                perm = graphsafe_forward()

                new_state.set_state(state)

                if capture_cuda_graph:
                    graph.replay()
                else:
                    repro_perm = graphsafe_backward(generator, new_state)

                return perm, repro_perm

            self.assertEqual(*normal_test())
            generator = torch.get_device_module(device).default_generators[0]
            self.assertEqual(*graph_test(generator, capture_cuda_graph=False))
            self.assertEqual(*graph_test(generator, capture_cuda_graph=True))

        def test_cpu_and_cuda_rng(self, device):
            ObserverMode = self._make_observer_mode()
            from torch._prims.rng_prims import (
                graphsafe_run_with_rng_state,
                run_and_save_rng_state,
                run_with_rng_state,
            )

            for hop in [
                graphsafe_run_with_rng_state,
                run_and_save_rng_state,
                run_with_rng_state,
            ]:

                def make_impl(hop):
                    @hop.py_impl(ObserverMode)
                    def _(mode, *args, **kwargs):
                        with no_dispatch():
                            out = hop(*args, **kwargs)

                        op = None
                        for inp in itertools.chain(args, kwargs.values()):
                            if isinstance(inp, torch._ops.OpOverload):
                                op = inp
                                break
                        assert op is not None  # noqa: S101
                        if hop is run_and_save_rng_state:
                            mode.op_outputs[op].append(out[1])
                        else:
                            mode.op_outputs[op].append(out)
                        return out

                make_impl(hop)

            obs = ObserverMode()

            def gn(x, y):
                return torch.sigmoid(torch.rand_like(x) * y) * x

            def gn2(x):
                return x * torch.randperm(x.numel(), device=x.device).reshape(x.shape)

            def fn(x, y, z):
                x = torch.sin(x)
                x = torch.utils.checkpoint.checkpoint(gn, x, y, use_reentrant=True)
                x = torch.sin(x)
                z = torch.utils.checkpoint.checkpoint(gn2, z, use_reentrant=True)
                return x * z.to(device)

            aot_eager_decomp_partition = functools.partial(
                aot_eager_decomp_partition_with_mode, mode=obs
            )

            fn = torch.compile(fn, backend=aot_eager_decomp_partition)

            x = torch.randn(4, 4, device=device, requires_grad=True)
            y = torch.randn(4, 4, device=device, requires_grad=True)
            z = torch.randn(4, 4, requires_grad=True)

            fn(x, y, z).sum().backward()
            for op in [aten.rand.default, aten.randperm.default]:
                self.assertEqual(len(obs.op_outputs[op]), 2)
                self.assertEqual(
                    obs.op_outputs[op][0],
                    obs.op_outputs[op][1],
                )
                self.assertEqual(
                    obs.op_outputs[op][0].device.type,
                    "cpu" if op == aten.randperm.default else self.device_type,
                )

        @parametrize("order", (list(itertools.permutations([0, 1, 2]))))
        def test_uneven_forward_backward(self, device, order):
            ObserverMode = self._make_observer_mode()
            from torch._prims.rng_prims import graphsafe_run_with_rng_state

            @graphsafe_run_with_rng_state.py_impl(ObserverMode)
            def _(mode, op, *args, **kwargs):
                with no_dispatch():
                    out = graphsafe_run_with_rng_state(op, *args, **kwargs)

                mode.op_outputs[(mode.curr_run, op)].append(out)
                return out

            obs = ObserverMode()

            def gn(x, y):
                return torch.sigmoid(torch.rand_like(x) * y) * x

            def gn2(x):
                return x * torch.randperm(x.numel(), device=x.device).reshape(x.shape)

            def fn(x, y):
                x = torch.sin(x)
                x = torch.utils.checkpoint.checkpoint(gn, x, y, use_reentrant=True)
                x = torch.sin(x)
                x = torch.utils.checkpoint.checkpoint(gn2, x, use_reentrant=True)
                return x

            aot_eager_decomp_partition = functools.partial(
                aot_eager_decomp_partition_with_mode, mode=obs
            )

            fn_c = torch.compile(fn, backend=aot_eager_decomp_partition)

            torch.manual_seed(0)
            outs = []
            for i in range(len(order)):
                obs.curr_run = i
                x = torch.randn(4, 4, device=device, requires_grad=True)
                y = torch.randn(4, 4, device=device, requires_grad=True)
                outs.append(fn_c(x, y))

            for idx in order:
                obs.curr_run = idx
                outs[idx].sum().backward()

            for run in range(len(order)):
                for op in (aten.rand.default, aten.randperm.default):
                    self.assertEqual(len(obs.op_outputs[(run, op)]), 2)
                    self.assertEqual(
                        obs.op_outputs[(run, op)][0],
                        obs.op_outputs[(run, op)][1],
                    )
                    if run != 0:
                        self.assertNotEqual(
                            obs.op_outputs[(run - 1, op)][0],
                            obs.op_outputs[(run, op)][0],
                        )

        @config.patch(fallback_random=True)
        @config.patch("test_configs.graphsafe_rng_func_ignores_fallback_random", True)
        def _test_cudagraphs_aot_eager_compat_equal(self, device):
            if self.device_type == "xpu":
                self.skipTest("XPUGraph needs an updated RNG implementation")

            def gn(x, y):
                # Graphsafe RNG functionalization gives each recomputed RNG op its own state.
                for _ in range(9):
                    x = torch.sigmoid(torch.rand_like(x) * y) * x
                return x

            def fn(x, y):
                x = torch.sin(x)
                x = torch.utils.checkpoint.checkpoint(gn, x, y, use_reentrant=True)
                x = torch.sin(x)
                return x

            outs = []
            grads = []

            outs2 = []
            grads2 = []

            compile_fns = [
                lambda fn: torch.compile(fn, backend="aot_eager_decomp_partition"),
                lambda fn: torch.compile(fn, mode="reduce-overhead"),
            ]
            for i, compile_fn in enumerate(compile_fns):
                torch.manual_seed(0)
                for _ in range(3):
                    x = torch.randn(4, 4, device=device, requires_grad=True)
                    y = torch.randn(4, 4, device=device, requires_grad=True)

                    out = compile_fn(fn)(x, y)
                    torch.get_device_module(device).synchronize()
                    out.sum().backward()
                    if i == 0:
                        outs.append(out.clone())
                        grads.append((x.grad.clone(), y.grad.clone()))
                    else:
                        outs2.append(out.clone())
                        grads2.append((x.grad.clone(), y.grad.clone()))

            self.assertEqual(outs, outs2)
            self.assertEqual(grads, grads2)
            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

        def test_cudagraphs_aot_eager_compat_equal(self, device):
            self._test_cudagraphs_aot_eager_compat_equal(
                torch.device(f"{torch.device(device).type}:0")
            )

        @requires_multigpu()
        def test_cudagraphs_aot_eager_compat_equal_device_one(self):
            device = torch.device(self.device_type, 1)
            self._test_cudagraphs_aot_eager_compat_equal(device)

        @config.patch(graph_partition=True)
        def test_graph_partition_cudagraphs_aot_eager_compat_equal(self, device):
            self._test_cudagraphs_aot_eager_compat_equal(
                torch.device(f"{torch.device(device).type}:0")
            )

        @requires_multigpu()
        def test_multi_device(self):
            def gn(x, y):
                return torch.sigmoid(torch.rand_like(x) * y) * x

            def fn(x, y):
                x = torch.sin(x)
                x = torch.utils.checkpoint.checkpoint(gn, x, y, use_reentrant=True)
                x = torch.sin(x)
                return x

            def multi_fn(x, y, a, b):
                return fn(x, y), fn(a, b)

            device0 = torch.device(self.device_type, 0)
            device1 = torch.device(self.device_type, 1)
            x = torch.randn(4, 4, device=device0, requires_grad=True)
            y = torch.randn(4, 4, device=device0, requires_grad=True)

            a = torch.randn(4, 4, device=device1, requires_grad=True)
            b = torch.randn(4, 4, device=device1, requires_grad=True)

            # No errors. TODO - get graphs from logging, couldn't figure out how
            multi_fn_c = torch.compile(multi_fn, backend="aot_eager_decomp_partition")

            out = multi_fn_c(x, y, a, b)
            out[0].sum().backward()

        def test_retain_graph(self, device):
            ObserverMode = self._make_observer_mode()
            from torch._prims.rng_prims import graphsafe_run_with_rng_state

            @graphsafe_run_with_rng_state.py_impl(ObserverMode)
            def _(mode, op, *args, **kwargs):
                with no_dispatch():
                    out = graphsafe_run_with_rng_state(op, *args, **kwargs)

                mode.op_outputs[op].append(out)
                return out

            obs = ObserverMode()

            def gn(x, y):
                return torch.sigmoid(torch.rand_like(x) * y) * x

            def fn(x, y):
                x = torch.sin(x)
                x = torch.utils.checkpoint.checkpoint(gn, x, y, use_reentrant=True)
                x = torch.sin(x)
                return x

            x = torch.randn(4, 4, device=device, requires_grad=True)
            y = torch.randn(4, 4, device=device, requires_grad=True)

            aot_eager_decomp_partition = functools.partial(
                aot_eager_decomp_partition_with_mode, mode=obs
            )

            fn = torch.compile(fn, backend=aot_eager_decomp_partition)

            out = fn(x, y).sum()
            out.backward(retain_graph=True)
            out.backward()
            self.assertEqual(len(obs.op_outputs[aten.rand.default]), 3)
            self.assertEqual(
                obs.op_outputs[aten.rand.default][0],
                obs.op_outputs[aten.rand.default][1],
            )
            self.assertEqual(
                obs.op_outputs[aten.rand.default][1],
                obs.op_outputs[aten.rand.default][2],
            )

    instantiate_device_type_tests(
        CudaGraphTreeTests, globals(), only_for=("cuda", "xpu"), allow_xpu=True
    )
    instantiate_device_type_tests(
        TestCUDAGraphPolicy, globals(), only_for=("cuda", "xpu"), allow_xpu=True
    )
    instantiate_device_type_tests(
        TestSAC, globals(), only_for=("cuda", "xpu"), allow_xpu=True
    )

    # OpInfo-based test for index/scatter ops with cudagraphs
    from torch.testing._internal.common_device_type import DeviceTypeTestBase, ops
    from torch.testing._internal.common_methods_invocations import op_db

    # Ops that involve indexing/scattering that we want to test with cudagraphs
    INDEXING_OPS = (
        "index_put",
        "index_add",
        "index_copy",
        "index_fill",
        "scatter",
    )

    indexing_op_db = [
        op for op in op_db if any(idx_op in op.name for idx_op in INDEXING_OPS)
    ]

    class TestCudagraphIndexingOps(DeviceTypeTestBase):
        """
        Test that index/scatter ops work correctly with cudagraphs.
        These ops should either:
        1. Work correctly with cudagraph capture, or
        2. Properly skip cudagraphs (e.g., for boolean indices)
        """

        @ops(
            indexing_op_db,
            allowed_dtypes=(torch.float32,),
        )
        @torch._inductor.config.patch("triton.cudagraphs", True)
        def test_cudagraph_indexing_ops(self, device, dtype, op):
            for deterministic in [False, True]:
                torch._dynamo.reset()

                samples = op.sample_inputs(device, dtype, requires_grad=False)
                sample = next(iter(samples))

                def fn(input, *args, **kwargs):
                    return op.op(input, *args, **kwargs)

                old_deterministic = torch.are_deterministic_algorithms_enabled()
                try:
                    torch.use_deterministic_algorithms(deterministic)

                    # Run eager first - skip if eager fails (pre-existing issue)
                    try:
                        input_clone = sample.input.clone()
                        expected = fn(input_clone, *sample.args, **sample.kwargs)
                    except Exception as e:
                        continue  # Skip this deterministic setting if eager fails

                    compiled_fn = torch.compile(fn, mode="reduce-overhead")

                    # Run multiple times to trigger cudagraph recording
                    for _ in range(3):
                        input_clone = sample.input.clone()
                        result = compiled_fn(input_clone, *sample.args, **sample.kwargs)

                    self.assertEqual(result, expected)
                finally:
                    torch.use_deterministic_algorithms(old_deterministic)

    instantiate_device_type_tests(
        TestCudagraphIndexingOps, globals(), only_for=("cuda", "xpu"), allow_xpu=True
    )


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if not TEST_CUDA_GRAPH and not TEST_XPU:
        sys.exit(0)

    if HAS_CUDA_AND_TRITON or HAS_XPU_AND_TRITON:
        run_tests(needs="filelock")
