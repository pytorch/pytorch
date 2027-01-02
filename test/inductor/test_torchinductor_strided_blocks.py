# Owner(s): ["module: inductor"]
# ruff: noqa: F841
import contextlib
import dataclasses
import functools
import importlib
import math
import re
import unittest
from collections.abc import Callable
from typing import Any
from unittest import mock

import sympy

import torch
import torch.utils._pytree as pytree
from torch._dynamo.debug_utils import InputReader
from torch._dynamo.utils import counters
from torch._inductor import config, ir, metrics
from torch._inductor.choices import InductorChoices
from torch._inductor.codegen.simd import SIMDScheduling
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import (
    FixedTritonConfig,
    TritonKernel,
    TritonScheduling,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.runtime.hints import (
    DeviceProperties,
    ReductionHint,
    TRITON_MAX_BLOCK,
)
from torch._inductor.runtime.runtime_utils import get_max_y_grid, is_power_of_2
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import SM100OrLater, SM90OrLater
from torch.testing._internal.common_device_type import largeTensorTest
from torch.testing._internal.common_utils import (
    decorateIf,
    DeterministicGuard,
    instantiate_parametrized_tests,
    MI200_ARCH,
    NAVI_ARCH,
    parametrize,
    skipIfRocmArch,
    subtest,
)
from torch.testing._internal.inductor_utils import (
    dummy_graph,
    GPU_TYPE,
    HAS_GPU,
    platform_supports_tensor_descriptor,
    requires_block_ptr,
    requires_gpu,
    skip_windows_ci,
    TRITON_HAS_CPU,
)
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._triton import has_triton_stable_tma_api


try:
    from . import test_torchinductor
except ImportError:
    import test_torchinductor


skip_windows_ci(__name__, __file__)

importlib.import_module("filelock")

max_block: int = TRITON_MAX_BLOCK["X"]


def _get_no_split_threshold() -> int:
    if torch.cuda.is_available():
        props = DeviceProperties.create(
            torch.device("cuda", torch.cuda.current_device())
        )
        # These tests reduce the whole view to one output, so xnumel is 1.
        return V.choices._inner_reduction_no_split_threshold(
            props, xnumel=1, num_sm=props.multi_processor_count
        )
    return 8192


def tma_xfail(*args, cpu=False, extra_decorators=None):
    """Mark a subtest as expected to fail with TMA tensor descriptors.

    TMA restrictions (see Note: TMA API Restrictions in config.py):
      R1: innermost stride must be 1
      R2: outer strides must be 16-byte aligned
      R3: innermost dimension must load at least 16 bytes
    """
    decorators = [xfail_if_cuda_tensor_descriptor]
    if cpu:
        decorators.append(xfail_if_cpu_tensor_descriptor)
    if extra_decorators:
        decorators += list(extra_decorators)
    return subtest(arg_values=args, decorators=decorators)


# Config shortcuts
tiled_reduction_config = {
    "triton.prefer_nd_tiling": True,
    "triton.tile_reductions": True,
}


def xfail_if_cpu_tensor_descriptor(fn):
    fn._expected_failure_cpu_tensor_descriptor = True
    return fn


def xfail_if_cuda_tensor_descriptor(fn):
    fn._expected_failure_cuda_tensor_descriptor = True
    return fn


# These xfails are due to restrictions shared by the CPU and CUDA tensor descriptor paths.
def xfail_if_tensor_descriptor(fn):
    fn._expected_failure_cpu_tensor_descriptor = True
    fn._expected_failure_cuda_tensor_descriptor = True
    return fn


def _reduce(t: torch.Tensor, op: Callable[..., Any], dim: Any) -> torch.Tensor:
    return op(t) if dim is None else op(t, dim)


def _grid_split_prod_input(device):
    x = torch.ones(8, 100008, device=device)
    x[:, ::1024] = 2
    return x


def _grid_split_bool_input(device, value):
    x = torch.full((8, 100008), value, device=device, dtype=torch.bool)
    rows = torch.arange(7, device=device)
    x[rows, rows * (x.shape[1] - 1) // 6] = not value
    return x


def _grid_split_mean_input(device):
    x = torch.linspace(1, 2, 100008, device=device).square()
    return x.repeat(8, 1)


def _grid_split_semantics_subtests() -> list[Any]:
    cases = [
        subtest(
            (
                functools.partial(_reduce, op=op, dim=1),
                make_input,
                atol,
                rtol,
            ),
            name=name,
        )
        for name, (op, make_input, atol, rtol) in {
            "sum": (
                torch.Tensor.sum,
                lambda device: torch.randn(8, 100008, device=device),
                1e-2,
                1e-2,
            ),
            "amax": (
                torch.Tensor.amax,
                lambda device: torch.randn(8, 100008, device=device),
                0,
                0,
            ),
            "amin": (
                torch.Tensor.amin,
                lambda device: torch.randn(8, 100008, device=device),
                0,
                0,
            ),
            "prod": (torch.Tensor.prod, _grid_split_prod_input, 0, 0),
            "mean": (
                torch.Tensor.mean,
                _grid_split_mean_input,
                1e-6,
                1e-5,
            ),
        }.items()
    ]
    cases.extend(
        [
            subtest(
                (
                    lambda t: t.amax(dim=1),
                    lambda device: -torch.rand(8, 100008, device=device) - 1,
                    0,
                    0,
                ),
                name="amax_all_negative",
            ),
            subtest(
                (
                    lambda t: t.amin(dim=1),
                    lambda device: torch.rand(8, 100008, device=device) + 1,
                    0,
                    0,
                ),
                name="amin_all_positive",
            ),
            subtest(
                (
                    lambda t: t.prod(dim=1),
                    lambda device: torch.full((8, 100008), 1 + 2**-17, device=device),
                    0,
                    1e-3,
                ),
                name="prod_near_one",
            ),
            subtest(
                (
                    lambda t: (t + 1).sum(dim=1),
                    lambda device: torch.randn(8, 100008, device=device),
                    1e-2,
                    1e-2,
                ),
                name="pointwise_fused_into_sum",
            ),
            subtest(
                (
                    lambda t: t.sum(dim=1),
                    lambda device: torch.randn(
                        8, 100008, device=device, dtype=torch.bfloat16
                    ),
                    1.0,
                    1e-1,
                ),
                name="bfloat16",
            ),
            subtest(
                (
                    lambda t: t.sum(dim=1),
                    lambda device: torch.randn(
                        8, 100008, device=device, dtype=torch.float16
                    ),
                    0.5,
                    1e-1,
                ),
                name="float16",
            ),
            subtest(
                (
                    lambda t: t.all(dim=1).to(torch.int32),
                    functools.partial(_grid_split_bool_input, value=True),
                    None,
                    None,
                ),
                name="bool_all",
            ),
            subtest(
                (
                    lambda t: t.any(dim=1).to(torch.int32),
                    functools.partial(_grid_split_bool_input, value=False),
                    None,
                    None,
                ),
                name="bool_any",
            ),
            subtest(
                (
                    lambda t: t.sum(dim=1),
                    lambda device: torch.randint(
                        -100,
                        100,
                        (8, 100008),
                        device=device,
                        dtype=torch.int32,
                    ),
                    None,
                    None,
                ),
                name="int32",
            ),
        ]
    )
    return cases


def _grid_split_reduction_test(fn):
    return config.patch(
        {
            "triton.cooperative_reductions": False,
            "split_reductions": True,
            "triton.split_reductions_as_grid": True,
            "padding_stride_threshold": 0,
            "test_configs.runtime_triton_dtype_assert": True,
            "test_configs.runtime_triton_shape_assert": True,
            **tiled_reduction_config,
        }
    )(fn)


class BlockDescriptorTestBase(InductorTestCase):
    block_descriptor_constructor_str = "tl.make_block_ptr"

    def _discontiguous_tensor(
        self, view_size: tuple[int, ...], device: torch.device | str
    ) -> torch.Tensor:
        """
        Create a padded tensor of the given size.
        The strides correspond to a tensor that is twice as large in each dimension.
        """
        if isinstance(device, str):
            device = torch.device(device)
        full_size = tuple(2 * dim for dim in view_size)
        full = torch.randn(full_size).to(device)
        view = torch.as_strided(full, view_size, full.stride())
        return view

    def _assert_pointwise_ndims(self, code, num_dims: int) -> None:
        pointwise_blocks = ["XBLOCK", "YBLOCK"] + [
            f"Z{i}_BLOCK" for i in range(max(0, num_dims - 2))
        ]
        self.assertEqual(
            set(re.findall(r"\b(?:XBLOCK|YBLOCK|Z\d+_BLOCK)\b", code)),
            set(pointwise_blocks[:num_dims]),
        )

    def _assert_reduction_ndims(self, code, num_dims: int) -> None:
        self.assertEqual(
            set(re.findall(r"\bR\d+_BLOCK\b", code)),
            {f"R{i}_BLOCK" for i in range(num_dims)},
        )

    def _get_lines_containing_substr(self, code: str, substr: str) -> str:
        return "\n".join(line for line in code.split("\n") if substr in line)

    @staticmethod
    def _grid_split_stage1(code: list[str]) -> str:
        """The single split-as-grid stage-1 kernel, including its decorator."""
        (stage1,) = [
            kernel
            for kernel in re.split(r"(?=@triton_heuristics\.)", "\n".join(code))
            if "rsplit_start" in kernel
        ]
        return stage1

    @staticmethod
    def _extent_dims(shape: list[str], reduction_extent) -> list[int]:
        if isinstance(reduction_extent, re.Pattern):
            return [i for i, dim in enumerate(shape) if reduction_extent.fullmatch(dim)]
        return [i for i, dim in enumerate(shape) if dim == str(reduction_extent)]

    def _uses_tma(self) -> bool:
        return (
            self.block_descriptor_constructor_str == "tl.make_tensor_descriptor"
            or config.triton.enable_host_side_tma
        )

    def _expected_descriptor_count(
        self, block_ptrs: int, tensor_descriptors: int | None
    ) -> int | None:
        if self.block_descriptor_constructor_str == "tl.make_block_ptr":
            return block_ptrs
        # The tensor-descriptor counts are measured on CUDA.
        return tensor_descriptors if self.device != "cpu" else None

    def _assert_grid_split_reduction(self, code, reduction_extent):
        stage1 = self._grid_split_stage1(code)
        descriptor = re.search(
            rf"(\w+) = {re.escape(self.block_descriptor_constructor_str)}"
            r"\(in_ptr0, shape=\[([^\]]*)\]",
            stage1,
        )
        self.assertIsNotNone(descriptor, stage1)
        shape = [dim.strip() for dim in descriptor.group(2).split(",")]
        extent_dims = self._extent_dims(shape, reduction_extent)
        self.assertTrue(extent_dims, f"{reduction_extent} not in {shape}")
        if self.block_descriptor_constructor_str == "tl.make_block_ptr":
            load = re.search(
                rf"tl\.load\({descriptor.group(1)}, boundary_check=\[([^\]]*)\]",
                stage1,
            )
            self.assertIsNotNone(load, stage1)
            # A power-of-two extent is a multiple of R0_BLOCK and needs no check.
            if isinstance(reduction_extent, int) and (
                reduction_extent & (reduction_extent - 1)
            ):
                checked = {int(dim) for dim in load.group(1).split(",")}
                self.assertTrue(checked & set(extent_dims), stage1)
        else:
            # Stage-1 has no x tensor dim, so its store cannot use a descriptor.
            self.assertIn("tl.store(", stage1)
            self.assertNotIn("tl.make_tensor_descriptor(out_ptr", stage1)

    def _run_grid_split_reduction(
        self,
        reduction_fn,
        x,
        *,
        expected_grid_split=True,
        expected_num_block_pointers=4,
        expected_reduction_extent=None,
        atol=None,
        rtol=None,
    ):
        # TMA does not support bool, so bool inputs load without a descriptor.
        uses_descriptor = not self._uses_tma() or x.dtype != torch.bool
        expected_num_descriptors = (
            None
            if expected_num_block_pointers is None or not uses_descriptor
            else self._expected_descriptor_count(
                expected_num_block_pointers,
                # Stage-1's store is not a descriptor; see _assert_grid_split_reduction.
                expected_num_block_pointers - 1 if expected_grid_split else None,
            )
        )
        _, code = self._run_and_compare(
            reduction_fn,
            x,
            expected_num_triton_kernels=2,
            expected_num_block_pointers=expected_num_descriptors,
            atol=atol,
            rtol=rtol,
        )
        if expected_grid_split and not uses_descriptor:
            self.assertIn("rsplit_start", "\n".join(code))
        elif expected_grid_split:
            self._assert_grid_split_reduction(
                code,
                (
                    x.shape[-1]
                    if expected_reduction_extent is None
                    else expected_reduction_extent
                ),
            )
        else:
            self.assertNotIn("rsplit_start", "\n".join(code))
        return code

    def _run_and_compare(
        self: InductorTestCase,
        func: Callable[..., Any],
        *args,
        compile_kwargs: dict | None = None,
        expected_num_block_pointers: int | None = None,
        expected_num_programs: int = 1,
        expected_num_triton_kernels: int = 1,
        config_patches: dict | None = None,
        rtol: float | None = None,
        atol: float | None = None,
    ):
        """
        Runs the module through Inductor, comparing to eager reference.
        """
        if compile_kwargs is None:
            compile_kwargs = {}
        if config_patches is None:
            config_patches = {}

        def flatten_tensors(tensors):
            flat, spec = pytree.tree_flatten(tensors)
            return flat

        with config.patch(config_patches):
            compiled = torch.compile(func, backend="inductor", **compile_kwargs)
            result, code = run_and_get_code(compiled, *args)

        # Check numerical accuracy
        ref_tensors = flatten_tensors(func(*args))
        actual_tensors = flatten_tensors(result)
        for ref, actual in zip(ref_tensors, actual_tensors):
            # Don't clobber the default tolerance values
            tol = {
                t: v for t, v in {"rtol": rtol, "atol": atol}.items() if v is not None
            }
            self.assertTrue(torch.allclose(ref, actual, **tol))

        def count_code(substr: str, expected: int | None):
            count = sum(prog.count(substr) for prog in code)
            if expected is not None:
                self.assertEqual(count, expected)

        # Check the code
        self.assertEqual(len(code), expected_num_programs)
        count_code("@triton.jit", expected_num_triton_kernels)
        count_code(self.block_descriptor_constructor_str, expected_num_block_pointers)

        return result, code


@instantiate_parametrized_tests
class CommonTemplate:
    @parametrize(
        "expected_num_block_pointers,raises",
        [
            (3, False),  # This should pass
            (9, True),  # This should fail
        ],
    )
    def test_expected_num_block_pointers(
        self, expected_num_block_pointers: int, raises: bool
    ):
        """
        Checks that the test harness verifies the number of block pointers correctly.
        """

        def foo(x, y):
            return x + y

        device = torch.device(self.device)
        inputs = [torch.randn(8).to(device) for arg_idx in range(2)]

        # Expect failure for bad inputs
        with self.assertRaises(AssertionError) if raises else contextlib.nullcontext():
            # Expect 3 block pointers: 2 inputs 1 output
            self._run_and_compare(
                foo,
                *inputs,
                expected_num_block_pointers=expected_num_block_pointers,
            )

    @parametrize("prefer_nd_tiling", [False, True])
    @parametrize(
        "full_size,view_size,stride,offset,require_block_ptr",
        [
            ((64, 32, 32), (32, 16, 8), None, None, True),
            tma_xfail(
                (16, 8, 8, 8), (8, 8, 4, 2), None, None, True
            ),  # R3: inner dim 2*4B < 16B
            ((8, 8, 8, 8), (4, 4, 4, 4), None, None, True),
            ((8, 8), (4, 4), None, 10, True),  # Storage offset
            tma_xfail(
                (8, 8), (4, 4), (16, 2), None, True, cpu=True
            ),  # R1: inner stride 2 != 1
            ((8, 8), (4, 4), (1, 8), None, True),  # Transposed strides
            tma_xfail(
                (5, 9), (5, 8), None, None, True
            ),  # R2: outer stride 9*4B not 16B-aligned
            (
                (15, 9),
                (15, 3),
                None,
                None,
                False,
            ),  # Non-power-of-2 inner dims: non-block ptr
            ((1, 1, 1), (1, 1, 1), None, None, False),  # Scalar: non-block ptr
            subtest(
                arg_values=((2, 4 * max_block), (2, 3 * max_block), None, None, True),
                decorators=[
                    test_torchinductor.skip_if_triton_cpu("Triton CPU: slow test"),
                ],
            ),  # Inner dim multiple of max_block
        ],
    )
    def test_pointwise(
        self,
        full_size: tuple[int, ...],
        view_size: tuple[int, ...],
        stride: tuple[int, ...] | None,
        offset: int | None,
        require_block_ptr: bool,
        prefer_nd_tiling: bool,
    ):
        """
        Test generating strided ND block pointers for a pointwise kernel.

        If require_block_ptr is True, the generated code must contain block
        pointers. However, ND block pointers are not supported for all shapes. So
        we also test some odd shapes with require_block_ptr set to False, to ensure that
        block pointer analysis does not break these cases.
        """

        def get_input() -> torch.Tensor:
            device = torch.device(self.device)
            full = torch.randn(full_size).to(device)

            # Use the original tensor's stride by default
            view_stride = full.stride() if stride is None else stride

            return torch.as_strided(full, view_size, view_stride, storage_offset=offset)

        args = [get_input() for arg_idx in range(2)]

        # Expect 3 block pointers: 2 inputs 1 output
        self._run_and_compare(
            torch.add,
            *args,
            expected_num_block_pointers=3 if require_block_ptr else None,
            config_patches={"triton.prefer_nd_tiling": prefer_nd_tiling},
        )

    @parametrize("prefer_nd_tiling", [False, True])
    @parametrize(
        "x_size,y_size",
        [
            # CUDA R3: y inner dim 1*4B < 16B.
            # CPU: broadcasted y inner stride is 0.
            tma_xfail((8, 8), (8, 1), cpu=True),
            ((8, 8), (1, 8)),
            # CUDA R3: y inner dim 1*4B < 16B.
            # CPU: broadcasted y inner stride is 0.
            tma_xfail((4, 1, 4), (1, 4, 1), cpu=True),
            ((1, 1, 1, 4), (4, 4, 4, 4)),  # Unmatched dims for first operand.
        ],
    )
    def test_broadcast(
        self, x_size: tuple[int, ...], y_size: tuple[int, ...], prefer_nd_tiling: bool
    ):
        """
        Test that we can generate strided block pointers when inputs have different
        shapes, and they are broadcast together.
        """

        def foo(x, y):
            a = x + 1
            b = y * 2
            return a + b

        x, y = (
            self._discontiguous_tensor(size, self.device) for size in (x_size, y_size)
        )

        # Check that input sizes are not the same
        self.assertNotEqual(x.shape, y.shape)

        # Check that at least one dimension is a singleton
        all_dims = x.shape + y.shape
        self.assertIn(1, all_dims)

        # Expect 3 block pointers: 2 inputs one output
        self._run_and_compare(
            foo,
            x,
            y,
            expected_num_block_pointers=3,
            config_patches={"triton.prefer_nd_tiling": prefer_nd_tiling},
        )

    @parametrize("coalesce_tiling_analysis", [False, True])
    def test_broadcast_with_singleton_dims(self, coalesce_tiling_analysis):
        # This tests the case when the input / output contains both zero strides
        # and singleton dimensions. In this case the broadcasting dimensions
        # generated for the descriptor need to ignore dimensions that have zero
        # strides with size 1

        # This is a minified repro based on HuggingFaceTB/SmolLM2-135M
        # original issue:
        # store index=x2 + 192*y0 + 64*y1
        # matched block params = BlockParameters(
        #     shape=[3, 4, 1, 1, 64],
        #     block_shape=[((YBLOCK + 3)//4), Min(4, YBLOCK), 1, 1, XBLOCK],
        #     strides=[64, 192, 0, 0, 1],
        #     offsets=[(yoffset//4), ModularIndexing(yoffset, 1, 4), 0, 0, xoffset]
        # )
        # broadcasting_dims=[False, False, True, True, False]
        # broadcast_shape=[((YBLOCK + 3)//4), Min(4, YBLOCK), XBLOCK]
        # error, len(broadcasting_dims) != broadcast_shape
        def forward(expand_4, permute_4, mul_7):
            clone = torch.ops.aten.clone.default(
                expand_4, memory_format=torch.contiguous_format
            )
            expand_4 = None
            view_4 = torch.ops.aten.view.default(clone, [1, 4, 64])
            clone = None
            cos = torch.ops.aten.cos.default(view_4)
            view_4 = None
            mul = torch.ops.aten.mul.Tensor(cos, 1.0)
            cos = None
            unsqueeze_4 = torch.ops.aten.unsqueeze.default(mul, 1)
            mul = None
            mul_6 = torch.ops.aten.mul.Tensor(permute_4, unsqueeze_4)
            permute_4 = unsqueeze_4 = None
            add_3 = torch.ops.aten.add.Tensor(mul_6, mul_7)
            mul_6 = mul_7 = None
            unsqueeze_6 = torch.ops.aten.unsqueeze.default(add_3, 2)
            add_3 = None
            return (unsqueeze_6,)

        def load_args(reader):
            buf0 = reader.storage(storage_hash=None, nbytes=512, device=self.device)
            reader.tensor(buf0, (1, 4, 2, 32), (128, 1, 0, 4), is_leaf=True)  # expand_4
            buf1 = reader.storage(storage_hash=None, nbytes=3072, device=self.device)
            reader.tensor(
                buf1, (1, 3, 4, 64), (768, 64, 192, 1), is_leaf=True
            )  # permute_4
            buf2 = reader.storage(storage_hash=None, nbytes=3072, device=self.device)
            reader.tensor(buf2, (1, 3, 4, 64), is_leaf=True)  # mul_7

        load_args._version = 0

        input_reader = InputReader()
        load_args(input_reader)
        args = input_reader.args
        if self.device == "xpu" or torch.version.hip is not None:
            atol = 1e-7
            rtol = 1e-5
        else:
            atol = None
            rtol = None

        _result, (code,) = self._run_and_compare(
            forward,
            *args,
            expected_num_block_pointers=4 if coalesce_tiling_analysis else 3,
            config_patches={
                "triton.coalesce_tiling_analysis": coalesce_tiling_analysis,
            },
            atol=atol,
            rtol=rtol,
        )
        if config.triton.use_tensor_descriptor:
            if coalesce_tiling_analysis:
                self.assertNotIn("tl.load(", code)
            else:
                self.assertIn("tl.load(", code)

    @parametrize(
        "x_size,y_size",
        [
            ((32, 1), (32, 32)),
            ((1, 8), (8, 8)),
            # ((4, 1, 3), (4, 5, 3)), # TODO: T207754224
            ((4, 1, 3), (4, 4, 3)),
            ((1, 5, 5), (5, 5, 5)),
            ((5, 5, 1), (5, 5, 5)),
            ((5, 1, 1), (5, 5, 5)),
            ((1, 1, 5), (5, 5, 5)),
            ((1, 5, 1), (5, 5, 5)),
            ((7, 1, 1, 4), (7, 3, 4, 4)),
            ((5, 6, 1, 1), (5, 6, 4, 3)),
        ],
    )
    def test_expand_broadcast(self, x_size: tuple[int, ...], y_size: tuple[int, ...]):
        """
        When the load and store have different shapes, we should use broadcast.
        """

        def foo(x, y_size):
            return x.expand(y_size).clone()

        def get_input(size: tuple[int, ...]) -> torch.Tensor:
            device = torch.device(self.device)
            full = torch.randn(size).to(device)
            view = torch.as_strided(full, size, full.stride())
            return view

        x = get_input(x_size)
        y = y_size

        # Check that input sizes are not the same
        self.assertNotEqual(x_size, y_size)

        # Check that is valid broadcast
        self.assertEqual(len(x_size), len(y_size))
        for i, j in zip(x_size, y_size):
            if i != 1:
                self.assertEqual(i, j)

        result, (triton_code,) = self._run_and_compare(foo, x, y)

    @xfail_if_tensor_descriptor
    @parametrize("prefer_nd_tiling", [False, True])
    @config.patch("triton.skip_l1_cache", False)
    def test_pointwise_broadcast_nonzero_strides(self, prefer_nd_tiling: bool):
        """
        Test that we emit tl.broadcast_to instead of using strides of 0.
        """

        full_shape = (8, 8)
        col_shape = (full_shape[1], 1)
        device = torch.device(self.device)
        full = torch.randn(full_shape).to(device)
        col = torch.as_strided(full, col_shape, full.stride())

        # Expect 3 block pointers: 2 inputs one output
        result, (triton_code,) = self._run_and_compare(
            torch.add,
            full,
            col,
            expected_num_block_pointers=3,
            config_patches={
                "triton.prefer_nd_tiling": prefer_nd_tiling,
            },
        )

        # Check the code for broadcasts.
        # We shouldn't see any strides of 0.
        load_lines, store_lines = tuple(
            self._get_lines_containing_substr(triton_code, substr)
            for substr in ("tl.load", "tl.store")
        )
        if prefer_nd_tiling:
            self.assertExpectedInline(
                load_lines,
                """\
    tmp0 = tl.load(tl.make_block_ptr(in_ptr0, shape=[8, 8], strides=[8, 1], block_shape=[YBLOCK, XBLOCK], order=[1, 0], offsets=[yoffset, xoffset]), boundary_check=[0, 1])
    tmp1 = tl.load(tl.make_block_ptr(in_ptr1, shape=[8], strides=[8], block_shape=[YBLOCK], order=[0], offsets=[yoffset]), boundary_check=[0], eviction_policy='evict_last')[:, None]""",
            )
            self.assertExpectedInline(
                store_lines,
                """    tl.store(tl.make_block_ptr(out_ptr0, shape=[8, 8], strides=[8, 1], block_shape=[YBLOCK, XBLOCK], order=[1, 0], offsets=[yoffset, xoffset]), tl.broadcast_to(tmp2, [YBLOCK, XBLOCK]).to(tl.float32), boundary_check=[0, 1])""",
            )
        else:
            self.assertExpectedInline(
                load_lines,
                """\
    tmp0 = tl.load(tl.make_block_ptr(in_ptr0, shape=[64], strides=[1], block_shape=[XBLOCK], order=[0], offsets=[xoffset]), boundary_check=[0])
    tmp1 = tl.reshape(tl.broadcast_to(tl.load(tl.make_block_ptr(in_ptr1, shape=[8], strides=[8], block_shape=[(7 + XBLOCK) // 8], order=[0], offsets=[xoffset // 8]), boundary_check=[0], eviction_policy='evict_last')[:, None], [(7 + XBLOCK) // 8, ((8) * ((8) <= (XBLOCK)) + (XBLOCK) * ((XBLOCK) < (8)))]), [XBLOCK])""",
            )
            self.assertExpectedInline(
                store_lines,
                """    tl.store(tl.make_block_ptr(out_ptr0, shape=[64], strides=[1], block_shape=[XBLOCK], order=[0], offsets=[xoffset]), tl.broadcast_to(tmp2, [XBLOCK]).to(tl.float32), boundary_check=[0])""",
            )

    @parametrize("prefer_nd_tiling", [False, True])
    @parametrize(
        "view_size,num_block_pointers,num_triton_kernels",
        [
            ((4, 4), 1, 1),
            ((4, 4, 4), 1, 1),
            ((8, 8, 8), 1, 1),
            ((15, 15), None, 1),  # Non-power of 2
            tma_xfail(  # R3: inner dim 2*4B < 16B. Multiple of max block, uses loops.
                (3 * max_block, 2),
                3,
                2,
                extra_decorators=[
                    test_torchinductor.skip_if_triton_cpu("Triton CPU: slow test")
                ],
            ),
            ((2, 3 * max_block), 2, 2),  # Multiple of max block. Uses loops.
            # 2-kernel split xfails TMA; on SM100+ uses single persistent kernel and passes.
            subtest(
                arg_values=((128, 128), 3, 2),
                decorators=[] if SM100OrLater else [xfail_if_cuda_tensor_descriptor],
            ),
        ],
    )
    def test_reduction(
        self,
        view_size: tuple[int, ...],
        num_block_pointers: int,
        num_triton_kernels: int,
        prefer_nd_tiling: bool,
    ):
        """
        Tests a reduction kernel.
        """
        if view_size == (2, 3 * max_block) and torch.version.hip is not None:
            view_size = (4, 6 * max_block)

        if view_size == (128, 128) and torch.version.hip is not None:
            view_size = (256, 256)

        # On SM100+, larger max_block means reductions that previously needed 2
        # kernels now fit in a single persistent kernel with fewer block pointers.
        reduction_numel = math.prod(view_size)
        if num_triton_kernels == 2 and reduction_numel <= _get_no_split_threshold():
            num_triton_kernels = 1
            if num_block_pointers is not None:
                num_block_pointers = max(num_block_pointers - 2, 0)
        elif num_block_pointers == 2 and not V.choices.use_modular_indexing(
            self.device, kind="reduction"
        ):
            # (2, 3 * max_block): a split at a dim boundary also loads the input
            # through a block pointer, which the flat split's FloorDiv and
            # ModularIndexing of the reduction index rule out.
            num_block_pointers = 3

        if self.device == "cpu" and all(
            # Multiple of max block. Uses loops.
            [
                view_size == (3 * max_block, 2),
                num_block_pointers == 3,
                num_triton_kernels == 2,
                prefer_nd_tiling is False,
            ]
        ):
            raise unittest.SkipTest(
                "Long test and raises BrokenProcessPool Error if triton CPU"
            )

        device = torch.device(self.device)

        view = self._discontiguous_tensor(view_size, self.device)

        # Expect at least 1 block pointer for the input.
        # Add 2 more if we generate 2 kernels.
        result, (code,) = self._run_and_compare(
            torch.sum,
            view,
            expected_num_block_pointers=num_block_pointers,
            expected_num_triton_kernels=num_triton_kernels,
            config_patches={"triton.prefer_nd_tiling": prefer_nd_tiling},
        )

    @parametrize(
        "view_size,num_block_pointers,num_triton_kernels",
        [
            ((8, 8), 2, 1),  # No loops. Should be supported.
            (
                (128, 128),
                None,
                None,
            ),  # Looped reduction. Block pointers not yet supported.
        ],
    )
    def test_mixed_pointwise_reduction(
        self,
        view_size: tuple[int, ...],
        num_block_pointers: int,
        num_triton_kernels: int,
    ):
        """
        Tests mixing pointwise with reduction ops.
        """

        def foo(x, y):
            return torch.sum(x + y)

        inputs = [
            self._discontiguous_tensor(view_size, self.device) for input_idx in range(2)
        ]

        # Expect 2 block pointers: inputs
        result, (code,) = self._run_and_compare(
            foo,
            *inputs,
            expected_num_block_pointers=num_block_pointers,
            expected_num_triton_kernels=num_triton_kernels,
        )

    @xfail_if_cuda_tensor_descriptor
    def test_multiple_max_block_non_power_of_2(self):
        """
        Check that we support dims of size n * MAX_BLOCK, where n is any positive integer, not
        necessarily a power of 2.
        """

        def foo(x):
            return x - 1

        device = torch.device(self.device)
        full_size = (3 * max_block, 3)
        view_size = (3 * max_block, 2)
        full = torch.randn(full_size).to(device)
        view = torch.as_strided(full, view_size, full.stride())

        # Check that we're using dims that aren't all powers of 2
        have_np2_dim = not all(is_power_of_2(dim) for dim in view_size)
        self.assertTrue(have_np2_dim)

        # Check that we need more than one stride to represent the tensor
        nontrivial_dims = [dim for dim in view_size if dim > 1]
        self.assertTrue(len(nontrivial_dims) > 1)

        # Expect 2 block pointers: input and output
        self._run_and_compare(foo, view, expected_num_block_pointers=2)

    @parametrize(
        "nd_tiling,num_block_pointers",
        [
            subtest(
                (True, 2), decorators=[xfail_if_cuda_tensor_descriptor]
            ),  # With tiling, the index is affine.
            (False, 1),  # We can't infer that the load is a power of 2.
        ],
    )
    # Counts the kernels of one compile, and dual_index_dtype_kernels adds an int64
    # version; test_dual_index_dtype_kernels_block_pointers covers it.
    @config.patch(dual_index_dtype_kernels=False)
    def test_dynamic_shapes_pointwise(self, nd_tiling: bool, num_block_pointers: int):
        """
        Test a pointwise kernel with dynamic shapes.
        """

        view_size = (4, 4)
        view = self._discontiguous_tensor(view_size, self.device)

        self._run_and_compare(
            torch.div,
            view,
            view,
            expected_num_block_pointers=num_block_pointers,
            config_patches={"triton.prefer_nd_tiling": nd_tiling},
            compile_kwargs={"dynamic": True},
        )

    @parametrize(
        "with_tiling,num_block_pointers",
        [
            subtest(
                (True, 1), decorators=[xfail_if_cuda_tensor_descriptor]
            ),  # With tiling, the index is affine.
            (False, 0),  # We can't infer that the load is a power of 2.
        ],
    )
    # Counts the kernels of one compile, and dual_index_dtype_kernels adds an int64
    # version; test_dual_index_dtype_kernels_block_pointers covers it.
    @config.patch(dual_index_dtype_kernels=False)
    def test_dynamic_shapes_reduction(self, with_tiling: bool, num_block_pointers: int):
        """
        Test a reduction kernel with dynamic shapes.
        """

        view_size = (4, 4)
        view = self._discontiguous_tensor(view_size, self.device)

        self._run_and_compare(
            torch.prod,
            view,
            expected_num_block_pointers=num_block_pointers,
            config_patches={
                "triton.prefer_nd_tiling": with_tiling,
                "triton.tile_reductions": with_tiling,
            },
            compile_kwargs={"dynamic": True},
        )

    @unittest.skip(reason="Dynamo tracing error")
    def test_dynamic_shapes_pointwise_multiple_max_block(self):
        """
        Test dynamic shapes, where we know the shape is a multiple of the max block
        size. We should be able to generate a block pointer for this case.
        """

        def foo(x):
            tile_dims = (3 * max_block * x.shape[0], 3 * x.shape[1])
            view_size = (3 * max_block * x.shape[0], 2 * x.shape[1])
            full = x.tile(tile_dims)
            view = torch.as_strided(full, view_size, full.stride())
            return view + view

        device = torch.device(self.device)
        x_size = (1, 1)
        x = torch.randn(x_size).to(device)

        # Expect 2 block pointers: input and output
        self._run_and_compare(
            x, compile_kwargs={"dynamic": True}, expected_num_block_pointers=2
        )

    @decorateIf(
        xfail_if_cuda_tensor_descriptor,
        lambda param_kwargs: not (
            param_kwargs["num_block_pointers"] == 3 and param_kwargs["num_tiles"] == 1
        ),
    )
    @parametrize(
        "full_size,view_size,num_block_pointers,num_tiles",
        [
            (
                (32, 32),
                (16, 32),
                3,
                1,
            ),  # Contiguous 2D tensor. Does not require tiling.
            ((5, 9), (3, 7), 3, 2),  # 2D tensor with 1 discontiguous dim.
            ((11, 13, 7), (9, 13, 5), 3, 2),  # 3D tensor with 1 discontiguous dim (2).
            subtest(
                arg_values=(
                    (3, 11, 13, 7),
                    (2, 9, 13, 7),
                    3,
                    2,
                ),
                decorators=[
                    test_torchinductor.skip_if_triton_cpu("Triton CPU: slow test")
                ],
            ),  # 4D tensor with 1 discontiguous dim (1).
            (
                (3, 11, 13, 7),
                (2, 11, 9, 7),
                3,
                2,
            ),
            # 4D tensor with 1 discontiguous dim (2).
            (
                (5, 5, 5, 5, 5),
                (3, 3, 5, 3, 5),
                1,
                2,
            ),  # 5D tensor with 2 discontiguous dims (3, 1). Block pointers unexpected.
        ],
    )
    def test_nd_tiling_odd_shapes_pointwise(
        self,
        full_size: tuple[int, ...],
        view_size: tuple[int, ...],
        num_block_pointers: int,
        num_tiles: int,
    ):
        """
        Test odd shapes with ND tiling enabled.
        Uses a pointwise op.
        """

        def get_input() -> torch.Tensor:
            device = torch.device(self.device)
            full = torch.randn(full_size).to(device)
            return torch.as_strided(full, view_size, full.stride())

        args = [get_input() for arg_idx in range(2)]

        # Expect up to 3 block pointers: 2 inputs 1 output.
        result, code = self._run_and_compare(
            torch.add,
            *args,
            expected_num_block_pointers=num_block_pointers,
            config_patches={
                "triton.prefer_nd_tiling": True,
            },
        )

        # Check the code for the expected tiling.
        all_tiles = ("XBLOCK", "YBLOCK", "Z0_BLOCK")
        expected_tiles = set(all_tiles[:num_tiles])
        for tile_name in all_tiles:
            for program in code:
                if tile_name in expected_tiles:
                    self.assertIn(tile_name, program)
                else:
                    self.assertNotIn(tile_name, program)

    @xfail_if_cuda_tensor_descriptor
    @parametrize(
        "view_size,num_block_pointers,num_triton_kernels,reduction_op",
        [
            ((15, 15), 1, 1, torch.sum),  # Non-power-of 2 shapes.
            subtest(
                ((129, 129), 3, 2, torch.sum),  # Large size, with loops.
                # RDNA emits a 1D reduction here instead of 2D tiling.
                decorators=[skipIfRocmArch(NAVI_ARCH)],
            ),
            ((3, 3), 1, 1, torch.argmax),
            ((129, 129), 1, 1, torch.argmax),
            ((5, 5), 1, 1, torch.var_mean),  # Reduction + pointwise fusion.
        ],
    )
    @skipIfRocmArch(MI200_ARCH)
    def test_2d_reduction_odd_shapes(
        self,
        view_size: tuple[int, ...],
        num_block_pointers: int,
        num_triton_kernels: int,
        reduction_op: Callable,
    ):
        """
        Tests 2D reduction kernels. These arise from "odd" shapes which are not
        expressible with a 1D block pointer.
        """
        if reduction_op == torch.sum and torch.version.hip is not None:
            view_size = (513, 513) if view_size == (129, 129) else view_size
        view = self._discontiguous_tensor(view_size, self.device)

        # On SM100+, these reductions fit in a single persistent kernel.
        reduction_numel = math.prod(view_size)
        if num_triton_kernels == 2 and reduction_numel <= _get_no_split_threshold():
            num_triton_kernels = 1
            num_block_pointers = 1

        # HIP: Backend scheduling / fusion differences (e.g., Navi vs MI*)
        # may result in off-by-one differences in the number of block pointers.
        # Allow a small tolerance here to avoid backend-specific flakiness.
        # We expect num_block_pointers to decrease by at most 1, and not increase.
        # The range created here is checked below.
        if torch.version.hip:
            min_num_block_pointers = max(
                num_block_pointers - 1, 1
            )  # Expected at least one block descriptor for the input
            max_num_block_pointers = (
                num_block_pointers  # We don't expect num_block_pointers to increase.
            )
            # Disable strict checking in _run_and_compare; we assert bounds manually below.
            num_block_pointers = None

        # Expect at least 1 block pointer for the input.
        # Add 2 more if we generate 2 kernels.
        result, (code,) = self._run_and_compare(
            reduction_op,
            view,
            expected_num_block_pointers=num_block_pointers,
            expected_num_triton_kernels=num_triton_kernels,
            config_patches=tiled_reduction_config,
        )

        # HIP: Check the number of block pointers manually.
        if torch.version.hip:
            block_pointer_count = code.count(self.block_descriptor_constructor_str)
            self.assertGreaterEqual(
                block_pointer_count,
                min_num_block_pointers,
                lambda msg: f"{msg}\nToo few block descriptors emitted: {block_pointer_count}",
            )
            self.assertLessEqual(
                block_pointer_count,
                max_num_block_pointers,
                lambda msg: f"{msg}\nToo many block descriptors emitted: {block_pointer_count}",
            )

        self._assert_reduction_ndims(code, 2)

    @parametrize(
        "size,expected_num_block_pointers,expected_num_triton_kernels,expect_fallback",
        [
            ((8, 8), 1, 1, True),  # Persistent Welford fallback
            subtest(
                ((128, 128), 7, 2, False),
                decorators=[] if SM100OrLater else [xfail_if_cuda_tensor_descriptor],
            ),  # Looped Welford reduction
        ],
    )
    def test_2d_welford_reduction(
        self,
        size: tuple[int, ...],
        expected_num_block_pointers: int,
        expected_num_triton_kernels: int,
        expect_fallback: bool,
    ):
        """
        Tests a 2D welford reduction.

        NB: the input size should be "nice" in the sense that it's a multiple of the
        number of processors. Otherwise, we will get more complex indexing that
        doesn't generate a block pointer. Since tiling welford reductions depends on
        the block pointer analysis, those cases would fall back to 1D.
        """
        if torch.version.hip is not None and expected_num_triton_kernels == 2:
            size = (256, 256)

        # On SM100+, these reductions fit in a single persistent kernel.
        reduction_numel = math.prod(size)
        if (
            expected_num_triton_kernels == 2
            and reduction_numel <= _get_no_split_threshold()
        ):
            expected_num_triton_kernels = 1
            expected_num_block_pointers = 1

        view = self._discontiguous_tensor(size, self.device)

        # We expect many block pointers for this one.
        result, (code,) = self._run_and_compare(
            torch.var_mean,
            view,
            expected_num_block_pointers=expected_num_block_pointers,
            expected_num_triton_kernels=expected_num_triton_kernels,
            config_patches=tiled_reduction_config,
        )

        # Check for a Welford reduction.
        self.assertEqual("welford" in code, not expect_fallback)

        # Check for 2 reduction dimensions.
        self._assert_reduction_ndims(code, 2)

    @test_torchinductor.skip_if_triton_cpu("Triton CPU: slow test")
    def test_welford_non_block_pointer(
        self,
    ):
        """
        Tests a welford reduction where block pointer analysis fails.
        The main loop will be a 1D reduction, instead of 2D.
        """
        # Use a "bad" size that's not evenly divisible by the launch grid.
        # This won't decompose into a block pointer.
        view = self._discontiguous_tensor((259, 311), self.device)

        # We expect many block pointers for this one.
        cooperative_reductions = (
            config.triton.cooperative_reductions
            or config.triton.force_cooperative_reductions
        )
        expected_num_block_pointers = 0 if cooperative_reductions else 6
        expected_num_triton_kernels = 1 if cooperative_reductions else 2

        # On SM100+, these reductions fit in a single persistent kernel.
        if (
            expected_num_triton_kernels == 2
            and view.numel() <= _get_no_split_threshold()
        ):
            expected_num_triton_kernels = 1
            expected_num_block_pointers = 0

        result, (code,) = self._run_and_compare(
            torch.var_mean,
            view,
            expected_num_block_pointers=expected_num_block_pointers,
            expected_num_triton_kernels=expected_num_triton_kernels,
            config_patches={"triton.prefer_nd_tiling": True},
        )

        # Check for a Welford reduction.
        self.assertIn("welford", code)

        # Check for a single reduction dimension.
        self._assert_reduction_ndims(code, 1)

    def test_reduction_multiple_discontiguous_dims(self):
        """
        Test reducing a tensor with more than one discontiguous dimension. This case
        won't generate a block pointer, since we don'allow enough tiling dimensions.
        """
        # Use odd shapes to frustrate block pointer analysis.
        view = self._discontiguous_tensor((3, 7, 11), self.device)

        result, (code,) = self._run_and_compare(
            torch.sum,
            view,
            expected_num_block_pointers=0,
            expected_num_triton_kernels=1,
            config_patches=tiled_reduction_config,
        )

        # Check for 2 reduction dimensions.
        self._assert_reduction_ndims(code, 2)

    @config.patch({**tiled_reduction_config, "split_reductions": False})
    @parametrize("ndims", [4, 5])
    @parametrize("persistent", [False, True])
    @parametrize("broadcast", [False, True])
    def test_nd_reduction_padded_tensor(self, ndims, persistent, broadcast):
        def fn(a, b):
            return (a * b if broadcast else a).sum()

        view = self._discontiguous_tensor((3,) * (ndims - 1) + (8,), self.device)
        b = torch.randn((1,) * (ndims - 1) + (8,), device=self.device)

        class FixedReductionBlocks(InductorChoices):
            def triton_kernel_kwargs(self, kernel_cls, features, groups, kernel_kwargs):
                if not persistent:
                    kernel_kwargs["fixed_config"] = FixedTritonConfig(
                        {
                            "XBLOCK": 1,
                            **{
                                f"R{i}_BLOCK": 4 if i == ndims - 1 else 2
                                for i in range(ndims)
                            },
                        }
                    )
                return kernel_kwargs

        with V.set_choices_handler(FixedReductionBlocks()):
            _result, (code,) = self._run_and_compare(
                fn,
                view,
                b,
                expected_num_block_pointers=2 if broadcast else 1,
                config_patches={
                    "triton.max_tiles": ndims,
                    "triton.persistent_reductions": persistent,
                },
                rtol=1e-4,
                atol=1e-4,
            )
        self._assert_reduction_ndims(code, ndims)
        if persistent:
            self.assertIn("@triton_heuristics.persistent_reduction", code)
            self.assertNotIn("_offset in tl.range(", code)
        else:
            for i in range(ndims):
                self.assertIn(f"for r{i}_offset in tl.range(0, r{i}_numel", code)

    @test_torchinductor.skip_if_triton_cpu  # Illegal instruction  File; cannot xfail because it crashes process
    def test_2d_reduction_multi_kernel(self):
        """
        Test a 2D reduction in multi kernel mode.
        """
        view = self._discontiguous_tensor((2, 4, 1024), self.device)

        def foo(x):
            """
            Reshape to 2D and take the softmax of all trailing dims.
            """
            x = x.reshape(x.shape[0], -1)
            return torch.softmax(x, -1)

        result, (code,) = self._run_and_compare(
            foo,
            view,
            expected_num_block_pointers=5,
            expected_num_triton_kernels=2,
            config_patches={
                "triton.multi_kernel": True,
                **tiled_reduction_config,
            },
        )

        # Check for multi kernel mode.
        self.assertIn("multi_kernel", code)

        # Check for 2 reduction dimensions.
        self._assert_reduction_ndims(code, 2)

    @xfail_if_cuda_tensor_descriptor
    def test_fused_2d_reduction(
        self,
    ):
        """
        Tests fusing multiple reductions on the same input, with 2D tiling.
        """

        def foo(x):
            return torch.sum(x) + torch.argmax(x)

        view_size = (5, 7)
        view = self._discontiguous_tensor(view_size, self.device)

        # Expect at least 1 block pointer for the input.
        result, (code,) = self._run_and_compare(
            foo,
            view,
            expected_num_block_pointers=1,
            expected_num_triton_kernels=1,
            config_patches=tiled_reduction_config,
        )

        # Check the code for multiple Rn_BLOCK's
        self._assert_reduction_ndims(code, 2)

    @parametrize("reduction_op", [torch.sum, torch.argmax])
    def test_2d_reductions_mixed_indexing(
        self,
        reduction_op: Callable,
    ):
        """
        Tests a program with multiple reductions using different strides.
        These might not be fused.
        """

        def foo(*args):
            return sum(reduction_op(arg) for arg in args)

        view_size = (5, 7)
        arg0 = self._discontiguous_tensor(view_size, self.device)
        arg1 = torch.randn(view_size)

        # No guarantees on the number of kernels or pointers.
        result, (code,) = self._run_and_compare(
            foo,
            arg0,
            arg1,
            config_patches=tiled_reduction_config,
        )

        # Check the code for multiple Rn_BLOCK's
        self._assert_reduction_ndims(code, 2)

    def test_3d_reduction_with_pointwise_output(self):
        view = self._discontiguous_tensor((5, 7, 3, 8), self.device)

        _result, (code,) = self._run_and_compare(
            functools.partial(torch.sum, dim=(1, 2, 3)),
            view,
            expected_num_block_pointers=2,
            expected_num_triton_kernels=1,
            config_patches={
                **tiled_reduction_config,
                "triton.max_tiles": 3,
            },
            rtol=1e-4,
            atol=1e-4,
        )

        self._assert_pointwise_ndims(code, 1)
        self._assert_reduction_ndims(code, 3)

    @parametrize(
        "tile_reductions",
        [False, subtest(True, decorators=[xfail_if_cuda_tensor_descriptor])],
    )
    def test_enable_tiled_reductions(self, tile_reductions: bool):
        """
        Tests enabling and disabling tiled reductions.
        """
        view = self._discontiguous_tensor((9, 11), self.device)

        # If tiled, we expect 1 block pointer for the input.
        result, (code,) = self._run_and_compare(
            torch.sum,
            view,
            expected_num_block_pointers=1 if tile_reductions else 0,
            expected_num_triton_kernels=1,
            config_patches={
                "triton.prefer_nd_tiling": True,
                "triton.tile_reductions": tile_reductions,
            },
        )

        # Check the code for multiple Rn_BLOCK's
        self._assert_reduction_ndims(code, 2 if tile_reductions else 1)

    # FIXME: fails for Triton CPU. Tiling does not contain YBLOCK.
    @test_torchinductor.xfail_if_triton_cpu
    @xfail_if_tensor_descriptor
    def test_reduction_padded_output_tiling(self):
        """
        Test a [Y, X, R0] reduction with tiled output dimensions.
        The key to elicit this test case is a padded output tensor.
        """
        x = torch.randn((9, 11, 2), device=self.device)

        # We expect block pointers for the input and output.
        result, (code,) = self._run_and_compare(
            functools.partial(torch.amax, dim=-1),
            x,
            expected_num_block_pointers=2,
            expected_num_triton_kernels=1,
            config_patches={
                "pad_outputs": True,
                "padding_alignment_bytes": 32,
                "padding_stride_threshold": 0,
                "unroll_reductions_threshold": 1,
                **tiled_reduction_config,
            },
        )

        # Check the code for multiple output dims.
        self._assert_pointwise_ndims(code, 2)
        self._assert_reduction_ndims(code, 1)

    @xfail_if_cuda_tensor_descriptor
    @parametrize(
        "unroll",
        # CPU tensor descriptor codegen emits fewer descriptors than the unrolled
        # reduction test expects today. Keep the original expectation and xfail.
        [False, subtest(True, decorators=[xfail_if_cpu_tensor_descriptor])],
    )
    def test_reduce_trailing_dims_discontiguous_input(self, unroll: bool):
        """
        Test a [Y, X, R0, R1] reduction where the input tensor is discontiguous, but we
        only reduce over the last two dimensions.
        """
        view = self._discontiguous_tensor((7, 5, 3, 2), self.device)
        expected_num_block_pointers = 7 if unroll else 2

        # We expect block pointers for the inputs and output.
        # Note there are more inputs if unrolled.
        result, (code,) = self._run_and_compare(
            functools.partial(
                torch.amax,
                dim=(-1, -2),
            ),
            view,
            expected_num_block_pointers=expected_num_block_pointers,
            expected_num_triton_kernels=1,
            config_patches={
                "unroll_reductions_threshold": 1e4 if unroll else 1,
                **tiled_reduction_config,
            },
        )

        # Check the code for multiple pointwise dims.
        self._assert_pointwise_ndims(code, 2)
        self._assert_reduction_ndims(code, 0 if unroll else 2)

    def test_2d_reduction_with_broadcast(self):
        """
        Tests 2D tiled reduction with a broadcasted 1D tensor.

        This is a regression test for a bug where block pointers that only
        advance in one reduction dimension (not both) would cause a KeyError
        during codegen. The bug occurred because:
        1. The broadcasted tensor only varies along the first reduction dimension (R0)
        2. When building pointer_advancements, the block_ptr is only
           added to R0_INDEX (non-zero advancement) but skipped for R1_INDEX
           (zero/identity advancement)
        3. During loop suffix generation, the code assumed if a block_ptr exists
           in the outer loop's advancements, it must exist in the inner loop's too

        The pattern: (x * y[:, None]).sum() where x is 2D and y is 1D.
        """
        # Use sizes that require looped (non-persistent) reductions
        # to trigger 2D tiled reduction with R0 and R1 loops
        M, N = 64, 128

        def fn(x, y):
            # y is 1D (M,), x is 2D (M, N)
            # y[:, None] broadcasts to (M, N)
            # The y block_ptr only advances with R0, not R1
            return (x * y[:, None]).sum()

        x = torch.randn(M, N, device=self.device)
        y = torch.randn(M, device=self.device)

        # This should compile without KeyError and produce correct results
        result, (code,) = self._run_and_compare(
            fn,
            x,
            y,
            config_patches=tiled_reduction_config,
        )

        # Verify 2D reduction is used (R0_BLOCK and R1_BLOCK present)
        self._assert_reduction_ndims(code, 2)

    def test_3d_reduction_with_broadcast(self):
        def fn(x, y):
            return (x * y[:, :, None]).sum()

        x = torch.empty_strided((5, 7, 9), (256, 16, 1), device=self.device).normal_()
        y = torch.empty_strided((5, 7), (16, 1), device=self.device).normal_()

        class FixedReductionBlockSizeChoices(InductorChoices):
            def triton_kernel_kwargs(self, kernel_cls, features, groups, kernel_kwargs):
                kernel_kwargs["fixed_config"] = FixedTritonConfig(
                    {
                        "XBLOCK": 1,
                        "R0_BLOCK": 2,
                        "R1_BLOCK": 4,
                        "R2_BLOCK": 4,
                    }
                )
                return kernel_kwargs

        expected_num_block_pointers = (
            2 if self.block_descriptor_constructor_str == "tl.make_block_ptr" else None
        )
        with V.set_choices_handler(FixedReductionBlockSizeChoices()):
            _result, (code,) = self._run_and_compare(
                fn,
                x,
                y,
                expected_num_block_pointers=expected_num_block_pointers,
                config_patches={
                    **tiled_reduction_config,
                    "split_reductions": False,
                    "triton.cooperative_reductions": False,
                    "triton.force_cooperative_reductions": False,
                    "triton.max_tiles": 3,
                    "triton.persistent_reductions": False,
                },
            )

        self._assert_reduction_ndims(code, 3)
        for reduction_dim in range(3):
            self.assertIn(
                f"for r{reduction_dim}_offset in tl.range(0, r{reduction_dim}_numel",
                code,
            )
        self.assertEqual("tl.advance(" in code, not config.triton.use_tensor_descriptor)

    def test_complex_reshape_block_ptr(self):
        def func(x, y):
            add_ = x + y
            reshape_0 = add_.reshape([8, 16, 128])
            permute_0 = reshape_0.permute([0, 2, 1])
            reshape_1 = permute_0.reshape([1024, 16])
            clone_0 = reshape_1.clone(memory_format=torch.contiguous_format)
            permute_1 = clone_0.permute([1, 0])
            clone_1 = permute_1.clone(memory_format=torch.contiguous_format)

            return clone_0, clone_1

        inps = (torch.rand((8, 2048), device=self.device, dtype=torch.float32),) * 2
        result, code = self._run_and_compare(
            func,
            *inps,
            expected_num_triton_kernels=2,
            expected_num_block_pointers=4,
        )
        self.assertTrue("Min" not in code[0])

    @xfail_if_tensor_descriptor
    @requires_gpu()  # FIXME this test failed on Triton-CPU
    def test_3d_permute_tiling(self):
        """
        Test 3D tiling with permute.
        """

        def foo(x, y, z):
            dims = [0, 2, 1]
            a = x.permute(dims=dims) + y
            b = (z + y).permute(dims=dims)
            return a + b

        inps = (torch.rand((51, 51, 51), device=self.device, dtype=torch.float32),) * 3
        result, (code,) = self._run_and_compare(
            foo,
            *inps,
            expected_num_triton_kernels=1,
            expected_num_block_pointers=3,
            config_patches={
                "triton.max_tiles": 3,
                "triton.prefer_nd_tiling": True,
            },
        )

        # Check for 3D tiling
        self._assert_pointwise_ndims(code, 3)

    @torch._dynamo.config.patch({"capture_scalar_outputs": True})
    @parametrize("num_tile_candidates", (1, 2))
    # Counts the kernels and block pointers of one compile. Unbacked sizes make the
    # kernel int64, and dual_index_dtype_kernels adds an int32 version, which can
    # use block pointers.
    @config.patch(dual_index_dtype_kernels=False)
    def test_unbacked_size_on_non_contig_dim(self, num_tile_candidates: int):
        # NUM_REPEAT should determine # of candidate_tilings.
        NUM_REPEAT = 2 if num_tile_candidates == 2 else 8

        def foo(x, length):
            unbacked = length.item()

            repeated = x.repeat(1, unbacked, NUM_REPEAT)
            # permute creates split in middle with unbacked symint is the first range
            # ranges: [33*unbacked, NUM_REPEAT, 64]
            permute120 = repeated.permute([1, 2, 0])
            return permute120.cos()

        inps = (
            torch.rand((64, 33, 1), device=self.device, dtype=torch.float32),
            torch.scalar_tensor(16, device=self.device, dtype=torch.int32),
        )

        with torch._dynamo.config.patch({"capture_scalar_outputs": True}):
            self._run_and_compare(
                foo,
                *inps,
                expected_num_triton_kernels=1,
                expected_num_block_pointers=0,
                config_patches={
                    "triton.max_tiles": 3,
                    "triton.prefer_nd_tiling": True,
                },
            )

    # block_ptr advancements should also be deferrered conditional
    # on the associated buffer not being removed
    # in this case the bernoulli operation is fused with the following sum
    # so an output buffer is not needed to store the immediate result of the
    # bernoulli operation
    # TODO: fails for triton CPU "Failed to convert to LLVM IR"
    @test_torchinductor.xfail_if_triton_cpu
    @xfail_if_cpu_tensor_descriptor
    # Disable split_reductions on this test for now due to the interaction with LOAF
    @config.patch(split_reductions=False)
    def test_removed_buffers(self):
        from torch.ops import aten

        def fn(a):
            return aten.bernoulli(a).sum() / torch.prod(torch.tensor(a.size()))

        p = 0.3
        result, code = self._run_and_compare(
            fn,
            *[torch.ones(200, 200, device=self.device) * p],
            expected_num_triton_kernels=1,
            expected_num_block_pointers=1,
            atol=p * 0.06,
            rtol=0.06,
        )

    @xfail_if_tensor_descriptor
    def test_pointwise_index_order(self):
        """
        Test the order of indices in pointwise kernels. Expect Z to be the leading dim,
        then Y, then X.
        """

        inps = [
            self._discontiguous_tensor((5, 5, 5), device=self.device) for _ in range(2)
        ]

        result, (triton_code,) = self._run_and_compare(
            torch.add,
            *inps,
            expected_num_triton_kernels=1,
            expected_num_block_pointers=3,
            config_patches={
                "triton.max_tiles": 3,
                "triton.prefer_nd_tiling": True,
            },
        )

        # Check the load and store for block pointer strides.
        load_lines, store_lines, index_lines = tuple(
            self._get_lines_containing_substr(triton_code, substr)
            for substr in ("tl.load", "tl.store", "index =")
        )
        self.assertExpectedInline(
            load_lines,
            """\
    tmp0 = tl.load(tl.make_block_ptr(in_ptr0, shape=[5, 5, 5], strides=[100, 10, 1], block_shape=[Z0_BLOCK, YBLOCK, XBLOCK], order=[2, 1, 0], offsets=[z0_offset, yoffset, xoffset]), boundary_check=[0, 1, 2])
    tmp1 = tl.load(tl.make_block_ptr(in_ptr1, shape=[5, 5, 5], strides=[100, 10, 1], block_shape=[Z0_BLOCK, YBLOCK, XBLOCK], order=[2, 1, 0], offsets=[z0_offset, yoffset, xoffset]), boundary_check=[0, 1, 2])""",
        )

        self.assertExpectedInline(
            store_lines,
            """    tl.store(tl.make_block_ptr(out_ptr0, shape=[5, 5, 5], strides=[25, 5, 1], block_shape=[Z0_BLOCK, YBLOCK, XBLOCK], order=[2, 1, 0], offsets=[z0_offset, yoffset, xoffset]), tl.broadcast_to(tmp2, [Z0_BLOCK, YBLOCK, XBLOCK]).to(tl.float32), boundary_check=[0, 1, 2])""",
        )

        # Check the indices. These are used for non-block pointers.
        self.assertExpectedInline(
            index_lines,
            """\
    z0_index = z0_offset + tl.arange(0, Z0_BLOCK)[:, None, None]
    yindex = yoffset + tl.arange(0, YBLOCK)[None, :, None]
    xindex = xoffset + tl.arange(0, XBLOCK)[None, None, :]""",
        )

    def test_expand_clone_broadcast(self):
        """
        Test expand followed by clone. This uses an explicit Triton broadcast.
        """
        base_size = (1, 32)
        expanded_size = (32, 32)

        def foo(x):
            return x.expand(*expanded_size).clone()

        inps = [torch.randn(base_size, device=self.device)]
        result, (triton_code,) = self._run_and_compare(
            foo,
            *inps,
            expected_num_triton_kernels=1,
            expected_num_block_pointers=2,
            config_patches={
                "triton.max_tiles": 3,
                "triton.prefer_nd_tiling": True,
            },
        )

        # We should only need one broadcast.
        num_broadcasts = triton_code.count("tl.broadcast_to")
        self.assertEqual(num_broadcasts, 1)

    def test_reduction_fused_with_as_strided_scatter_broadcast_error(self):
        # Regression test for a fused pointwise+reduction kernel where the side
        # output is materialized through as_strided_scatter. The pointwise load
        # is rank-expanded to match the reduction loop, and the immediate store
        # must preserve that singleton reduction dimension instead of lowering a
        # [XBLOCK, 1] temporary to a [XBLOCK] store.
        def fn(a, b, table):
            dst = torch.zeros(
                (a.shape[0], a.shape[1], a.shape[2] + 1),
                dtype=a.dtype,
                device=a.device,
            )
            side = torch.as_strided_scatter(
                dst, a, list(a.shape), list(dst.stride()), 1
            )
            gathered = torch.embedding(table, a)
            reduced = (b + gathered.unsqueeze(0)).sum(-1)
            return side, reduced

        device = torch.device(self.device)
        base = torch.randint(0, 1024, (4, 64, 1), dtype=torch.int64, device=device)
        a = base.expand(4, 64, 32)
        b = torch.randn((4, 64, 32, 128), dtype=torch.float32, device=device)
        table = torch.randn((1024, 128), dtype=torch.float32, device=device)

        self._run_and_compare(
            fn,
            a,
            b,
            table,
            atol=3e-5,
            config_patches={
                "triton.persistent_reductions": False,
                "triton.max_tiles": 2,
            },
            expected_num_triton_kernels=2,
        )

    def test_mul_broadcast_multi_output(self):
        def foo(x, y, z):
            a = x * y
            b = 128.0
            c = a * b
            d = a * z
            e = x * z
            return a, c, d, e

        inps = [
            torch.randn((8, 11, 128), device=self.device),
            torch.randn((128,), device=self.device),
            torch.randn((8, 11, 128), device=self.device),
        ]
        result, (triton_code,) = self._run_and_compare(
            foo,
            *inps,
            expected_num_triton_kernels=1,
            expected_num_block_pointers=7,
            config_patches={
                "triton.max_tiles": 3,
                "triton.prefer_nd_tiling": True,
            },
        )

        # Check that the tiling is 2D, even though we allow up to 3D.
        # Singleton splits should be discarded.
        self._assert_pointwise_ndims(triton_code, 2)

    # Integration test to ensure that matched dims & strides from match_mod_div_expr
    # are unsigned and signed integers respectively. This test case has the following
    # index:=(ModularIndexing(xindex, 4, 4)) + 4*(ModularIndexing(xindex, 32, 2))
    # and the match below is a candidate that is invalid:
    # match={
    #   dim_mod4_: 32, dim_mod3_: 2, stride_mod3_: 4, dim_mod2_: 1/16,
    #   dim_mod1_: 4, stride_mod1_: 1, stride_mod4_: 0, stride_mod2_: 0, stride_mod0_: 0
    # }
    # This is now fixed by ensuring that wild symbols only match integers
    def test_ensure_integral_dims_and_strides(self):
        def model(data, *args):
            return torch.nn.functional.unfold(data, *args)

        data = torch.zeros(
            [2, 3, 5, 5], dtype=torch.float16, requires_grad=True, device=self.device
        )
        args = [2, 1, 0, 1]
        _, code = self._run_and_compare(
            model,
            data,
            *args,
            expected_num_triton_kernels=1,
            expected_num_block_pointers=None,
            compile_kwargs={"fullgraph": True},
        )
        self.assertIn(self.block_descriptor_constructor_str, "\n".join(code))

    # Integration test to test block analysis with index expressions using
    # negative strides.
    # This test case has the following index:
    # index_relative_to_xyr_index = -256*((xindex//64)) - (ModularIndexing(xindex, 1, 8))
    #    - 16*(ModularIndexing(xindex, 8, 8)) + 1911
    # subexpr = -256*((xindex//64)) - (ModularIndexing(xindex, 1, 8)) - 16*(ModularIndexing(xindex, 8, 8))
    # Block analysis should produce the following:
    # BlockParameters(
    #   shape=[8, 8, 8],
    #   block_shape=[((XBLOCK + 63)//64), Min(8, ((XBLOCK + 7)//8)), Min(8, XBLOCK) ],
    #   strides=[-256, -16, -1],
    #   offsets=[(xoffset//64), ModularIndexing(xoffset, 8, 8), ModularIndexing(xoffset, 1, 8)]
    #   )
    # constant_offset = 1911
    @xfail_if_tensor_descriptor
    def test_negative_strides(self):
        def model(x, y):
            # Slice in reverse order via a negative stride
            return torch.flip(x, [0, 1, 2]) + y

        x, y = (
            self._discontiguous_tensor((8, 8, 8), device=self.device) for _ in range(2)
        )
        self._run_and_compare(
            model,
            x,
            y,
            expected_num_triton_kernels=1,
            expected_num_block_pointers=3,
        )

    @config.patch("triton.prefer_nd_tiling", True)
    @config.patch("triton.max_tiles", 3)
    @parametrize(
        "block_multiple, ynumel_exceed_ygrid_size, include_z",
        [
            # No boundary check in all dimensions
            [True, False, True],
            # No xdim boundary check, ydim is checked since > max_ygrid
            # z dim can be used since its not included
            [True, True, False],
            # Boundary check in all dimensions
            # skip triton_cpu very slow test > 1000s
            subtest(
                [False, False, True], decorators=[test_torchinductor.skip_if_triton_cpu]
            ),
        ],
    )
    @xfail_if_tensor_descriptor
    def test_boundary_check(self, block_multiple, ynumel_exceed_ygrid_size, include_z):
        @dataclasses.dataclass
        class InputShape:
            x: int
            y: int
            z0_: int | None = None

            def to_list(self):
                out = [self.y, self.x]
                if self.z0_ is not None:
                    out.insert(0, self.z0_)
                return out

        BLOCK_SIZE = 8
        DIM_SIZE = BLOCK_SIZE if block_multiple else BLOCK_SIZE + 1
        shape = InputShape(DIM_SIZE, DIM_SIZE, DIM_SIZE if include_z else None)
        if ynumel_exceed_ygrid_size:
            shape.y = math.ceil(get_max_y_grid()) * shape.y + shape.y

        # Use fixed block sizes to avoid having to generate very large input tensors
        class FixedBlockSizeChoices(InductorChoices):
            def triton_kernel_kwargs(self, kernel_cls, features, groups, kernel_kwargs):
                block_sizes = {
                    f"{prefix.upper()}BLOCK": BLOCK_SIZE
                    for prefix, size in dataclasses.asdict(shape).items()
                    if size is not None
                }
                kernel_kwargs["fixed_config"] = FixedTritonConfig(block_sizes)
                return kernel_kwargs

        a = self._discontiguous_tensor(shape.to_list(), device=self.device)
        b_shape = shape.to_list()
        b_shape[-1] = 1
        b = self._discontiguous_tensor(b_shape, device=self.device)

        def func(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b

        with V.set_choices_handler(FixedBlockSizeChoices()):
            result, code = self._run_and_compare(
                func,
                a,
                b,
                expected_num_triton_kernels=1,
                expected_num_block_pointers=3,
            )

            code = code[0]
            if block_multiple:
                if ynumel_exceed_ygrid_size:
                    self.assertIn(
                        "yoffset = (tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)) * YBLOCK",
                        code,
                    )
                    # Only the y dimension should be boundary checked
                    # a, b, and output
                    self.assertEqual(code.count("boundary_check=[0]"), 3)
                else:
                    # No boundary checking
                    self.assertNotIn("boundary_check", code)
            else:
                # Loading a
                self.assertTrue("boundary_check=[0, 1, 2]" in code)
                # Loading b
                self.assertTrue("boundary_check=[0, 1]" in code)

    @_grid_split_reduction_test
    @parametrize(
        "shape,dim,expected_num_block_pointers",
        [
            subtest(((100003,), 0, 3), name="1d"),
            subtest(((8, 100004), 1, 4), name="2d_inner"),
            subtest(((100003, 8), 0, 4), name="2d_outer"),
            subtest(((8, 131072), 1, 4), name="2d_pow2"),
            subtest(((2, 2, 100004), 2, 4), name="3d_inner"),
            subtest(((4, 20011, 8), 1, 4), name="3d_middle"),
            subtest(((20011, 4, 8), 0, 4), name="3d_outer"),
            subtest(((2, 2, 2, 100004), 3, 4), name="4d_inner"),
            subtest(((2, 4, 20011, 8), 2, 4), name="4d_middle2"),
            subtest(((2, 20011, 4, 8), 1, 4), name="4d_middle1"),
            subtest(((20011, 2, 4, 8), 0, 4), name="4d_outer"),
            subtest(((4, 20011, 12), 1, 4), name="non_pow2_kept_dim_3d"),
            subtest(((2, 4, 20011, 12), 2, 4), name="non_pow2_kept_dim_4d"),
            subtest(((100003, 4, 8), 0, 4), name="large_extent_3d_outer"),
            subtest(((4, 100003, 8), 1, 4), name="large_extent_3d_middle"),
            subtest(((2, 100003, 4, 8), 1, 4), name="large_extent_4d_middle1"),
            subtest(((2, 4, 100003, 8), 2, 4), name="large_extent_4d_middle2"),
        ],
    )
    def test_grid_split_reduction_shapes_and_indexing(
        self, shape, dim, expected_num_block_pointers
    ):
        x = torch.randn(*shape, device=self.device)
        self._run_grid_split_reduction(
            lambda t: t.sum(dim),
            x,
            expected_num_block_pointers=expected_num_block_pointers,
            expected_reduction_extent=shape[dim],
            atol=1e-2,
            rtol=1e-2,
        )

    @_grid_split_reduction_test
    @parametrize("reduction_fn,make_input,atol,rtol", _grid_split_semantics_subtests())
    def test_grid_split_reduction_semantics(self, reduction_fn, make_input, atol, rtol):
        self._run_grid_split_reduction(
            reduction_fn,
            make_input(self.device),
            atol=atol,
            rtol=rtol,
        )

    @_grid_split_reduction_test
    def test_grid_split_reduction_fuses_two_reductions(self):
        x = torch.randn(8, 100008, device=self.device)
        # One fused stage 1 and separate sum and amax stage 2s.
        _, code = self._run_and_compare(
            lambda t: (t.sum(dim=1), t.amax(dim=1)),
            x,
            expected_num_triton_kernels=3,
            expected_num_block_pointers=self._expected_descriptor_count(7, 5),
            atol=1e-2,
            rtol=1e-2,
        )
        split_kernels = [
            kernel
            for program in code
            for kernel in program.split("@triton.jit")[1:]
            if "rsplit_start" in kernel
        ]
        self.assertEqual(len(split_kernels), 1)

    @_grid_split_reduction_test
    def test_grid_split_reduction_fusion_with_different_kept_dim_order(self):
        # Padding keeps the kept dims from merging, so the two stage-1 nodes
        # order them differently.
        x = torch.randn(4, 8, 100008, device=self.device)[:, :6]
        v = torch.randn(100008, device=self.device)

        def f(x, v):
            return (x * v).sum(-1), (x.transpose(0, 1) * v).sum(-1)

        _, code = self._run_and_compare(
            f,
            x,
            v,
            expected_num_triton_kernels=3,
            expected_num_block_pointers=self._expected_descriptor_count(8, 6),
            atol=1e-2,
            rtol=1e-2,
        )
        split_kernels = [
            kernel
            for program in code
            for kernel in program.split("@triton.jit")[1:]
            if "rsplit_start" in kernel
        ]
        self.assertEqual(len(split_kernels), 1, "\n".join(code))

    @_grid_split_reduction_test
    @parametrize(
        "fn,online_softmax,expected_grid_split,num_kernels,descriptors,atol",
        [
            # Welford and online softmax are multi-output reductions, which keep
            # the classic split.
            subtest(
                (
                    lambda t: torch.nn.functional.layer_norm(t, t.shape[-1:]),
                    True,
                    False,
                    3,
                    (12, 12),
                    1e-4,
                ),
                name="layer_norm",
            ),
            # Softmax outputs are ~1e-5 here, so atol must be far smaller to catch
            # a denominator that misses one partition.
            subtest(
                (lambda t: torch.softmax(t, dim=-1), True, False, 3, (10, 10), 1e-9),
                name="online_softmax",
            ),
            # Grid-split stage 1 for the max and for the sum of exponentials.
            subtest(
                (lambda t: torch.softmax(t, dim=-1), False, True, 5, (13, 11), 1e-9),
                name="two_pass_softmax",
            ),
        ],
    )
    def test_grid_split_reduction_normalization(
        self, fn, online_softmax, expected_grid_split, num_kernels, descriptors, atol
    ):
        x = torch.randn(8, 100008, device=self.device)
        _, code = self._run_and_compare(
            fn,
            x,
            expected_num_triton_kernels=num_kernels,
            expected_num_block_pointers=self._expected_descriptor_count(*descriptors),
            config_patches={"online_softmax": online_softmax},
            atol=atol,
            rtol=1e-4,
        )
        self.assertEqual("rsplit_start" in "\n".join(code), expected_grid_split)

    @_grid_split_reduction_test
    def test_grid_split_reduction_multi_axis_falls_back(self):
        x = torch.randn(4, 257, 257, device=self.device)
        self._run_grid_split_reduction(
            lambda t: t.sum(dim=(1, 2)),
            x,
            expected_grid_split=False,
            expected_num_block_pointers=None,
            atol=1e-2,
            rtol=1e-2,
        )

    @config.patch(
        {
            "triton.cooperative_reductions": False,
            "split_reductions": True,
            "triton.split_reductions_as_grid": False,
            "padding_stride_threshold": 0,
            **tiled_reduction_config,
        }
    )
    def test_grid_split_reduction_flag_off(self):
        x = torch.randn(8, 100003, device=self.device)
        self._run_grid_split_reduction(
            lambda t: t.sum(dim=1),
            x,
            expected_grid_split=False,
            expected_num_block_pointers=3,
            atol=1e-2,
            rtol=1e-2,
        )

    @_grid_split_reduction_test
    @config.patch(
        {"triton.use_block_ptr": False, "triton.use_tensor_descriptor": False}
    )
    def test_grid_split_reduction_plain_load(self):
        x = torch.randn(8, 100003, device=self.device)
        _, code = self._run_and_compare(
            lambda t: t.sum(dim=1),
            x,
            expected_num_triton_kernels=2,
            atol=1e-2,
            rtol=1e-2,
        )
        joined = "\n".join(code)
        self.assertIn("rsplit_start", joined)
        self.assertIn("tl.load(", joined)
        self.assertNotIn("tl.make_block_ptr", joined)

    @_grid_split_reduction_test
    # Counts the kernels of one compile, and dual_index_dtype_kernels adds an int64
    # version; test_dual_index_dtype_kernels_block_pointers covers it.
    @config.patch(dual_index_dtype_kernels=False)
    def test_grid_split_reduction_dynamic_shape(self):
        x = torch.randn(8, 100003, device=self.device)
        torch._dynamo.mark_dynamic(x, 1)
        if self._uses_tma():
            # TMA needs 16-byte aligned outer strides, which a dynamic stride
            # cannot guarantee, so stage-1 loads without a descriptor.
            _, code = self._run_and_compare(
                lambda t: t.sum(dim=1),
                x,
                expected_num_triton_kernels=2,
                atol=1e-2,
                rtol=1e-2,
            )
            self.assertIn("rsplit_start", "\n".join(code))
            return
        self._run_grid_split_reduction(
            lambda t: t.sum(dim=1),
            x,
            expected_num_block_pointers=None,
            expected_reduction_extent=re.compile(r"\bks\d+\b"),
            atol=1e-2,
            rtol=1e-2,
        )


@config.patch("triton.split_reductions_as_grid", True)
@instantiate_parametrized_tests
class GridSplitFeatureTest(InductorTestCase):
    @parametrize("reduction_type", ["sum", "prod", "max", "min"])
    @parametrize("reduction_ranges", [[11], [1, 11, 1], [2**31 - 1]])
    @parametrize("split", [3, 16])
    def test_grid_split_ir_is_partitioned_without_tag(
        self, reduction_type, reduction_ranges, split
    ):
        graph = mock.Mock()
        stage1_buf = mock.Mock(spec=ir.ComputedBuffer)
        graph.name_to_buffer = {"stage1": stage1_buf}
        graph.sizevars.optimization_hint.return_value = 1
        intermediate = mock.Mock()
        intermediate.get_name.return_value = "stage1"
        scalar_ops = mock.Mock()
        bits = 32 if split * ((max(reduction_ranges) - 1) // split + 1) < 2**31 else 64

        def wrap_index(expr, dtype):
            return (int(expr) + 2 ** (bits - 1)) % 2**bits - 2 ** (bits - 1)

        scalar_ops.index_expr.side_effect = wrap_index
        scalar_ops.constant.side_effect = lambda value, dtype: value
        scalar_ops.ge.side_effect = lambda a, b: a >= b
        scalar_ops.lt.side_effect = lambda a, b: a < b
        scalar_ops.logical_and.side_effect = lambda a, b: a and b
        scalar_ops.where.side_effect = lambda mask, a, b: a if mask else b

        with (
            V.set_graph_handler(graph),
            V.set_ops_handler(scalar_ops),
            mock.patch.object(
                ir.TensorBox, "create", side_effect=[intermediate, mock.Mock()]
            ) as create,
        ):
            ir.Reduction.create_multilayer_split_as_grid(
                torch.device("cuda"),
                torch.float32,
                torch.float32,
                lambda index, rindex: ir.ops.constant(sum(rindex) + 1, torch.float32),
                [],
                reduction_ranges,
                reduction_type,
                split,
                ReductionHint.INNER,
            )
            stage1 = create.call_args_list[0].args[0]
            stage1_buf._grid_split_factor = None
            extent = max(reduction_ranges)
            chunk = (extent + split - 1) // split
            default = ir.Reduction.default_value(reduction_type, torch.float32)
            for p in range(split):
                samples = (
                    range(extent)
                    if extent == 11
                    else (0, p * chunk - 1, p * chunk, extent - 1)
                )
                for r in samples:
                    if not 0 <= r < extent:
                        continue
                    rindex = [r] if len(reduction_ranges) == 1 else [0, r, 0]
                    expected = r + 1 if p * chunk <= r < (p + 1) * chunk else default
                    self.assertEqual(stage1.inner_fn([p], rindex).value, expected)

    @parametrize(
        "extent,split,expected",
        [
            (2**31 - 1, 13, torch.int64),
            (2**31 - 1, 16384, torch.int64),
            (100003, 13, torch.int32),
            (2**31 - 2, 7, torch.int32),
        ],
    )
    @parametrize("dynamic", [False, True])
    def test_grid_split_index_dtype(self, extent, split, expected, dynamic):
        import sympy

        from torch._dynamo.source import ConstantSource
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        shape_env = ShapeEnv()
        reduction_numel = (
            shape_env.create_symbol(
                extent, ConstantSource("grid_split_extent"), DimDynamic.DYNAMIC
            )
            if dynamic
            else sympy.Integer(extent)
        )
        features = mock.Mock(spec=SIMDKernelFeatures)
        features.numel = sympy.Integer(split)
        features.reduction_numel = reduction_numel
        features.get_grid_split.return_value = split
        features.indexing_scheduler_nodes.return_value = []
        features.any_index_expr_overflows_int32.return_value = False
        # select_index_dtype reads these helpers; run the real ones on the mock.
        features._index_dtype_numel.side_effect = lambda: (
            SIMDKernelFeatures._index_dtype_numel(features)
        )
        features._index_dtype_buffers.return_value = []
        graph = mock.Mock(sizevars=SizeVarAllocator(shape_env))
        with V.set_graph_handler(graph):
            self.assertEqual(SIMDKernelFeatures.select_index_dtype(features), expected)

    def test_grid_split_dynamic_chunk_does_not_overflow(self):
        import sympy

        from torch.utils._sympy.functions import FloorDiv

        extent = sympy.Symbol("extent", integer=True, positive=True)
        expr = ir.grid_split_chunk(extent, 7)

        def evaluate(expr):
            if expr == extent:
                return 2**31 - 2
            if isinstance(expr, sympy.Integer):
                return int(expr)
            args = [evaluate(arg) for arg in expr.args]
            if isinstance(expr, FloorDiv):
                value = args[0] // args[1]
            elif isinstance(expr, sympy.Add):
                value = sum(args)
            elif isinstance(expr, sympy.Mul):
                value = math.prod(args)
            else:
                raise AssertionError(f"unexpected expression: {expr}")
            return (value + 2**31) % 2**32 - 2**31

        self.assertEqual(evaluate(expr), 306783378)

    def test_grid_split_program_id_comes_from_x_tree(self):
        x_tree = mock.Mock(prefix="x", is_reduction=False)
        kernel = mock.Mock(
            split_as_grid_reduction=13,
            numels={"x": 13},
            range_trees=[x_tree, mock.Mock(is_reduction=True, numel=100003)],
        )
        kernel.features.reduction_numel = 100003
        kernel.iteration_ranges_get_pid.return_value = "tl.program_id(0).to(tl.int64)"
        graph = mock.Mock()
        graph.sizevars.statically_known_equals.side_effect = lambda a, b: a == b
        with V.set_graph_handler(graph):
            TritonKernel.init_split_as_grid_reduction(kernel)
        kernel.iteration_ranges_get_pid.assert_called_once_with(x_tree)
        code = kernel.body.splice.call_args.args[0]
        self.assertIn("rsplit_id = tl.program_id(0).to(tl.int64)", code)
        self.assertIn("rsplit_chunk = (rnumel - 1) // 13 + 1", code)

    def test_grid_split_special_fusion_is_rejected(self):
        from torch._inductor.scheduler import (
            MixOrderReduction,
            NestedReduction,
            SchedulerNode,
        )

        node = mock.Mock(spec=SchedulerNode)
        node.node = mock.Mock(spec=ir.ComputedBuffer)
        node.node._grid_split_factor = 2
        node.is_reduction.return_value = True
        node.get_nodes.return_value = [node]
        with config.patch("triton.mix_order_reduction", True):
            self.assertFalse(MixOrderReduction.can_fuse(node, node))
        self.assertFalse(NestedReduction.can_fuse(node, node))

    @parametrize("other_split,expected", [(None, False), (4, False), (2, True)])
    @parametrize("other_group", [(8, 16), (16, 8)])
    def test_grid_split_reduction_fusion(self, other_split, expected, other_group):
        nodes = []
        for factor in (2, other_split):
            node = mock.Mock()
            node.node = mock.Mock(spec=ir.ComputedBuffer)
            node.node._grid_split_factor = factor
            node.group = (None, (8, 16))
            node.is_reduction.return_value = True
            node.is_split_scan.return_value = False
            node.is_native_matmul.return_value = False
            node.get_nodes.return_value = [node]
            nodes.append(node)

        nodes[1].group = (None, other_group)
        graph = mock.Mock()
        graph.sizevars.statically_known_equals.side_effect = lambda a, b: a == b
        scheduling = mock.Mock()
        scheduling._native_matmul_row_split.return_value = None
        with V.set_graph_handler(graph):
            self.assertEqual(
                SIMDScheduling.can_fuse(scheduling, *nodes),
                expected and other_group == (8, 16),
            )

    def test_grid_split_tiling_falls_back_for_incompatible_kept_dims(self):
        from torch._inductor.scheduler import SchedulerNode
        from torch._inductor.sizevars import SizeVarAllocator

        def stage1_node(kept):
            node = mock.Mock(spec=SchedulerNode)
            node.node = mock.Mock(spec=ir.ComputedBuffer)
            node.node._grid_split_factor = 2
            node.node.get_reduction_type.return_value = "sum"
            node.get_ranges.return_value = ([*kept, 2], [16])
            return node

        graph = mock.Mock()
        graph.sizevars = SizeVarAllocator()
        with (
            V.set_graph_handler(graph),
            config.patch("triton.coalesce_tiling_analysis", False),
        ):
            selection = SIMDScheduling.select_tiling_with_memory(
                [stage1_node([4, 6]), stage1_node([6, 4])], 48, 16
            )
        self.assertEqual(selection.tiling, SIMDScheduling.create_tiling([24, 2], [16]))

    @parametrize("pointwise_numel,expected", [(128, False), (8, False)])
    @parametrize("reverse", [False, True])
    def test_grid_split_pointwise_fusion(self, pointwise_numel, expected, reverse):
        reduction = mock.Mock()
        reduction.node = mock.Mock(spec=ir.ComputedBuffer)
        reduction.node._grid_split_factor = 2
        reduction.group = (None, (8, 16))
        reduction.is_reduction.return_value = True
        reduction.is_split_scan.return_value = False
        reduction.get_nodes.return_value = [reduction]
        pointwise = mock.Mock()
        pointwise.group = (None, (pointwise_numel, 1))
        pointwise.is_reduction.return_value = False
        pointwise.is_split_scan.return_value = False
        pointwise.get_nodes.return_value = [pointwise]
        nodes = [reduction, pointwise] if reverse else [pointwise, reduction]
        scheduling = SIMDScheduling(mock.Mock())

        self.assertEqual(scheduling.can_fuse(*nodes), expected)

    @parametrize("split", [None, 4])
    def test_grid_split_benchmark_kernel(self, split):
        node = mock.Mock()
        node.group = (None, (8, 16))
        node.is_template.return_value = False
        node.is_reduction.return_value = True
        features = mock.Mock()
        features.get_grid_split.return_value = split
        features.indexing_node_schedule = features.node_schedule
        scheduling = mock.Mock(spec=SIMDScheduling)
        scheduling._kernel_features_from_nodes.return_value = features
        scheduling.kernel_type = mock.Mock()
        scheduling.kernel_type.return_value.codegen_kernel.return_value = (
            "benchmark source"
        )
        scheduling.get_tiling_and_scores.return_value = ({"x": 4, "r0_": 16}, None)
        scheduling._collect_config_patches.return_value = {}

        with config.patch("triton.coalesce_tiling_analysis", False):
            SIMDScheduling.generate_kernel_code_from_nodes(
                scheduling, [node], benchmark_kernel=True
            )

        kwargs = scheduling.kernel_type.call_args.kwargs
        if split is None:
            self.assertNotIn("split_as_grid_reduction", kwargs)
        else:
            self.assertEqual(kwargs["split_as_grid_reduction"], split)
            self.assertIs(kwargs["override_cooperative_reduction"], False)
            self.assertIs(kwargs["override_persistent_reduction"], False)

    def test_grid_split_factor_must_be_consistent(self):
        class FakeComputedBuffer:
            def __init__(self, factor):
                self._grid_split_factor = factor

        with mock.patch.object(ir, "ComputedBuffer", FakeComputedBuffer):
            for factors in ((2, 4), (2, None)):
                # spec keeps cache_on_self from reading a Mock attribute.
                features = mock.Mock(spec=["reduction_nodes"])
                features.reduction_nodes.return_value = [
                    mock.Mock(node=FakeComputedBuffer(factor)) for factor in factors
                ]
                with (
                    self.subTest(factors=factors),
                    self.assertRaisesRegex(
                        AssertionError, "one consistent grid split factor"
                    ),
                ):
                    SIMDKernelFeatures.get_grid_split(features)

    def test_grid_split_node_is_partitioned_out_of_combo(self):
        from torch._inductor.codegen.triton_combo_kernel import ComboKernel

        nodes = [mock.Mock(), mock.Mock()]
        node_info_map = {}
        for node, split in zip(nodes, (4, None)):
            node.read_writes.reads = OrderedSet()
            node.read_writes.writes = OrderedSet()
            features = mock.Mock()
            features.get_grid_split.return_value = split
            node_info_map[node] = mock.Mock(
                features=features, tiling={"x": 8, "r0_": 16}
            )

        self.assertEqual(
            ComboKernel._base_horizontal_partition(
                nodes, mock.Mock(), node_info_map, custom_algorithm=False
            ),
            [[nodes[0]], [nodes[1]]],
        )
        node_info_map[nodes[0]].features.get_grid_split.return_value = None
        self.assertEqual(
            ComboKernel._base_horizontal_partition(
                nodes, mock.Mock(), node_info_map, custom_algorithm=False
            ),
            [nodes],
        )


@unittest.skipIf(not HAS_GPU, "requires triton GPU backend")
@requires_block_ptr
@config.patch("triton.use_block_ptr", True)
@instantiate_parametrized_tests
class TritonBlockPointerTestGPU(BlockDescriptorTestBase):
    device = GPU_TYPE

    def test_dual_index_dtype_kernels_block_pointers(self):
        """With dual_index_dtype_kernels, a dynamic-shape kernel gets an int32 version,
        which uses the same block pointers as the kernel generated without
        dual_index_dtype_kernels, and an int64 version, which uses none: Inductor only
        uses block pointers when the index dtype is int32, a workaround for
        triton#2821."""
        x = self._discontiguous_tensor((4, 8), self.device)
        y = self._discontiguous_tensor((4, 8), self.device)

        def compile_code(dual: bool) -> str:
            torch._dynamo.reset()
            with config.patch(
                {"dual_index_dtype_kernels": dual, "triton.prefer_nd_tiling": False}
            ):
                compiled = torch.compile(torch.div, dynamic=True)
                result, (code,) = run_and_get_code(compiled, x, y)
            self.assertEqual(result, torch.div(x, y))
            return code

        flag_off = compile_code(False).count("tl.make_block_ptr")
        self.assertGreater(flag_off, 0)
        # Each kernel's source, from its `def` to the next top-level line.
        kernel_sources = re.findall(
            r"def (triton_\w+_i(?:32|64)_\d+)\((.*?)(?=\n\S|\Z)",
            compile_code(True),
            flags=re.DOTALL,
        )
        counts = sorted(
            ("i64" if "_i64_" in name else "i32", source.count("tl.make_block_ptr"))
            for name, source in kernel_sources
        )
        self.assertEqual(counts, [("i32", flag_off), ("i64", 0)])

    def test_as_strided_with_storage_offset(self):
        def fn(x):
            return x.as_strided((4, 4), (128, 16), storage_offset=8) + 1

        x = torch.randn(512, device=self.device)
        _, code = self._run_and_compare(fn, x, compile_kwargs={"fullgraph": True})
        self.assertIn("tl.make_block_ptr(in_ptr0", "\n".join(code))

    @_grid_split_reduction_test
    def test_grid_split_reduction_with_pointwise_output(self):
        class SplitThirteen(InductorChoices):
            def reduction_split_factor(self, *args, **kwargs):
                return 13

        def f(x, w):
            return x.sum(), x[None, :] * w[:, None]

        x = torch.linspace(1, 2, 100003, device=self.device)
        w = torch.arange(1, 14, device=self.device, dtype=x.dtype)
        with V.set_choices_handler(SplitThirteen()):
            _, code = self._run_and_compare(
                f,
                x,
                w,
                expected_num_triton_kernels=3,
                atol=1e-2,
                rtol=1e-5,
            )
        self.assertIn("rsplit_start", "\n".join(code))

    @_grid_split_reduction_test
    def test_grid_split_reduction_survives_choices_override(self):
        class OverrideReductionMode(InductorChoices):
            def triton_kernel_kwargs(self, kernel_cls, features, groups, kernel_kwargs):
                kernel_kwargs.pop("split_as_grid_reduction", None)
                kernel_kwargs["override_persistent_reduction"] = True
                return kernel_kwargs

        x = torch.randn(8, 100003, device=self.device)
        with V.set_choices_handler(OverrideReductionMode()):
            self._run_grid_split_reduction(
                lambda t: t.sum(dim=1),
                x,
                atol=1e-2,
                rtol=1e-2,
            )

    @config.patch(
        {
            "triton.cooperative_reductions": False,
            "split_reductions": True,
            "triton.split_reductions_as_grid": True,
            "test_configs.runtime_triton_dtype_assert": True,
            "test_configs.runtime_triton_shape_assert": True,
        }
    )
    @parametrize(
        "shape,dim,num_block_pointers,extra_config",
        [
            subtest(((100003,), 0, 3, {}), name="1d"),
            subtest(((8, 100003), 1, 4, {}), name="2d"),
            subtest(((4, 20011, 8), 1, 4, {}), name="3d_middle"),
            subtest(((2, 4, 20011, 8), 2, 4, {}), name="4d_middle"),
            # One tile is left for the kept dims, so they are merged.
            subtest(
                ((2, 4, 20011, 8), 2, None, {"triton.max_tiles": 2}),
                name="4d_middle_max_tiles_2",
            ),
        ],
    )
    def test_grid_split_reduction_default_tiling_config(
        self, shape, dim, num_block_pointers, extra_config
    ):
        # Only the grid-split flag is set: no tiled-reduction config.
        x = torch.randn(*shape, device=self.device)
        _, code = self._run_and_compare(
            lambda t: t.sum(dim),
            x,
            expected_num_triton_kernels=2,
            expected_num_block_pointers=num_block_pointers,
            config_patches=extra_config,
            atol=1e-2,
            rtol=1e-2,
        )
        if num_block_pointers is None:
            self.assertIn("rsplit_start", "\n".join(code))
        else:
            self._assert_grid_split_reduction(code, shape[dim])


test_torchinductor.copy_tests(CommonTemplate, TritonBlockPointerTestGPU, GPU_TYPE)


def _triton_cpu_supports_tensor_descriptor() -> bool:
    # A CPU backend existing does not imply tensor descriptor support; older
    # builds register the backend without the driver API.
    # Internal-only: stable is an old (3.5-era) frontend with a retrofitted
    # 3.8-based CPU backend; drop this once stable is upgraded to 3.8.
    try:
        from triton.backends.cpu.driver import CPUDriver
    except ImportError:
        return False
    return hasattr(CPUDriver, "tensor_descriptor")


@unittest.skipIf(
    not TRITON_HAS_CPU or not _triton_cpu_supports_tensor_descriptor(),
    "requires triton CPU backend with tensor descriptor support",
)
@config.patch({"triton.use_tensor_descriptor": True, "cpu_backend": "triton"})
@instantiate_parametrized_tests
class TritonTensorDescriptorTestCPU(BlockDescriptorTestBase):
    block_descriptor_constructor_str = "tl.make_tensor_descriptor"
    device = "cpu"


@unittest.skipUnless(
    platform_supports_tensor_descriptor(), "requires CUDA tensor descriptor support"
)
@config.patch({"triton.use_tensor_descriptor": True, "assume_aligned_inputs": True})
@instantiate_parametrized_tests
class TritonTensorDescriptorTestCUDA(BlockDescriptorTestBase):
    block_descriptor_constructor_str = "tl.make_tensor_descriptor"
    device = GPU_TYPE

    def test_3d_reduction_descriptor_respects_tensor_rank_limit(self):
        def reduce_3d(x):
            return torch.sum(x, dim=(3, 4, 5))

        inp = torch.empty_strided(
            (12, 3, 4, 4, 4, 4),
            (1536, 128, 4, 384, 32, 1),
            device=self.device,
        ).normal_()

        _result, (code,) = self._run_and_compare(
            reduce_3d,
            inp,
            config_patches={
                **tiled_reduction_config,
                "triton.max_tiles": 3,
            },
            rtol=1e-4,
            atol=1e-4,
        )

        self.assertIn("tl.load(in_ptr0 +", code)

    @config.patch({"triton.transpose_discontiguous_tensor_descriptor": True})
    @parametrize(
        "view_size,permute_order,num_tensor_descriptors,expect_transpose",
        [
            ((128,), (0,), 3, False),
            ((128, 128), (0, 1), 3, False),
            ((128, 64), (1, 0), 3, True),
            ((256, 32, 16), (2, 0, 1), 3, True),
            ((16, 32, 256), (2, 0, 1), 3, True),
        ],
    )
    def test_match_with_transpose(
        self,
        view_size: tuple[int],
        permute_order: tuple[int],
        num_tensor_descriptors: int,
        expect_transpose: bool,
    ):
        a = self._discontiguous_tensor(view_size, self.device)
        pre_permute_size = [1] * len(view_size)
        for i, value in zip(permute_order, view_size):
            pre_permute_size[i] = value
        b = self._discontiguous_tensor(pre_permute_size, self.device)
        b = b.permute(permute_order)

        def fn(a, b):
            return a * b

        result, (code,) = self._run_and_compare(
            fn,
            a,
            b,
            expected_num_block_pointers=num_tensor_descriptors,
            expected_num_triton_kernels=1,
            config_patches=tiled_reduction_config,
        )

        transpose_count = code.count("tl.trans")
        self.assertEqual(transpose_count, 1 if expect_transpose else 0)

    def test_rms_norm_backward_does_not_crash_with_tma(self):
        B, S, D = 1, 1024, 40096
        with torch.device(self.device):
            x = torch.randn(B, S, D, dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn(D, dtype=torch.bfloat16, requires_grad=True)

        def f(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            y = torch.rms_norm(x, (D,), w, 1e-5)
            return (y * 0.1).sum()

        compiled_f = torch.compile(f, backend="inductor", fullgraph=True)
        loss = compiled_f(x, w)
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(w.grad)

    @largeTensorTest("1GB", inductor=True)
    def test_large_tensor_pointwise(self):
        def fn(a):
            return a + 4

        t = torch.zeros(2**30 + 1, dtype=torch.int8, device=GPU_TYPE)
        compiled_fn = torch.compile(fn)
        actual = compiled_fn(t)
        self.assertTrue((actual == 4).all())

    @largeTensorTest("3GB", inductor=True)
    def test_large_input_small_output_uses_tma_store(self):
        def fn(a):
            return a[: 128 * 512].reshape(128, 512) + 4

        t = torch.zeros(2**31, dtype=torch.int8, device=GPU_TYPE)
        actual, (code,) = run_and_get_code(torch.compile(fn), t)
        self.assertEqual(actual, fn(t))
        self.assertIn("tl.program_id(0).to(tl.int64)", code)
        self.assertNotIn("tl.make_tensor_descriptor(in_ptr0", code)
        self.assertIn("tl.make_tensor_descriptor(out_ptr0", code)
        self.assertIn(".store([(xoffset).to(tl.int32)]", code)

    def test_slice_constant_offset_disables_tma(self):
        """TMA requires 16-byte aligned base; x[1:] with float32 yields 4-byte offset."""

        def fn(x):
            return x[1:] + 1

        x = torch.randn(1025, device=GPU_TYPE)
        result, (code,) = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(result, fn(x))
        self.assertIn("tl.load", code)

    def test_slice_view_dtype_unaligned_buffer(self):
        offset = 1

        def f(x):
            return x[2:].view(dtype=torch.float32) + 1

        x = torch.randn((128 + offset) * 2, dtype=torch.bfloat16, device=GPU_TYPE)
        expected = f(x)
        actual = torch.compile(f)(x)
        self.assertEqual(actual, expected)

    def test_persistent_reduction_store_small_rblock_skips_tma(self):
        """
        When a persistent reduction has rnumel < 16/element_size, the fixed
        R0_BLOCK cannot satisfy TMA's 16-byte minimum.  The store must fall
        back to scalar indexing instead of emitting an invalid descriptor.
        """

        def fn(x, running_mean, running_var, weight, bias):
            return torch.nn.functional.batch_norm(
                x, running_mean, running_var, weight, bias, training=True
            )

        # Input (2, 1): reduction over batch dim of size 2.
        # R0_BLOCK = next_power_of_2(2) = 2, so 2 * 4 bytes = 8 < 16.
        x = torch.randn(2, 1, device=GPU_TYPE)
        weight = torch.randn(1, device=GPU_TYPE)
        bias = torch.randn(1, device=GPU_TYPE)
        running_mean = torch.randn(1, device=GPU_TYPE)
        running_var = torch.randn(1, device=GPU_TYPE).abs()

        result, (code,) = run_and_get_code(
            torch.compile(fn), x, running_mean, running_var, weight, bias
        )
        expected = fn(x, running_mean, running_var, weight, bias)
        self.assertEqual(result, expected)
        # The store must fall back to scalar indexing, not TMA.
        self.assertIn("tl.store", code)
        self.assertNotIn("make_tensor_descriptor", code)

    def test_bool_dtype_skips_tma(self):
        """
        torch.bool buffers map to Triton tl.int1 which has no
        CUtensorMapDataType entry, so they should skip TMA.
        """

        def fn(a):
            return torch.logical_not(a)

        inp = torch.zeros(16, dtype=torch.bool, device=GPU_TYPE)
        self._run_and_compare(fn, inp, expected_num_block_pointers=0)


test_torchinductor.copy_tests(
    CommonTemplate,
    TritonTensorDescriptorTestCPU,
    "cpu",
    xfail_prop="_expected_failure_cpu_tensor_descriptor",
)

test_torchinductor.copy_tests(
    CommonTemplate,
    TritonTensorDescriptorTestCUDA,
    GPU_TYPE,
    xfail_prop="_expected_failure_cuda_tensor_descriptor",
)


class TestTilingExtra(InductorTestCase):
    @requires_gpu()
    def test_tiling_split_valid(self):
        import torch.nn.functional as F

        class GraphModule(torch.nn.Module):
            def forward(
                self,
                sub_dense0_w,  # f16[64, 80]
                sub_dense0_b,  # f16[64]
                s25,  # Sym(s25) - batch size
                s70,  # Sym(s70) - sequence length
                input_feat,  # f16[s25, s70, 80]
                sub_conv0_w,  # f16[64, 64, 5]
                sub_conv0_b,  # f16[64]
                sub_conv1_w,  # f16[32, 64, 5]
                sub_conv1_b,  # f16[32]
                sub_dense1_w,  # f16[64, 32]
                sub_dense1_b,  # f16[64]
                rot_inv_freq,  # f32[8]
                rot_attn_scale,  # f64[] cpu
                l0_norm_ff1_w,  # f16[64]
                l0_ff1_lin1_w,  # f16[256, 64]
                l0_ff1_lin2_w,  # f16[64, 256]
                l0_ff_res0,  # f64[] cpu
                l0_ff_res1,  # f64[] cpu
                l0_norm_attn_w,  # f16[64]
                l0_q_w,  # f16[64, 64]
                l0_k_w,  # f16[64, 64]
                l0_v_w,  # f16[64, 64]
                l0_o_w,  # f16[64, 64]
                l0_norm_conv_w,  # f16[64]
                l0_pw_conv1_w,  # f16[128, 64, 1]
                l0_dw_conv_w,  # f16[64, 1, 8]
                l0_bn_mean,  # f16[64]
                l0_bn_var,  # f16[64]
                l0_bn_w,  # f16[64]
                l0_bn_b,  # f16[64]
                l0_pw_conv2_w,  # f16[64, 64, 1]
                l0_conv_res0,  # f64[] cpu
                l0_conv_res1,  # f64[] cpu
                l0_norm_ff2_w,  # f16[64]
                l0_ff2_lin1_w,  # f16[256, 64]
                l0_ff2_lin2_w,  # f16[64, 256]
                l0_norm_out_w,  # f16[64]
                l1_norm_ff1_w,  # f16[64]
                l1_ff1_lin1_w,  # f16[256, 64]
                l1_ff1_lin2_w,  # f16[64, 256]
                l1_norm_attn_w,  # f16[64]
                l1_q_w,  # f16[64, 64]
                l1_k_w,  # f16[64, 64]
                l1_v_w,  # f16[64, 64]
                l1_o_w,  # f16[64, 64]
                l1_norm_conv_w,  # f16[64]
                l1_pw_conv1_w,  # f16[128, 64, 1]
                l1_dw_conv_w,  # f16[64, 1, 8]
                l1_bn_mean,  # f16[64]
                l1_bn_var,  # f16[64]
                l1_bn_w,  # f16[64]
                l1_bn_b,  # f16[64]
                l1_pw_conv2_w,  # f16[64, 64, 1]
                l1_norm_ff2_w,  # f16[64]
                l1_ff2_lin1_w,  # f16[256, 64]
                l1_ff2_lin2_w,  # f16[64, 256]
                l1_norm_out_w,  # f16[64]
                out_norm_w,  # f16[64]
            ):
                # Subsampler: dense_0 + relu
                linear = torch._C._nn.linear(input_feat, sub_dense0_w, sub_dense0_b)
                hidden_states = F.relu(linear, inplace=False)

                # Transpose for conv
                hidden_states_1 = hidden_states.transpose(1, 2)

                # Conv_0 with stride=2
                conv1d = torch.conv1d(
                    hidden_states_1, sub_conv0_w, sub_conv0_b, (2,), (0,), (1,), 1
                )
                hidden_states_2 = F.relu(conv1d, inplace=False)

                # Conv_1 with stride=2
                conv1d_1 = torch.conv1d(
                    hidden_states_2, sub_conv1_w, sub_conv1_b, (2,), (0,), (1,), 1
                )
                hidden_states_3 = F.relu(conv1d_1, inplace=False)

                # Transpose back
                hidden_states_4 = hidden_states_3.transpose(1, 2)

                # Dense_1
                hidden_states_5 = torch._C._nn.linear(
                    hidden_states_4, sub_dense1_w, sub_dense1_b
                )

                # Compute output sequence length: ((s70 - 5) // 4) - 1
                # Note: In the dynamo graph, torch.sym_sum is used, but we use direct arithmetic here
                sym_sum = s70 - 5
                floordiv = sym_sum // 4
                sym_sum_1 = floordiv - 1

                # Create position ids
                arange = torch.arange(sym_sum_1, device=GPU_TYPE)
                unsqueeze = arange.unsqueeze(0)

                # Rotary embedding computation
                getitem_3 = rot_inv_freq[(None, slice(None, None, None), None)]
                float_1 = getitem_3.float()
                expand = float_1.expand(1, -1, 1)
                inv_freq_expanded = expand.to(torch.device(GPU_TYPE, index=0))

                getitem_6 = unsqueeze[
                    (slice(None, None, None), None, slice(None, None, None))
                ]
                position_ids_expanded = getitem_6.float()

                # Rotary embedding frequency computation (autocast removed for tracing)
                float_3 = inv_freq_expanded.float()
                float_4 = position_ids_expanded.float()
                matmul = float_3 @ float_4
                freqs = matmul.transpose(1, 2)

                emb = torch.cat((freqs, freqs), dim=-1)

                cos = emb.cos()
                item = rot_attn_scale.item()
                cos_1 = cos * item

                sin = emb.sin()
                sin_1 = sin * item

                cos_2 = cos_1.to(dtype=torch.float16)
                sin_2 = sin_1.to(dtype=torch.float16)

                # Dropout (no-op in eval mode)
                hidden_states_6 = F.dropout(hidden_states_5, p=0.1, training=False)
                cos_3 = F.dropout(cos_2, p=0.0, training=False)
                sin_3 = F.dropout(sin_2, p=0.0, training=False)

                # Create attention mask
                cache_position = torch.arange(
                    sym_sum_1, device=GPU_TYPE, dtype=torch.int64
                )
                arange_4 = torch.arange(sym_sum_1, device=GPU_TYPE)

                q_indices = cache_position[(None, None, slice(None, None, None), None)]
                attention_mask = q_indices >= 0
                attention_mask_1 = attention_mask.expand(s25, -1, sym_sum_1, sym_sum_1)

                # ============ LAYER 0 ============
                # Feed forward 1
                layer_norm = F.layer_norm(
                    hidden_states_6, (64,), l0_norm_ff1_w, None, 1e-06
                )
                linear_2 = torch._C._nn.linear(layer_norm, l0_ff1_lin1_w, None)
                hidden_states_7 = F.silu(linear_2)
                hidden_states_8 = F.dropout(hidden_states_7, p=0.1, training=False)
                hidden_states_9 = torch._C._nn.linear(
                    hidden_states_8, l0_ff1_lin2_w, None
                )

                # Residual connection with weights
                item_5 = l0_ff_res0.item()
                mul_2 = item_5 * hidden_states_6
                item_6 = l0_ff_res1.item()
                mul_3 = item_6 * hidden_states_9
                hidden_states_10 = mul_2 + mul_3

                # Self attention
                normalized_hidden_states = F.layer_norm(
                    hidden_states_10, (64,), l0_norm_attn_w, None, 1e-06
                )

                linear_4 = torch._C._nn.linear(normalized_hidden_states, l0_q_w, None)
                view = linear_4.view((s25, sym_sum_1, -1, 16))
                query_states = view.transpose(1, 2)

                linear_5 = torch._C._nn.linear(normalized_hidden_states, l0_k_w, None)
                view_1 = linear_5.view((s25, sym_sum_1, -1, 16))
                key_states = view_1.transpose(1, 2)

                linear_6 = torch._C._nn.linear(normalized_hidden_states, l0_v_w, None)
                view_2 = linear_6.view((s25, sym_sum_1, -1, 16))
                value_states = view_2.transpose(1, 2)

                # Apply rotary embeddings
                cos_4 = cos_3.unsqueeze(1)
                sin_4 = sin_3.unsqueeze(1)

                mul_4 = query_states * cos_4
                x1 = query_states[(Ellipsis, slice(None, 8, None))]
                x2 = query_states[(Ellipsis, slice(8, None, None))]
                neg = -x2
                cat_1 = torch.cat((neg, x1), dim=-1)
                mul_5 = cat_1 * sin_4
                q_embed = mul_4 + mul_5

                mul_6 = key_states * cos_4
                x1_1 = key_states[(Ellipsis, slice(None, 8, None))]
                x2_1 = key_states[(Ellipsis, slice(8, None, None))]
                neg_1 = -x2_1
                cat_2 = torch.cat((neg_1, x1_1), dim=-1)
                mul_7 = cat_2 * sin_4
                k_embed = mul_6 + mul_7

                # SDPA
                attn_output = torch._C._nn.scaled_dot_product_attention(
                    q_embed,
                    k_embed,
                    value_states,
                    attn_mask=attention_mask_1,
                    dropout_p=0.0,
                    scale=0.25,
                    is_causal=False,
                )

                transpose_6 = attn_output.transpose(1, 2)
                attn_output_1 = transpose_6.contiguous()
                reshape = attn_output_1.reshape(s25, sym_sum_1, -1)
                attn_output_2 = reshape.contiguous()
                attn_output_3 = torch._C._nn.linear(attn_output_2, l0_o_w, None)

                hidden_states_11 = hidden_states_10 + attn_output_3

                # Convolution module
                layer_norm_2 = F.layer_norm(
                    hidden_states_11, (64,), l0_norm_conv_w, None, 1e-06
                )
                hidden_states_12 = layer_norm_2.transpose(1, 2)
                hidden_states_13 = torch.conv1d(
                    hidden_states_12, l0_pw_conv1_w, None, (1,), (0,), (1,), 1
                )
                hidden_states_14 = F.glu(hidden_states_13, dim=1)

                invert = ~attention_mask_1
                all_masked_rows = torch.all(invert, dim=2)
                hidden_states_15 = hidden_states_14.masked_fill(all_masked_rows, 0.0)

                hidden_states_16 = torch.conv1d(
                    hidden_states_15, l0_dw_conv_w, None, (1,), "same", (1,), 64
                )
                hidden_states_17 = F.batch_norm(
                    hidden_states_16,
                    l0_bn_mean,
                    l0_bn_var,
                    l0_bn_w,
                    l0_bn_b,
                    False,
                    0.01,
                    1e-05,
                )
                hidden_states_18 = F.silu(hidden_states_17)
                hidden_states_19 = torch.conv1d(
                    hidden_states_18, l0_pw_conv2_w, None, (1,), (0,), (1,), 1
                )
                conv_output = hidden_states_19.transpose(1, 2)

                # Conv residual
                item_12 = l0_conv_res0.item()
                item_13 = l0_conv_res1.item()
                mul_8 = item_12 * hidden_states_11
                mul_9 = item_13 * conv_output
                hidden_states_20 = mul_8 + mul_9

                # Feed forward 2
                layer_norm_3 = F.layer_norm(
                    hidden_states_20, (64,), l0_norm_ff2_w, None, 1e-06
                )
                linear_8 = torch._C._nn.linear(layer_norm_3, l0_ff2_lin1_w, None)
                hidden_states_21 = F.silu(linear_8)
                hidden_states_22 = F.dropout(hidden_states_21, p=0.1, training=False)
                hidden_states_23 = torch._C._nn.linear(
                    hidden_states_22, l0_ff2_lin2_w, None
                )

                mul_10 = item_5 * hidden_states_20
                mul_11 = item_6 * hidden_states_23
                hidden_states_24 = mul_10 + mul_11

                hidden_states_25 = F.layer_norm(
                    hidden_states_24, (64,), l0_norm_out_w, None, 1e-06
                )

                # ============ LAYER 1 ============
                # Feed forward 1
                layer_norm_5 = F.layer_norm(
                    hidden_states_25, (64,), l1_norm_ff1_w, None, 1e-06
                )
                linear_10 = torch._C._nn.linear(layer_norm_5, l1_ff1_lin1_w, None)
                hidden_states_26 = F.silu(linear_10)
                hidden_states_27 = F.dropout(hidden_states_26, p=0.1, training=False)
                hidden_states_28 = torch._C._nn.linear(
                    hidden_states_27, l1_ff1_lin2_w, None
                )

                mul_12 = item_5 * hidden_states_25
                mul_13 = item_6 * hidden_states_28
                hidden_states_29 = mul_12 + mul_13

                # Self attention
                normalized_hidden_states_1 = F.layer_norm(
                    hidden_states_29, (64,), l1_norm_attn_w, None, 1e-06
                )

                linear_12 = torch._C._nn.linear(
                    normalized_hidden_states_1, l1_q_w, None
                )
                view_3 = linear_12.view((s25, sym_sum_1, -1, 16))
                query_states_1 = view_3.transpose(1, 2)

                linear_13 = torch._C._nn.linear(
                    normalized_hidden_states_1, l1_k_w, None
                )
                view_4 = linear_13.view((s25, sym_sum_1, -1, 16))
                key_states_1 = view_4.transpose(1, 2)

                linear_14 = torch._C._nn.linear(
                    normalized_hidden_states_1, l1_v_w, None
                )
                view_5 = linear_14.view((s25, sym_sum_1, -1, 16))
                value_states_1 = view_5.transpose(1, 2)

                # Apply rotary embeddings
                cos_5 = cos_3.unsqueeze(1)
                sin_5 = sin_3.unsqueeze(1)

                mul_14 = query_states_1 * cos_5
                x1_2 = query_states_1[(Ellipsis, slice(None, 8, None))]
                x2_2 = query_states_1[(Ellipsis, slice(8, None, None))]
                neg_2 = -x2_2
                cat_3 = torch.cat((neg_2, x1_2), dim=-1)
                mul_15 = cat_3 * sin_5
                q_embed_1 = mul_14 + mul_15

                mul_16 = key_states_1 * cos_5
                x1_3 = key_states_1[(Ellipsis, slice(None, 8, None))]
                x2_3 = key_states_1[(Ellipsis, slice(8, None, None))]
                neg_3 = -x2_3
                cat_4 = torch.cat((neg_3, x1_3), dim=-1)
                mul_17 = cat_4 * sin_5
                k_embed_1 = mul_16 + mul_17

                # SDPA
                attn_output_4 = torch._C._nn.scaled_dot_product_attention(
                    q_embed_1,
                    k_embed_1,
                    value_states_1,
                    attn_mask=attention_mask_1,
                    dropout_p=0.0,
                    scale=0.25,
                    is_causal=False,
                )

                transpose_12 = attn_output_4.transpose(1, 2)
                attn_output_5 = transpose_12.contiguous()
                reshape_1 = attn_output_5.reshape(s25, sym_sum_1, -1)
                attn_output_6 = reshape_1.contiguous()
                attn_output_7 = torch._C._nn.linear(attn_output_6, l1_o_w, None)

                hidden_states_30 = hidden_states_29 + attn_output_7

                # Convolution module
                layer_norm_7 = F.layer_norm(
                    hidden_states_30, (64,), l1_norm_conv_w, None, 1e-06
                )
                hidden_states_31 = layer_norm_7.transpose(1, 2)
                hidden_states_32 = torch.conv1d(
                    hidden_states_31, l1_pw_conv1_w, None, (1,), (0,), (1,), 1
                )
                hidden_states_33 = F.glu(hidden_states_32, dim=1)

                invert_1 = ~attention_mask_1
                all_masked_rows_1 = torch.all(invert_1, dim=2)
                hidden_states_34 = hidden_states_33.masked_fill(all_masked_rows_1, 0.0)

                hidden_states_35 = torch.conv1d(
                    hidden_states_34, l1_dw_conv_w, None, (1,), "same", (1,), 64
                )
                hidden_states_36 = F.batch_norm(
                    hidden_states_35,
                    l1_bn_mean,
                    l1_bn_var,
                    l1_bn_w,
                    l1_bn_b,
                    False,
                    0.01,
                    1e-05,
                )
                hidden_states_37 = F.silu(hidden_states_36)
                hidden_states_38 = torch.conv1d(
                    hidden_states_37, l1_pw_conv2_w, None, (1,), (0,), (1,), 1
                )
                conv_output_1 = hidden_states_38.transpose(1, 2)

                # Conv residual
                mul_18 = item_12 * hidden_states_30
                mul_19 = item_13 * conv_output_1
                hidden_states_39 = mul_18 + mul_19

                # Feed forward 2
                layer_norm_8 = F.layer_norm(
                    hidden_states_39, (64,), l1_norm_ff2_w, None, 1e-06
                )
                linear_16 = torch._C._nn.linear(layer_norm_8, l1_ff2_lin1_w, None)
                hidden_states_40 = F.silu(linear_16)
                hidden_states_41 = F.dropout(hidden_states_40, p=0.1, training=False)
                hidden_states_42 = torch._C._nn.linear(
                    hidden_states_41, l1_ff2_lin2_w, None
                )

                mul_20 = item_5 * hidden_states_39
                mul_21 = item_6 * hidden_states_42
                hidden_states_43 = mul_20 + mul_21

                hidden_states_44 = F.layer_norm(
                    hidden_states_43, (64,), l1_norm_out_w, None, 1e-06
                )

                # Final output norm
                hidden_states_45 = F.layer_norm(
                    hidden_states_44, (64,), out_norm_w, None, 1e-06
                )

                return (hidden_states_45,)

        def create_parameters(device="cuda", dtype=torch.float16):
            """Create all the parameters needed by the GraphModule."""
            params = {}

            # Subsampler parameters
            params["sub_dense0_w"] = torch.randn(64, 80, device=device, dtype=dtype)
            params["sub_dense0_b"] = torch.randn(64, device=device, dtype=dtype)
            params["sub_conv0_w"] = torch.randn(64, 64, 5, device=device, dtype=dtype)
            params["sub_conv0_b"] = torch.randn(64, device=device, dtype=dtype)
            params["sub_conv1_w"] = torch.randn(32, 64, 5, device=device, dtype=dtype)
            params["sub_conv1_b"] = torch.randn(32, device=device, dtype=dtype)
            params["sub_dense1_w"] = torch.randn(64, 32, device=device, dtype=dtype)
            params["sub_dense1_b"] = torch.randn(64, device=device, dtype=dtype)

            # Rotary embedding
            params["rot_inv_freq"] = torch.randn(8, device=device, dtype=torch.float32)
            params["rot_attn_scale"] = torch.tensor(
                1.0, device="cpu", dtype=torch.float64
            )

            # Layer 0 parameters
            params["l0_norm_ff1_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l0_ff1_lin1_w"] = torch.randn(256, 64, device=device, dtype=dtype)
            params["l0_ff1_lin2_w"] = torch.randn(64, 256, device=device, dtype=dtype)
            params["l0_ff_res0"] = torch.tensor(0.5, device="cpu", dtype=torch.float64)
            params["l0_ff_res1"] = torch.tensor(0.5, device="cpu", dtype=torch.float64)
            params["l0_norm_attn_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l0_q_w"] = torch.randn(64, 64, device=device, dtype=dtype)
            params["l0_k_w"] = torch.randn(64, 64, device=device, dtype=dtype)
            params["l0_v_w"] = torch.randn(64, 64, device=device, dtype=dtype)
            params["l0_o_w"] = torch.randn(64, 64, device=device, dtype=dtype)
            params["l0_norm_conv_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l0_pw_conv1_w"] = torch.randn(
                128, 64, 1, device=device, dtype=dtype
            )
            params["l0_dw_conv_w"] = torch.randn(64, 1, 8, device=device, dtype=dtype)
            params["l0_bn_mean"] = torch.randn(64, device=device, dtype=dtype)
            params["l0_bn_var"] = (
                torch.abs(torch.randn(64, device=device, dtype=dtype)) + 0.1
            )
            params["l0_bn_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l0_bn_b"] = torch.randn(64, device=device, dtype=dtype)
            params["l0_pw_conv2_w"] = torch.randn(64, 64, 1, device=device, dtype=dtype)
            params["l0_conv_res0"] = torch.tensor(
                0.5, device="cpu", dtype=torch.float64
            )
            params["l0_conv_res1"] = torch.tensor(
                0.5, device="cpu", dtype=torch.float64
            )
            params["l0_norm_ff2_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l0_ff2_lin1_w"] = torch.randn(256, 64, device=device, dtype=dtype)
            params["l0_ff2_lin2_w"] = torch.randn(64, 256, device=device, dtype=dtype)
            params["l0_norm_out_w"] = torch.randn(64, device=device, dtype=dtype)

            # Layer 1 parameters
            params["l1_norm_ff1_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l1_ff1_lin1_w"] = torch.randn(256, 64, device=device, dtype=dtype)
            params["l1_ff1_lin2_w"] = torch.randn(64, 256, device=device, dtype=dtype)
            params["l1_norm_attn_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l1_q_w"] = torch.randn(64, 64, device=device, dtype=dtype)
            params["l1_k_w"] = torch.randn(64, 64, device=device, dtype=dtype)
            params["l1_v_w"] = torch.randn(64, 64, device=device, dtype=dtype)
            params["l1_o_w"] = torch.randn(64, 64, device=device, dtype=dtype)
            params["l1_norm_conv_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l1_pw_conv1_w"] = torch.randn(
                128, 64, 1, device=device, dtype=dtype
            )
            params["l1_dw_conv_w"] = torch.randn(64, 1, 8, device=device, dtype=dtype)
            params["l1_bn_mean"] = torch.randn(64, device=device, dtype=dtype)
            params["l1_bn_var"] = (
                torch.abs(torch.randn(64, device=device, dtype=dtype)) + 0.1
            )
            params["l1_bn_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l1_bn_b"] = torch.randn(64, device=device, dtype=dtype)
            params["l1_pw_conv2_w"] = torch.randn(64, 64, 1, device=device, dtype=dtype)
            params["l1_norm_ff2_w"] = torch.randn(64, device=device, dtype=dtype)
            params["l1_ff2_lin1_w"] = torch.randn(256, 64, device=device, dtype=dtype)
            params["l1_ff2_lin2_w"] = torch.randn(64, 256, device=device, dtype=dtype)
            params["l1_norm_out_w"] = torch.randn(64, device=device, dtype=dtype)

            # Output norm
            params["out_norm_w"] = torch.randn(64, device=device, dtype=dtype)

            return params

        torch.manual_seed(42)

        device = GPU_TYPE
        dtype = torch.float16

        # Create model and parameters
        model = GraphModule().eval()
        params = create_parameters(device, dtype)

        # Create example input
        batch_size = 13
        seq_len = 1024
        input_features = torch.randn(
            batch_size, seq_len, 80, device=device, dtype=dtype
        )
        compiled_model = torch.compile(model, fullgraph=True, dynamic=True)

        with torch.no_grad():
            eager_output = model(
                s25=batch_size,
                s70=seq_len,
                input_feat=input_features,
                **params,
            )
            compiled_output = compiled_model(
                s25=batch_size,
                s70=seq_len,
                input_feat=input_features,
                **params,
            )


@unittest.skipUnless(
    platform_supports_tensor_descriptor(), "requires CUDA tensor descriptor support"
)
@config.patch(
    {
        "triton.use_tensor_descriptor": True,
        "triton.enable_host_side_tma": True,
        "assume_aligned_inputs": True,
    }
)
@instantiate_parametrized_tests
class TritonHostSideTMATestCUDA(BlockDescriptorTestBase):
    """Run the full pointwise/reduction suite with host-side TMA.
    Block pointer count is skipped because host-side TMA creates
    descriptors in the launcher, not the kernel."""

    device = GPU_TYPE

    def _run_and_compare(self, *args, **kwargs):
        kwargs["expected_num_block_pointers"] = None
        return super()._run_and_compare(*args, **kwargs)

    def _assert_grid_split_reduction(self, code, reduction_extent):
        stage1 = self._grid_split_stage1(code)
        descriptor = re.search(
            r"'host_tma_descriptor_args': \{'in_ptr0': \{[^}]*'shape': \[([^\]]*)\]",
            stage1,
        )
        self.assertIsNotNone(descriptor, stage1)
        shape = [dim.strip() for dim in descriptor.group(1).split(",")]
        self.assertTrue(
            self._extent_dims(shape, reduction_extent),
            f"{reduction_extent} not in {shape}",
        )
        self.assertIn("in_ptr0.load([", stage1)

    def test_host_tma_codegen_markers(self):
        # Host-side TMA builds descriptors in the launcher, not the kernel: the
        # kernel body must have no in-kernel tl.make_tensor_descriptor, and the
        # inductor metadata must carry host_tma_descriptor_args.
        def fn(a, b):
            return a + b

        a = torch.randn(1024, 1024, device=self.device, dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device=self.device, dtype=torch.bfloat16)
        result, code_list = run_and_get_code(torch.compile(fn), a, b)
        self.assertTrue(torch.allclose(result, fn(a, b)))
        code = "\n".join(code_list)
        self.assertNotIn("tl.make_tensor_descriptor", code)
        self.assertIn("host_tma_descriptor_args", code)

    def test_misaligned_offset_disables_host_tma(self):
        # A 4-byte (float32) storage offset is not 16-byte aligned, so the
        # misaligned input can't be host-TMA'd and falls back to a plain
        # tl.load. (Disabling is per-buffer: the aligned output may still use a
        # descriptor, so host_tma_descriptor_args can still appear.)
        def fn(x):
            return x[1:] + 1

        x = torch.randn(1025, device=self.device)
        result, code_list = run_and_get_code(torch.compile(fn), x)
        self.assertTrue(torch.allclose(result, fn(x)))
        self.assertIn("tl.load", "\n".join(code_list))

    @config.patch("use_static_triton_launcher", True)
    def test_static_launcher_runs_for_host_tma(self):
        import torch._inductor.runtime.triton_heuristics as triton_heuristics

        feature_calls = []
        orig_set_feature_use = triton_heuristics.set_feature_use

        def tracking_set_feature_use(feature, usage):
            feature_calls.append((feature, usage))
            return orig_set_feature_use(feature, usage)

        def fn(x):
            return torch.nn.functional.silu(x)

        x = torch.randn(1024, 1024, device=self.device, dtype=torch.bfloat16)
        eager_out = fn(x)
        with mock.patch.object(
            triton_heuristics, "set_feature_use", tracking_set_feature_use
        ):
            compiled_out, code_list = run_and_get_code(torch.compile(fn), x)

        code = "\n".join(code_list)
        self.assertIn(
            "host_tma_descriptor_args",
            code,
            "host-side TMA descriptors were not generated for this kernel",
        )
        self.assertNotIn("tl.make_tensor_descriptor", code)
        self.assertIn(
            ("static_triton_launcher", True),
            feature_calls,
            "static Triton launcher path was not taken for host-side TMA kernel",
        )
        self.assertTrue(torch.allclose(compiled_out, eager_out))

    def _host_tma_launcher_lines(self, fn, *args):
        from torch._inductor.runtime import triton_heuristics

        captured = []
        orig = triton_heuristics.CompileResult._gen_launcher_code

        def capture(result_self, scope, def_args, runner_args, pre_runner_lines=None):
            if pre_runner_lines:
                names = getattr(result_self.kernel, "tensordesc_arg_names", [])
                captured.append((pre_runner_lines, names))
            return orig(
                result_self,
                scope,
                def_args,
                runner_args,
                pre_runner_lines=pre_runner_lines,
            )

        with mock.patch.object(
            triton_heuristics.CompileResult, "_gen_launcher_code", capture
        ):
            result, _ = run_and_get_code(torch.compile(fn), *args)
        self.assertTrue(captured, "no host-side TMA descriptors were emitted")
        return captured, result

    @config.patch("use_static_triton_launcher", True)
    def test_host_tma_launcher_keeps_aligned_tensor_alive(self):
        # The CUtensorMap stores only a device address, so the aligned (possibly
        # cloned) tensor must be a launcher local that outlives the launch.
        def fn(a, b):
            return (a + b) * 2

        a = torch.randn(1024, 1024, device=self.device, dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device=self.device, dtype=torch.bfloat16)
        captured, result = self._host_tma_launcher_lines(fn, a, b)
        self.assertTrue(torch.allclose(result, fn(a, b)))
        for lines, _ in captured:
            expands = [ln for ln in lines if "expand_host_tma_descriptor(" in ln]
            self.assertTrue(expands)
            for line in expands:
                name = line.split("_host_tma_desc")[0].strip()
                aligned = f'{name}_aligned = _host_tma_aligned({name}, "{name}"'
                self.assertTrue(any(ln.startswith(aligned) for ln in lines), lines)
                self.assertIn(f"{name}_aligned,", line)

    @parametrize("static_launcher", (False, True))
    def test_host_tma_launcher_marks_output_args(self, static_launcher: bool):
        # is_output has to survive _create_compile_meta into both launchers, or
        # a misaligned output would be cloned and its writes lost.
        def fn(a, b):
            return (a + b) * 2

        a = torch.randn(1024, 1024, device=self.device, dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device=self.device, dtype=torch.bfloat16)
        with config.patch("use_static_triton_launcher", static_launcher):
            captured, result = self._host_tma_launcher_lines(fn, a, b)
        self.assertTrue(torch.allclose(result, fn(a, b)))
        aligned = [
            ln for lines, _ in captured for ln in lines if "= _host_tma_aligned(" in ln
        ]
        outputs = [ln for ln in aligned if "is_output=True" in ln]
        self.assertTrue(outputs, aligned)
        self.assertTrue(all("out_ptr" in ln for ln in outputs), aligned)
        self.assertTrue(any("in_ptr" in ln for ln in aligned if ln not in outputs))

    def test_host_tma_meta_index_follows_signature_order(self):
        # triton keys tensordesc_meta by signature position. Real kernels happen
        # to encounter descriptors in signature order, so drive the mapping
        # directly with the two orders disagreeing.
        from types import SimpleNamespace

        from torch._inductor.runtime.triton_heuristics import CompileResult

        desc = {"block_shape": [128], "shape": [1024], "strides": [1]}
        stub = SimpleNamespace(
            inductor_meta={
                "host_tma_descriptor_args": {"out_ptr0": desc, "in_ptr0": desc}
            },
            config=SimpleNamespace(kwargs={}),
            # Resolved by _create_compile_meta, in encounter order (out first).
            compile_meta={
                "constants": {},
                "host_tma_descriptors": {"out_ptr0": desc, "in_ptr0": desc},
            },
            kernel=SimpleNamespace(
                tensordesc_meta=[{"elem_size": 2}, {"elem_size": 4}],
                tensordesc_arg_names=["in_ptr0", "out_ptr0"],
            ),
        )
        stub._host_tma_descriptors = lambda call_args: (
            CompileResult._host_tma_descriptors(stub, call_args)
        )
        call_args = ["in_ptr0", "out_ptr0"]
        lines, _, _ = CompileResult._host_tma_static_pre_runner_lines(
            stub, list(call_args), call_args
        )
        meta_idx = {
            ln.split("_host_tma_desc")[0].strip(): int(
                ln.split("_tma_meta[")[1].split("]")[0]
            )
            for ln in lines
            if "expand_host_tma_descriptor(" in ln
        }
        self.assertEqual(meta_idx, {"in_ptr0": 0, "out_ptr0": 1})

    def test_host_tma_resolve_launch_dims(self):
        # A descriptor recorded with launch_args keeps its rendered dynamic dims
        # as launcher source; one without them must resolve to integers.
        from torch._inductor.runtime.triton_heuristics import _resolve_dims

        self.assertEqual(
            _resolve_dims(["128*ks0", "64"], {}, {}, True), ["128*ks0", 64]
        )
        self.assertEqual(_resolve_dims(["ks0"], {}, {"ks0": 8}, True), [8])
        self.assertEqual(_resolve_dims(["XBLOCK"], {"XBLOCK": 32}, {}), [32])
        self.assertIsNone(_resolve_dims(["ks0"], {}, {}))

    def test_host_tma_plain_dims(self):
        # A dynamic dim is read at launch only if pexpr prints it as plain
        # Python; math.floor(...) and similar are not bound in the launchers.
        from torch._inductor.select_algorithm import TritonTemplateKernel
        from torch.utils._sympy.functions import (
            CeilToInt,
            FloorDiv,
            FloorToInt,
            IntTrueDiv,
            Max,
        )
        from torch.utils._sympy.symbol import make_symbol, SymT

        s0 = make_symbol(SymT.SIZE, 0, integer=True, positive=True)
        s1 = make_symbol(SymT.SIZE, 1, integer=True, positive=True)
        plain = TritonTemplateKernel._host_tma_plain_dim
        for dim in (s0, 128 * s0 + s1, FloorDiv(s0, 2), Max(s0, s1)):
            self.assertTrue(plain(dim), dim)
        for dim in (
            FloorToInt(IntTrueDiv(3 * s0, 2)),
            CeilToInt(IntTrueDiv(s0, 3)),
        ):
            self.assertFalse(plain(dim), dim)

    def test_host_tma_launchers_reuse_compile_decision(self):
        # Both launchers build the descriptors _create_compile_meta resolved,
        # with launch-time dims as code, and fail loudly rather than pass a raw
        # tensor to a kernel compiled for a descriptor.
        from types import SimpleNamespace

        from torch._inductor.runtime.triton_heuristics import CompileResult

        dims = {
            "block_shape": [64, 64],
            "shape": ["ks0", 256],
            "strides": [256, 1],
            "launch_args": ["ks0"],
        }
        stub = SimpleNamespace(
            inductor_meta={"host_tma_descriptor_args": {"in_ptr0": {}}},
            config=SimpleNamespace(kwargs={}),
            compile_meta={"constants": {}, "host_tma_descriptors": {"in_ptr0": dims}},
            kernel=SimpleNamespace(
                tensordesc_meta=[{"elem_size": 2}], tensordesc_arg_names=["in_ptr0"]
            ),
        )
        stub._host_tma_descriptors = lambda call_args: (
            CompileResult._host_tma_descriptors(stub, call_args)
        )
        call_args = ["in_ptr0", "ks0"]
        static_lines, _, _ = CompileResult._host_tma_static_pre_runner_lines(
            stub, list(call_args), call_args
        )
        (expand,) = [ln for ln in static_lines if "expand_host_tma_descriptor(" in ln]
        self.assertIn("[ks0, 256], [256, 1]", expand)
        lines, _ = CompileResult._host_tma_pre_runner_lines(
            stub, list(call_args), call_args
        )
        (build,) = [ln for ln in lines if "TensorDescriptor(" in ln]
        self.assertIn("[ks0, 256], [256, 1]", build)
        with self.assertRaisesRegex(RuntimeError, "does not receive \\['ks0'\\]"):
            CompileResult._host_tma_static_pre_runner_lines(
                stub, ["in_ptr0"], ["in_ptr0"]
            )

    def test_host_tma_descriptor_cache_keys_on_shape(self):
        # A dynamic dim can change at the same address: a new shape re-encodes,
        # a recent one is reused, and each position keeps a few entries.
        from torch._inductor.runtime import static_triton_launcher

        encoded = []

        def make_tensordesc_arg(desc, meta):
            encoded.append(desc)
            return [desc]

        tensor = torch.empty(1024, 256, device=self.device, dtype=torch.float16)
        with mock.patch.object(
            static_triton_launcher,
            "_tma_arg_helpers",
            lambda: (make_tensordesc_arg, lambda *a: a),
        ):
            expand = static_triton_launcher.make_host_tma_expander()
            cache = {}

            def run(m):
                return expand(
                    cache, 0, tensor, True, [m, 256], [256, 1], [64, 64], None
                )

            first = run(706)
            second = run(300)
            self.assertEqual(second[0][1], [300, 256])
            # Alternating between the two reuses both encodings.
            self.assertIs(run(706), first)
            self.assertIs(run(300), second)
            self.assertEqual(len(encoded), 2)
            # Past the per-position limit the least recently used one is evicted.
            for m in range(1, static_triton_launcher._HOST_TMA_CACHE_ENTRIES):
                run(m)
            run(300)
            self.assertEqual(
                len(encoded), 2 + static_triton_launcher._HOST_TMA_CACHE_ENTRIES - 1
            )
            run(706)
        self.assertEqual(
            len(encoded), 2 + static_triton_launcher._HOST_TMA_CACHE_ENTRIES
        )

    @parametrize("launcher", ("static", "python", "cpp_wrapper"))
    def test_host_tma_template_dynamic_dim(self, launcher):
        # A template's host-side TMA descriptor over an input with a dynamic dim:
        # one compiled kernel serves a second, larger size, and the launcher builds
        # the descriptor from the size it reads at launch (not in-kernel). The C++
        # wrapper cannot read launch-time dims, so there it is built in-kernel.
        import torch._inductor.lowering as inductor_lowering
        from torch._dynamo.testing import CompileCounterWithBackend
        from torch._inductor.ir import FixedLayout
        from torch._inductor.kernel.mm_common import mm_grid
        from torch._inductor.runtime import triton_heuristics
        from torch._inductor.select_algorithm import (
            autotune_select_algorithm,
            TritonTemplate,
        )

        template = TritonTemplate(
            name="host_tma_dynamic_dim_neg",
            grid=mm_grid,
            source=r"""
{{def_kernel("A")}}
    M = {{size("A", 0)}}
    N = {{size("A", 1)}}
    {{tma_descriptor("desc_a", "A", [BLOCK_M, BLOCK_N])}}
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    offs_m = ((pid // num_pid_n) * BLOCK_M).to(tl.int32)
    offs_n = ((pid % num_pid_n) * BLOCK_N).to(tl.int32)
    a = desc_a.load([offs_m, offs_n])
    idx_m = offs_m + tl.arange(0, BLOCK_M)[:, None]
    idx_n = offs_n + tl.arange(0, BLOCK_N)[None, :]
    mask = (idx_m < M) & (idx_n < N)
    {{store_output(("idx_m", "idx_n"), "-a", "mask", val_shape=("BLOCK_M", "BLOCK_N"))}}
""",
        )

        def neg_override(a):
            layout = FixedLayout(a.get_device(), a.get_dtype(), a.get_size())
            choices = []
            template.maybe_append_choice(
                choices,
                input_nodes=(a,),
                layout=layout,
                num_stages=1,
                num_warps=4,
                BLOCK_M=64,
                BLOCK_N=64,
                HOST_SIDE_TMA=True,
            )
            node, _ = autotune_select_algorithm(
                "host_tma_dynamic_dim_neg", choices, [a], layout
            )
            return node

        captured = []
        orig = triton_heuristics.CompileResult._gen_launcher_code

        def capture(result_self, scope, def_args, runner_args, pre_runner_lines=None):
            captured.extend(pre_runner_lines or ())
            return orig(
                result_self,
                scope,
                def_args,
                runner_args,
                pre_runner_lines=pre_runner_lines,
            )

        patch = {"max_autotune": True}
        if launcher == "cpp_wrapper":
            patch["cpp_wrapper"] = True
        else:
            patch["use_static_triton_launcher"] = launcher == "static"
        counter = CompileCounterWithBackend("inductor")
        with (
            mock.patch.dict(inductor_lowering.lowerings),
            config.patch(patch),
            mock.patch.object(
                triton_heuristics.CompileResult, "_gen_launcher_code", capture
            ),
        ):
            inductor_lowering._register_lowering(
                torch.ops.aten.neg.default,
                neg_override,
                broadcast=False,
                type_promotion_kind=inductor_lowering.ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
                convert_input_to_bool=False,
                lowering_dict=inductor_lowering.lowerings,
            )
            torch._dynamo.reset()
            fn = torch.compile(torch.neg, backend=counter)
            a = torch.randn(200, 128, device=self.device, dtype=torch.float16)
            torch._dynamo.mark_dynamic(a, 0)
            result, code = run_and_get_code(fn, a)
            torch.testing.assert_close(result, -a)
            # Larger than the first size: a launcher that baked in 200 rows would
            # leave the rows past it unloaded.
            b = torch.randn(384, 128, device=self.device, dtype=torch.float16)
            torch._dynamo.mark_dynamic(b, 0)
            torch.testing.assert_close(fn(b), -b)
        self.assertEqual(counter.frame_count, 1)
        generated = "\n".join(code)
        if launcher == "cpp_wrapper":
            self.assertIn("desc_a = tl.make_tensor_descriptor(", generated)
            return
        self.assertNotIn("tl.make_tensor_descriptor", generated)
        build = (
            "expand_host_tma_descriptor("
            if launcher == "static"
            else "TensorDescriptor("
        )
        builds = [ln for ln in captured if build in ln]
        self.assertTrue(builds, captured)
        self.assertTrue(
            all("[ks0, 128], [128, 1], [64, 64]" in ln for ln in builds), builds
        )


test_torchinductor.copy_tests(CommonTemplate, TritonHostSideTMATestCUDA, GPU_TYPE)

# The copy_tests above generates GPU_TYPE-suffixed methods; the skip/xfail
# markers below reference the CUDA variants by name, so only apply them when
# running on CUDA (the class itself is skipped on other backends).
if GPU_TYPE == "cuda":
    # The (9, True) meta-test checks that _run_and_compare raises on wrong block
    # pointer counts. Host-side TMA disables this count check, so skip it.
    TritonHostSideTMATestCUDA.test_expected_num_block_pointers_expected_num_block_pointers_9_raises_True_cuda = unittest.skip(
        "block pointer count check is disabled for host-side TMA"
    )(
        TritonHostSideTMATestCUDA.test_expected_num_block_pointers_expected_num_block_pointers_9_raises_True_cuda
    )

    # Host TMA shares descriptor constraints with device-side TMA and also
    # produces different codegen for these marked cases.
    _HOST_TMA_EXPECTED_FAILURES = [
        "test_boundary_check_block_multiple_False_ynumel_exceed_ygrid_size_False_include_z_True_cuda",
        "test_boundary_check_block_multiple_True_ynumel_exceed_ygrid_size_True_include_z_False_cuda",
        "test_pointwise_broadcast_nonzero_strides_prefer_nd_tiling_False_cuda",
        "test_pointwise_broadcast_nonzero_strides_prefer_nd_tiling_True_cuda",
        "test_pointwise_index_order_cuda",
    ]
    for _name in _HOST_TMA_EXPECTED_FAILURES:
        setattr(
            TritonHostSideTMATestCUDA,
            _name,
            unittest.expectedFailure(getattr(TritonHostSideTMATestCUDA, _name)),
        )

    # Dynamic shapes are not yet supported for host-side TMA in pointwise and
    # reduction kernels: only template descriptors (tma_descriptor()) take dims
    # read at launch, and symbolic block dims never resolve. Tracked as a follow-up.
    TritonHostSideTMATestCUDA.test_dynamic_shapes_pointwise_nd_tiling_False_num_block_pointers_1_cuda = unittest.expectedFailure(
        TritonHostSideTMATestCUDA.test_dynamic_shapes_pointwise_nd_tiling_False_num_block_pointers_1_cuda
    )

    # Unlike the cases above (which also fail device-side), this one passes for
    # device-side TMA and non-TMA. Its im2col output store is emitted as a host-side
    # TMA tensordesc store, so the generated code has no tl.make_block_ptr and the
    # base block_descriptor_constructor_str assert does not hold. Numerics still
    # match (the _run_and_compare check passes before the code-string assert).
    TritonHostSideTMATestCUDA.test_ensure_integral_dims_and_strides_cuda = (
        unittest.expectedFailure(
            TritonHostSideTMATestCUDA.test_ensure_integral_dims_and_strides_cuda
        )
    )


@instantiate_parametrized_tests
class TestNDPointwiseTiling(InductorTestCase):
    @parametrize("unsupported", [sympy.sin, lambda value: value**2])
    def test_unsupported_composition_splits_independent_axis(self, unsupported):
        x, y = sympy.symbols("x y", integer=True, nonnegative=True)
        sizes = tuple(map(sympy.Integer, (16, 16)))
        index = unsupported(ModularIndexing(x, 1, 4))
        index += 16 * FloorDiv(y, 4) + ModularIndexing(y, 1, 4)
        dep = MemoryDep("input", index, (x, y), sizes)
        node = mock.Mock(spec=SchedulerNode)
        node.get_ranges.return_value = (list(sizes), [])
        node.read_writes = mock.Mock()
        node.read_writes.reads_and_writes.return_value = [dep]
        with V.set_graph_handler(dummy_graph()), config.patch("triton.max_tiles", 3):
            candidates = SIMDScheduling.get_nd_tilings(
                [node], sympy.prod(sizes), sympy.S.One
            )
        expected = SIMDScheduling.create_tiling([16, 4, 4], [sympy.S.One])
        self.assertIn(expected, candidates)
        self.assertEqual(dep.index, index)

    @parametrize("max_tiles", [2, 3])
    @parametrize("is_reduction", [False, True])
    def test_non_affine_residual_candidates(self, max_tiles, is_reduction):
        x, y = sympy.symbols("x y", integer=True, nonnegative=True)
        sizes = tuple(map(sympy.Integer, (16, 8)))
        index = 16 * FloorDiv(x, 4) + ModularIndexing(x, 1, 4) + y**2
        dep = MemoryDep("input", index, (x, y), sizes)
        node = mock.Mock(spec=SchedulerNode)
        node.get_ranges.return_value = (
            ([sizes[0]], [sizes[1]]) if is_reduction else (list(sizes), [])
        )
        node.read_writes = mock.Mock()
        node.read_writes.reads_and_writes.return_value = [dep]
        pointwise_numel = sizes[0] if is_reduction else sympy.prod(sizes)
        reduction_numel = sizes[1] if is_reduction else sympy.S.One
        with (
            V.set_graph_handler(dummy_graph()),
            config.patch("triton.max_tiles", max_tiles),
        ):
            candidates = SIMDScheduling.get_nd_tilings(
                [node], pointwise_numel, reduction_numel
            )
        x_dims = [4, 4] if max_tiles == 3 or is_reduction else [16]
        pointwise_dims = x_dims if is_reduction else [*x_dims, sizes[1]]
        expected = SIMDScheduling.create_tiling(
            pointwise_dims, [sizes[1]] if is_reduction else [sympy.S.One]
        )
        self.assertIn(expected, candidates)
        self.assertEqual(dep.index, index)

    @parametrize("max_tiles", [3, 4])
    @parametrize("heads", [2, 4])
    @parametrize("numel", [2048, 2049])
    @parametrize("independent_term", [False, True])
    def test_mixed_axis_indexing_candidates(
        self, max_tiles, heads, numel, independent_term
    ):
        z, y, x = sympy.symbols("z y x", integer=True, nonnegative=True)
        sizes = tuple(map(sympy.Integer, (numel, 20, 64)))
        index = (
            (3 * heads * 64 * FloorDiv(z, heads) if independent_term else 0)
            + 393216 * y
            + ModularIndexing(x + 64 * z, 1, heads * 64)
        )
        dep = MemoryDep("projection", index, (z, y, x), sizes)
        node = mock.Mock(spec=SchedulerNode)
        node.get_ranges.return_value = (list(sizes), [])
        node.read_writes = mock.Mock()
        node.read_writes.reads_and_writes.return_value = [dep]
        with (
            V.set_graph_handler(dummy_graph()),
            config.patch(
                {"triton.max_tiles": max_tiles, "triton.prefer_nd_tiling": True}
            ),
        ):
            candidates = SIMDScheduling.get_nd_tilings(
                [node], sympy.prod(sizes), sympy.S.One
            )
            expected = (
                [sympy.Integer(numel // heads), sympy.Integer(heads), *sizes[1:]]
                if max_tiles == 4 and numel % heads == 0
                else list(sizes)
            )
            self.assertEqual(
                candidates[0], SIMDScheduling.create_tiling(expected, [sympy.S.One])
            )
            self.assertTrue(
                SIMDScheduling.tiling_is_compatible(
                    [node], sympy.prod(sizes), sympy.S.One, candidates[0]
                )
            )
        self.assertEqual(dep.index, index)

    @unittest.skipUnless(
        platform_supports_tensor_descriptor(), "requires CUDA tensor descriptor support"
    )
    @config.patch(
        {
            "triton.max_tiles": 4,
            "triton.prefer_nd_tiling": True,
            "triton.use_tensor_descriptor": True,
            "assume_aligned_inputs": True,
        }
    )
    @parametrize("sequence,heads,head_dim", [(20, 2, 64), (99, 4, 16)])
    @parametrize("batch", [8, 1024])
    def test_attention_projection_recovers_tensor_descriptors(
        self, sequence, heads, head_dim, batch
    ):
        def fn(projection, bias):
            biased = (projection + bias).reshape(sequence, batch, 3, heads * head_dim)
            value = biased.permute(2, 0, 1, 3)[2].reshape(
                sequence, batch * heads, head_dim
            )
            return value.permute(1, 0, 2).contiguous()

        projection = torch.randn(
            sequence, batch, 3 * heads * head_dim, device=GPU_TYPE, dtype=torch.float16
        )
        bias = torch.randn(3 * heads * head_dim, device=GPU_TYPE, dtype=torch.float16)
        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True), projection, bias
        )
        self.assertEqual(actual, fn(projection, bias))
        source = "\n".join(code)
        self.assertIn("Z1_BLOCK", source)
        self.assertNotIn("Z2_BLOCK", source)
        for pointer, rank in (("in_ptr0", 4), ("in_ptr1", 2)):
            descriptor = re.search(
                rf"tl\.make_tensor_descriptor\({pointer}[^,]*, shape=\[([^\]]*)\],.*?\)\.load\(",
                source,
            )
            self.assertIsNotNone(descriptor, source)
            self.assertEqual(len(descriptor.group(1).split(",")), rank)

    @requires_gpu()
    @config.patch(
        {
            "triton.max_tiles": 4,
            "triton.prefer_nd_tiling": True,
            "triton.use_tensor_descriptor": False,
        }
    )
    @parametrize("block_ptr", [False, subtest(True, decorators=[requires_block_ptr])])
    @parametrize("shape", [(2, 3, 5, 16), (3, 5, 7, 17)])
    def test_nd_pointwise_broadcast(self, block_ptr, shape):
        def fn(a, b, c, d):
            return a + b + c + d

        inputs = [
            torch.randn(
                tuple(n if axis == i else 1 for axis, n in enumerate(shape)),
                device=GPU_TYPE,
            )
            for i in range(4)
        ]
        with config.patch({"triton.use_block_ptr": block_ptr}):
            actual, code = run_and_get_code(torch.compile(fn), *inputs)
        self.assertEqual(actual, fn(*inputs))
        source = "\n".join(code)
        self.assertIn("Z1_BLOCK", source)
        if block_ptr:
            self.assertIn("tl.make_block_ptr", source)

    @requires_gpu()
    @config.patch({"triton.max_tiles": 5, "triton.prefer_nd_tiling": True})
    def test_nd_pointwise_permute_reshape(self):
        def fn(x):
            return x.permute(1, 3, 0, 2).contiguous().reshape(x.shape) + x

        x = torch.randn((3, 7, 5, 15), device=GPU_TYPE)
        actual, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(actual, fn(x))
        self.assertIn("Z2_BLOCK", "\n".join(code))

    @unittest.skipIf(
        not platform_supports_tensor_descriptor(),
        "Requires CUDA compute capability >= 9.0 and Triton tensor descriptors",
    )
    @config.patch(
        {
            "triton.max_tiles": 5,
            "triton.prefer_nd_tiling": True,
            "triton.use_tensor_descriptor": True,
            "assume_aligned_inputs": True,
        }
    )
    def test_nd_pointwise_permute_tensor_descriptor(self):
        def fn(x, y):
            return x.permute(1, 3, 0, 4, 2) + y

        x = torch.randn((8, 8, 8, 8, 16), device=GPU_TYPE)
        y = torch.randn((8, 8, 8, 16, 8), device=GPU_TYPE)
        actual, code = run_and_get_code(torch.compile(fn), x, y)
        self.assertEqual(actual, fn(x, y))
        source = "\n".join(code)
        self.assertIn("Z2_BLOCK", source)
        self.assertIn("tl.make_tensor_descriptor", source)

    @requires_gpu()
    @config.patch(
        {
            **tiled_reduction_config,
            "triton.max_tiles": 4,
            "triton.use_tensor_descriptor": False,
        }
    )
    @parametrize("block_ptr", [False, subtest(True, decorators=[requires_block_ptr])])
    @parametrize("reduction_ndims", [2, 4])
    def test_nd_pointwise_permute_broadcast_reduction(self, block_ptr, reduction_ndims):
        def fn(a, b):
            permutation = (1, 3, 0, 2, *reversed(range(4, a.ndim)))
            return (a.permute(permutation) * b).sum(dim=tuple(range(4, a.ndim)))

        reduction_shape = (3, 7, 5, 8)[:reduction_ndims]
        a = torch.randn((5, 2, 7, 3, *reduction_shape), device=GPU_TYPE)
        b = torch.randn((2, 3, 1, 1, *reversed(reduction_shape)), device=GPU_TYPE)
        with config.patch({"triton.use_block_ptr": block_ptr}):
            actual, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(actual, fn(a, b), rtol=1e-4, atol=1e-4)
        source = "\n".join(code)
        self.assertEqual(source.count("@triton.jit"), 1)
        self.assertIn("Z1_BLOCK", source)
        self.assertIn(f"R{reduction_ndims - 1}_BLOCK", source)
        if block_ptr:
            self.assertIn("tl.make_block_ptr", source)

    @requires_gpu()
    @config.patch(
        {
            **tiled_reduction_config,
            "triton.max_tiles": 4,
            "triton.use_tensor_descriptor": False,
        }
    )
    def test_nd_permute_layer_norm(self):
        def fn(x):
            x = x.permute(0, 2, 1, 3).contiguous()
            return torch.nn.functional.layer_norm(x, (128,))

        x = torch.randn((16, 8, 12, 128), device=GPU_TYPE)
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(actual, fn(x))
        source = "\n".join(code)
        FileCheck().check_count("@triton.jit", 1, exactly=True).run(source)

    @unittest.skipIf(
        not platform_supports_tensor_descriptor(),
        "Requires CUDA compute capability >= 9.0 and Triton tensor descriptors",
    )
    @config.patch(
        {
            **tiled_reduction_config,
            "triton.max_tiles": 4,
            "triton.use_tensor_descriptor": True,
            "assume_aligned_inputs": True,
            "mtia.disable_welford_reduction": True,
        }
    )
    @parametrize("prefer_nd_tiling", [False, True])
    def test_nd_permute_layer_norm_two_step_variance(self, prefer_nd_tiling: bool):
        def fn(x):
            x = x.permute(0, 2, 1, 3).contiguous()
            return torch.nn.functional.layer_norm(x, (128,))

        x = torch.randn((16, 8, 12, 128), device=GPU_TYPE)
        with config.patch("triton.prefer_nd_tiling", prefer_nd_tiling):
            actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(actual, fn(x))
        source = "\n".join(code)
        FileCheck().check_count("@triton.jit", 1, exactly=True).run(source)
        if prefer_nd_tiling:
            self.assertIn("tl.make_tensor_descriptor", source)
            self.assertIn(".load(", source)
            self.assertIn(".store(", source)
            self.assertNotIn("tl.load(", source)
            self.assertNotIn("tl.store(", source)

    @requires_gpu()
    @config.patch(
        {
            "comprehensive_padding": True,
            "padding_alignment_bytes": 64,
            "padding_stride_threshold": 0,
            "pad_outputs": True,
            "split_reductions": False,
            "loop_ordering_after_fusion": True,
            "loop_reindexing_after_fusion": True,
            "mtia.disable_welford_reduction": True,
            "triton.prefer_nd_tiling": False,
            "triton.use_tensor_descriptor": False,
        }
    )
    def test_padded_layer_norm(self):
        def fn(x, weight, bias):
            x = x.permute(0, 2, 1, 3).contiguous()
            var, mean = torch.var_mean(x, dim=-1, keepdim=True)
            return (x - mean) * torch.rsqrt(var + 1e-5) * weight + bias

        # Leave four unused rows in storage between groups of 12 logical rows.
        x = torch.randn((16, 8, 16, 128), device=GPU_TYPE)[:, :, :12, :]
        weight = torch.randn(128, device=GPU_TYPE, dtype=x.dtype)
        bias = torch.randn_like(weight)
        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True), x, weight, bias
        )
        self.assertEqual(actual, fn(x, weight, bias))
        FileCheck().check_count("@triton.jit", 1, exactly=True).run("\n".join(code))

    @requires_gpu()
    @config.patch(
        {
            **tiled_reduction_config,
            "triton.max_tiles": 4,
            "triton.use_tensor_descriptor": False,
        }
    )
    @parametrize("cross_row", [False, True])
    def test_nd_permute_decomposed_layer_norm(self, cross_row):
        def fn(x):
            permuted = x.permute(0, 2, 1, 3).contiguous()
            total = x.sum(dim=-1)
            total_sq = permuted.square().sum(dim=-1)
            permuted_mean = total.permute(0, 2, 1) / x.size(-1)
            denominator = total_sq / x.size(-1) - permuted_mean.square() + 1e-5
            if cross_row:
                denominator = denominator + total_sq.transpose(1, 2) / x.size(-1)
            return (
                (permuted - permuted_mean.unsqueeze(-1))
                * torch.rsqrt(denominator.unsqueeze(-1)),
                total,
                total_sq,
            )

        x = torch.randn((16, 8, 8 if cross_row else 12, 128), device=GPU_TYPE)
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(actual, fn(x))
        num_kernels = "\n".join(code).count("@triton.jit")
        if cross_row:
            self.assertGreater(num_kernels, 1)
        else:
            self.assertEqual(num_kernels, 1)

    @requires_gpu()
    @config.patch(
        {
            **tiled_reduction_config,
            "triton.max_tiles": 4,
            "triton.use_tensor_descriptor": False,
        }
    )
    def test_nd_pointwise_after_non_last_reduction(self):
        def fn(x):
            return x - x.mean(dim=1, keepdim=True)

        x = torch.randn((16, 8, 12, 128), device=GPU_TYPE)
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(actual, fn(x))
        FileCheck().check_count("@triton.jit", 1, exactly=True).run("\n".join(code))

    @requires_gpu()
    @config.patch({"cpp_wrapper": True, "triton.prefer_nd_tiling": True})
    @parametrize("rank", [4, 5])
    def test_nd_pointwise_cpp_wrapper(self, rank):
        def fn(a, b):
            return a + b

        shape = (3,) * (rank - 1) + (17,)
        a = torch.randn(
            tuple(n if i % 2 else 1 for i, n in enumerate(shape)), device=GPU_TYPE
        )
        b = torch.randn(
            tuple(1 if i % 2 else n for i, n in enumerate(shape)), device=GPU_TYPE
        )
        with config.patch({"triton.max_tiles": rank}):
            actual, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(actual, fn(a, b))
        self.assertIn(f"Z{rank - 3}_BLOCK", "\n".join(code))

    @requires_gpu()
    @config.patch({"triton.max_tiles": 4, "triton.prefer_nd_tiling": True})
    def test_nd_pointwise_dynamic_shapes(self):
        def fn(a, b):
            return a + b

        from torch._dynamo.testing import CompileCounterWithBackend

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, dynamic=True)
        a = torch.randn((3, 1, 7, 17), device=GPU_TYPE)
        b = torch.randn((1, 5, 1, 17), device=GPU_TYPE)
        actual, code = run_and_get_code(compiled, a, b)
        self.assertEqual(actual, fn(a, b))
        source = "\n".join(code)
        self.assertIn("Z1_BLOCK", source)
        self.assertRegex(source, r"def triton_[^(]+\([^)]*ks[0-9]+")
        a = torch.randn((7, 1, 7, 17), device=GPU_TYPE)
        b = torch.randn((1, 9, 1, 17), device=GPU_TYPE)
        self.assertEqual(compiled(a, b), fn(a, b))
        self.assertEqual(counter.frame_count, 1)

        kernel_count = metrics.generated_kernel_count
        a = torch.randn((0, 1, 7, 17), device=GPU_TYPE)
        self.assertEqual(compiled(a, b), fn(a, b))
        self.assertEqual(counter.frame_count, 2)
        self.assertEqual(metrics.generated_kernel_count, kernel_count)


class HostTMAHelperTest(InductorTestCase):
    """Device-independent unit tests for host-side TMA helpers."""

    def test_host_tma_aligned_clone_fallback(self):
        from torch._inductor.runtime.triton_heuristics import _host_tma_aligned

        # 16-byte-aligned base -> returned as-is (no clone).
        aligned = torch.randn(1024)
        self.assertEqual(aligned.data_ptr() % 16, 0)
        self.assertIs(_host_tma_aligned(aligned, "aligned"), aligned)

        # Misaligned base -> cloned into an aligned buffer, values preserved.
        base = torch.randn(1024 + 8, dtype=torch.float16)
        misaligned = base[1:]
        self.assertNotEqual(misaligned.data_ptr() % 16, 0)
        cloned = _host_tma_aligned(misaligned, "misaligned")
        self.assertIsNot(cloned, misaligned)
        self.assertEqual(cloned.data_ptr() % 16, 0)
        self.assertTrue(torch.equal(cloned, misaligned))

    def test_host_tma_cpp_dim_floors(self):
        # Python's // floors where C++'s / truncates: at ks0 = 2 this stride is
        # 32 * (-1 + 3) = 64, while truncating division would give 96.
        import sympy

        from torch._inductor.codegen.cpp_utils import cexpr
        from torch._inductor.codegen.cpp_wrapper_gpu import _host_tma_cpp_dim
        from torch.utils._ordered_set import OrderedSet
        from torch.utils._sympy.functions import FloorDiv

        ks0 = sympy.Symbol("ks0", integer=True, positive=True)
        rendered = cexpr(32 * (FloorDiv(ks0 - 3, 2) + 3), simplify=False)
        self.assertIn("c10::div_floor_integer", rendered)
        self.assertEqual(
            _host_tma_cpp_dim(rendered, ["ks0"], OrderedSet(["ks0"]), {}), rendered
        )
        specialized = _host_tma_cpp_dim(rendered, ["ks0"], OrderedSet(), {"ks0": 2})
        self.assertNotIn("ks0", specialized)
        with self.assertRaises(NotImplementedError):
            _host_tma_cpp_dim(rendered, ["ks0"], OrderedSet(), {})


@unittest.skipUnless(
    platform_supports_tensor_descriptor(), "requires CUDA tensor descriptor support"
)
class TritonHostSideTMAConfigTestCUDA(InductorTestCase):
    @config.patch(
        {
            "triton.enable_host_side_tma": True,
            "triton.use_tensor_descriptor": False,
        }
    )
    def test_enable_host_side_tma_without_prereqs_warns(self):
        # enable_host_side_tma only selects the descriptor flavor; without
        # use_tensor_descriptor + assume_aligned_inputs it has no effect and
        # should warn rather than silently no-op.
        def fn(x):
            return x + 1

        x = torch.randn(1024, device=GPU_TYPE)
        with self.assertWarnsRegex(UserWarning, "host-side TMA will be skipped"):
            result, code_list = run_and_get_code(torch.compile(fn), x)
        self.assertTrue(torch.allclose(result, fn(x)))
        self.assertNotIn("host_tma_descriptor_args", "\n".join(code_list))


@unittest.skipIf(
    not (SM90OrLater and has_triton_stable_tma_api()) or torch.version.hip,
    "requires NVIDIA sm90+ with Triton tensor descriptors",
)
@config.patch(
    {
        "triton.use_tensor_descriptor": True,
        "triton.autotune_tensor_descriptor": "auto",
        "max_autotune_pointwise": True,
        "assume_aligned_inputs": True,
    }
)
class TritonTensorDescriptorAutotuneTestCUDA(InductorTestCase):
    def test_pool_pins(self):
        pins = TritonScheduling.tensor_descriptor_variant_pins
        cuda = DeviceProperties(
            type="cuda",
            index=0,
            multi_processor_count=1,
            cc=90,
            major=9,
            warp_size=32,
        )
        self.assertEqual(
            pins(cuda),
            [
                {"override_tensor_descriptor": False},
                {"override_tensor_descriptor": True, "override_host_side_tma": True},
            ],
        )
        self.assertEqual(pins(cuda._replace(cc=80, major=8)), [])
        self.assertEqual(pins(cuda._replace(type="hip")), [])
        self.assertEqual(pins(cuda._replace(type="xpu")), [])
        with config.patch({"triton.autotune_tensor_descriptor": "all"}):
            self.assertEqual(len(pins(cuda)), 3)
        for patches in (
            {"triton.autotune_tensor_descriptor": "off"},
            {"max_autotune_pointwise": False},
            {"assume_aligned_inputs": False},
            {"deterministic": True},
            {"batch_invariant": True},
            {"triton.multi_kernel": 2},
            {"cpp_wrapper": True},
            {"fx_wrapper": True},
        ):
            with config.patch(patches):
                self.assertEqual(pins(cuda), [], msg=str(patches))
        with DeterministicGuard(True):
            self.assertEqual(pins(cuda), [])

    def test_auto_and_all_pool_contents(self):
        def fn(x):
            return torch.nn.functional.silu(x)

        x = torch.randn(4096, 4096, dtype=torch.bfloat16, device=GPU_TYPE)

        def check_pool(pool, num_kernels, num_tma):
            with config.patch({"triton.autotune_tensor_descriptor": pool}):
                result, (code,) = run_and_get_code(torch.compile(fn), x)
            self.assertEqual(result, fn(x), exact_device=True)
            FileCheck().check("async_compile.multi_kernel").run(code)
            FileCheck().check_count("@triton.jit", num_kernels, exactly=True).run(code)
            FileCheck().check_count("'tma_variant': True", num_tma, exactly=True).run(
                code
            )
            FileCheck().check_count(
                "'max_autotune_pointwise': False", num_tma, exactly=True
            ).run(code)

        check_pool("auto", 2, 1)
        check_pool("all", 3, 2)
        small = x[:2048]
        result, (code,) = run_and_get_code(torch.compile(fn, dynamic=False), small)
        self.assertEqual(result, fn(small), exact_device=True)
        FileCheck().check_count("@triton.jit", 1, exactly=True).run(code)
        FileCheck().check_not("async_compile.multi_kernel").run(code)

    @config.patch({"nvgemm_pdl": "auto", "triton.enable_pdl": False})
    def test_dynamic_shapes_and_pdl_consumers_skip_the_pool(self):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_scheduling import (
            NVUniversalGemmScheduling,
        )

        def rmsnorm(x, weight):
            x_float = x.float()
            scale = torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + 1e-6)
            return (x_float * scale).to(x.dtype) * weight

        x = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        weight = torch.randn(4096, device=GPU_TYPE, dtype=torch.bfloat16)
        result, (code,) = run_and_get_code(
            torch.compile(rmsnorm, dynamic=True), x, weight
        )
        self.assertEqual(result, rmsnorm(x, weight), exact_device=True)
        FileCheck().check_not("async_compile.multi_kernel").run(code)
        FileCheck().check_not("host_tma_descriptor_args").check_not(
            "tl.make_tensor_descriptor"
        ).run(code)

        def scale_rows(x, y):
            return y * x.amax(-1)

        y = torch.randn(4096, 4096, device=GPU_TYPE, dtype=torch.bfloat16)
        # A PDL-enabled NVGEMM needs NVFP4 on sm100+, so the amax kernel stands in for one.
        with mock.patch.object(
            NVUniversalGemmScheduling, "is_pdl_enabled_template", return_value=True
        ):
            result, (code,) = run_and_get_code(torch.compile(scale_rows), x, y)
        self.assertEqual(result, scale_rows(x, y), exact_device=True)
        # Only a single launch takes selective PDL, so a pooled consumer would show none.
        FileCheck().check_count("'launch_pdl': True", 1, exactly=True).run(code)

    @config.patch({"split_reductions": False})
    def test_mix_order_reductions_skip_the_pool(self):
        if not config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def rmsnorm(x, w):
            x_float = x.float()
            rsqrt = torch.rsqrt((x_float * x_float).mean(-1, keepdim=True) + 1e-5)
            return (x_float * rsqrt * w).to(x.dtype)

        x = torch.randn(
            32768, 768, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True
        )
        w = torch.randn(768, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)

        def fwd_bwd(fn):
            x.grad = w.grad = None
            fn(x, w).backward(dy)
            return x.grad, w.grad

        expected = fwd_bwd(rmsnorm)
        metrics.reset()
        result, (_, bwd_code) = run_and_get_code(fwd_bwd, torch.compile(rmsnorm))
        self.assertEqual(result, expected, atol=1e-2, rtol=1e-2)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        # RSPLIT_SIZE marks the mix-order kernel, which no pool measures, so it keeps pointer loads.
        FileCheck().check("'RSPLIT_SIZE': 'constexpr'").check_not(
            "'uses_tma': True"
        ).check("@triton.jit").run(bwd_code)

    @config.patch(
        {
            "triton.autotune_tensor_descriptor": "all",
            "bundle_triton_into_fx_graph_cache": True,
            "use_static_triton_launcher": True,
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
        }
    )
    def test_tma_variants_that_fail_precompile_are_dropped(self):
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.runtime.triton_heuristics import (
            CachingAutotuner,
            NoTritonLaunchersError,
        )

        make_launchers = CachingAutotuner._make_launchers

        def fail_tma_launchers(autotuner):
            if autotuner.inductor_meta.get("tma_variant"):
                raise NoTritonLaunchersError("injected TMA precompile failure")
            return make_launchers(autotuner)

        def fn(x):
            return torch.softmax(x, dim=-1)

        x = torch.randn(4096, 4096, dtype=torch.bfloat16, device=GPU_TYPE)
        # Inject a precompile failure on the TMA choice so the drop path runs on cold and warm caches.
        with mock.patch.object(CachingAutotuner, "_make_launchers", fail_tma_launchers):
            for cache_hits in range(2):
                torch._dynamo.reset()
                PyCodeCache.cache_clear(purge=True)
                dropped = counters["inductor"]["multi_kernel_sub_kernel_dropped"]
                self.assertEqual(torch.compile(fn)(x), fn(x), atol=1e-2, rtol=1.6e-2)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], cache_hits)
                self.assertGreater(
                    counters["inductor"]["multi_kernel_sub_kernel_dropped"], dropped
                )

    @config.patch({"force_disable_caches": True})
    def test_tma_variants_that_cannot_join_the_pool_are_dropped(self):
        # Bool has no tensor-map dtype, so the TMA choice repeats the baseline and is dropped.
        flags = torch.randint(0, 2, (4096, 4096), dtype=torch.bool, device=GPU_TYPE)
        metrics.reset()
        result, (code,) = run_and_get_code(torch.compile(torch.logical_not), flags)
        self.assertEqual(result, torch.logical_not(flags), exact_device=True)
        FileCheck().check_count("@triton.jit", 1, exactly=True).run(code)
        FileCheck().check_not("async_compile.multi_kernel").run(code)
        self.assertEqual(metrics.generated_kernel_count, 1)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_GPU or TRITON_HAS_CPU:
        run_tests(needs="filelock")
