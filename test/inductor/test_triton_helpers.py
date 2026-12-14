# Owner(s): ["module: inductor"]

"""Tests for triton_helpers functions.

Covers:
- rounding_to_int: integer inputs bypass floating-point-only libdevice
  functions while floating inputs use the requested rounding operation.
- exclusive_scan_decoupled_lookback_64 dtype fix (D89705211): ensures
  `test_target` maintains consistent dtype by using `tl.full([], -1, index.dtype)`
  instead of the literal `-1`.
- select_one bitcast fix for sub-32-bit dtypes (D93872067): ensures the
  intermediate result from `tl.sum()` is truncated back to the original-width
  integer type before the final bitcast, preventing size mismatch errors.
"""

import torch
from torch._inductor.runtime.triton_helpers import (
    exclusive_scan_decoupled_lookback_64,
    exp,
    max2,
    max2_strict,
    maximum,
    min2,
    min2_strict,
    minimum,
    online_softmax_combine,
    online_softmax_combine_with_sum,
    rand4x,
    randn4x,
    rounding_to_int,
    select_one,
    trunc_to_float,
)
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_dtype import floating_types
from torch.testing._internal.common_utils import parametrize
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU, requires_gpu


if HAS_GPU:
    import triton  # @manual
    from triton import language as tl

    @triton.jit
    def _add_combine_fn(a, b):
        return a + b

    @triton.jit
    def test_kernel_exclusive_scan(
        scratch_ptr,
        block_value_ptr,
        index_ptr,
        result_ptr,
    ):
        block_value = tl.load(block_value_ptr)
        index = tl.load(index_ptr)

        exclusive_prefix = exclusive_scan_decoupled_lookback_64(
            scratch_ptr,
            block_value,
            index,
            _add_combine_fn,
        )

        tl.store(result_ptr, exclusive_prefix)

    @triton.jit
    def test_kernel_select_one(
        x_ptr,
        mask_ptr,
        result_ptr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offsets)
        mask = tl.load(mask_ptr + offsets)
        result = select_one(x, mask, dim=0)
        tl.store(result_ptr, result)

    @triton.jit
    def test_kernel_random_4x_order(
        seed,
        helper_result_ptr,
        expected_result_ptr,
        BLOCK_SIZE: tl.constexpr,
        NORMAL: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK_SIZE)
        reduced_offsets = tl.arange(0, (BLOCK_SIZE + 3) // 4)

        if NORMAL:
            helper = randn4x(seed, offsets)
            r0, r1, r2, r3 = tl.randn4x(seed, reduced_offsets)
        else:
            helper = rand4x(seed, offsets)
            r0, r1, r2, r3 = tl.rand4x(seed, reduced_offsets)

        base = 4 * reduced_offsets
        tl.store(expected_result_ptr + base, r0, mask=base < BLOCK_SIZE)
        tl.store(expected_result_ptr + base + 1, r1, mask=base + 1 < BLOCK_SIZE)
        tl.store(expected_result_ptr + base + 2, r2, mask=base + 2 < BLOCK_SIZE)
        tl.store(expected_result_ptr + base + 3, r3, mask=base + 3 < BLOCK_SIZE)
        tl.store(helper_result_ptr + offsets, helper)

    @triton.jit
    def test_kernel_random_4x_distribution(
        seed,
        result_ptr,
        BLOCK_SIZE: tl.constexpr,
        NORMAL: tl.constexpr,
        BASE: tl.constexpr = 0,
        STRIDE: tl.constexpr = 1,
    ):
        idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offsets = BASE + idx * STRIDE
        if NORMAL:
            result = randn4x(seed, offsets)
        else:
            result = rand4x(seed, offsets)
        tl.store(result_ptr + idx, result)

    @triton.jit
    def test_kernel_minimum_maximum(
        a_ptr,
        b_ptr,
        min_ptr,
        max_ptr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK_SIZE)
        a = tl.load(a_ptr + offsets)
        b = tl.load(b_ptr + offsets)
        tl.store(min_ptr + offsets, minimum(a, b))
        tl.store(max_ptr + offsets, maximum(a, b))

    @triton.jit
    def test_kernel_minmax_reduction(
        x_ptr,
        min_ptr,
        max_ptr,
        BLOCK_SIZE: tl.constexpr,
        STRICT: tl.constexpr,
    ):
        row = tl.program_id(0)
        offsets = row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offsets)
        if STRICT:
            tl.store(min_ptr + row, min2_strict(x, 0))
            tl.store(max_ptr + row, max2_strict(x, 0))
        else:
            tl.store(min_ptr + row, min2(x, 0))
            tl.store(max_ptr + row, max2(x, 0))

    @triton.jit
    def test_kernel_rounding_to_int(
        x_ptr,
        result_ptr,
        BLOCK_SIZE: tl.constexpr,
        ROUNDING: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offsets)
        result = rounding_to_int(x, tl.int64, ROUNDING)
        tl.store(result_ptr + offsets, result)

    @triton.jit
    def test_kernel_trunc_to_float(
        x_ptr,
        result_ptr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offsets)
        result = trunc_to_float(x, tl.float32)
        tl.store(result_ptr + offsets, result)

    @triton.jit
    def test_kernel_online_softmax_combine(
        a_ptr,
        b_ptr,
        sa_ptr,
        sb_ptr,
        actual_ptr,
        expected_ptr,
        N: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        FAST: tl.constexpr,
        STRICT: tl.constexpr,
        WITH_SUM: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        a = tl.load(a_ptr + offsets, mask, other=0)
        b = tl.load(b_ptr + offsets, mask, other=0)
        sa = tl.load(sa_ptr + offsets, mask, other=0)
        sb = tl.load(sb_ptr + offsets, mask, other=0)
        maximum_value = tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
        if STRICT:
            maximum_value = tl.where(a == b, b, maximum_value)
        scale_a = tl.where(
            maximum_value == -float("inf"), 1.0, exp(a - maximum_value, FAST)
        )
        scale_b = tl.where(
            maximum_value == -float("inf"), 1.0, exp(b - maximum_value, FAST)
        )
        if WITH_SUM:
            result_max, result_sum = online_softmax_combine_with_sum(
                a, sa, b, sb, FAST, STRICT
            )
            expected_sum = tl.fma(sa, scale_a, sb * scale_b)
        else:
            result_max, result_sum = online_softmax_combine(a, sa, b, FAST, STRICT)
            expected_sum = tl.fma(sa, scale_a, scale_b)
        tl.store(actual_ptr + offsets, result_max, mask)
        tl.store(actual_ptr + offsets + N, result_sum, mask)
        tl.store(expected_ptr + offsets, maximum_value, mask)
        tl.store(expected_ptr + offsets + N, expected_sum, mask)


class RoundingToIntTest(TestCase):
    @dtypes(torch.int32, torch.int64, torch.float32, torch.float64)
    @parametrize("rounding_type", ["ceil", "floor", "trunc"])
    def test_integer_and_float_inputs(self, device, dtype, rounding_type) -> None:
        rounding_fn = getattr(torch, rounding_type)
        values = [-3.75, -2.0, -1.0, 0.0, 1.0, 2.0, 3.75, 5.5]
        x = torch.tensor(values, dtype=dtype, device=device)
        result = torch.empty(x.numel(), dtype=torch.int64, device=device)
        test_kernel_rounding_to_int[(1,)](
            x, result, BLOCK_SIZE=x.numel(), ROUNDING=rounding_type
        )
        self.assertEqual(result, rounding_fn(x).to(torch.int64))

    @dtypes(torch.int32, torch.int64, torch.float32)
    def test_trunc_to_float_integer_and_float_inputs(self, device, dtype) -> None:
        values = [-3.75, -2.0, -1.0, -0.0, 0.0, 1.0, 2.0, 3.75]
        x = torch.tensor(values, dtype=dtype, device=device)
        result = torch.empty(x.numel(), dtype=torch.float32, device=device)
        test_kernel_trunc_to_float[(1,)](x, result, BLOCK_SIZE=x.numel())

        expected = torch.trunc(x.to(torch.float32)) + torch.zeros_like(result)
        self.assertEqual(result.view(torch.int32), expected.view(torch.int32))


class OnlineSoftmaxCombineTest(TestCase):
    @dtypes(*floating_types())
    @parametrize("fast", (False, True))
    @parametrize("strict", (False, True))
    @parametrize("with_sum", (False, True))
    @parametrize("fusion", (False, True))
    def test_combine_special_values(
        self, device, dtype, fast, strict, with_sum, fusion
    ) -> None:
        finfo = torch.finfo(dtype)
        values = torch.tensor(
            [
                -float("inf"),
                float("inf"),
                float("nan"),
                -0.0,
                0.0,
                -1e30,
                1e30,
                -90.0,
                90.0,
                -1.0,
                1.0,
                1e-30,
                finfo.min,
                finfo.max,
                -finfo.tiny,
                finfo.tiny,
                -finfo.tiny * finfo.eps,
                finfo.tiny * finfo.eps,
            ],
            dtype=dtype,
            device=device,
        )
        a, b = torch.meshgrid(values, values, indexing="ij")
        finite = torch.linspace(-80, 80, 256, device=device, dtype=dtype)
        a = torch.cat((a.flatten(), finite))
        b = torch.cat((b.flatten(), finite.flip(0)))
        n = a.numel()
        sa = torch.linspace(0, 16, n, device=device, dtype=dtype)
        sb = sa.flip(0)
        actual = torch.empty(2 * n, device=device, dtype=dtype)
        expected = torch.empty_like(actual)
        test_kernel_online_softmax_combine[(1,)](
            a,
            b,
            sa,
            sb,
            actual,
            expected,
            N=n,
            BLOCK_SIZE=triton.next_power_of_2(n),
            FAST=fast,
            STRICT=strict,
            WITH_SUM=with_sum,
            enable_fp_fusion=fusion,
        )
        self.assertEqual(actual.isnan(), expected.isnan())
        mask = ~expected.isnan()
        bits = torch.int32 if dtype == torch.float32 else torch.int64
        self.assertEqual(actual.view(bits)[mask], expected.view(bits)[mask])


class ExclusiveScanDecoupledLookback64Test(TestCase):
    """Test cases for exclusive_scan_decoupled_lookback_64 dtype fix."""

    @requires_gpu()
    def test_flag_2_branch_with_int64_index(self) -> None:
        """Test `if flag == 2` branch with int64 index."""
        device = torch.device(GPU_TYPE)

        # Scratch memory layout per block: [flag, partial_aggregate, inclusive_prefix]
        # Block 0: flag=2 (inclusive prefix ready), inclusive_prefix=10.0
        scratch = torch.zeros(6, dtype=torch.uint64, device=device)
        scratch[0] = 2
        inclusive_prefix_value = torch.tensor(
            [10.0], dtype=torch.float64, device=device
        )
        scratch[2] = inclusive_prefix_value.view(torch.int64).item()

        block_value = torch.tensor([5.0], dtype=torch.float64, device=device)
        index = torch.tensor([1], dtype=torch.int64, device=device)
        result = torch.zeros(1, dtype=torch.float64, device=device)

        test_kernel_exclusive_scan[(1,)](scratch, block_value, index, result)

        # Block 1's exclusive prefix = Block 0's inclusive prefix = 10.0
        expected = torch.tensor([10.0], dtype=torch.float64, device=device)
        torch.testing.assert_close(result, expected)

    @requires_gpu()
    def test_flag_2_branch_with_int32_index(self) -> None:
        """Test `if flag == 2` branch with int32 index."""
        device = torch.device(GPU_TYPE)

        # Scratch memory layout per block: [flag, partial_aggregate, inclusive_prefix]
        # Block 0: flag=2 (inclusive prefix ready), inclusive_prefix=10.0
        scratch = torch.zeros(6, dtype=torch.uint64, device=device)
        scratch[0] = 2
        inclusive_prefix_value = torch.tensor(
            [10.0], dtype=torch.float64, device=device
        )
        scratch[2] = inclusive_prefix_value.view(torch.int64).item()

        block_value = torch.tensor([5.0], dtype=torch.float64, device=device)
        index = torch.tensor([1], dtype=torch.int32, device=device)
        result = torch.zeros(1, dtype=torch.float64, device=device)

        test_kernel_exclusive_scan[(1,)](scratch, block_value, index, result)

        # Block 1's exclusive prefix = Block 0's inclusive prefix = 10.0
        expected = torch.tensor([10.0], dtype=torch.float64, device=device)
        torch.testing.assert_close(result, expected)


class SelectOneTest(TestCase):
    """Test cases for select_one bitcast fix with sub-32-bit dtypes.

    The fix (D93872067) adds an intermediate .to(idtype) truncation before
    the final bitcast in select_one. Without this fix, tl.sum() promotes
    sub-32-bit unsigned integers (e.g. uint16) to int32, and the subsequent
    bitcast from int32 to a 16-bit dtype fails with a size mismatch error.
    """

    def _run_select_one(self, dtype: torch.dtype) -> None:
        device = torch.device(GPU_TYPE)
        BLOCK_SIZE = 4

        # Create input tensor and a one-hot mask selecting the element at index 2
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=device)
        mask = torch.tensor([0, 0, 1, 0], dtype=torch.int32, device=device)
        result = torch.zeros(1, dtype=dtype, device=device)

        test_kernel_select_one[(1,)](x, mask, result, BLOCK_SIZE=BLOCK_SIZE)

        expected = torch.tensor([3.0], dtype=dtype, device=device)
        torch.testing.assert_close(result, expected)

    @requires_gpu()
    def test_select_one_bfloat16(self) -> None:
        """Test select_one with bfloat16 (16-bit) — triggers the bitcast fix."""
        self._run_select_one(torch.bfloat16)

    @requires_gpu()
    def test_select_one_float16(self) -> None:
        """Test select_one with float16 (16-bit) — triggers the bitcast fix."""
        self._run_select_one(torch.float16)

    @requires_gpu()
    def test_select_one_float32(self) -> None:
        """Test select_one with float32 (32-bit) — baseline that always worked."""
        self._run_select_one(torch.float32)

    @requires_gpu()
    def test_select_one_float64(self) -> None:
        """Test select_one with float64 (64-bit) — baseline that always worked."""
        self._run_select_one(torch.float64)


class Random4xTest(TestCase):
    """Test cases for rand4x/randn4x helper packing order."""

    def _run_random_4x_order(self, normal: bool, block_size: int) -> None:
        device = torch.device(GPU_TYPE)
        helper_result = torch.empty(block_size, dtype=torch.float32, device=device)
        expected_result = torch.empty(block_size, dtype=torch.float32, device=device)

        test_kernel_random_4x_order[(1,)](
            1234,
            helper_result,
            expected_result,
            BLOCK_SIZE=block_size,
            NORMAL=normal,
        )

        torch.testing.assert_close(helper_result, expected_result, atol=0, rtol=0)

    def _run_random_4x_arbitrary_offsets(self, normal: bool) -> None:
        device = torch.device(GPU_TYPE)
        block_size, stride, base = 16, 65, 3
        full = torch.empty(2048, dtype=torch.float32, device=device)
        strided = torch.empty(block_size, dtype=torch.float32, device=device)

        test_kernel_random_4x_distribution[(8,)](
            1234, full, BLOCK_SIZE=256, NORMAL=normal
        )
        test_kernel_random_4x_distribution[(1,)](
            1234,
            strided,
            BLOCK_SIZE=block_size,
            NORMAL=normal,
            BASE=base,
            STRIDE=stride,
        )
        torch.testing.assert_close(
            strided, full[base : base + block_size * stride : stride], atol=0, rtol=0
        )

    @requires_gpu()
    def test_rand4x_order(self) -> None:
        self._run_random_4x_order(normal=False, block_size=16)

    @requires_gpu()
    def test_randn4x_order(self) -> None:
        self._run_random_4x_order(normal=True, block_size=16)

    @requires_gpu()
    def test_rand4x_order_quarter_block_size_2(self) -> None:
        self._run_random_4x_order(normal=False, block_size=8)

    @requires_gpu()
    def test_randn4x_order_quarter_block_size_2(self) -> None:
        self._run_random_4x_order(normal=True, block_size=8)

    @requires_gpu()
    def test_rand4x_order_block_size_2(self) -> None:
        self._run_random_4x_order(normal=False, block_size=2)

    @requires_gpu()
    def test_randn4x_order_block_size_2(self) -> None:
        self._run_random_4x_order(normal=True, block_size=2)

    @requires_gpu()
    def test_rand4x_arbitrary_offsets(self) -> None:
        self._run_random_4x_arbitrary_offsets(normal=False)

    @requires_gpu()
    def test_randn4x_arbitrary_offsets(self) -> None:
        self._run_random_4x_arbitrary_offsets(normal=True)

    def _run_random_4x_block_size_stability(self, normal: bool) -> None:
        device = torch.device(GPU_TYPE)
        sample_count = 1024
        small_block_result = torch.empty(
            sample_count, dtype=torch.float32, device=device
        )
        large_block_result = torch.empty(
            sample_count, dtype=torch.float32, device=device
        )

        test_kernel_random_4x_distribution[(sample_count // 8,)](
            1234,
            small_block_result,
            BLOCK_SIZE=8,
            NORMAL=normal,
        )
        test_kernel_random_4x_distribution[(sample_count // 1024,)](
            1234,
            large_block_result,
            BLOCK_SIZE=1024,
            NORMAL=normal,
        )

        torch.testing.assert_close(small_block_result, large_block_result)

    @requires_gpu()
    def test_rand4x_block_size_stability(self) -> None:
        self._run_random_4x_block_size_stability(normal=False)

    @requires_gpu()
    def test_randn4x_block_size_stability(self) -> None:
        self._run_random_4x_block_size_stability(normal=True)

    @requires_gpu()
    def test_rand4x_distribution(self) -> None:
        device = torch.device(GPU_TYPE)
        block_size = 1024
        num_blocks = 128
        sample_count = block_size * num_blocks
        result = torch.empty(sample_count, dtype=torch.float32, device=device)

        test_kernel_random_4x_distribution[(num_blocks,)](
            1234,
            result,
            BLOCK_SIZE=block_size,
            NORMAL=False,
        )

        self.assertGreaterEqual(result.min().item(), 0.0)
        self.assertLess(result.max().item(), 1.0)
        self.assertLess(abs(result.mean().item() - 0.5), 0.01)
        self.assertLess(abs(result.var(unbiased=False).item() - (1.0 / 12.0)), 0.01)

        bins = torch.histc(result, bins=10, min=0.0, max=1.0)
        max_bucket_error = (bins - sample_count / 10).abs().max().item()
        self.assertLess(max_bucket_error / (sample_count / 10), 0.08)

    @requires_gpu()
    def test_randn4x_distribution(self) -> None:
        device = torch.device(GPU_TYPE)
        block_size = 1024
        num_blocks = 128
        sample_count = block_size * num_blocks
        result = torch.empty(sample_count, dtype=torch.float32, device=device)

        test_kernel_random_4x_distribution[(num_blocks,)](
            1234,
            result,
            BLOCK_SIZE=block_size,
            NORMAL=True,
        )

        mean = result.mean().item()
        centered = result - mean
        variance = centered.square().mean().item()
        skewness = (centered.pow(3).mean() / (variance**1.5)).item()

        self.assertLess(abs(mean), 0.02)
        self.assertLess(abs(variance - 1.0), 0.05)
        self.assertLess(abs(skewness), 0.05)


class MinimumMaximumTest(TestCase):
    def test_elementwise_nan_and_signed_zero(self, device: str) -> None:
        a = torch.tensor(
            [
                -0.0,
                0.0,
                float("nan"),
                1.0,
                float("nan"),
                float("inf"),
                -float("inf"),
                2.0,
            ],
            device=device,
        )
        b = torch.tensor(
            [
                0.0,
                -0.0,
                1.0,
                float("nan"),
                float("nan"),
                -float("inf"),
                float("inf"),
                -2.0,
            ],
            device=device,
        )
        actual_min = torch.empty_like(a)
        actual_max = torch.empty_like(a)
        test_kernel_minimum_maximum[(1,)](
            a,
            b,
            actual_min,
            actual_max,
            BLOCK_SIZE=a.numel(),
        )

        expected_min = torch.minimum(a, b)
        expected_max = torch.maximum(a, b)
        self.assertEqual(actual_min, expected_min)
        self.assertEqual(actual_max, expected_max)
        self.assertEqual(
            actual_min[:2].view(torch.int32), expected_min[:2].view(torch.int32)
        )
        self.assertEqual(
            actual_max[:2].view(torch.int32), expected_max[:2].view(torch.int32)
        )

    def test_reduction_nan(self, device: str) -> None:
        x = torch.tensor(
            [
                [1.0, -2.0, 3.0, float("nan")],
                [float("inf"), 2.0, -float("inf"), 1.0],
            ],
            device=device,
        )
        actual_min = torch.empty(x.shape[0], device=device)
        actual_max = torch.empty(x.shape[0], device=device)
        test_kernel_minmax_reduction[(x.shape[0],)](
            x,
            actual_min,
            actual_max,
            BLOCK_SIZE=x.shape[1],
            STRICT=False,
        )

        self.assertEqual(actual_min, torch.amin(x, dim=1))
        self.assertEqual(actual_max, torch.amax(x, dim=1))

    def test_reduction_signed_zero(self, device: str) -> None:
        x = torch.tensor(
            [
                [-0.0, 0.0, 0.0, 0.0],
                [0.0, -0.0, -0.0, -0.0],
                [-0.0, 0.0, -0.0, 0.0],
                [0.0, -0.0, 0.0, -0.0],
            ],
            device=device,
        )
        actual_min = torch.empty(x.shape[0], device=device)
        actual_max = torch.empty(x.shape[0], device=device)
        test_kernel_minmax_reduction[(x.shape[0],)](
            x,
            actual_min,
            actual_max,
            BLOCK_SIZE=x.shape[1],
            STRICT=True,
        )

        expected_min = torch.amin(x, dim=1)
        expected_max = torch.amax(x, dim=1)
        self.assertEqual(actual_min.view(torch.int32), expected_min.view(torch.int32))
        self.assertEqual(actual_max.view(torch.int32), expected_max.view(torch.int32))

    def test_reduction_relaxed_signed_zero(self, device: str) -> None:
        x = torch.tensor(
            [
                [-0.0, 0.0, 0.0, 0.0],
                [0.0, -0.0, -0.0, -0.0],
            ],
            device=device,
        )
        actual_min = torch.empty(x.shape[0], device=device)
        actual_max = torch.empty(x.shape[0], device=device)
        test_kernel_minmax_reduction[(x.shape[0],)](
            x,
            actual_min,
            actual_max,
            BLOCK_SIZE=x.shape[1],
            STRICT=False,
        )

        actual_min_bits = actual_min.view(torch.int32)
        actual_max_bits = actual_max.view(torch.int32)
        self.assertEqual(actual_min_bits, torch.full_like(actual_min_bits, -(1 << 31)))
        self.assertEqual(actual_max_bits, torch.zeros_like(actual_max_bits))


if HAS_GPU:
    instantiate_device_type_tests(
        OnlineSoftmaxCombineTest, globals(), only_for=GPU_TYPE, allow_xpu=True
    )
    instantiate_device_type_tests(MinimumMaximumTest, globals(), only_for=GPU_TYPE)
    instantiate_device_type_tests(
        RoundingToIntTest,
        globals(),
        only_for=GPU_TYPE,
        allow_xpu=True,
    )


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
