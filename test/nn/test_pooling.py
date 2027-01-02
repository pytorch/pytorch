# Owner(s): ["module: nn"]
import contextlib
import itertools
import math
import operator
import os
import random
import subprocess
import sys
import unittest
from functools import partial, reduce
from itertools import repeat

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import inf, nan
from torch.autograd import gradcheck, gradgradcheck
from torch.testing import make_tensor
from torch.testing._internal.common_cuda import has_device_side_assert
from torch.testing._internal.common_device_type import (
    dtypes,
    dtypesIfCUDA,
    dtypesIfXPU,
    expectedFailureCUDA,
    expectedFailureMeta,
    expectedFailureMPS,
    expectedFailureXLA,
    expectedFailureXPU,
    instantiate_device_type_tests,
    largeMPSBufferTest,
    largeTensorTest,
    onlyAccelerator,
    skipMPSIf,
    TEST_WITH_ROCM,
)
from torch.testing._internal.common_dtype import floating_types_and
from torch.testing._internal.common_nn import (
    _test_bfloat16_ops,
    _test_module_empty_input,
    NNTestCase,
)
from torch.testing._internal.common_utils import (
    decorateIf,
    DeterministicGuard,
    gcIfJetson,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize as parametrize_test,
    run_tests,
    set_default_dtype,
    slowTest,
    subtest,
    TEST_WITH_TORCHDYNAMO,
    TEST_WITH_UBSAN,
    TestCase,
)


class TestAvgPool(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _sum_pool2d(self, x, kernel_size):
        windows = torch.nn.functional.unfold(
            x, kernel_size=kernel_size, stride=kernel_size
        )
        return torch.sum(windows, dim=1)

    def _sum_pool3d(self, x, kernel_size):
        # Because unfold does not support 3D sliding window we will split tensor to multiple tensors and calculate sum
        h = kernel_size[0]
        splited_x = [t.sum(0) for t in x.split(h) if t.size(0) == h]
        # sum_pool2d assumes tensor in (1, 1, n, m) view, so unsqueeze two times
        splited_x = [
            self._sum_pool2d(t.unsqueeze(0).unsqueeze(0), kernel_size[1:])
            for t in splited_x
        ]
        joined_x = torch.cat(splited_x)
        return joined_x.view(1, joined_x.numel())

    def _avg_pool2d(self, x, kernel_size):
        size = reduce(operator.mul, kernel_size)
        return self._sum_pool2d(x, kernel_size) / size

    def _avg_pool3d(self, x, kernel_size):
        size = reduce(operator.mul, kernel_size)
        return self._sum_pool3d(x, kernel_size) / size

    def test_doubletensor_avg_pool2d(self):
        n, m = 5, 8
        input = torch.rand(1, 1, n, m, dtype=torch.double)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                actual = torch.nn.functional.avg_pool2d(input[0], (i, j))
                actual = actual.view(1, actual.numel())
                expected = self._avg_pool2d(input, (i, j))
                self.assertEqual(actual, expected, rtol=0, atol=1e-5)

    def test_doubletensor_avg_pool2d_with_divisor(self):
        n, m = 3, 3
        input = torch.rand(1, 1, n, m, dtype=torch.double)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                for divisor in [1, 7, i * j]:
                    actual = F.avg_pool2d(input[0], (i, j), divisor_override=divisor)
                    actual = actual.view(1, actual.numel())
                    expected = self._sum_pool2d(input, (i, j)) / divisor
                    self.assertEqual(actual, expected, rtol=0, atol=1e-5)

    def test_doubletensor_avg_pool3d(self):
        h, w, d = 5, 6, 7
        input = torch.rand(h, w, d, dtype=torch.double)
        for i in range(1, h + 1):
            for j in range(1, w + 1):
                for k in range(1, d + 1):
                    actual = torch.nn.functional.avg_pool3d(
                        input.unsqueeze(0), (i, j, k)
                    )
                    actual = actual.view(1, actual.numel())
                    expected = self._avg_pool3d(input, (i, j, k))
                    self.assertEqual(actual, expected, rtol=0, atol=1e-5)

    def test_doubletensor_avg_pool3d_with_divisor(self):
        h, w, d = 6, 5, 7
        input = torch.rand(h, w, d, dtype=torch.double)
        for i in range(1, h + 1):
            for j in range(1, w + 1):
                for k in range(1, d + 1):
                    for divisor in [1, 7, i * j]:
                        actual = torch.nn.functional.avg_pool3d(
                            input.unsqueeze(0), (i, j, k), divisor_override=divisor
                        )
                        actual = actual.view(1, actual.numel())
                        expected = self._sum_pool3d(input, (i, j, k)) / divisor
                        self.assertEqual(actual, expected, rtol=0, atol=1e-5)


class TestAvgPoolDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_avg_pool1d_ceil_mode(self, device):
        # Regression test for gh-36977
        x = 10 * torch.randn((1, 16, 4), device=device)
        y = torch.nn.functional.avg_pool1d(
            x, ceil_mode=True, count_include_pad=True, kernel_size=1, stride=2
        )
        self.assertTrue(not torch.isnan(y).any())

    def test_avg_pool2d_ceil_mode(self, device):
        # Regression test for gh-36977
        x = 10 * torch.randn((1, 16, 4, 4), device=device)
        y = torch.nn.functional.avg_pool2d(
            x,
            ceil_mode=True,
            count_include_pad=True,
            kernel_size=(1, 2),
            padding=(0, 1),
            stride=2,
        )
        self.assertTrue(not torch.isnan(y).any())

    def test_avg_pool3d_ceil_mode(self, device):
        # Regression test for gh-36977
        x = 10 * torch.randn((1, 16, 4, 4, 4), device=device)
        y = torch.nn.functional.avg_pool3d(
            x, ceil_mode=True, count_include_pad=True, kernel_size=(1, 2, 3), stride=2
        )
        self.assertTrue(not torch.isnan(y).any())

    @onlyOn(["cpu", "cuda"])
    @dtypes(torch.float32, torch.float64)
    def test_avg_pool3d_window_larger_than_input(self, device, dtype):
        # avg_pool1d/2d accept an input that is smaller than the kernel when the
        # padding (or ceil_mode) makes the window valid. avg_pool3d used to
        # reject it by comparing the unpadded input size with the kernel size.
        configs = itertools.product(
            (1, 2), (3, 4), (1, 2, 3), (0, 1, 2), (False, True), (False, True)
        )
        for width, kernel, stride, padding, ceil_mode, count_include_pad in configs:
            if padding > kernel // 2:
                continue
            x2d = torch.randn(
                1, 2, 1, width, device=device, dtype=dtype, requires_grad=True
            )
            x3d = x2d.detach().clone().view(1, 2, 1, 1, width).requires_grad_()
            kwargs = {"ceil_mode": ceil_mode, "count_include_pad": count_include_pad}
            args_2d = {
                "kernel_size": (1, kernel),
                "stride": (1, stride),
                "padding": (0, padding),
            }
            args_3d = {
                "kernel_size": (1, 1, kernel),
                "stride": (1, 1, stride),
                "padding": (0, 0, padding),
            }
            try:
                expected = F.avg_pool2d(x2d, **args_2d, **kwargs)
            except RuntimeError:
                # No valid output window, avg_pool3d must reject it as well.
                with self.assertRaises(RuntimeError):
                    F.avg_pool3d(x3d, **args_3d, **kwargs)
                continue
            actual = F.avg_pool3d(x3d, **args_3d, **kwargs)
            msg = f"{width=} {kernel=} {stride=} {padding=} {ceil_mode=} {count_include_pad=}"
            self.assertEqual(actual.view_as(expected), expected, msg=msg)

            grad = torch.randn_like(expected)
            expected.backward(grad)
            actual.backward(grad.view_as(actual))
            self.assertEqual(x3d.grad.view_as(x2d.grad), x2d.grad, msg=msg)
        

class TestPoolingNN(NNTestCase):
    hw_classification = HardwareClassification.GENERIC

    _do_cuda_memory_leak_check = True
    _do_cuda_non_default_stream = True

    def test_adaptive_pooling_size_none(self):
        for numel in (2, 3):
            for pool_type in ("Max", "Avg"):
                cls_name = f"Adaptive{pool_type}Pool{numel}d"
                module_cls = getattr(nn, cls_name)
                output_size = (2,) * (numel - 1) + (None,)
                module = module_cls(output_size)

                input = torch.randn((4,) * (numel + 1))
                output = module(input)
                self.assertEqual(output.size(), (4,) + (2,) * (numel - 1) + (4,))

    @unittest.skipIf(TEST_WITH_UBSAN, "signed integer overflow error with UBSAN")
    def test_adaptive_pooling_size_overflow(self):
        # 0x0x3fffffffffffffff * 2 * 2 = 0xfffffffffffffffc = -4 as int64_t
        # Tensor::numel() return int64_t, so following check that negative allocs are correctly handled
        self.assertRaises(
            RuntimeError,
            lambda: torch.nn.AdaptiveMaxPool1d(0x3FFFFFFFFFFFFFFF)(
                torch.empty([2, 2, 2])
            ),
        )

    def test_adaptive_avg_pooling_backward_fails_meta(self):
        # Meta must reject the same shapes as eager so fake tensors and compile match
        backward2d = torch.ops.aten._adaptive_avg_pool2d_backward
        backward3d = torch.ops.aten._adaptive_avg_pool3d_backward
        cl = torch.channels_last
        ndim_msg = "Expected dimensions"
        dim_msg = "must have the same size at dim"
        cases = [
            (backward2d, (1, 2, 7), (1, 2, 3, 3), None, ndim_msg),
            (backward2d, (1, 3, 7, 7), (1, 2, 3, 3), None, dim_msg),
            (backward2d, (1, 2, 7, 7), (1, 3, 3, 3), cl, dim_msg),
            (backward3d, (1, 2, 7, 7), (1, 2, 3, 3, 3), None, ndim_msg),
            (backward3d, (1, 3, 7, 7, 7), (1, 2, 3, 3, 3), None, dim_msg),
        ]
        for op, grad_shape, input_shape, memory_format, msg in cases:
            grad_output = torch.empty(grad_shape, device="meta")
            input = torch.empty(input_shape, device="meta")
            if memory_format is not None:
                grad_output = grad_output.to(memory_format=memory_format)
                input = input.to(memory_format=memory_format)
            with self.assertRaisesRegex(ValueError, msg):
                op(grad_output, input)

    @parametrize_test("dtype", [torch.bfloat16, torch.float16])
    @parametrize_test(
        "mod",
        [
            subtest(torch.nn.AdaptiveAvgPool2d, name="AdaptiveAvgPool2d"),
            subtest(torch.nn.AdaptiveMaxPool2d, name="AdaptiveMaxPool2d"),
        ],
    )
    @parametrize_test(
        "memory_format",
        [
            subtest(torch.contiguous_format, name="contiguous"),
            subtest(torch.channels_last, name="channels_last"),
        ],
    )
    def test_adaptive_pooling_lower_precision(self, dtype, mod, memory_format):
        device = "cpu"

        input = torch.randint(1, 10, (3, 19, 8, 8), dtype=torch.float32)
        input = input.to(device).to(memory_format=memory_format).requires_grad_()
        pool = mod((7, 7)).to(device)

        input2 = input.detach().clone().to(dtype=dtype).requires_grad_(True)

        out = pool(input)
        out.sum().backward()
        out2 = pool(input2)
        out2.sum().backward()

        self.assertTrue(out2.is_contiguous(memory_format=memory_format))
        self.assertEqual(out2.dtype, dtype)
        self.assertEqual(input2.grad.dtype, dtype)
        self.assertEqual(out, out2.float(), atol=0.1, rtol=0)
        self.assertEqual(input.grad, input2.grad.float(), atol=0.1, rtol=0)

    def test_MaxUnpool2d_output_size(self):
        m = nn.MaxPool2d(3, stride=2, return_indices=True)
        mu = nn.MaxUnpool2d(3, stride=2)
        big_t = torch.rand(1, 1, 6, 6)
        big_t[0][0][4][4] = 100
        output_big, indices_big = m(big_t)
        self.assertRaises(RuntimeError, lambda: mu(output_big, indices_big))

        small_t = torch.rand(1, 1, 5, 5)
        for i in range(0, 4, 2):
            for j in range(0, 4, 2):
                small_t[:, :, i, j] = 100
        output_small, indices_small = m(small_t)
        for h in range(3, 10):
            for w in range(3, 10):
                if 4 <= h <= 6 and 4 <= w <= 6:
                    size = (h, w)
                    if h == 6:
                        size = (1, 1) + size

                    mu(output_small, indices_small, output_size=size)
                else:
                    self.assertRaises(
                        ValueError, lambda: mu(output_small, indices_small, (h, w))
                    )

    def test_max_unpool2d_nhwc_cpu(self):
        input = torch.randn(2, 10, 9, 9).float().cpu()
        input = input.contiguous(memory_format=torch.channels_last)
        ref_input = input.clone().contiguous()

        pool = nn.MaxPool2d(3, stride=2, return_indices=True).cpu()
        ref_pool = nn.MaxPool2d(3, stride=2, return_indices=True).cpu()

        out, ind = pool(input)
        ref_out, ref_ind = ref_pool(ref_input)
        out.requires_grad_()
        ref_out.requires_grad_()

        unpool = nn.MaxUnpool2d(3, stride=2).cpu()
        ref_unpool = nn.MaxUnpool2d(3, stride=2).cpu()

        upout = unpool(out, ind)
        ref_upout = ref_unpool(ref_out, ref_ind)

        grad = torch.randn(upout.size()).float().cpu()
        grad = grad.contiguous(memory_format=torch.channels_last)
        ref_grad = grad.clone().contiguous()

        upout.backward(grad)
        ref_upout.backward(ref_grad)

        self.assertTrue(upout.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(ref_upout.is_contiguous())
        self.assertTrue(torch.allclose(upout, ref_upout))
        self.assertTrue(torch.allclose(out.grad, ref_out.grad))

    def test_max_unpool(self):
        with set_default_dtype(torch.double):
            # Test 1D
            output, indices = F.max_pool1d(
                torch.randn([1, 1, 4]), 2, stride=2, return_indices=True
            )
            self.assertEqual(
                F.max_unpool1d(output, indices, 2),
                F.max_unpool1d(output, indices, 2, stride=2),
            )

            # Test list / tuple passed as argument to max_unpool1d
            input = torch.randn([1, 1, 5], requires_grad=True)
            output, indices = F.max_pool1d(input, 2, stride=2, return_indices=True)
            self.assertEqual(
                F.max_unpool1d(output, indices, 2, stride=2, output_size=input.shape),
                F.max_unpool1d(output, indices, 2, stride=2, output_size=input.size()),
            )
            gradcheck(F.max_unpool1d, (output, indices, 2), check_forward_ad=True)

            # Test 2D
            output, indices = F.max_pool2d(
                torch.randn([1, 1, 4, 4], requires_grad=True),
                2,
                stride=2,
                return_indices=True,
            )
            self.assertEqual(
                F.max_unpool2d(output, indices, 2),
                F.max_unpool2d(output, indices, 2, stride=2),
            )
            gradcheck(F.max_unpool2d, (output, indices, 2), check_forward_ad=True)

            # Test 3D
            output, indices = F.max_pool3d(
                torch.randn([4, 4, 4, 4, 4], requires_grad=True),
                2,
                stride=2,
                return_indices=True,
            )
            self.assertEqual(
                F.max_unpool3d(output, indices, 2),
                F.max_unpool3d(output, indices, 2, stride=2),
            )
            gradcheck(F.max_unpool3d, (output, indices, 2), check_forward_ad=True)

    def test_max_unpool_invalid_output_size(self):
        x = torch.randn(1, 1, 2, 2)
        idx = torch.zeros(1, 1, 2, 2, dtype=torch.long)

        with self.assertRaisesRegex(ValueError, "non-negative spatial dimensions"):
            F.max_unpool2d(x, idx, [1, 1], stride=5, padding=[3, 4])
        with self.assertRaisesRegex(ValueError, "non-negative spatial dimensions"):
            nn.MaxUnpool2d([1, 1], stride=5, padding=[3, 4])(x, idx)
        with self.assertRaisesRegex(ValueError, "non-negative spatial dimensions"):
            F.max_unpool2d(
                x, idx, [1, 1], stride=5, padding=[3, 4], output_size=[-1, 1]
            )

        self.assertEqual(
            F.max_unpool2d(
                x, idx, [1, 1], stride=5, padding=[3, 4], output_size=[1, 1]
            ).shape,
            (1, 1, 1, 1),
        )
        self.assertEqual(
            F.max_unpool2d(
                x, idx, [1, 1], stride=5, padding=[3, 4], output_size=[0, 1]
            ).shape,
            (1, 1, 0, 1),
        )

        x1d = torch.randn(1, 1, 2)
        idx1d = torch.zeros(1, 1, 2, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "non-negative spatial dimensions"):
            F.max_unpool1d(x1d, idx1d, 1, stride=5, padding=4)

        x3d = torch.randn(1, 1, 2, 2, 2)
        idx3d = torch.zeros(1, 1, 2, 2, 2, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "non-negative spatial dimensions"):
            F.max_unpool3d(x3d, idx3d, 1, stride=5, padding=4)

        def call_func(kernel_size, stride, x, idx, padding):
            return torch.nn.MaxUnpool2d(kernel_size, stride, padding)(x, idx)

        compiled_call_func = torch.compile(call_func, backend="aot_eager", dynamic=True)
        with self.assertRaisesRegex(RuntimeError, "non-negative spatial dimensions"):
            compiled_call_func([1, 1], 5, x, idx, [3, 4])

        def aten_call(x, idx):
            return torch.ops.aten.max_unpool2d.default(x, idx, [0, -2])

        compiled_aten_call = torch.compile(aten_call, backend="aot_eager", dynamic=True)
        with self.assertRaisesRegex(RuntimeError, "non-negative spatial dimensions"):
            compiled_aten_call(x, idx)

    def test_max_unpool3d_input_check(self):
        x = torch.ones(1, 3, 1, 1, 1)
        with self.assertRaises(RuntimeError):
            F.max_unpool3d(x, torch.zeros(x.shape, dtype=int), [1, 1])

    def test_quantized_max_pool1d_empty_kernel(self):
        # This used to segfault when called with an empty kernel
        # see https://github.com/pytorch/pytorch/issues/116323
        base = torch.randn(1)
        temp_tensor = torch.quantize_per_tensor(base, 0.1, 10, torch.quint2x4)
        with self.assertRaises(RuntimeError):
            torch.quantized_max_pool1d(temp_tensor, [])

    def test_quantized_max_pool3d(self):
        # This used to segfault when called with a negative dilation
        # see https://github.com/pytorch/pytorch/issues/136716
        input = torch.randn([1, 1, 1, 1, 1])
        input = torch.quantize_per_tensor(input, -0.1, -10, torch.qint32)
        with self.assertRaisesRegex(RuntimeError, "Expected dilation >= 1"):
            torch.quantized_max_pool3d(
                input, (1, 1, 1), (1, 1, 1), (0, 0, 0), (-3, 1, 1)
            )

    def test_LPPool1d_kernel_size_overflow_large(self):
        device = "cpu"

        avgpool = torch.nn.LPPool1d(
            -1.38119e150, 7879455037536781369, ceil_mode=True
        ).to(device)
        inp = torch.randn(3, 15, device=device)

        with self.assertRaisesRegex(
            RuntimeError,
            "value cannot be converted to type int without overflow",
        ):
            avgpool(inp)

    @parametrize_test("dtype", [torch.float, torch.double])
    def test_max_pool1d_corner_cases(self, dtype):
        device = "cpu"

        def check(x, args, expected):
            model = torch.nn.MaxPool1d(*args)
            if isinstance(x, list):
                x = torch.tensor(x, device=device, dtype=dtype)
                expected = torch.tensor(expected, device=device, dtype=dtype)
            self.assertEqual(model(x), expected)

        # Pooling args: (kernel_size, stride, padding, dilation, return_indices, ceil_mode)
        check([[1]], (1, None, 0, 1, False, False), [[1]])
        check([[1]], (2, None, 1, 2, False, False), [[float("-inf")]])
        check(
            [[1], [1]],
            (2, None, 1, 2, False, False),
            [[float("-inf")], [float("-inf")]],
        )
        check([[1, 2]], (2, 1, 1, 2, False, False), [[2, 1]])
        check([[1, 2]], (2, 2, 1, 2, False, True), [[2, 2]])
        # window reaching past the input: used to overflow the ceil division
        # bounding the output range, and read out of bounds
        check([[1, 2, 3, 4]], (2, 2**63 - 1, 0, 2147483647, False, True), [[1]])

    @parametrize_test("dtype", [torch.float16, torch.float32])
    def test_max_pool_indices_corner_cases(self, dtype):
        device = "cpu"

        def check_indices(x, args, expected, op):
            model = op(*args, return_indices=True)
            if isinstance(x, list):
                x = torch.tensor(x, device=device, dtype=dtype)
            if isinstance(expected, list):
                expected = torch.tensor(expected, device=device, dtype=torch.int64)
            _, indices = model(x)
            self.assertEqual(indices, expected)

        if dtype is torch.float16:
            N = 2050
            x = torch.zeros([N], dtype=dtype)
            x[-1] = 1
            check_indices(
                x.reshape(1, 1, -1), ([1],), [[[N - 1]]], torch.nn.AdaptiveMaxPool1d
            )
            check_indices(
                x.reshape(1, 1, 1, -1),
                ([1, 1],),
                [[[[N - 1]]]],
                torch.nn.AdaptiveMaxPool2d,
            )

        if dtype is torch.float32:
            N = 16777218
            x = torch.zeros([N], dtype=dtype)
            x[-1] = 1
            check_indices(
                x.reshape(1, 1, -1), ([1],), [[[N - 1]]], torch.nn.AdaptiveMaxPool1d
            )
            check_indices(
                x.reshape(1, 1, 1, -1),
                ([1, 1],),
                [[[[N - 1]]]],
                torch.nn.AdaptiveMaxPool2d,
            )
            check_indices(
                x.reshape(1, 1, 2, 1, N // 2),
                ([1, 1, 1],),
                [[[[[N - 1]]]]],
                torch.nn.AdaptiveMaxPool3d,
            )

    @parametrize_test("dtype", [torch.float, torch.double])
    def test_max_pool1d(self, dtype):
        device = "cpu"

        # FIXME For now compare against max_pool1d with indices
        def check(x, *args, **kwargs):
            model = torch.nn.MaxPool1d(*args, **kwargs)
            ref_model = torch.nn.MaxPool1d(*args, **kwargs, return_indices=True)
            self.assertEqual(model(x), ref_model(x)[0])

        sizes = [random.sample(range(8, 128), 3) for _ in range(3)]
        kernel_sizes = random.sample(range(1, 5), 3)
        strides = random.sample(range(1, 5), 3)
        dilations = random.sample(range(1, 5), 3)
        ceil_modes = [True, False]

        for size, kernel_size, stride, dilation, ceil_mode in itertools.product(
            sizes, kernel_sizes, strides, dilations, ceil_modes
        ):
            padding = random.sample(range(math.floor(kernel_size / 2) + 1), 1)
            check(
                torch.randn(size, device=device, dtype=dtype),
                kernel_size,
                stride,
                padding,
                dilation,
                ceil_mode=ceil_mode,
            )

        # Non-contiguous test
        tensor = torch.randn(5, 151, 33, device=device, dtype=dtype)[::2, ::3, ::2]
        check(tensor, 3, 2, 1, 2, ceil_mode=True)
        check(tensor.transpose(1, 2), 3, 2, 1, 2, ceil_mode=True)

    @parametrize_test("dtype", [torch.int32, torch.int64])
    def test_max_pool2d_corner_cases(self, dtype):
        device = "cpu"

        def check(x, args, expected, memory_format):
            model = torch.nn.MaxPool2d(*args)
            if isinstance(x, list):
                x = torch.tensor(x, device=device, dtype=dtype).to(
                    memory_format=memory_format
                )
                expected = torch.tensor(expected, device=device, dtype=dtype).to(
                    memory_format=memory_format
                )
            self.assertEqual(model(x), expected)

        # Pooling args: (kernel_size, stride, padding, dilation, return_indices, ceil_mode)
        check(
            [[[[-1, -2], [-3, -4]]]],
            (2, 2, 1, 2, False, True),
            [[[[-4, -4], [-4, -4]]]],
            torch.contiguous_format,
        )
        check(
            [[[[-1, -2], [-3, -4]]]],
            (2, 2, 1, 2, False, True),
            [[[[-4, -4], [-4, -4]]]],
            torch.channels_last,
        )

    @parametrize_test("dtype", [torch.half, torch.bfloat16])
    def test_max_pool_bfloat16_half(self, dtype):
        device = "cpu"

        def helper(shape, kernel_size, stride, memory_format, dtype):
            input = torch.randn(shape, dtype=dtype, device=device)
            input = input.to(memory_format=memory_format).requires_grad_()
            if len(shape) == 4:
                pool = torch.nn.MaxPool2d(kernel_size, stride, return_indices=True).to(
                    device
                )
            else:
                pool = torch.nn.MaxPool3d(kernel_size, stride, return_indices=True).to(
                    device
                )

            input2 = input.detach().clone().float().requires_grad_(True)

            out, ind = pool(input)
            out.sum().backward()
            out2, ind2 = pool(input2)
            out2.sum().backward()

            self.assertTrue(out.is_contiguous(memory_format=memory_format))
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(input.grad.dtype, dtype)
            self.assertEqual(out, out2.to(dtype=dtype))
            self.assertEqual(ind, ind2)
            self.assertEqual(input.grad, input2.grad.to(dtype=dtype))

        helper((4, 30, 8, 8), 7, 1, torch.contiguous_format, dtype)
        helper((4, 65, 8, 8), 7, 1, torch.channels_last, dtype)
        helper((1, 19, 20, 10), 8, 2, torch.contiguous_format, dtype)
        helper((1, 19, 20, 10), 8, 2, torch.channels_last, dtype)
        helper((4, 30, 8, 8), 7, 1, torch.contiguous_format, dtype)
        helper((4, 65, 8, 8), 7, 1, torch.channels_last, dtype)
        helper((1, 19, 10, 10, 10), 8, 2, torch.contiguous_format, dtype)
        helper((1, 19, 10, 9, 14), 8, 2, torch.channels_last_3d, dtype)
        helper((4, 10, 3, 8, 8), 3, 1, torch.contiguous_format, dtype)
        helper((4, 10, 8, 8, 8), 7, 1, torch.channels_last_3d, dtype)

    @parametrize_test("dtype", [torch.half, torch.bfloat16])
    def test_avg_pool2d_reduced_floating(self, dtype):
        device = "cpu"

        def helper(n, c, h, w, kernel_size, stride, memory_format):
            input = torch.randn(n, c, h, w, dtype=torch.float32, device=device).to(
                dtype=dtype
            )
            input = input.to(memory_format=memory_format).requires_grad_()
            pool = torch.nn.AvgPool2d(kernel_size, stride).to(device)

            input2 = input.detach().clone().float().requires_grad_(True)

            out = pool(input)
            out.sum().backward()
            out2 = pool(input2)
            out2.sum().backward()

            self.assertTrue(out.is_contiguous(memory_format=memory_format))
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(input.grad.dtype, dtype)
            self.assertEqual(out, out2.to(dtype=dtype))
            self.assertEqual(input.grad, input2.grad.to(dtype=dtype))

        helper(4, 30, 8, 8, 7, 1, torch.contiguous_format)
        helper(4, 65, 8, 8, 7, 1, torch.channels_last)
        helper(1, 19, 20, 10, 8, 2, torch.contiguous_format)
        helper(1, 19, 20, 10, 8, 2, torch.channels_last)

    # https://github.com/pytorch/pytorch/issues/163409
    def test_MaxUnpool_invalid_output_size(self):
        input2d = torch.randn(1, 1, 1)
        input3d = torch.randn(1, 1, 1, 1, 1)
        unpool2d = torch.nn.MaxUnpool2d(())
        unpool3d = torch.nn.MaxUnpool3d(())

        with self.assertRaisesRegex(RuntimeError, "There should be exactly"):
            unpool2d(input2d, torch.zeros_like(input2d, dtype=torch.int64))

        with self.assertRaisesRegex(RuntimeError, "There should be exactly"):
            unpool3d(input3d, torch.zeros_like(input3d, dtype=torch.int64))

    @slowTest
    def test_adaptive_pool_odd_size(self):
        # See https://github.com/pytorch/pytorch/issues/81409
        Ih, Iw, Oh, Ow = 5873, 3693, 3527, 2219
        imgs = torch.randint(low=0, high=256, size=(11, Ih, Iw), dtype=torch.float)
        _imgs = F.adaptive_avg_pool2d(imgs, (Oh, Ow))
        _imgs = F.adaptive_max_pool2d(imgs, (Oh, Ow))

        Id, Ih, Iw, Od, Oh, Ow = 3, 5873, 3693, 3, 3527, 2219
        imgs = torch.randint(low=0, high=256, size=(3, Id, Ih, Iw), dtype=torch.float)
        F.adaptive_avg_pool3d(imgs, (Od, Oh, Ow))
        F.adaptive_max_pool3d(imgs, (Od, Oh, Ow))


class TestPoolingNNDevice(NNTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_adaptive_pooling_avg_nhwc(self, device):
        input = torch.randint(1, 10, (4, 8, 8, 8), dtype=torch.float32).to(device)
        input = input.contiguous(memory_format=torch.channels_last).requires_grad_()
        grad = torch.randint(1, 10, (4, 8, 7, 7), dtype=torch.float32).to(device)
        pool = torch.nn.AdaptiveAvgPool2d((7, 7)).to(device)

        ref_input = input.detach().clone().contiguous().requires_grad_(True)
        ref_grad = grad.detach().clone().contiguous()
        ref_pool = torch.nn.AdaptiveAvgPool2d((7, 7)).to(device)

        out = pool(input)
        out.backward(grad)
        ref_out = ref_pool(ref_input)
        ref_out.backward(ref_grad)

        self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(ref_out.is_contiguous())
        self.assertEqual(out, ref_out)
        self.assertEqual(input.grad, ref_input.grad)

    def test_adaptive_pooling_avg_nhwc_non_contiguous(self, device):
        input = torch.randint(1, 10, (4, 8, 8, 8), dtype=torch.float32).to(device)
        input = input.contiguous(memory_format=torch.channels_last)
        input = input[:, ::2, :, :].requires_grad_()
        grad = torch.randint(1, 10, (4, 8, 7, 7), dtype=torch.float32).to(device)
        grad = grad[:, ::2, :, :]
        pool = torch.nn.AdaptiveAvgPool2d((7, 7)).to(device)

        ref_input = input.detach().clone().contiguous().requires_grad_(True)
        ref_grad = grad.detach().clone().contiguous()
        ref_pool = torch.nn.AdaptiveAvgPool2d((7, 7)).to(device)

        out = pool(input)
        out.backward(grad)
        ref_out = ref_pool(ref_input)
        ref_out.backward(ref_grad)

        self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(ref_out.is_contiguous())
        self.assertEqual(out, ref_out)
        self.assertEqual(input.grad, ref_input.grad)

    @onlyAccelerator
    @largeTensorTest("12GB")
    def test_adaptive_pooling_avg_nhwc_launch_config_backward(self, device):
        input = torch.randint(
            1, 10, (1, 32, 2**17 + 1, 32), dtype=torch.float32, device=device
        )
        input = input.contiguous(memory_format=torch.channels_last).requires_grad_()
        grad = torch.randint(1, 10, (1, 32, 10, 32), dtype=torch.float32, device=device)

        pool = torch.nn.AdaptiveAvgPool2d((10, 32)).to(device)

        ref_input = input.detach().clone().contiguous().requires_grad_(True)
        ref_grad = grad.detach().clone().contiguous()
        ref_pool = torch.nn.AdaptiveAvgPool2d((10, 32)).to(device)

        out = pool(input)
        out.backward(grad)
        ref_out = ref_pool(ref_input)
        ref_out.backward(ref_grad)

        self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(ref_out.is_contiguous())
        self.assertEqual(out, ref_out)
        self.assertEqual(input.grad, ref_input.grad)

    @onlyAccelerator
    @largeTensorTest("12GB")
    def test_adaptive_pooling_avg_nhwc_launch_config_forward(self, device):
        input = torch.randint(
            1, 10, (1, 32, 16, 16), dtype=torch.float32, device=device
        )
        input = input.contiguous(memory_format=torch.channels_last).requires_grad_()
        pool = torch.nn.AdaptiveAvgPool2d((2**17 + 1, 32)).to(device)

        ref_input = input.detach().clone().contiguous().requires_grad_(True)
        ref_pool = torch.nn.AdaptiveAvgPool2d((2**17 + 1, 32)).to(device)

        out = pool(input)
        ref_out = ref_pool(ref_input)

        self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(ref_out.is_contiguous())
        self.assertEqual(out, ref_out)

    @onlyAccelerator
    def test_adaptive_avg_pooling_overflow(self, device):
        input = torch.randint(
            -256, 256, (20, 32, 256, 256), dtype=torch.half, device=device
        )
        avg_pool = torch.nn.AdaptiveAvgPool2d((2, 2))
        out = avg_pool(input)
        self.assertFalse(torch.isinf(out).any())
        self.assertFalse(torch.isnan(out).any())

    @onlyAccelerator
    def test_adaptive_avg_pooling_nhwc_overflow(self, device):
        input = torch.randint(
            -256, 256, (20, 32, 256, 256), dtype=torch.half, device=device
        )
        input = input.contiguous(memory_format=torch.channels_last)
        avg_pool = torch.nn.AdaptiveAvgPool2d((2, 2))
        out = avg_pool(input)
        self.assertFalse(torch.isinf(out).any())
        self.assertFalse(torch.isnan(out).any())

    @onlyAccelerator
    @largeTensorTest("10GB")
    @largeMPSBufferTest(2 * 32769 * 65536 * torch.half.itemsize)
    def test_adaptive_avg_pool2d_backward_large_index_offsets(self, device):
        height = 32769
        width = 65536
        channels = 2
        output_width = 1024
        input = torch.as_strided(
            torch.empty((1,), dtype=torch.half, device=device),
            (1, channels, height, width),
            (0, 0, 0, 0),
        )
        self.assertGreater(input.numel(), torch.iinfo(torch.int32).max)
        grad_output = torch.ones(
            (1, channels, height, output_width), dtype=torch.half, device=device
        )

        grad_input = torch.ops.aten._adaptive_avg_pool2d_backward(grad_output, input)
        sample = grad_input[
            0,
            [0, 0, 1],
            [0, height - 1, height - 1],
            [0, 0, width - 1],
        ]
        expected = torch.full_like(sample, 1 / (width // output_width))
        self.assertEqual(sample, expected)

    @dtypes(torch.float, torch.double)
    def test_adaptive_pooling_zero_batch(self, dtype, device):
        inp = torch.ones(0, 10, dtype=dtype, device=device)
        mod = torch.nn.AdaptiveAvgPool1d(5).to(device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        inp = torch.ones(0, 10, 10, dtype=dtype, device=device)
        mod = torch.nn.AdaptiveAvgPool2d((5, 5)).to(device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        inp = torch.ones(0, 10, 10, 10, dtype=dtype, device=device)
        mod = torch.nn.AdaptiveAvgPool3d((5, 5, 5)).to(device)
        _test_module_empty_input(self, mod, inp, check_size=False)

    # The tests are used to verify the functions raises errors for backward propagation
    # when output_size = 0, in adaptive_{avg, max}_pool and its variants.
    # These tests are explicitly written because ErrorInputs does not support backward calls
    # Issue: https://github.com/pytorch/pytorch/issues/78868
    @expectedFailureMPS  # No double, float shape prop does not work
    @dtypes(torch.float32, torch.float64)
    @dtypesIfCUDA(torch.float32, torch.float64, torch.bfloat16, torch.float16)
    @dtypesIfXPU(torch.float32, torch.float64, torch.bfloat16, torch.float16)
    def test_adaptive_pooling_empty_output_size(self, dtype, device):
        error_msg = (
            "Expected grad_output to have non-zero size for non-batch dimensions"
        )

        make_arg = partial(make_tensor, device=device, dtype=dtype, requires_grad=True)
        input = make_arg((1, 64, 10, 9))
        output_size = 0

        fns = (
            nn.functional.adaptive_avg_pool2d,
            nn.functional.adaptive_avg_pool3d,
            nn.functional.adaptive_max_pool2d,
            nn.functional.adaptive_max_pool3d,
        )

        for fn in fns:
            with self.assertRaisesRegex(RuntimeError, error_msg):
                fn(input, output_size).sum().backward()

        fns2 = (
            nn.functional.adaptive_avg_pool1d,
            nn.functional.adaptive_max_pool1d,
        )
        input2 = make_arg((1, 64))

        for fn in fns2:
            with self.assertRaisesRegex(RuntimeError, error_msg):
                fn(input2, output_size).sum().backward()

    def test_adaptive_avg_pooling_backward_fails(self, device):
        grad_output = torch.randn(1, 2, 7, device=device)
        input = torch.randn(1, 2, 3, 3, device=device)
        with self.assertRaisesRegex(ValueError, "Expected dimensions"):
            torch.ops.aten._adaptive_avg_pool2d_backward(grad_output, input)

        grad_output = torch.randn(1, 3, 7, 7, device=device)
        input = torch.randn(1, 2, 3, 3, device=device)
        with self.assertRaisesRegex(ValueError, "must have the same size at dim"):
            torch.ops.aten._adaptive_avg_pool2d_backward(grad_output, input)

        # channels_last takes the channel count from input and strides
        # grad_output with it, so it runs off grad_output rather than grad_input
        grad_output = torch.randn(1, 2, 7, 7, device=device)
        grad_output = grad_output.to(memory_format=torch.channels_last)
        input = torch.randn(1, 3, 3, 3, device=device)
        input = input.to(memory_format=torch.channels_last)
        with self.assertRaisesRegex(ValueError, "must have the same size at dim"):
            torch.ops.aten._adaptive_avg_pool2d_backward(grad_output, input)

        grad_output = torch.randn(1, 2, 7, 7, device=device)
        input = torch.randn(1, 2, 3, 3, 3, device=device)
        with self.assertRaisesRegex(ValueError, "Expected dimensions"):
            torch.ops.aten._adaptive_avg_pool3d_backward(grad_output, input)

        grad_output = torch.randn(1, 3, 7, 7, 7, device=device)
        input = torch.randn(1, 2, 3, 3, 3, device=device)
        with self.assertRaisesRegex(ValueError, "must have the same size at dim"):
            torch.ops.aten._adaptive_avg_pool3d_backward(grad_output, input)

    def test_adaptive_max_pooling_backward_fails(self, device):
        grad_output = torch.randn(1, 2, 7, 7, device=device)
        input = torch.randn(1, 2, 7, 7, device=device)
        indices = torch.ones(1, 2, 3, 3, dtype=torch.long, device=device)
        with self.assertRaisesRegex(RuntimeError, "expected sizes"):
            torch.ops.aten.adaptive_max_pool2d_backward(grad_output, input, indices)

        grad_output = torch.randn(1, 2, 7, 7, 7, device=device)
        input = torch.randn(1, 2, 3, 3, 3, device=device)
        indices = torch.ones(1, 2, 3, 3, dtype=torch.long, device=device)
        with self.assertRaisesRegex(RuntimeError, "expected dimensions"):
            torch.ops.aten.adaptive_max_pool3d_backward(grad_output, input, indices)

    @expectedFailureMPS  # Op not implemented
    def test_FractionalMaxPool2d_zero_batch(self, device):
        mod = nn.FractionalMaxPool2d(3, output_ratio=(0.5, 0.5))
        inp = torch.ones(0, 16, 50, 32, device=device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        with self.assertRaisesRegex(RuntimeError, "Expected input"):
            inp = torch.randn(1, 0, 50, 32, device=device)
            mod(inp)

    @expectedFailureMPS  # Op not implemented
    def test_FractionalMaxPool3d_zero_batch(self, device):
        mod = nn.FractionalMaxPool3d(3, output_ratio=(0.5, 0.5, 0.5)).to(device)
        inp = torch.ones(0, 16, 50, 32, 32, device=device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        with self.assertRaisesRegex(RuntimeError, "Expected input"):
            inp = torch.randn(1, 0, 50, 32, 32, device=device)
            mod(inp)

    @expectedFailureMPS  # Op not implemented
    def test_FractionalMaxPool2d_zero_out_size(self, device):
        mod = nn.FractionalMaxPool2d([2, 2], output_size=[0, 1])
        inp = torch.rand([16, 50, 32, 32], device=device)
        out = mod(inp)
        self.assertEqual(out, torch.empty((16, 50, 0, 1), device=device))

    @expectedFailureMPS  # Op not implemented
    def test_FractionalMaxPool3d_zero_out_size(self, device):
        mod = nn.FractionalMaxPool3d([3, 2, 2], output_size=[0, 1, 1])
        inp = torch.rand([16, 50, 32, 32], device=device)
        out = mod(inp)
        self.assertEqual(out, torch.empty((16, 0, 1, 1), device=device))

    @expectedFailureMPS  # Op not implemented
    def test_FractionalMaxPool2d_zero_samples(self, device):
        samples = torch.rand([0, 16, 2], device=device)
        mod = nn.FractionalMaxPool2d(
            [2, 2], output_size=[1, 1], _random_samples=samples
        )
        inp = torch.randn([0, 16, 32, 32], device=device)
        out = mod(inp)
        self.assertEqual(out, torch.empty((0, 16, 1, 1), device=device))

        inp1 = torch.randn([1, 16, 32, 32], device=device)
        with self.assertRaisesRegex(RuntimeError, "Expect _random_samples"):
            mod(inp1)

    @expectedFailureMPS  # Op not implemented
    def test_FractionalMaxPool3d_zero_samples(self, device):
        samples = torch.rand([0, 16, 3], device=device)
        mod = nn.FractionalMaxPool3d(
            [3, 2, 2], output_size=[1, 1, 1], _random_samples=samples
        )
        inp = torch.randn([0, 16, 50, 32, 32], device=device)
        out = mod(inp)
        self.assertEqual(out, torch.empty((0, 16, 1, 1, 1), device=device))

        inp1 = torch.randn([1, 16, 50, 32, 32], device=device)
        with self.assertRaisesRegex(RuntimeError, "Expect _random_samples"):
            mod(inp1)

    def test_FractionalMaxPool3d_errors(self, device):
        samples = torch.rand([0, 16, 3], device=device)
        with self.assertRaisesRegex(ValueError, "kernel_size must be greater than 0"):
            nn.FractionalMaxPool3d(0, output_size=[1, 1, 1], _random_samples=samples)
        with self.assertRaisesRegex(ValueError, "kernel_size must be greater than 0"):
            nn.FractionalMaxPool3d(
                [0, 0, 0], output_size=[1, 1, 1], _random_samples=samples
            )
        samples = torch.randn(1, 3, 10, 10, 10)
        with self.assertRaisesRegex(RuntimeError, "too large relative to"):
            nn.FractionalMaxPool3d(
                kernel_size=9223372036854775803,
                output_size=[1, 1, 1],
            )(samples)
        with self.assertRaisesRegex(ValueError, "kernel_size must be greater than 0"):
            nn.FractionalMaxPool3d(
                kernel_size=-1,
                output_size=[1, 1, 1],
            )(samples)

    @skipMPSIf(True, "pooling int overflow check is CPU/CUDA/XPU only")
    def test_MaxPool3d_errors(self, device):
        samples = torch.randn(1, 3, 10, 10, 10, device=device)
        with self.assertRaisesRegex(
            RuntimeError,
            "value cannot be converted to type int without overflow",
        ):
            nn.MaxPool3d(
                kernel_size=9223372036854775803,
            )(samples)
        with self.assertRaisesRegex(
            RuntimeError,
            "value cannot be converted to type int without overflow",
        ):
            nn.MaxPool3d(
                kernel_size=2,
                dilation=(1, 1, 9223372036854775803),
            )(samples)
        with self.assertRaisesRegex(
            RuntimeError, "kernel size should be greater than zero"
        ):
            nn.MaxPool3d(
                kernel_size=-1,
            )(samples)

    @skipMPSIf(True, "pooling int overflow check is CPU/CUDA/XPU only")
    def test_MaxPool2d_dilation_overflow(self, device):
        samples = torch.randn(1, 3, 10, 10, device=device)
        with self.assertRaisesRegex(
            RuntimeError,
            "value cannot be converted to type int without overflow",
        ):
            nn.MaxPool2d(
                kernel_size=2,
                dilation=(1, 9223372036854775803),
            )(samples)

    @skipMPSIf(True, "pooling int overflow check is CPU/CUDA/XPU only")
    def test_AvgPool3d_stride_overflow(self, device):
        samples = torch.randn(1, 3, 10, 10, 10, device=device)
        with self.assertRaisesRegex(
            RuntimeError,
            "value cannot be converted to type int without overflow",
        ):
            nn.AvgPool3d(
                kernel_size=2,
                stride=(1, 1, 9223372036854775803),
            )(samples)

    @skipMPSIf(True, "pooling int overflow check is CPU/CUDA/XPU only")
    def test_pooling_backward_overflow(self, device):
        input2d = torch.randn(1, 1, 4, 4, device=device)
        grad2d = torch.randn(1, 1, 2, 2, device=device)
        indices2d = torch.zeros(1, 1, 2, 2, dtype=torch.long, device=device)
        with self.assertRaisesRegex(
            RuntimeError,
            "value cannot be converted to type int without overflow",
        ):
            torch.ops.aten.avg_pool2d_backward(
                grad2d,
                input2d,
                [2**63 - 1, 2],
                [1, 1],
                [0, 0],
                False,
                True,
                None,
            )
        with self.assertRaisesRegex(
            RuntimeError,
            "value cannot be converted to type int without overflow",
        ):
            torch.ops.aten.max_pool2d_with_indices_backward(
                grad2d,
                input2d,
                [2, 2],
                [2, 2],
                [0, 0],
                [1, 2**63 - 1],
                False,
                indices2d,
            )

        input3d = torch.randn(1, 1, 4, 4, 4, device=device)
        grad3d = torch.randn(1, 1, 2, 2, 2, device=device)
        indices3d = torch.zeros(1, 1, 2, 2, 2, dtype=torch.long, device=device)
        with self.assertRaisesRegex(
            RuntimeError,
            "value cannot be converted to type int without overflow",
        ):
            torch.ops.aten.avg_pool3d_backward(
                grad3d,
                input3d,
                [2, 2, 2],
                [1, 1, 2**63 - 1],
                [0, 0, 0],
                False,
                True,
                None,
            )
        with self.assertRaisesRegex(
            RuntimeError,
            "value cannot be converted to type int without overflow",
        ):
            torch.ops.aten.max_pool3d_with_indices_backward(
                grad3d,
                input3d,
                [2, 2, 2],
                [2, 2, 2],
                [0, 0, 0],
                [1, 1, 2**63 - 1],
                False,
                indices3d,
            )

    def test_MaxPool_zero_batch_dim(self, device):
        inp = torch.randn(0, 16, 50, device=device)
        mod = torch.nn.MaxPool1d(3, stride=2).to(device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        # 1D is supposed to be okay with 0 numel() inputs so dont test
        # error raising for that case.

        inp = torch.randn(0, 16, 50, 32, device=device)
        mod = torch.nn.MaxPool2d(3, stride=2).to(device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        with self.assertRaisesRegex(RuntimeError, "Expected"):
            inp = torch.randn(1, 0, 50, 32, device=device)
            mod(inp)

        inp = torch.ones(0, 16, 50, 44, 31, device=device)
        mod = torch.nn.MaxPool3d(3, stride=2).to(device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        with self.assertRaisesRegex(RuntimeError, "Expected"):
            inp = torch.ones(1, 0, 50, 44, 31, device=device)
            mod(inp)

    def test_MaxUnpool_zero_batch_dim(self, device):
        pool = torch.nn.MaxPool1d(2, stride=2, return_indices=True).to(device)
        unpool = torch.nn.MaxUnpool1d(2, stride=2).to(device)
        inp = torch.randn(0, 10, 10, requires_grad=True, device=device)
        output, indices = pool(inp)
        output.requires_grad_(True)
        unpool_out = unpool(output, indices)
        unpool_out.sum().backward()

        self.assertEqual(inp.grad, torch.zeros_like(inp))
        self.assertEqual(unpool_out, torch.zeros_like(unpool_out))

        pool = torch.nn.MaxPool2d(2, stride=2, return_indices=True).to(device)
        unpool = torch.nn.MaxUnpool2d(2, stride=2).to(device)
        inp = torch.randn(0, 10, 10, 10, requires_grad=True, device=device)
        output, indices = pool(inp)
        unpool_out = unpool(output, indices)
        unpool_out.sum().backward()

        self.assertEqual(inp.grad, torch.zeros_like(inp))
        self.assertEqual(unpool_out, torch.zeros_like(unpool_out))

        pool = torch.nn.MaxPool3d(2, stride=2, return_indices=True).to(device)
        unpool = torch.nn.MaxUnpool3d(2, stride=2).to(device)
        inp = torch.randn(0, 10, 10, 10, 10, requires_grad=True, device=device)
        output, indices = pool(inp)
        output.requires_grad_(True)
        unpool_out = unpool(output, indices)
        unpool_out.sum().backward()

        self.assertEqual(inp.grad, torch.zeros_like(inp))
        self.assertEqual(unpool_out, torch.zeros_like(unpool_out))

    @slowTest
    @parametrize_test(
        "module_name,module_size,output_size,test_index,should_error",
        [
            # Some tests are failing in trunk https://github.com/pytorch/pytorch/issues/103854
            subtest(
                ("MaxUnpool2d", (2, 2), (1, 3, 4, 5), -1, True),
                name="case1",
            ),
            subtest(
                ("MaxUnpool2d", (2, 2), (1, 3, 4, 5), 2 * 2 * 4 * 5, True),
                name="case2",
            ),
            subtest(
                ("MaxUnpool2d", (2, 2), (1, 3, 4, 5), (2 * 2 * 4 * 5) - 1, False),
                name="case3",
            ),
            subtest(
                ("MaxUnpool2d", (2, 3), (2, 1, 4, 2), 2 * 3 * 4 * 2, True),
                name="case4",
            ),
            subtest(
                ("MaxUnpool2d", (2, 3), (2, 1, 4, 2), (2 * 3 * 4 * 2) - 1, False),
                name="case5",
            ),
            subtest(
                ("MaxUnpool3d", (2, 2, 2), (1, 3, 4, 5), -1, True),
                name="case6",
            ),
            subtest(
                ("MaxUnpool3d", (2, 2, 2), (1, 3, 4, 5), 2 * 2 * 2 * 3 * 4 * 5, True),
                name="case7",
            ),
            subtest(
                (
                    "MaxUnpool3d",
                    (2, 2, 2),
                    (1, 3, 4, 5),
                    (2 * 2 * 2 * 3 * 4 * 5) - 1,
                    False,
                ),
                name="case8",
            ),
            subtest(
                ("MaxUnpool3d", (2, 2, 2), (2, 3, 4, 1), 2 * 2 * 2 * 3 * 4 * 1, True),
                name="case9",
            ),
            subtest(
                (
                    "MaxUnpool3d",
                    (2, 2, 2),
                    (2, 3, 4, 1),
                    (2 * 2 * 2 * 3 * 4 * 1) - 1,
                    False,
                ),
                name="case10",
            ),
            # 2**32 + 3 must not be narrowed to the in-range index 3
            subtest(
                ("MaxUnpool2d", (2, 2), (1, 3, 4, 5), 2**32 + 3, True),
                name="case11",
                # https://github.com/pytorch/pytorch/issues/197409. slowTest
                # again, as expectedFailure would otherwise swallow its skip.
                decorators=[expectedFailureCUDA, slowTest],
            ),
            subtest(
                ("MaxUnpool3d", (2, 2, 2), (1, 3, 4, 5), 2**32 + 3, True),
                name="case12",
            ),
        ],
    )
    def test_MaxUnpool_index_errors(
        self, device, module_name, module_size, output_size, test_index, should_error
    ):
        # NOTE: CUDA/XPU tests need to be run in a subprocess because they cause device asserts
        device_type = torch.device(device).type
        if device_type in ("cuda", "xpu"):
            error_msgs = {
                "MaxUnpool2d": r"Assertion `maxind >= 0 && maxind < outputImageSize` failed",
                "MaxUnpool3d": r"Assertion `index >= 0 && index < outputImageSize` failed",
            }

            script = f"""
import torch
unpool = torch.nn.{module_name}({module_size}).to('{device}')
output = torch.rand({output_size}, dtype=torch.float32, device='{device}')
indices = torch.zeros({output_size}, dtype=torch.int64, device='{device}')
indices.flatten()[0] = {test_index}
unpool(output, indices)
torch.{device_type}.synchronize()
"""
            p = subprocess.run(
                [sys.executable, "-c", script],
                cwd=os.path.dirname(os.path.realpath(__file__)),
                capture_output=True,
                text=True,
            )

            output = p.stdout + "\n" + p.stderr

            error_msg = error_msgs[module_name]

            if should_error:
                self.assertTrue(
                    error_msg in output or has_device_side_assert(output),
                    lambda msg: f"{msg}\nExpected device assert error, got: {output[-500:]}",
                )
            else:
                self.assertNotIn("Error", output, "Should not have produced an error")
        else:
            module_class = getattr(torch.nn, module_name)
            unpool = module_class(module_size).to(device)
            output = torch.rand(output_size, dtype=torch.float32, device=device)
            indices = torch.zeros(output_size, dtype=torch.int64, device=device)
            indices.flatten()[0] = test_index

            if should_error:
                with self.assertRaisesRegex(
                    RuntimeError, r"Found an invalid max index:"
                ):
                    unpool(output, indices)
                    if device_type == "mps":
                        torch.accelerator.synchronize()
            else:
                unpool(output, indices)

    @expectedFailureMPS
    def test_AdaptiveMaxPool_zero_batch_dim(self, device):
        inp = torch.randn(0, 16, 50, device=device)
        mod = torch.nn.AdaptiveMaxPool1d(3).to(device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        with self.assertRaisesRegex(RuntimeError, "Expected"):
            inp = torch.randn(1, 0, 50, device=device)
            mod(inp)

        inp = torch.randn(0, 16, 50, 32, device=device)
        mod = torch.nn.AdaptiveMaxPool2d(3).to(device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        with self.assertRaisesRegex(RuntimeError, "Expected"):
            inp = torch.randn(1, 0, 50, 32, device=device)
            mod(inp)

        inp = torch.ones(0, 16, 50, 44, 31, device=device)
        mod = torch.nn.AdaptiveMaxPool3d(3).to(device)
        _test_module_empty_input(self, mod, inp, check_size=False)

        with self.assertRaisesRegex(RuntimeError, "Expected"):
            inp = torch.ones(1, 0, 50, 44, 31, device=device)
            mod(inp)

    def test_lp_pool_norm_type_zero(self, device):
        err = "norm_type must be a non-zero value"
        x1 = torch.randn(1, 4, 8, device=device)
        x2 = torch.randn(1, 4, 8, 8, device=device)
        x3 = torch.randn(1, 4, 8, 8, 8, device=device)
        with self.assertRaisesRegex(ValueError, err):
            F.lp_pool1d(x1, norm_type=0, kernel_size=3)
        with self.assertRaisesRegex(ValueError, err):
            F.lp_pool2d(x2, norm_type=0, kernel_size=3)
        with self.assertRaisesRegex(ValueError, err):
            F.lp_pool3d(x3, norm_type=0, kernel_size=3)
        with self.assertRaisesRegex(ValueError, err):
            torch.nn.LPPool1d(norm_type=0, kernel_size=3)
        with self.assertRaisesRegex(ValueError, err):
            torch.nn.LPPool2d(norm_type=0, kernel_size=3)
        with self.assertRaisesRegex(ValueError, err):
            torch.nn.LPPool3d(norm_type=0, kernel_size=3)

    def test_AvgPool2d_empty(self, device):
        avgpool = torch.nn.AvgPool2d(3, stride=2).to(device)
        inp = torch.randn(0, 16, 20, 32, device=device)
        _test_module_empty_input(self, avgpool, inp, check_size=False)

        clast_inp = torch.randn(0, 16, 20, 32, device=device).contiguous(
            memory_format=torch.channels_last
        )
        _test_module_empty_input(self, avgpool, clast_inp, check_size=False)

        # test with empty non-batch input
        with self.assertRaisesRegex(RuntimeError, "3D or 4D"):
            inp = torch.randn(16, 0, 20, 32, device=device)
            avgpool(inp)

    @parametrize_test("kernel", ["max", "avg"])
    @parametrize_test("pooling_dims", [1, 2, 3])
    @decorateIf(
        unittest.skip("Skipping to avoid abort"),
        lambda p: p["kernel"] == "max" and p["pooling_dims"] == 1,
    )
    def test_pooling_shape(self, device, kernel, pooling_dims):
        """Test the output shape calculation for pooling functions"""

        if kernel == "max" and pooling_dims == 1:
            # This case causes the process to abort, so need to skip it for now
            self.skipTest("Skipping to avoid abort")

        # Checks output shape against expected for 1D, 2D and 3D
        def check(expected_out_shape, sizes, *args, **kwargs):
            if hasattr(torch.nn.functional, f"{kernel}_pool{pooling_dims}d"):
                op = getattr(torch.nn.functional, f"{kernel}_pool{pooling_dims}d")
                t = torch.randn(sizes[: pooling_dims + 2], device=device)
                self.assertEqual(
                    op(t, *args, **kwargs).shape, expected_out_shape[: pooling_dims + 2]
                )

        check(
            (1, 1, 3, 3, 4),
            (1, 1, 5, 6, 7),
            kernel_size=1,
            stride=2,
            padding=0,
            ceil_mode=True,
        )
        check(
            (1, 1, 2, 3, 3),
            (1, 1, 3, 4, 5),
            kernel_size=2,
            stride=2,
            padding=1,
            ceil_mode=False,
        )
        check(
            (1, 1, 2, 3, 3),
            (1, 1, 3, 4, 5),
            kernel_size=2,
            stride=2,
            padding=1,
            ceil_mode=True,
        )

        # Test case from issue https://github.com/pytorch/pytorch/issues/45357
        x = torch.randn(1, 1, 6, 7, device=device)
        y = torch.nn.functional.max_pool2d(
            x, 1, stride=(2, 2), padding=0, ceil_mode=True
        )
        self.assertEqual(y.size(), (1, 1, 3, 4))

    def test_adaptive_avg_pool2d_output_size_one(self, device):
        def helper(size, memory_format):
            x = torch.randint(
                1, 10, size, dtype=torch.float, device=device, requires_grad=True
            )
            if memory_format == "non_contiguous":
                x = x[::2, ::2, ::2, ::2]
            else:
                x = x.to(memory_format=memory_format)

            net = torch.nn.AdaptiveAvgPool2d((1, 1))
            out = net(x)
            ref_out = x.contiguous().mean((-1, -2)).view((x.size(0), x.size(1), 1, 1))

            out.sum().backward()  # make sure it doesn't crash

            self.assertEqual(out, ref_out)
            if memory_format == torch.channels_last:
                self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
                c = out.size(1)
                self.assertEqual(out.stride(), [c, 1, c, c])
            else:
                self.assertTrue(out.is_contiguous())
                c = out.size(1)
                self.assertEqual(out.stride(), [c, 1, 1, 1])

        for mf in (torch.contiguous_format, torch.channels_last, "non_contiguous"):
            helper((2, 3, 6, 6), mf)

    def test_adaptive_avg_pool2d_size_one_channel_stride(self, device):
        # (B, 1, H, W) is contiguous whatever the stride of the size-1 dim.
        x = torch.randn(1, 3, 5, 6, device=device).transpose(0, 1)
        self.assertTrue(x.is_contiguous())
        expected = F.adaptive_avg_pool2d(
            x.clone(memory_format=torch.contiguous_format), (2, 3)
        )
        self.assertEqual(F.adaptive_avg_pool2d(x, (2, 3)), expected)

    def test_adaptive_avg_pool3d_output_size_one(self, device):
        x = torch.randn(
            (2, 3, 6, 6, 6), dtype=torch.float, device=device, requires_grad=True
        )

        net = torch.nn.AdaptiveAvgPool3d(1)
        out = net(x)
        ref_out = x.contiguous().mean((-1, -2, -3)).view(out.shape)

        out.sum().backward()  # make sure it doesn't crash

        self.assertEqual(out, ref_out)
        self.assertTrue(out.is_contiguous())
        c = out.size(1)
        self.assertEqual(out.stride(), [c, 1, 1, 1, 1])

    @expectedFailureMeta  # Runtime Error not raised for meta
    @dtypes(torch.uint8, torch.int8, torch.short, torch.int, torch.long)
    def test_adaptive_pooling_no_suppot_input(self, device, dtype):
        for numel in (2, 3):
            for pool_type in ("Max", "Avg"):
                cls_name = f"Adaptive{pool_type}Pool{numel}d"
                module_cls = getattr(nn, cls_name)
                output_size = (2,) * numel
                module = module_cls(output_size)
                input = torch.randn((4,) * (numel + 1), device=device).to(dtype)
                # MPS supports int adaptive max pool2d
                if device.startswith("mps") and numel == 2 and pool_type == "Max":
                    cm = contextlib.nullcontext()
                else:
                    cm = self.assertRaisesRegex(
                        RuntimeError, r"not( currently)? implemented"
                    )
                with cm:
                    module(input)

    @gcIfJetson
    @dtypes(torch.bfloat16, torch.float, torch.double)
    @dtypesIfCUDA(torch.half, torch.bfloat16, torch.float, torch.double)
    @dtypesIfXPU(torch.half, torch.bfloat16, torch.float, torch.double)
    def test_avg_pool2d_nhwc(self, device, dtype):
        def helper(
            n,
            c,
            h,
            w,
            kernel_size,
            stride=None,
            count_include_pad=True,
            divisor_override=None,
            padding=0,
        ):
            if stride is None:
                stride = kernel_size
            input = torch.randn(n, c, h, w, dtype=dtype, device=device)
            input = input.contiguous(memory_format=torch.channels_last).requires_grad_()
            grad = torch.randn(
                n,
                c,
                (h + 2 * padding - kernel_size) // stride + 1,
                (w + 2 * padding - kernel_size) // stride + 1,
                dtype=dtype,
                device=device,
            )
            pool = torch.nn.AvgPool2d(
                kernel_size,
                stride=stride,
                padding=padding,
                count_include_pad=count_include_pad,
                divisor_override=divisor_override,
            ).to(device)

            ref_input = input.detach().clone().contiguous().requires_grad_(True)
            ref_grad = grad.detach().clone().contiguous()
            ref_pool = torch.nn.AvgPool2d(
                kernel_size,
                stride=stride,
                padding=padding,
                count_include_pad=count_include_pad,
                divisor_override=divisor_override,
            ).to(device)

            out = pool(input)
            out.backward(grad)
            ref_out = ref_pool(ref_input)
            ref_out.backward(ref_grad)

            self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
            self.assertTrue(ref_out.is_contiguous())
            self.assertEqual(out, ref_out)
            self.assertEqual(input.grad, ref_input.grad)

        helper(4, 8, 8, 8, 3)
        helper(4, 8, 8, 8, 3, count_include_pad=False, padding=1)
        helper(4, 8, 8, 8, 5, count_include_pad=False, padding=2, stride=2)
        helper(4, 8, 8, 8, 3, padding=1)
        helper(4, 8, 8, 8, 3, divisor_override=42)
        helper(4, 8, 8, 8, 7)
        # ROCm 16GB MI25 hits OOM error. Clear caching allocator prior to running large subtest.
        if TEST_WITH_ROCM and "cuda" in device:
            torch.accelerator.memory.empty_cache()
        helper(200, 512, 28, 28, 2)
        helper(4, 8, 7, 7, 3, stride=1)
        helper(4, 8, 7, 7, 5, padding=2, stride=1)
        helper(10, 512, 31, 31, 3, stride=2)
        helper(1, 129, 8, 8, 3, stride=2)

    @dtypes(torch.float, torch.double)
    @dtypesIfCUDA(torch.half, torch.bfloat16, torch.float, torch.double)
    @parametrize_test(
        "channels_last",
        [
            subtest(False, name="contiguous"),
            subtest(True, name="channels_last"),
        ],
    )
    @parametrize_test(
        "shape,kernel,divisor_override",
        [
            subtest(((4, 8, 8, 8), (2, 2), None), name="divisible"),
            subtest(((4, 8, 9, 7), (2, 2), None), name="dropped_row_col"),
            subtest(((4, 8, 12, 12), (3, 3), None), name="k3_divisible"),
            subtest(((4, 8, 10, 10), (3, 3), None), name="k3_dropped"),
            subtest(((4, 8, 12, 12), (2, 2), 7), name="divisor_override"),
            subtest(((2, 16, 9, 10), (2, 3), None), name="asymmetric_kernel"),
            subtest(((1, 1, 6, 6), (2, 2), None), name="single_batch_channel"),
            subtest(((4, 8, 5, 5), (1, 1), None), name="unit_kernel"),
        ],
    )
    def test_avg_pool2d_backward_nonoverlapping(
        self, device, dtype, shape, kernel, divisor_override, channels_last
    ):
        # Non-overlapping windows (stride == kernel, no padding, no ceil_mode)
        # take a dedicated backward fast path on CUDA. Validate its gradient
        # against an independent reference: each output cell spreads over its
        # kh x kw window with a constant divisor, and rows/cols no window
        # covers stay zero.
        n, c, h, w = shape
        kh, kw = kernel
        input = torch.randn(shape, dtype=dtype, device=device)
        if channels_last:
            input = input.contiguous(memory_format=torch.channels_last)
        input = input.requires_grad_()
        ph = (h - kh) // kh + 1
        pw = (w - kw) // kw + 1
        grad = torch.randn(n, c, ph, pw, dtype=dtype, device=device)
        F.avg_pool2d(
            input, kernel, stride=kernel, divisor_override=divisor_override
        ).backward(grad)

        div = divisor_override if divisor_override is not None else kh * kw
        ref = grad.repeat_interleave(kh, dim=-2).repeat_interleave(kw, dim=-1) / div
        ref_full = input.new_zeros(shape)
        ref_full[..., : ph * kh, : pw * kw] = ref
        self.assertEqual(input.grad, ref_full)

    @gcIfJetson
    @dtypes(torch.float, torch.double)
    @dtypesIfCUDA(torch.half, torch.float, torch.double)
    @dtypesIfXPU(torch.half, torch.float, torch.double)
    def test_avg_pool3d_nhwc(self, device, dtype):
        def helper(
            n,
            c,
            d,
            h,
            w,
            kernel_size,
            stride=None,
            count_include_pad=True,
            divisor_override=None,
            padding=0,
        ):
            if stride is None:
                stride = kernel_size
            input = torch.randn(n, c, d, h, w, dtype=dtype, device=device)
            input = input.contiguous(
                memory_format=torch.channels_last_3d
            ).requires_grad_()
            # Calculate output size considering padding
            out_d = (d + 2 * padding - kernel_size) // stride + 1
            out_h = (h + 2 * padding - kernel_size) // stride + 1
            out_w = (w + 2 * padding - kernel_size) // stride + 1
            grad = torch.randn(
                n,
                c,
                out_d,
                out_h,
                out_w,
                dtype=dtype,
                device=device,
            )
            pool = torch.nn.AvgPool3d(
                kernel_size,
                stride=stride,
                padding=padding,
                count_include_pad=count_include_pad,
                divisor_override=divisor_override,
            ).to(device)

            ref_input = input.detach().clone().contiguous().requires_grad_(True)
            ref_grad = grad.detach().clone().contiguous()
            ref_pool = torch.nn.AvgPool3d(
                kernel_size,
                stride=stride,
                padding=padding,
                count_include_pad=count_include_pad,
                divisor_override=divisor_override,
            ).to(device)

            out = pool(input)
            out.backward(grad)
            ref_out = ref_pool(ref_input)
            ref_out.backward(ref_grad)

            self.assertEqual(out, ref_out)
            if dtype == torch.half:
                self.assertEqual(input.grad, ref_input.grad, atol=5e-4, rtol=1e-1)
            else:
                self.assertEqual(input.grad, ref_input.grad)

        helper(4, 8, 8, 8, 8, 3)
        helper(4, 8, 8, 8, 8, 3, count_include_pad=False, padding=1)
        helper(4, 8, 8, 8, 8, 3, count_include_pad=False, padding=1, stride=2)
        helper(4, 8, 8, 8, 8, 3, divisor_override=42)
        helper(4, 8, 8, 8, 8, 7)
        helper(4, 8, 7, 7, 7, 3, stride=1)
        helper(4, 8, 7, 7, 7, 3, padding=1, stride=1)
        helper(2, 16, 10, 10, 10, 3, stride=2)

    @dtypes(torch.half, torch.bfloat16, torch.float, torch.double)
    @parametrize_test("layout", ["contiguous", "unbatched", "channels_last"])
    @parametrize_test(
        "pool_args",
        [
            subtest((2, 2, 0, 1, False), name="single_window"),
            subtest((3, 1, 1, 1, False), name="overlapping"),
            subtest((2, 3, 0, 1, False), name="gaps"),
            subtest((2, 2, 0, 2, True), name="dilated_ceil"),
        ],
    )
    @parametrize_test("grad_value", [0, 1])
    def test_max_pool2d_backward_out_initializes(
        self, device, dtype, layout, pool_args, grad_value
    ):
        shape = (3, 5, 7) if layout == "unbatched" else (2, 3, 5, 7)
        memory_format = (
            torch.channels_last
            if layout == "channels_last"
            else torch.contiguous_format
        )
        input = torch.arange(math.prod(shape), device=device, dtype=dtype).reshape(
            shape
        )
        input = input.contiguous(memory_format=memory_format)
        kernel_size, stride, padding, dilation, ceil_mode = pool_args
        output, indices = F.max_pool2d(input, *pool_args, return_indices=True)
        grad_output = torch.full_like(output, grad_value)
        grad_input = torch.full_like(input, nan, memory_format=memory_format)

        ref_input = input.cpu().detach().requires_grad_()
        ref_output = F.max_pool2d(ref_input, *pool_args)
        ref_output.backward(torch.full_like(ref_output, grad_value))
        self.assertTrue((ref_input.grad == 0).any())

        actual = torch.ops.aten.max_pool2d_with_indices_backward.grad_input(
            grad_output,
            input,
            [kernel_size, kernel_size],
            [stride, stride],
            [padding, padding],
            [dilation, dilation],
            ceil_mode,
            indices,
            grad_input=grad_input,
        )
        self.assertEqual(actual.data_ptr(), grad_input.data_ptr())
        self.assertEqual(actual, ref_input.grad)

    @onlyAccelerator
    @gcIfJetson
    def test_max_pool2d(self, device):
        def helper(n, c, h, w, ks):
            x = torch.randn(
                n, c, h, w, device=device, dtype=torch.float, requires_grad=True
            )
            ref_x = x.detach().clone().cpu().requires_grad_()

            pool = torch.nn.MaxPool2d(kernel_size=ks)

            y = pool(x)
            ref_y = pool(ref_x)

            y.sum().backward()
            ref_y.sum().backward()

            self.assertEqual(y, ref_y)
            self.assertEqual(x.grad, ref_x.grad)

        helper(2, 8, 4, 4, ks=2)
        helper(1, 100000, 32, 32, ks=4)
        helper(1, 100000, 1, 4, ks=(1, 4))  # test for max_pool1d

    @dtypes(torch.half, torch.bfloat16, torch.float, torch.double)
    @dtypesIfCUDA(torch.half, torch.bfloat16, torch.float, torch.double)
    @dtypesIfXPU(torch.half, torch.bfloat16, torch.float, torch.double)
    @gcIfJetson
    def test_max_pool2d_nhwc(self, device, dtype):
        def helper(n, c, h, w, kernel_size, stride=None):
            if stride is None:
                stride = kernel_size
            input = torch.randn(n, c, h, w, dtype=dtype, device=device)
            input = input.contiguous(memory_format=torch.channels_last).requires_grad_()
            grad = torch.randn(
                n,
                c,
                (h - kernel_size) // stride + 1,
                (w - kernel_size) // stride + 1,
                dtype=dtype,
                device=device,
            )
            pool = torch.nn.MaxPool2d(kernel_size, stride, return_indices=True).to(
                device
            )

            ref_input = input.detach().clone().contiguous().requires_grad_(True)
            ref_grad = grad.detach().clone().contiguous()
            ref_pool = torch.nn.MaxPool2d(kernel_size, stride, return_indices=True).to(
                device
            )

            out, ind = pool(input)
            out.backward(grad)
            ref_out, ref_ind = ref_pool(ref_input)
            ref_out.backward(ref_grad)

            self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
            self.assertTrue(ref_out.is_contiguous())
            self.assertTrue(ind.is_contiguous(memory_format=torch.channels_last))
            self.assertTrue(ref_ind.is_contiguous())
            self.assertEqual(out, ref_out)
            self.assertEqual(ind, ref_ind)
            self.assertEqual(input.grad, ref_input.grad)

        helper(4, 8, 8, 8, 7)
        helper(200, 512, 28, 28, 2)
        helper(4, 8, 7, 7, 3, stride=1)
        helper(10, 512, 31, 31, 3, stride=2)
        helper(1, 129, 8, 8, 3, stride=2)

    @dtypes(torch.half, torch.float)
    def test_max_pool2d_nhwc_all_neg_inf_window(self, device, dtype):
        # An all -inf window must report its first in-window position, matching
        # contiguous and CPU, so that its gradient is routed into the window.
        def helper(channels, kernel_size, stride, padding, dilation=1):
            x = torch.zeros(2, channels, 7, 7, dtype=dtype)
            x[:, :, 2:5, 2:5] = -inf
            x[1, 1] = -inf
            grad = None
            results = []
            for dev, memory_format in (
                ("cpu", torch.contiguous_format),
                (device, torch.contiguous_format),
                (device, torch.channels_last),
            ):
                inp = x.to(dev, memory_format=memory_format, copy=True).requires_grad_()
                out, ind = F.max_pool2d(
                    inp, kernel_size, stride, padding, dilation, return_indices=True
                )
                for t in (inp, out, ind):
                    self.assertTrue(t.is_contiguous(memory_format=memory_format))
                if grad is None:
                    grad = torch.randint_like(out, -4, 5)
                out.backward(grad.to(dev))
                results.append((out, ind, inp.grad))
            for out, ind, inp_grad in results[1:]:
                self.assertEqual(out, results[0][0])
                self.assertEqual(ind, results[0][1])
                self.assertEqual(inp_grad, results[0][2])

        helper(3, 2, 2, 0)
        helper(3, 3, 2, 1)
        helper(3, 3, 1, 1)
        helper(3, 3, 2, 1, dilation=2)
        # Power-of-two C with kernel <= 3 reaches the ROCm prefetch path
        helper(4, 3, 1, 1)

    @largeTensorTest("5GB")
    def test_max_pool3d_64bit_indices(self, device):
        # Zero-stride input that needs 64-bit indexing, MPS reads it without materializing
        x = torch.zeros(1, dtype=torch.half, device=device).expand(1, 1, 32769, 65536)
        out, idx = F.max_pool3d(x, (1, 1, 3), (1, 32768, 65533), return_indices=True)
        self.assertEqual(out, torch.zeros_like(out))
        self.assertEqual(idx.flatten().tolist(), [0, 65533, 2**31, 2**31 + 65533])

    @expectedFailureMPS  # TODO: Fixme
    @dtypes(torch.half, torch.bfloat16, torch.float, torch.double)
    @dtypesIfCUDA(torch.half, torch.float, torch.double)
    @dtypesIfXPU(torch.half, torch.float, torch.double)
    @gcIfJetson
    def test_max_pool3d_ndhwc(self, device, dtype):
        def helper(n, c, h, w, d, kernel_size, stride=None):
            batch = n
            if not batch:
                batch = 1
            input = torch.randn(batch, c, d, h, w, dtype=dtype, device=device)
            input = input.contiguous(
                memory_format=torch.channels_last_3d
            ).requires_grad_()
            if not n:
                input = input.squeeze(0).detach().clone().requires_grad_()
            if isinstance(kernel_size, int):
                kernel_size = [kernel_size] * 3
            if stride is None:
                stride = kernel_size
            elif isinstance(stride, int):
                stride = [stride] * 3
            grad = torch.randn(
                batch,
                c,
                (d - kernel_size[0]) // stride[0] + 1,
                (h - kernel_size[1]) // stride[1] + 1,
                (w - kernel_size[2]) // stride[2] + 1,
                dtype=dtype,
                device=device,
            )
            grad = grad.contiguous(memory_format=torch.channels_last_3d)
            if not n:
                grad = grad.squeeze(0)
            pool = torch.nn.MaxPool3d(kernel_size, stride, return_indices=True).to(
                device
            )

            ref_input = input.detach().clone().contiguous().requires_grad_(True)
            ref_grad = grad.detach().clone().contiguous()
            ref_pool = torch.nn.MaxPool3d(kernel_size, stride, return_indices=True).to(
                device
            )
            out, ind = pool(input)
            out.backward(grad)
            ref_out, ref_ind = ref_pool(ref_input)
            ref_out.backward(ref_grad)

            if len(out.shape) == 4:
                self.assertTrue(
                    out.unsqueeze(0).is_contiguous(memory_format=torch.channels_last_3d)
                )
            else:
                self.assertTrue(out.is_contiguous(memory_format=torch.channels_last_3d))
            self.assertTrue(ref_out.is_contiguous())
            if len(ind.shape) == 4:
                self.assertTrue(
                    ind.unsqueeze(0).is_contiguous(memory_format=torch.channels_last_3d)
                )
            else:
                self.assertTrue(ind.is_contiguous(memory_format=torch.channels_last_3d))
            self.assertTrue(ref_ind.is_contiguous())
            self.assertEqual(out, ref_out)
            self.assertEqual(ind, ref_ind)
            if dtype == torch.half:
                self.assertEqual(input.grad, ref_input.grad, atol=0.05, rtol=0.01)
            else:
                self.assertEqual(input.grad, ref_input.grad)

        helper(4, 8, 8, 8, 8, 7)
        helper(4, 8, 8, 8, 8, (5, 6, 7))
        helper(1, 8, 8, 8, 8, (5, 6, 7))
        helper(0, 6, 12, 13, 14, (5, 6, 7))
        helper(4, 8, 7, 7, 7, 3, stride=1)
        helper(10, 128, 19, 19, 19, 3, stride=2)
        helper(10, 128, 19, 19, 19, (1, 2, 3), stride=2)
        helper(1, 128, 19, 19, 19, (1, 2, 3), stride=2)
        helper(0, 128, 19, 19, 19, (1, 2, 3), stride=2)
        helper(1, 79, 4, 4, 4, 3, stride=2)
        helper(0, 79, 4, 4, 4, 3, stride=2)

    @onlyAccelerator
    @gcIfJetson
    def test_max_pool2d_indices(self, device):
        def helper(n, c, h, w, ks):
            if n is None:
                x = torch.randn(
                    c, h, w, device=device, dtype=torch.float, requires_grad=True
                )
            else:
                x = torch.randn(
                    n, c, h, w, device=device, dtype=torch.float, requires_grad=True
                )

            ref_x = x.detach().clone().cpu().requires_grad_()

            pool = torch.nn.MaxPool2d(kernel_size=ks, return_indices=True)

            y, idx = pool(x)
            ref_y, ref_idx = pool(ref_x)

            y.sum().backward()
            ref_y.sum().backward()

            self.assertEqual(y, ref_y)
            self.assertEqual(
                idx, ref_idx
            )  # assertEqual implicitly compares shape for tensors
            self.assertEqual(x.grad, ref_x.grad)

        helper(2, 8, 4, 4, ks=2)
        helper(None, 3, 50, 50, ks=5)

    def test_max_pool2d_with_indices_backward_fails(self, device):
        grad_output = torch.randn(1, 2, 7, 7, device=device)
        input = torch.randn(1, 2, 7, 7, device=device)
        indices = torch.ones(1, 2, 3, 3, dtype=torch.long, device=device)
        kernel_size = [3, 3]
        stride = [1, 1]
        padding = [1, 1]
        dilation = [1, 1]
        ceil_mode = False
        with self.assertRaisesRegex(RuntimeError, "Expected a tensor of dimension"):
            torch.ops.aten.max_pool2d_with_indices_backward(
                grad_output,
                input,
                kernel_size,
                stride,
                padding,
                dilation,
                ceil_mode,
                indices,
            )

    @dtypes(torch.float, torch.double)
    @expectedFailureMPS  # test_adaptive_pooling_max_nhwc currently fails on MPS - ISSUE#
    def test_adaptive_pooling_max_nhwc(self, device, dtype):
        def helper(input_size, output_plane_size, contig):
            n_plane_dims = len(output_plane_size)
            mod = (
                torch.nn.AdaptiveMaxPool2d
                if n_plane_dims == 2
                else torch.nn.AdaptiveMaxPool3d
            )
            channels_last = (
                torch.channels_last if n_plane_dims == 2 else torch.channels_last_3d
            )
            output_size = input_size[:2] + output_plane_size
            input = torch.randint(1, 10, input_size, device=device, dtype=dtype)
            input = input.contiguous(memory_format=channels_last)
            grad = torch.randint(1, 10, output_size, device=device, dtype=dtype)
            grad = grad.contiguous(memory_format=channels_last)
            if not contig:
                input = input[:, ::2]
                grad = grad[:, ::2]
            input.requires_grad_(True)
            pool = mod(output_plane_size, return_indices=True).to(device)

            ref_input = input.detach().clone().contiguous().requires_grad_(True)
            ref_grad = grad.detach().clone().contiguous()
            ref_pool = mod(output_plane_size, return_indices=True).to(device)

            out, ind = pool(input)
            out.backward(grad)
            ref_out, ref_ind = ref_pool(ref_input)
            ref_out.backward(ref_grad)

            # channels_last_3d case does not return channels_last_3d outputs
            if n_plane_dims == 2:
                self.assertTrue(out.is_contiguous(memory_format=channels_last))
                self.assertTrue(ind.is_contiguous(memory_format=channels_last))
            self.assertTrue(ref_out.is_contiguous())
            self.assertTrue(ref_ind.is_contiguous())
            self.assertEqual(out, ref_out)
            self.assertEqual(ind, ref_ind)
            self.assertEqual(input.grad, ref_input.grad)

        for contig in [True, False]:
            helper((4, 8, 10, 10), (7, 7), contig)
            helper((4, 8, 9, 14), (5, 8), contig)
            helper((4, 8, 11, 11), (1, 1), contig)
            helper((2, 1, 3, 3), (1, 1), contig)
            helper((4, 8, 10, 10, 10), (7, 7, 7), contig)
            helper((4, 8, 11, 11, 11), (1, 1, 1), contig)
            helper((2, 1, 3, 3, 3), (1, 1, 1), contig)

    @dtypes(torch.float, torch.double)
    def test_pooling_max_nhwc(self, device, dtype):
        def helper(n, c, h, w, kernel_size, stride, padding, dilation, contig, device):
            output_height = math.floor(
                (h + 2 * padding[0] - dilation[0] * (kernel_size[0] - 1) - 1)
                / stride[0]
                + 1
            )
            output_width = math.floor(
                (w + 2 * padding[1] - dilation[1] * (kernel_size[1] - 1) - 1)
                / stride[1]
                + 1
            )

            input = torch.randint(1, 10, (n, c, h, w), device=device, dtype=dtype)
            input = input.contiguous(memory_format=torch.channels_last)
            grad = torch.randint(
                1, 10, (n, c, output_height, output_width), device=device, dtype=dtype
            )
            grad = grad.contiguous(memory_format=torch.channels_last)
            if not contig:
                input = input[:, ::2, :, :]
                grad = grad[:, ::2, :, :]
            input.requires_grad_(True)
            pool = torch.nn.MaxPool2d(
                kernel_size,
                stride,
                padding,
                dilation,
                return_indices=True,
                ceil_mode=False,
            )

            ref_input = input.detach().clone().contiguous().requires_grad_(True)
            ref_grad = grad.detach().clone().contiguous()
            ref_pool = torch.nn.MaxPool2d(
                kernel_size,
                stride,
                padding,
                dilation,
                return_indices=True,
                ceil_mode=False,
            ).to(device)

            out, ind = pool(input)
            out.backward(grad)
            ref_out, ref_ind = ref_pool(ref_input)
            ref_out.backward(ref_grad)

            self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
            self.assertTrue(ref_out.is_contiguous())
            self.assertTrue(ind.is_contiguous(memory_format=torch.channels_last))
            self.assertTrue(ref_ind.is_contiguous())
            self.assertEqual(out, ref_out)
            self.assertEqual(ind, ref_ind)
            self.assertEqual(input.grad, ref_input.grad)

        for contig in [True, False]:
            helper(4, 8, 10, 10, (2, 2), (1, 1), (1, 1), (2, 2), contig, device)
            helper(4, 8, 9, 14, (2, 2), (1, 1), (1, 1), (2, 2), contig, device)
            helper(4, 8, 11, 11, (4, 4), (2, 2), (2, 2), (2, 2), contig, device)

    @onlyAccelerator
    def test_pool3d_size_one_feature_dim(self, device):
        # Tests crazy strides for feature dim of size 1
        x = torch.randn(7, 1, 5, 3, 2, device=device)
        strange_strides = [30, 1234, 6, 2, 1]
        y = x.as_strided(x.size(), strange_strides)
        x = x.cpu().as_strided(x.size(), strange_strides)

        to_test = {
            "max_pool3d": lambda t: F.max_pool3d(t, (5, 1, 1), stride=(5, 1, 1)),
            "avg_pool3d": lambda t: F.avg_pool3d(t, (5, 1, 1), stride=(5, 1, 1)),
        }

        for test, fn in to_test.items():
            # Should not crash
            out_y = fn(y)
            out_x = fn(x)
            self.assertEqual(out_y, out_x.to(device), msg=test)

    # avg_pool3d windows and padding past INT32_MAX elements, checked on slices.
    # test_pool3d_large_size_int64 covers max_pool3d.
    @onlyAccelerator
    @largeMPSBufferTest(int(4.2 * 1024**3))
    @largeTensorTest("10GB")
    def test_avg_pool3d_64bit_indexing(self, device):
        N, C, D, H, W = 70, 32, 100, 100, 100
        pat = (
            torch.arange(D, device=device).view(D, 1, 1) * 7
            + torch.arange(H, device=device).view(1, H, 1) * 3
            + torch.arange(W, device=device)
        ).remainder(61)
        chan = torch.arange(C, device=device).view(C, 1, 1, 1)
        x = torch.empty(N, C, D, H, W, dtype=torch.half, device=device)
        for n in range(N):
            x[n] = pat + chan + n
        self.assertEqual(x[-1, -1], (pat + C - 1 + N - 1).half())

        pool = partial(F.avg_pool3d, kernel_size=2, padding=1, count_include_pad=False)
        x.requires_grad_(True)
        y = pool(x)
        y.sum().backward()
        for n in [0, N - 1]:
            ref_x = x[n : n + 1, -1:].detach().float().cpu().requires_grad_(True)
            ref_y = pool(ref_x)
            ref_y.sum().backward()
            self.assertEqual(y[n : n + 1, -1:].detach().float().cpu(), ref_y)
            self.assertEqual(x.grad[n : n + 1, -1:].float().cpu(), ref_x.grad)

        del x, y
        torch.accelerator.empty_cache()

    @onlyAccelerator
    @largeMPSBufferTest(int(4.2 * 1024**3))
    @largeTensorTest("6GB")
    @parametrize_test("batched", [True, False])
    def test_avg_pool2d_64bit_indexing(self, device, batched):
        N, H, W, K = 33, 8192, 8192, 8
        h_idx = torch.arange(H, device=device).view(H, 1)
        w_idx = torch.arange(W, device=device)
        x = torch.empty(N, H, W, dtype=torch.half, device=device)
        for n in range(N):
            x[n] = w_idx.remainder(13) + h_idx.remainder(7) * 16 + n
        self.assertEqual(x[-1, -1], (w_idx % 13 + (H - 1) % 7 * 16 + N - 1).half())
        if batched:
            x = x.unsqueeze(1)

        y = F.avg_pool2d(x, K)
        for n in [0, N - 1]:
            ref = F.avg_pool2d(x[n : n + 1, ..., -K:, :].float().cpu(), K)
            self.assertEqual(y[n : n + 1, ..., -1:, :].float().cpu(), ref)

        del x, y
        torch.accelerator.empty_cache()

    @onlyAccelerator
    @largeMPSBufferTest(int(5.6 * 1024**3))
    @largeTensorTest("7GB")
    @parametrize_test("pool_dims", [2, 3])
    def test_max_unpool_64bit_indexing(self, device, pool_dims):
        # Valid indices; test_MaxUnpool_index_errors covers out-of-range ones
        N = 33
        S, K = (1024, 8) if pool_dims == 2 else (64, 7)
        shape = (1, 1) + (S,) * pool_dims
        numel = S**pool_dims
        x = (torch.arange(numel, device=device).remainder(997) + 1).to(torch.half)
        # 379 is coprime with the plane size, so the indices are distinct
        idx = (torch.arange(numel, device=device) * 379).remainder((S * K) ** pool_dims)
        x = x.view(shape).expand(N, *shape[1:]).contiguous()
        idx = idx.view(shape).expand(N, *shape[1:]).contiguous()

        unpool = F.max_unpool2d if pool_dims == 2 else F.max_unpool3d
        y = unpool(x, idx, K).view(N, -1)
        for n in [0, N - 1]:
            self.assertEqual(y[n].count_nonzero().item(), numel)
            self.assertEqual(
                y[n, idx[n, 0].flatten()].float().cpu(), x[n, 0].flatten().float().cpu()
            )

        del x, y, idx
        torch.accelerator.empty_cache()

    @onlyAccelerator
    @largeMPSBufferTest(
        lambda self, device, deterministic: (8.1 if deterministic else 4.1) * 2**30
    )
    # CUDA and XPU also make grad_output contiguous
    @largeTensorTest(
        lambda self, device, deterministic: (
            10 if deterministic else 5 if torch.device(device).type == "mps" else 9
        )
        * 2**30
    )
    # Only MPS has a deterministic avg_pool3d backward
    @parametrize_test(
        "deterministic",
        [False, subtest(True, decorators=[expectedFailureCUDA, expectedFailureXPU])],
    )
    def test_avg_pool3d_backward_above_2_31_outputs(self, device, deterministic):
        # The only backward past 2**31 threads. The input and grad_output are
        # zero-stride, so MPS only materializes grad_input. The deterministic
        # kernel runs a thread per plane, in float.
        N, H, W = 1025, 1024, 2048
        dtype = torch.float if deterministic else torch.half
        x = torch.empty(1, 1, 1, 1, 1, dtype=dtype, device=device).expand(N, 1, 1, H, W)
        grad = torch.arange(N, device=device).view(N, 1, 1, 1, 1) % 7 * 16
        grad = (grad + torch.arange(W, device=device) % 13).to(dtype)
        grad = grad.expand(N, 1, 1, H, W)
        with DeterministicGuard(deterministic):
            grad_input = torch.ops.aten.avg_pool3d_backward(
                grad, x, [1, 1, 1], [1, 1, 1], [0, 0, 0], False, True, None
            )
        flat = grad_input.view(-1)
        self.assertGreater(flat.numel(), 2**31)
        for i in [0, 2**31 - 1, 2**31, flat.numel() - 1]:
            n, rem = divmod(i, H * W)
            expected = (n % 7) * 16 + rem % W % 13
            self.assertEqual(flat[i].item(), expected, msg=f"index {i}")

        del grad_input, flat
        torch.accelerator.empty_cache()

    @onlyAccelerator
    @largeTensorTest("18GB")
    @largeTensorTest("180GB", "cpu")
    def test_pool3d_large_size_int64(self, device):
        # See https://github.com/pytorch/pytorch/issues/52822
        x = torch.randn(
            70, 32, 100, 100, 100, dtype=torch.half, device=device, requires_grad=True
        )
        y = torch.nn.functional.max_pool3d(x, 5)
        g = torch.randn_like(y, dtype=torch.half)
        torch.accelerator.synchronize()
        y.backward(g)
        torch.accelerator.synchronize()

        ref_x = x.detach().cpu().float()  # max_pool3d_cpu is not implemented for half
        ref_x.requires_grad = True
        ref_g = g.cpu().float()
        ref_y = torch.nn.functional.max_pool3d(ref_x, 5)
        ref_y.backward(ref_g)

        self.assertEqual(y, ref_y, exact_dtype=False)
        self.assertEqual(x.grad, ref_x.grad, exact_dtype=False)

    @onlyAccelerator
    def test_AvgPool3d_backward_after_cat_dim1_device(self, device):
        # x has to have batch_size 1 to test contiguous checks
        x = torch.randn(1, 3, 4, 4, 4, device=device, requires_grad=True)
        y = F.avg_pool3d(x, kernel_size=3, padding=1, stride=2)

        grad = torch.randn(y.size(), device=device)
        # increase the stride in dimension 0. the tensor is still contiguous because size[0] is 1
        stride = list(grad.stride())
        stride[0] = stride[0] * 2
        grad.set_(grad.storage(), 0, grad.size(), stride)
        if not grad.is_contiguous():
            raise AssertionError("Expected grad to be contiguous")

        y.backward(grad)

    def _test_maxpool_indices(
        self, num_dim, adaptive=False, device="cpu", dtype=torch.float
    ):
        def expected_indices(dim, dtype):
            if dim == 1:
                return torch.tensor([1, 3], dtype=dtype).repeat(2, 2, 1)
            if dim == 2:
                return torch.tensor([[5, 7], [13, 15]], dtype=dtype).repeat(2, 2, 1, 1)

        def expected_grad(dim, dtype):
            if dim == 1:
                return torch.tensor([0, 1, 0, 1], dtype=dtype).repeat(2, 2, 1)
            grad = expected_grad(dim - 1, dtype=dtype)
            zero = torch.zeros(grad.size(), dtype=dtype)
            return torch.stack((zero, grad, zero, grad), 2)

        def expected_output(dim, dtype):
            if dim == 1:
                return torch.arange(2, 17, 2, dtype=dtype).view(2, 2, 2)
            if dim == 2:
                col = torch.arange(6, 63, 8, dtype=dtype)
                return torch.stack([col, col + 2], 1).view(2, 2, 2, 2)

        if adaptive:
            cls_name = f"AdaptiveMaxPool{num_dim}d"
        else:
            cls_name = f"MaxPool{num_dim}d"
        module_cls = getattr(nn, cls_name)
        module = module_cls(2, return_indices=True).to(device, dtype=dtype)
        numel = 4 ** (num_dim + 1)
        input = (
            torch.arange(1, numel + 1)
            .view(2, 2, *repeat(4, num_dim))
            .to(device, dtype=dtype)
        )
        input_var = input.detach().clone().requires_grad_()

        # Check forward
        output, indices = module(input_var)
        if num_dim != 3:
            expected_indices = expected_indices(num_dim, dtype=indices.data.dtype)
            expected_output = expected_output(num_dim, dtype=output.data.dtype)
            self.assertEqual(indices.dim(), input.dim())
            self.assertEqual(indices.data.squeeze(), expected_indices)
            self.assertEqual(output.data.squeeze(), expected_output)
        self.assertTrue(output.requires_grad)
        self.assertFalse(indices.requires_grad)

        # Make sure backward works
        grad_output = torch.ones(output.size(), device=device, dtype=dtype)
        output.backward(grad_output, retain_graph=True)
        expected_grad = expected_grad(num_dim, dtype=input_var.grad.data.dtype)
        self.assertEqual(input_var.grad.data, expected_grad.view_as(input))

        # Make sure backward after changing indices will result in an error
        indices.add_(1)
        self.assertRaises(RuntimeError, lambda: output.backward(grad_output))

        # Make sure -Infinity is handled correctly
        t = torch.tensor([[[float("-inf")]]])
        m = nn.MaxPool1d(kernel_size=1, return_indices=True)
        output, indices = m(t)
        self.assertEqual(output[0, 0, 0], float("-inf"))
        self.assertEqual(indices[0, 0, 0], 0)

        t = torch.tensor([[[float("-inf")]]])
        m = nn.MaxPool2d(kernel_size=1, return_indices=True)
        output, indices = m(t)
        self.assertEqual(output[0, 0, 0], float("-inf"))
        self.assertEqual(indices[0, 0, 0], 0)

        t = torch.tensor([[[[float("-inf")]]]])
        m = nn.MaxPool3d(kernel_size=1, return_indices=True)
        output, indices = m(t)
        self.assertEqual(output[0, 0, 0, 0], float("-inf"))
        self.assertEqual(indices[0, 0, 0, 0], 0)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.float)
    def test_MaxPool1d_indices(self, device, dtype):
        self._test_maxpool_indices(1, device=device, dtype=dtype)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.float)
    def test_MaxPool2d_indices(self, device, dtype):
        self._test_maxpool_indices(2, device=device, dtype=dtype)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.float)
    def test_MaxPool3d_indices(self, device, dtype):
        self._test_maxpool_indices(3, device=device, dtype=dtype)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.float)
    def test_AdaptiveMaxPool1d_indices(self, device, dtype):
        self._test_maxpool_indices(1, adaptive=True, device=device, dtype=dtype)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.float)
    def test_AdaptiveMaxPool2d_indices(self, device, dtype):
        self._test_maxpool_indices(2, adaptive=True, device=device, dtype=dtype)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @expectedFailureMPS
    @dtypes(torch.float)
    def test_AdaptiveMaxPool3d_indices(self, device, dtype):
        self._test_maxpool_indices(3, adaptive=True, device=device, dtype=dtype)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @expectedFailureMPS
    @dtypes(torch.float)
    def test_maxpool_indices_no_batch_dim(self, device, dtype):
        """Check that indices with no batch dim is consistent with a single batch."""
        max_pool_cases = [
            (
                nn.MaxPool1d(3, return_indices=True),
                torch.randn(3, 5, device=device, dtype=dtype),
            ),
            (
                nn.MaxPool2d(3, return_indices=True),
                torch.randn(3, 5, 6, device=device, dtype=dtype),
            ),
            (
                nn.MaxPool3d(3, return_indices=True),
                torch.randn(3, 5, 6, 7, device=device, dtype=dtype),
            ),
            (
                nn.AdaptiveMaxPool1d(3, return_indices=True),
                torch.randn(3, 5, device=device, dtype=dtype),
            ),
            (
                nn.AdaptiveMaxPool2d(3, return_indices=True),
                torch.randn(3, 5, 6, device=device, dtype=dtype),
            ),
            (
                nn.AdaptiveMaxPool3d(3, return_indices=True),
                torch.randn(3, 5, 6, 7, device=device, dtype=dtype),
            ),
        ]

        for module, input in max_pool_cases:
            _, indices_no_batch = module(input)
            _, indicies_single_batch = module(input.unsqueeze(0))
            self.assertEqual(indices_no_batch, indicies_single_batch.squeeze(0))

    @dtypesIfCUDA(torch.half, torch.float, torch.double)
    @dtypesIfXPU(torch.half, torch.float, torch.double)
    @dtypes(torch.float)
    @expectedFailureXLA
    @gcIfJetson
    def test_max_pool_nan_inf(self, device, dtype):
        for adaptive in ["", "adaptive_"]:
            for num_dim in [1, 2, 3]:
                fn_name = f"{adaptive}max_pool{num_dim}d"
                fn = getattr(F, fn_name)

                # adaptive_max_pool3d is not implemented for MPS
                ctx = (
                    self.assertRaises(NotImplementedError)
                    if device.startswith("mps") and adaptive and num_dim == 3
                    else contextlib.nullcontext()
                )
                with ctx:
                    x = torch.full(
                        [1, 1] + num_dim * [3],
                        nan,
                        device=device,
                        dtype=dtype,
                        requires_grad=True,
                    )
                    res = fn(x, 1 if adaptive else 3)
                    res.backward(torch.randn_like(res))
                    self.assertTrue(math.isnan(res.item()))
                    x.requires_grad_(False)
                    res = fn(x, 1 if adaptive else 3)
                    self.assertTrue(math.isnan(res.item()))

                    x2 = torch.full(
                        [1, 1] + num_dim * [3],
                        -inf,
                        device=device,
                        dtype=dtype,
                        requires_grad=True,
                    )
                    res2 = fn(x2, 1 if adaptive else 3)
                    res2.backward(torch.randn_like(res2))
                    self.assertTrue(math.isinf(res2.item()))
                    x2.requires_grad_(False)
                    res2 = fn(x2, 1 if adaptive else 3)
                    self.assertTrue(math.isinf(res2.item()))

    @expectedFailureMPS  # float64
    @expectedFailureMeta  # RuntimeError: Unrecognized tensor type ID: Meta
    # expectedFailureMeta already skips Dynamo; expose that skip before sharding.
    @decorateIf(
        unittest.skip("test doesn't currently work with dynamo"),
        lambda p: TEST_WITH_TORCHDYNAMO
        and torch.device(p["device"]).type in ("cpu", "cuda"),
    )
    def test_fractional_max_pool2d(self, device):
        with set_default_dtype(torch.double):
            x = torch.randn(1, 2, 7, 7, requires_grad=True, device=device)
            samples = x.new(1, 2, 2).uniform_()

            def func(x):
                return F.fractional_max_pool2d(
                    x, (2, 2), output_size=(3, 3), _random_samples=samples
                )

            self.assertEqual(func(x).shape, (1, 2, 3, 3))
            gradcheck(func, [x])
            gradgradcheck(func, [x])

            x = torch.randn(2, 7, 7, requires_grad=True, device=device)
            self.assertEqual(func(x).shape, (2, 3, 3))
            if self.device_type != "cuda":
                gradcheck(func, [x])
                gradgradcheck(func, [x])

            for kernel_size in [(), (1,)]:
                with self.assertRaisesRegex(RuntimeError, "kernel_size must either"):
                    # Incorrect kernel_size
                    F.fractional_max_pool2d(
                        x,
                        kernel_size=kernel_size,
                        output_size=(3, 3),
                        _random_samples=samples,
                    )

            err_large_msg = "too large relative to input "
            err_out_size_msg = "output_size must either"
            for output_size, msg in [
                ((9, 3), err_large_msg + "height"),
                ((3, 9), err_large_msg + "width"),
                ((3,), err_out_size_msg),
                ((), err_out_size_msg),
            ]:
                with self.assertRaisesRegex(RuntimeError, msg):
                    # Incorrect output_size
                    F.fractional_max_pool2d(
                        x, (2, 2), output_size=output_size, _random_samples=samples
                    )

    def test_fractional_max_pool2d_backward_fails(self, device):
        grad_output = torch.randn(1, 1, 2, 3, 3, device=device)
        input = torch.randn(1, 2, 7, 7, device=device)
        kernel_size = (2, 2)
        output_size = (3, 3)
        indices = torch.ones(1, 2, 3, 3, dtype=torch.long, device=device)

        with self.assertRaisesRegex(RuntimeError, "gradOutput sizes unexpected"):
            torch.ops.aten.fractional_max_pool2d_backward(
                grad_output, input, kernel_size, output_size, indices
            )

    def test_fractional_max_pool_invalid_kernel_size(self, device):
        x = torch.randn(1, 2, 7, 7, device=device)
        samples = x.new(1, 2, 2).uniform_()
        for kernel_size in [(-1, 2), (0, 2)]:
            with self.assertRaisesRegex(RuntimeError, "greater than zero"):
                torch.ops.aten.fractional_max_pool2d(x, kernel_size, (3, 3), samples)

        x = torch.randn(1, 2, 7, 7, 7, device=device)
        samples = x.new(1, 2, 3).uniform_()
        for kernel_size in [(-1, 2, 2), (0, 2, 2)]:
            with self.assertRaisesRegex(RuntimeError, "greater than zero"):
                torch.ops.aten.fractional_max_pool3d(x, kernel_size, (3, 3, 3), samples)

    @expectedFailureMPS  # float64
    @expectedFailureMeta  # RuntimeError: Unrecognized tensor type ID: Meta
    # expectedFailureMeta already skips Dynamo; expose that skip before sharding.
    @decorateIf(
        unittest.skip("test doesn't currently work with dynamo"),
        lambda p: TEST_WITH_TORCHDYNAMO
        and torch.device(p["device"]).type in ("cpu", "cuda"),
    )
    def test_fractional_max_pool3d(self, device):
        with set_default_dtype(torch.double):
            x = torch.randn(1, 2, 7, 7, 7, requires_grad=True, device=device)
            samples = x.new(1, 2, 3).uniform_()

            def func(x):
                return F.fractional_max_pool3d(
                    x, (2, 2, 2), output_size=(3, 3, 3), _random_samples=samples
                )

            self.assertEqual(func(x).shape, (1, 2, 3, 3, 3))
            gradcheck(func, [x])
            gradgradcheck(func, [x])

            x = torch.randn(2, 7, 7, 7, requires_grad=True, device=device)
            self.assertEqual(func(x).shape, (2, 3, 3, 3))
            gradcheck(func, [x])
            gradgradcheck(func, [x])

            for kernel_size in [(), (1,), (1, 1)]:
                with self.assertRaisesRegex(RuntimeError, "kernel_size must either"):
                    # Incorrect kernel_size
                    F.fractional_max_pool3d(
                        x,
                        kernel_size=kernel_size,
                        output_size=(3, 3, 3),
                        _random_samples=samples,
                    )

            err_large_msg = "too large relative to input "
            err_out_size_msg = "output_size must either"
            for output_size, msg in [
                ((9, 3, 3), err_large_msg + "time"),
                ((3, 9, 3), err_large_msg + "height"),
                ((3, 3, 9), err_large_msg + "width"),
                ((3, 3), err_out_size_msg),
                ((3,), err_out_size_msg),
                ((), err_out_size_msg),
            ]:
                with self.assertRaisesRegex(RuntimeError, msg):
                    # Incorrect output_size
                    F.fractional_max_pool3d(
                        x, (2, 2, 2), output_size=output_size, _random_samples=samples
                    )

    @expectedFailureMPS  # Not implemented
    @dtypesIfCUDA(torch.half, torch.float, torch.double)
    @dtypesIfXPU(torch.half, torch.float, torch.double)
    @dtypes(torch.float)
    @expectedFailureXLA
    def test_fractional_max_pool_nan_inf(self, device, dtype):
        for num_dim in [2, 3]:
            fn_name = f"FractionalMaxPool{num_dim}d"
            fn = getattr(nn, fn_name)(kernel_size=2, output_size=1)
            x = torch.full(
                [1, 1] + num_dim * [3],
                nan,
                device=device,
                dtype=dtype,
                requires_grad=True,
            )
            res = fn(x)
            res.backward(torch.randn_like(res))
            self.assertTrue(math.isnan(res.item()))

            x2 = torch.full(
                [1, 1] + num_dim * [3],
                -inf,
                device=device,
                dtype=dtype,
                requires_grad=True,
            )
            res2 = fn(x2)
            res2.backward(torch.randn_like(res2))
            self.assertTrue(math.isinf(res2.item()))

    @expectedFailureXLA
    def test_pooling_zero_stride(self, device):
        for op in ("max", "avg"):
            for num_dim in [1, 2, 3]:
                fn_name = f"{op}_pool{num_dim}d"
                fn = getattr(F, fn_name)
                x = torch.ones([1, 2] + num_dim * [4], device=device, dtype=torch.float)
                self.assertRaisesRegex(
                    RuntimeError,
                    r"stride should not be zero|stride must be greater than zero",
                    lambda: fn(x, kernel_size=2, stride=0),
                )

                fn_module_name = f"{op.title()}Pool{num_dim}d"
                fn_module = getattr(nn, fn_module_name)(kernel_size=2, stride=0)
                self.assertRaisesRegex(
                    RuntimeError,
                    r"stride should not be zero|stride must be greater than zero",
                    lambda: fn_module(x),
                )

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.float)
    def test_pool_large_size(self, device, dtype):
        for op in ("max", "avg"):
            for num_dim in [1, 2, 3]:
                fn_name = f"{op}_pool{num_dim}d"
                fn = getattr(F, fn_name)
                # 16777217 is the smallest integer not expressible in float32
                x = torch.ones(
                    [1, 1, 16777217] + (num_dim - 1) * [1], device=device, dtype=dtype
                )
                res = fn(x, 1, stride=1, padding=0)
                # check if the output shape was still computed correctly
                self.assertEqual(x.shape[2], res.shape[2])

    @onlyAccelerator
    @expectedFailureMPS  # Not implemented
    @largeTensorTest("6GB")
    def test_pooling_large(self, device):
        def helper(pool):
            inp = torch.randn(
                2**7 + 10, 2**8, 2**8, 2**8, dtype=torch.half, device=device
            )
            self.assertTrue(inp.numel() > 2**31 - 1)
            pool(inp)
            torch.accelerator.synchronize()  # asserts test finishes normally without raising errors

        helper(nn.MaxPool2d(4, 4))
        helper(nn.AvgPool2d(4, 4))
        helper(nn.FractionalMaxPool2d(4, 4))
        helper(nn.AdaptiveMaxPool2d((2**6, 2**6)))
        helper(nn.AdaptiveAvgPool2d((2**6, 2**6)))

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.float)
    def test_pool_invalid_size(self, device, dtype):
        for op in ("max", "avg"):
            for num_dim in [1, 2, 3]:
                fn_name = f"{op}_pool{num_dim}d"
                if op == "max":
                    # New implementation without indices supports empty tensors
                    # TODO(Heitor) change once with_indices code is updated
                    fn_name += "_with_indices"
                fn = getattr(F, fn_name)
                # use a configuration that gives zero outputs only
                # when doing a correct floor division by the stride
                x = torch.ones([1, 1] + num_dim * [4], device=device, dtype=dtype)
                with self.assertRaisesRegex(RuntimeError, r"too small|smaller than"):
                    try:
                        fn(x, 3, stride=2, padding=0, dilation=2)
                    except TypeError:
                        # some implementations do not support dilation
                        fn(x, 6, stride=2, padding=0)

    @onlyAccelerator
    def test_pooling_bfloat16(self, device):
        _test_bfloat16_ops(
            self,
            torch.nn.AvgPool1d(3, stride=2),
            device,
            inp_dims=(8, 4, 16),
            prec=0.05,
        )
        _test_bfloat16_ops(
            self,
            torch.nn.AvgPool2d(3, stride=2),
            device,
            inp_dims=(8, 4, 16, 16),
            prec=0.05,
        )
        _test_bfloat16_ops(
            self,
            torch.nn.AvgPool3d(3, stride=2),
            device,
            inp_dims=(8, 4, 16, 16, 16),
            prec=0.05,
        )
        _test_bfloat16_ops(
            self, torch.nn.AdaptiveAvgPool1d(3), device, inp_dims=(8, 4, 16), prec=0.05
        )
        _test_bfloat16_ops(
            self,
            torch.nn.AdaptiveAvgPool2d((3, 5)),
            device,
            inp_dims=(8, 4, 16, 16),
            prec=0.05,
        )
        _test_bfloat16_ops(
            self,
            torch.nn.AdaptiveAvgPool3d((3, 5, 7)),
            device,
            inp_dims=(8, 4, 16, 16, 16),
            prec=0.05,
        )

    def test_maxpool3d_non_square_backward(self, device):
        # previous CUDA routine of this backward calculates kernel launch grid size
        # with last two dimensions interchanged, so the tailing along the longer dim
        # get ignored. Here we test whether every position gets gradient.
        for dim in (2, 3, 4):
            shape = tuple(32 if i != dim else 256 for i in range(4))
            x = torch.randn(shape, device=device, requires_grad=True)
            F.max_pool3d(x, kernel_size=(1, 1, 1)).sum().backward()
            self.assertEqual(x.grad, torch.ones_like(x.grad))

    # With 33 planes of 8192 x 8192, the last plane starts at element 2^31.
    # output_size=128 overflows the int32 gradInput plane offset; 8192 also overflows
    # the output and indices plane offsets. The last plane is checked against the same
    # plane pooled on its own. See #197461.
    @onlyAccelerator
    @largeMPSBufferTest(
        lambda self, device, size: (4.2 if size == 128 else 16.6) * 2**30
    )
    @largeTensorTest(lambda self, device, size: (10 if size == 128 else 36) * 2**30)
    @parametrize_test("size", [128, 8192])
    def test_adaptive_max_pool2d_large_plane_offset(self, device, size):
        x = torch.randn(33, 1, 8192, 8192, device=device, dtype=torch.half)
        x.requires_grad_()
        out, idx = F.adaptive_max_pool2d(x, size, return_indices=True)
        (grad,) = torch.autograd.grad(out.sum(), x)
        x_last = x[-1:].detach().requires_grad_()
        out_last, idx_last = F.adaptive_max_pool2d(x_last, size, return_indices=True)
        (grad_last,) = torch.autograd.grad(out_last.sum(), x_last)
        self.assertEqual(out[-1:], out_last)
        self.assertEqual(idx[-1:], idx_last)
        self.assertEqual(grad[-1:], grad_last)

    # A single 46341 x 46341 plane has more than 2^31 elements, so the argmax of the
    # last element does not fit in int32.
    @onlyAccelerator
    @largeMPSBufferTest(int(4.1 * 2**30))
    @largeTensorTest("12GB")
    def test_adaptive_max_pool2d_large_single_plane(self, device):
        n = 46341
        x = torch.zeros(1, 1, n, n, device=device, dtype=torch.half)
        x[..., -1, -1] = 1
        x.requires_grad_()
        out, idx = F.adaptive_max_pool2d(x, 1024, return_indices=True)
        self.assertEqual(idx[0, 0, -1, -1].item(), n * n - 1)
        (grad,) = torch.autograd.grad(out.sum(), x)
        self.assertEqual(grad[0, 0, -1, -1].item(), 1)
        self.assertEqual(grad.sum(dtype=torch.float).item(), 1024 * 1024)


class TestPoolingNNCudaOnly(NNTestCase):
    hw_classification = HardwareClassification.CUDA

    @largeTensorTest("18GB", device="cuda")
    def test_avg_pool2d_backward_nonoverlapping_large(self, device):
        # Exercise the 64-bit index path (numel > INT_MAX) of the
        # non-overlapping backward fast path. grad_output all-ones makes the
        # expected gradient exactly 1 / (kh * kw) on covered elements. Call the
        # backward op directly to avoid autograd's extra buffers.
        k = 16
        input = torch.empty(2, 1, 32785, 32768, device=device, dtype=torch.half)
        self.assertGreater(input.numel(), torch.iinfo(torch.int32).max)
        ph = (input.size(-2) - k) // k + 1
        pw = (input.size(-1) - k) // k + 1
        grad_output = torch.ones(2, 1, ph, pw, device=device, dtype=torch.half)
        grad_input = torch.ops.aten.avg_pool2d_backward(
            grad_output, input, [k, k], [k, k], [0, 0], False, True, None
        )
        expected = 1.0 / (k * k)
        covered = grad_input[..., : ph * k, : pw * k]
        self.assertEqual(covered.min().item(), expected)
        self.assertEqual(covered.max().item(), expected)
        # Everything outside the covered region (the trailing dropped row, since
        # input height 32785 is not a multiple of 16) must be zero. Check the
        # trailing slices directly rather than counting nonzeros over the whole
        # grad_input, which would materialize a full-size int64 mask (OOM).
        self.assertEqual(grad_input[..., ph * k :, :].count_nonzero().item(), 0)
        self.assertEqual(grad_input[..., :, pw * k :].count_nonzero().item(), 0)

    @parametrize_test("channels_last", [False, True])
    @parametrize_test(
        "shape,pool_kwargs",
        [
            # uniform_divisor via no padding (overlapping windows)
            subtest(((4, 8, 32, 32), dict(kernel_size=3, stride=2)), name="overlap"),
            subtest(
                ((4, 8, 33, 31), dict(kernel_size=3, stride=2)), name="overlap_odd"
            ),
            # uniform_divisor via count_include_pad (padded)
            subtest(
                ((4, 8, 32, 32), dict(kernel_size=3, stride=1, padding=1)),
                name="padded",
            ),
            subtest(
                ((4, 8, 31, 33), dict(kernel_size=2, stride=2, padding=1)),
                name="padded_odd",
            ),
            # full-clamp fallback: count_include_pad=False with padding
            subtest(
                (
                    (4, 8, 32, 32),
                    dict(kernel_size=3, stride=1, padding=1, count_include_pad=False),
                ),
                name="fallback_no_count_include_pad",
            ),
            # full-clamp fallback: ceil_mode makes the last window partial
            subtest(
                ((4, 8, 31, 31), dict(kernel_size=2, ceil_mode=True)),
                name="fallback_ceil_mode",
            ),
        ],
    )
    def test_avg_pool2d_backward_uniform_divisor(
        self, device, shape, pool_kwargs, channels_last
    ):
        # The general CUDA backward kernel hoists the divisor and skips its
        # per-window bound math when the divisor is uniform across windows
        # (!ceil_mode and either no padding or count_include_pad). Pin that
        # branch and the full-clamp fallback against a CPU double oracle.
        x = torch.randn(shape, dtype=torch.double)
        ref = x.clone().requires_grad_()
        xg = x.to(device=device)
        if channels_last:
            xg = xg.contiguous(memory_format=torch.channels_last)
        xg = xg.requires_grad_()
        F.avg_pool2d(ref, **pool_kwargs).sum().backward()
        F.avg_pool2d(xg, **pool_kwargs).sum().backward()
        self.assertEqual(xg.grad, ref.grad)

    @dtypes(torch.half, torch.bfloat16, torch.float, torch.double)
    @parametrize_test("layout", ["contiguous", "unbatched", "channels_last"])
    @parametrize_test(
        "pool_args",
        [
            subtest((2, 2, 0, 1, False), name="single_window"),
            subtest((3, 1, 1, 1, False), name="overlapping"),
            subtest((2, 3, 0, 1, False), name="gaps"),
            subtest((2, 2, 0, 2, True), name="dilated_ceil"),
        ],
    )
    @parametrize_test("grad_value", [0, 1])
    def test_max_pool2d_backward_out_initializes(
        self, device, dtype, layout, pool_args, grad_value
    ):
        shape = (3, 5, 7) if layout == "unbatched" else (2, 3, 5, 7)
        memory_format = (
            torch.channels_last
            if layout == "channels_last"
            else torch.contiguous_format
        )
        input = torch.arange(math.prod(shape), device=device, dtype=dtype).reshape(
            shape
        )
        input = input.contiguous(memory_format=memory_format)
        kernel_size, stride, padding, dilation, ceil_mode = pool_args
        output, indices = F.max_pool2d(input, *pool_args, return_indices=True)
        grad_output = torch.full_like(output, grad_value)
        grad_input = torch.full_like(input, nan, memory_format=memory_format)

        ref_input = input.cpu().detach().requires_grad_()
        ref_output = F.max_pool2d(ref_input, *pool_args)
        ref_output.backward(torch.full_like(ref_output, grad_value))
        self.assertTrue((ref_input.grad == 0).any())

        actual = torch.ops.aten.max_pool2d_with_indices_backward.grad_input(
            grad_output,
            input,
            [kernel_size, kernel_size],
            [stride, stride],
            [padding, padding],
            [dilation, dilation],
            ceil_mode,
            indices,
            grad_input=grad_input,
        )
        self.assertEqual(actual.data_ptr(), grad_input.data_ptr())
        self.assertEqual(actual, ref_input.grad)


class TestPoolingNNMpsOnly(NNTestCase):
    hw_classification = HardwareClassification.MPS

    @parametrize_test("step", [1, 2])
    def test_max_pool2d_empty_dilated_window(self, device, step):
        x = torch.ones((1, 1, 2, 4), device=device)[:, :, :1, ::step].requires_grad_()
        args = ((2, 1), (1, 1), (1, 0), (2, 1))
        output, indices = F.max_pool2d(x, *args, return_indices=True)
        self.assertEqual(output, torch.full_like(output, -inf))
        cpu_indices = F.max_pool2d(x.detach().cpu(), *args, return_indices=True)[1]
        self.assertEqual(indices, cpu_indices)
        zeros = torch.zeros_like(x)
        self.assertEqual(torch.autograd.grad(output.sum(), x)[0], zeros)
        recomputed = F.max_pool2d(x, *args)
        self.assertEqual(torch.autograd.grad(recomputed.sum(), x)[0], zeros)

    @parametrize_test("return_indices", [False, True])
    def test_max_pool2d_empty_width_window(self, device, return_indices):
        x = torch.ones((1, 1, 2, 1), device=device, requires_grad=True)
        result = F.max_pool2d(
            x, (2, 2), 1, (0, 1), (1, 2), return_indices=return_indices
        )
        output = result[0] if return_indices else result
        self.assertEqual(output, torch.full_like(output, -inf))
        self.assertEqual(torch.autograd.grad(output.sum(), x)[0], torch.zeros_like(x))

    # Max: verify against unfold+amax. (Avg int is implementation-defined.)
    @dtypes(torch.uint8, torch.int8, torch.short, torch.int, torch.long)
    def test_adaptive_max_pool2d_int_input_mps(self, device, dtype):
        torch.manual_seed(0)
        inp = torch.randint(0, 16, (3, 4, 4), dtype=dtype, device=device)
        out = nn.AdaptiveMaxPool2d((2, 2))(inp)
        expected = inp.unfold(-2, 2, 2).unfold(-2, 2, 2).amax(dim=(-2, -1))
        self.assertEqual(out, expected)

    @largeMPSBufferTest(int(8.1 * 1024**3))
    @largeTensorTest("9GB")
    def test_pool_grid_above_2_32_threads(self, device):
        # kernel_size=1 is an identity over more than 2**32 outputs, so the grid
        # has a row per batch. The input overlaps a small buffer, so only the
        # output is allocated.
        N, D, H, W = 2, 2048, 2048, 513
        buf = (torch.arange(11 * N + 3 * D + 7 * H + W, device=device) % 61).half()
        x = buf.as_strided((N, 1, D, H, W), (11, 0, 3, 7, 1))
        self.assertGreater(x.numel(), 2**32)

        flat = F.avg_pool3d(x, 1).view(-1)
        # INT32_MAX, the second grid row, and 2**32
        row = x.numel() // N
        for i in [0, 2**31 - 1, 2**31, row - 1, row, 2**32, x.numel() - 1]:
            n, rem = divmod(i, D * H * W)
            d, rem = divmod(rem, H * W)
            h, w = divmod(rem, W)
            expected = (11 * n + 3 * d + 7 * h + w) % 61
            self.assertEqual(flat[i].item(), expected, msg=f"index {i}")

        del buf, x, flat
        torch.accelerator.empty_cache()

    @largeTensorTest("2GB")
    def test_adaptive_avg_pool_simd_above_2_32_threads(self, device):
        # MPS's simdgroup kernel runs 32 threads per output, so more than 2**32
        # threads. NaN marks unwritten outputs.
        x = torch.arange(1024, device=device, dtype=torch.float).view(1, 1, 1, 1024)
        out_h = 2**27 + 2**20
        y = torch.full((1, 1, out_h, 1), float("nan"), device=device)
        torch.ops.aten.adaptive_avg_pool2d.out(x, [out_h, 1], out=y)
        flat = y.view(-1)
        # Output 2**27 starts at thread 2**32
        for i in [0, 2**27 - 1, 2**27, out_h - 1]:
            self.assertEqual(flat[i].item(), 511.5, msg=f"index {i}")
        self.assertEqual(flat.isnan().sum().item(), 0)

        del y, flat
        torch.accelerator.empty_cache()


instantiate_device_type_tests(
    TestAvgPoolDevice, globals(), allow_mps=True, allow_xpu=True
)
instantiate_device_type_tests(
    TestPoolingNNDevice, globals(), allow_mps=True, allow_xpu=True
)
instantiate_parametrized_tests(TestPoolingNN)
instantiate_device_type_tests(TestPoolingNNCudaOnly, globals(), only_for="cuda")
instantiate_device_type_tests(
    TestPoolingNNMpsOnly, globals(), only_for="mps", allow_mps=True
)

if __name__ == "__main__":
    run_tests()
