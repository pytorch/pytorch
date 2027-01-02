# Owner(s): ["module: mkldnn"]

import copy
import itertools
import functools
import platform
import subprocess
import sys
import unittest
import warnings
from contextlib import nullcontext

try:
    import torchvision
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

skipIfNoTorchVision = unittest.skipIf(not HAS_TORCHVISION, "no torchvision")

import torch
import torch.nn.functional as F
import torch.backends.mkldnn
from torch.utils import mkldnn as mkldnn_utils
from torch.testing._internal.common_utils import TestCase, \
    run_tests, TemporaryFileName, gradcheck, gradgradcheck, IS_FBCODE, IS_LINUX, IS_WINDOWS, \
    skipIfTorchDynamo, xfailIfTorchDynamo, recover_orig_fp32_precision, \
    parametrize, instantiate_parametrized_tests, HardwareClassification
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_mkldnn import reduced_f32_on_and_off
# batched grad doesn't support mkldnn
gradcheck = functools.partial(gradcheck, check_batched_grad=False)
gradgradcheck = functools.partial(gradgradcheck, check_batched_grad=False)


types = [torch.float, torch.bfloat16, torch.half]

# Comment the line below to find out the CI machines having MKL-DNN build disabled
@unittest.skipIf(not torch.backends.mkldnn.is_available(), "MKL-DNN build is disabled")
class TestMkldnn(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_conversion(self):
        for cpu_tensor in [torch.randn((1, 2, 3, 4),
                                       dtype=torch.float, device=torch.device('cpu')),
                           torch.randn((1, 2, 3, 4, 5),
                                       dtype=torch.float, device=torch.device('cpu'))[:, :, :, :, 1]]:
            cpu_tensor.requires_grad_()
            convert_dtypes = {torch.half: [torch.half, torch.float],
                              torch.bfloat16: [torch.bfloat16, torch.float],
                              torch.float: [torch.bfloat16, torch.half]}
            # float/bfloat16/half cpu tensor to mkldnn tensortensor.
            for dtype1 in types:
                mkldnn_tensor = cpu_tensor.to_mkldnn(dtype1)
                self.assertEqual(mkldnn_tensor.dtype, dtype1)
                cpu_tensor_1 = mkldnn_tensor.to_dense()
                # not given dtype for to_dense, mkldnn tensor has same dtype with cpu tensor
                self.assertEqual(mkldnn_tensor.dtype, cpu_tensor_1.dtype)
                # mkldnn float/bfloat tensor to cpu float or bfloat tensor
                for dtype2 in convert_dtypes[dtype1]:
                    cpu_tensor_2 = mkldnn_tensor.to_dense(dtype2)
                    self.assertEqual(cpu_tensor_2.dtype, dtype2)
                    atol = 1e-5 if dtype1 == torch.float and dtype2 == torch.float else 1e-2
                    self.assertEqual(cpu_tensor, cpu_tensor_2.float(), atol=atol, rtol=0)

                self.assertEqual(mkldnn_tensor.device, torch.device('cpu'))
                self.assertEqual(mkldnn_tensor.size(), torch.Size([1, 2, 3, 4]))
                self.assertEqual(mkldnn_tensor.numel(), cpu_tensor.numel())
                if dtype1 == torch.float:
                    self.assertEqual(mkldnn_tensor.element_size(), cpu_tensor.element_size())
                else:
                    self.assertEqual(mkldnn_tensor.element_size(), cpu_tensor.element_size() / 2)
                self.assertRaisesRegex(RuntimeError,
                                       "Cannot access data pointer of Tensor that doesn't have storage",
                                       lambda: mkldnn_tensor.data_ptr() != 0)

            # bfloat cpu tensor to mkldnn float tensor or bfloat tensor.
            for orig_dtype in [torch.half, torch.bfloat16]:
                cpu_tensor_lower = cpu_tensor.to(dtype=orig_dtype)
                for dtype1 in convert_dtypes[orig_dtype]:
                    mkldnn_tensor = cpu_tensor_lower.to_mkldnn(dtype1)
                    self.assertEqual(mkldnn_tensor.dtype, dtype1)
                    cpu_tensor_1 = mkldnn_tensor.to_dense()
                    # not given dtype for to_dense, mkldnn tensor has same dtype with cpu tensor
                    self.assertEqual(mkldnn_tensor.dtype, cpu_tensor_1.dtype)
                    # mkldnn float/bfloat/half tensor to cpu float/bfloat/half tensor
                    for dtype2 in convert_dtypes[cpu_tensor_lower.dtype]:
                        cpu_tensor_2 = mkldnn_tensor.to_dense(dtype2)
                        self.assertEqual(cpu_tensor_2.dtype, dtype2)
                        self.assertEqual(cpu_tensor_lower,
                                         cpu_tensor_2.to(dtype=cpu_tensor_lower.dtype), atol=1e-5, rtol=0)

                    self.assertEqual(mkldnn_tensor.device, torch.device('cpu'))
                    self.assertEqual(mkldnn_tensor.size(), torch.Size([1, 2, 3, 4]))
                    self.assertEqual(mkldnn_tensor.numel(), cpu_tensor.numel())
                    if dtype1 in [torch.bfloat16, torch.half]:
                        self.assertEqual(mkldnn_tensor.element_size(), cpu_tensor_lower.element_size())
                    else:
                        self.assertEqual(mkldnn_tensor.element_size(), cpu_tensor_lower.element_size() * 2)
                    self.assertRaisesRegex(RuntimeError,
                                           "Cannot access data pointer of Tensor that doesn't have storage",
                                           lambda: mkldnn_tensor.data_ptr() != 0)

    def test_conversion_byte_char(self):
        int8_types = [torch.int8, torch.uint8]
        for int8_type in int8_types:
            low = -100 if int8_type is torch.int8 else 0
            high = 100
            for cpu_tensor in [torch.randint(
                               low=low,
                               high=high,
                               size=(1, 2, 3, 4),
                               dtype=torch.int64,
                               device=torch.device('cpu')),
                               torch.randint(
                               low=low,
                               high=high,
                               size=(1, 2, 3, 4, 5),
                               dtype=torch.int64,
                               device=torch.device('cpu'))[:, :, :, :, :]]:

                cpu_tensor = cpu_tensor.to(dtype=int8_type)
                mkldnn_tensor = cpu_tensor.to_mkldnn(int8_type)
                self.assertEqual(mkldnn_tensor.dtype, int8_type)
                cpu_tensor_1 = mkldnn_tensor.to_dense()
                self.assertEqual(mkldnn_tensor.dtype, cpu_tensor_1.dtype)
                self.assertEqual(cpu_tensor, cpu_tensor_1)
                self.assertEqual(mkldnn_tensor.device, torch.device('cpu'))
                self.assertEqual(mkldnn_tensor.size(), cpu_tensor.size())
                self.assertEqual(mkldnn_tensor.numel(), cpu_tensor.numel())
                self.assertEqual(mkldnn_tensor.element_size(), cpu_tensor.element_size())
                self.assertRaisesRegex(RuntimeError,
                                       "Cannot access data pointer of Tensor that doesn't have storage",
                                       lambda: mkldnn_tensor.data_ptr() != 0)

    def test_conversion_float8_prepacked_weight(self):
        weight = torch.linspace(-4, 4, steps=64).reshape(16, 4)
        weight_fp8 = weight.half().to(torch.float8_e4m3fn)
        packed_weight = torch.ops.onednn.qlinear_prepack(weight_fp8, [1, 4])

        if not packed_weight.is_mkldnn:
            self.skipTest("FP8 qlinear prepack fell back to dense weight")

        unpacked = packed_weight.to_dense()
        self.assertEqual(unpacked.dtype, torch.float8_e4m3fn)
        self.assertEqual(unpacked.shape, weight_fp8.t().shape)
        self.assertEqual(unpacked.t().contiguous().float(), weight_fp8.float())

    def test_copy(self):
        x = torch.randn(4, 5, dtype=torch.float32)
        mkldnn_x = x.to_mkldnn()
        mkldnn_y = torch.randn(4, 5, dtype=torch.float32).to_mkldnn()
        mkldnn_z = torch.randn(4, 10, dtype=torch.float32).to_mkldnn()
        mkldnn_y.copy_(mkldnn_x)
        self.assertEqual(x, mkldnn_y.to_dense())
        self.assertRaisesRegex(RuntimeError,
                               "copy_mkldnn_: only support same size tensor.",
                               lambda: mkldnn_z.copy_(mkldnn_x))
        self.assertRaisesRegex(RuntimeError,
                               "copy_mkldnn_: between mkldnn layout and dense Tensors is not implemented! "
                               "Found self type = torch.FloatTensor and src type = Mkldnntorch.FloatTensor",
                               lambda: x.copy_(mkldnn_x))
        self.assertRaisesRegex(RuntimeError,
                               "copy_mkldnn_: between mkldnn layout and dense Tensors is not implemented! "
                               "Found self type = Mkldnntorch.FloatTensor and src type = torch.FloatTensor",
                               lambda: mkldnn_x.copy_(x))

    def test_mkldnn_conv_shapecheck(self):
        input = torch.full((1, 1, 1, 24,), 1, dtype=torch.float32)
        w1 = torch.full((1, 1, 1, 24,), 1, dtype=torch.float32)
        b1 = torch.full((1,), 1, dtype=torch.float32)
        w2 = torch.full((1, 1, 2, 24,), 1, dtype=torch.float32)
        b2 = torch.full((2,), 1, dtype=torch.float32)
        options = zip([-1, 0, 0, 0, 0, 0, 0],  # padding
                      [1, 0, 1, 1, 1, 1, 1],  # stride
                      [1, 1, 0, 1, 1, 1, 1],  # dilation
                      [1, 1, 1, 0, 2, 1, 1],  # groups
                      [w1, w1, w1, w1, w1, w1, w2],  # weight
                      [b1, b1, b1, b1, b1, b2, b1])  # bias
        for pad, st, dil, gr, w, b in options:
            with self.assertRaises(RuntimeError) as _:
                torch.mkldnn_convolution(input, w, b, [pad] * 2, [st] * 2, [dil] * 2, gr)

    def test_autograd_to_mkldnn(self):
        # MKLDNN only supports float32
        root = torch.randn(4, 5, dtype=torch.float32, requires_grad=True)

        def func(root):
            return root.to_mkldnn().to_dense()

        # because MKLDNN only supports float32, we need to lessen the precision.
        # these numbers are just empirical results that seem to work.
        self.assertWarnsRegex(UserWarning,
                              'double precision floating point',
                              lambda: gradcheck(func, [root], atol=4e-2, rtol=1e-2))
        self.assertWarnsRegex(UserWarning,
                              'double precision floating point',
                              lambda: gradgradcheck(func, [root], atol=4e-2, rtol=1e-2))

    def test_autograd_from_mkldnn(self):
        # MKLDNN only supports float32
        root = torch.randn(4, 5, dtype=torch.float32).to_mkldnn().requires_grad_()

        def func(root):
            return root.to_dense()

        # because MKLDNN only supports float32, we need to lessen the precision.
        # these numbers are just empirical results that seem to work.
        self.assertWarnsRegex(UserWarning,
                              'double precision floating point',
                              lambda: gradcheck(func, [root], atol=4e-2, rtol=1e-2))

    def test_to_dense_torch_func_vjp(self):
        root = torch.randn(4, 5, dtype=torch.float32).to_mkldnn()

        def method(x):
            return x.to_dense()

        def op(x):
            return torch.ops.aten.to_dense.default(x)

        for func in (method, op):
            out, vjp_fn = torch.func.vjp(func, root)
            self.assertFalse(out.is_mkldnn)
            (grad,) = vjp_fn(torch.ones_like(out))
            self.assertFalse(grad.is_mkldnn)
            self.assertEqual(grad, torch.ones_like(out))

    def test_sparse_to_dense_torch_func_vjp(self):
        root = torch.randn(4, 5, dtype=torch.float32).to_sparse()

        def method(x):
            return x.to_dense()

        def op(x):
            return torch.ops.aten.to_dense.default(x)

        for func in (method, op):
            out, vjp_fn = torch.func.vjp(func, root)
            self.assertEqual(out.layout, torch.strided)
            (grad,) = vjp_fn(torch.ones_like(out))
            self.assertEqual(grad.layout, torch.sparse_coo)
            self.assertEqual(grad.to_dense(), torch.ones_like(out))

    def test_detach(self):
        root = torch.randn(4, 5, dtype=torch.float32).to_mkldnn().requires_grad_()

        detach = root.detach()
        self.assertEqual((4, 5), detach.size())
        self.assertFalse(detach.requires_grad)
        self.assertTrue(root.requires_grad)

        detach_ = root.detach_()
        self.assertEqual((4, 5), detach_.size())
        self.assertFalse(detach_.requires_grad)
        self.assertFalse(root.requires_grad)

    def test_repr(self):
        self.assertTrue("layout=torch._mkldnn" in str(torch.randn((1, 2, 3, 4),
                                                                  dtype=torch.float, device=torch.device('cpu')).to_mkldnn()))

    def _test_conv_base(self, dim):
        conv_module = {1: torch.nn.Conv1d, 2: torch.nn.Conv2d, 3: torch.nn.Conv3d}
        input_shapes = {1: (224,), 2: (224, 224), 3: (55, 55, 55)}
        options = itertools.product([True, False], [True, False], [1, 2], [1, 4])
        for train, bias, dilation, groups in options:
            N = torch.randint(3, 10, (1,)).item()
            M = torch.randint(1, 3, (1,)).item() * groups
            C = torch.randint(1, 3, (1,)).item() * groups
            x_shape = (N, C) + input_shapes[dim]
            x = torch.randn(x_shape, dtype=torch.float32)
            conv = conv_module[dim](in_channels=C,
                                    out_channels=M,
                                    kernel_size=3,
                                    stride=2,
                                    padding=1,
                                    dilation=dilation,
                                    bias=bias,
                                    groups=groups).float()
            x1 = x.clone()
            x2 = x.clone().to_mkldnn()
            if not train:
                mkldnn_conv = mkldnn_utils.to_mkldnn(copy.deepcopy(conv))
            elif train and dim != 1:
                # TODO: enable conv1d training.
                x1.requires_grad_()
                x2.requires_grad_()
                mkldnn_conv = copy.deepcopy(conv)
            with torch.backends.mkldnn.flags(enabled=False):
                y_aten = conv(x1)
                if train and dim != 1:
                    loss1 = y_aten.sum()
                    loss1.backward()
            if not train or (train and dim != 1):
                y_mkldnn = mkldnn_conv(x2).to_dense()
                if self.precision != 0:
                    self.assertEqual(y_aten, y_mkldnn, atol=self.precision, rtol=self.precision)
                else:
                    self.assertEqual(y_aten, y_mkldnn)
            if train and dim != 1:
                loss2 = y_mkldnn.sum()
                loss2.backward()
                self.assertTrue(x2.grad.is_mkldnn)
                self.assertEqual(x1.grad, x2.grad.to_dense())
                self.assertEqual(conv.weight.grad,
                                 mkldnn_conv.weight.grad,
                                 atol=1e-3,
                                 rtol=1e-3)
                if bias:
                    self.assertEqual(conv.bias.grad, mkldnn_conv.bias.grad)

    @reduced_f32_on_and_off()
    def test_conv1d(self):
        self._test_conv_base(dim=1)

    @reduced_f32_on_and_off()
    def test_conv2d(self):
        self._test_conv_base(dim=2)

    @reduced_f32_on_and_off()
    def test_conv3d(self):
        self._test_conv_base(dim=3)

    def _test_conv_deconv_lower_precision_base(self, dim, conv_module, dtype):
        input_shapes = {1: (224,), 2: (224, 224), 3: (55, 55, 55)}
        options = itertools.product([True, False], [1, 2], [1, 4])
        for bias, dilation, groups in options:
            N = torch.randint(1, 3, (1,)).item()
            M = torch.randint(1, 3, (1,)).item() * groups
            C = torch.randint(1, 3, (1,)).item() * groups
            x_shape = (N, C) + input_shapes[dim]
            x = torch.randn(x_shape, dtype=torch.float32)
            # TODO: remove this when group depthwise is supported:
            if conv_module in [torch.nn.ConvTranspose1d, torch.nn.ConvTranspose2d,
                               torch.nn.ConvTranspose3d] and groups > 1 and C == groups:
                continue
            conv = conv_module(in_channels=C,
                               out_channels=M,
                               kernel_size=3,
                               stride=2,
                               padding=1,
                               dilation=dilation,
                               bias=bias,
                               groups=groups).float()
            x_lower = x.to(dtype=dtype)
            if (dtype == torch.bfloat16 and torch.ops.mkldnn._is_mkldnn_bf16_supported()) or \
               (dtype == torch.half and torch.ops.mkldnn._is_mkldnn_fp16_supported()):
                mkldnn_conv = mkldnn_utils.to_mkldnn(copy.deepcopy(conv))
                mkldnn_conv_lower = mkldnn_utils.to_mkldnn(copy.deepcopy(conv), dtype)
                y = mkldnn_conv(x.to_mkldnn()).to_dense()
                y_lower = mkldnn_conv_lower(x_lower.to_mkldnn()).to_dense(torch.float32)
                self.assertEqual(y, y_lower, atol=1e-1, rtol=1e-3)
            else:
                msg = {
                    torch.bfloat16: r"bf16 path needs the cpu support avx_ne_convert or avx512bw, avx512vl and avx512dq",
                    torch.half: r"fp16 path needs the cpu support avx_ne_convert or avx512_fp16",
                }
                with self.assertRaisesRegex(RuntimeError, msg[dtype]):
                    mkldnn_conv_lower = mkldnn_utils.to_mkldnn(copy.deepcopy(conv), dtype)
                    y_lower = mkldnn_conv_lower(x_lower.to_mkldnn()).to_dense(torch.float32)
            # test thnn impl
            conv_lower = copy.deepcopy(conv).to(dtype=dtype)
            conv_ref = copy.deepcopy(conv_lower).float()
            with torch.backends.mkldnn.flags(enabled=False):
                x_ref = x_lower.clone().float().detach().requires_grad_()
                x_lower.requires_grad_()
                y = conv_ref(x_ref)
                y_lower = conv_lower(x_lower).float()
                self.assertEqual(y, y_lower, atol=5e-2, rtol=5e-3)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_conv_deconv_1d_lower_precision(self, dtype):
        self._test_conv_deconv_lower_precision_base(1, torch.nn.Conv1d, dtype=dtype)
        self._test_conv_deconv_lower_precision_base(1, torch.nn.ConvTranspose1d, dtype=dtype)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_conv_deconv_2d_lower_precision(self, dtype):
        self._test_conv_deconv_lower_precision_base(2, torch.nn.Conv2d, dtype=dtype)
        self._test_conv_deconv_lower_precision_base(2, torch.nn.ConvTranspose2d, dtype=dtype)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_conv_deconv_3d_lower_precision(self, dtype):
        self._test_conv_deconv_lower_precision_base(3, torch.nn.Conv3d, dtype=dtype)
        self._test_conv_deconv_lower_precision_base(3, torch.nn.ConvTranspose3d, dtype=dtype)

    def _test_conv_deconv_nhwc_base(self, conv_module, weight_memory_format, dtype, prec=None):
        input_shapes = {2: (55, 55), 3: (14, 14, 14)}
        options = itertools.product([True, False], [True, False], [1, 2], [1, 4])
        if conv_module in [torch.nn.Conv2d, torch.nn.ConvTranspose2d]:
            cl_format = torch.channels_last
            input_shape = input_shapes[2]
        elif conv_module in [torch.nn.Conv3d, torch.nn.ConvTranspose3d]:
            cl_format = torch.channels_last_3d
            input_shape = input_shapes[3]

        for train, bias, dilation, groups in options:
            N = torch.randint(3, 10, (1,)).item()
            M = torch.randint(1, 3, (1,)).item() * groups
            C = torch.randint(1, 3, (1,)).item() * groups
            x_shape = (N, C) + input_shape
            x = torch.randn(x_shape, dtype=dtype)

            # conv1: mkldnn conv/deconv in contiguous memory format (nchw)
            # conv2: mkldnn conv/deconv in channels last memory format (nhwc)
            conv1 = conv_module(in_channels=C,
                                out_channels=M,
                                kernel_size=3,
                                stride=2,
                                padding=1,
                                dilation=dilation,
                                bias=bias,
                                groups=groups).to(dtype=dtype)
            conv2 = copy.deepcopy(conv1).to(memory_format=weight_memory_format)
            x1 = x.clone()
            x2 = x.clone().to(memory_format=cl_format)
            if train:
                x1.requires_grad_()
                x2.requires_grad_()
            y1 = conv1(x1)
            y2 = conv2(x2)
            self.assertEqual(y1, y2, atol=prec, rtol=prec)

            if train:
                y1.sum().backward()
                y2.sum().backward()
                self.assertTrue(x2.grad.is_contiguous(memory_format=cl_format))
                self.assertEqual(conv1.weight.grad,
                                 conv2.weight.grad,
                                 atol=1e-3,
                                 rtol=1e-3)
                if bias:
                    self.assertEqual(conv1.bias.grad, conv2.bias.grad, atol=prec, rtol=prec)
                self.assertEqual(x1.grad, x2.grad, atol=prec, rtol=prec)

    @reduced_f32_on_and_off()
    def test_conv_nhwc_fp32(self):
        self._test_conv_deconv_nhwc_base(torch.nn.Conv2d, torch.contiguous_format, dtype=torch.float32)
        self._test_conv_deconv_nhwc_base(torch.nn.Conv2d, torch.channels_last, dtype=torch.float32)
        self._test_conv_deconv_nhwc_base(torch.nn.Conv3d, torch.contiguous_format, dtype=torch.float32)
        self._test_conv_deconv_nhwc_base(torch.nn.Conv3d, torch.channels_last_3d, dtype=torch.float32)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_conv_nhwc_lower_precision(self, dtype):
        # when torch.ops.mkldnn._is_mkldnn_bf16_supported() or torch.ops.mkldnn._is_mkldnn_fp16_supported()
        # returns false, bf16/fp16 CPU conv will fall back to thnn impl
        support_checks = {
            torch.bfloat16: torch.ops.mkldnn._is_mkldnn_bf16_supported,
            torch.float16: torch.ops.mkldnn._is_mkldnn_fp16_supported
        }
        if support_checks[dtype]():
            self._test_conv_deconv_nhwc_base(torch.nn.Conv2d, torch.contiguous_format, dtype=dtype)
            self._test_conv_deconv_nhwc_base(torch.nn.Conv2d, torch.channels_last, dtype=dtype)
            self._test_conv_deconv_nhwc_base(torch.nn.Conv3d, torch.contiguous_format, dtype=dtype)
            self._test_conv_deconv_nhwc_base(torch.nn.Conv3d, torch.channels_last_3d, dtype=dtype)

        # BF16/FP16 fallback implementations are divided into two parts im2col+gemm,
        # and the number of data type conversions in the middle is more than that of onednn's direct conv,
        # resulting in additional accuracy loss.
        precisions = {
            torch.bfloat16: 1e-2,
            torch.float16: 2e-3,
        }
        prec = precisions[dtype]
        with torch.backends.mkldnn.flags(enabled=False):
            self._test_conv_deconv_nhwc_base(torch.nn.Conv2d, torch.contiguous_format, dtype=dtype, prec=prec)
            self._test_conv_deconv_nhwc_base(torch.nn.Conv2d, torch.channels_last, dtype=dtype, prec=prec)
            self._test_conv_deconv_nhwc_base(torch.nn.Conv3d, torch.contiguous_format, dtype=dtype, prec=prec)
            self._test_conv_deconv_nhwc_base(torch.nn.Conv3d, torch.channels_last_3d, dtype=dtype, prec=prec)

    @reduced_f32_on_and_off()
    def test_conv_transpose_nhwc_fp32(self):
        self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose2d, torch.contiguous_format, dtype=torch.float32)
        self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose2d, torch.channels_last, dtype=torch.float32)
        self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose3d, torch.contiguous_format, dtype=torch.float32)
        self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose3d, torch.channels_last_3d, dtype=torch.float32)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_conv_transpose_nhwc_lower_precision(self, dtype):
        # when torch.ops.mkldnn._is_mkldnn_bf16_supported() or torch.ops.mkldnn._is_mkldnn_fp16_supported()
        # returns false, bf16/fp16 CPU conv will fall back to thnn impl
        support_checks = {
            torch.bfloat16: torch.ops.mkldnn._is_mkldnn_bf16_supported,
            torch.float16: torch.ops.mkldnn._is_mkldnn_fp16_supported
        }
        if support_checks[dtype]():
            self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose2d, torch.contiguous_format, dtype=dtype)
            self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose2d, torch.channels_last, dtype=dtype)
            self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose3d, torch.contiguous_format, dtype=dtype)
            self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose3d, torch.channels_last_3d, dtype=dtype)

        # BF16/FP16 fallback implementations are divided into two parts col2im+gemm,
        # and the number of data type conversions in the middle is more than that of onednn's direct conv,
        # resulting in additional accuracy loss.
        precisions = {
            torch.bfloat16: 2e-2,
            torch.float16: 3e-3,
        }
        prec = precisions[dtype]
        with torch.backends.mkldnn.flags(enabled=False):
            self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose2d, torch.contiguous_format, dtype=dtype, prec=prec)
            self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose2d, torch.channels_last, dtype=dtype, prec=prec)
            self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose3d, torch.contiguous_format, dtype=dtype, prec=prec)
            self._test_conv_deconv_nhwc_base(torch.nn.ConvTranspose3d, torch.channels_last_3d, dtype=dtype, prec=prec)

    def _test_conv_transpose_base(self, dim):
        conv_module = {
            1: torch.nn.ConvTranspose1d,
            2: torch.nn.ConvTranspose2d,
            3: torch.nn.ConvTranspose3d
        }
        input_shapes = {1: (55,), 2: (28, 28), 3: (14, 14, 14)}
        options = itertools.product([True, False], [True, False], [1, 2], [1, 4])
        for train, bias, dilation, groups in options:
            N = torch.randint(3, 10, (1,)).item()
            M = torch.randint(1, 3, (1,)).item() * groups
            C = torch.randint(1, 3, (1,)).item() * groups
            x_shape = (N, C) + input_shapes[dim]
            data = torch.randn(x_shape, dtype=torch.float32)
            # conv: mkldnn transpose conv fp32
            # conv_ref: thnn transpose conv fp32
            conv = conv_module[dim](in_channels=C,
                                    out_channels=M,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    dilation=dilation,
                                    bias=bias,
                                    groups=groups).to(dtype=torch.float32)
            x = data.clone()
            x_ref = x.clone()
            if train:
                x.requires_grad_()
                x_ref.requires_grad_()

            conv_ref = copy.deepcopy(conv)
            with torch.backends.mkldnn.flags(enabled=False):
                y_ref = conv_ref(x_ref)
                if train:
                    y_ref.sum().backward()

            y = conv(x)
            if train:
                y.sum().backward()

            if self.precision != 0:
                self.assertEqual(y, y_ref, atol=self.precision, rtol=self.precision)
            else:
                self.assertEqual(y, y_ref)

            if train:
                self.assertEqual(x.grad, x_ref.grad)
                self.assertEqual(conv.weight.grad,
                                 conv_ref.weight.grad,
                                 atol=1e-3,
                                 rtol=1e-3)
                if bias:
                    self.assertEqual(conv.bias.grad, conv_ref.bias.grad)

    @reduced_f32_on_and_off()
    def test_conv_transpose1d(self):
        self._test_conv_transpose_base(dim=1)

    @reduced_f32_on_and_off()
    def test_conv_transpose2d(self):
        self._test_conv_transpose_base(dim=2)

    @reduced_f32_on_and_off()
    def test_conv_transpose3d(self):
        self._test_conv_transpose_base(dim=3)

    def test_conv1d_functional(self):
        input = torch.randn(2, 3, 10).to_mkldnn()
        weight = torch.randn(3, 3, 3).to_mkldnn()
        bias = torch.randn(3).to_mkldnn()
        output = torch.nn.functional.conv1d(input, weight, bias)
        self.assertEqual(output.size(), torch.Size([2, 3, 8]))

    def test_relu(self):
        x = torch.randn((4, 5), dtype=torch.float32) * 10
        x1 = x.clone().requires_grad_()
        x2 = x.clone().to_mkldnn().requires_grad_()
        y1 = torch.relu(x1)
        y2 = torch.relu(x2).to_dense()
        loss1 = y1.sum()
        loss2 = y2.sum()
        loss1.backward()
        loss2.backward()
        self.assertEqual(y1, y2)
        self.assertEqual(x1.grad, x2.grad.to_dense())

    def test_relu_(self):
        x = torch.randn((4, 5), dtype=torch.float32) * 10
        x1 = x.clone().requires_grad_()
        x2 = x.clone().to_mkldnn().requires_grad_()
        y1 = torch.relu_(x1.clone())
        y2 = torch.relu_(x2.clone()).to_dense()
        loss1 = y1.sum()
        loss2 = y2.sum()
        loss1.backward()
        loss2.backward()
        self.assertEqual(y1, y2)
        self.assertEqual(x1.grad, x2.grad.to_dense())

    @unittest.skipIf(IS_WINDOWS, "Limit support for bf16 path")
    def _test_relu_bf16_base(self, name):
        x = torch.randn((4, 5), dtype=torch.float32) * 10
        x_bf16 = x.bfloat16()
        fn = getattr(torch, name)
        if torch.ops.mkldnn._is_mkldnn_bf16_supported():
            y = fn(x.to_mkldnn()).to_dense()
            y_bf16 = fn(x_bf16.to_mkldnn()).to_dense(torch.float32)
            self.assertEqual(y, y_bf16, atol=1e-1, rtol=1e-3)
        else:
            msg = r"bf16 path needs the cpu support avx512bw, avx512vl and avx512dq"
            self.assertRaisesRegex(RuntimeError,
                                   msg,
                                   lambda: fn(x_bf16.to_mkldnn()))

    @unittest.skipIf(IS_WINDOWS, "Limit support for bf16 path")
    def test_relu_bf16(self):
        self._test_relu_bf16_base("relu")

    @unittest.skipIf(IS_WINDOWS, "Limit support for bf16 path")
    def test_relu_inplace_bf16(self):
        self._test_relu_bf16_base("relu_")

    def test_gelu(self):
        m = torch.nn.GELU()
        x = torch.randn((4, 5), dtype=torch.float32) * 10
        x1 = x.clone().requires_grad_()
        x2 = x.clone().to_mkldnn().requires_grad_()
        y1 = m(x1)
        y2 = m(x2).to_dense()
        loss1 = y1.sum()
        loss2 = y2.sum()
        loss1.backward()
        loss2.backward()
        self.assertEqual(y1, y2)
        self.assertEqual(x1.grad, x2.grad.to_dense())

    @unittest.skipIf(IS_WINDOWS, "Limit support for bf16 path")
    def test_gelu_bf16(self):
        m = torch.nn.GELU()
        x = torch.randn((4, 5), dtype=torch.float32) * 10
        x1 = x.clone().to_mkldnn().requires_grad_()
        x2 = x.clone().to_mkldnn(torch.bfloat16).requires_grad_()
        if torch.ops.mkldnn._is_mkldnn_bf16_supported():
            y1 = m(x1).to_dense()
            y2 = m(x2).to_dense()
            loss1 = y1.sum()
            loss2 = y2.sum()
            loss1.backward()
            loss2.backward()
            self.assertEqual(y1, y2.to(torch.float32), atol=1e-1, rtol=0)
            self.assertEqual(x1.grad.to_dense(), x2.grad.to_dense(torch.float32), atol=1e-2, rtol=0)
        else:
            msg = r"bf16 path needs the cpu support avx512bw, avx512vl and avx512dq"
            self.assertRaisesRegex(RuntimeError,
                                   msg,
                                   lambda: m(x2))

    def _test_prelu_base(self, size, num_channels):
        x = torch.randn(size, dtype=torch.float32)
        x1 = x.clone().requires_grad_()
        x2 = x.clone().to_mkldnn().requires_grad_()
        x3 = x.clone().to_mkldnn().requires_grad_()
        m1 = torch.nn.PReLU(num_channels)
        m2 = mkldnn_utils.to_mkldnn(copy.deepcopy(m1))
        m3 = copy.deepcopy(m1)
        y1 = m1(x1)
        y2 = m2(x2).to_dense()
        y3 = m3(x3).to_dense()  # Only convert data to mkldnn, weight is Aten tensor
        loss1 = y1.sum()
        loss1.backward()
        loss2 = y2.sum()
        loss2.backward()
        loss3 = y3.sum()
        loss3.backward()
        self.assertEqual(y1, y2)
        self.assertEqual(y1, y3)
        self.assertEqual(x1.grad, x2.grad.to_dense())
        self.assertEqual(x1.grad, x3.grad.to_dense())

    def test_prelu(self):
        self._test_prelu_base(torch.Size([16]), 1)
        self._test_prelu_base(torch.Size([16, 64]), 1)
        self._test_prelu_base(torch.Size([16, 64]), 64)
        self._test_prelu_base(torch.Size([16, 64, 112]), 1)
        self._test_prelu_base(torch.Size([16, 64, 112]), 64)
        self._test_prelu_base(torch.Size([16, 64, 112, 112]), 1)
        self._test_prelu_base(torch.Size([16, 64, 112, 112]), 64)
        self._test_prelu_base(torch.Size([16, 64, 112, 112, 1]), 1)
        self._test_prelu_base(torch.Size([16, 64, 112, 112, 1]), 64)

    @unittest.skipIf(IS_WINDOWS, "Limit support for bf16 path")
    def _test_prelu_bf16_base(self, size, num_channels):
        if torch.ops.mkldnn._is_mkldnn_bf16_supported():
            x = torch.randn(size, dtype=torch.float32)
            x_fp32 = x.clone().to_mkldnn().requires_grad_()
            x_bf16 = x.clone().to_mkldnn(torch.bfloat16).requires_grad_()
            m = mkldnn_utils.to_mkldnn(torch.nn.PReLU())
            m_bf16 = mkldnn_utils.to_mkldnn(torch.nn.PReLU(), torch.bfloat16)

            y = m(x_fp32).to_dense()
            y_bf16 = m_bf16(x_bf16).to_dense()
            self.assertEqual(y, y_bf16.to(torch.float32), atol=1e-1, rtol=1e-3)

            loss = y.sum()
            loss.backward()
            loss_bf16 = y_bf16.sum()
            loss_bf16.backward()
            self.assertEqual(x_fp32.grad.to_dense(), x_bf16.grad.to_dense(torch.float32))
        else:
            x_bf16 = torch.randn(size, dtype=torch.bfloat16).requires_grad_()
            m_bf16 = mkldnn_utils.to_mkldnn(torch.nn.PReLU(), torch.bfloat16)
            msg = r"bf16 path needs the cpu support avx512bw, avx512vl and avx512dq"
            self.assertRaisesRegex(RuntimeError,
                                   msg,
                                   lambda: m_bf16(x_bf16))

    def test_prelu_bf16(self):
        self._test_prelu_bf16_base(torch.Size([16]), 1)
        self._test_prelu_bf16_base(torch.Size([16, 64]), 1)
        self._test_prelu_bf16_base(torch.Size([16, 64]), 64)
        self._test_prelu_bf16_base(torch.Size([16, 64, 112]), 1)
        self._test_prelu_bf16_base(torch.Size([16, 64, 112]), 64)
        self._test_prelu_bf16_base(torch.Size([16, 64, 112, 112, 1]), 1)
        self._test_prelu_bf16_base(torch.Size([16, 64, 112, 112, 1]), 64)

    def _test_max_pool_base(self, dim, input):
        pool_module = {2: torch.nn.MaxPool2d, 3: torch.nn.MaxPool3d}
        for stride in [1, 2, 3]:
            for ceil_mode in [False, True]:
                max_pool = pool_module[dim](
                    kernel_size=3 if not ceil_mode else 7,
                    stride=stride,
                    padding=1,
                    ceil_mode=ceil_mode)

                x1 = input.clone().requires_grad_()
                x2 = input.clone().to_mkldnn().requires_grad_()
                y1 = max_pool(x1)
                y2 = max_pool(x2).to_dense()
                loss1 = y1.sum()
                loss2 = y2.sum()
                loss1.backward()
                loss2.backward()
                self.assertEqual(y1, y2)
                self.assertEqual(x1.grad, x2.grad.to_dense())

    def test_max_pool2d(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        for H, W in [(64, 64), (35, 39), (16, 19), [7, 8]]:
            x = torch.randn(N, C, H, W, dtype=torch.float32) * 10
            self._test_max_pool_base(dim=2, input=x)

    def test_max_pool3d(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        for D, H, W in [(64, 64, 64), (35, 39, 35), (16, 19, 20), [7, 8, 9]]:
            x = torch.randn(N, C, D, H, W, dtype=torch.float32) * 10
            self._test_max_pool_base(dim=3, input=x)

    @unittest.skipIf(IS_WINDOWS, "Limit support for bf16 path")
    def _test_max_pool_bf16_base(self, dim, input):
        pool_module = {2: torch.nn.MaxPool2d, 3: torch.nn.MaxPool3d}
        x_bf16 = input.bfloat16()
        for stride in [1, 2, 3]:
            for ceil_mode in [False, True]:
                max_pool = pool_module[dim](
                    kernel_size=3 if not ceil_mode else 7,
                    stride=stride,
                    padding=1,
                    ceil_mode=ceil_mode)

                if torch.ops.mkldnn._is_mkldnn_bf16_supported():
                    y = max_pool(input.to_mkldnn()).to_dense()
                    y_bf16 = max_pool(x_bf16.to_mkldnn()).to_dense(torch.float32)
                    self.assertEqual(y, y_bf16, atol=0.1, rtol=1e-3)
                else:
                    msg = f"mkldnn_max_pool{dim:d}d: bf16 path needs the cpu support avx512bw, avx512vl and avx512dq"
                    self.assertRaisesRegex(RuntimeError,
                                           msg,
                                           lambda: max_pool(x_bf16.to_mkldnn()))

    def test_max_pool2d_bf16(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        for H, W in [(64, 64), (35, 39), (16, 19), [7, 8]]:
            x = torch.randn(N, C, H, W, dtype=torch.float32) * 10
            self._test_max_pool_bf16_base(dim=2, input=x)

    def test_max_pool3d_bf16(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        for D, H, W in [(64, 64, 64), (35, 39, 35), (16, 19, 20), [7, 8, 9]]:
            x = torch.randn(N, C, D, H, W, dtype=torch.float32) * 10
            self._test_max_pool_bf16_base(dim=3, input=x)

    def test_max_pool2d_stride_none(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()

        for H, W in [(64, 64), (35, 39), (16, 19), [7, 8]]:
            x = torch.randn(N, C, H, W, dtype=torch.float32) * 10
            for ceil_mode in [False, True]:
                y1 = F.max_pool2d(
                    x,
                    kernel_size=3 if not ceil_mode else 7,
                    stride=None,
                    padding=1,
                    ceil_mode=ceil_mode)

                y2 = F.max_pool2d(
                    x.to_mkldnn(),
                    kernel_size=3 if not ceil_mode else 7,
                    stride=None,
                    padding=1,
                    ceil_mode=ceil_mode)

                self.assertEqual(y1, y2.to_dense())

    # https://github.com/pytorch/pytorch/issues/127111
    @xfailIfTorchDynamo
    def test_max_pool_unsupported(self):
        # OneDNN not support dilation max_pooling, will be avilabled in v2.0.
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()

        # 2d dilation case
        x = torch.randn(N, C, 7, 7, dtype=torch.float32).to_mkldnn()
        max_pool2d = torch.nn.MaxPool2d(
            kernel_size=3,
            stride=3,
            padding=1,
            dilation=2)
        self.assertRaisesRegex(RuntimeError,
                               'mkldnn_max_pool2d does not support dilation case',
                               lambda: max_pool2d(x))

        # 3d dilation case
        x = torch.randn(N, C, 7, 7, 7, dtype=torch.float32).to_mkldnn()
        max_pool3d = torch.nn.MaxPool3d(
            kernel_size=3,
            stride=3,
            padding=1,
            dilation=2)
        self.assertRaisesRegex(RuntimeError,
                               'mkldnn_max_pool3d does not support dilation case',
                               lambda: max_pool3d(x))

    def _test_avg_pool_base(self, dim, input):
        avg_module = {2: torch.nn.AvgPool2d, 3: torch.nn.AvgPool3d}
        for count_include_pad in [True, False]:
            avg_pool = avg_module[dim](
                kernel_size=3,
                stride=2,
                padding=1,
                count_include_pad=count_include_pad)

            x1 = input.clone().requires_grad_()
            x2 = input.clone().to_mkldnn().requires_grad_()
            y1 = avg_pool(x1)
            y2 = avg_pool(x2).to_dense()
            loss1 = y1.sum()
            loss2 = y2.sum()
            loss1.backward()
            loss2.backward()
            self.assertEqual(y1, y2)
            self.assertEqual(x1.grad, x2.grad.to_dense())

    def test_avg_pool2d(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        x = torch.randn(N, C, 64, 64, dtype=torch.float32) * 10
        self._test_avg_pool_base(dim=2, input=x)

    def test_avg_pool3d(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        x = torch.randn(N, C, 64, 64, 64, dtype=torch.float32) * 10
        self._test_avg_pool_base(dim=3, input=x)

    @unittest.skipIf(IS_WINDOWS, "Limit support for bf16 path")
    def _test_avg_pool_bf16_base(self, dim, input):
        avg_module = {2: torch.nn.AvgPool2d, 3: torch.nn.AvgPool3d}
        x_bf16 = input.bfloat16()
        for count_include_pad in [True, False]:
            avg_pool = avg_module[dim](
                kernel_size=3,
                stride=2,
                padding=1,
                count_include_pad=count_include_pad)
            if torch.ops.mkldnn._is_mkldnn_bf16_supported():
                y = avg_pool(input.to_mkldnn()).to_dense()
                y_bf16 = avg_pool(x_bf16.to_mkldnn()).to_dense(torch.float)
                self.assertEqual(y, y_bf16, atol=1e-1, rtol=1e-3)
            else:
                msg = f"mkldnn_avg_pool{dim:d}d: bf16 path needs the cpu support avx512bw, avx512vl and avx512dq"
                self.assertRaisesRegex(RuntimeError,
                                       msg,
                                       lambda: avg_pool(x_bf16.to_mkldnn()))

    def test_avg_pool2d_bf16(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        x = torch.randn(N, C, 64, 64, dtype=torch.float32) * 10
        self._test_avg_pool_bf16_base(dim=2, input=x)

    def test_avg_pool3d_bf16(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        x = torch.randn(N, C, 64, 64, 64, dtype=torch.float32) * 10
        self._test_avg_pool_bf16_base(dim=3, input=x)

    def test_avg_pool2d_stride_none(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        x = torch.randn(N, C, 64, 64, dtype=torch.float32) * 10

        for count_include_pad in [True, False]:
            y1 = F.avg_pool2d(
                x,
                kernel_size=3,
                stride=None,
                padding=1,
                count_include_pad=count_include_pad)
            y2 = F.avg_pool2d(
                x.to_mkldnn(),
                kernel_size=3,
                stride=None,
                padding=1,
                count_include_pad=count_include_pad)

            self.assertEqual(y1, y2.to_dense())

    def test_adaptive_avg_pool2d(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        x = torch.randn(N, C, 224, 224, dtype=torch.float32) * 100

        adaptive_avg_pool2d = torch.nn.AdaptiveAvgPool2d(7)
        x1 = x.clone().requires_grad_()
        x2 = x.clone().to_mkldnn().requires_grad_()
        y1 = adaptive_avg_pool2d(x1)
        y2 = adaptive_avg_pool2d(x2).to_dense()

        loss1 = y1.sum()
        loss2 = y2.sum()
        loss1.backward()
        loss2.backward()

        self.assertEqual(y1, y2)
        self.assertEqual(x1.grad, x2.grad.to_dense())

    @unittest.skipIf(IS_WINDOWS, "Limit support for bf16 path")
    def test_adaptive_avg_pool2d_bf16(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 10, (1,)).item()
        x = torch.randn(N, C, 224, 224, dtype=torch.float32) * 100

        x_bf16 = x.bfloat16()
        adaptive_avg_pool2d = torch.nn.AdaptiveAvgPool2d(7)

        if torch.ops.mkldnn._is_mkldnn_bf16_supported():
            y = adaptive_avg_pool2d(x.to_mkldnn()).to_dense()
            y_bf16 = adaptive_avg_pool2d(x.to_mkldnn()).to_dense(torch.float32)
            self.assertEqual(y, y_bf16, atol=1e-1, rtol=1e-3)
        else:
            msg = "mkldnn_adaptive_avg_pool2d: bf16 path needs the cpu support avx512bw, avx512vl and avx512dq"
            self.assertRaisesRegex(RuntimeError,
                                   msg,
                                   lambda: adaptive_avg_pool2d(x_bf16.to_mkldnn()))

    def _test_batch_norm_base(self, dim, channels, input):
        bn_module = {2 : torch.nn.BatchNorm2d, 3 : torch.nn.BatchNorm3d}
        bn = bn_module[dim](channels).float().train(False)
        mkldnn_bn = mkldnn_utils.to_mkldnn(copy.deepcopy(bn))
        self.assertEqual(
            bn(input),
            mkldnn_bn(input.to_mkldnn()).to_dense())


    def _test_batch_norm_train_base(self, dim, channels, input):
        # TODO: support 3d batchnorm training.
        bn_module = {2 : torch.nn.BatchNorm2d}
        # TODO: support none affine.
        options = itertools.product([True], [True, False])
        for affine, track_running_stats in options:
            bn = bn_module[dim](
                num_features=channels,
                affine=affine,
                track_running_stats=track_running_stats).float().train(True)
            mkldnn_bn = copy.deepcopy(bn)
            x1 = input.clone().requires_grad_()
            x2 = input.clone().to_mkldnn().requires_grad_()
            y1 = bn(x1)
            y2 = mkldnn_bn(x2).to_dense()
            loss1 = y1.sum()
            loss2 = y2.sum()
            loss1.backward()
            loss2.backward()
            self.assertEqual(y1, y2)
            self.assertEqual(x1.grad, x2.grad.to_dense())
            self.assertEqual(bn.weight.grad, mkldnn_bn.weight.grad, rtol=1e-3, atol=1e-3)
            if track_running_stats:
                self.assertEqual(bn.running_mean, mkldnn_bn.running_mean)
                self.assertEqual(bn.running_var, mkldnn_bn.running_var, rtol=1e-5, atol=1e-5)

    def test_batch_norm_2d(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 100, (1,)).item()
        x = torch.randn(N, C, 35, 45, dtype=torch.float32) * 10
        self._test_batch_norm_base(dim=2, channels=C, input=x)
        self._test_batch_norm_train_base(dim=2, channels=C, input=x)

    def test_batch_norm_3d(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 100, (1,)).item()
        x = torch.randn(N, C, 30, 30, 30, dtype=torch.float32) * 10
        self._test_batch_norm_base(dim=3, channels=C, input=x)

    @unittest.skipIf(IS_WINDOWS, "Limit support for bf16 path")
    def _test_batch_norm_bf16_base(self, dim, channels, input):
        bn_module = {2 : torch.nn.BatchNorm2d, 3 : torch.nn.BatchNorm3d}
        x_bf16 = input.bfloat16()
        # TODO: support training
        for train in [False]:
            bn = bn_module[dim](channels).float().train(train)
            mkldnn_bn = mkldnn_utils.to_mkldnn(copy.deepcopy(bn))  # noqa: F841
            if torch.ops.mkldnn._is_mkldnn_bf16_supported():
                y = bn(input.to_mkldnn().to_dense())
                y_bf16 = bn(input.to_mkldnn().to_dense(torch.float))
                self.assertEqual(y, y_bf16, atol=1e-1, rtol=1e-3)
            else:
                msg = "mkldnn_batch_norm: bf16 path needs the cpu support avx512bw, avx512vl and avx512dq"
                self.assertRaisesRegex(RuntimeError,
                                       msg,
                                       lambda: bn(x_bf16.to_mkldnn()))

    def test_batch_norm_2d_bf16(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 100, (1,)).item()
        x = torch.randn(N, C, 35, 45, dtype=torch.float32) * 10
        self._test_batch_norm_bf16_base(dim=2, channels=C, input=x)

    def test_batch_norm_3d_bf16(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 100, (1,)).item()
        x = torch.randn(N, C, 30, 30, 30, dtype=torch.float32) * 10
        self._test_batch_norm_bf16_base(dim=3, channels=C, input=x)

    def test_add(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 100, (1,)).item()
        alpha = torch.randn(1, dtype=torch.float32).item()

        x = torch.randn(N, C, 35, 45, dtype=torch.float32) * 10
        y = torch.randn(N, C, 35, 45, dtype=torch.float32) * 10
        mx = x.to_mkldnn()
        my = y.to_mkldnn()

        # add
        self.assertEqual(
            x + y,
            (mx + my).to_dense())

        self.assertEqual(
            torch.add(x, y, alpha=alpha),
            torch.add(mx, my, alpha=alpha).to_dense())

        # add_
        x += y
        mx += my
        self.assertEqual(x, mx.to_dense())

        # add_out
        out = x.clone()
        mkldnn_out = out.to_mkldnn()
        torch.add(x, y, alpha=alpha, out=out)
        torch.add(mx, my, alpha=alpha, out=mkldnn_out)
        self.assertEqual(out, mkldnn_out.to_dense())

        # add_out inplace case: first input
        torch.add(x, y, alpha=alpha, out=x)
        torch.add(mx, my, alpha=alpha, out=mx)
        self.assertEqual(x, mx.to_dense())

        # add_out inplace case: second input
        torch.add(x, y, alpha=alpha, out=y)
        torch.add(mx, my, alpha=alpha, out=my)
        self.assertEqual(y, my.to_dense())

    def test_mul(self):
        N = torch.randint(3, 10, (1,)).item()
        C = torch.randint(3, 100, (1,)).item()
        value = torch.randn(1, dtype=torch.float32).item()

        x = torch.randn(N, C, 35, 45, dtype=torch.float32) * 10
        y = torch.randn(N, C, 35, 45, dtype=torch.float32) * 10
        mx = x.to_mkldnn()
        my = y.to_mkldnn()

        # mul
        self.assertEqual(
            x * y,
            (mx * my).to_dense())

        self.assertEqual(
            x * value,
            (mx * value).to_dense())

        self.assertEqual(
            torch.mul(x, y),
            torch.mul(mx, my).to_dense())

        self.assertEqual(
            torch.mul(x, value),
            torch.mul(mx, value).to_dense())

        # mul_
        x *= y
        mx *= my
        self.assertEqual(x, mx.to_dense())

        x *= value
        mx *= value
        self.assertEqual(x, mx.to_dense())

        # mul_out
        out = x.clone()
        mkldnn_out = out.to_mkldnn()
        torch.mul(x, y, out=out)
        torch.mul(mx, my, out=mkldnn_out)
        self.assertEqual(out, mkldnn_out.to_dense())

        out = x.clone()
        mkldnn_out = out.to_mkldnn()
        torch.mul(x, value, out=out)
        torch.mul(mx, value, out=mkldnn_out)
        self.assertEqual(out, mkldnn_out.to_dense())

    def test_0_dimension_tensor(self):
        x = torch.rand([20, 20, 1, 1], dtype=torch.float)
        y = torch.rand([20, 20, 0, 1], dtype=torch.float)

        # unary ops work without modification
        out_relu = torch.relu(y)
        out_relu_mkldnn = torch.relu(y.to_mkldnn()).to_dense()
        self.assertEqual(out_relu, out_relu_mkldnn)

        out_mul = x * y
        out_mul_mkldnn = (x.to_mkldnn() * y.to_mkldnn()).to_dense()
        self.assertEqual(out_mul, out_mul_mkldnn)

        out_add = x + y
        out_add_mkldnn = (x.to_mkldnn() + y.to_mkldnn()).to_dense()
        self.assertEqual(out_add, out_add_mkldnn)

        x.requires_grad_(True)
        y.requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError, "0-dimension Tensor in training"):
            x.to_mkldnn() + y.to_mkldnn()

        with self.assertRaisesRegex(RuntimeError, "must match"):
            torch.rand([5]).to_mkldnn() + torch.rand([0]).to_mkldnn()

        C = 7
        m = torch.nn.Conv2d(C, C, 3)
        x = torch.randn(0, C, C, 8, dtype=torch.float)
        out_eager = m(x)
        out_mkldnn = mkldnn_utils.to_mkldnn(m)(x)
        self.assertEqual(out_eager, out_mkldnn)

    # https://github.com/pytorch/pytorch/issues/127111
    @xfailIfTorchDynamo
    def test_view(self):
        x = torch.randn(3, 4, 5, dtype=torch.float32).to_mkldnn()
        self.assertRaisesRegex(RuntimeError,
                               "Change to use reshape",
                               lambda: x.view(x.size(0), -1))

    def test_reshape(self):
        x = torch.randn(3, 4, 5, dtype=torch.float32) * 10
        size = (x.size(0), -1)

        self.assertEqual(
            x.reshape(size),
            x.to_mkldnn().reshape(size).to_dense(),
        )
        # test whether share same memory for plain format tensor
        y = x.to_mkldnn()
        z = y.reshape(size).add_(y.reshape(size))
        self.assertEqual(
            y.reshape(size).to_dense(),
            z.to_dense(),
        )

    def test_reshape_blocked_format(self):
        # construct an mkldnn blocked tensor with mkldnn conv2d
        C = 7
        m = mkldnn_utils.to_mkldnn(torch.nn.Conv2d(C, C, 3))
        x = torch.randn(1, C, 8, 8).to_mkldnn()

        # mkldnn tensor w/ blocked format
        y_block = m(x)
        # aten tensor w/ plain format
        y_plain = y_block.to_dense()

        y_block_reshape = y_block.reshape(C, -1)
        y_plain_reshape = y_plain.reshape(C, -1)

        self.assertEqual(y_plain_reshape, y_block_reshape.to_dense())

    def test_reshape_backward(self):
        x = torch.randn(3, 4, 5, dtype=torch.float32) * 10
        size = (x.size(0), -1)

        x1 = x.clone().requires_grad_()
        x2 = x.clone().to_mkldnn().requires_grad_()
        in_features = 20
        out_features = torch.randint(3, 100, (1,)).item()
        linear = torch.nn.Linear(in_features, out_features).float()

        y1 = linear(x1.reshape(size)).sum()
        y2 = linear(x2.reshape(size).to_dense()).sum()
        y1.backward()
        y2.backward()
        self.assertEqual(x1.grad, x2.grad.to_dense())

    def test_clone(self):
        x = torch.randn(4, 5, dtype=torch.float32) * 10
        self.assertEqual(
            x.clone(),
            x.to_mkldnn().clone().to_dense(),
        )
        # test whether share same memory
        y = x.to_mkldnn()
        z = y.clone().add_(y)
        self.assertNotEqual(
            y.to_dense(),
            z.to_dense(),
        )

    def test_transpose(self):
        x = torch.randn(3, 4, 5, dtype=torch.float32) * 10
        for dim1 in range(x.ndim):
            for dim2 in range(x.ndim):
                self.assertEqual(
                    x.transpose(dim1, dim2),
                    x.to_mkldnn().transpose(dim1, dim2).to_dense(),
                )

    def test_transpose_invalid_dime(self):
        x = torch.randn(3, 4, 5, dtype=torch.float32).to_mkldnn()
        with self.assertRaisesRegex(IndexError, "Dimension out of range"):
            torch._mkldnn_transpose(x, 0, 12)

    def test_linear_non_contiguous_weight(self):
        in_features = torch.randint(3, 10, (1,)).item()
        out_features = torch.randint(3, 100, (1,)).item()
        x = torch.randn(3, in_features, dtype=torch.float32) * 10
        w = torch.randn(in_features, out_features, dtype=torch.float32)
        for bias in [True, False]:
            x1 = x.clone().requires_grad_()
            x2 = x.clone().to_mkldnn().requires_grad_()
            linear = torch.nn.Linear(in_features, out_features).float()
            linear.weight = torch.nn.Parameter(w.t())
            mkldnn_linear = copy.deepcopy(linear)
            y1 = linear(x1).sum()
            y2 = mkldnn_linear(x2).to_dense().sum()
            y1.backward()
            y2.backward()
            self.assertEqual(x1.grad, x2.grad.to_dense())
            self.assertEqual(linear.weight.grad, mkldnn_linear.weight.grad)
            if bias:
                self.assertEqual(linear.bias.grad, mkldnn_linear.bias.grad)

    def test_linear(self):
        in_features = torch.randint(3, 10, (1,)).item()
        out_features = torch.randint(3, 100, (1,)).item()
        x = torch.randn(3, in_features, dtype=torch.float32) * 10

        for bias in [True, False]:
            linear = torch.nn.Linear(in_features, out_features, bias=bias).float()
            mkldnn_linear = mkldnn_utils.to_mkldnn(copy.deepcopy(linear))
            self.assertEqual(
                linear(x),
                mkldnn_linear(x.to_mkldnn()).to_dense())


    def test_linear_backward(self):
        in_features = torch.randint(3, 10, (1,)).item()
        out_features = torch.randint(3, 100, (1,)).item()
        x = torch.randn(3, in_features, dtype=torch.float32) * 10
        for bias in [True, False]:
            x1 = x.clone().requires_grad_()
            x2 = x.clone().to_mkldnn().requires_grad_()
            linear = torch.nn.Linear(in_features, out_features).float()
            mkldnn_linear = copy.deepcopy(linear)
            y1 = linear(x1).sum()
            y2 = mkldnn_linear(x2).to_dense().sum()
            y1.backward()
            y2.backward()
            self.assertEqual(x1.grad, x2.grad.to_dense())
            self.assertEqual(linear.weight.grad, mkldnn_linear.weight.grad)
            if bias:
                self.assertEqual(linear.bias.grad, mkldnn_linear.bias.grad)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_linear_lowp(self, dtype):
        in_features = torch.randint(3, 10, (1,)).item()
        out_features = torch.randint(3, 100, (1,)).item()
        x = torch.randn(3, in_features, dtype=torch.float32) * 10
        x_lowp = x.to(dtype=dtype)

        for bias in [True, False]:
            linear = torch.nn.Linear(in_features, out_features, bias=bias).float()
            mkldnn_linear = mkldnn_utils.to_mkldnn(copy.deepcopy(linear))
            mkldnn_linear_lowp = mkldnn_utils.to_mkldnn(
                copy.deepcopy(linear), dtype
            )
            lowp_support = {
                torch.bfloat16: torch.ops.mkldnn._is_mkldnn_bf16_supported,
                torch.half: torch.ops.mkldnn._is_mkldnn_fp16_supported,
            }
            if lowp_support[dtype]():
                y = mkldnn_linear(x.to_mkldnn()).to_dense()
                y_lowp = mkldnn_linear_lowp(x_lowp.to_mkldnn()).to_dense(
                    torch.float32
                )
                if dtype == torch.bfloat16:
                    self.assertEqual(y, y_lowp, atol=1e-1, rtol=1e-3)
                else:
                    self.assertEqual(y, y_lowp, atol=5e-3, rtol=1e-3)
            else:
                msg = {
                    torch.bfloat16: r"bf16 path needs the cpu support avx_ne_convert or avx512bw, avx512vl and avx512dq",
                    torch.half: r"fp16 path needs the cpu support avx_ne_convert or avx512_fp16",
                }
                self.assertRaisesRegex(
                    RuntimeError,
                    msg[dtype],
                    lambda: mkldnn_linear_lowp(x_lowp.to_mkldnn()),
                )

    def test_softmax(self):
        x = torch.randn(3, 4, 5, dtype=torch.float32) * 10
        for dim in range(x.ndim):
            softmax = torch.nn.Softmax(dim=dim)
            self.assertEqual(
                softmax(x),
                softmax(x.to_mkldnn()).to_dense())

    def test_sigmoid(self):
        x = torch.randn(4, 5, dtype=torch.float32) * 10
        mkldnn_x = x.to_mkldnn()
        self.assertEqual(
            torch.sigmoid(x),
            torch.sigmoid(mkldnn_x).to_dense(),
        )
        # inplace
        torch.sigmoid_(x)
        torch.sigmoid_(mkldnn_x)
        self.assertEqual(x, mkldnn_x.to_dense())

    def test_tanh(self):
        x = torch.randn(4, 5, dtype=torch.float32) * 10
        mkldnn_x = x.to_mkldnn()
        self.assertEqual(
            torch.tanh(x),
            torch.tanh(mkldnn_x).to_dense(),
        )
        # inplace
        torch.tanh_(x)
        torch.tanh_(mkldnn_x)
        self.assertEqual(x, mkldnn_x.to_dense())



    def test_set_data_tensorimpl_type(self):
        # Dense tensor has impl of type `TensorImpl`, while MKL-DNN tensor has impl
        # of type `OpaqueTensorImpl<IDeepTensorWrapperPtr>`.
        x = torch.randn((1, 2), dtype=torch.float, device=torch.device('cpu'))
        x_mkldnn = x.to_mkldnn()
        with self.assertRaisesRegex(RuntimeError, 'incompatible tensor type'):
            x.data = x_mkldnn

    def test_empty(self):
        x1 = torch.empty(4, 5, 2, 3, dtype=torch.float32)
        x2 = torch.empty(4, 5, 2, 3, dtype=torch.float32, layout=torch._mkldnn)
        self.assertEqual(x1.size(), x2.to_dense().size())
        self.assertEqual(x1.dtype, x2.to_dense().dtype)

    @parametrize("dtype", types + [torch.int8, torch.uint8])
    @parametrize("shape", [(0,), (1,), (63,), (64,), (65,), (4, 5), (2, 17, 3, 3), (16385,)])
    def test_zero_(self, dtype, shape):
        x = torch.full(shape, 1, dtype=dtype)
        mkldnn_x = x.to_mkldnn()
        self.assertIs(mkldnn_x.zero_(), mkldnn_x)
        self.assertTrue(mkldnn_x.is_mkldnn)
        self.assertEqual(mkldnn_x.dtype, dtype)
        self.assertEqual(mkldnn_x.to_dense(), torch.zeros_like(x))

    @parametrize("dtype", types)
    def test_zero_padded_weights(self, dtype):
        lowp_support = {
            torch.bfloat16: torch.ops.mkldnn._is_mkldnn_bf16_supported,
            torch.half: torch.ops.mkldnn._is_mkldnn_fp16_supported,
        }
        if dtype in lowp_support and not lowp_support[dtype]():
            self.skipTest("CPU does not support this low-precision weight reorder")

        weight = torch.ones(17, 17, 3, 3, dtype=dtype)
        packed = torch._C._nn.mkldnn_reorder_conv2d_weight(
            weight.to_mkldnn(), (1, 1), (1, 1), (1, 1), 1,
        )
        if torch.ops.mkldnn._nbytes(packed) == weight.numel() * weight.element_size():
            self.skipTest("Selected oneDNN weight format does not use padding")

        self.assertIs(packed.zero_(), packed)
        self.assertEqual(packed.to_dense(), torch.zeros_like(weight))

    def test_is_mkldnn(self):
        x = torch.randn(1, dtype=torch.float32)
        self.assertFalse(x.is_mkldnn)
        self.assertTrue(x.to_mkldnn().is_mkldnn)

    # legacy constructor/new doesn't support mkldnn tensors
    @skipIfTorchDynamo("https://github.com/pytorch/torchdynamo/issues/1992")
    def test_legacy_new_failure(self):
        x = torch.randn(1, dtype=torch.float32)
        x_mkldnn = x.to_mkldnn()
        self.assertRaises(RuntimeError, lambda: x_mkldnn.new(device='cpu'))
        self.assertRaises(RuntimeError, lambda: x_mkldnn.new(x.storage()))
        self.assertRaises(RuntimeError, lambda: x_mkldnn.new(x))
        self.assertRaises(RuntimeError, lambda: x_mkldnn.new(torch.Size([2, 3])))
        self.assertRaises(RuntimeError, lambda: x_mkldnn.new([6]))


    def _test_imagenet_model(self, model):
        model = model.train(False).float()
        mkldnn_model = mkldnn_utils.to_mkldnn(copy.deepcopy(model))
        x = torch.randn(1, 3, 224, 224, dtype=torch.float32)
        with torch.no_grad():
            self.assertEqual(
                model(x),
                mkldnn_model(x.to_mkldnn()).to_dense(),
            )

    @skipIfNoTorchVision
    def test_resnet18(self):
        model = torchvision.models.resnet.resnet18(weights=None)
        self._test_imagenet_model(model)

    @skipIfNoTorchVision
    def test_resnext50_32x4d(self):
        model = torchvision.models.resnet.resnext50_32x4d(weights=None)
        self._test_imagenet_model(model)

    def _lstm_params_list(self):
        params_dict = {
            "input_size": [1, 5],
            "hidden_size": [5, 16],
            "num_layers": [1, 3],
            "bidirectional": [False, True],
            "bias": [False, True],
            "batch_first": [False, True],
            "dropout": [0, 0.4, 0.7, 1],
            "batch_size": [1, 2],
            "seq_len": [1, 3],
            "training": [False, True]
        }

        params_list = list(params_dict.values())
        return params_list

    def _cast_dtype(self, input, dtype):
        if dtype == torch.bfloat16:
            input = input.to(torch.bfloat16)
        elif dtype == torch.half:
            input = input.to(torch.half)
        return input

    def test_lstm(self):
        seed = 2023
        torch.manual_seed(seed)

        params_list = self._lstm_params_list()
        for dtype in types:
            bf16 = dtype == torch.bfloat16
            fp16 = dtype == torch.half
            rtol = 1.3e-6
            atol = 1e-5

            if bf16:
                rtol = 0.02
                atol = 0.02
            if fp16:
                rtol = 1e-3
                atol = 1e-3
            for input_size, hidden_size, num_layers, bidirectional, bias, batch_first, dropout, batch_size, seq_len, training \
                    in itertools.product(*params_list):
                num_directions = 2 if bidirectional else 1
                if batch_first:
                    input = torch.randn(batch_size, seq_len, input_size, dtype=torch.float32)
                else:
                    input = torch.randn(seq_len, batch_size, input_size, dtype=torch.float32)
                h = torch.randn(num_layers * num_directions, batch_size, hidden_size, dtype=torch.float32)
                c = torch.randn(num_layers * num_directions, batch_size, hidden_size, dtype=torch.float32)
                if fp16:
                    # TODO add training support when oneDNN support lstm FP16 training
                    training = False
                model = torch.nn.LSTM(input_size, hidden_size, num_layers, bidirectional=bidirectional,
                                      bias=bias, dropout=dropout, batch_first=batch_first).float()
                model.train() if training else model.eval()
                input1 = input.clone().requires_grad_(training)
                input2 = input.clone().requires_grad_(training)

                h1 = h.clone().requires_grad_(training)
                h2 = h.clone().requires_grad_(training)
                c1 = c.clone().requires_grad_(training)
                c2 = c.clone().requires_grad_(training)

                model1 = copy.deepcopy(model)
                model2 = copy.deepcopy(model)
                with torch.no_grad() if not training else nullcontext():
                    with torch.backends.mkldnn.flags(enabled=False):
                        torch.manual_seed(seed)
                        output1, (hn1, cn1) = self._cast_dtype(model1, dtype)(
                            self._cast_dtype(input1, dtype),
                            (
                                self._cast_dtype(h1, dtype),
                                self._cast_dtype(c1, dtype),
                            ),
                        )

                    torch.manual_seed(seed)
                    output2, (hn2, cn2) = self._cast_dtype(model2, dtype)(
                        self._cast_dtype(input2, dtype),
                        (
                            self._cast_dtype(h2, dtype),
                            self._cast_dtype(c2, dtype),
                        ),
                    )
                    self.assertEqual(output1, output2, rtol=rtol, atol=atol)
                    self.assertEqual(hn1, hn2, rtol=rtol, atol=atol)
                    self.assertEqual(cn1, cn2, rtol=rtol, atol=atol)

                    if training:
                        with torch.backends.mkldnn.flags(enabled=False):
                            torch.manual_seed(seed)
                            output1.sum().backward(retain_graph=True)

                        torch.manual_seed(seed)
                        output2.sum().backward(retain_graph=True)

                        self.assertEqual(input1.grad, input2.grad, rtol=rtol, atol=atol)
                        for name, para in model1.named_parameters():
                            self.assertEqual(para, getattr(model2, name))
                            self.assertEqual(
                                para.grad,
                                getattr(model2, name).grad,
                                rtol=rtol,
                                atol=atol,
                            )

                        with torch.backends.mkldnn.flags(enabled=False):
                            torch.manual_seed(seed)
                            hn1.sum().backward(retain_graph=True)
                        torch.manual_seed(seed)
                        hn2.sum().backward(retain_graph=True)
                        self.assertEqual(h1.grad, h2.grad, rtol=rtol, atol=atol)

                        with torch.backends.mkldnn.flags(enabled=False):
                            torch.manual_seed(seed)
                            cn1.sum().backward(retain_graph=True)
                        torch.manual_seed(seed)
                        cn2.sum().backward(retain_graph=True)
                        self.assertEqual(c1.grad, c2.grad, rtol=rtol, atol=atol)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_matmul_lower_precision(self, dtype):
        support_check = {
            torch.bfloat16: torch.ops.mkldnn._is_mkldnn_bf16_supported,
            torch.float16: torch.ops.mkldnn._is_mkldnn_fp16_supported,
        }

        def common(self, shape1, shape2, op, dtype):
            a = torch.randn(shape1, dtype=dtype)
            a_ref = a.float()
            b = torch.randn(shape2, dtype=dtype)
            b_ref = b.float()

            y = op(a, b)
            y_ref = op(a_ref, b_ref)
            self.assertEqual(y, y_ref, exact_dtype=False)

        if support_check[dtype]():
            a1 = torch.randn([64, 1, 33], dtype=dtype)
            # a2 is contiguous tensor but it's strides
            # is not default contiguous strides.
            a2 = torch.as_strided(a1.clone(), [64, 1, 33], [33, 3, 1])
            self.assertTrue(a2.is_contiguous())
            b = torch.randn(64, 33, 256).to(dtype=dtype)
            y1 = torch.ops.aten.bmm(a1, b)
            y2 = torch.bmm(a2, b)
            self.assertEqual(y1, y2)

            for shape1, shape2, op in [
                ((33, 77), (77, 22), torch.matmul),
                ((128, 256), (256, 10), torch.matmul),
                ((7, 300), (300, 3), torch.matmul),
                ((1, 100), (100, 60), torch.matmul),
                ((100, 1), (1, 100), torch.matmul),
                ((20, 54, 78), (20, 78, 10), torch.bmm),
                ((1, 300, 1), (1, 1, 300), torch.bmm),
            ]:
                common(self, shape1, shape2, op, dtype)

    def test_mkldnn_setflags_nowarn(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/149829
        with warnings.catch_warnings(record=True) as w:
            rc = torch.backends.mkldnn.set_flags()
            # torch.backends.mkldnn. returns previously set flags
            # That one should be able to set back without cauinsg a warning
            torch.backends.mkldnn.set_flags(*rc)
        # Above should trigger no warnings regardless of configuration
        self.assertEqual(len(w), 0)

    def test_mkldnn_error_on_zero_stride(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/149274
        x = torch.rand(1, 2, 3, 3).to_mkldnn()
        with self.assertRaises(ValueError):
            torch.mkldnn_max_pool2d(x, kernel_size=3, stride=0)

    def test_mkldnn_scaled_mm(self) -> None:
        # test with input scale, weight scale and output_scale
        device = "cpu"
        M, N, K = 2, 13, 16
        x = torch.randn((M, K), device=device) / K
        y = torch.randn((N, K), device=device).t() / K
        options = itertools.product(
            [torch.float8_e4m3fn, torch.float8_e5m2],
            [torch.float8_e4m3fn, torch.float8_e5m2],
            [torch.float8_e4m3fn, torch.float8_e5m2, torch.bfloat16, torch.float16, torch.float32])
        for x_dtype, y_dtype, out_dtype in options:
            if out_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                if x_dtype != out_dtype:
                    continue
            x_fp8 = x.to(x_dtype)
            y_fp8 = y.to(y_dtype)
            scale_a = torch.randn(1, device=device)
            scale_b = torch.randn(1, device=device)
            scale_out = torch.randn(1, device=device)
            out_fp32 = torch.mm(x_fp8.to(torch.float) * scale_a, y_fp8.to(torch.float) * scale_b)
            if out_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                out_emulated = (out_fp32 / scale_out).to(out_dtype)
            else:
                out_emulated = out_fp32.to(out_dtype)

            out = torch._scaled_mm(x_fp8, y_fp8, scale_a, scale_b, scale_result=scale_out, out_dtype=out_dtype)
            if out_dtype is not None:
                self.assertEqual(out_dtype, out.dtype)
            self.assertEqual(out_emulated.float(), out.float(), atol=5e-2, rtol=5e-2)

    @recover_orig_fp32_precision
    def test_mlkdnn_get_set(self):
        # get/set mkldnn ops
        with torch.backends.mkldnn.flags(enabled=None, fp32_precision="bf16"):
            self.assertEqual(torch.backends.mkldnn.fp32_precision, "bf16")
        with torch.backends.mkldnn.flags(enabled=None, fp32_precision="tf32"):
            self.assertEqual(torch.backends.mkldnn.fp32_precision, "tf32")
        with torch.backends.mkldnn.flags(enabled=None, fp32_precision="none"):
            self.assertEqual(torch.backends.mkldnn.fp32_precision, "none")
        # get/set matmul
        torch.backends.mkldnn.matmul.fp32_precision = "bf16"
        self.assertEqual(torch.backends.mkldnn.matmul.fp32_precision, "bf16")
        torch.backends.mkldnn.matmul.fp32_precision = "tf32"
        self.assertEqual(torch.backends.mkldnn.matmul.fp32_precision, "tf32")
        torch.backends.mkldnn.matmul.fp32_precision = "none"
        self.assertEqual(torch.backends.mkldnn.matmul.fp32_precision, "none")
        # get/set conv
        torch.backends.mkldnn.conv.fp32_precision = "bf16"
        self.assertEqual(torch.backends.mkldnn.conv.fp32_precision, "bf16")
        torch.backends.mkldnn.conv.fp32_precision = "tf32"
        self.assertEqual(torch.backends.mkldnn.conv.fp32_precision, "tf32")
        torch.backends.mkldnn.conv.fp32_precision = "none"
        self.assertEqual(torch.backends.mkldnn.conv.fp32_precision, "none")
        # get/set rnn
        torch.backends.mkldnn.rnn.fp32_precision = "bf16"
        self.assertEqual(torch.backends.mkldnn.rnn.fp32_precision, "bf16")
        torch.backends.mkldnn.rnn.fp32_precision = "tf32"
        self.assertEqual(torch.backends.mkldnn.rnn.fp32_precision, "tf32")
        torch.backends.mkldnn.rnn.fp32_precision = "none"
        self.assertEqual(torch.backends.mkldnn.rnn.fp32_precision, "none")

    @recover_orig_fp32_precision
    def test_generic_precision(self):
        with torch.backends.flags(fp32_precision="none"):
            self.assertEqual(torch.backends.fp32_precision, "none")
        with torch.backends.flags(fp32_precision="tf32"):
            self.assertEqual(torch.backends.fp32_precision, "tf32")

    @recover_orig_fp32_precision
    def test_default_use_parent(self):
        torch.backends.mkldnn.matmul.fp32_precision = "none"
        with torch.backends.mkldnn.flags(enabled=None, fp32_precision="bf16"):
            self.assertEqual(torch.backends.mkldnn.matmul.fp32_precision, "bf16")
        with torch.backends.mkldnn.flags(enabled=None, fp32_precision="tf32"):
            self.assertEqual(torch.backends.mkldnn.matmul.fp32_precision, "tf32")
        with torch.backends.mkldnn.flags(enabled=None, fp32_precision="none"):
            with torch.backends.flags(fp32_precision="bf16"):
                self.assertEqual(torch.backends.mkldnn.matmul.fp32_precision, "bf16")
            with torch.backends.flags(fp32_precision="tf32"):
                self.assertEqual(torch.backends.mkldnn.matmul.fp32_precision, "tf32")

    def test_mkldnn_cow_input(self):
        # to_mkldnn
        a = torch.randn(8, 16)
        ac = torch._lazy_clone(a)
        ac_copy = ac.clone()
        ac.to_mkldnn()
        self.assertTrue(torch._C._is_cow_tensor(ac))
        self.assertEqual(ac, ac_copy)

        # mkldnn_rnn_layer forward & backward
        rnn = torch.nn.LSTM(16, 16, num_layers=1)
        x = torch.randn(5, 2, 16)
        h0 = torch.randn(1, 2, 16)
        c0 = torch.randn(1, 2, 16)
        weights = [w.data for w in rnn.all_weights[0]]
        xc = torch._lazy_clone(x)
        h0c = torch._lazy_clone(h0)
        c0c = torch._lazy_clone(c0)
        weight_cows = [torch._lazy_clone(w) for w in weights]
        xc_copy, h0c_copy, c0c_copy = xc.clone(), h0c.clone(), c0c.clone()
        weight_copies = [w.clone() for w in weight_cows]

        out, hy, cy, ws = torch.ops.aten.mkldnn_rnn_layer(
            xc, weight_cows[0], weight_cows[1], weight_cows[2], weight_cows[3],
            h0c, c0c, False, [], 2, 16, 1, True, False, False, True,
        )
        self.assertTrue(torch._C._is_cow_tensor(xc))
        self.assertTrue(torch._C._is_cow_tensor(h0c))
        self.assertTrue(torch._C._is_cow_tensor(c0c))
        self.assertEqual(xc, xc_copy)
        self.assertEqual(h0c, h0c_copy)
        self.assertEqual(c0c, c0c_copy)
        for w_cow, w_copy in zip(weight_cows, weight_copies):
            self.assertTrue(torch._C._is_cow_tensor(w_cow))
            self.assertEqual(w_cow, w_copy)

        # workspace and y/hy/cy COW in backward
        ws_cow = torch._lazy_clone(ws)
        out_cow = torch._lazy_clone(out)
        hy_cow = torch._lazy_clone(hy)
        cy_cow = torch._lazy_clone(cy)
        out_copy, hy_copy, cy_copy = (
            out_cow.clone(),
            hy_cow.clone(),
            cy_cow.clone(),
        )
        diff_out = torch.randn_like(out)
        diff_hy = torch.randn_like(hy)
        diff_cy = torch.randn_like(cy)
        diff_out_cow = torch._lazy_clone(diff_out)
        diff_hy_cow = torch._lazy_clone(diff_hy)
        diff_cy_cow = torch._lazy_clone(diff_cy)
        diff_out_copy, diff_hy_copy, diff_cy_copy = (
            diff_out_cow.clone(),
            diff_hy_cow.clone(),
            diff_cy_cow.clone(),
        )

        torch.ops.aten.mkldnn_rnn_layer_backward(
            xc, weight_cows[0], weight_cows[1], weight_cows[2], weight_cows[3],
            h0c, c0c, out_cow, hy_cow, cy_cow, diff_out_cow, diff_hy_cow, diff_cy_cow,
            False, 2, 16, 1, True, True, False, [], False, ws_cow,
        )
        self.assertTrue(torch._C._is_cow_tensor(ws_cow))
        self.assertTrue(torch._C._is_cow_tensor(out_cow))
        self.assertTrue(torch._C._is_cow_tensor(hy_cow))
        self.assertTrue(torch._C._is_cow_tensor(cy_cow))
        self.assertTrue(torch._C._is_cow_tensor(diff_out_cow))
        self.assertTrue(torch._C._is_cow_tensor(diff_hy_cow))
        self.assertTrue(torch._C._is_cow_tensor(diff_cy_cow))
        self.assertEqual(out_cow, out_copy)
        self.assertEqual(hy_cow, hy_copy)
        self.assertEqual(cy_cow, cy_copy)
        self.assertEqual(diff_out_cow, diff_out_copy)
        self.assertEqual(diff_hy_cow, diff_hy_copy)
        self.assertEqual(diff_cy_cow, diff_cy_copy)
        self.assertTrue(torch._C._is_cow_tensor(xc))
        self.assertTrue(torch._C._is_cow_tensor(h0c))
        self.assertTrue(torch._C._is_cow_tensor(c0c))
        self.assertEqual(xc, xc_copy)
        self.assertEqual(h0c, h0c_copy)
        self.assertEqual(c0c, c0c_copy)
        for w_cow, w_copy in zip(weight_cows, weight_copies):
            self.assertTrue(torch._C._is_cow_tensor(w_cow))
            self.assertEqual(w_cow, w_copy)

        # _linear_pointwise
        x_lin = torch.randn(8, 16)
        w_lin = torch.randn(32, 16)
        b_lin = torch.randn(32)
        xlc, wlc, blc = torch._lazy_clone(x_lin), torch._lazy_clone(w_lin), torch._lazy_clone(b_lin)
        xlc_copy, wlc_copy, blc_copy = xlc.clone(), wlc.clone(), blc.clone()
        res_lin = torch.ops.mkldnn._linear_pointwise(xlc, wlc, blc, "relu", [], "")
        self.assertTrue(torch._C._is_cow_tensor(xlc))
        self.assertTrue(torch._C._is_cow_tensor(wlc))
        self.assertTrue(torch._C._is_cow_tensor(blc))
        self.assertEqual(xlc, xlc_copy)
        self.assertEqual(wlc, wlc_copy)
        self.assertEqual(blc, blc_copy)

        # _linear_pointwise.binary
        other_lin = torch.randn_like(res_lin)
        other_linc = torch._lazy_clone(other_lin)
        other_linc_copy = other_linc.clone()
        torch.ops.mkldnn._linear_pointwise.binary(xlc, other_linc, wlc, blc, "add")
        self.assertTrue(torch._C._is_cow_tensor(xlc))
        self.assertTrue(torch._C._is_cow_tensor(other_linc))
        self.assertTrue(torch._C._is_cow_tensor(wlc))
        self.assertTrue(torch._C._is_cow_tensor(blc))
        self.assertEqual(xlc, xlc_copy)
        self.assertEqual(other_linc, other_linc_copy)
        self.assertEqual(wlc, wlc_copy)
        self.assertEqual(blc, blc_copy)

        # _convolution_pointwise
        x_conv = torch.randn(2, 3, 7, 7).to(memory_format=torch.channels_last)
        w_conv = torch.randn(4, 3, 3, 3).to(memory_format=torch.channels_last)
        b_conv = torch.randn(4)
        xcc, wcc, bcc = torch._lazy_clone(x_conv), torch._lazy_clone(w_conv), torch._lazy_clone(b_conv)
        xcc_copy, wcc_copy, bcc_copy = xcc.clone(), wcc.clone(), bcc.clone()
        res_conv = torch.ops.mkldnn._convolution_pointwise(
            xcc, wcc, bcc, [0, 0], [1, 1], [1, 1], 1, "relu", [], ""
        )
        self.assertTrue(torch._C._is_cow_tensor(xcc))
        self.assertTrue(torch._C._is_cow_tensor(wcc))
        self.assertTrue(torch._C._is_cow_tensor(bcc))
        self.assertEqual(xcc, xcc_copy)
        self.assertEqual(wcc, wcc_copy)
        self.assertEqual(bcc, bcc_copy)

        # _convolution_pointwise.binary
        other_conv = torch.randn_like(res_conv).to(memory_format=torch.channels_last)
        other_convc = torch._lazy_clone(other_conv)
        other_convc_copy = other_convc.clone()
        torch.ops.mkldnn._convolution_pointwise.binary(
            xcc, other_convc, wcc, bcc, [0, 0], [1, 1], [1, 1], 1, "add", 1.0, None, [], ""
        )
        self.assertTrue(torch._C._is_cow_tensor(xcc))
        self.assertTrue(torch._C._is_cow_tensor(other_convc))
        self.assertTrue(torch._C._is_cow_tensor(wcc))
        self.assertTrue(torch._C._is_cow_tensor(bcc))
        self.assertEqual(xcc, xcc_copy)
        self.assertEqual(other_convc, other_convc_copy)
        self.assertEqual(wcc, wcc_copy)
        self.assertEqual(bcc, bcc_copy)

        # _reorder_linear_weight
        w_reorder = torch.randn(32, 16)
        wrc = torch._lazy_clone(w_reorder)
        wrc_copy = wrc.clone()
        torch.ops.mkldnn._reorder_linear_weight(wrc, 8)
        self.assertTrue(torch._C._is_cow_tensor(wrc))
        self.assertEqual(wrc, wrc_copy)

        # mkldnn_linear with dense weight and bias
        x_lin_dense = torch.randn(8, 16)
        w_lin_dense = torch.randn(32, 16)
        b_lin_dense = torch.randn(32)
        wldc, bldc = torch._lazy_clone(w_lin_dense), torch._lazy_clone(b_lin_dense)
        wldc_copy, bldc_copy = wldc.clone(), bldc.clone()
        torch.ops.aten.mkldnn_linear(x_lin_dense.to_mkldnn(), wldc, bldc)
        self.assertTrue(torch._C._is_cow_tensor(wldc))
        self.assertTrue(torch._C._is_cow_tensor(bldc))
        self.assertEqual(wldc, wldc_copy)
        self.assertEqual(bldc, bldc_copy)

        # mkldnn_linear_backward_input with dense weight
        grad_out_lin = torch.randn(8, 32)
        torch.ops.aten.mkldnn_linear_backward_input(
            [8, 16], grad_out_lin.to_mkldnn(), wldc
        )
        self.assertTrue(torch._C._is_cow_tensor(wldc))
        self.assertEqual(wldc, wldc_copy)

        # mkldnn_prelu with dense weight
        x_prelu = torch.randn(2, 3, 4, 4)
        w_prelu = torch.randn(3)
        wpc = torch._lazy_clone(w_prelu)
        wpc_copy = wpc.clone()
        torch.ops.aten._prelu_kernel(x_prelu.to_mkldnn(), wpc)
        self.assertTrue(torch._C._is_cow_tensor(wpc))
        self.assertEqual(wpc, wpc_copy)

        # mkldnn_prelu_backward with dense weight
        grad_out_prelu = torch.randn(2, 3, 4, 4)
        torch.ops.aten._prelu_kernel_backward(
            grad_out_prelu.to_mkldnn(), x_prelu.to_mkldnn(), wpc
        )
        self.assertTrue(torch._C._is_cow_tensor(wpc))
        self.assertEqual(wpc, wpc_copy)

        # mkldnn_batch_norm with dense weight, bias, running_mean, running_var
        x_bn = torch.randn(2, 4, 8, 8)
        w_bn = torch.randn(4)
        b_bn = torch.randn(4)
        rm_bn = torch.randn(4)
        rv_bn = torch.rand(4) + 0.1
        wbn_c, bbn_c, rmbn_c, rvbn_c = (
            torch._lazy_clone(w_bn),
            torch._lazy_clone(b_bn),
            torch._lazy_clone(rm_bn),
            torch._lazy_clone(rv_bn),
        )
        wbn_copy, bbn_copy, rmbn_copy, rvbn_copy = (
            wbn_c.clone(),
            bbn_c.clone(),
            rmbn_c.clone(),
            rvbn_c.clone(),
        )
        torch.ops.aten.native_batch_norm(
            x_bn.to_mkldnn(), wbn_c, bbn_c, rmbn_c, rvbn_c, False, 0.1, 1e-5
        )
        self.assertTrue(torch._C._is_cow_tensor(wbn_c))
        self.assertTrue(torch._C._is_cow_tensor(bbn_c))
        self.assertTrue(torch._C._is_cow_tensor(rmbn_c))
        self.assertTrue(torch._C._is_cow_tensor(rvbn_c))
        self.assertEqual(wbn_c, wbn_copy)
        self.assertEqual(bbn_c, bbn_copy)
        self.assertEqual(rmbn_c, rmbn_copy)
        self.assertEqual(rvbn_c, rvbn_copy)

        # mkldnn_batch_norm_backward with dense weight
        out_bn, sm_bn, sinv_bn = torch.ops.aten.native_batch_norm(
            x_bn.to_mkldnn(), w_bn, b_bn, None, None, True, 0.1, 1e-5
        )
        grad_out_bn = torch.randn(2, 4, 8, 8)
        torch.ops.aten.native_batch_norm_backward(
            grad_out_bn.to_mkldnn(),
            x_bn.to_mkldnn(),
            wbn_c,
            None,
            None,
            sm_bn,
            sinv_bn,
            True,
            1e-5,
            [True, True, True],
        )
        self.assertTrue(torch._C._is_cow_tensor(wbn_c))
        self.assertEqual(wbn_c, wbn_copy)

    @unittest.skipIf(not torch.cpu.get_capabilities().get("amx_int8", False), "AMX is not supported on this machine")
    def test_mkldnn_scaled_mm_cow_input(self):
        if not torch.cpu.get_capabilities().get("amx_int8", False):
            self.skipTest("AMX is not supported on this machine")
        a_s = torch.randn(16, 16).to(torch.float8_e4m3fn)
        b_s = torch.randn(16, 16).to(torch.float8_e4m3fn)
        scale_a = torch.tensor(1.0)
        scale_b = torch.tensor(1.0)
        bias_s = torch.randn(16, dtype=torch.bfloat16)
        asc = torch._lazy_clone(a_s)
        bsc = torch._lazy_clone(b_s)
        bias_sc = torch._lazy_clone(bias_s)
        asc_copy, bsc_copy, bias_sc_copy = (
            asc.clone(),
            bsc.clone(),
            bias_sc.clone(),
        )
        torch._scaled_mm(
            asc, bsc, scale_a=scale_a, scale_b=scale_b, bias=bias_sc, out_dtype=torch.bfloat16
        )
        self.assertTrue(torch._C._is_cow_tensor(asc))
        self.assertTrue(torch._C._is_cow_tensor(bsc))
        self.assertTrue(torch._C._is_cow_tensor(bias_sc))
        self.assertEqual(asc, asc_copy)
        self.assertEqual(bsc, bsc_copy)
        self.assertEqual(bias_sc, bias_sc_copy)

    @unittest.skipIf(
        not (torch.cpu.get_capabilities().get("avx512_vnni", False)
             or torch.cpu.get_capabilities().get("architecture") == "aarch64"),
        "VNNI is not supported on this machine",
    )
    def test_mkldnn_int_mm_cow_input(self):
        if not (
            torch.cpu.get_capabilities().get("avx512_vnni", False)
            or torch.cpu.get_capabilities().get("architecture") == "aarch64"
        ):
            self.skipTest("VNNI is not supported on this machine")
        a_int = torch.randint(-128, 127, (16, 16), dtype=torch.int8)
        b_int = torch.randint(-128, 127, (16, 16), dtype=torch.int8)
        ac, bc = torch._lazy_clone(a_int), torch._lazy_clone(b_int)
        ac_copy, bc_copy = ac.clone(), bc.clone()
        torch._int_mm(ac, bc)
        self.assertTrue(torch._C._is_cow_tensor(ac))
        self.assertTrue(torch._C._is_cow_tensor(bc))
        self.assertEqual(ac, ac_copy)
        self.assertEqual(bc, bc_copy)

        # Force _with_primitive path on x86 by using non-contiguous inputs in both dims
        a_nc = torch.randint(-128, 127, (32, 32), dtype=torch.int8)[::2, ::2]
        b_nc = torch.randint(-128, 127, (32, 32), dtype=torch.int8)[::2, ::2]
        anc_c, bnc_c = torch._lazy_clone(a_nc), torch._lazy_clone(b_nc)
        anc_copy, bnc_copy = anc_c.clone(), bnc_c.clone()
        torch._int_mm(anc_c, bnc_c)
        self.assertTrue(torch._C._is_cow_tensor(anc_c))
        self.assertTrue(torch._C._is_cow_tensor(bnc_c))
        self.assertEqual(anc_c, anc_copy)
        self.assertEqual(bnc_c, bnc_copy)

    def test_unsupported(self):
        # unsupported types and unsupported types with gpu
        for dtype in [torch.double, torch.uint8, torch.int8,
                      torch.short, torch.int, torch.long]:
            with self.assertRaises(RuntimeError):
                torch.randn(1, 2, 3, 4, dtype=dtype, device=torch.device('cpu')).to_mkldnn()

        # some factory functions
        for creator in [torch.ones, torch.randn, torch.rand]:
            with self.assertRaises(RuntimeError):
                creator(1, 2, 3, 4, dtype=torch.float, device=torch.device('cpu'), layout=torch._mkldnn)

    def test_allow_fp16_accumulation_is_settable_and_separate_from_cpu_fp16_reduction(self):
        prev = torch.backends.mkldnn.matmul.allow_fp16_accumulation
        try:
            torch.backends.mkldnn.matmul.allow_fp16_accumulation = True
            self.assertTrue(torch._C._get_onednn_allow_fp16_accumulation())
            self.assertTrue(torch.backends.mkldnn.matmul.allow_fp16_accumulation)
            self.assertFalse(torch._C._get_cpu_allow_fp16_reduced_precision_reduction())
            with self.assertRaisesRegex(TypeError, "allow_fp16_accumulation expects a bool"):
                torch.backends.mkldnn.matmul.allow_fp16_accumulation = 1
            with self.assertRaisesRegex(AttributeError, "Unknown attribute"):
                torch.backends.mkldnn.matmul.allow_fp16_acumulation = True
        finally:
            torch.backends.mkldnn.matmul.allow_fp16_accumulation = prev


@unittest.skipIf(not torch.backends.mkldnn.is_available(), "MKL-DNN build is disabled")
class TestMkldnnDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @onlyAccelerator
    def test_unsupported(self, device):
        # unsupported types and unsupported types with gpu
        for dtype in [torch.double, torch.uint8, torch.int8,
                      torch.short, torch.int, torch.long]:
            with self.assertRaises(RuntimeError):
                torch.randn(1, 2, 3, 4, dtype=dtype, device=torch.device(device)).to_mkldnn()

        # supported type with gpu
        with self.assertRaises(RuntimeError):
            torch.randn(1, 2, 3, 4, dtype=torch.float, device=torch.device(device)).to_mkldnn()


def _has_avx512_fp16():
    return torch.cpu.get_capabilities().get("avx512_fp16", False)


def _onednn_fp16_native():
    # fp16 oneDNN kernels that can accumulate in fp16 need AVX512-FP16; oneDNN can also be limited
    # below the CPU's ISA, e.g. ONEDNN_MAX_CPU_ISA=AVX2.
    return _has_avx512_fp16() and torch.backends.mkldnn.is_available() and torch.ops.mkldnn._is_mkldnn_fp16_supported()


# Each fp16 oneDNN linear and matmul entry point, with the oneDNN fp16 accumulation setting set from argv[1].
# A "@@@ <op>" line before each op attributes the verbose lines that follow to it. Runs in a subprocess
# because oneDNN prints verbose output itself; the weight is prepacked under the same switch value.
_FP16_ONEDNN_OPS = """
import sys, torch, torch.nn.functional as F, torch.utils.mkldnn
torch._C._set_onednn_allow_fp16_accumulation(sys.argv[1] == "1")
x = torch.randn(64, 256, dtype=torch.half)
w = torch.randn(512, 256, dtype=torch.half)
b = torch.randn(512, dtype=torch.half)
other = torch.randn(64, 512, dtype=torch.half)
x3, w3 = torch.randn(4, 64, 256, dtype=torch.half), torch.randn(4, 256, 128, dtype=torch.half)
c3 = torch.randn(4, 64, 128, dtype=torch.half)
ops = {
    "linear_pointwise": lambda: torch.ops.mkldnn._linear_pointwise(x, w, b, "none", [], ""),
    "linear_pointwise_binary": lambda: torch.ops.mkldnn._linear_pointwise.binary(x, other, w, b, "add"),
    "linear": lambda: F.linear(x, w, b),
    "matmul": lambda: torch.matmul(x, w.t()),
    "addmm": lambda: torch.addmm(other, x, w.t(), beta=0.5),
    "bmm": lambda: torch.bmm(x3, w3),
    "baddbmm": lambda: torch.baddbmm(c3, x3, w3, beta=0.5),
    "mkldnn_linear": lambda: torch.utils.mkldnn.to_mkldnn(torch.nn.Linear(256, 512), torch.half)(x.to_mkldnn()),
    "prepacked_linear": lambda: torch.ops.mkldnn._linear_pointwise(
        x, torch.ops.mkldnn._reorder_linear_weight(w, x.shape[0]), b, "none", [], ""),
}
with torch.no_grad(), torch.backends.mkldnn.verbose(torch.backends.mkldnn.VERBOSE_ON):
    for name, op in ops.items():
        print("@@@ " + name, flush=True)
        op()
"""

# Freezing packs an fp16 linear weight at compile time for the accumulation mode the switch
# selects, so flipping the switch afterwards must recompile rather than reuse that weight. Runs
# in a subprocess so that a crash shows up as a test failure.
_FP16_FROZEN_LINEAR = """
import torch, torch._dynamo.testing, torch._inductor.config
from torch._dynamo.utils import counters
torch._inductor.config.freezing = True
torch._inductor.config.force_disable_caches = True
mod = torch.nn.Linear(256, 512).half().eval()
x = torch.randn(64, 256, dtype=torch.half)
ref = torch.nn.functional.linear(x.float(), mod.weight.float(), mod.bias.float())
cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")
compiled = torch.compile(mod, backend=cnt)
with torch.no_grad():
    torch._C._set_onednn_allow_fp16_accumulation(True)
    compiled(x)
    torch._C._set_onednn_allow_fp16_accumulation(False)
    out = compiled(x)
packed = counters["inductor"]["mkldnn_linear_weight_pack_matcher_count"]
print(f"frames={cnt.frame_count} packed={packed} max_rel_err={((out.float() - ref).abs().max() / ref.abs().max()).item():.3e}")
"""

# An AOTInductor package holds the weights as packed at compile time, and a later process can load it
# with the switch in the other state. argv: compile or run, the switch (0 or 1), the package path.
_FP16_AOTI_LINEAR = """
import sys, torch
from torch._dynamo.utils import counters
mode, switch, pkg = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
torch._C._set_onednn_allow_fp16_accumulation(switch)
torch.manual_seed(0)
mod = torch.nn.Linear(256, 512).half().eval()
x = torch.randn(64, 256, dtype=torch.half)
with torch.no_grad():
    if mode == "compile":
        ep = torch.export.export(mod, (x,))
        configs = {"freezing": True, "force_disable_caches": True}
        torch._inductor.aoti_compile_and_package(ep, package_path=pkg, inductor_configs=configs)
        print(f"packed={counters['inductor']['mkldnn_linear_weight_pack_matcher_count']}")
    else:
        loaded = torch._inductor.aoti_load_package(pkg)
        with torch.backends.mkldnn.verbose(torch.backends.mkldnn.VERBOSE_ON):
            print("@@@ call", flush=True)
            out = loaded(x)
        ref = torch.nn.functional.linear(x.float(), mod.weight.float(), mod.bias.float())
        print(f"max_rel_err={((out.float() - ref).abs().max() / ref.abs().max()).item():.3e}")
"""

# A weight prepacked while fp16 accumulation is allowed, then used after it is disallowed. Runs in a
# subprocess so that a crash shows up as a test failure.
_FP16_PREPACKED_THEN_DISALLOWED = """
import torch
x = torch.randn(64, 256, dtype=torch.half)
w = torch.randn(512, 256, dtype=torch.half)
b = torch.randn(512, dtype=torch.half)
with torch.backends.mkldnn.verbose(torch.backends.mkldnn.VERBOSE_ON):
    torch.backends.mkldnn.matmul.allow_fp16_accumulation = True
    packed = torch.ops.mkldnn._reorder_linear_weight(w, x.shape[0])
    torch.backends.mkldnn.matmul.allow_fp16_accumulation = False
    out = torch.ops.mkldnn._linear_pointwise(x, packed, b, "none", [], "")
ref = torch.nn.functional.linear(x.float(), w.float(), b.float())
print(f"max_rel_err={((out.float() - ref).abs().max() / ref.abs().max()).item():.3e}")
"""


@unittest.skipIf(not torch.backends.mkldnn.is_available(), "MKL-DNN build is disabled")
@unittest.skipUnless(IS_LINUX and platform.machine() == "x86_64", "covers oneDNN fp16 accumulation on x86")
class TestMkldnnFp16Accumulation(TestCase):
    hw_classification = HardwareClassification.CPU

    def _skip_without_cpp_compiler(self):
        # Checked when a test runs: evaluating HAS_CPU compiles C++, and importing it loads Inductor.
        from torch.testing._internal.inductor_utils import HAS_CPU
        if not HAS_CPU:
            self.skipTest("Inductor's CPU backend needs a C++ compiler")

    def _fp16_gemm_execs(self, allowed):
        # {op: oneDNN inner_product/matmul exec lines it produced}
        cmd = [sys.executable, "-c", _FP16_ONEDNN_OPS, str(int(allowed))]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if "Failed to set MKLDNN into verbose mode" in proc.stderr:
            self.skipTest("MKLDNN verbose is not supported in this build")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        execs, op = {}, None
        for line in proc.stdout.splitlines():
            if line.startswith("@@@ "):
                op = line[4:]
                execs[op] = []
            elif op is not None and line.startswith("onednn_verbose,v1,primitive,exec,"):
                if line.split(",")[5] in ("inner_product", "matmul"):
                    execs[op].append(line)
        return execs

    @unittest.skipIf(IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment")
    @unittest.skipUnless(_onednn_fp16_native(), "requires AVX512-FP16 and oneDNN fp16 support")
    @parametrize("allowed", (False, True))
    def test_fp16_ops_request_any_accumulation_only_when_allowed(self, allowed):
        for op, lines in self._fp16_gemm_execs(allowed).items():
            self.assertTrue(lines, f"{op} ran no oneDNN inner product or matmul")
            # Each exec line lists the primitive's attributes, including the accumulation mode.
            for line in lines:
                self.assertEqual("attr-acc-mode:any" in line, allowed, f"{op}: {line}")
                # Nonzero beta must reach oneDNN as a fused sum post-op, not a separate add.
                if op in ("addmm", "baddbmm"):
                    self.assertIn("attr-post-ops:sum", line, op)

    @unittest.skipIf(IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment")
    @unittest.skipUnless(_onednn_fp16_native(), "requires AVX512-FP16 and oneDNN fp16 support")
    @parametrize("allowed", (False, True))
    def test_fp16_prepacked_weight_runs_like_dense_weight(self, allowed):
        # A weight packed without the accumulation mode in effect gets a layout that the
        # implementation chosen for the dense weight may not accept.
        execs = self._fp16_gemm_execs(allowed)
        impls = {op: {line.split(",")[6] for line in execs[op]} for op in ("linear_pointwise", "prepacked_linear")}
        self.assertEqual(impls["prepacked_linear"], impls["linear_pointwise"])

    @unittest.skipUnless(_onednn_fp16_native(), "requires AVX512-FP16 and oneDNN fp16 support")
    @parametrize("allowed", (False, True))
    def test_fp16_results_match_fp32_reference(self, allowed):
        # The tests above check which implementation and accumulation mode oneDNN uses, not the numbers.
        # Here each fp16 linear path (dense, fused binary, prepacked weight) and matmul path (mm, bmm, and
        # addmm/baddbmm with a fused sum) is checked against an fp32 reference.
        prev = torch._C._get_onednn_allow_fp16_accumulation()
        try:
            torch.manual_seed(0)
            x = torch.randn(64, 256, dtype=torch.half)
            w = torch.randn(512, 256, dtype=torch.half)
            b = torch.randn(512, dtype=torch.half)
            other = torch.randn(64, 512, dtype=torch.half)
            x3, w3 = torch.randn(4, 64, 256, dtype=torch.half), torch.randn(4, 256, 128, dtype=torch.half)
            c3 = torch.randn(4, 64, 128, dtype=torch.half)
            ref = F.linear(x.float(), w.float(), b.float())
            ref_binary = ref + other.float()
            ref_mm = x.float() @ w.float().t()
            ref_bmm = torch.bmm(x3.float(), w3.float())

            torch._C._set_onednn_allow_fp16_accumulation(allowed)
            packed_w = torch.ops.mkldnn._reorder_linear_weight(w, x.shape[0])
            outs = {
                "dense linear": (torch.ops.mkldnn._linear_pointwise(x, w, b, "none", [], ""), ref),
                "fused binary": (torch.ops.mkldnn._linear_pointwise.binary(x, other, w, b, "add"), ref_binary),
                "prepacked linear": (torch.ops.mkldnn._linear_pointwise(x, packed_w, b, "none", [], ""), ref),
                "matmul": (torch.matmul(x, w.t()), ref_mm),
                "addmm": (torch.addmm(other, x, w.t(), beta=0.5), 0.5 * other.float() + ref_mm),
                "bmm": (torch.bmm(x3, w3), ref_bmm),
                "baddbmm": (torch.baddbmm(c3, x3, w3, beta=0.5), 0.5 * c3.float() + ref_bmm),
            }
            # f32 accumulation (off) loses only the rounding of each result to fp16; accumulating
            # 256 products in fp16 (on) loses more.
            atol, rtol = (1.5, 0) if allowed else (2e-2, 2e-3)
            for name, (out, reference) in outs.items():
                self.assertEqual(out.float(), reference, atol=atol, rtol=rtol, msg=name)
        finally:
            torch._C._set_onednn_allow_fp16_accumulation(prev)

    @unittest.skipIf(IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment")
    @unittest.skipUnless(_onednn_fp16_native(), "requires AVX512-FP16 and oneDNN fp16 support")
    def test_fp16_weight_prepacked_while_allowed_runs_after_disallowing(self):
        cmd = [sys.executable, "-c", _FP16_PREPACKED_THEN_DISALLOWED]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertLess(float(proc.stdout.split("=")[-1]), 2e-2, proc.stdout)
        # A weight packed into a layout only fp16-accumulating kernels read is unpacked, with a warning.
        if "dst:f16::opaque" in proc.stdout:
            self.assertIn("unpacked on every call", proc.stderr)

    @unittest.skipIf(IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment")
    @unittest.skipUnless(_onednn_fp16_native(), "requires AVX512-FP16 and oneDNN fp16 support")
    def test_frozen_linear_recompiles_when_switch_changes(self):
        self._skip_without_cpp_compiler()
        proc = subprocess.run([sys.executable, "-c", _FP16_FROZEN_LINEAR], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        frames, packed, err = (field.split("=")[1] for field in proc.stdout.split()[-3:])
        # Each of the two compiles packs the weight for the value the switch has at that time.
        self.assertEqual((frames, packed), ("2", "2"), proc.stdout)
        self.assertLess(float(err), 1e-2, proc.stdout)

    @unittest.skipIf(IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment")
    @unittest.skipUnless(_onednn_fp16_native(), "requires AVX512-FP16 and oneDNN fp16 support")
    @parametrize("compiled_with_switch", (True, False))
    def test_aoti_linear_runs_with_switch_flipped_at_load(self, compiled_with_switch):
        self._skip_without_cpp_compiler()
        cmd = [sys.executable, "-c", _FP16_AOTI_LINEAR]
        compile_switch, load_switch = str(int(compiled_with_switch)), str(int(not compiled_with_switch))
        with TemporaryFileName(suffix=".pt2") as pkg:
            proc = subprocess.run(cmd + ["compile", compile_switch, pkg], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            # The package keeps the weight as packed for the switch value at compile time.
            self.assertEqual(proc.stdout.split()[-1], "packed=1", proc.stdout)
            proc = subprocess.run(cmd + ["run", load_switch, pkg], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertLess(float(proc.stdout.split("=")[-1]), 1e-2, proc.stdout)

    @unittest.skipIf(IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment")
    @unittest.skipUnless(_onednn_fp16_native(), "requires AVX512-FP16 and oneDNN fp16 support")
    @parametrize("loaded_with_switch", (True, False))
    def test_aoti_linear_weight_is_repacked_for_switch_at_load(self, loaded_with_switch):
        # A package compiled with the switch in the other state runs, once loaded, what a package
        # compiled with the switch as it is at load runs: the same implementation on the same
        # weight layout, and no reorder of the weight on each call.
        self._skip_without_cpp_compiler()
        cmd = [sys.executable, "-c", _FP16_AOTI_LINEAR]
        load_switch = str(int(loaded_with_switch))
        execs = {}
        for compile_switch in (load_switch, str(int(not loaded_with_switch))):
            with TemporaryFileName(suffix=".pt2") as pkg:
                proc = subprocess.run(cmd + ["compile", compile_switch, pkg], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                proc = subprocess.run(cmd + ["run", load_switch, pkg], capture_output=True, text=True)
            if "Failed to set MKLDNN into verbose mode" in proc.stderr:
                self.skipTest("MKLDNN verbose is not supported in this build")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lines = proc.stdout.split("@@@ call")[-1].splitlines()
            fields = [line.split(",") for line in lines if line.startswith("onednn_verbose,v1,primitive,exec,")]
            # primitive kind, implementation, and for the inner product its weight descriptor
            execs[compile_switch] = [
                f[5:7] + [d for d in f[8].split() if d.startswith("wei:")]
                for f in fields
                if f[5] in ("reorder", "inner_product")
            ]
        self.assertTrue(execs[load_switch], "the package ran no oneDNN inner product")
        self.assertEqual(execs[str(int(not loaded_with_switch))], execs[load_switch])


instantiate_parametrized_tests(TestMkldnn)
instantiate_parametrized_tests(TestMkldnnFp16Accumulation)
instantiate_device_type_tests(TestMkldnnDevice, globals(), allow_xpu=True)


if __name__ == '__main__':
    run_tests()
