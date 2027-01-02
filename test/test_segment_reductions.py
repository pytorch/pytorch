# Owner(s): ["module: scatter & gather ops"]

from itertools import product
from functools import partial

import numpy as np
import torch
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    dtypes,
    onlyMPS,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    TestCase,
    run_tests,
    gradcheck,
    parametrize,
    skipIfXpu,
)


reductions = ["max", "mean", "min", "sum", "prod"]


def get_default_value(initial_value, reduction):
    if initial_value is not None:
        return initial_value
    if reduction == "max":
        return -float("Inf")
    elif reduction == "mean":
        return float("nan")
    elif reduction == "min":
        return float("Inf")
    elif reduction == "sum":
        return 0.0
    elif reduction == "prod":
        return 1.0


class TestSegmentReductions(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def _test_common(
        self,
        reduction,
        device,
        dtype,
        unsafe,
        axis,
        initial_value,
        data_arr,
        lengths_arr,
        expected_arr,
        expected_grad_arr,
        check_backward,
        lengths_dtype=torch.int,
    ):
        lengths = torch.tensor(lengths_arr, device=device, dtype=lengths_dtype)
        # generate offsets from lengths
        zeros_shape = list(lengths.shape)
        zeros_shape[-1] = 1
        offsets = torch.cat((lengths.new_zeros(zeros_shape), lengths), -1).cumsum_(-1)

        data = torch.tensor(
            data_arr,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        expected_result = torch.tensor(expected_arr, device=device, dtype=dtype)
        expected_grad = torch.tensor(expected_grad_arr, device=device, dtype=dtype)
        for mode in ['lengths', 'offsets']:
            segment_reduce_kwargs = dict(
                axis=axis,
                unsafe=unsafe,
                initial=initial_value)
            if (mode == 'lengths'):
                segment_reduce_kwargs['lengths'] = lengths
            else:
                segment_reduce_kwargs['offsets'] = offsets
            actual_result = torch._segment_reduce(
                data=data,
                reduce=reduction,
                **segment_reduce_kwargs
            )
            self.assertEqual(
                expected_result, actual_result, rtol=1e-02, atol=1e-05, equal_nan=True
            )

            if not check_backward:
                return

            # Test backward
            actual_result.sum().backward()
            self.assertEqual(
                expected_grad, data.grad, rtol=1e-02, atol=1e-05, equal_nan=True
            )
            data = data.detach().clone().requires_grad_(True)

            # gradcheck does not work well with bfloat16 or fp16 cpu types
            # also there is small numerical difference with fp32
            if dtype not in [torch.half, torch.bfloat16, torch.float]:
                # gradcheck does not like "nan" input, setting to random 10
                d_non_nan = np.nan_to_num(data_arr, nan=10)
                new_data = torch.tensor(
                    # [10 if v == float("nan") else v for v in data],
                    d_non_nan,
                    device=device,
                    dtype=dtype,
                    requires_grad=True,
                )
                self.assertTrue(
                    gradcheck(
                        lambda x: torch._segment_reduce(
                            data=x,
                            reduce=reduction,
                            **segment_reduce_kwargs
                        ),
                        (new_data,),
                    )
                )

    @dtypes(
        *product(
            (torch.half, torch.bfloat16, torch.float, torch.double),
            (torch.int, torch.int64),
        )
    )
    def test_simple_1d(self, device, dtypes):
        val_dtype, length_type = dtypes
        lengths = [1, 2, 3, 0]
        data = [1, float("nan"), 3, 4, 5, 5]

        for reduction in reductions:
            for initial in [0, None]:
                check_backward = initial is not None
                initial_value = initial
                default_value = get_default_value(initial_value, reduction)
                if reduction == "max":
                    expected_result = [1, float("nan"), 5, default_value]
                    expected_grad = [1, 1, 0, 0, 0.5, 0.5]
                elif reduction == "mean":
                    expected_result = [1, float("nan"), 4.666, default_value]
                    expected_grad = [1.0, 0.5, 0.5, 0.333, 0.333, 0.333]
                elif reduction == "min":
                    if initial is not None:
                        initial_value = 1000  # some high number
                        default_value = get_default_value(initial_value, reduction)
                    expected_result = [1, float("nan"), 4, default_value]
                    expected_grad = [1.0, 1.0, 0, 1, 0, 0]
                elif reduction == "sum":
                    expected_result = [1, float("nan"), 14, default_value]
                    expected_grad = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
                elif reduction == "prod":
                    if initial is not None:
                        initial_value = 2  # 0 initial_value will zero out everything for prod
                        default_value = get_default_value(initial_value, reduction)
                        expected_result = [2, float("nan"), 200, default_value]
                        expected_grad = [2.0, 6.0, float("nan"), 50.0, 40.0, 40.0]
                    else:
                        expected_result = [1, float("nan"), 100, default_value]
                        expected_grad = [1.0, 3.0, float("nan"), 25.0, 20.0, 20.0]
                for axis in [0, -1]:
                    for unsafe in [True, False]:
                        self._test_common(
                            reduction,
                            device,
                            val_dtype,
                            unsafe,
                            axis,
                            initial_value,
                            data,
                            lengths,
                            expected_result,
                            expected_grad,
                            check_backward,
                            length_type,
                        )

    @dtypes(
        *product(
            (torch.half, torch.bfloat16, torch.float, torch.double),
            (torch.int, torch.int64),
        )
    )
    def test_simple_zero_length(self, device, dtypes):
        val_dtype, length_type = dtypes
        lengths = [0, 0]
        data = torch.ones(0)

        for reduction in reductions:
            for initial in [0, None]:
                check_backward = initial is not None
                initial_value = initial
                default_value = get_default_value(initial_value, reduction)
                if reduction == "max":
                    expected_result = [default_value, default_value]
                    expected_grad = []
                elif reduction == "mean":
                    expected_result = [default_value, default_value]
                    expected_grad = []
                elif reduction == "min":
                    if initial is not None:
                        initial_value = 1000  # some high number
                        default_value = get_default_value(initial_value, reduction)
                    expected_result = [default_value, default_value]
                    expected_grad = []
                elif reduction == "sum":
                    expected_result = [default_value, default_value]
                    expected_grad = []
                elif reduction == "prod":
                    if initial is not None:
                        initial_value = 2  # 0 initial_value will zero out everything for prod
                        default_value = get_default_value(initial_value, reduction)
                        expected_result = [default_value, default_value]
                        expected_grad = []
                    else:
                        expected_result = [default_value, default_value]
                        expected_grad = []
                for axis in [0]:
                    for unsafe in [True, False]:
                        self._test_common(
                            reduction,
                            device,
                            val_dtype,
                            unsafe,
                            axis,
                            initial_value,
                            data,
                            lengths,
                            expected_result,
                            expected_grad,
                            check_backward,
                            length_type,
                        )

    @dtypes(
        *product(
            (torch.half, torch.bfloat16, torch.float, torch.double),
            (torch.int, torch.int64),
        )
    )
    def test_multi_d_simple(self, device, dtypes):
        val_dtype, _ = dtypes
        axis = 0
        lengths = [1, 2, 3, 0]
        data = [[1, 1], [float("nan"), 1], [3, float("nan")], [4, 1], [3, 2], [2, 3]]

        for reduction in reductions:
            for initial in [0, None]:
                check_backward = initial is not None
                initial_value = initial
                default_value = get_default_value(initial_value, reduction)
                if reduction == "max":
                    expected_result = [
                        [1, 1],
                        [float("nan"), float("nan")],
                        [4, 3],
                        [default_value, default_value],
                    ]
                    expected_grad = [
                        [1, 1],
                        [1, 0],
                        [0, 1],
                        [1, 0],
                        [0, 0],
                        [0, 1],
                    ]
                elif reduction == "mean":
                    expected_result = [
                        [1, 1],
                        [float("nan"), float("nan")],
                        [3, 2],
                        [default_value, default_value],
                    ]
                    expected_grad = [
                        [1.0, 1.0],
                        [0.5, 0.5],
                        [0.5, 0.5],
                        [0.333, 0.333],
                        [0.333, 0.333],
                        [0.333, 0.333],
                    ]
                elif reduction == "min":
                    if initial is not None:
                        initial_value = 1000  # some high number
                        default_value = get_default_value(initial_value, reduction)
                    expected_result = [
                        [1, 1],
                        [float("nan"), float("nan")],
                        [2, 1],
                        [default_value, default_value],
                    ]
                    expected_grad = [
                        [1.0, 1.0],
                        [1, 0],
                        [0, 1],
                        [0, 1],
                        [0, 0],
                        [1, 0],
                    ]
                elif reduction == "sum":
                    expected_result = [
                        [1, 1],
                        [float("nan"), float("nan")],
                        [9, 6],
                        [default_value, default_value],
                    ]
                    expected_grad = [
                        [1.0, 1.0],
                        [1.0, 1.0],
                        [1.0, 1.0],
                        [1.0, 1.0],
                        [1.0, 1.0],
                        [1.0, 1.0],
                    ]
                elif reduction == "prod":
                    if initial is not None:
                        initial_value = 2  # 0 initial_value will zero out everything for prod
                        default_value = get_default_value(initial_value, reduction)
                        expected_result = [
                            [2, 2],
                            [float("nan"), float("nan")],
                            [48, 12],
                            [default_value, default_value],
                        ]
                        expected_grad = [
                            [2.0, 2.0],
                            [6.0, float("nan")],
                            [float("nan"), 2.0],
                            [12.0, 12.0],
                            [16.0, 6.0],
                            [24.0, 4.0],
                        ]
                    else:
                        expected_result = [
                            [1, 1],
                            [float("nan"), float("nan")],
                            [24, 6],
                            [default_value, default_value],
                        ]
                        expected_grad = [
                            [1.0, 1.0],
                            [3.0, float("nan")],
                            [float("nan"), 1.0],
                            [6.0, 6.0],
                            [8.0, 3.0],
                            [12.0, 2.0],
                        ]
                for unsafe in [True, False]:
                    self._test_common(
                        reduction,
                        device,
                        val_dtype,
                        unsafe,
                        axis,
                        initial_value,
                        data,
                        lengths,
                        expected_result,
                        expected_grad,
                        check_backward,
                    )

    @dtypes(
        *product(
            (torch.half, torch.bfloat16, torch.float, torch.double),
            (torch.int, torch.int64),
        )
    )
    @parametrize("reduce", ['sum', 'prod', 'min', 'max', 'mean'])
    def test_pytorch_scatter_test_cases(self, device, dtypes, reduce):
        val_dtype, length_dtype = dtypes
        # zero-length segments are filled with reduction inits contrary to pytorch_scatter.
        tests = [
            {
                'src': [1, 2, 3, 4, 5, 6],
                'index': [0, 0, 1, 1, 1, 3],
                'indptr': [0, 2, 5, 5, 6],
                'sum': [3, 12, 0, 6],
                'prod': [2, 60, 1, 6],
                'mean': [1.5, 4, float('nan'), 6],
                'min': [1, 3, float('inf'), 6],
                'max': [2, 5, -float('inf'), 6],
            },
            {
                'src': [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]],
                'index': [0, 0, 1, 1, 1, 3],
                'indptr': [0, 2, 5, 5, 6],
                'sum': [[4, 6], [21, 24], [0, 0], [11, 12]],
                'prod': [[3, 8], [315, 480], [1, 1], [11, 12]],
                'mean': [[2, 3], [7, 8], [float('nan'), float('nan')], [11, 12]],
                'min': [[1, 2], [5, 6], [float('inf'), float('inf')], [11, 12]],
                'max': [[3, 4], [9, 10], [-float('inf'), -float('inf')], [11, 12]],
            },
            {
                'src': [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]],
                'index': [[0, 0, 1, 1, 1, 3], [0, 0, 0, 1, 1, 2]],
                'indptr': [[0, 2, 5, 5, 6], [0, 3, 5, 6, 6]],
                'sum': [[4, 21, 0, 11], [12, 18, 12, 0]],
                'prod': [[3, 315, 1, 11], [48, 80, 12, 1]],
                'mean': [[2, 7, float('nan'), 11], [4, 9, 12, float('nan')]],
                'min': [[1, 5, float('inf'), 11], [2, 8, 12, float('inf')]],
                'max': [[3, 9, -float('inf'), 11], [6, 10, 12, -float('inf')]],
            },
            {
                'src': [[[1, 2], [3, 4], [5, 6]], [[7, 9], [10, 11], [12, 13]]],
                'index': [[0, 0, 1], [0, 2, 2]],
                'indptr': [[0, 2, 3, 3], [0, 1, 1, 3]],
                'sum': [[[4, 6], [5, 6], [0, 0]], [[7, 9], [0, 0], [22, 24]]],
                'prod': [[[3, 8], [5, 6], [1, 1]], [[7, 9], [1, 1], [120, 143]]],
                'mean': [[[2, 3], [5, 6], [float('nan'), float('nan')]],
                         [[7, 9], [float('nan'), float('nan')], [11, 12]]],
                'min': [[[1, 2], [5, 6], [float('inf'), float('inf')]],
                        [[7, 9], [float('inf'), float('inf')], [10, 11]]],
                'max': [[[3, 4], [5, 6], [-float('inf'), -float('inf')]],
                        [[7, 9], [-float('inf'), -float('inf')], [12, 13]]],
            },
            {
                'src': [[1, 3], [2, 4]],
                'index': [[0, 0], [0, 0]],
                'indptr': [[0, 2], [0, 2]],
                'sum': [[4], [6]],
                'prod': [[3], [8]],
                'mean': [[2], [3]],
                'min': [[1], [2]],
                'max': [[3], [4]],
            },
            {
                'src': [[[1, 1], [3, 3]], [[2, 2], [4, 4]]],
                'index': [[0, 0], [0, 0]],
                'indptr': [[0, 2], [0, 2]],
                'sum': [[[4, 4]], [[6, 6]]],
                'prod': [[[3, 3]], [[8, 8]]],
                'mean': [[[2, 2]], [[3, 3]]],
                'min': [[[1, 1]], [[2, 2]]],
                'max': [[[3, 3]], [[4, 4]]],
            },
        ]
        for test in tests:
            data = torch.tensor(test['src'], dtype=val_dtype, device=device, requires_grad=True)
            indptr = torch.tensor(test['indptr'], dtype=length_dtype, device=device)
            dim = indptr.ndim - 1
            # calculate lengths from indptr
            lengths = torch.diff(indptr, dim=dim)
            expected = torch.tensor(test[reduce], dtype=val_dtype, device=device)

            actual_result = torch._segment_reduce(
                data=data,
                reduce=reduce,
                lengths=lengths,
                axis=dim,
                unsafe=True,
            )
            self.assertEqual(actual_result, expected)

            # test offsets
            actual_result = torch._segment_reduce(
                data=data,
                reduce=reduce,
                offsets=indptr,
                axis=dim,
                unsafe=True,
            )
            self.assertEqual(actual_result, expected)

            if val_dtype == torch.float64:
                def fn(x, mode='lengths'):
                    initial = 1
                    # supply initial values to prevent gradcheck from failing for 0 length segments
                    # where nan/inf are reduction identities that produce nans when calculating the numerical jacobian
                    if reduce == 'min':
                        initial = 1000
                    elif reduce == 'max':
                        initial = -1000
                    segment_reduce_args = (x, reduce)
                    segment_reduce_kwargs = dict(axis=dim, unsafe=True, initial=initial)
                    if mode == 'lengths':
                        segment_reduce_kwargs[mode] = lengths
                    elif mode == 'offsets':
                        segment_reduce_kwargs[mode] = indptr
                    return torch._segment_reduce(*segment_reduce_args, **segment_reduce_kwargs)
                self.assertTrue(gradcheck(partial(fn, mode='lengths'), (data.detach().clone().requires_grad_(True))))
                self.assertTrue(gradcheck(partial(fn, mode='offsets'), (data.detach().clone().requires_grad_(True))))


    @dtypes(
        *product(
            (torch.half, torch.bfloat16, torch.float, torch.double),
            (torch.int, torch.int64),
        )
    )
    def test_multi_d(self, device, dtypes):
        val_dtype, _ = dtypes
        axis = 0
        lengths = [0, 2, 3, 0]
        data = np.arange(50).reshape(5, 2, 5).tolist()
        expected_grad = []

        # TODO: calculate grad and check correctness
        check_backward = False

        for reduction in reductions:
            initial_value = 0
            if reduction == "max":
                expected_result = [
                    np.full((2, 5), initial_value).tolist(),
                    np.max(data[:2], axis=0).tolist(),
                    np.max(data[2:], axis=0).tolist(),
                    np.full((2, 5), initial_value).tolist(),
                ]
            elif reduction == "mean":
                expected_result = [
                    np.full((2, 5), initial_value).tolist(),
                    np.mean(data[:2], axis=0).tolist(),
                    np.mean(data[2:], axis=0).tolist(),
                    np.full((2, 5), initial_value).tolist(),
                ]
            elif reduction == "min":
                initial_value = 1000  # some high number
                expected_result = [
                    np.full((2, 5), initial_value).tolist(),
                    np.min(data[:2], axis=0).tolist(),
                    np.min(data[2:], axis=0).tolist(),
                    np.full((2, 5), initial_value).tolist(),
                ]
            elif reduction == "sum":
                expected_result = [
                    np.full((2, 5), initial_value).tolist(),
                    np.sum(data[:2], axis=0).tolist(),
                    np.sum(data[2:], axis=0).tolist(),
                    np.full((2, 5), initial_value).tolist(),
                ]
            elif reduction == "prod":
                initial_value = 1
                expected_result = [
                    np.full((2, 5), initial_value).tolist(),
                    np.prod(data[:2], axis=0).tolist(),
                    np.prod(data[2:], axis=0).tolist(),
                    np.full((2, 5), initial_value).tolist(),
                ]
            for unsafe in [True, False]:
                self._test_common(
                    reduction,
                    device,
                    val_dtype,
                    unsafe,
                    axis,
                    initial_value,
                    data,
                    lengths,
                    expected_result,
                    expected_grad,
                    check_backward,
                )

    @dtypes(torch.int, torch.int64)
    def test_unsafe_flag(self, device, dtype):
        length_type = dtype
        lengths = torch.tensor([0, 2, 3, 0], device=device, dtype=length_type)
        data = torch.arange(6, dtype=torch.float, device=device)

        # test for error on 1-D lengths
        with self.assertRaisesRegex(RuntimeError, "Expected all rows of lengths along axis"):
            torch._segment_reduce(data, 'sum', lengths=lengths, axis=0, unsafe=False)

        # test for error on multi-D lengths
        nd_lengths = torch.tensor([[0, 3, 3, 0], [2, 3, 0, 0]], dtype=length_type, device=device)
        nd_data = torch.arange(12, dtype=torch.float, device=device).reshape(2, 6)
        with self.assertRaisesRegex(RuntimeError, "Expected all rows of lengths along axis"):
            torch._segment_reduce(nd_data, 'sum', lengths=nd_lengths, axis=1, unsafe=False)

    @skipIfXpu(msg="See https://github.com/intel/torch-xpu-ops/issues/6182")
    @dtypes(torch.half, torch.bfloat16)
    def test_reduced_precision_accumulation(self, device, dtype):
        # See https://github.com/pytorch/pytorch/issues/204045
        lengths = torch.tensor([4096], device=device)
        offsets = torch.tensor([0, 4096], device=device)
        # 1-D and N-D outputs take different code paths on CUDA
        for shape, reduction, kwargs in product(((4096,), (4096, 2)), ("sum", "mean"), ({"lengths": lengths}, {"offsets": offsets})):
            data = torch.ones(shape, dtype=dtype, device=device)
            actual = torch.segment_reduce(data, reduction, **kwargs)
            self.assertEqual(actual, data.float().sum(0, keepdim=True).div_(4096 if reduction == "mean" else 1).to(dtype))




instantiate_device_type_tests(TestSegmentReductions, globals(), allow_xpu=True)


class TestSegmentReductionsBackward(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("mode", ["lengths", "offsets"])
    @dtypes(torch.float, torch.bfloat16)
    def test_prod_backward_subnormal_rounding(self, device, dtype, mode):
        tiny = torch.finfo(dtype).tiny
        bits = 23 if dtype == torch.float else 7
        values = torch.tensor([
            [0, tiny, 0.5, 2**126, 2],
            [0, tiny, 2.0**(-bits - 1), 2**126, 2**(bits + 1)],
            [0, -tiny, 0.5, 1, 1],
            [0, tiny, 3 * 2.0**(-bits - 1), 2**126, 2**bits],
        ], dtype=dtype)
        backward = torch.ops.aten._segment_reduce_backward
        for size in (5, 1024):
            data = torch.ones(4, size, dtype=dtype)
            data[:, :5] = values
            metadata = torch.full((4, 1), size, dtype=torch.long)
            if mode == "offsets":
                metadata = torch.cat((torch.zeros_like(metadata), metadata), 1)
            for initial in (None, 0.5):
                kwargs = {mode: metadata, "axis": 1, "initial": initial}
                saved = torch.segment_reduce(data, "prod", **kwargs)
                grad = torch.ones_like(saved)
                expected = backward(grad, saved, data, "prod", **kwargs)
                actual_data = data.to(device).detach().requires_grad_()
                kwargs[mode] = metadata.to(device)
                actual = backward(grad.to(device), saved.to(device), actual_data.detach(), "prod", **kwargs)
                # Compare bits on CPU, including subnormals and signed zeros.
                int_dtype = torch.int32 if dtype == torch.float else torch.int16
                self.assertEqual(actual.cpu().view(int_dtype), expected.view(int_dtype))
                torch.segment_reduce(actual_data, "prod", **kwargs).backward(grad.to(device))
                self.assertEqual(actual_data.grad.cpu().view(int_dtype), expected.view(int_dtype))

    @parametrize("reduce", ["sum", "mean", "max", "min", "prod"])
    @parametrize("mode", ["lengths", "offsets"])
    @dtypes(torch.bfloat16)
    def test_backward_parallel(self, device, dtype, reduce, mode):
        data = torch.ones(2, 8192, dtype=dtype)
        # Non-representable BF16 lengths exercise rounded parallel divisors.
        lengths = torch.tensor([[2049, 0, 6143], [4097, 4095, 0]])
        grad = torch.tensor([[1, 0, -1], [2, 1, 0]], dtype=dtype)
        if reduce == "prod":
            data[0, 0] = 0
            data[1, 4097] = float("nan")
        elif reduce in ("max", "min"):
            data[0, :2] = float("nan")
        saved = torch.segment_reduce(data, reduce, lengths=lengths, axis=1)
        backward = torch.ops.aten._segment_reduce_backward
        expected = backward(grad, saved, data, reduce, lengths=lengths, axis=1)
        metadata = lengths
        if mode == "offsets":
            metadata = torch.cat((torch.zeros_like(lengths[:, :1]), lengths.cumsum(1)), 1)
        actual_data = data.to(device).detach().requires_grad_()
        kwargs = {mode: metadata.to(device), "axis": 1}
        actual = backward(grad.to(device), saved.to(device), actual_data.detach(), reduce, **kwargs)
        self.assertEqual(actual, expected.to(device), atol=0, rtol=0)
        output = torch.segment_reduce(actual_data, reduce, **kwargs)
        output.backward(grad.to(device))
        self.assertEqual(actual_data.grad, expected.to(device), atol=0, rtol=0)

    @dtypes(torch.float, torch.half, torch.bfloat16)
    def test_prod_backward_zero_and_nan(self, device, dtype):
        big = torch.finfo(dtype).max
        data = torch.tensor([0, big, 2, 0, -0.0, -2, float("nan"), 4], dtype=dtype, device=device)
        lengths = torch.tensor([4, 2, 2], device=device)
        output = torch.tensor([0, 0, float("nan")], dtype=dtype, device=device)
        grad = torch.ones(3, dtype=dtype, device=device)
        backward = partial(torch.ops.aten._segment_reduce_backward, grad, output, data, "prod", lengths=lengths)
        # The exclusive product of a zero input is accumulated in index order and rounded to dtype at
        # every step, so big * 2 overflows to inf before being multiplied by the second zero
        for initial, expected in (
            (None, [float("nan"), 0, 0, 0, -2, -0.0, 4, float("nan")]),
            (3, [float("nan"), 0, 0, 0, -6, -0.0, 12, float("nan")]),
        ):
            actual = backward(initial=initial)
            expected = torch.tensor(expected, dtype=dtype, device=device)
            self.assertEqual(actual, expected, atol=0, rtol=0)
            self.assertTrue(actual[5].signbit())
        if dtype == torch.half:
            with self.assertRaisesRegex(RuntimeError, "cannot be converted"):
                backward(initial=70000)

    @parametrize("reduce", ["max", "min"])
    @dtypes(torch.float, torch.half, torch.bfloat16)
    def test_extrema_backward_ties(self, device, dtype, reduce):
        sign = 1 if reduce == "max" else -1
        data = torch.tensor([3, 1, 3, 2, 2, float("nan"), 1], dtype=dtype, device=device) * sign
        data.requires_grad_()
        lengths = torch.tensor([3, 2, 2], device=device)
        grad = torch.tensor([4, -4, 5], dtype=dtype, device=device)
        torch.segment_reduce(data, reduce, lengths=lengths).backward(grad)
        # Like CPU and CUDA, negative gradients are not split between ties, see #201633
        self.assertEqual(data.grad, torch.tensor([2, 0, 2, -4, -4, 5, 0], dtype=dtype, device=device))
        # An initial value that wins gets the whole gradient, one that ties only counts the data
        data = torch.tensor([3, 1], dtype=dtype, device=device, requires_grad=True)
        lengths = torch.tensor([2], device=device)
        for initial, expected in ((5 * sign, [0, 0]), (3 * sign, [1, 0])):
            data.grad = None
            torch.segment_reduce(data * sign, reduce, lengths=lengths, initial=initial).sum().backward()
            self.assertEqual(data.grad, torch.tensor(expected, dtype=dtype, device=device) * sign)

    @dtypes(torch.float, torch.half, torch.bfloat16)
    def test_mean_backward_rounded_divisor(self, device, dtype):
        data = torch.ones(257, dtype=dtype, device=device, requires_grad=True)
        torch.segment_reduce(data, "mean", lengths=torch.tensor([257], device=device)).sum().backward()
        # The length is rounded to dtype before dividing, so bfloat16 divides by 256
        expected = torch.ones((), dtype=dtype) / torch.tensor(257, dtype=dtype)
        self.assertEqual(data.grad, expected.expand(257).to(device), atol=0, rtol=0)

    @parametrize("use_offsets", [True, False])
    @parametrize("index_dtype", [torch.int, torch.long])
    def test_backward_layout(self, device, use_offsets, index_dtype):
        data = torch.randn(2, 3, 6, device=device).transpose(1, 2).requires_grad_()
        if use_offsets:
            # Skipped prefix, empty segment and unused tail
            offsets = [[1, 3, 3, 5], [0, 2, 6, 6]]
            kwargs = {"offsets": torch.tensor(offsets, dtype=index_dtype, device=device)}
        else:
            lengths = [[2, 0, 3], [2, 4, 0]]
            offsets = [[0, *np.cumsum(row).tolist()] for row in lengths]
            kwargs = {"lengths": torch.tensor(lengths, dtype=index_dtype, device=device), "unsafe": True}
        grad = torch.randn(2, 3, 3, device=device)
        torch.segment_reduce(data, "sum", axis=1, **kwargs).backward(grad)
        expected = torch.zeros(2, 6, 3, device=device)
        for b, row in enumerate(offsets):
            for s in range(3):
                expected[b, row[s]:row[s + 1]] = grad[b, s]
        self.assertEqual(data.grad, expected, atol=0, rtol=0)


class TestSegmentReductionsBackwardMPSOnly(TestCase):
    hw_classification = HardwareClassification.MPS

    @onlyMPS
    def test_backward_size_one_strides(self, device):
        # Contiguous tensors may carry arbitrary strides on size-one dims; CPU and CUDA read
        # stride(axis) here (#203893), so this only runs on MPS
        grad = torch.empty_strided((2, 1, 3), (3, 7, 1), device=device).copy_(torch.arange(6.0).view(2, 1, 3))
        data = torch.randn(2, 4, 3, device=device)
        lengths = torch.full((2, 1), 4, device=device)
        actual = torch.ops.aten._segment_reduce_backward(grad, grad, data, "sum", lengths=lengths, axis=1)
        self.assertEqual(actual, grad.expand(2, 4, 3))

    @onlyMPS
    def test_backward_scalar_data_raises(self, device):
        data = torch.tensor(1.0, device=device)
        grad = torch.ones(1, device=device)
        lengths = torch.ones(1, dtype=torch.long, device=device)
        with self.assertRaisesRegex(RuntimeError, "axis 0 is out of range"):
            torch.ops.aten._segment_reduce_backward(grad, grad, data, "sum", lengths=lengths, axis=0)

    @onlyMPS
    @parametrize("boundary", [255, 256])
    def test_backward_invalid_parallel_boundary(self, device, boundary):
        data = torch.ones(2, 4, device=device)
        offsets = torch.zeros(2, 513, dtype=torch.long, device=device)
        offsets[:, -1] = 4
        offsets[1, boundary] = 3
        grad = torch.ones(2, 512, device=device)
        with self.assertRaisesRegex(torch.AcceleratorError, "lengths or offsets in row 1"):
            actual = torch.ops.aten._segment_reduce_backward(grad, grad, data, "sum", offsets=offsets, axis=1)
            torch.mps.synchronize()
        self.assertEqual(actual, torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=data.dtype, device=device))

    @onlyMPS
    def test_backward_invalid_rows_raise(self, device):
        data = torch.randn(2, 4, device=device)
        grad = torch.ones(2, 3, device=device)
        for kwargs in (
            # Overlapping segments
            {"offsets": torch.tensor([[0, 1, 2, 4], [0, 3, 1, 4]], device=device)},
            # Negative length
            {"lengths": torch.tensor([[1, 1, 2], [2, -1, 3]], device=device)},
            # Lengths whose int64 cumulative sum wraps around to the axis size
            {"lengths": torch.tensor([[1, 1, 2], [2**63 - 1, 2**63 - 1, 6]], device=device)},
        ):
            with self.assertRaisesRegex(torch.AcceleratorError, "lengths or offsets in row 1"):
                actual = torch.ops.aten._segment_reduce_backward(grad, grad, data, "sum", axis=1, **kwargs)
                torch.mps.synchronize()
            # The invalid row is left untouched while valid rows are still computed
            self.assertEqual(actual, torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=data.dtype, device=device))


instantiate_device_type_tests(TestSegmentReductionsBackward, globals(), allow_mps=True)
instantiate_device_type_tests(
    TestSegmentReductionsBackwardMPSOnly, globals(), allow_mps=True, only_for="mps"
)

if __name__ == "__main__":
    run_tests()
