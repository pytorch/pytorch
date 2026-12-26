# Owner(s): ["module: tests"]

import math
import operator
import random
import warnings
from functools import reduce
from itertools import product

import numpy as np

import torch
from torch import tensor
from torch.testing import make_tensor
from torch.testing._internal.common_cuda import evaluate_gfx_arch_within
from torch.testing._internal.common_device_type import (
    dtypes,
    dtypesIfCPU,
    dtypesIfCUDA,
    dtypesIfMPS,
    dtypesIfXPU,
    expectedFailureMPS,
    instantiate_device_type_tests,
    largeMPSBufferTest,
    largeTensorTest,
    onlyAccelerator,
    skipCUDAIf,
    skipXLA,
    skipXPUIf,
    tol,
    toleranceOverride,
)
from torch.testing._internal.common_dtype import (
    all_mps_types_and,
    all_types_and,
    all_types_and_complex_and,
    all_types_complex_float8_and,
    highest_precision_float,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    parametrize,
    run_tests,
    serialTest,
    skipIfTorchDynamo,
    subtest,
    TEST_ACCELERATOR,
    TestCase,
    xfailIfTorchDynamo,
)


class TestIndexing(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_errors_index_copy(self):
        # We do not test the GPU as the CUDA_ASSERT would break the CUDA context
        device = "cpu"

        idx_dim = 8
        tgt_dim = 5
        batch_dim = 3

        # Too large of an index
        a = torch.randn(batch_dim, tgt_dim, device=device)
        idx = torch.full((idx_dim,), tgt_dim, device=device)
        c = torch.zeros(batch_dim, idx_dim, device=device)
        with self.assertRaises(IndexError):
            a.index_copy_(1, idx, c)

        # Too small (negative indices)
        idx = torch.full((idx_dim,), -1, device=device)
        with self.assertRaises(IndexError):
            a.index_copy_(1, idx, c)

        # Too small (very negative indices) - they should be unsupported even
        # when support for negative indices is implemented for index_copy_
        idx = torch.full((idx_dim,), -tgt_dim - 1, device=device)
        with self.assertRaises(IndexError):
            a.index_copy_(1, idx, c)

    @skipIfTorchDynamo("Minimal wrapper subclass only implements eager indexing ops")
    def test_basic_indexing_uses_sym_sizes(self):
        class Wrapper(torch.Tensor):
            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                if func == torch.ops.aten.sym_size.default:
                    return (2, 3)
                if func == torch.ops.aten.dim.default:
                    return 2
                if func == torch.ops.aten.select.int:
                    return torch.empty(2, 3).select(args[1], args[2])
                return NotImplemented

        x = torch.Tensor._make_wrapper_subclass(
            Wrapper, (4, 5), dispatch_sizes_strides_policy="sizes"
        )
        self.assertEqual(x[0].shape, (3,))
        self.assertEqual(x[:, 0].shape, (2,))
        with self.assertRaisesRegex(IndexError, "dimension 0 with size 2"):
            x[2]
        with self.assertRaisesRegex(IndexError, "dimension 1 with size 3"):
            x[:, 3]

    def test_index_no_defined_indices_meta(self):
        # The meta implementation lives in meta_index_Tensor and must
        # agree with eager aten::index on all-undefined indices and on
        # 0-dim bool/byte masks.
        t = torch.arange(6.0).reshape(2, 3)
        t_meta = torch.arange(6.0, device="meta").reshape(2, 3)

        self.assertEqual(torch.ops.aten.index.Tensor(t_meta, [None]).shape, t.shape)

        # a lone 0-dim mask is rejected, like eager; mixed lists keep
        # the remaining index tensors
        with self.assertRaisesRegex(IndexError, "0-dim bool/byte indices"):
            torch.ops.aten.index.Tensor(t_meta, [torch.tensor(False, device="meta")])
        mixed = [torch.tensor(True, device="meta"), torch.tensor([0], device="meta")]
        self.assertEqual(torch.ops.aten.index.Tensor(t_meta, mixed).shape, (1, 3))

        # the raw indices list is length-checked before the expansion
        # loop, like the C++ META function
        t_meta_1d = torch.zeros(3, device="meta")
        with self.assertRaisesRegex(IndexError, "too many indices"):
            torch.ops.aten.index.Tensor(t_meta_1d, mixed)


class TestIndexingDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_index(self, device):
        def consec(size, start=1):
            sequence = torch.ones(torch.tensor(size).prod(0)).cumsum(0)
            sequence.add_(start - 1)
            return sequence.view(*size)

        reference = consec((3, 3, 3)).to(device)

        # empty tensor indexing
        self.assertEqual(
            reference[torch.LongTensor().to(device)], reference.new(0, 3, 3)
        )

        self.assertEqual(reference[0], consec((3, 3)), atol=0, rtol=0)
        self.assertEqual(reference[1], consec((3, 3), 10), atol=0, rtol=0)
        self.assertEqual(reference[2], consec((3, 3), 19), atol=0, rtol=0)
        self.assertEqual(reference[0, 1], consec((3,), 4), atol=0, rtol=0)
        self.assertEqual(reference[0:2], consec((2, 3, 3)), atol=0, rtol=0)
        self.assertEqual(reference[2, 2, 2], 27, atol=0, rtol=0)
        self.assertEqual(reference[:], consec((3, 3, 3)), atol=0, rtol=0)

        # indexing with Ellipsis
        self.assertEqual(
            reference[..., 2],
            torch.tensor([[3.0, 6.0, 9.0], [12.0, 15.0, 18.0], [21.0, 24.0, 27.0]]),
            atol=0,
            rtol=0,
        )
        self.assertEqual(
            reference[0, ..., 2], torch.tensor([3.0, 6.0, 9.0]), atol=0, rtol=0
        )
        self.assertEqual(reference[..., 2], reference[:, :, 2], atol=0, rtol=0)
        self.assertEqual(reference[0, ..., 2], reference[0, :, 2], atol=0, rtol=0)
        self.assertEqual(reference[0, 2, ...], reference[0, 2], atol=0, rtol=0)
        self.assertEqual(reference[..., 2, 2, 2], 27, atol=0, rtol=0)
        self.assertEqual(reference[2, ..., 2, 2], 27, atol=0, rtol=0)
        self.assertEqual(reference[2, 2, ..., 2], 27, atol=0, rtol=0)
        self.assertEqual(reference[2, 2, 2, ...], 27, atol=0, rtol=0)
        self.assertEqual(reference[...], reference, atol=0, rtol=0)

        reference_5d = consec((3, 3, 3, 3, 3)).to(device)
        self.assertEqual(
            reference_5d[..., 1, 0], reference_5d[:, :, :, 1, 0], atol=0, rtol=0
        )
        self.assertEqual(
            reference_5d[2, ..., 1, 0], reference_5d[2, :, :, 1, 0], atol=0, rtol=0
        )
        self.assertEqual(
            reference_5d[2, 1, 0, ..., 1], reference_5d[2, 1, 0, :, 1], atol=0, rtol=0
        )
        self.assertEqual(reference_5d[...], reference_5d, atol=0, rtol=0)

        # LongTensor indexing
        reference = consec((5, 5, 5)).to(device)
        idx = torch.LongTensor([2, 4]).to(device)
        self.assertEqual(reference[idx], torch.stack([reference[2], reference[4]]))
        # TODO: enable one indexing is implemented like in numpy
        # self.assertEqual(reference[2, idx], torch.stack([reference[2, 2], reference[2, 4]]))
        # self.assertEqual(reference[3, idx, 1], torch.stack([reference[3, 2], reference[3, 4]])[:, 1])

        # None indexing
        self.assertEqual(reference[2, None], reference[2].unsqueeze(0))
        self.assertEqual(
            reference[2, None, None], reference[2].unsqueeze(0).unsqueeze(0)
        )
        self.assertEqual(reference[2:4, None], reference[2:4].unsqueeze(1))
        self.assertEqual(
            reference[None, 2, None, None],
            reference.unsqueeze(0)[:, 2].unsqueeze(0).unsqueeze(0),
        )
        self.assertEqual(
            reference[None, 2:5, None, None],
            reference.unsqueeze(0)[:, 2:5].unsqueeze(2).unsqueeze(2),
        )

        # indexing 0-length slice
        self.assertEqual(torch.empty(0, 5, 5), reference[slice(0)])
        self.assertEqual(torch.empty(0, 5), reference[slice(0), 2])
        self.assertEqual(torch.empty(0, 5), reference[2, slice(0)])
        self.assertEqual(torch.tensor([]), reference[2, 1:1, 2])

        # indexing with step
        reference = consec((10, 10, 10)).to(device)
        self.assertEqual(reference[1:5:2], torch.stack([reference[1], reference[3]], 0))
        self.assertEqual(
            reference[1:6:2], torch.stack([reference[1], reference[3], reference[5]], 0)
        )
        self.assertEqual(reference[1:9:4], torch.stack([reference[1], reference[5]], 0))
        self.assertEqual(
            reference[2:4, 1:5:2],
            torch.stack([reference[2:4, 1], reference[2:4, 3]], 1),
        )
        self.assertEqual(
            reference[3, 1:6:2],
            torch.stack([reference[3, 1], reference[3, 3], reference[3, 5]], 0),
        )
        self.assertEqual(
            reference[None, 2, 1:9:4],
            torch.stack([reference[2, 1], reference[2, 5]], 0).unsqueeze(0),
        )
        self.assertEqual(
            reference[:, 2, 1:6:2],
            torch.stack(
                [reference[:, 2, 1], reference[:, 2, 3], reference[:, 2, 5]], 1
            ),
        )

        lst = [list(range(i, i + 10)) for i in range(0, 100, 10)]
        _make_tensor = (
            torch.DoubleTensor if not device.startswith("mps") else torch.FloatTensor
        )
        tensor = _make_tensor(lst).to(device)
        for _ in range(100):
            idx1_start = random.randrange(10)
            idx1_end = idx1_start + random.randrange(1, 10 - idx1_start + 1)
            idx1_step = random.randrange(1, 8)
            idx1 = slice(idx1_start, idx1_end, idx1_step)
            if random.randrange(2) == 0:
                idx2_start = random.randrange(10)
                idx2_end = idx2_start + random.randrange(1, 10 - idx2_start + 1)
                idx2_step = random.randrange(1, 8)
                idx2 = slice(idx2_start, idx2_end, idx2_step)
                lst_indexed = [l[idx2] for l in lst[idx1]]
                tensor_indexed = tensor[idx1, idx2]
            else:
                lst_indexed = lst[idx1]
                tensor_indexed = tensor[idx1]
            self.assertEqual(_make_tensor(lst_indexed), tensor_indexed)

        self.assertRaises(ValueError, lambda: reference[1:9:0])
        self.assertRaises(ValueError, lambda: reference[1:9:-1])

        self.assertRaises(IndexError, lambda: reference[1, 1, 1, 1])
        self.assertRaises(IndexError, lambda: reference[1, 1, 1, 1:1])
        self.assertRaises(IndexError, lambda: reference[3, 3, 3, 3, 3, 3, 3, 3])

        self.assertRaises(IndexError, lambda: reference[0.0])
        self.assertRaises(TypeError, lambda: reference[0.0:2.0])
        self.assertRaises(IndexError, lambda: reference[0.0, 0.0:2.0])
        self.assertRaises(IndexError, lambda: reference[0.0, :, 0.0:2.0])
        self.assertRaises(IndexError, lambda: reference[0.0, ..., 0.0:2.0])
        self.assertRaises(IndexError, lambda: reference[0.0, :, 0.0])

        def delitem():
            del reference[0]

        self.assertRaises(TypeError, delitem)

    @dtypes(torch.half, torch.double)
    def test_advancedindex(self, device, dtype):
        # Tests for Integer Array Indexing, Part I - Purely integer array
        # indexing

        def consec(size, start=1):
            # Creates the sequence in float since CPU half doesn't support the
            # needed operations. Converts to dtype before returning.
            numel = reduce(operator.mul, size, 1)
            sequence = torch.ones(numel, dtype=torch.float, device=device).cumsum(0)
            sequence.add_(start - 1)
            return sequence.view(*size).to(dtype=dtype)

        # pick a random valid indexer type
        def ri(indices):
            choice = random.randint(0, 2)
            if choice == 0:
                return torch.LongTensor(indices).to(device)
            elif choice == 1:
                return list(indices)
            else:
                return tuple(indices)

        def validate_indexing(x):
            self.assertEqual(x[[0]], consec((1,)))
            self.assertEqual(x[ri([0]),], consec((1,)))
            self.assertEqual(x[ri([3]),], consec((1,), 4))
            self.assertEqual(x[[2, 3, 4]], consec((3,), 3))
            self.assertEqual(x[ri([2, 3, 4]),], consec((3,), 3))
            self.assertEqual(
                x[ri([0, 2, 4]),], torch.tensor([1, 3, 5], dtype=dtype, device=device)
            )

        def validate_setting(x):
            x[[0]] = -2
            self.assertEqual(x[[0]], torch.tensor([-2], dtype=dtype, device=device))
            x[[0]] = -1
            self.assertEqual(
                x[ri([0]),], torch.tensor([-1], dtype=dtype, device=device)
            )
            x[[2, 3, 4]] = 4
            self.assertEqual(
                x[[2, 3, 4]], torch.tensor([4, 4, 4], dtype=dtype, device=device)
            )
            x[ri([2, 3, 4]),] = 3
            self.assertEqual(
                x[ri([2, 3, 4]),], torch.tensor([3, 3, 3], dtype=dtype, device=device)
            )
            x[ri([0, 2, 4]),] = torch.tensor([5, 4, 3], dtype=dtype, device=device)
            self.assertEqual(
                x[ri([0, 2, 4]),], torch.tensor([5, 4, 3], dtype=dtype, device=device)
            )

        # Only validates indexing and setting for Halves
        if dtype == torch.half:
            reference = consec((10,))
            validate_indexing(reference)
            validate_setting(reference)
            return

        # Case 1: Purely Integer Array Indexing
        reference = consec((10,))
        validate_indexing(reference)

        # setting values
        validate_setting(reference)

        # Tensor with stride != 1
        # strided is [1, 3, 5, 7]
        reference = consec((10,))
        strided = torch.tensor((), dtype=dtype, device=device)
        strided.set_(
            reference.untyped_storage(),
            storage_offset=0,
            size=torch.Size([4]),
            stride=[2],
        )

        self.assertEqual(strided[[0]], torch.tensor([1], dtype=dtype, device=device))
        self.assertEqual(
            strided[ri([0]),], torch.tensor([1], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[ri([3]),], torch.tensor([7], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[[1, 2]], torch.tensor([3, 5], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[ri([1, 2]),], torch.tensor([3, 5], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[ri([[2, 1], [0, 3]]),],
            torch.tensor([[5, 3], [1, 7]], dtype=dtype, device=device),
        )

        # stride is [4, 8]
        strided = torch.tensor((), dtype=dtype, device=device)
        strided.set_(
            reference.untyped_storage(),
            storage_offset=4,
            size=torch.Size([2]),
            stride=[4],
        )
        self.assertEqual(strided[[0]], torch.tensor([5], dtype=dtype, device=device))
        self.assertEqual(
            strided[ri([0]),], torch.tensor([5], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[ri([1]),], torch.tensor([9], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[[0, 1]], torch.tensor([5, 9], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[ri([0, 1]),], torch.tensor([5, 9], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[ri([[0, 1], [1, 0]]),],
            torch.tensor([[5, 9], [9, 5]], dtype=dtype, device=device),
        )

        # reference is 1 2
        #              3 4
        #              5 6
        reference = consec((3, 2))
        self.assertEqual(
            reference[ri([0, 1, 2]), ri([0])],
            torch.tensor([1, 3, 5], dtype=dtype, device=device),
        )
        self.assertEqual(
            reference[ri([0, 1, 2]), ri([1])],
            torch.tensor([2, 4, 6], dtype=dtype, device=device),
        )
        self.assertEqual(reference[ri([0]), ri([0])], consec((1,)))
        self.assertEqual(reference[ri([2]), ri([1])], consec((1,), 6))
        self.assertEqual(
            reference[(ri([0, 0]), ri([0, 1]))],
            torch.tensor([1, 2], dtype=dtype, device=device),
        )
        self.assertEqual(
            reference[(ri([0, 1, 1, 0, 2]), ri([1]))],
            torch.tensor([2, 4, 4, 2, 6], dtype=dtype, device=device),
        )
        self.assertEqual(
            reference[(ri([0, 0, 1, 1]), ri([0, 1, 0, 0]))],
            torch.tensor([1, 2, 3, 3], dtype=dtype, device=device),
        )

        rows = ri([[0, 0], [1, 2]])
        columns = ([0],)
        self.assertEqual(
            reference[rows, columns],
            torch.tensor([[1, 1], [3, 5]], dtype=dtype, device=device),
        )

        rows = ri([[0, 0], [1, 2]])
        columns = ri([1, 0])
        self.assertEqual(
            reference[rows, columns],
            torch.tensor([[2, 1], [4, 5]], dtype=dtype, device=device),
        )
        rows = ri([[0, 0], [1, 2]])
        columns = ri([[0, 1], [1, 0]])
        self.assertEqual(
            reference[rows, columns],
            torch.tensor([[1, 2], [4, 5]], dtype=dtype, device=device),
        )

        # setting values
        reference[ri([0]), ri([1])] = -1
        self.assertEqual(
            reference[ri([0]), ri([1])], torch.tensor([-1], dtype=dtype, device=device)
        )
        reference[ri([0, 1, 2]), ri([0])] = torch.tensor(
            [-1, 2, -4], dtype=dtype, device=device
        )
        self.assertEqual(
            reference[ri([0, 1, 2]), ri([0])],
            torch.tensor([-1, 2, -4], dtype=dtype, device=device),
        )
        reference[rows, columns] = torch.tensor(
            [[4, 6], [2, 3]], dtype=dtype, device=device
        )
        self.assertEqual(
            reference[rows, columns],
            torch.tensor([[4, 6], [2, 3]], dtype=dtype, device=device),
        )

        # Verify still works with Transposed (i.e. non-contiguous) Tensors

        reference = torch.tensor(
            [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=dtype, device=device
        ).t_()

        # Transposed: [[0, 4, 8],
        #              [1, 5, 9],
        #              [2, 6, 10],
        #              [3, 7, 11]]

        self.assertEqual(
            reference[ri([0, 1, 2]), ri([0])],
            torch.tensor([0, 1, 2], dtype=dtype, device=device),
        )
        self.assertEqual(
            reference[ri([0, 1, 2]), ri([1])],
            torch.tensor([4, 5, 6], dtype=dtype, device=device),
        )
        self.assertEqual(
            reference[ri([0]), ri([0])], torch.tensor([0], dtype=dtype, device=device)
        )
        self.assertEqual(
            reference[ri([2]), ri([1])], torch.tensor([6], dtype=dtype, device=device)
        )
        self.assertEqual(
            reference[(ri([0, 0]), ri([0, 1]))],
            torch.tensor([0, 4], dtype=dtype, device=device),
        )
        self.assertEqual(
            reference[(ri([0, 1, 1, 0, 3]), ri([1]))],
            torch.tensor([4, 5, 5, 4, 7], dtype=dtype, device=device),
        )
        self.assertEqual(
            reference[(ri([0, 0, 1, 1]), ri([0, 1, 0, 0]))],
            torch.tensor([0, 4, 1, 1], dtype=dtype, device=device),
        )

        rows = ri([[0, 0], [1, 2]])
        columns = ([0],)
        self.assertEqual(
            reference[rows, columns],
            torch.tensor([[0, 0], [1, 2]], dtype=dtype, device=device),
        )

        rows = ri([[0, 0], [1, 2]])
        columns = ri([1, 0])
        self.assertEqual(
            reference[rows, columns],
            torch.tensor([[4, 0], [5, 2]], dtype=dtype, device=device),
        )
        rows = ri([[0, 0], [1, 3]])
        columns = ri([[0, 1], [1, 2]])
        self.assertEqual(
            reference[rows, columns],
            torch.tensor([[0, 4], [5, 11]], dtype=dtype, device=device),
        )

        # setting values
        reference[ri([0]), ri([1])] = -1
        self.assertEqual(
            reference[ri([0]), ri([1])], torch.tensor([-1], dtype=dtype, device=device)
        )
        reference[ri([0, 1, 2]), ri([0])] = torch.tensor(
            [-1, 2, -4], dtype=dtype, device=device
        )
        self.assertEqual(
            reference[ri([0, 1, 2]), ri([0])],
            torch.tensor([-1, 2, -4], dtype=dtype, device=device),
        )
        reference[rows, columns] = torch.tensor(
            [[4, 6], [2, 3]], dtype=dtype, device=device
        )
        self.assertEqual(
            reference[rows, columns],
            torch.tensor([[4, 6], [2, 3]], dtype=dtype, device=device),
        )

        # stride != 1

        # strided is [[1 3 5 7],
        #             [9 11 13 15]]

        reference = torch.arange(0.0, 24, dtype=dtype, device=device).view(3, 8)
        strided = torch.tensor((), dtype=dtype, device=device)
        strided.set_(
            reference.untyped_storage(), 1, size=torch.Size([2, 4]), stride=[8, 2]
        )

        self.assertEqual(
            strided[ri([0, 1]), ri([0])],
            torch.tensor([1, 9], dtype=dtype, device=device),
        )
        self.assertEqual(
            strided[ri([0, 1]), ri([1])],
            torch.tensor([3, 11], dtype=dtype, device=device),
        )
        self.assertEqual(
            strided[ri([0]), ri([0])], torch.tensor([1], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[ri([1]), ri([3])], torch.tensor([15], dtype=dtype, device=device)
        )
        self.assertEqual(
            strided[(ri([0, 0]), ri([0, 3]))],
            torch.tensor([1, 7], dtype=dtype, device=device),
        )
        self.assertEqual(
            strided[(ri([1]), ri([0, 1, 1, 0, 3]))],
            torch.tensor([9, 11, 11, 9, 15], dtype=dtype, device=device),
        )
        self.assertEqual(
            strided[(ri([0, 0, 1, 1]), ri([0, 1, 0, 0]))],
            torch.tensor([1, 3, 9, 9], dtype=dtype, device=device),
        )

        rows = ri([[0, 0], [1, 1]])
        columns = ([0],)
        self.assertEqual(
            strided[rows, columns],
            torch.tensor([[1, 1], [9, 9]], dtype=dtype, device=device),
        )

        rows = ri([[0, 1], [1, 0]])
        columns = ri([1, 2])
        self.assertEqual(
            strided[rows, columns],
            torch.tensor([[3, 13], [11, 5]], dtype=dtype, device=device),
        )
        rows = ri([[0, 0], [1, 1]])
        columns = ri([[0, 1], [1, 2]])
        self.assertEqual(
            strided[rows, columns],
            torch.tensor([[1, 3], [11, 13]], dtype=dtype, device=device),
        )

        # setting values

        # strided is [[10, 11],
        #             [17, 18]]

        reference = torch.arange(0.0, 24, dtype=dtype, device=device).view(3, 8)
        strided = torch.tensor((), dtype=dtype, device=device)
        strided.set_(
            reference.untyped_storage(), 10, size=torch.Size([2, 2]), stride=[7, 1]
        )
        self.assertEqual(
            strided[ri([0]), ri([1])], torch.tensor([11], dtype=dtype, device=device)
        )
        strided[ri([0]), ri([1])] = -1
        self.assertEqual(
            strided[ri([0]), ri([1])], torch.tensor([-1], dtype=dtype, device=device)
        )

        reference = torch.arange(0.0, 24, dtype=dtype, device=device).view(3, 8)
        strided = torch.tensor((), dtype=dtype, device=device)
        strided.set_(
            reference.untyped_storage(), 10, size=torch.Size([2, 2]), stride=[7, 1]
        )
        self.assertEqual(
            strided[ri([0, 1]), ri([1, 0])],
            torch.tensor([11, 17], dtype=dtype, device=device),
        )
        strided[ri([0, 1]), ri([1, 0])] = torch.tensor(
            [-1, 2], dtype=dtype, device=device
        )
        self.assertEqual(
            strided[ri([0, 1]), ri([1, 0])],
            torch.tensor([-1, 2], dtype=dtype, device=device),
        )

        reference = torch.arange(0.0, 24, dtype=dtype, device=device).view(3, 8)
        strided = torch.tensor((), dtype=dtype, device=device)
        strided.set_(
            reference.untyped_storage(), 10, size=torch.Size([2, 2]), stride=[7, 1]
        )

        rows = ri([[0], [1]])
        columns = ri([[0, 1], [0, 1]])
        self.assertEqual(
            strided[rows, columns],
            torch.tensor([[10, 11], [17, 18]], dtype=dtype, device=device),
        )
        strided[rows, columns] = torch.tensor(
            [[4, 6], [2, 3]], dtype=dtype, device=device
        )
        self.assertEqual(
            strided[rows, columns],
            torch.tensor([[4, 6], [2, 3]], dtype=dtype, device=device),
        )

        # Tests using less than the number of dims, and ellipsis

        # reference is 1 2
        #              3 4
        #              5 6
        reference = consec((3, 2))
        self.assertEqual(
            reference[ri([0, 2]),],
            torch.tensor([[1, 2], [5, 6]], dtype=dtype, device=device),
        )
        self.assertEqual(
            reference[ri([1]), ...], torch.tensor([[3, 4]], dtype=dtype, device=device)
        )
        self.assertEqual(
            reference[..., ri([1])],
            torch.tensor([[2], [4], [6]], dtype=dtype, device=device),
        )

        # verify too many indices fails
        with self.assertRaises(IndexError):
            reference[ri([1]), ri([0, 2]), ri([3])]

        # test invalid index fails
        reference = torch.empty(10, dtype=dtype, device=device)
        # can't test cuda/xpu because it is a device assert
        if reference.device.type == "cpu":
            for err_idx in (10, -11):
                with self.assertRaisesRegex(IndexError, r"out of"):
                    reference[err_idx]
                with self.assertRaisesRegex(IndexError, r"out of"):
                    reference[torch.LongTensor([err_idx]).to(device)]
                with self.assertRaisesRegex(IndexError, r"out of"):
                    reference[[err_idx]]

        def tensor_indices_to_np(tensor, indices):
            # convert the Torch Tensor to a numpy array
            tensor = tensor.to(device="cpu")
            npt = tensor.numpy()

            # convert indices
            idxs = tuple(
                i.tolist() if isinstance(i, torch.LongTensor) else i for i in indices
            )

            return npt, idxs

        def get_numpy(tensor, indices):
            npt, idxs = tensor_indices_to_np(tensor, indices)

            # index and return as a Torch Tensor
            return torch.tensor(npt[idxs], dtype=dtype, device=device)

        def set_numpy(tensor, indices, value):
            if not isinstance(value, int):
                if self.device_type != "cpu":
                    value = value.cpu()
                value = value.numpy()

            npt, idxs = tensor_indices_to_np(tensor, indices)
            npt[idxs] = value
            return npt

        def assert_get_eq(tensor, indexer):
            self.assertEqual(tensor[indexer], get_numpy(tensor, indexer))

        def assert_set_eq(tensor, indexer, val):
            pyt = tensor.clone()
            numt = tensor.clone()
            pyt[indexer] = val
            numt = torch.tensor(
                set_numpy(numt, indexer, val), dtype=dtype, device=device
            )
            self.assertEqual(pyt, numt)

        def assert_backward_eq(tensor, indexer):
            cpu = tensor.float().detach().clone().requires_grad_(True)
            outcpu = cpu[indexer]
            gOcpu = torch.rand_like(outcpu)
            outcpu.backward(gOcpu)
            dev = cpu.to(device).detach().requires_grad_(True)
            outdev = dev[indexer]
            outdev.backward(gOcpu.to(device))
            self.assertEqual(cpu.grad, dev.grad)

        def get_set_tensor(indexed, indexer):
            set_size = indexed[indexer].size()
            set_count = indexed[indexer].numel()
            set_tensor = torch.randperm(set_count).view(set_size).double().to(device)
            return set_tensor

        # Tensor is  0  1  2  3  4
        #            5  6  7  8  9
        #           10 11 12 13 14
        #           15 16 17 18 19
        reference = torch.arange(0.0, 20, dtype=dtype, device=device).view(4, 5)

        indices_to_test = [
            # grab the second, fourth columns
            (slice(None), [1, 3]),
            # first, third rows,
            ([0, 2], slice(None)),
            # weird shape
            (slice(None), [[0, 1], [2, 3]]),
            # negatives
            ([-1], [0]),
            ([0, 2], [-1]),
            (slice(None), [-1]),
        ]

        # only test dupes on gets
        get_indices_to_test = indices_to_test + [(slice(None), [0, 1, 1, 2, 2])]

        for indexer in get_indices_to_test:
            assert_get_eq(reference, indexer)
            if self.device_type != "cpu":
                assert_backward_eq(reference, indexer)

        for indexer in indices_to_test:
            assert_set_eq(reference, indexer, 44)
            assert_set_eq(reference, indexer, get_set_tensor(reference, indexer))

        reference = torch.arange(0.0, 160, dtype=dtype, device=device).view(4, 8, 5)

        indices_to_test = [
            (slice(None), slice(None), (0, 3, 4)),
            (slice(None), (2, 4, 5, 7), slice(None)),
            ((2, 3), slice(None), slice(None)),
            (slice(None), (0, 2, 3), (1, 3, 4)),
            (slice(None), (0,), (1, 2, 4)),
            (slice(None), (0, 1, 3), (4,)),
            (slice(None), ((0, 1), (1, 0)), ((2, 3),)),
            (slice(None), ((0, 1), (2, 3)), ((0,),)),
            (slice(None), ((5, 6),), ((0, 3), (4, 4))),
            ((0, 2, 3), (1, 3, 4), slice(None)),
            ((0,), (1, 2, 4), slice(None)),
            ((0, 1, 3), (4,), slice(None)),
            (((0, 1), (1, 0)), ((2, 1), (3, 5)), slice(None)),
            (((0, 1), (1, 0)), ((2, 3),), slice(None)),
            (((0, 1), (2, 3)), ((0,),), slice(None)),
            (((2, 1),), ((0, 3), (4, 4)), slice(None)),
            (((2,),), ((0, 3), (4, 1)), slice(None)),
            # non-contiguous indexing subspace
            ((0, 2, 3), slice(None), (1, 3, 4)),
            # [...]
            # less dim, ellipsis
            ((0, 2),),
            ((0, 2), slice(None)),
            ((0, 2), Ellipsis),
            ((0, 2), slice(None), Ellipsis),
            ((0, 2), Ellipsis, slice(None)),
            ((0, 2), (1, 3)),
            ((0, 2), (1, 3), Ellipsis),
            (Ellipsis, (1, 3), (2, 3)),
            (Ellipsis, (2, 3, 4)),
            (Ellipsis, slice(None), (2, 3, 4)),
            (slice(None), Ellipsis, (2, 3, 4)),
            # ellipsis counts for nothing
            (Ellipsis, slice(None), slice(None), (0, 3, 4)),
            (slice(None), Ellipsis, slice(None), (0, 3, 4)),
            (slice(None), slice(None), Ellipsis, (0, 3, 4)),
            (slice(None), slice(None), (0, 3, 4), Ellipsis),
            (Ellipsis, ((0, 1), (1, 0)), ((2, 1), (3, 5)), slice(None)),
            (((0, 1), (1, 0)), ((2, 1), (3, 5)), Ellipsis, slice(None)),
            (((0, 1), (1, 0)), ((2, 1), (3, 5)), slice(None), Ellipsis),
        ]

        for indexer in indices_to_test:
            assert_get_eq(reference, indexer)
            assert_set_eq(reference, indexer, 212)
            assert_set_eq(reference, indexer, get_set_tensor(reference, indexer))
            if torch.accelerator.is_available():
                assert_backward_eq(reference, indexer)

        reference = torch.arange(0.0, 1296, dtype=dtype, device=device).view(3, 9, 8, 6)

        indices_to_test = [
            (slice(None), slice(None), slice(None), (0, 3, 4)),
            (slice(None), slice(None), (2, 4, 5, 7), slice(None)),
            (slice(None), (2, 3), slice(None), slice(None)),
            ((1, 2), slice(None), slice(None), slice(None)),
            (slice(None), slice(None), (0, 2, 3), (1, 3, 4)),
            (slice(None), slice(None), (0,), (1, 2, 4)),
            (slice(None), slice(None), (0, 1, 3), (4,)),
            (slice(None), slice(None), ((0, 1), (1, 0)), ((2, 3),)),
            (slice(None), slice(None), ((0, 1), (2, 3)), ((0,),)),
            (slice(None), slice(None), ((5, 6),), ((0, 3), (4, 4))),
            (slice(None), (0, 2, 3), (1, 3, 4), slice(None)),
            (slice(None), (0,), (1, 2, 4), slice(None)),
            (slice(None), (0, 1, 3), (4,), slice(None)),
            (slice(None), ((0, 1), (3, 4)), ((2, 3), (0, 1)), slice(None)),
            (slice(None), ((0, 1), (3, 4)), ((2, 3),), slice(None)),
            (slice(None), ((0, 1), (3, 2)), ((0,),), slice(None)),
            (slice(None), ((2, 1),), ((0, 3), (6, 4)), slice(None)),
            (slice(None), ((2,),), ((0, 3), (4, 2)), slice(None)),
            ((0, 1, 2), (1, 3, 4), slice(None), slice(None)),
            ((0,), (1, 2, 4), slice(None), slice(None)),
            ((0, 1, 2), (4,), slice(None), slice(None)),
            (((0, 1), (0, 2)), ((2, 4), (1, 5)), slice(None), slice(None)),
            (((0, 1), (1, 2)), ((2, 0),), slice(None), slice(None)),
            (((2, 2),), ((0, 3), (4, 5)), slice(None), slice(None)),
            (((2,),), ((0, 3), (4, 5)), slice(None), slice(None)),
            (slice(None), (3, 4, 6), (0, 2, 3), (1, 3, 4)),
            (slice(None), (2, 3, 4), (1, 3, 4), (4,)),
            (slice(None), (0, 1, 3), (4,), (1, 3, 4)),
            (slice(None), (6,), (0, 2, 3), (1, 3, 4)),
            (slice(None), (2, 3, 5), (3,), (4,)),
            (slice(None), (0,), (4,), (1, 3, 4)),
            (slice(None), (6,), (0, 2, 3), (1,)),
            (slice(None), ((0, 3), (3, 6)), ((0, 1), (1, 3)), ((5, 3), (1, 2))),
            ((2, 2, 1), (0, 2, 3), (1, 3, 4), slice(None)),
            ((2, 0, 1), (1, 2, 3), (4,), slice(None)),
            ((0, 1, 2), (4,), (1, 3, 4), slice(None)),
            ((0,), (0, 2, 3), (1, 3, 4), slice(None)),
            ((0, 2, 1), (3,), (4,), slice(None)),
            ((0,), (4,), (1, 3, 4), slice(None)),
            ((1,), (0, 2, 3), (1,), slice(None)),
            (((1, 2), (1, 2)), ((0, 1), (2, 3)), ((2, 3), (3, 5)), slice(None)),
            # less dim, ellipsis
            (Ellipsis, (0, 3, 4)),
            (Ellipsis, slice(None), (0, 3, 4)),
            (Ellipsis, slice(None), slice(None), (0, 3, 4)),
            (slice(None), Ellipsis, (0, 3, 4)),
            (slice(None), slice(None), Ellipsis, (0, 3, 4)),
            (slice(None), (0, 2, 3), (1, 3, 4)),
            (slice(None), (0, 2, 3), (1, 3, 4), Ellipsis),
            (Ellipsis, (0, 2, 3), (1, 3, 4), slice(None)),
            ((0,), (1, 2, 4)),
            ((0,), (1, 2, 4), slice(None)),
            ((0,), (1, 2, 4), Ellipsis),
            ((0,), (1, 2, 4), Ellipsis, slice(None)),
            ((1,),),
            ((0, 2, 1), (3,), (4,)),
            ((0, 2, 1), (3,), (4,), slice(None)),
            ((0, 2, 1), (3,), (4,), Ellipsis),
            (Ellipsis, (0, 2, 1), (3,), (4,)),
        ]

        for indexer in indices_to_test:
            assert_get_eq(reference, indexer)
            assert_set_eq(reference, indexer, 1333)
            assert_set_eq(reference, indexer, get_set_tensor(reference, indexer))
        indices_to_test += [
            (slice(None), slice(None), [[0, 1], [1, 0]], [[2, 3], [3, 0]]),
            (slice(None), slice(None), [[2]], [[0, 3], [4, 4]]),
        ]
        for indexer in indices_to_test:
            assert_get_eq(reference, indexer)
            assert_set_eq(reference, indexer, 1333)
            if self.device_type != "cpu":
                assert_backward_eq(reference, indexer)

    def test_advancedindex_big(self, device):
        reference = torch.arange(0, 123344, dtype=torch.int, device=device)

        self.assertEqual(
            reference[[0, 123, 44488, 68807, 123343],],
            torch.tensor([0, 123, 44488, 68807, 123343], dtype=torch.int),
        )

    def test_set_item_to_scalar_tensor(self, device):
        m = random.randint(1, 10)
        n = random.randint(1, 10)
        z = torch.randn([m, n], device=device)
        a = 1.0
        w = torch.tensor(a, requires_grad=True, device=device)
        z[:, 0] = w
        z.sum().backward()
        self.assertEqual(w.grad, m * a)

    def test_single_int(self, device):
        v = torch.randn(5, 7, 3, device=device)
        self.assertEqual(v[4].shape, (7, 3))

    def test_multiple_int(self, device):
        v = torch.randn(5, 7, 3, device=device)
        self.assertEqual(v[4].shape, (7, 3))
        self.assertEqual(v[4, :, 1].shape, (7,))

    def test_none(self, device):
        v = torch.randn(5, 7, 3, device=device)
        self.assertEqual(v[None].shape, (1, 5, 7, 3))
        self.assertEqual(v[:, None].shape, (5, 1, 7, 3))
        self.assertEqual(v[:, None, None].shape, (5, 1, 1, 7, 3))
        self.assertEqual(v[..., None].shape, (5, 7, 3, 1))

    def test_step(self, device):
        v = torch.arange(10, device=device)
        self.assertEqual(v[::1], v)
        self.assertEqual(v[::2].tolist(), [0, 2, 4, 6, 8])
        self.assertEqual(v[::3].tolist(), [0, 3, 6, 9])
        self.assertEqual(v[::11].tolist(), [0])
        self.assertEqual(v[1:6:2].tolist(), [1, 3, 5])

    def test_full_slice_leaf_assignment(self, device):
        x = torch.ones(2, 3, device=device, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "^a leaf Variable"):
            x[:, :] = 1.0
        with self.assertRaisesRegex(RuntimeError, "^a view of a leaf Variable"):
            x[:, 0] = 1.0

    def test_step_assignment(self, device):
        v = torch.zeros(4, 4, device=device)
        v[0, 1::2] = torch.tensor([3.0, 4.0], device=device)
        self.assertEqual(v[0].tolist(), [0, 3, 0, 4])
        self.assertEqual(v[1:].sum(), 0)

    def test_bool_indices(self, device):
        v = torch.randn(5, 7, 3, device=device)
        boolIndices = torch.tensor(
            [True, False, True, True, False], dtype=torch.bool, device=device
        )
        self.assertEqual(v[boolIndices].shape, (3, 7, 3))
        self.assertEqual(v[boolIndices], torch.stack([v[0], v[2], v[3]]))

        v = torch.tensor([True, False, True], dtype=torch.bool, device=device)
        boolIndices = torch.tensor(
            [True, False, False], dtype=torch.bool, device=device
        )
        uint8Indices = torch.tensor([1, 0, 0], dtype=torch.uint8, device=device)
        with warnings.catch_warnings(record=True) as w:
            v1 = v[boolIndices]
            v2 = v[uint8Indices]
            self.assertEqual(v1.shape, v2.shape)
            self.assertEqual(v1, v2)
            self.assertEqual(
                v[boolIndices], tensor([True], dtype=torch.bool, device=device)
            )
            self.assertEqual(len(w), 1)

    def test_list_indices(self, device):
        N = 1000
        t = torch.randn(N, device=device)
        # Set window size
        W = 10
        # Generate a list of lists, containing overlapping window indices
        indices = [range(i, i + W) for i in range(N - W)]

        for i in [len(indices), 100, 32]:
            windowed_data = t[indices[:i]]
            self.assertEqual(windowed_data.shape, (i, W))

        with self.assertRaisesRegex(IndexError, "too many indices"):
            windowed_data = t[indices[:31]]

    def test_index_tensor_empty_indices(self, device):
        t = torch.tensor([1.0], device=device)
        with self.assertRaisesRegex(IndexError, "at least one index must be provided"):
            torch.ops.aten.index.Tensor(t, [])

    def test_bool_indices_accumulate(self, device):
        mask = torch.zeros(size=(10,), dtype=torch.bool, device=device)
        y = torch.ones(size=(10, 10), device=device)
        y.index_put_((mask,), y[mask], accumulate=True)
        self.assertEqual(y, torch.ones(size=(10, 10), device=device))

    def test_multiple_bool_indices(self, device):
        v = torch.randn(5, 7, 3, device=device)
        # note: these broadcast together and are transposed to the first dim
        mask1 = torch.tensor([1, 0, 1, 1, 0], dtype=torch.bool, device=device)
        mask2 = torch.tensor([1, 1, 1], dtype=torch.bool, device=device)
        self.assertEqual(v[mask1, :, mask2].shape, (3, 7))

    def test_multi_dimensional_bool_mask(self, device):
        x = torch.randn(2, 2, 3, device=device)
        b = ((True, False), (False, False))
        m = torch.tensor(b, dtype=torch.bool, device=device)
        z = torch.tensor(0)
        t = torch.tensor(True)
        f = torch.tensor(False)

        # Using boolean sequence
        self.assertEqual(x[b,].shape, (1, 3))
        self.assertEqual(x[b, ::2].shape, (1, 2))
        self.assertEqual(x[b, None].shape, (1, 1, 3))
        self.assertEqual(x[b, 0].shape, (1,))
        self.assertEqual(x[b, z].shape, (1,))
        self.assertEqual(x[b, True].shape, (1, 3))
        self.assertEqual(x[b, True, True, True, True].shape, (1, 3))
        self.assertEqual(x[b, False].shape, (0, 3))
        self.assertEqual(x[b, True, True, False, True].shape, (0, 3))
        self.assertEqual(x[b, t].shape, (1, 3))
        self.assertEqual(x[b, f].shape, (0, 3))

        # Using boolean tensor
        self.assertEqual(x[m].shape, (1, 3))
        self.assertEqual(x[m, ::2].shape, (1, 2))
        self.assertEqual(x[m, None].shape, (1, 1, 3))
        self.assertEqual(x[m, 0].shape, (1,))
        self.assertEqual(x[m, z].shape, (1,))
        self.assertEqual(x[m, True].shape, (1, 3))
        self.assertEqual(x[m, True, True, True, True].shape, (1, 3))
        self.assertEqual(x[m, False].shape, (0, 3))
        self.assertEqual(x[m, True, True, False, True].shape, (0, 3))
        self.assertEqual(x[m, t].shape, (1, 3))
        self.assertEqual(x[m, f].shape, (0, 3))

        # Boolean mask in the middle of indices array
        x = torch.randn(3, 2, 2, 5, device=device)
        self.assertEqual(x[:, m, :].shape, (3, 1, 5))
        self.assertEqual(x[0, m, ::2].shape, (1, 3))
        self.assertEqual(x[..., m, ::2].shape, (3, 1, 3))
        self.assertEqual(x[None, ..., m, ::2].shape, (1, 3, 1, 3))

    def test_bool_mask_assignment(self, device):
        v = torch.tensor([[1, 2], [3, 4]], device=device)
        mask = torch.tensor([1, 0], dtype=torch.bool, device=device)
        v[mask, :] = 0
        self.assertEqual(v, torch.tensor([[0, 0], [3, 4]], device=device))

        v = torch.tensor([[1, 2], [3, 4]], device=device)
        v[:, mask] = 0
        self.assertEqual(v, torch.tensor([[0, 2], [0, 4]], device=device))

    def test_multi_dimensional_bool_mask_assignment(self, device):
        v = torch.tensor([[[[1], [2]], [[3], [4]]]], device=device)
        mask = torch.tensor([[1, 0], [0, 1]], dtype=torch.bool, device=device)
        v[:, mask, :] = 0
        self.assertEqual(v, torch.tensor([[[[0], [2]], [[3], [0]]]], device=device))
        v = torch.tensor([[[[1], [2]], [[3], [4]]]], device=device)
        torch.ops.aten.index_put_(v, [None, mask, None], torch.tensor(0))
        self.assertEqual(v, torch.tensor([[[[0], [2]], [[3], [0]]]], device=device))

    def test_byte_mask(self, device):
        v = torch.randn(5, 7, 3, device=device)
        mask = torch.ByteTensor([1, 0, 1, 1, 0]).to(device)
        with warnings.catch_warnings(record=True) as w:
            res = v[mask]
            self.assertEqual(res.shape, (3, 7, 3))
            self.assertEqual(res, torch.stack([v[0], v[2], v[3]]))
            self.assertEqual(len(w), 1)

        v = torch.tensor([1.0], device=device)
        self.assertEqual(v[v == 0], torch.tensor([], device=device))

    def test_byte_mask_accumulate(self, device):
        mask = torch.zeros(size=(10,), dtype=torch.uint8, device=device)
        y = torch.ones(size=(10, 10), device=device)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            y.index_put_((mask,), y[mask], accumulate=True)
            self.assertEqual(y, torch.ones(size=(10, 10), device=device))
            self.assertEqual(len(w), 2)

    # MPS: Fails locally, but passes in CI...
    @skipIfTorchDynamo(
        "This test causes SIGKILL when running with dynamo, https://github.com/pytorch/pytorch/issues/88472"
    )
    @serialTest(bool(TEST_ACCELERATOR))
    def test_index_put_accumulate_large_tensor(self, device):
        # This test is for tensors with number of elements >= INT_MAX (2^31 - 1).
        N = (1 << 31) + 5
        dt = torch.int8
        a = torch.ones(N, dtype=dt, device=device)
        indices = torch.tensor(
            [-2, 0, -2, -1, 0, -1, 1], device=device, dtype=torch.long
        )
        values = torch.tensor([6, 5, 6, 6, 5, 7, 11], dtype=dt, device=device)

        a.index_put_((indices,), values, accumulate=True)

        self.assertEqual(a[0], 11)
        self.assertEqual(a[1], 12)
        self.assertEqual(a[2], 1)
        self.assertEqual(a[-3], 1)
        self.assertEqual(a[-2], 13)
        self.assertEqual(a[-1], 14)

        a = torch.ones((2, N), dtype=dt, device=device)
        indices0 = torch.tensor([0, -1, 0, 1], device=device, dtype=torch.long)
        indices1 = torch.tensor([-2, -1, 0, 1], device=device, dtype=torch.long)
        values = torch.tensor([12, 13, 10, 11], dtype=dt, device=device)

        a.index_put_((indices0, indices1), values, accumulate=True)

        self.assertEqual(a[0, 0], 11)
        self.assertEqual(a[0, 1], 1)
        self.assertEqual(a[1, 0], 1)
        self.assertEqual(a[1, 1], 12)
        self.assertEqual(a[:, 2], torch.ones(2, dtype=torch.int8))
        self.assertEqual(a[:, -3], torch.ones(2, dtype=torch.int8))
        self.assertEqual(a[0, -2], 13)
        self.assertEqual(a[1, -2], 1)
        self.assertEqual(a[-1, -1], 14)
        self.assertEqual(a[0, -1], 1)

    @serialTest()
    @largeMPSBufferTest("5GB")
    @largeTensorTest(lambda self, device, layout: (9 if layout == "dense" else 5) << 30)
    @parametrize("layout", ["dense", "broadcast", "strided"])
    def test_masked_fill_large_tensor(self, device, layout):
        # Just over 2**32 elements; the dense mask is full-size (4GB more) and varies along dim 0, the others along dim 1
        x = torch.zeros(2**16 + 16, 2**16, dtype=torch.int8, device=device)
        x = x.T if layout == "strided" else x
        dim = 0 if layout == "dense" else 1
        mask = torch.arange(x.shape[dim], device=device) % 3 == 0
        x.masked_fill_(mask[:, None].expand_as(x).clone() if dim == 0 else mask, 1)
        self.assertEqual(x.amin(1 - dim), mask.to(x.dtype))
        self.assertEqual(x.amax(1 - dim), mask.to(x.dtype))

    def test_index_put_accumulate_expanded_values(self, device):
        # Checks the issue (originally found on cuda) on gpu:
        # https://github.com/pytorch/pytorch/issues/39227, and verifies
        # consistency with the CPU result.
        t = torch.zeros((5, 2))
        t_dev = t.to(device)
        indices = [torch.tensor([0, 1, 2, 3]), torch.tensor([1])]
        indices_dev = [i.to(device) for i in indices]
        values0d = torch.tensor(1.0)
        values1d = torch.tensor([1.0])

        out_gpu = t_dev.index_put_(indices_dev, values0d.to(device), accumulate=True)
        out_cpu = t.index_put_(indices, values0d, accumulate=True)
        self.assertEqual(out_gpu.cpu(), out_cpu)

        out_gpu = t_dev.index_put_(indices_dev, values1d.to(device), accumulate=True)
        out_cpu = t.index_put_(indices, values1d, accumulate=True)
        self.assertEqual(out_gpu.cpu(), out_cpu)

        t = torch.zeros(4, 3, 2)
        t_dev = t.to(device)

        indices = [
            torch.tensor([0]),
            torch.arange(3)[:, None],
            torch.arange(2)[None, :],
        ]
        indices_dev = [i.to(device) for i in indices]
        values1d = torch.tensor([-1.0, -2.0])
        values2d = torch.tensor([[-1.0, -2.0]])

        out_gpu = t_dev.index_put_(indices_dev, values1d.to(device), accumulate=True)
        out_cpu = t.index_put_(indices, values1d, accumulate=True)
        self.assertEqual(out_gpu.cpu(), out_cpu)

        out_gpu = t_dev.index_put_(indices_dev, values2d.to(device), accumulate=True)
        out_cpu = t.index_put_(indices, values2d, accumulate=True)
        self.assertEqual(out_gpu.cpu(), out_cpu)

    @onlyAccelerator
    @expectedFailureMPS
    def test_index_put_large_indices(self, device):
        def generate_indices(num_indices: int, index_range: int):
            indices = []
            for _ in range(num_indices):
                x = random.randint(0, index_range - 1)
                indices.append(x)
            return torch.tensor(indices)

        num_indices = 401988
        max_index_range = 2000
        target_index_range = [16, 256, 2000]
        # BFloat16
        for generated_index_range in target_index_range:
            # create CPU tensors
            a_tensor_size = (max_index_range, 256)
            a = torch.randn(a_tensor_size, dtype=torch.bfloat16)
            b = generate_indices(
                num_indices=num_indices, index_range=generated_index_range
            )
            c_tensor_size = (num_indices, 256)
            c = torch.randn(c_tensor_size, dtype=torch.bfloat16)
            # create GPU copies
            a_dev = a.to(device)
            b_dev = b.to(device)
            c_dev = c.to(device)
            # run
            a.index_put_(indices=[b], values=c, accumulate=True)
            a_dev.index_put_(indices=[b_dev], values=c_dev, accumulate=True)
            self.assertEqual(a_dev.cpu(), a)

        # Float32
        for generated_index_range in target_index_range:
            # create CPU tensors
            a_tensor_size = (max_index_range, 256)
            a = torch.randn(a_tensor_size, dtype=torch.float32)
            b = generate_indices(
                num_indices=num_indices, index_range=generated_index_range
            )
            c_tensor_size = (num_indices, 256)
            c = torch.randn(c_tensor_size, dtype=torch.float32)
            # create GPU copies
            a_dev = a.to(device)
            b_dev = b.to(device)
            c_dev = c.to(device)
            # run
            torch.use_deterministic_algorithms(True)
            a.index_put_(indices=[b], values=c, accumulate=True)
            torch.use_deterministic_algorithms(False)
            a_dev.index_put_(indices=[b_dev], values=c_dev, accumulate=True)
            self.assertEqual(a_dev.cpu(), a)

    @onlyAccelerator
    def test_index_put_accumulate_non_contiguous(self, device):
        t = torch.zeros((5, 2, 2))
        t_dev = t.to(device)
        t1 = t_dev[:, 0, :]
        t2 = t[:, 0, :]
        self.assertTrue(not t1.is_contiguous())
        self.assertTrue(not t2.is_contiguous())

        indices = [torch.tensor([0, 1])]
        indices_dev = [i.to(device) for i in indices]
        value = torch.randn(2, 2)
        out_gpu = t1.index_put_(indices_dev, value.to(device), accumulate=True)
        out_cpu = t2.index_put_(indices, value, accumulate=True)
        self.assertTrue(not t1.is_contiguous())
        self.assertTrue(not t2.is_contiguous())

        self.assertEqual(out_gpu.cpu(), out_cpu)

    @onlyAccelerator
    @parametrize("accumulate", [False, subtest(True, decorators=[expectedFailureMPS])])
    def test_index_put_sorted_contiguous_size_one_stride(self, device, accumulate):
        # A size-1 dim may carry any stride and the tensor is still contiguous.
        # The sort-based kernel (used for accumulate=True and in deterministic
        # mode) must index the dims before the indexed dim densely, not with
        # that stride. Inductor can pick such layouts, e.g. for a rolled KV cache.
        base = torch.zeros(256, device=device)
        t = base.as_strided((2, 1, 4, 8), (32, 128, 8, 1))
        self.assertTrue(t.is_contiguous())
        idx = torch.tensor([-1], device=device)
        value = torch.randn(2, 1, 1, 8, device=device)
        expected = torch.zeros(2, 1, 4, 8, device=device)
        expected[:, :, -1] = value[:, :, 0]

        # Same as t[:, :, idx] = value: writes the last row of both batches.
        # Deterministic mode with a multi-element value uses the sort-based kernel.
        with DeterministicGuard(True):
            torch.ops.aten.index_put_(t, [None, None, idx], value, accumulate)

        self.assertEqual(t, expected)
        # Nothing outside of t may be written.
        self.assertEqual(base[64:], torch.zeros_like(base[64:]))

    @onlyAccelerator
    @expectedFailureMPS
    def test_index_put_deterministic_with_optional_tensors(self, device):
        def func(x, i, v):
            with DeterministicGuard(True):
                x[..., i] = v
            return x

        def func1(x, i, v):
            with DeterministicGuard(True):
                x[i] = v
            return x

        n = 4
        t = torch.arange(n * 2, dtype=torch.float32).reshape(n, 2)
        t_dev = t.to(device)
        indices = torch.tensor([1, 0])
        indices_dev = indices.to(device)
        value0d = torch.tensor(10.0)
        value1d = torch.tensor([1.0, 2.0])
        values2d = torch.randn(n, 1)

        for val in (value0d, value1d, values2d):
            out_gpu = func(t_dev, indices_dev, val.to(device))
            out_cpu = func(t, indices, val)
            self.assertEqual(out_gpu.cpu(), out_cpu)

        t = torch.zeros((5, 4))
        t_dev = t.to(device)
        indices = torch.tensor([1, 4, 3])
        indices_dev = indices.to(device)
        val = torch.randn(4)
        out_gpu = func1(t_dev, indices_dev, val.to(device))
        out_cpu = func1(t, indices, val)
        self.assertEqual(out_gpu.cpu(), out_cpu)

        t = torch.zeros(2, 3, 4)
        ind = torch.tensor([0, 1])
        val = torch.randn(6, 2)
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            func(t, ind, val)

        with self.assertRaisesRegex(RuntimeError, "must match"):
            func(t.to(device), ind.to(device), val.to(device))

        val = torch.randn(2, 3, 1)
        out_gpu = func1(t.to(device), ind.to(device), val.to(device))
        out_cpu = func1(t, ind, val)
        self.assertEqual(out_gpu.cpu(), out_cpu)

    def test_index_put_accumulate_duplicate_indices(self, device):
        dtype = highest_precision_float(device)
        for i in range(1, 512):
            # generate indices by random walk, this will create indices with
            # lots of duplicates interleaved with each other
            delta = torch.empty(i, dtype=dtype, device=device).uniform_(-1, 1)
            indices = delta.cumsum(0).long()

            input = torch.randn(indices.abs().max() + 1, device=device)
            values = torch.randn(indices.size(0), device=device)
            output = input.index_put((indices,), values, accumulate=True)

            input_list = input.tolist()
            indices_list = indices.tolist()
            values_list = values.tolist()
            for i, v in zip(indices_list, values_list):
                input_list[i] += v

            self.assertEqual(output, input_list)

    def test_index_ind_dtype(self, device):
        x = torch.randn(4, 4, device=device)
        ind_long = torch.randint(4, (4,), dtype=torch.long, device=device)
        ind_int = ind_long.int()
        src = torch.randn(4, device=device)
        ref = x[ind_long, ind_long]
        res = x[ind_int, ind_int]
        self.assertEqual(ref, res)
        ref = x[ind_long, :]
        res = x[ind_int, :]
        self.assertEqual(ref, res)
        ref = x[:, ind_long]
        res = x[:, ind_int]
        self.assertEqual(ref, res)
        # no repeating indices for index_put
        ind_long = torch.arange(4, dtype=torch.long, device=device)
        ind_int = ind_long.int()
        for accum in (True, False):
            inp_ref = x.clone()
            inp_res = x.clone()
            torch.index_put_(inp_ref, (ind_long, ind_long), src, accum)
            torch.index_put_(inp_res, (ind_int, ind_int), src, accum)
            self.assertEqual(inp_ref, inp_res)

    @skipXLA
    def test_index_put_accumulate_empty(self, device):
        # Regression test for https://github.com/pytorch/pytorch/issues/94667
        input = torch.rand([], dtype=torch.float32, device=device)
        with self.assertRaises(RuntimeError):
            input.index_put([], torch.tensor([1.0], device=device), True)

    def test_index_put_no_defined_indices(self, device):
        # Regression test for https://github.com/pytorch/pytorch/issues/107699
        # An empty indices list (or a list containing only undefined tensors,
        # reachable through torch.ops.aten, since the Python binding rejects
        # None entries with a TypeError) selects the whole tensor, but the
        # index kernels cannot handle an empty index set.
        t = torch.zeros(2, 3, device=device)
        v = torch.arange(6.0, device=device).reshape(2, 3)

        t.index_put_([], v)
        self.assertEqual(t, v)

        t.index_put_([], v, accumulate=True)
        self.assertEqual(t, 2 * v)

        t.index_put_([], torch.tensor(5.0, device=device))
        self.assertEqual(t, torch.full_like(t, 5.0))

        out = torch.ops.aten.index_put(
            t, [None], torch.tensor(3.0, device=device), False
        )
        self.assertEqual(out, torch.full_like(t, 3.0))

        out = torch.ops.aten.index_put(
            t, [None], torch.tensor(1.0, device=device), True
        )
        self.assertEqual(out, torch.full_like(t, 6.0))

        with DeterministicGuard(True):
            t2 = torch.zeros(2, 3, device=device)
            t2.index_put_([], v)
            self.assertEqual(t2, v)

        # Backward for all-undefined indices: the value gradient
        # grad.index([None]) goes through index_out's empty-sizes copy,
        # and the fully overwritten self gets a zero gradient through the
        # non-accumulate copy_ exit.
        leaf = torch.zeros(2, 3, device=device, requires_grad=True)
        tg = leaf.clone()
        vg = torch.arange(6.0, device=device).reshape(2, 3).requires_grad_(True)
        torch.ops.aten._index_put_impl_(tg, [None], vg, False, False)
        tg.sum().backward()
        self.assertEqual(vg.grad, torch.ones(2, 3, device=device))
        self.assertEqual(leaf.grad, torch.zeros_like(leaf))

        # a lone 0-dim bool/byte mask yields no index tensors and is
        # rejected on every dispatch path; mixed lists keep the
        # remaining index tensors
        for acc in (False, True):
            with self.assertRaisesRegex(IndexError, "0-dim bool/byte"):
                torch.ops.aten.index_put_(
                    t, (torch.tensor(True, device=device),), v, acc
                )
        with DeterministicGuard(True):
            with self.assertRaisesRegex(IndexError, "0-dim bool/byte"):
                torch.ops.aten.index_put_(t, (torch.tensor(True, device=device),), v)
        tm = torch.zeros(2, 3, device=device)
        tm.index_put_(
            (torch.tensor(True, device=device), torch.tensor([0], device=device)),
            v[0],
        )
        self.assertEqual(tm[0], v[0])
        self.assertEqual(tm[1], torch.zeros(3, device=device))

        # mixed-list backward runs through grad.index(indices)
        vgm = torch.randn(1, 3, device=device, requires_grad=True)
        tgm = torch.zeros(2, 3, device=device)
        out = torch.ops.aten.index_put(
            tgm,
            (torch.tensor(True, device=device), torch.tensor([0], device=device)),
            vgm,
            True,
        )
        out.sum().backward()
        self.assertEqual(vgm.grad, torch.ones(1, 3, device=device))
        self.assertEqual(out[0], vgm.detach()[0])
        self.assertEqual(out[1], torch.zeros(3, device=device))

        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            t.index_put_([], torch.zeros(2, 3, 4, device=device))

        with self.assertRaisesRegex(RuntimeError, "dtypes match"):
            torch.zeros(2, 3, device=device, dtype=torch.float32).index_put_(
                [], torch.zeros(2, 3, device=device, dtype=torch.long)
            )

    def test_index_no_defined_indices(self, device):
        # Regression test for https://github.com/pytorch/pytorch/issues/107699
        # at::index with only undefined indices (reachable through
        # torch.ops.aten.index; the Python binding has no spelling for it)
        # crashed with a kernel internal assert. An undefined index is a
        # full slice (`:`) placeholder, so only-undefined indices select
        # the whole tensor.
        t = torch.arange(6.0, device=device).reshape(2, 3)

        out = torch.ops.aten.index.Tensor(t, [None])
        self.assertEqual(out.shape, t.shape)
        self.assertEqual(out, t)

        out = torch.ops.aten.index.Tensor(t, [None, None])
        self.assertEqual(out.shape, t.shape)
        self.assertEqual(out, t)

        out = torch.zeros(1, 2, 3, device=device)
        torch.ops.aten.index.Tensor_out(t, [None], out=out)
        self.assertEqual(out.shape, t.shape)
        self.assertEqual(out, t)

        # the out variant resizes a wrong-shaped out to the result shape
        out = torch.zeros(4, 5, device=device)
        torch.ops.aten.index.Tensor_out(t, [None], out=out)
        self.assertEqual(out.shape, t.shape)
        self.assertEqual(out, t)

        # backward runs through index_backward's accumulate path
        tg = torch.arange(6.0, device=device).reshape(2, 3).requires_grad_(True)
        torch.ops.aten.index.Tensor(tg, [None]).sum().backward()
        self.assertEqual(tg.grad, torch.ones_like(tg))

        with self.assertRaisesRegex(IndexError, "at least one index"):
            torch.ops.aten.index.Tensor(t, [])

        # a lone 0-dim bool/byte mask yields no index tensors to
        # aten::index and is rejected (the Python frontend converts it
        # before reaching this op)
        with self.assertRaisesRegex(IndexError, "0-dim bool/byte indices"):
            torch.ops.aten.index.Tensor(t, [torch.tensor(False, device=device)])

        # mixed lists keep the remaining index tensors (the mask is
        # dropped, like expandTensors does)
        mixed = [torch.tensor(True, device=device), torch.tensor([0], device=device)]
        out = torch.ops.aten.index.Tensor(t, mixed)
        self.assertEqual(out, t[0].unsqueeze(0))

    def test_multiple_byte_mask(self, device):
        v = torch.randn(5, 7, 3, device=device)
        # note: these broadcast together and are transposed to the first dim
        mask1 = torch.ByteTensor([1, 0, 1, 1, 0]).to(device)
        mask2 = torch.ByteTensor([1, 1, 1]).to(device)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.assertEqual(v[mask1, :, mask2].shape, (3, 7))
            self.assertEqual(len(w), 2)

    def test_byte_mask2d(self, device):
        v = torch.randn(5, 7, 3, device=device)
        c = torch.randn(5, 7, device=device)
        num_ones = (c > 0).sum()
        r = v[c > 0]
        self.assertEqual(r.shape, (num_ones, 3))

    def test_int_indices(self, device):
        v = torch.randn(5, 7, 3, device=device)
        self.assertEqual(v[[0, 4, 2]].shape, (3, 7, 3))
        self.assertEqual(v[:, [0, 4, 2]].shape, (5, 3, 3))
        self.assertEqual(v[:, [[0, 1], [4, 3]]].shape, (5, 2, 2, 3))

    @onlyAccelerator
    @dtypes(torch.bool, torch.bfloat16, torch.int32, torch.long, torch.cdouble)
    @dtypesIfMPS(torch.bool, torch.bfloat16, torch.int32, torch.long)
    def test_index_single_dim_element_gather(self, device, dtype):
        # One indexed dim whose rows the vectorized row gather does not take
        # (one element, or not a multiple of 16 bytes); gfx1250 runs these as an
        # element gather. The index lengths include fleet table[idx] lengths
        # and one long enough that the element gather strides over its grid.
        table = make_tensor((4099, 1), device=device, dtype=dtype)
        for n in (1, 1040, 5362, (1 << 20) + 3):
            idx = torch.randint(-4099, 4099, (n,), device=device)
            self.assertEqual(table[idx], table.cpu()[idx.cpu()], atol=0, rtol=0)
        src = make_tensor((513, 7), device=device, dtype=dtype)
        ref = src.cpu()
        idx = torch.randint(513, (37, 3), device=device)
        cols = torch.tensor([5, 0, 5, 2, 6], device=device)
        # 2-D index into a strided column, an indexed inner dim, and 7-element
        # rows (112 bytes for cdouble, which take the vectorized row gather).
        self.assertEqual(src[:, 3][idx], ref[:, 3][idx.cpu()], atol=0, rtol=0)
        self.assertEqual(src[:, cols], ref[:, cols.cpu()], atol=0, rtol=0)
        self.assertEqual(src.T[:, idx[:, 0]], ref.T[:, idx[:, 0].cpu()], atol=0, rtol=0)
        self.assertEqual(src[idx[:, 0]], ref[idx[:, 0].cpu()], atol=0, rtol=0)
        # Control: rows that are a multiple of 16 bytes keep the vectorized row
        # gather.
        wide = make_tensor((513, 16), device=device, dtype=dtype)
        self.assertEqual(wide[idx[:, 0]], wide.cpu()[idx[:, 0].cpu()], atol=0, rtol=0)

    @dtypes(
        torch.cfloat, torch.cdouble, torch.float, torch.bfloat16, torch.long, torch.bool
    )
    @dtypesIfCPU(
        torch.cfloat, torch.cdouble, torch.float, torch.long, torch.bool, torch.bfloat16
    )
    @dtypesIfCUDA(
        torch.cfloat,
        torch.cdouble,
        torch.half,
        torch.long,
        torch.bool,
        torch.bfloat16,
        torch.float8_e5m2,
        torch.float8_e4m3fn,
    )
    @dtypesIfXPU(
        torch.cfloat,
        torch.cdouble,
        torch.half,
        torch.long,
        torch.bool,
        torch.bfloat16,
        torch.float8_e5m2,
        torch.float8_e4m3fn,
    )
    @dtypesIfMPS(torch.float, torch.float16, torch.long, torch.bool)
    def test_index_put_src_datatype(self, device, dtype):
        src = torch.ones(3, 2, 4, device=device, dtype=dtype)
        vals = torch.ones(3, 2, 4, device=device, dtype=dtype)
        indices = (torch.tensor([0, 2, 1]),)
        res = src.index_put_(indices, vals, accumulate=True)
        self.assertEqual(res.shape, src.shape)

    @dtypes(torch.float, torch.bfloat16, torch.long, torch.bool)
    @dtypesIfCPU(torch.float, torch.long, torch.bfloat16, torch.bool)
    @dtypesIfCUDA(torch.half, torch.long, torch.bfloat16, torch.bool)
    @dtypesIfXPU(torch.half, torch.long, torch.bfloat16, torch.bool)
    @dtypesIfMPS(torch.float, torch.half, torch.long, torch.bfloat16, torch.bool)
    def test_index_src_datatype(self, device, dtype):
        src = torch.ones(3, 2, 4, device=device, dtype=dtype)
        # test index
        res = src[[0, 2, 1], :, :]
        self.assertEqual(res.shape, src.shape)
        # test index_put, no accum
        src[[0, 2, 1], :, :] = res
        self.assertEqual(res.shape, src.shape)

    def test_int_indices2d(self, device):
        # From the NumPy indexing example
        x = torch.arange(0, 12, device=device).view(4, 3)
        rows = torch.tensor([[0, 0], [3, 3]], device=device)
        columns = torch.tensor([[0, 2], [0, 2]], device=device)
        self.assertEqual(x[rows, columns].tolist(), [[0, 2], [9, 11]])

    def test_int_indices_broadcast(self, device):
        # From the NumPy indexing example
        x = torch.arange(0, 12, device=device).view(4, 3)
        rows = torch.tensor([0, 3], device=device)
        columns = torch.tensor([0, 2], device=device)
        result = x[rows[:, None], columns]
        self.assertEqual(result.tolist(), [[0, 2], [9, 11]])

    def test_empty_index(self, device):
        x = torch.arange(0, 12, device=device).view(4, 3)
        idx = torch.tensor([], dtype=torch.long, device=device)
        self.assertEqual(x[idx].numel(), 0)

        # empty assignment should have no effect but not throw an exception
        y = x.clone()
        y[idx] = -1
        self.assertEqual(x, y)

        mask = torch.zeros(4, 3, device=device).bool()
        y[mask] = -1
        self.assertEqual(x, y)

    def test_empty_ndim_index(self, device):
        x = torch.randn(5, device=device)
        self.assertEqual(
            torch.empty(0, 2, device=device),
            x[torch.empty(0, 2, dtype=torch.int64, device=device)],
        )

        x = torch.randn(2, 3, 4, 5, device=device)
        self.assertEqual(
            torch.empty(2, 0, 6, 4, 5, device=device),
            x[:, torch.empty(0, 6, dtype=torch.int64, device=device)],
        )

        x = torch.empty(10, 0, device=device)
        self.assertEqual(x[[1, 2]].shape, (2, 0))
        self.assertEqual(x[[], []].shape, (0,))
        with self.assertRaisesRegex(IndexError, "for dimension with size 0"):
            x[:, [0, 1]]

    def test_empty_ndim_index_bool(self, device):
        x = torch.randn(5, device=device)
        self.assertRaises(
            IndexError, lambda: x[torch.empty(0, 2, dtype=torch.bool, device=device)]
        )

    def test_empty_slice(self, device):
        x = torch.randn(2, 3, 4, 5, device=device)
        y = x[:, :, :, 1]
        z = y[:, 1:1, :]
        self.assertEqual((2, 0, 4), z.shape)
        # this isn't technically necessary, but matches NumPy stride calculations.
        self.assertEqual((60, 20, 5), z.stride())
        self.assertTrue(z.is_contiguous())

    def test_index_getitem_copy_bools_slices(self, device):
        true = torch.tensor(True, device=device)
        false = torch.tensor(False, device=device)

        tensors = [torch.randn(2, 3, device=device), torch.tensor(3.0, device=device)]

        for a in tensors:
            self.assertNotEqual(a.data_ptr(), a[True].data_ptr())
            self.assertEqual(torch.empty(0, *a.shape), a[False])
            self.assertNotEqual(a.data_ptr(), a[true].data_ptr())
            self.assertEqual(torch.empty(0, *a.shape), a[false])
            self.assertEqual(a.data_ptr(), a[None].data_ptr())
            self.assertEqual(a.data_ptr(), a[...].data_ptr())

    def test_index_setitem_bools_slices(self, device):
        true = torch.tensor(True, device=device)
        false = torch.tensor(False, device=device)

        tensors = [torch.randn(2, 3, device=device), torch.tensor(3, device=device)]

        for a in tensors:
            # prefix with a 1,1, to ensure we are compatible with numpy which cuts off prefix 1s
            # (some of these ops already prefix a 1 to the size)
            neg_ones = torch.ones_like(a) * -1
            neg_ones_expanded = neg_ones.unsqueeze(0).unsqueeze(0)
            a[True] = neg_ones_expanded
            self.assertEqual(a, neg_ones)
            a[False] = 5
            self.assertEqual(a, neg_ones)
            a[true] = neg_ones_expanded * 2
            self.assertEqual(a, neg_ones * 2)
            a[false] = 5
            self.assertEqual(a, neg_ones * 2)
            a[None] = neg_ones_expanded * 3
            self.assertEqual(a, neg_ones * 3)
            a[...] = neg_ones_expanded * 4
            self.assertEqual(a, neg_ones * 4)
            if a.dim() == 0:
                with self.assertRaises(IndexError):
                    a[:] = neg_ones_expanded * 5

    def test_index_scalar_with_bool_mask(self, device):
        a = torch.tensor(1, device=device)
        uintMask = torch.tensor(True, dtype=torch.uint8, device=device)
        boolMask = torch.tensor(True, dtype=torch.bool, device=device)
        self.assertEqual(a[uintMask], a[boolMask])
        self.assertEqual(a[uintMask].dtype, a[boolMask].dtype)

        a = torch.tensor(True, dtype=torch.bool, device=device)
        self.assertEqual(a[uintMask], a[boolMask])
        self.assertEqual(a[uintMask].dtype, a[boolMask].dtype)

    def test_setitem_expansion_error(self, device):
        true = torch.tensor(True, device=device)
        a = torch.randn(2, 3, device=device)
        # check prefix with  non-1s doesn't work
        a_expanded = a.expand(torch.Size([5, 1]) + a.size())
        # NumPy: ValueError
        with self.assertRaises(RuntimeError):
            a[True] = a_expanded
        with self.assertRaises(RuntimeError):
            a[true] = a_expanded

    def test_getitem_scalars(self, device):
        zero = torch.tensor(0, dtype=torch.int64, device=device)
        one = torch.tensor(1, dtype=torch.int64, device=device)

        # non-scalar indexed with scalars
        a = torch.randn(2, 3, device=device)
        self.assertEqual(a[0], a[zero])
        self.assertEqual(a[0][1], a[zero][one])
        self.assertEqual(a[0, 1], a[zero, one])
        self.assertEqual(a[0, one], a[zero, 1])

        # indexing by a scalar should slice (not copy)
        self.assertEqual(a[0, 1].data_ptr(), a[zero, one].data_ptr())
        self.assertEqual(a[1].data_ptr(), a[one.int()].data_ptr())
        self.assertEqual(a[1].data_ptr(), a[one.short()].data_ptr())

        # scalar indexed with scalar
        r = torch.randn((), device=device)
        with self.assertRaises(IndexError):
            r[:]
        with self.assertRaises(IndexError):
            r[zero]
        self.assertEqual(r, r[...])

    def test_setitem_scalars(self, device):
        zero = torch.tensor(0, dtype=torch.int64)

        # non-scalar indexed with scalars
        a = torch.randn(2, 3, device=device)
        a_set_with_number = a.clone()
        a_set_with_scalar = a.clone()
        b = torch.randn(3, device=device)

        a_set_with_number[0] = b
        a_set_with_scalar[zero] = b
        self.assertEqual(a_set_with_number, a_set_with_scalar)
        a[1, zero] = 7.7
        self.assertEqual(7.7, a[1, 0])

        # scalar indexed with scalars
        r = torch.randn((), device=device)
        with self.assertRaises(IndexError):
            r[:] = 8.8
        with self.assertRaises(IndexError):
            r[zero] = 8.8
        r[...] = 9.9
        self.assertEqual(9.9, r)

    # https://github.com/pytorch/pytorch/issues/191458
    def test_setitem_uint64_above_int64_max(self, device):
        x = torch.zeros((1,), dtype=torch.uint64, device=device)
        x[0] = 1 << 63
        self.assertEqual(x[0].item(), 1 << 63)
        x[0] = (1 << 64) - 1
        self.assertEqual(x[0].item(), (1 << 64) - 1)
        x[0] = (1 << 63) - 1
        self.assertEqual(x[0].item(), (1 << 63) - 1)

    def test_basic_advanced_combined(self, device):
        # From the NumPy indexing example
        x = torch.arange(0, 12, device=device).view(4, 3)
        self.assertEqual(x[1:2, 1:3], x[1:2, [1, 2]])
        self.assertEqual(x[1:2, 1:3].tolist(), [[4, 5]])

        # Check that it is a copy
        unmodified = x.clone()
        x[1:2, [1, 2]].zero_()
        self.assertEqual(x, unmodified)

        # But assignment should modify the original
        unmodified = x.clone()
        x[1:2, [1, 2]] = 0
        self.assertNotEqual(x, unmodified)

    def test_int_assignment(self, device):
        x = torch.arange(0, 4, device=device).view(2, 2)
        x[1] = 5
        self.assertEqual(x.tolist(), [[0, 1], [5, 5]])

        x = torch.arange(0, 4, device=device).view(2, 2)
        x[1] = torch.arange(5, 7, device=device)
        self.assertEqual(x.tolist(), [[0, 1], [5, 6]])

    def test_byte_tensor_assignment(self, device):
        x = torch.arange(0.0, 16, device=device).view(4, 4)
        b = torch.ByteTensor([True, False, True, False]).to(device)
        value = torch.tensor([3.0, 4.0, 5.0, 6.0], device=device)

        with warnings.catch_warnings(record=True) as w:
            x[b] = value
            self.assertEqual(len(w), 1)

        self.assertEqual(x[0], value)
        self.assertEqual(x[1], torch.arange(4.0, 8, device=device))
        self.assertEqual(x[2], value)
        self.assertEqual(x[3], torch.arange(12.0, 16, device=device))

    def test_variable_slicing(self, device):
        x = torch.arange(0, 16, device=device).view(4, 4)
        indices = torch.IntTensor([0, 1]).to(device)
        i, j = indices
        self.assertEqual(x[i:j], x[0:1])

    def test_ellipsis_tensor(self, device):
        x = torch.arange(0, 9, device=device).view(3, 3)
        idx = torch.tensor([0, 2], device=device)
        self.assertEqual(x[..., idx].tolist(), [[0, 2], [3, 5], [6, 8]])
        self.assertEqual(x[idx, ...].tolist(), [[0, 1, 2], [6, 7, 8]])

    def test_unravel_index_errors(self, device):
        with self.assertRaisesRegex(TypeError, r"expected 'indices' to be integer"):
            torch.unravel_index(torch.tensor(0.5, device=device), (2, 2))

        with self.assertRaisesRegex(TypeError, r"expected 'indices' to be integer"):
            torch.unravel_index(torch.tensor([], device=device), (10, 3, 5))

        with self.assertRaisesRegex(
            TypeError, r"expected 'shape' to be int or sequence"
        ):
            torch.unravel_index(
                torch.tensor([1], device=device, dtype=torch.int64),
                torch.tensor([1, 2, 3]),
            )

        with self.assertRaisesRegex(
            TypeError, r"expected 'shape' sequence to only contain ints"
        ):
            torch.unravel_index(
                torch.tensor([1], device=device, dtype=torch.int64), (1, 2, 2.0)
            )

        with self.assertRaisesRegex(
            ValueError, r"'shape' cannot have negative values, but got \(2, -3\)"
        ):
            torch.unravel_index(torch.tensor(0, device=device), (2, -3))

        with self.assertRaisesRegex(
            ValueError,
            r"'shape' cannot have zero dimensions when 'indices' is non-empty, but got \(2, 0, 3, 1\)",
        ):
            torch.unravel_index(
                torch.tensor([[0, 0, 0], [0, 0, 0]], device=device, dtype=torch.uint8),
                (2, 0, 3, 1),
            )

        res = torch.unravel_index(
            torch.tensor([], device=device, dtype=torch.int64), (2, 0, 3, 1)
        )
        self.assertEqual(len(res), 4)
        for r in res:
            self.assertEqual(r.numel(), 0)

    def test_invalid_index(self, device):
        x = torch.arange(0, 16, device=device).view(4, 4)
        self.assertRaisesRegex(TypeError, "slice indices", lambda: x["0":"1"])

    def test_out_of_bound_index(self, device):
        x = torch.arange(0, 100, device=device).view(2, 5, 10)
        self.assertRaisesRegex(
            IndexError,
            "index 5 is out of bounds for dimension 1 with size 5",
            lambda: x[0, 5],
        )
        self.assertRaisesRegex(
            IndexError,
            "index 4 is out of bounds for dimension 0 with size 2",
            lambda: x[4, 5],
        )
        self.assertRaisesRegex(
            IndexError,
            "index 15 is out of bounds for dimension 2 with size 10",
            lambda: x[0, 1, 15],
        )
        self.assertRaisesRegex(
            IndexError,
            "index 12 is out of bounds for dimension 2 with size 10",
            lambda: x[:, :, 12],
        )

    def test_zero_dim_index(self, device):
        x = torch.tensor(10, device=device)
        self.assertEqual(x, x.item())

        def runner():
            print(x[0])
            return x[0]

        self.assertRaisesRegex(IndexError, "invalid index", runner)

    @onlyAccelerator
    def test_invalid_device(self, device):
        idx = torch.tensor([0, 1])
        b = torch.zeros(5, device=device)
        c = torch.tensor([1.0, 2.0], device="cpu")

        for accumulate in [True, False]:
            self.assertRaises(
                RuntimeError,
                lambda: torch.index_put_(b, (idx,), c, accumulate=accumulate),
            )

    @onlyAccelerator
    def test_cpu_indices(self, device):
        idx = torch.tensor([0, 1])
        b = torch.zeros(2, device=device)
        x = torch.ones(10, device=device)
        x[idx] = b  # index_put_
        ref = torch.ones(10, device=device)
        ref[:2] = 0
        self.assertEqual(x, ref, atol=0, rtol=0)
        out = x[idx]  # index
        self.assertEqual(out, torch.zeros(2, device=device), atol=0, rtol=0)

    @dtypes(torch.long, torch.float32)
    def test_take_along_dim(self, device, dtype):
        def _test_against_numpy(t, indices, dim):
            actual = torch.take_along_dim(t, indices, dim=dim)
            t_np = t.cpu().numpy()
            indices_np = indices.cpu().numpy()
            expected = np.take_along_axis(t_np, indices_np, axis=dim)
            self.assertEqual(actual, expected, atol=0, rtol=0)

        for shape in [(3, 2), (2, 3, 5), (2, 4, 0), (2, 3, 1, 4)]:
            for noncontiguous in [True, False]:
                t = make_tensor(
                    shape, device=device, dtype=dtype, noncontiguous=noncontiguous
                )
                for dim in list(range(t.ndim)) + [None]:
                    if dim is None:
                        indices = torch.argsort(t.view(-1))
                    else:
                        indices = torch.argsort(t, dim=dim)

                _test_against_numpy(t, indices, dim)

        # test broadcasting
        t = torch.ones((3, 4, 1), device=device)
        indices = torch.ones((1, 2, 5), dtype=torch.long, device=device)

        _test_against_numpy(t, indices, 1)

        # test empty indices
        t = torch.ones((3, 4, 5), device=device)
        indices = torch.ones((3, 0, 5), dtype=torch.long, device=device)

        _test_against_numpy(t, indices, 1)

    @dtypes(torch.long, torch.float)
    def test_take_along_dim_invalid(self, device, dtype):
        shape = (2, 3, 1, 4)
        dim = 0
        t = make_tensor(shape, device=device, dtype=dtype)
        indices = torch.argsort(t, dim=dim)

        # dim of `t` and `indices` does not match
        with self.assertRaisesRegex(
            RuntimeError, "input and indices should have the same number of dimensions"
        ):
            torch.take_along_dim(t, indices[0], dim=0)

        # invalid `indices` dtype
        with self.assertRaisesRegex(RuntimeError, r"dtype of indices should be Long"):
            torch.take_along_dim(t, indices.to(torch.bool), dim=0)

        with self.assertRaisesRegex(RuntimeError, r"dtype of indices should be Long"):
            torch.take_along_dim(t, indices.to(torch.float), dim=0)

        with self.assertRaisesRegex(RuntimeError, r"dtype of indices should be Long"):
            torch.take_along_dim(t, indices.to(torch.int32), dim=0)

        # invalid axis
        with self.assertRaisesRegex(IndexError, "Dimension out of range"):
            torch.take_along_dim(t, indices, dim=-7)

        with self.assertRaisesRegex(IndexError, "Dimension out of range"):
            torch.take_along_dim(t, indices, dim=7)

    @onlyAccelerator
    @dtypes(torch.float)
    def test_gather_take_along_dim_cross_device(self, device, dtype):
        shape = (2, 3, 1, 4)
        dim = 0
        t = make_tensor(shape, device=device, dtype=dtype)
        indices = torch.argsort(t, dim=dim)

        with self.assertRaisesRegex(
            RuntimeError, "Expected all tensors to be on the same device"
        ):
            torch.gather(t, 0, indices.cpu())

        with self.assertRaisesRegex(
            RuntimeError,
            r"Expected tensor to have .* but got tensor with .* torch.take_along_dim()",
        ):
            torch.take_along_dim(t, indices.cpu(), dim=0)

        with self.assertRaisesRegex(
            RuntimeError, "Expected all tensors to be on the same device"
        ):
            torch.gather(t.cpu(), 0, indices)

        with self.assertRaisesRegex(
            RuntimeError,
            r"Expected tensor to have .* but got tensor with .* torch.take_along_dim()",
        ):
            torch.take_along_dim(t.cpu(), indices, dim=0)

    @onlyAccelerator
    def test_gpu_broadcast_index_use_deterministic_algorithms(self, device):
        with DeterministicGuard(True):
            idx1 = torch.tensor([0])
            idx2 = torch.tensor([2, 6])
            idx3 = torch.tensor([1, 5, 7])

            tensor_a = torch.rand(13, 11, 12, 13, 12).cpu()
            tensor_b = tensor_a.to(device=device)
            tensor_a[idx1] = 1.0
            tensor_a[idx1, :, idx2, idx2, :] = 2.0
            tensor_a[:, idx1, idx3, :, idx3] = 3.0
            tensor_b[idx1] = 1.0
            tensor_b[idx1, :, idx2, idx2, :] = 2.0
            tensor_b[:, idx1, idx3, :, idx3] = 3.0
            self.assertEqual(tensor_a, tensor_b.cpu(), atol=0, rtol=0)

            tensor_a = torch.rand(10, 11).cpu()
            tensor_b = tensor_a.to(device=device)
            tensor_a[idx3] = 1.0
            tensor_a[idx2, :] = 2.0
            tensor_a[:, idx2] = 3.0
            tensor_a[:, idx1] = 4.0
            tensor_b[idx3] = 1.0
            tensor_b[idx2, :] = 2.0
            tensor_b[:, idx2] = 3.0
            tensor_b[:, idx1] = 4.0
            self.assertEqual(tensor_a, tensor_b.cpu(), atol=0, rtol=0)

            tensor_a = torch.rand(10, 10).cpu()
            tensor_b = tensor_a.to(device=device)
            tensor_a[[8]] = 1.0
            tensor_b[[8]] = 1.0
            self.assertEqual(tensor_a, tensor_b.cpu(), atol=0, rtol=0)

            tensor_a = torch.rand(10).cpu()
            tensor_b = tensor_a.to(device=device)
            tensor_a[6] = 1.0
            tensor_b[6] = 1.0
            self.assertEqual(tensor_a, tensor_b.cpu(), atol=0, rtol=0)

    def test_index_limits(self, device):
        #  Regression test for https://github.com/pytorch/pytorch/issues/115415
        t = torch.tensor([], device=device)
        idx_min = torch.iinfo(torch.int64).min
        idx_max = torch.iinfo(torch.int64).max
        self.assertRaises(IndexError, lambda: t[idx_min])
        self.assertRaises(IndexError, lambda: t[idx_max])

    @parametrize("reduce", ["prod", "amin", "amax", "mean"])
    @dtypes(*all_types_and(torch.half, torch.bfloat16))
    @dtypesIfMPS(
        torch.half, torch.bfloat16, torch.float32, torch.int32, torch.int16, torch.int8
    )
    def test_index_reduce(self, device, dtype, reduce):
        size = (3, 4, 5)
        index_dtypes = [torch.int, torch.long]
        include_selfs = [True, False]
        noncontig_opts = [True, False]
        amin_init = float("inf") if dtype.is_floating_point else torch.iinfo(dtype).max
        amax_init = -float("inf") if dtype.is_floating_point else torch.iinfo(dtype).min
        reduction_init = {"prod": 1, "mean": 0, "amin": amin_init, "amax": amax_init}

        for dest_noncontig, src_noncontig, index_noncontig in product(
            noncontig_opts, repeat=3
        ):
            for idx_dtype, include_self in product(index_dtypes, include_selfs):
                for dim in range(len(size)):
                    num_src = np.random.randint(10)
                    num_dest = size[dim]
                    dest = make_tensor(
                        size, device=device, dtype=dtype, noncontiguous=dest_noncontig
                    )
                    src_size = size[:dim] + (num_src,) + size[dim + 1 :]
                    src = make_tensor(
                        src_size,
                        device=device,
                        dtype=dtype,
                        noncontiguous=src_noncontig,
                    )
                    idx = torch.testing.make_tensor(
                        num_src,
                        low=0,
                        high=num_dest,
                        dtype=idx_dtype,
                        device=device,
                        noncontiguous=index_noncontig,
                    )
                    expected = dest.clone()
                    dest.index_reduce_(dim, idx, src, reduce, include_self=include_self)
                    # fill rows in idx with reduction inits if include_self=False
                    if not include_self:
                        expected.index_fill_(dim, idx.long(), reduction_init[reduce])
                    expected = expected.transpose(0, dim)
                    src = src.transpose(0, dim)
                    for i in range(num_src):
                        if reduce == "prod":
                            expected[idx[i]] *= src[i]
                        elif reduce == "amin":
                            torch.minimum(
                                expected[idx[i]], src[i], out=expected[idx[i]]
                            )
                        elif reduce == "amax":
                            torch.maximum(
                                expected[idx[i]], src[i], out=expected[idx[i]]
                            )
                        else:
                            expected[idx[i]] += src[i]
                    if reduce == "mean":
                        counts = (
                            torch.ones_like(expected)
                            if include_self
                            else torch.zeros_like(expected)
                        )
                        counts.index_add_(0, idx, torch.ones_like(src))
                        counts.masked_fill_(counts == 0, 1)
                        if dtype.is_floating_point:
                            expected.div_(counts)
                        else:
                            expected.div_(counts, rounding_mode="floor")
                    expected = expected.transpose(0, dim)

                    # MPS uses atomics for index_reduce which causes
                    # non-deterministic rounding for low-precision types
                    kwargs = {}
                    if (
                        "mps" in device
                        and dtype in [torch.bfloat16, torch.float16]
                        and reduce in ["mean", "prod"]
                    ):
                        kwargs = {"atol": 0.02, "rtol": 0.1}
                    self.assertEqual(dest, expected, **kwargs)

    @parametrize("include_self", [True, False])
    @parametrize("reduce", ["amin", "amax"])
    @dtypes(torch.half, torch.bfloat16, torch.float32)
    def test_index_reduce_nan(self, device, dtype, reduce, include_self):
        # Slot 0 has NaN in self, slot 1 gets NaN from src, slot 2 gets NaN then a finite value
        nan = float("nan")
        src = torch.tensor([1.0, nan, nan, 5.0], device=device, dtype=dtype)
        idx = torch.tensor([0, 1, 2, 2], device=device)
        dest = torch.tensor([nan, 1.0, 1.0], device=device, dtype=dtype)
        dest.index_reduce_(0, idx, src, reduce, include_self=include_self)
        expected = [nan if include_self else 1.0, nan, nan]
        self.assertEqual(dest, torch.tensor(expected, dtype=dtype), equal_nan=True)

    @dtypes(*all_types_and_complex_and(torch.half, torch.bool, torch.bfloat16))
    def test_index_copy(self, device, dtype):
        # We just test for num_copy <= num_dest, as otherwise there are repeated indices
        # and the behavior is undefined
        num_copy, num_dest = 3, 5

        def make_arg(batch_sizes, n, dim, contig):
            size_arg = batch_sizes[:dim] + (n,) + batch_sizes[dim:]
            return make_tensor(
                size_arg,
                dtype=dtype,
                device=device,
                low=None,
                high=None,
                noncontiguous=not contig,
            )

        def ref_index_copy(tgt, dim, idx, src):
            for i in range(idx.size(0)):
                idx_dest = dim * (slice(None),) + (idx[i],)
                idx_src = dim * (slice(None),) + (i,)
                tgt[idx_dest] = src[idx_src]

        # More thorough testing as in index_add
        for dest_contig, src_contig, index_contig in product([True, False], repeat=3):
            for other_sizes in ((), (4, 5)):
                for dim in range(len(other_sizes)):
                    dest = make_arg(other_sizes, num_dest, dim, dest_contig)
                    src = make_arg(other_sizes, num_copy, dim, src_contig)
                    idx = torch.randperm(num_dest, dtype=torch.int64, device=device)[
                        :num_copy
                    ]
                    if not index_contig:
                        idx = torch.repeat_interleave(idx, 2, dim=-1)
                        idx = idx[..., ::2]
                    dest2 = dest.clone()
                    dest.index_copy_(dim, idx, src)
                    ref_index_copy(dest2, dim, idx, src)
                    self.assertEqual(dest, dest2)

    def test_index_copy_strided_singleton(self, device):
        x = torch.zeros(4, device=device)
        idx = torch.tensor([0], device=device)
        x[::2][:1].index_copy_(0, idx, torch.tensor([7.0], device=device))
        self.assertEqual(x, torch.tensor([7.0, 0.0, 0.0, 0.0]))

    # skipXLA due to an XLA error:
    # https://github.com/pytorch/pytorch/issues/53256
    @skipXLA
    @dtypes(*all_types_and_complex_and(torch.half, torch.bool, torch.bfloat16))
    def test_index_copy_scalars(self, device, dtype):
        # Create the 8 possible combinations of scalar sizes for target / index / source
        scalars = (
            (
                make_tensor(size_t, dtype=dtype, device=device, low=None, high=None),
                make_tensor(size_i, dtype=torch.int64, device=device, low=0, high=1),
                make_tensor(size_s, dtype=dtype, device=device, low=None, high=None),
            )
            for size_t, size_i, size_s in product([(), (1,)], repeat=3)
        )
        for target, idx, source in scalars:
            target.index_copy_(0, idx, source)
            self.assertEqual(target.item(), source.item())

    def _prepare_data_for_index_copy_and_add_deterministic(
        self, dim: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not (dim >= 0 and dim < 3):
            raise AssertionError(f"dim must be in [0, 3), got {dim}")
        a = [5, 4, 3]
        a[dim] = 2000
        x = torch.zeros(a, device=device)
        b = a.copy()
        elems = a[dim] * 20
        b[dim] = elems
        src = torch.rand(b, device=device)
        index = torch.randint(a[dim], (elems,), device=device)
        return (x, index, src)

    @expectedFailureMPS  # See https://github.com/pytorch/pytorch/issues/161029
    def test_index_copy_deterministic(self, device: torch.device) -> None:
        for dim in range(3):
            x, index, src = self._prepare_data_for_index_copy_and_add_deterministic(
                dim, device
            )
            with DeterministicGuard(True):
                y0 = torch.index_copy(x, dim, index, src)

            x0 = x.detach().clone()
            index_list = index.tolist()
            for i in range(len(index_list)):
                if dim == 0:
                    x0[index_list[i], :, :] = src[i, :, :]
                elif dim == 1:
                    x0[:, index_list[i], :] = src[:, i, :]
                elif dim == 2:
                    x0[:, :, index_list[i]] = src[:, :, i]

            self.assertEqual(x0, y0, atol=0, rtol=0)

    @expectedFailureMPS  # See https://github.com/pytorch/pytorch/issues/161029
    def test_index_add_deterministic(self, device: torch.device) -> None:
        for dim in range(3):
            x, index, src = self._prepare_data_for_index_copy_and_add_deterministic(
                dim, device
            )
            alpha = random.random() + 1
            # on CPU it should be deterministic regardless of the deterministic mode
            with DeterministicGuard(True):
                y0 = torch.index_add(x, dim, index, src, alpha=alpha)
                for _ in range(3):
                    y = torch.index_add(x, dim, index, src, alpha=alpha)
                    self.assertEqual(y, y0, atol=0, rtol=0)

            with DeterministicGuard(False):
                for _ in range(3):
                    y_nd = torch.index_add(x, dim, index, src, alpha=alpha)
                    self.assertEqual(y_nd, y0, atol=1e-3, rtol=1e-5)

    def test_index_put_non_accumulate_deterministic(self, device) -> None:
        with DeterministicGuard(True):
            for i in range(3):
                m = random.randint(10, 20)
                elems = random.randint(20000, 30000)
                values = torch.rand(elems, device=device)
                indices = torch.randint(m, (elems,), device=device)
                input = torch.rand(m, device=device)
                output = input.index_put((indices,), values, accumulate=False)

                input_list = input.tolist()
                indices_list = indices.tolist()
                values_list = values.tolist()
                for i, v in zip(indices_list, values_list):
                    input_list[i] = v

                self.assertEqual(output, input_list)

    @dtypes(*all_types_and_complex_and(torch.half, torch.bool, torch.bfloat16))
    @dtypesIfMPS(*all_mps_types_and(torch.bool))  # TODO: Add torch.cfloat here
    def test_index_fill(self, device, dtype):
        x = torch.tensor([[1, 2], [4, 5]], dtype=dtype, device=device)
        index = torch.tensor([0], device=device)
        x.index_fill_(1, index, 0)
        self.assertEqual(x, torch.tensor([[0, 2], [0, 5]], dtype=dtype, device=device))
        if not x.is_complex() and device != "meta":
            with self.assertRaisesRegex(RuntimeError, r"Scalar"):
                x.index_fill_(1, index, 1 + 1j)
        # Make sure that the result stays 0-dim while applied to
        # a 0-dim input
        x = torch.tensor(1, dtype=dtype, device=device)
        self.assertEqual(0, x.index_fill(0, index, -1).dim())
        self.assertEqual(0, x.index_fill_(0, index, -1).dim())

    # The test fails for zero-dimensional tensors on XLA
    @dtypes(
        *all_types_complex_float8_and(
            torch.half,
            torch.bool,
            torch.bfloat16,
            torch.uint16,
            torch.uint32,
            torch.uint64,
        )
    )
    @dtypesIfXPU(*all_types_complex_float8_and(torch.half, torch.bool, torch.bfloat16))
    @dtypesIfMPS(*all_mps_types_and(torch.bool, torch.cfloat))
    def test_index_select(self, device, dtype):
        num_src, num_out = 3, 5

        def make_arg(batch_sizes, n, dim, contig):
            size_arg = batch_sizes[:dim] + (n,) + batch_sizes[dim:]
            return make_tensor(
                size_arg,
                dtype=dtype,
                device=device,
                low=None,
                high=None,
                noncontiguous=not contig,
            )

        def ref_index_select(src, dim, idx):
            # some types not supported on numpy
            not_np_dtypes = (
                torch.bfloat16,
                torch.float8_e5m2,
                torch.float8_e5m2fnuz,
                torch.float8_e4m3fn,
                torch.float8_e4m3fnuz,
            )
            if dtype in not_np_dtypes:
                src = src.float()
            out = torch.from_numpy(
                np.take(src.cpu().numpy(), idx.cpu().numpy(), axis=dim)
            )
            if dtype in not_np_dtypes:
                out = out.to(device=device, dtype=dtype)
            return out

        for src_contig, idx_contig in product([True, False], repeat=2):
            for other_sizes in ((), (4, 5)):
                for dim in range(len(other_sizes)):
                    src = make_arg(other_sizes, num_src, dim, src_contig)
                    idx = make_tensor(
                        (num_out,),
                        dtype=torch.int64,
                        device=device,
                        low=0,
                        high=num_src,
                        noncontiguous=not idx_contig,
                    )
                    out = torch.index_select(src, dim, idx)
                    out2 = ref_index_select(src, dim, idx)
                    self.assertEqual(out, out2)

        for idx_type in (torch.int32, torch.int64):
            other_sizes = (3, 2)
            dim = 1
            src = make_arg(other_sizes, num_src, dim, True)
            idx = make_tensor(
                (num_out,),
                dtype=idx_type,
                device=device,
                low=0,
                high=num_src,
                noncontiguous=False,
            )
            out = torch.index_select(src, dim, idx)
            out2 = ref_index_select(src, dim, idx)
            self.assertEqual(out, out2)

        # Create the 4 possible combinations of scalar sizes for index / source
        scalars = (
            (
                make_tensor(size_s, dtype=dtype, device=device),
                torch.zeros(size_i, dtype=torch.int64, device=device),
            )
            for size_s, size_i in product([(), (1,)], repeat=2)
        )
        for source, idx in scalars:
            out = source.index_select(0, idx)
            self.assertEqual(out.item(), source.item())

    @parametrize("op", ["index_add", "index_copy"])
    @parametrize("shape", [(5,), (3, 4)])
    def test_index_add_copy_empty_index(self, device, op, shape):
        dst = torch.arange(math.prod(shape), dtype=torch.float, device=device).reshape(
            shape
        )
        index = torch.empty(0, dtype=torch.int64, device=device)
        source = torch.empty((0, *shape[1:]), dtype=dst.dtype, device=device)
        kwargs = {"alpha": 2.0} if op == "index_add" else {}
        out = dst.clone()
        getattr(out, op + "_")(0, index, source, **kwargs)
        self.assertEqual(out, dst)

    @onlyAccelerator
    @toleranceOverride(
        {
            torch.float32: tol(atol=1e-5, rtol=1e-3),
            torch.float64: tol(atol=1e-5, rtol=1e-3),
            torch.half: tol(atol=5e-2, rtol=5e-2),
            torch.bfloat16: tol(atol=0.5, rtol=0.5),
        }
    )
    @dtypes(torch.float32, torch.float64, torch.half, torch.bfloat16)
    @parametrize(
        "op,variant,m,n,D",
        [
            ("index_add", "functional", 64, 32, 264),
            ("index_add", "inplace", 64, 32, 264),
            ("index_add", "out", 64, 32, 264),
            ("index_copy", "functional", 64, 32, 264),
            ("index_copy", "inplace", 64, 32, 264),
            ("index_copy", "out", 64, 32, 264),
            ("index_add", "inplace", 1024, 512, 128),
            ("index_add", "inplace", 4096, 3072, 128),
            ("index_add", "inplace", 4096, 1024, 1024),
        ],
    )
    def test_index_add_copy_fast_path(self, device, dtype, op, variant, m, n, D):
        def check(dst, dim, idx, src, alpha=1.0):
            kwargs = {"alpha": alpha} if op == "index_add" else {}
            fn = getattr(torch, op)
            expected = fn(dst.cpu(), dim, idx.cpu(), src.cpu(), **kwargs)
            original = dst.clone()
            if variant == "inplace":
                result = getattr(dst, op + "_")(dim, idx, src, **kwargs)
                self.assertIs(result, dst)
            elif variant == "functional":
                result = fn(dst, dim, idx, src, **kwargs)
                self.assertTrue(result.is_contiguous())
            else:
                out = torch.empty_strided(
                    dst.shape, dst.stride(), device=device, dtype=dtype
                )
                result = fn(dst, dim, idx, src, out=out, **kwargs)
                self.assertIs(result, out)
            tolerances = {"atol": 0, "rtol": 0} if op == "index_copy" else {}
            self.assertEqual(result.cpu(), expected, **tolerances)
            if variant != "inplace":
                self.assertEqual(dst, original, atol=0, rtol=0)

        for idx_dtype in (
            (torch.int32, torch.int64) if op == "index_add" else (torch.int64,)
        ):
            src = make_tensor((n, D), device=device, dtype=dtype)
            # Copy requires distinct indices for a deterministic reference.
            idx = (
                torch.randint(m, (n,), device=device, dtype=idx_dtype)
                if op == "index_add"
                else torch.randperm(m, device=device)[:n]
            )
            check(torch.ones(m, D, device=device, dtype=dtype), 0, idx, src)
            # Layout and fallback checks use only the small in-place cases.
            if variant != "inplace" or m != 64:
                continue
            if op == "index_add":
                check(
                    torch.ones(m, D, device=device, dtype=dtype), 0, idx, src, alpha=2.5
                )

            src_strided = torch.empty(n, 2 * D, device=device, dtype=dtype)[
                :, ::2
            ].copy_(src)
            check(torch.ones(m, D, device=device, dtype=dtype), 0, idx, src_strided)

            dst_mis = (
                torch.empty(m * D + 1, device=device, dtype=dtype)[1:]
                .view(m, D)
                .fill_(1)
            )
            check(dst_mis, 0, idx, src)

            check(
                torch.ones(D, m, device=device, dtype=dtype),
                1,
                idx,
                make_tensor((D, n), device=device, dtype=dtype),
            )

            # Dense slices separated by padding remain eligible.
            dst_padded = torch.ones(m, D + 8, device=device, dtype=dtype)[:, :D]
            src_padded = torch.empty(n, D + 8, device=device, dtype=dtype)[:, :D].copy_(
                src
            )
            check(dst_padded, 0, idx, src_padded)
            check(
                torch.ones(m, D, device=device, dtype=dtype),
                0,
                idx,
                src[:1].expand_as(src),
            )

    @serialTest()
    @onlyAccelerator
    @expectedFailureMPS
    @toleranceOverride(
        {
            # Tolerances follow test_index_add_copy_fast_path: this shape does
            # ~n/m atomic adds per row (~670 here with m=13), and bf16's
            # 7-bit mantissa accumulates noise quickly under non-
            # deterministic atomicAdd ordering. fp32 stays tight.
            torch.float32: tol(atol=1e-4, rtol=1e-3),
            torch.bfloat16: tol(atol=20.0, rtol=0.5),
        }
    )
    @dtypes(torch.float32, torch.bfloat16)
    def test_index_add_smem_stage_alignment_regression(self, device, dtype):
        # Originally test added for CUDA implementation:
        # Regression for SEV S664741: the original D104669063 was reverted
        # when this delegation surfaced a latent scatter_add TMA smem
        # stage-alignment bug -- chunk_bytes < 128 (or not a multiple of
        # 128) plus multi-iter-per-CTA (M_src > grid_x cap of sm*64) wrote
        # stage 1 of the 2-stage pipeline buffer at a non-128-aligned smem
        # offset, faulting in cp.async.bulk. Fixed in PR #184554 by
        # rounding the stage stride to 128 bytes. This test pins the
        # prod shape (small D + high M_src) at the index_add layer so a
        # future refactor of the delegation re-exposing the same shape
        # class is caught here, not in prod.
        device_type = torch.device(device).type

        dp = torch.get_device_module(device_type).get_device_properties(0)

        if device_type == "cuda":
            sm = dp.multi_processor_count
        elif device_type == "xpu":
            sm = dp.xe_core_count
        else:
            raise RuntimeError(f"Unsupported device type {device_type}")

        # D=8 fp32 -> chunk_bytes=32 (< 128). M_src > sm*64 forces every
        # CTA into >= 2 iterations -> stage 1 used. Prod fault was at
        # sm*64=8448 (H100); sm*64 + 256 exposes the regime on any GPU.
        m, n, D = 13, sm * 64 + 256, 8
        src = make_tensor((n, D), device=device, dtype=dtype)
        idx = torch.randint(m, (n,), device=device, dtype=torch.int64)
        out = torch.zeros(m, D, device=device, dtype=dtype)
        expected = out.cpu().clone().index_add_(0, idx.cpu(), src.cpu())
        out.index_add_(0, idx, src)
        self.assertEqual(out.cpu(), expected)

    @serialTest()
    @onlyAccelerator
    @dtypes(torch.complex64, torch.complex128, torch.bool)
    def test_index_add_excluded_dtypes(self, device, dtype):
        # Originally test added for CUDA implementation:
        # scatter_add_'s CUDA dispatch covers neither complex nor bool, so the
        # fast-path delegation in index_add_cuda_impl excludes these dtypes
        # and lets them fall through to indexFunc{Small,Large}Index. Regression
        # test that an eligible-shape (dim=0, alpha=1, contiguous, aligned)
        # call still produces correct results for these dtypes.
        m, n, D = 1024, 512, 128
        if dtype == torch.bool:
            src = torch.randint(0, 2, (n, D), device=device, dtype=dtype)
        else:
            src = make_tensor((n, D), device=device, dtype=dtype)
        out = torch.zeros(m, D, device=device, dtype=dtype)
        idx = torch.randint(m, (n,), device=device, dtype=torch.int64)
        expected = out.cpu().clone().index_add_(0, idx.cpu(), src.cpu())
        out.index_add_(0, idx, src)
        self.assertEqual(out.cpu(), expected)


class TestIndexingCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def _assert_det_index_add_matches_index_put(
        self,
        base: torch.Tensor,
        idx: torch.Tensor,
        src: torch.Tensor,
        alpha: int | float,
    ) -> None:
        try:
            ref = base.clone().index_put_(
                (idx.to(torch.int64),), src * alpha, accumulate=True
            )
        except RuntimeError as ref_err:
            with self.assertRaises(type(ref_err)):
                base.clone().index_add_(0, idx, src, alpha=alpha)
        else:
            got = base.clone().index_add_(0, idx, src, alpha=alpha)
            self.assertEqual(got, ref, atol=0, rtol=0, equal_nan=True)

    def _ran_source_mul(
        self,
        base: torch.Tensor,
        idx: torch.Tensor,
        src: torch.Tensor,
        alpha: int | float,
        *,
        clone_base: bool = True,
    ) -> bool:
        target = base.clone() if clone_base else base
        target_shape = list(src.shape)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=True,
        ) as prof:
            target.index_add_(0, idx, src, alpha=alpha)
        return any(
            event.name == "aten::mul"
            and event.input_shapes
            and event.input_shapes[0] == target_shape
            for event in prof.events()
        )

    # CUDA-specific: only index_add_cuda_impl delegates deterministic mode to
    # index_put_(..., source * alpha, true). Bitwise parity with index_put_
    # fails on CPU bf16/fp16, and int + float alpha differs on CPU.
    @dtypes(
        torch.float32,
        torch.bfloat16,
        torch.float16,
        torch.int64,
        torch.uint8,
    )
    def test_index_add_deterministic_unit_alpha(
        self, device: torch.device, dtype: torch.dtype
    ) -> None:
        with DeterministicGuard(True):
            if not dtype.is_floating_point:
                src = make_tensor((32, 16), device=device, dtype=dtype, low=0, high=10)
                base = make_tensor((8, 16), device=device, dtype=dtype, low=0, high=10)
            else:
                src = make_tensor((32, 16), device=device, dtype=dtype)
                base = make_tensor((8, 16), device=device, dtype=dtype)
                src[0, 1] = float("inf")
                src[0, 2] = float("nan")

            for idx_dtype in (torch.int64, torch.int32):
                idx = torch.randint(0, 8, (32,), device=device, dtype=idx_dtype)
                for alpha in (1, 1.0, 2):
                    self._assert_det_index_add_matches_index_put(base, idx, src, alpha)

    def test_index_add_deterministic_unit_alpha_edge_cases(
        self, device: torch.device
    ) -> None:
        with DeterministicGuard(True):
            # dim > 0, zero-stride source, out=, and uint64 > INT64_MAX alpha.
            base_3d = make_tensor((4, 6, 8), device=device, dtype=torch.float32)
            src_nc = make_tensor((4, 1, 8), device=device, dtype=torch.float32).expand(
                4, 5, 8
            )
            idx_d1 = torch.randint(0, 6, (5,), device=device, dtype=torch.int64)
            out_buf = torch.empty_like(base_3d)
            torch.index_add(base_3d, 1, idx_d1, src_nc, alpha=1, out=out_buf)
            ref_d1 = torch.ops.aten.index_put_(
                base_3d.clone(), [None, idx_d1], src_nc * 1, accumulate=True
            )
            self.assertEqual(out_buf, ref_d1, atol=0, rtol=0)

            big_alpha = (1 << 63) + 1
            got_big = base_3d.clone().index_add_(
                1, idx_d1, src_nc.contiguous(), alpha=big_alpha
            )
            ref_big = torch.ops.aten.index_put_(
                base_3d.clone(),
                [None, idx_d1],
                src_nc.contiguous() * big_alpha,
                accumulate=True,
            )
            self.assertEqual(got_big, ref_big, atol=0, rtol=0)

            # Non-dense overlapping views bypass assert_no_overlap (TooHard).
            for dtype in (torch.float32, torch.bfloat16, torch.int64):
                buf = torch.arange(16 * 8, device=device).reshape(16, 8).to(dtype)
                dst = buf[::2]
                src_alias = buf[:8]
                idx = torch.randint(0, 8, (8,), device=device, dtype=torch.int64)
                ref_alias = dst.clone().index_put_(
                    (idx,), src_alias.clone() * 1, accumulate=True
                )
                dst.index_add_(0, idx, src_alias, alpha=1)
                self.assertEqual(dst, ref_alias, atol=0, rtol=0)

            # Excluded dtypes (FP8, uint16, bool, complex) keep `source * alpha`
            # semantics: matching errors, promotion, or complex (Inf+0j)*1 NaN.
            idx_small = torch.tensor([0, 1], device=device, dtype=torch.int64)
            for dtype in (torch.float8_e4m3fn, torch.uint16, torch.bool):
                base = torch.zeros(4, 4, device=device, dtype=dtype)
                src = torch.zeros(2, 4, device=device, dtype=dtype)
                self._assert_det_index_add_matches_index_put(base, idx_small, src, 1)

            base_c = torch.zeros(4, 4, device=device, dtype=torch.complex64)
            src_c = torch.full(
                (2, 4), complex(float("inf"), 0.0), device=device, dtype=torch.complex64
            )
            self._assert_det_index_add_matches_index_put(base_c, idx_small, src_c, 1)

    @skipIfTorchDynamo("profiles eager ATen dispatch")
    def test_index_add_deterministic_unit_alpha_skips_mul(
        self, device: torch.device
    ) -> None:
        with DeterministicGuard(True):
            idx = torch.randint(0, 8, (32,), device=device, dtype=torch.int64)

            for dtype, alpha in (
                (torch.float32, 1),
                (torch.float32, 1.0),
                (torch.bfloat16, 1),
                (torch.int64, 1),
            ):
                base = make_tensor((8, 16), device=device, dtype=dtype)
                src = make_tensor((32, 16), device=device, dtype=dtype)
                self.assertFalse(
                    self._ran_source_mul(base, idx, src, alpha),
                    msg=f"expected mul skip for {dtype} alpha={alpha!r}",
                )

            base_f = make_tensor((8, 16), device=device, dtype=torch.float32)
            src_f = make_tensor((32, 16), device=device, dtype=torch.float32)
            self.assertTrue(self._ran_source_mul(base_f, idx, src_f, 2))
            self.assertTrue(self._ran_source_mul(base_f, idx, src_f, (1 << 63) + 1))

            buf = torch.arange(16 * 8, device=device, dtype=torch.float32).reshape(
                16, 8
            )
            dst = buf[::2]
            src_alias = buf[:8]
            idx_alias = torch.randint(0, 8, (8,), device=device, dtype=torch.int64)
            self.assertTrue(
                self._ran_source_mul(dst, idx_alias, src_alias, 1, clone_base=False)
            )

            base_c = make_tensor((8, 16), device=device, dtype=torch.complex64)
            src_c = make_tensor((32, 16), device=device, dtype=torch.complex64)
            self.assertTrue(self._ran_source_mul(base_c, idx, src_c, 1))

    def _skip_unless_sorted_index_add_arch(self):
        if not evaluate_gfx_arch_within(["gfx942", "gfx950"]):
            self.skipTest("requires the MI300x/MI350x sorted index_add path")

    def _ran_sorted_index_add(self, fn):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            fn()
            torch.cuda.synchronize()
        return any(
            "index_add_sorted_prepare_sort_kernel" in event.name
            for event in prof.events()
        )

    def _sorted_index_add_index(self, pattern, num_indices, device):
        if pattern == "single_row":
            num_rows = 2
            index = torch.zeros(num_indices, device=device, dtype=torch.long)
        elif pattern == "medium_runs":
            num_rows = num_indices // 2000
            index = torch.randperm(num_indices, device=device).remainder(num_rows)
        elif pattern == "unique":
            num_rows = num_indices
            index = torch.randperm(num_indices, device=device)
        elif pattern == "more_rows_than_indices":
            num_rows = 2 * num_indices
            index = torch.randint(0, num_rows, (num_indices,), device=device)
        elif pattern in ("run_length_edges", "run_length_edges_with_singletons"):
            # Lengths straddle both compact strides (128, 512) and the 8192-entry
            # long-run threshold. Singletons pull the average run below 128,
            # which switches the compact stride from 128 to 512.
            edges = [127, 128, 129, 511, 512, 513, 8191, 8192, 8193]
            with_singletons = pattern == "run_length_edges_with_singletons"
            lengths = edges * (18 if with_singletons else 37)
            remainder = num_indices - sum(lengths)
            lengths += [1] * remainder if with_singletons else [remainder]
            num_rows = len(lengths)
            rows = torch.randperm(num_rows, device=device)
            index = rows.repeat_interleave(torch.tensor(lengths, device=device))
            index = index[torch.randperm(num_indices, device=device)]
        else:
            self.assertEqual(pattern, "mixed_runs")
            num_rows = num_indices // 4
            long_count = num_indices // 2
            medium_count = num_indices // 4
            short_count = num_indices - long_count - medium_count
            index = torch.cat(
                [
                    torch.zeros(long_count, device=device, dtype=torch.long),
                    torch.randint(1, 101, (medium_count,), device=device),
                    torch.randint(101, num_rows, (short_count,), device=device),
                ]
            )[torch.randperm(num_indices, device=device)]
        return index, num_rows

    def _sorted_index_add_case(self, device, dtype, pattern, layout="dim0"):
        num_indices = 1000000
        dim, outer_size, inner_size, index_dtype = {
            "dim0": (0, None, 128, torch.long),
            "dim1": (1, 2, 128, torch.long),
            "inner256": (0, None, 256, torch.long),
        }[layout]
        index, num_rows = self._sorted_index_add_index(pattern, num_indices, device)
        prefix = (outer_size,) if outer_size else ()
        source_shape = prefix + (num_indices, inner_size)
        # ~32 small integers per output element keeps every partial sum exact in bf16.
        keep = (32.0 / torch.bincount(index, minlength=num_rows)[index]).clamp(max=1)
        keep_shape = [1] * len(source_shape)
        keep_shape[dim] = num_indices
        mask = torch.rand(source_shape, device=device) < keep.view(keep_shape)
        values = torch.randint(-3, 4, source_shape, device=device)
        source = (values * mask).to(dtype)
        target = torch.randint(-4, 5, prefix + (num_rows, inner_size), device=device)
        return target.to(dtype), dim, index.to(index_dtype), source

    def _check_sorted_index_add(
        self, target, dim, index, source, *, alpha=1, expect_sorted=True
    ):
        expected = (
            target.cpu()
            .double()
            .index_add_(dim, index.cpu(), source.cpu().double(), alpha=alpha)
            .to(target.dtype)
        )
        ran_sorted = self._ran_sorted_index_add(
            lambda: target.index_add_(dim, index, source, alpha=alpha)
        )
        self.assertEqual(ran_sorted, expect_sorted)
        self.assertEqual(target.cpu(), expected, atol=0, rtol=0)

    def _runs_of_512_index(self, num_indices, device):
        # Runs of exactly 512 entries, first in sorted order so each run is one
        # 512-aligned chunk, padded with singleton rows so the average run stays
        # below 128 and the compact stride is 512.
        num_runs = 1000
        run_entries = num_runs * 512
        index = torch.cat(
            [
                torch.arange(run_entries, device=device).div(
                    512, rounding_mode="floor"
                ),
                torch.arange(
                    num_runs, num_runs + num_indices - run_entries, device=device
                ),
            ]
        )
        return index, num_runs

    def _misaligned_copy(self, tensor):
        storage = torch.empty(
            tensor.numel() + 1, device=tensor.device, dtype=tensor.dtype
        )
        return storage[1:].view_as(tensor).copy_(tensor)

    @serialTest()
    @dtypes(torch.half, torch.bfloat16, torch.float32, torch.float64)
    @parametrize(
        "pattern",
        [
            "single_row",
            "medium_runs",
            "unique",
            "more_rows_than_indices",
            "mixed_runs",
            "run_length_edges",
            "run_length_edges_with_singletons",
        ],
    )
    def test_index_add_sorted_matches_reference(self, device, dtype, pattern):
        self._skip_unless_sorted_index_add_arch()
        self._check_sorted_index_add(
            *self._sorted_index_add_case(device, dtype, pattern)
        )

    @serialTest()
    @dtypes(torch.half, torch.bfloat16, torch.float32, torch.float64)
    @parametrize("layout", ["dim1", "inner256"])
    def test_index_add_sorted_layouts(self, device, dtype, layout):
        self._skip_unless_sorted_index_add_arch()
        self._check_sorted_index_add(
            *self._sorted_index_add_case(device, dtype, "mixed_runs", layout)
        )

    @serialTest()
    @parametrize(
        "case",
        [
            "alpha",
            "misaligned_self",
            "misaligned_source",
            "int32_index",
            "non_contiguous_self",
            "non_contiguous_source",
            "non_contiguous_index",
            "misaligned_half_self",
            "unsupported_dtype",
            "below_sort_threshold",
            "inner_size_64",
            "deterministic",
        ],
    )
    def test_index_add_sorted_dispatch(self, device, case):
        self._skip_unless_sorted_index_add_arch()
        target, dim, index, source = self._sorted_index_add_case(
            device, torch.bfloat16, "mixed_runs"
        )
        alpha = 1
        expect_sorted = False
        if case == "alpha":
            alpha = 2
        elif case == "misaligned_self":
            target = self._misaligned_copy(target)
        elif case == "misaligned_source":
            source = self._misaligned_copy(source)
            expect_sorted = True
        elif case == "int32_index":
            index = index.int()
            expect_sorted = True
        elif case == "non_contiguous_self":
            target = target.t().contiguous().t()
        elif case == "non_contiguous_source":
            source = source.t().contiguous().t()
        elif case == "non_contiguous_index":
            index = torch.stack([index, index], dim=1)[:, 0]
        elif case == "misaligned_half_self":
            target = self._misaligned_copy(target.half())
            source = source.half()
        elif case == "unsupported_dtype":
            target = target.int()
            source = source.int()
        elif case == "below_sort_threshold":
            index = index[:8192]
            source = source[:8192]
        elif case == "inner_size_64":
            target = target[:, :64].contiguous()
            source = source[:, :64].contiguous()

        with DeterministicGuard(case == "deterministic"):
            self._check_sorted_index_add(
                target, dim, index, source, alpha=alpha, expect_sorted=expect_sorted
            )

    @serialTest()
    @parametrize("reduction_kind", ["compact", "long"])
    def test_index_select_backward_sorted_accumulates_in_half(
        self, device, reduction_kind
    ):
        self._skip_unless_sorted_index_add_arch()
        num_indices = 1000000
        inner_size = 128
        chunk_size = 512
        contributions_cpu = torch.tensor([0.000001, 0.0031], dtype=torch.half)
        pair_sum = contributions_cpu.float().sum()
        full_chunk_sum = (pair_sum * (chunk_size // 2)).half()
        remainder = num_indices % chunk_size
        remainder_sum = (pair_sum * (remainder // 2)).half()
        if reduction_kind == "compact":
            index, num_runs = self._runs_of_512_index(num_indices, device)
            num_rows = int(index.max().item()) + 1
            singles = contributions_cpu[
                torch.arange(num_runs * chunk_size, num_indices).remainder(2)
            ]
            expected = torch.cat(
                [
                    torch.full((num_runs,), full_chunk_sum.item(), dtype=torch.half),
                    singles,
                ]
            )
            expected = expected.unsqueeze(1).expand(-1, inner_size).contiguous()
        else:
            num_rows = 1
            index = torch.zeros(num_indices, device=device, dtype=torch.int64)
            expected_value = (
                full_chunk_sum.float() * (num_indices // chunk_size)
                + remainder_sum.float()
            ).half()
            expected = torch.empty((num_rows, inner_size), dtype=torch.half).fill_(
                expected_value.item()
            )

        source = torch.zeros(
            (num_rows, inner_size),
            device=device,
            dtype=torch.half,
            requires_grad=True,
        )
        contributions = contributions_cpu.to(device)
        grad_rows = contributions[torch.arange(num_indices, device=device).remainder(2)]
        grad = grad_rows.unsqueeze(1).expand(-1, inner_size).contiguous()

        ran_sorted = self._ran_sorted_index_add(
            lambda: source.index_select(0, index).backward(grad)
        )

        self.assertTrue(ran_sorted)
        self.assertEqual(source.grad.cpu(), expected, atol=0, rtol=0)

    @serialTest()
    @parametrize("reduction_kind", ["compact", "long"])
    @parametrize("grad_alignment", ["aligned", "misaligned"])
    def test_index_select_backward_sorted_accumulates_bfloat16_in_float(
        self, device, reduction_kind, grad_alignment
    ):
        self._skip_unless_sorted_index_add_arch()
        num_indices = 1000000
        inner_size = 128
        if reduction_kind == "compact":
            index, _ = self._runs_of_512_index(num_indices, device)
        else:
            index = torch.zeros(num_indices, device=device, dtype=torch.int64)
        num_rows = int(index.max().item()) + 1
        # A bf16 running sum of 512 equal values stalls at 256 * value.
        feature_values = (
            torch.arange(inner_size, device=device).remainder(4) + 1
        ) * 0.25
        grad = feature_values.to(torch.bfloat16).expand(num_indices, inner_size)
        grad = grad.contiguous()
        if grad_alignment == "misaligned":
            grad = self._misaligned_copy(grad)
        source = torch.zeros(
            (num_rows, inner_size),
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        counts = torch.bincount(index, minlength=num_rows).double()
        expected = (counts.unsqueeze(1) * feature_values.double()).to(torch.bfloat16)

        ran_sorted = self._ran_sorted_index_add(
            lambda: source.index_select(0, index).backward(grad)
        )

        self.assertTrue(ran_sorted)
        self.assertEqual(source.grad, expected, atol=0, rtol=0)

    @dtypes(torch.bool, torch.bfloat16, torch.float32)
    def test_index_single_dim_copies_bits(self, device, dtype):
        # The element gather copies elements bit for bit (NaN payloads, signed
        # zeros, bool bytes other than 0 and 1), for negative indices too.
        int_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[dtype.itemsize]
        info = torch.iinfo(int_dtype)
        n = 300001
        bits = torch.randint(info.min, info.max, (n,), dtype=int_dtype, device=device)
        idx = torch.randint(-n, n, (200000,), device=device)
        actual = bits.view(dtype)[idx].view(int_dtype).cpu()
        self.assertEqual(actual, bits.cpu()[idx.cpu()], atol=0, rtol=0)

    @dtypes(torch.bfloat16, torch.float32)
    def test_index_strided_index(self, device, dtype):
        # x[idx[::step]]: on gfx1250, wide rows at a row count above the
        # row-sized launch thresholds (4 rows and 6144 16-byte vectors per
        # multiprocessor) take the strided-index row gather, negative indices
        # included; 64 rows and 128-element rows take other paths.
        cus = torch.cuda.get_device_properties(device).multi_processor_count
        for row_elems in (128, 1536, 8192):
            rows = max(4 * cus, 6144 * 16 * cus // (row_elems * dtype.itemsize)) + 7
            src = make_tensor((1024, row_elems), device=device, dtype=dtype)
            for n in (64, rows):
                for step in (2, 3):
                    idx = torch.randint(-1024, 1024, (n * step,), device=device)[::step]
                    self.assertEqual(src[idx], src.cpu()[idx.cpu()], atol=0, rtol=0)


# The tests below are from NumPy test_indexing.py with some modifications to
# make them compatible with PyTorch. It's licensed under the BDS license below:
#
# Copyright (c) 2005-2017, NumPy Developers.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
#     * Redistributions of source code must retain the above copyright
#        notice, this list of conditions and the following disclaimer.
#
#     * Redistributions in binary form must reproduce the above
#        copyright notice, this list of conditions and the following
#        disclaimer in the documentation and/or other materials provided
#        with the distribution.
#
#     * Neither the name of the NumPy Developers nor the names of any
#        contributors may be used to endorse or promote products derived
#        from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


class NumpyTestsDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_index_no_floats(self, device):
        a = torch.tensor([[[5.0]]], device=device)

        self.assertRaises(IndexError, lambda: a[0.0])
        self.assertRaises(IndexError, lambda: a[0, 0.0])
        self.assertRaises(IndexError, lambda: a[0.0, 0])
        self.assertRaises(IndexError, lambda: a[0.0, :])
        self.assertRaises(IndexError, lambda: a[:, 0.0])
        self.assertRaises(IndexError, lambda: a[:, 0.0, :])
        self.assertRaises(IndexError, lambda: a[0.0, :, :])
        self.assertRaises(IndexError, lambda: a[0, 0, 0.0])
        self.assertRaises(IndexError, lambda: a[0.0, 0, 0])
        self.assertRaises(IndexError, lambda: a[0, 0.0, 0])
        self.assertRaises(IndexError, lambda: a[-1.4])
        self.assertRaises(IndexError, lambda: a[0, -1.4])
        self.assertRaises(IndexError, lambda: a[-1.4, 0])
        self.assertRaises(IndexError, lambda: a[-1.4, :])
        self.assertRaises(IndexError, lambda: a[:, -1.4])
        self.assertRaises(IndexError, lambda: a[:, -1.4, :])
        self.assertRaises(IndexError, lambda: a[-1.4, :, :])
        self.assertRaises(IndexError, lambda: a[0, 0, -1.4])
        self.assertRaises(IndexError, lambda: a[-1.4, 0, 0])
        self.assertRaises(IndexError, lambda: a[0, -1.4, 0])
        # self.assertRaises(IndexError, lambda: a[0.0:, 0.0])
        # self.assertRaises(IndexError, lambda: a[0.0:, 0.0,:])

    def test_none_index(self, device):
        # `None` index adds newaxis
        a = tensor([1, 2, 3], device=device)
        self.assertEqual(a[None].dim(), a.dim() + 1)

    def test_empty_tuple_index(self, device):
        # Empty tuple index creates a view
        a = tensor([1, 2, 3], device=device)
        self.assertEqual(a[()], a)
        self.assertEqual(a[()].data_ptr(), a.data_ptr())

    def test_empty_fancy_index(self, device):
        # Empty list index creates an empty array
        a = tensor([1, 2, 3], device=device)
        self.assertEqual(a[[]], torch.tensor([], dtype=torch.long, device=device))

        b = tensor([], device=device).long()
        self.assertEqual(a[[]], torch.tensor([], dtype=torch.long, device=device))

        b = tensor([], device=device).float()
        self.assertRaises(IndexError, lambda: a[b])

    def test_ellipsis_index(self, device):
        a = tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=device)
        self.assertIsNot(a[...], a)
        self.assertEqual(a[...], a)
        # `a[...]` was `a` in numpy <1.9.
        self.assertEqual(a[...].data_ptr(), a.data_ptr())

        # Slicing with ellipsis can skip an
        # arbitrary number of dimensions
        self.assertEqual(a[0, ...], a[0])
        self.assertEqual(a[0, ...], a[0, :])
        self.assertEqual(a[..., 0], a[:, 0])

        # In NumPy, slicing with ellipsis results in a 0-dim array. In PyTorch
        # we don't have separate 0-dim arrays and scalars.
        self.assertEqual(a[0, ..., 1], torch.tensor(2, device=device))

        # Assignment with `(Ellipsis,)` on 0-d arrays
        b = torch.tensor(1)
        b[(Ellipsis,)] = 2
        self.assertEqual(b, 2)

    def test_single_int_index(self, device):
        # Single integer index selects one row
        a = tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=device)

        self.assertEqual(a[0], [1, 2, 3])
        self.assertEqual(a[-1], [7, 8, 9])

        # Index out of bounds produces IndexError
        self.assertRaises(IndexError, a.__getitem__, 1 << 30)
        # Index overflow produces Exception  NB: different exception type
        self.assertRaises(Exception, a.__getitem__, 1 << 64)

    def test_single_bool_index(self, device):
        # Single boolean index
        a = tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=device)

        self.assertEqual(a[True], a[None])
        self.assertEqual(a[False], a[None][0:0])

    def test_boolean_shape_mismatch(self, device):
        arr = torch.ones((5, 4, 3), device=device)

        index = tensor([True], device=device)
        self.assertRaisesRegex(IndexError, "mask", lambda: arr[index])

        index = tensor([False] * 6, device=device)
        self.assertRaisesRegex(IndexError, "mask", lambda: arr[index])

        index = torch.zeros(4, 4, dtype=torch.bool, device=device)
        self.assertRaisesRegex(IndexError, "mask", lambda: arr[index])
        self.assertRaisesRegex(IndexError, "mask", lambda: arr[(slice(None), index)])

    def test_boolean_indexing_onedim(self, device):
        # Indexing a 2-dimensional array with
        # boolean array of length one
        a = tensor([[0.0, 0.0, 0.0]], device=device)
        b = tensor([True], device=device)
        self.assertEqual(a[b], a)
        # boolean assignment
        a[b] = 1.0
        self.assertEqual(a, tensor([[1.0, 1.0, 1.0]], device=device))

    # https://github.com/pytorch/pytorch/issues/127003
    @xfailIfTorchDynamo
    def test_boolean_assignment_value_mismatch(self, device):
        # A boolean assignment should fail when the shape of the values
        # cannot be broadcast to the subscription. (see also gh-3458)
        a = torch.arange(0, 4, device=device)

        def f(a, v):
            a[a > -1] = tensor(v).to(device)

        self.assertRaisesRegex(Exception, "shape mismatch", f, a, [])
        self.assertRaisesRegex(Exception, "shape mismatch", f, a, [1, 2, 3])
        self.assertRaisesRegex(Exception, "shape mismatch", f, a[:1], [1, 2, 3])

    def test_boolean_indexing_twodim(self, device):
        # Indexing a 2-dimensional array with
        # 2-dimensional boolean array
        a = tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=device)
        b = tensor(
            [[True, False, True], [False, True, False], [True, False, True]],
            device=device,
        )
        self.assertEqual(a[b], tensor([1, 3, 5, 7, 9], device=device))
        self.assertEqual(a[b[1]], tensor([[4, 5, 6]], device=device))
        self.assertEqual(a[b[0]], a[b[2]])

        # boolean assignment
        a[b] = 0
        self.assertEqual(a, tensor([[0, 2, 0], [4, 0, 6], [0, 8, 0]], device=device))

    def test_boolean_indexing_weirdness(self, device):
        # Weird boolean indexing things
        a = torch.ones((2, 3, 4), device=device)
        self.assertEqual((0, 2, 3, 4), a[False, True, ...].shape)
        self.assertEqual(
            torch.ones(1, 2, device=device), a[True, [0, 1], True, True, [1], [[2]]]
        )
        self.assertRaises(IndexError, lambda: a[False, [0, 1], ...])

    def test_boolean_indexing_weirdness_tensors(self, device):
        # Weird boolean indexing things
        false = torch.tensor(False, device=device)
        true = torch.tensor(True, device=device)
        a = torch.ones((2, 3, 4), device=device)
        self.assertEqual((0, 2, 3, 4), a[False, True, ...].shape)
        self.assertEqual(
            torch.ones(1, 2, device=device), a[true, [0, 1], true, true, [1], [[2]]]
        )
        self.assertRaises(IndexError, lambda: a[false, [0, 1], ...])

    def test_boolean_indexing_alldims(self, device):
        true = torch.tensor(True, device=device)
        a = torch.ones((2, 3), device=device)
        self.assertEqual((1, 2, 3), a[True, True].shape)
        self.assertEqual((1, 2, 3), a[true, true].shape)

    def test_boolean_list_indexing(self, device):
        # Indexing a 2-dimensional array with
        # boolean lists
        a = tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=device)
        b = [True, False, False]
        c = [True, True, False]
        self.assertEqual(a[b], tensor([[1, 2, 3]], device=device))
        self.assertEqual(a[b, b], tensor([1], device=device))
        self.assertEqual(a[c], tensor([[1, 2, 3], [4, 5, 6]], device=device))
        self.assertEqual(a[c, c], tensor([1, 5], device=device))

    def test_everything_returns_views(self, device):
        # Before `...` would return a itself.
        a = tensor([5], device=device)

        self.assertIsNot(a, a[()])
        self.assertIsNot(a, a[...])
        self.assertIsNot(a, a[:])

    def test_broaderrors_indexing(self, device):
        a = torch.zeros(5, 5, device=device)
        self.assertRaisesRegex(
            IndexError, "shape mismatch", a.__getitem__, ([0, 1], [0, 1, 2])
        )
        self.assertRaisesRegex(
            IndexError, "shape mismatch", a.__setitem__, ([0, 1], [0, 1, 2]), 0
        )

    @skipXPUIf(True, "XPU asserts instead of raising an exception")
    @skipCUDAIf(True, "CUDA asserts instead of raising an exception")
    def test_trivial_fancy_out_of_bounds(self, device):
        a = torch.zeros(5, device=device)
        ind = torch.ones(20, dtype=torch.int64, device=device)
        ind[-1] = 10
        self.assertRaises(IndexError, a.__getitem__, ind)
        self.assertRaises(IndexError, a.__setitem__, ind, 0)
        ind = torch.ones(20, dtype=torch.int64, device=device)
        ind[0] = 11
        self.assertRaises(IndexError, a.__getitem__, ind)
        self.assertRaises(IndexError, a.__setitem__, ind, 0)

    def test_index_is_larger(self, device):
        # Simple case of fancy index broadcasting of the index.
        a = torch.zeros((5, 5), device=device)
        a[[[0], [1], [2]], [0, 1, 2]] = tensor([2.0, 3.0, 4.0], device=device)

        self.assertTrue((a[:3, :3] == tensor([2.0, 3.0, 4.0], device=device)).all())

    def test_broadcast_subspace(self, device):
        a = torch.zeros((100, 100), device=device)
        v = torch.arange(0.0, 100, device=device)[:, None]
        b = torch.arange(99, -1, -1, device=device).long()
        a[b] = v
        expected = b.float().unsqueeze(1).expand(100, 100)
        self.assertEqual(a, expected)

    def test_truncate_leading_1s(self, device):
        col_max = torch.randn(1, 4)
        kernel = col_max.T * col_max  # [4, 4] tensor
        kernel2 = kernel.clone()
        # Set the diagonal
        kernel[range(len(kernel)), range(len(kernel))] = torch.square(col_max)
        torch.diagonal(kernel2).copy_(torch.square(col_max.view(4)))
        self.assertEqual(kernel, kernel2)


instantiate_device_type_tests(
    TestIndexingDevice, globals(), except_for="meta", allow_mps=True, allow_xpu=True
)
instantiate_device_type_tests(TestIndexingCUDA, globals(), only_for="cuda")

instantiate_device_type_tests(
    NumpyTestsDevice, globals(), except_for="meta", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
