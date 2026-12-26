# Owner(s): ["module: scatter & gather ops"]

import itertools
import random
import unittest
from typing import NamedTuple
from unittest.mock import patch

import torch

from torch.testing import make_tensor
from torch.testing._internal.common_cuda import (
    gfx_arch_supports_opportunistic_fastatomics,
    SM80OrLater,
    SM90OrLater,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
    onlyAccelerator,
    dtypes,
    dtypesIfCUDA,
    dtypesIfXPU,
    skipCUDAIf,
    toleranceOverride,
    tol,
)
from torch.testing._internal.common_dtype import (
    all_passthru_types,
    all_passthru_types_and,
    get_all_dtypes,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    serialTest,
    skipIfNoCuteDSL,
    subtest,
    TestCase,
    TEST_CUDA,
    TEST_WITH_ROCM,
)

# Protects against includes accidentally setting the default dtype
if torch.get_default_dtype() is not torch.float32:
    raise AssertionError("default dtype should be float32")


# Note: test_scatter_gather_ops.py
# This test file tests scatter and gather operations,
#   like torch.scatter and torch.gather.

class TestScatterGather(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("index_dtype", [torch.int64, torch.int32])
    @parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
    def test_scatter_expanded_index(self, dtype, index_dtype):
        device = "cpu"

        def helper(input_size, idx_size):
            input = torch.randn(input_size, device=device).to(dtype=dtype)
            input2 = input.clone()

            shape = [1] * len(input_size)
            shape[0] = idx_size
            dim_size = input_size[0]
            idx = torch.randint(0, dim_size, shape, dtype=index_dtype)

            # The fast path on scatter when index is expanded
            # will depend on sorted index where the collected src indice
            # for each row in input will be mapped to rowptrs in a CSR format.
            # Create some empty rows by masking:
            mask = (idx > 1) * (idx < 4)
            idx[mask] = 0

            expanded_shape = input_size
            expanded_shape[0] = idx_size
            idx = idx.expand(expanded_shape)
            idx2 = idx.contiguous()
            src = torch.randn(expanded_shape, device=device).to(dtype=dtype)

            out = input.scatter_add(0, idx, src)
            out2 = input2.scatter_add(0, idx2, src)
            self.assertEqual(out, out2)

            for reduce in ["sum", "prod", "mean", "amax", "amin"]:
                for include_self in [True, False]:
                    out = input.scatter_reduce(0, idx, src, reduce=reduce, include_self=include_self)
                    out2 = input2.scatter_reduce(0, idx2, src, reduce=reduce, include_self=include_self)
                    self.assertEqual(out, out2)

        helper([50, 17], 100)
        helper([50, 1], 100)
        helper([50, 8, 7], 100)
        helper([50, 3, 4, 5], 100)

    @parametrize("index_dtype", [torch.int64, torch.int32])
    @parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
    def test_gather_expanded_index(self, dtype, index_dtype):
        device = "cpu"

        # Test when index is [N, 1], which would have stride [1, 0]
        # should be excluded from the fast path when index ix expanded
        input = torch.arange(25).view(5, 5)
        input2 = input.to(dtype=dtype)

        idx = torch.arange(5).view(5, 1)
        out = torch.gather(input, 0, idx)
        out2 = torch.gather(input2, 0, idx)

        self.assertEqual(out.to(dtype=dtype), out2)

        def helper(input_size, idx_size):
            input = torch.randn(input_size, device=device).to(dtype=dtype)
            input2 = input.clone()

            shape = [1] * len(input_size)
            shape[0] = idx_size
            dim_size = input_size[0]
            idx = torch.randint(0, dim_size, shape, dtype=index_dtype)

            # Test the fast path on gather when index is expanded
            expanded_shape = input_size
            expanded_shape[0] = idx_size
            idx = idx.expand(expanded_shape)
            idx2 = idx.contiguous()

            out = torch.gather(input, 0, idx)
            out2 = torch.gather(input2, 0, idx2)

            self.assertEqual(out, out2)

            # test unsqueezed index
            # expanded_index kernel can not handle the case:
            # the size > 1 and stride == 1 at a dimension.
            # for example: the index with size of [1, 8, 7],  stride of [1, 1, 0].
            # see https://github.com/pytorch/pytorch/issues/129093
            def unsqueeze_helper(idx, dim):
                if dim == 2:
                    return idx.unsqueeze(1).t()
                else:
                    return unsqueeze_helper(idx, dim - 1).unsqueeze(dim - 1)

            idx = torch.randint(0, dim_size, (input.shape[1],), dtype=index_dtype)
            idx = unsqueeze_helper(idx, len(input_size))
            expanded_shape[0] = 1
            idx = idx.expand(expanded_shape)
            idx2 = idx.contiguous()
            out = torch.gather(input, 0, idx)
            out2 = torch.gather(input2, 0, idx2)
            self.assertEqual(out, out2)

        helper([50, 17], 100)
        helper([50, 1], 100)
        helper([50, 8, 7], 100)
        helper([50, 3, 4, 5], 100)

    def test_scatter_out_variant_dynamic_shapes(self):
        device = "cpu"
        dtype = torch.float32
        # Regression test for https://github.com/pytorch/pytorch/issues/194103

        def scatter_src(x, index, src, out):
            return torch.scatter(x, 1, index, src, out=out)

        def scatter_add(x, index, src, out):
            return torch.scatter_add(x, 1, index, src, out=out)

        def scatter_value(x, index, out):
            return torch.scatter(x, 1, index, 1.0, out=out)

        for fn, needs_src in (
            (scatter_src, True),
            (scatter_add, True),
            (scatter_value, False),
        ):
            compiled = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)
            for width in (2, 3, 5):
                x = torch.zeros(1, width, device=device, dtype=dtype)
                index = torch.arange(width, device=device).unsqueeze(0)
                src = torch.ones(1, width, device=device, dtype=dtype)
                eager_out = torch.empty_like(x)
                compiled_out = torch.empty_like(x)
                args = (x, index, src, eager_out) if needs_src else (x, index, eager_out)
                compiled_args = (
                    (x, index, src, compiled_out) if needs_src else (x, index, compiled_out)
                )
                fn(*args)
                compiled(*compiled_args)
                self.assertEqual(eager_out, compiled_out)

    def test_scatter_add_out_dynamic_shapes_empty_index(self):
        device = "cpu"
        dtype = torch.float32
        # Regression test for https://github.com/pytorch/pytorch/issues/194103.

        def scatter_add(x, index, src, out):
            return torch.scatter_add(x, 1, index, src, out=out)

        compiled = torch.compile(scatter_add, backend="eager", fullgraph=True, dynamic=True)
        for width in (2, 3, 0, 5):
            x = torch.zeros(1, width, device=device, dtype=dtype)
            index = torch.arange(width, device=device).unsqueeze(0)
            src = torch.ones(1, width, device=device, dtype=dtype)
            eager_out = torch.empty_like(x)
            compiled_out = torch.empty_like(x)
            scatter_add(x, index, src, eager_out)
            compiled(x, index, src, compiled_out)
            self.assertEqual(eager_out, compiled_out)

class TestScatterGatherDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    # Fills an index tensor with valid indices
    def _fill_indices(self, idx, dim, dim_size, elems_per_row, m, n, o, unique_indices=True):
        for i in range(1 if dim == 0 else m):
            for j in range(1 if dim == 1 else n):
                for k in range(1 if dim == 2 else o):
                    ii = [i, j, k]
                    ii[dim] = slice(0, idx.size(dim) + 1)
                    if unique_indices:
                        idx[tuple(ii)] = torch.randperm(dim_size)[0:elems_per_row]
                    else:
                        idx[tuple(ii)] = torch.randint(dim_size, (elems_per_row,))

    @dtypes(*all_passthru_types())
    @dtypesIfCUDA(*all_passthru_types_and(torch.chalf))
    @dtypesIfXPU(*all_passthru_types_and(torch.chalf))
    def test_gather(self, device, dtype):
        m, n, o = random.randint(10, 20), random.randint(10, 20), random.randint(10, 20)
        elems_per_row = random.randint(1, 10)
        dim = random.randrange(3)

        src = make_tensor((m, n, o), device=device, dtype=dtype)
        idx_size = [m, n, o]
        idx_size[dim] = elems_per_row
        idx = make_tensor(idx_size, device=device, dtype=torch.long)
        self._fill_indices(idx, dim, src.size(dim), elems_per_row, m, n, o)

        actual = torch.gather(src, dim, idx)
        expected = torch.zeros(idx_size, device=device, dtype=dtype)
        for i in range(idx_size[0]):
            for j in range(idx_size[1]):
                for k in range(idx_size[2]):
                    ii = [i, j, k]
                    ii[dim] = idx[i, j, k]
                    expected[i, j, k] = src[tuple(ii)]
        self.assertEqual(actual, expected, atol=0, rtol=0)

        # Guarded because torch.max isn't defined for complex or barebones
        # unsigned tensors.
        max_unsupported = (
            dtype.is_complex
            or dtype in (torch.uint16, torch.uint32, torch.uint64)
        )
        if not max_unsupported:
            src = make_tensor((3, 4, 5), device=device, dtype=dtype)
            expected, idx = src.max(2, True)
            actual = torch.gather(src, 2, idx)
            self.assertEqual(actual, expected, atol=0, rtol=0)

    @serialTest()
    @dtypes(torch.int8, torch.bfloat16)
    def test_gather_large(self, device, dtype):
        many_rows = 1031
        if device.startswith("cuda"):
            properties = torch.cuda.get_device_properties(device)
            # Match max_num_threads=256 and max_block_waves=32 in IndexKernelUtils.cu.
            # Use multiple passes plus a partial tail, rather than one row past the cap.
            many_rows = 2 * properties.multi_processor_count * (properties.max_threads_per_multi_processor // 256) * 32 + 1031
        for (m, n, k) in ((4096, 3072, 4096), (4096, 3072, 4100), (4, 4, 16384 * 8192),
                          (4096, 3072, 16), (4096, 3072, 32), (4096, 1024, 8),
                          # Non-power-of-two packing, partial row blocks, and the 32/33-vector boundary.
                          (4096, 1031, 48), (4096, 1031, 160), (4096, 1031, 512), (4096, 1031, 528),
                          # Force row-loop iterations on this GPU without multi-GB outputs.
                          (64, many_rows, 4096), (64, many_rows * 64, 64)):
            if torch.accelerator.is_available():
                torch.accelerator.empty_cache()
            src = make_tensor((m, k), device=device, dtype=dtype)
            alloc0 = torch.empty(src.nelement() * 2, device=device, dtype=dtype)
            discontig = alloc0.view(m, 2 * k)[:, ::2].copy_(src)
            alloc1 = torch.empty(src.nelement() + 1, device=device, dtype=dtype)
            misaligned = alloc1[1:].view(m, k).copy_(src)
            alloc2 = torch.empty(m, k + 4, device=device, dtype=dtype)
            misaligned1 = alloc2[:, :-4].copy_(src)
            num_ind = n
            index_dtypes = (torch.int64, torch.int32) if device.startswith("cuda") and k == 48 else (torch.int64,)
            dims = (0,) if m == 64 and n in (many_rows, many_rows * 64) else (0, 1)
            for dim, index_dtype in itertools.product(dims, index_dtypes):
                max_ind = src.shape[dim]
                ind0 = torch.randint(max_ind, (num_ind,), device=device, dtype=index_dtype)
                ind_discontig0 = torch.empty(num_ind * 2, device=device, dtype=index_dtype)[::2].copy_(ind0)
                shape_ind = [1] * src.ndim
                shape_ind[dim] = ind0.shape[0]
                shape_out = list(src.shape)
                shape_out[dim] = ind0.shape[0]
                ind = ind0.view(shape_ind).expand(shape_out)
                ind_discontig = ind_discontig0.view(shape_ind).expand(shape_out)
                res = torch.gather(src, dim=dim, index=ind)
                ref = src[ind0] if dim == 0 else src[:, ind0]
                self.assertEqual(res, ref, atol=0, rtol=0)
                if device != 'cpu':
                    ref_cpu = src.cpu()[ind0.cpu()] if dim == 0 else src.cpu()[:, ind0.cpu()]
                    self.assertEqual(res.cpu(), ref_cpu, atol=0, rtol=0)
                res = torch.gather(src, dim=dim, index=ind_discontig)
                self.assertEqual(res, ref, atol=0, rtol=0)
                res_ind = src[ind_discontig0] if dim == 0 else src[:, ind_discontig0]
                self.assertEqual(res_ind, ref, atol=0, rtol=0)
                res_ind_neg = src[ind0 - src.shape[dim]] if dim == 0 else src[:, ind0 - src.shape[1]]
                self.assertEqual(res_ind_neg, ref, atol=0, rtol=0)
                res = torch.gather(discontig, dim=dim, index=ind)
                self.assertEqual(res, ref, atol=0, rtol=0)
                res_ind = discontig[ind0] if dim == 0 else discontig[:, ind0]
                self.assertEqual(res_ind, ref, atol=0, rtol=0)
                res = torch.gather(misaligned, dim=dim, index=ind)
                self.assertEqual(res, ref, atol=0, rtol=0)
                res_ind = misaligned[ind0] if dim == 0 else misaligned[:, ind0]
                self.assertEqual(res_ind, ref, atol=0, rtol=0)
                res_ind = misaligned1[ind0] if dim == 0 else misaligned[:, ind0]
                self.assertEqual(res_ind, ref, atol=0, rtol=0)
                res_gather = torch.gather(misaligned1, dim=dim, index=ind)
                self.assertEqual(res_gather, ref, atol=0, rtol=0)
            del src, alloc0, alloc1, alloc2
            del discontig, misaligned, misaligned1
        # test gather along 1st dim that can accidentally trigger fast path
        # because due to index dimension in the gather dim being 1
        # an unexpected squashing in tensorIterator happens
        src = make_tensor((16, 2, 16), device=device, dtype=dtype)
        ind = torch.randint(2, (16, 1), device=device).view(16, 1, 1).expand(16, 1, 16)
        res = torch.gather(src, dim=1, index=ind)
        if device != 'cpu':
            ref_cpu = torch.gather(src.cpu(), dim=1, index=ind.cpu())
            self.assertEqual(res.cpu(), ref_cpu, atol=0, rtol=0)

    @onlyAccelerator
    @dtypes(torch.bool, torch.bfloat16, torch.float32, torch.long, torch.cdouble)
    def test_gather_element_index(self, device, dtype):
        # Gathers that the vectorized row gathers do not take; gfx1250 runs them
        # as batched row or element gathers. Fleet shapes, scaled down: a 1-D
        # index_select (int64 and int32 index), a 3-D gather from strided rows
        # (row stride 259) with the index expanded along the last dim, a gather
        # from an expanded input, and a long tie-heavy gather that strides over
        # the element-gather grid.
        def check(src, dim, idx):
            self.assertEqual(torch.gather(src, dim, idx), torch.gather(src.cpu(), dim, idx.cpu()), atol=0, rtol=0)

        src = make_tensor((3457,), device=device, dtype=dtype)
        idx = torch.randint(3457, (3456,), device=device)
        for index in (idx, idx.int()):
            self.assertEqual(torch.index_select(src, 0, index), torch.index_select(src.cpu(), 0, index.cpu()), atol=0, rtol=0)
        check(src, 0, idx)
        # Index constant along the last dim: gfx1250 copies these by rows (bool,
        # whose rows are only 1-byte aligned here, by elements), with in rows
        # aligned to the element size only (and offset by one element in the
        # second case).
        base = make_tensor((6, 250, 259), device=device, dtype=dtype)
        idx = torch.randint(250, (6, 40, 1), device=device).expand(6, 40, 128)
        check(base[..., :128], 1, idx)
        check(base[..., 1:129], 1, idx)
        check(make_tensor((1, 8684), device=device, dtype=dtype).expand(18, 8684), 1, torch.randint(8684, (18, 8684), device=device))
        check(make_tensor((24, 2400), device=device, dtype=dtype), 1, torch.randint(2400, (24, 1200), device=device))
        n = (1 << 20) + 5
        check(make_tensor((16,), device=device, dtype=dtype), 0, torch.randint(16, (n,), device=device))

    @dtypes(torch.bool)
    def test_gather_bool(self, device, dtype):
        src = torch.tensor(((False, True), (True, True)), device=device, dtype=dtype)
        idx = torch.tensor(((0, 0), (1, 0)), device=device, dtype=torch.long)
        actual = torch.gather(src, 1, idx)
        expected = torch.tensor(((False, False), (True, True)), device=device, dtype=dtype)
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @parametrize("sparse_grad", [False, True])
    @dtypes(torch.float32, torch.float64)
    def test_gather_backward_with_empty_index_tensor(self, device, dtype, sparse_grad):
        dim = -1
        input = torch.rand([10, 5], dtype=dtype, device=device, requires_grad=True)
        index = torch.randint(0, 2, [3, 0], dtype=torch.int64, device=device)
        res = torch.gather(input, dim, index, sparse_grad=sparse_grad)
        res.sum().backward()
        grad = input.grad.to_dense() if sparse_grad else input.grad
        expected_grad = torch.zeros_like(input, requires_grad=False)
        self.assertEqual(grad, expected_grad, atol=0, rtol=0)

    def _test_scatter_base(self, fn, *, device, dtype, is_scalar, reduction,
                           unique_indices=True, include_self=True):
        m, n, o = random.randint(10, 20), random.randint(10, 20), random.randint(10, 20)
        elems_per_row = random.randint(1, 10)
        dim = random.randrange(3)

        idx_size = [m, n, o]
        idx_size[dim] = elems_per_row
        idx = torch.empty(tuple(idx_size), device=device, dtype=torch.long)
        self._fill_indices(idx, dim, ([m, n, o])[dim], elems_per_row, m, n, o, unique_indices)

        if is_scalar:
            src = random.random()
        else:
            src_size = [random.randint(1, 5) + s for s in idx_size]
            src = make_tensor(tuple(src_size), device=device, dtype=dtype)

        base = make_tensor((m, n, o), device=device, dtype=dtype)
        # for signed integers, avoid undefined behavior in expected output
        use_int64_expected = (
            dtype in (torch.int8, torch.int16, torch.int32)
            and reduction in {"add", "sum", "multiply", "prod", "mean"}
        )
        expected = base.to(torch.int64, copy=True) if use_int64_expected else base.clone()

        counts = torch.zeros(base.shape, dtype=torch.long, device=device) + include_self
        for i in range(idx_size[0]):
            for j in range(idx_size[1]):
                for k in range(idx_size[2]):
                    ii = [i, j, k]
                    ii[dim] = idx[i, j, k]
                    if fn is torch.Tensor.scatter_add_:
                        expected[tuple(ii)] += src[i, j, k]
                    else:
                        # method may be 'scatter_', 'scatter', 'scatter_reduce'
                        # or 'scatter_reduce_', the former two might have a reduction argument
                        # while the latter two always do
                        value = src if is_scalar else src[i, j, k]
                        if use_int64_expected:
                            value = int(value) if is_scalar else value.to(torch.int64)

                        if ((not include_self) and counts[tuple(ii)] == 0):
                            expected[tuple(ii)] = value
                        else:
                            if reduction == "add" or reduction == "sum":
                                expected[tuple(ii)] += value
                            elif reduction == "multiply" or reduction == "prod":
                                expected[tuple(ii)] *= value
                            elif reduction == "amax":
                                expected[tuple(ii)] = max(expected[tuple(ii)], value)
                            elif reduction == "amin":
                                expected[tuple(ii)] = min(expected[tuple(ii)], value)
                            elif reduction == "mean":
                                expected[tuple(ii)] += value
                            else:
                                expected[tuple(ii)] = value

                        counts[tuple(ii)] += 1

        if use_int64_expected:
            iinfo = torch.iinfo(dtype)
            expected_out_of_range = torch.any(
                (expected < iinfo.min) | (expected > iinfo.max)
            )
            if bool(expected_out_of_range.item()):
                min_observed = expected.min().item()
                max_observed = expected.max().item()
                self.skipTest(
                    f"Skipping {fn.__name__} reference case with {dtype=} and "
                    f"{reduction=} because it would overflow {dtype}: observed "
                    f"expected range [{min_observed}, {max_observed}], allowed "
                    f"[{iinfo.min}, {iinfo.max}]"
                )
            else:
                # note: this cast is not UB because we checked above
                expected = expected.to(dtype)

        if (reduction == "mean"):
            counts.masked_fill_(counts == 0, 1)
            if (dtype.is_floating_point or dtype.is_complex):
                expected /= counts
            else:
                expected.div_(counts, rounding_mode="floor")

        # note: only call `fn` once we know expected values in `base`
        # are safe from signed overflow (UB). Otherwise, test is skipped above
        if reduction is not None:
            if fn is torch.Tensor.scatter_reduce_:
                actual = fn(base.clone(), dim, idx, src, reduce=reduction, include_self=include_self)
            else:
                actual = fn(base.clone(), dim, idx, src, reduce=reduction)
        else:
            actual = fn(base.clone(), dim, idx, src)

        if dtype == torch.float16 or dtype == torch.bfloat16:
            # Some CUDA kernels (e.g. indexing_backward_kernel_stride_1) that are called during
            # the test use fp32 for internal accumulation for improved accuracy. When using 16 bit
            # precision types can be small differences
            self.assertEqual(actual, expected, atol=0.04, rtol=0.05)
        else:
            # When we are running opportunistic_fastatomics, we will expect some floating point rounding
            # errors as the order of operation is not guaranteed.
            if TEST_WITH_ROCM and gfx_arch_supports_opportunistic_fastatomics() \
                    and not torch.are_deterministic_algorithms_enabled():
                self.assertEqual(actual, expected, atol=1e-9, rtol=1e-6)
            else:
                self.assertEqual(actual, expected, atol=0, rtol=0)

        # Tests empty index
        dst = make_tensor((2, 2), device=device, dtype=dtype)
        idx = torch.tensor((), device=device, dtype=torch.long)
        src = make_tensor((2, 2), device=device, dtype=dtype)
        if reduction is not None:
            actual = fn(dst, 0, idx, src, reduce=reduction)
        else:
            actual = fn(dst, 0, idx, src)
        self.assertEqual(actual, dst, atol=0, rtol=0)

    @dtypes(torch.float16, torch.float32, torch.complex64)
    def test_scatter_(self, device, dtype):
        for deterministic in [False, True]:
            with DeterministicGuard(deterministic):
                self._test_scatter_base(torch.Tensor.scatter_, device=device, dtype=dtype,
                                        is_scalar=False, reduction=None)

    @dtypes(torch.float32, torch.bfloat16, torch.int8)
    @parametrize("index_dtype", [torch.int32, torch.int64])
    @parametrize("rows,row_bytes", [(64, 240), (64, 256), (64, 272), (16384, 256), (8, 65536)])
    def test_scatter_copy_slices(self, device, dtype, index_dtype, rows, row_bytes):
        width = row_bytes // dtype.itemsize
        src = make_tensor((rows, 2, width // 2), device=device, dtype=dtype)
        dst = torch.zeros((2 * rows, 2, width // 2), device=device, dtype=dtype)
        index = torch.randperm(2 * rows, device=device, dtype=index_dtype)[:rows]
        expected = dst.cpu().index_copy_(0, index.cpu().long(), src.cpu())
        dst.scatter_(0, index[:, None, None].expand_as(src), src)
        self.assertEqual(dst.cpu(), expected, atol=0, rtol=0)

    @parametrize("op", ["scatter", "index_copy"])
    def test_copy_misaligned_out(self, device, op):
        dst = torch.zeros((64, 128), device=device)
        src = torch.ones((32, 128), device=device)
        index = torch.arange(32, device=device)
        expected = dst.cpu().index_copy_(0, index.cpu(), src.cpu())
        out = torch.empty(dst.numel() + 1, device=device)[1:].view_as(dst)
        if op == "scatter":
            index = index[:, None].expand_as(src)
        result = getattr(torch, op)(dst, 0, index, src, out=out)
        self.assertIs(result, out)
        self.assertEqual(result.cpu(), expected, atol=0, rtol=0)

    @onlyAccelerator
    @serialTest()
    @largeTensorTest("5GB")
    def test_scatter_copy_large_slice(self, device):
        # The last valid vector fits int32, but the final loop increment does not.
        width = 2**29
        src = torch.ones((1, width), device=device).expand(2, width)
        dst = torch.zeros((1, width), device=device)
        index = torch.zeros((2, 1), device=device, dtype=torch.int64).expand_as(src)
        dst.scatter_(0, index, src)
        self.assertEqual(dst[0, [0, width // 2, width - 1]], torch.ones(3, device=device))

    @dtypes(torch.float16, torch.float32, torch.complex64)
    def test_scatter__scalar(self, device, dtype):
        self._test_scatter_base(torch.Tensor.scatter_, device=device, dtype=dtype,
                                is_scalar=True, reduction=None)

    # FIXME: RuntimeError: "cuda_scatter_gather_base_kernel_reduce_multiply" not implemented for 'ComplexFloat'
    @toleranceOverride({torch.float16: tol(atol=1e-2, rtol=0)})
    @dtypesIfCUDA(torch.float16, torch.float32)
    @dtypesIfXPU(torch.float16, torch.float32)
    @dtypes(torch.float16, torch.float32, torch.complex64)
    def test_scatter__reductions(self, device, dtype):
        for reduction in ("add", "multiply"):
            self._test_scatter_base(torch.Tensor.scatter_, device=device, dtype=dtype,
                                    is_scalar=False, reduction=reduction)
            self._test_scatter_base(torch.Tensor.scatter_, device=device, dtype=dtype,
                                    is_scalar=True, reduction=reduction)

    @dtypes(torch.float16, torch.float32, torch.complex64)
    def test_scatter_add_(self, device, dtype):
        for deterministic in [False, True]:
            with DeterministicGuard(deterministic):
                self._test_scatter_base(torch.Tensor.scatter_add_, device=device, dtype=dtype,
                                        is_scalar=False, reduction=None)

    @dtypes(torch.float32)
    def test_scatter_add_mult_index_base(self, device, dtype):
        for deterministic in [False, True]:
            with DeterministicGuard(deterministic):
                m, n = 30, 40
                idx = torch.zeros(m, n, device=device, dtype=torch.long)
                src = torch.ones(m, n, device=device, dtype=dtype)
                res0 = torch.zeros(m, n, device=device, dtype=dtype).scatter_add_(0, idx, src)
                res1 = torch.zeros(m, n, device=device, dtype=dtype).scatter_add_(1, idx, src)

                self.assertEqual(res0[0, :], m * torch.ones(n, device=device, dtype=dtype), atol=0, rtol=0)
                self.assertEqual(res1[:, 0], n * torch.ones(m, device=device, dtype=dtype), atol=0, rtol=0)

    @serialTest()
    @onlyAccelerator
    @dtypes(torch.float32, torch.half, torch.bfloat16)
    def test_scatter_add_large(self, device, dtype):
        # test larger shapes that exercise the vectorized/TMA scatter_add path
        # and verify large launch configs don't produce invalid kernel launches
        if dtype in (torch.float32, torch.float64):
            atol, rtol = 1e-5, 1e-3
        elif dtype == torch.half:
            atol, rtol = 2e-2, 2e-2
        else:
            atol, rtol = 0.2, 0.5
        # The large shape tests grid.y clipping at maxGridSize[1]=65535.
        # Use it only for small dtypes to avoid OOM on CI (22GB GPUs).
        # The short-row shapes cover 16/32/64/128-byte rows that must skip
        # the vectorized/TMA fast paths.
        shapes = [(4096, 3072, 4096), (4096, 3072, 4100),
                  (4096, 3072, 4), (4096, 3072, 8),
                  (4096, 3072, 16), (4096, 3072, 32)]
        if dtype.itemsize <= 2:
            shapes.append((4, 4, 16384 * 8192))
        else:
            shapes.append((4, 4, 16384 * 256))
        for (m, n, k) in shapes:
            if torch.accelerator.is_available():
                torch.accelerator.empty_cache()
            self_tensor = torch.zeros(m, k, device=device, dtype=dtype)
            src = make_tensor((n, k), device=device, dtype=dtype)
            # contiguous + aligned (should hit fast path on dim=0)
            idx_1d = torch.randint(m, (n,), device=device)
            idx_2d = idx_1d.unsqueeze(1).expand(n, k)
            res = self_tensor.clone().scatter_add_(0, idx_2d, src)
            ref_cpu = torch.zeros(m, k, dtype=dtype).scatter_add_(0, idx_2d.cpu(), src.cpu())
            self.assertEqual(res.cpu(), ref_cpu, atol=atol, rtol=rtol)

            # discontiguous src (should fall back to element-wise)
            alloc = torch.empty(n, 2 * k, device=device, dtype=dtype)
            src_discontig = alloc[:, ::2].copy_(src)
            res = self_tensor.clone().scatter_add_(0, idx_2d, src_discontig)
            self.assertEqual(res.cpu(), ref_cpu, atol=atol, rtol=rtol)

            # misaligned self (should fall back)
            alloc_self = torch.empty(m * k + 1, device=device, dtype=dtype)
            self_misaligned = alloc_self[1:].view(m, k)
            self_misaligned.zero_()
            res = self_misaligned.scatter_add_(0, idx_2d, src)
            self.assertEqual(res.cpu(), ref_cpu, atol=atol, rtol=rtol)

            # dim=1 (fast path is dim=0 only)
            self_t1 = torch.zeros(k, m, device=device, dtype=dtype)
            src_t1 = make_tensor((k, n), device=device, dtype=dtype)
            idx_1d_d1 = torch.randint(m, (n,), device=device)
            idx_2d_d1 = idx_1d_d1.unsqueeze(0).expand(k, n)
            res_d1 = self_t1.clone().scatter_add_(1, idx_2d_d1, src_t1)
            ref_d1 = torch.zeros(k, m, dtype=dtype).scatter_add_(1, idx_2d_d1.cpu(), src_t1.cpu())
            self.assertEqual(res_d1.cpu(), ref_d1, atol=atol, rtol=rtol)

            # sliced tensors: contiguous within slice, aligned, but stride != D
            # this passes eligibility checks and must use the actual stride
            K = 256
            self_full = torch.zeros(m, K, device=device, dtype=dtype)
            src_full = make_tensor((n, K), device=device, dtype=dtype)
            self_sliced = self_full[:, 64:192]  # shape [m, 128], stride [256, 1]
            src_sliced = src_full[:, 64:192]
            idx_1d_s = torch.randint(m, (n,), device=device)
            idx_2d_s = idx_1d_s.unsqueeze(1).expand(n, 128)
            res = self_sliced.clone().scatter_add_(0, idx_2d_s, src_sliced)
            ref_cpu = self_sliced.cpu().clone().scatter_add_(0, idx_2d_s.cpu(), src_sliced.cpu())
            self.assertEqual(res.cpu(), ref_cpu, atol=atol, rtol=rtol)

            del self_tensor, src, alloc, alloc_self, self_misaligned
            del self_t1, src_t1, self_full, src_full

    # FIXME: discrepancy between bool ReduceAdd on CUDA and CPU (a + b on CPU and buggy a && b on CUDA)
    @dtypes(*get_all_dtypes(include_half=True, include_bfloat16=True, include_bool=False))
    def test_scatter_reduce_sum(self, device, dtype):
        for include_self in (True, False):
            for deterministic in [False, True]:
                with DeterministicGuard(deterministic):
                    self._test_scatter_base(torch.Tensor.scatter_reduce_, device=device, dtype=dtype,
                                            is_scalar=False, reduction='sum', unique_indices=False,
                                            include_self=include_self)

    @dtypes(*get_all_dtypes(include_half=True, include_bfloat16=True))
    @dtypesIfCUDA(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False, include_bool=False))
    @dtypesIfXPU(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False, include_bool=False))
    def test_scatter_reduce_prod(self, device, dtype):
        for include_self in (True, False):
            self._test_scatter_base(torch.Tensor.scatter_reduce_, device=device, dtype=dtype,
                                    is_scalar=False, reduction='prod', unique_indices=False,
                                    include_self=include_self)

    @dtypes(*get_all_dtypes(include_half=True, include_bfloat16=True, include_bool=False))
    @dtypesIfCUDA(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False, include_bool=False))
    @dtypesIfXPU(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False, include_bool=False))
    def test_scatter_reduce_mean(self, device, dtype):
        for include_self in (True, False):
            for deterministic in [False, True]:
                with DeterministicGuard(deterministic):
                    self._test_scatter_base(torch.Tensor.scatter_reduce_, device=device, dtype=dtype,
                                            is_scalar=False, reduction='mean', unique_indices=False,
                                            include_self=include_self)

    @dtypes(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False))
    @dtypesIfCUDA(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False, include_bool=False))
    @dtypesIfXPU(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False, include_bool=False))
    def test_scatter_reduce_amax(self, device, dtype):
        for include_self in (True, False):
            self._test_scatter_base(torch.Tensor.scatter_reduce_, device=device, dtype=dtype,
                                    is_scalar=False, reduction='amax', unique_indices=False,
                                    include_self=include_self)
            # simple test for nan/inf propagation
            if (dtype.is_floating_point):
                input = torch.zeros(3, device=device, dtype=dtype)
                src = torch.tensor([1, float('nan'), -float('inf'), -float('inf'), 2, float('inf')], device=device, dtype=dtype)
                idx = torch.tensor([0, 0, 1, 1, 2, 2], device=device)
                input.scatter_reduce_(0, idx, src, 'amax', include_self=include_self)
                expected_result = torch.tensor([float('nan'), -float('inf'), float('inf')], device=device, dtype=dtype)
                if (include_self):
                    expected_result[1] = 0
                self.assertEqual(input, expected_result)

    @onlyAccelerator
    @skipCUDAIf(
        torch.version.hip is None and not SM80OrLater,
        "requires CUDA sm80+; ROCm runs the generic kernel",
    )
    @dtypes(torch.float16, torch.bfloat16)
    def test_scatter_reduce_minmax_fastpath_edge_cases(self, device, dtype):
        def run(op, reduce, base, index, src, include_self):
            out = torch.empty_strided(
                base.size(), base.stride(), device=base.device, dtype=base.dtype
            )
            out.copy_(base)
            if op == "scatter":
                expanded = index.view(index.shape[0], *([1] * (src.dim() - 1))).expand_as(src)
                return out.scatter_reduce_(0, expanded, src, reduce=reduce, include_self=include_self)
            return out.index_reduce_(0, index, src, reduce=reduce, include_self=include_self)

        def make_noncontiguous(tensor):
            storage = torch.empty(
                *tensor.shape[:-1], tensor.shape[-1] * 2,
                device=tensor.device,
                dtype=tensor.dtype,
            )
            view = storage[..., ::2]
            view.copy_(tensor)
            return view

        def assert_fast_matches_fallback(op, reduce, base, index, src, include_self):
            fallback_base = make_noncontiguous(base)
            fallback_src = make_noncontiguous(src)
            fallback_index_storage = torch.empty(
                index.numel() * 2, device=index.device, dtype=index.dtype
            )
            fallback_index = fallback_index_storage[::2]
            fallback_index.copy_(index)

            expected = run(
                op, reduce, fallback_base, fallback_index, fallback_src, include_self
            )
            actual = run(op, reduce, base, index, src, include_self)
            self.assertEqual(
                actual.view(torch.int16).cpu(),
                expected.contiguous().view(torch.int16).cpu(),
            )

        torch.manual_seed(0)
        m, n = 7, 9
        for reduce in ("amin", "amax"):
            for include_self in (True, False):
                base = torch.randn(m, 8, device=device, dtype=dtype)
                src = torch.randn(n, 8, device=device, dtype=dtype)
                index = torch.tensor([0, 0, 1, 2, 2, 2, 4, 5, 5], device=device, dtype=torch.int64)
                for index_dtype in (torch.int32, torch.int64):
                    idx = index.to(index_dtype)
                    for op in ("scatter", "index"):
                        assert_fast_matches_fallback(op, reduce, base, idx, src, include_self)

                # D=3 cannot use v2/v4/v8 and must fall back.
                base3, src3 = base[:, :3].contiguous(), src[:, :3].contiguous()
                assert_fast_matches_fallback("scatter", reduce, base3, index, src3, include_self)
                assert_fast_matches_fallback("index", reduce, base3, index, src3, include_self)

                # Empty index is a no-op for both APIs, including include_self=False.
                empty_index = torch.empty(0, device=device, dtype=torch.int64)
                empty_src = torch.empty(0, 8, device=device, dtype=dtype)
                for op in ("scatter", "index"):
                    self.assertEqual(
                        run(op, reduce, base, empty_index, empty_src, include_self), base
                    )

        # Cover NaN propagation and signed-zero semantics explicitly.
        special_base = torch.zeros(2, 8, device=device, dtype=dtype)
        special_src = torch.tensor([[float("nan"), -float("inf"), float("inf"), -0.0, 0.0, 1.0, -1.0, float("nan")]], device=device, dtype=dtype)
        special_index = torch.zeros(1, device=device, dtype=torch.int64)
        for reduce in ("amin", "amax"):
            for include_self in (True, False):
                for op in ("scatter", "index"):
                    actual = run(
                        op,
                        reduce,
                        special_base,
                        special_index,
                        special_src,
                        include_self,
                    )
                    self.assertTrue(torch.isnan(actual[0, 0]))
                    self.assertTrue(torch.isnan(actual[0, 7]))
                    expected_negative_infinity = (
                        -float("inf") if not include_self or reduce == "amin" else 0
                    )
                    expected_positive_infinity = (
                        float("inf") if not include_self or reduce == "amax" else 0
                    )
                    self.assertEqual(actual[0, 1], expected_negative_infinity)
                    self.assertEqual(actual[0, 2], expected_positive_infinity)
                    fallback_base = make_noncontiguous(special_base)
                    fallback_src = make_noncontiguous(special_src)
                    fallback_index_storage = torch.empty(
                        special_index.numel() * 2,
                        device=device,
                        dtype=special_index.dtype,
                    )
                    fallback_index = fallback_index_storage[::2]
                    fallback_index.copy_(special_index)
                    expected = run(
                        op, reduce, fallback_base, fallback_index, fallback_src, include_self
                    )
                    self.assertEqual(
                        actual[0, 3:5].view(torch.int16).cpu(),
                        expected.contiguous()[0, 3:5].view(torch.int16).cpu(),
                    )
                    self.assertEqual(actual[0, 3], 0)
                    self.assertEqual(actual[0, 4], 0)


    @dtypes(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False))
    @dtypesIfCUDA(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False, include_bool=False))
    @dtypesIfXPU(*get_all_dtypes(include_half=True, include_bfloat16=True, include_complex=False, include_bool=False))
    def test_scatter_reduce_amin(self, device, dtype):
        for include_self in (True, False):
            self._test_scatter_base(torch.Tensor.scatter_reduce_, device=device, dtype=dtype,
                                    is_scalar=False, reduction='amin', unique_indices=False,
                                    include_self=include_self)
            # simple test for nan/inf propagation
            if (dtype.is_floating_point):
                input = torch.zeros(3, device=device, dtype=dtype)
                src = torch.tensor([1, float('nan'), -2, -float('inf'), float('inf'), float('inf')], device=device, dtype=dtype)
                idx = torch.tensor([0, 0, 1, 1, 2, 2], device=device)
                input.scatter_reduce_(0, idx, src, 'amin', include_self=include_self)
                expected_result = torch.tensor([float('nan'), -float('inf'), float('inf')], device=device, dtype=dtype)
                if (include_self):
                    expected_result[2] = 0
                self.assertEqual(input, expected_result)

    @onlyAccelerator
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "op",
        [
            "scatter_add",
            "scatter_reduce_sum",
            "scatter_reduce_mean",
            "scatter_scalar_add",
            "index_add",
            "index_add_many",
            "index_reduce_mean",
            "put_accumulate",
        ],
    )
    def test_atomic_add_preserves_neighbours(self, device, dtype, op):
        # Half-precision atomic adds may be packed with the other half of the
        # 4-byte word holding the target, inside or outside self. The packed
        # lane must leave that slot unchanged; -0.0 would flip under +0.0.
        # See https://github.com/pytorch/pytorch/issues/202905
        def view_5x5(b):
            return b[:25].view(5, 5)

        cases = [
            (view_5x5, 1, 4),
            (view_5x5, 0, 4),
            (lambda b: view_5x5(b).t(), 1, 4),
            (lambda b: b[1:26].view(5, 5), 1, 0),
            (lambda b: b[:30].view(5, 6)[:, :5], 1, 4),
            (lambda b: b[:10:2], 0, 1),
            (lambda b: b[1:11:2], 0, 1),
        ]

        # Each case leaves the targeted slice at 1 and all other bits unchanged.
        def apply(x, dim, i, idx, src):
            if op == "scatter_add":
                x.scatter_add_(dim, idx, src)
            elif op == "scatter_reduce_sum":
                x.scatter_reduce_(dim, idx, src, "sum")
            elif op == "scatter_reduce_mean":
                # With include_self, the mean of -0.0 and 2 is 1.
                x.scatter_reduce_(dim, idx, src * 2, "mean")
            elif op == "scatter_scalar_add":
                x.scatter_(dim, idx, 1.0, reduce="add")
            elif op == "index_add":
                x.index_add_(dim, idx.flatten()[:1], src)
            elif op == "index_add_many":
                # More than 16 indices selects the large-index kernel, and
                # alpha != 1 avoids delegating to scatter_add_.
                n = 32
                many = idx.flatten()[:1].repeat(n)
                x.index_add_(dim, many, torch.cat([src] * n, dim) / 16, alpha=0.5)
            elif op == "index_reduce_mean":
                # With include_self, the mean of -0.0 and 2 is 1.
                x.index_reduce_(dim, idx.flatten()[:1], src * 2, "mean")
            elif op == "put_accumulate":
                flat_idx = torch.arange(x.numel(), device=device).view(x.shape)
                x.put_(flat_idx.select(dim, i), src, accumulate=True)
            else:
                raise AssertionError(f"unknown op {op}")

        for make_self, dim, i in cases:
            base = torch.full((32,), -0.0, device=device, dtype=dtype)
            x = make_self(base)
            shape = list(x.shape)
            shape[dim] = 1
            idx = torch.full(shape, i, device=device)
            src = torch.ones(shape, device=device, dtype=dtype)
            apply(x, dim, i, idx, src)

            expected = torch.full((32,), -0.0, device=device, dtype=dtype)
            make_self(expected).select(dim, i).fill_(1)
            self.assertEqual(
                base.view(torch.int16),
                expected.view(torch.int16),
                msg=f"dim={dim}, index={i}, self strides {x.stride()}, offset {x.storage_offset()}",
            )

    @dtypes(torch.float32)
    def test_scatter_add_broadcasted_index_deterministic(self, device, dtype):
        for d in (0, 1):
            inp = torch.randn(3, 4, 5, device=device, dtype=dtype)
            idx_1d = torch.randint(3, (10,), device=device)
            src_shape = list(inp.shape)
            src_shape[d] = 10
            src = torch.randn(src_shape, device=device, dtype=dtype)
            idx_view_shape = [1] * inp.ndim
            idx_view_shape[d] = 10
            idx = idx_1d.view(idx_view_shape).expand(src_shape)
            ref = inp.clone().scatter_add_(d, idx, src)
            with DeterministicGuard(True):
                res = inp.clone().scatter_add_(d, idx, src)
            self.assertEqual(res, ref)


def _row_sized_gather_rows(device, row_bytes):
    # A row count above both gfx1250 row-sized gather launch thresholds: 4 rows
    # and 6144 16-byte vectors per multiprocessor.
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    return max(4 * cus, 6144 * 16 * cus // row_bytes) + 7


class TestScatterGatherCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    @dtypes(torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.complex64)
    def test_scatter_deterministic_slice_parallel_cuda_bitwise_duplicates(self, device, dtype):
        # On CUDA's slice-parallel path, duplicates of an index add in opmath
        # (fp32 for Half/BFloat16) and round once in CPU's order: bitwise equal to CPU.
        # K = 17 Half/BFloat16 adds fall back to index_put_. It sums in fp32 too, but in another
        # order: it matches CPU here only because every partial sum of 1.0 + n * 0.003 is exact.
        with DeterministicGuard(True):
            for k in (16, 17):
                out_dup = torch.ones(4, 16, device=device, dtype=dtype)
                idx_dup = torch.randint(0, 2, (4, k), device=device)
                src_dup = torch.full((4, k), 0.003, device=device, dtype=dtype)
                expected_dup = out_dup.cpu().scatter_add(-1, idx_dup.cpu(), src_dup.cpu())
                actual_dup = out_dup.scatter_add(-1, idx_dup, src_dup).cpu()
                self.assertEqual(actual_dup, expected_dup, rtol=0, atol=0)

    @toleranceOverride({
        torch.float64: tol(atol=1e-12, rtol=1e-12),
        torch.float32: tol(atol=1e-5, rtol=1e-5),
        torch.complex64: tol(atol=1e-5, rtol=1e-5),
        torch.float16: tol(atol=2e-2, rtol=2e-2),
        torch.bfloat16: tol(atol=2e-2, rtol=2e-2),
    })
    @dtypes(torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.complex64)
    def test_scatter_and_scatter_add_deterministic_slice_parallel(self, device, dtype):
        # Deterministic scatter_add, scatter_.src and scatter_reduce(sum, mean):
        # 2D last dim, 2D dim=0, in-place transposed 3D with a broadcast index,
        # duplicate indices, and B=1/B=32 batch invariance.
        with DeterministicGuard(True):
            # 2D last-dim (dim=-1) with duplicate indices + B=1/B=32 batch invariance
            out = make_tensor((512, 128), device=device, dtype=dtype, low=-2, high=2)
            idx = torch.randint(0, 128, (512, 8), device=device)
            src = make_tensor((512, 8), device=device, dtype=dtype, low=-2, high=2)

            y_add1 = out.scatter_add(-1, idx, src)
            y_add2 = out.scatter_add(-1, idx, src)
            self.assertEqual(y_add1, y_add2, atol=0, rtol=0)
            self.assertEqual(y_add1.cpu(), out.cpu().scatter_add(-1, idx.cpu(), src.cpu()))
            self.assertEqual(y_add1[:1], out[:1].scatter_add(-1, idx[:1], src[:1]), atol=0, rtol=0)
            self.assertEqual(y_add1[:32], out[:32].scatter_add(-1, idx[:32], src[:32]), atol=0, rtol=0)

            y_src1 = out.scatter(-1, idx, src)
            y_src2 = out.scatter(-1, idx, src)
            self.assertEqual(y_src1, y_src2, atol=0, rtol=0)
            self.assertEqual(y_src1.cpu(), out.cpu().scatter(-1, idx.cpu(), src.cpu()), atol=0, rtol=0)
            self.assertEqual(y_src1[:1], out[:1].scatter(-1, idx[:1], src[:1]), atol=0, rtol=0)

            # scatter_reduce sums on the same path; mean then divides by the count.
            if not dtype.is_complex:
                for reduce, include_self in itertools.product(("sum", "mean"), (True, False)):
                    self.assertEqual(
                        out.scatter_reduce(-1, idx, src, reduce, include_self=include_self).cpu(),
                        out.cpu().scatter_reduce(-1, idx.cpu(), src.cpu(), reduce, include_self=include_self),
                    )

            # Out-of-place scatter_add with src == self (mut_out is a fresh copy)
            idx_same = torch.randint(0, 128, (512, 16), device=device)
            self.assertEqual(
                out.scatter_add(-1, idx_same, out).cpu(),
                out.cpu().scatter_add(-1, idx_same.cpu(), out.cpu()),
            )

            # 2D dim=0 with src larger than index
            out0 = make_tensor((32, 256), device=device, dtype=dtype, low=-2, high=2)
            idx0 = torch.randint(0, 32, (16, 256), device=device)
            src0 = make_tensor((20, 300), device=device, dtype=dtype, low=-2, high=2)
            self.assertEqual(
                out0.scatter_add(0, idx0, src0).cpu(),
                out0.cpu().scatter_add(0, idx0.cpu(), src0.cpu()),
            )

            # In-place 3D dim=1 on transposed non-contiguous out + 0-stride broadcast index
            out3_add = make_tensor((16, 32, 64), device=device, dtype=dtype, low=-2, high=2).transpose(0, 2)
            out3_add_ref = out3_add.cpu().clone()
            idx3 = torch.randint(0, 32, (64, 8, 1), device=device).expand(64, 8, 16)
            src3 = make_tensor((64, 8, 16), device=device, dtype=dtype, low=-2, high=2)
            out3_add.scatter_add_(1, idx3, src3)
            out3_add_ref.scatter_add_(1, idx3.cpu(), src3.cpu())
            self.assertEqual(out3_add.cpu(), out3_add_ref)

            out3_src = make_tensor((16, 32, 64), device=device, dtype=dtype, low=-2, high=2).transpose(0, 2)
            out3_src_ref = out3_src.cpu().clone()
            out3_src.scatter_(1, idx3, src3)
            out3_src_ref.scatter_(1, idx3.cpu(), src3.cpu())
            self.assertEqual(out3_src.cpu(), out3_src_ref, atol=0, rtol=0)

    @dtypes(torch.bool, torch.int16, torch.int64, torch.complex128)
    def test_scatter_deterministic_slice_parallel_copy(self, device, dtype):
        with DeterministicGuard(True):
            out = torch.zeros(16, 32, device=device, dtype=dtype)
            idx = torch.randint(0, 32, (16, 4), device=device)
            src = make_tensor((16, 4), device=device, dtype=dtype)
            self.assertEqual(
                out.scatter(-1, idx, src).cpu(),
                out.cpu().scatter(-1, idx.cpu(), src.cpu()),
                atol=0,
                rtol=0,
            )

    @toleranceOverride({torch.float32: tol(atol=1e-4, rtol=1e-4)})
    @dtypes(torch.float32)
    def test_scatter_and_scatter_add_deterministic_fallbacks(self, device, dtype):
        # Fallbacks: int32 index, K above the cap, 1D tensors, TooHard alias.
        # On the slice kernel: [K, B, D] dim=0 batch invariance at the fp32 add cap (K=128).
        with DeterministicGuard(True):
            out = make_tensor((512, 128), device=device, dtype=dtype, low=-2, high=2)
            idx = torch.randint(0, 128, (512, 8), device=device)
            src = make_tensor((512, 8), device=device, dtype=dtype, low=-2, high=2)
            self.assertEqual(
                out.scatter_add(-1, idx.int(), src).cpu(),
                out.cpu().scatter_add(-1, idx.cpu(), src.cpu()),
            )

            out_bigk = make_tensor((8, 32), device=device, dtype=dtype, low=-2, high=2)
            idx_bigk = torch.randint(0, 32, (8, 300), device=device)
            src_bigk = make_tensor((8, 300), device=device, dtype=dtype, low=-2, high=2)
            self.assertEqual(
                out_bigk.scatter_add(-1, idx_bigk, src_bigk).cpu(),
                out_bigk.cpu().scatter_add(-1, idx_bigk.cpu(), src_bigk.cpu()),
            )

            out_1d = make_tensor((32,), device=device, dtype=dtype, low=-2, high=2)
            idx_1d = torch.randint(0, 32, (8,), device=device)
            src_1d = make_tensor((8,), device=device, dtype=dtype, low=-2, high=2)
            self.assertEqual(
                out_1d.scatter_add(0, idx_1d, src_1d).cpu(),
                out_1d.cpu().scatter_add(0, idx_1d.cpu(), src_1d.cpu()),
            )

            # TooHard aliasing: a non-dense src aliases a dense out. Reads rows 0-3 and writes
            # rows 4-7, so the result is well defined. The dispatch test checks the fallback.
            buf = make_tensor((2, 8, 16), device=device, dtype=dtype, low=-2, high=2)
            idx_alias = torch.randint(4, 8, (2, 4, 8), device=device)
            expected = buf.cpu().scatter_add(1, idx_alias.cpu(), buf[:, :4, ::2].cpu())
            buf.scatter_add_(1, idx_alias, buf[:, :4, ::2])
            self.assertEqual(buf.cpu(), expected)

            # Sequence-first [K, B, D] at K = 128 (N-D slice kernel): bitwise batch invariance
            # between B = 64 (2048 slices) and B = 256 (8192 slices).
            out_seq = make_tensor((32, 256, 32), device=device, dtype=dtype, low=-2, high=2)
            idx_seq = torch.randint(0, 32, (128, 256, 32), device=device)
            src_seq = make_tensor((128, 256, 32), device=device, dtype=dtype, low=-2, high=2)
            full_seq = out_seq.scatter_add(0, idx_seq, src_seq)
            small_seq = out_seq[:, :64, :].scatter_add(0, idx_seq[:, :64, :], src_seq[:, :64, :])
            self.assertEqual(full_seq[:, :64, :], small_seq, atol=0, rtol=0)

    def test_scatter_deterministic_slice_parallel_cuda_dispatch(self, device):
        if not torch.profiler.kineto_available():
            self.skipTest("Kineto is required to check CUDA kernel dispatch")

        def run_and_capture(fn):
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                fn()
                torch.cuda.synchronize()
            return [event.name for event in prof.events()]

        with DeterministicGuard(True):
            out = make_tensor((512, 128), device=device, dtype=torch.float32)
            idx_add = torch.randint(0, 128, (512, 8), device=device)
            src_add = make_tensor((512, 8), device=device, dtype=torch.float32)
            names = run_and_capture(lambda: out.scatter_add(-1, idx_add, src_add))
            self.assertTrue(any("scatter_deterministic_2d_lastdim_kernel" in n for n in names))

            # Copies stay on the slice kernel up to K = 256.
            idx_copy = torch.randint(0, 128, (512, 256), device=device)
            src_copy = make_tensor((512, 256), device=device, dtype=torch.float32)
            names = run_and_capture(lambda: out.scatter(-1, idx_copy, src_copy))
            self.assertTrue(any("scatter_deterministic_2d_lastdim_kernel" in n for n in names))

            # fp32 adds stay on the N-D slice kernel up to K = 128.
            out0 = make_tensor((32, 4096), device=device, dtype=torch.float32)
            idx128 = torch.randint(0, 32, (128, 4096), device=device)
            src128 = make_tensor((128, 4096), device=device, dtype=torch.float32)
            names = run_and_capture(lambda: out0.scatter_add(0, idx128, src128))
            self.assertTrue(any("scatter_deterministic_slice_nd_kernel" in n for n in names))

            idx129 = torch.randint(0, 32, (129, 4096), device=device)
            src129 = make_tensor((129, 4096), device=device, dtype=torch.float32)
            names = run_and_capture(lambda: out0.scatter_add(0, idx129, src129))
            self.assertFalse(any("scatter_deterministic_slice_nd_kernel" in n for n in names))

            # bf16 adds cap at K = 16.
            out_bf16 = make_tensor((64, 32), device=device, dtype=torch.bfloat16)
            idx16 = torch.randint(0, 32, (64, 16), device=device)
            src16 = make_tensor((64, 16), device=device, dtype=torch.bfloat16)
            names = run_and_capture(lambda: out_bf16.scatter_add(-1, idx16, src16))
            self.assertTrue(any("scatter_deterministic_2d_lastdim_kernel" in n for n in names))

            idx17 = torch.randint(0, 32, (64, 17), device=device)
            src17 = make_tensor((64, 17), device=device, dtype=torch.bfloat16)
            names = run_and_capture(lambda: out_bf16.scatter_add(-1, idx17, src17))
            self.assertFalse(any("scatter_deterministic_2d_lastdim_kernel" in n for n in names))

            # A src that may alias out falls back; a copy of the same src does not.
            buf = make_tensor((2, 8, 16), device=device, dtype=torch.float32)
            idx_alias = torch.randint(4, 8, (2, 4, 8), device=device)
            names = run_and_capture(lambda: buf.scatter_add_(1, idx_alias, buf[:, :4, ::2]))
            self.assertFalse(any("scatter_deterministic" in n for n in names))
            src_copied = buf[:, :4, ::2].clone()
            names = run_and_capture(lambda: buf.scatter_add_(1, idx_alias, src_copied))
            self.assertTrue(any("scatter_deterministic_slice_nd_kernel" in n for n in names))

    @dtypes(torch.bfloat16, torch.float32)
    @parametrize("row_elems", [1536, 3072, 8192, 16400])
    def test_gather_many_wide_rows(self, device, dtype, row_elems):
        # Enough rows that gfx1250 launches one block per row with fewer threads.
        rows = _row_sized_gather_rows(device, row_elems * dtype.itemsize)
        src = make_tensor((512, row_elems), device=device, dtype=dtype)
        idx = torch.randint(512, (rows,), device=device)
        ref = src.cpu()[idx.cpu()]
        self.assertEqual(torch.gather(src, 0, idx[:, None].expand(rows, row_elems)), ref, atol=0, rtol=0)
        self.assertEqual(src[idx], ref, atol=0, rtol=0)
        # Two slices per index, as in a beam-search cache reorder.
        src3 = src.view(256, 2, row_elems)
        idx3 = torch.randint(256, (rows, 1, 1), device=device)
        ref3 = torch.gather(src3.cpu(), 0, idx3.cpu().expand(rows, 2, row_elems))
        self.assertEqual(torch.gather(src3, 0, idx3.expand(rows, 2, row_elems)), ref3, atol=0, rtol=0)

    @dtypes(torch.bfloat16, torch.float32)
    @parametrize("row_elems", [128, 1536, 8192])
    @parametrize("index_step", [2, 3])
    def test_gather_strided_index(self, device, dtype, row_elems, index_step):
        # The index steps by `index_step` elements along the gathered dim, as in
        # gather(src, 0, idx[::step, None].expand(-1, D)). On gfx1250 the wide
        # rows at the larger row count take the strided-index vectorized gather;
        # 128-element rows and 64 rows take the batched row gather.
        many_rows = _row_sized_gather_rows(device, row_elems * dtype.itemsize)
        for rows in (64, many_rows):
            src = make_tensor((1024, row_elems), device=device, dtype=dtype)
            idx_full = torch.randint(1024, (rows * index_step,), device=device)
            ref = torch.gather(src.cpu(), 0, idx_full.cpu()[::index_step, None].expand(rows, row_elems))
            idx = idx_full[::index_step, None].expand(rows, row_elems)
            self.assertEqual(torch.gather(src, 0, idx), ref, atol=0, rtol=0)

    @dtypes(torch.bool, torch.bfloat16, torch.float32)
    def test_gather_copies_bits(self, device, dtype):
        # Every gather path copies elements bit for bit: NaN payloads, signed
        # zeros and bool bytes other than 0 and 1 come through unchanged. The CPU
        # reference gathers the same bits as integers (CPU gathers of bool and
        # bfloat16 normalize them).
        int_dtype = {torch.bool: torch.uint8, torch.bfloat16: torch.int16, torch.float32: torch.int32}[dtype]
        info = torch.iinfo(int_dtype)

        def make(*shape):
            return torch.randint(info.min, info.max, shape, dtype=int_dtype, device=device).view(dtype)

        def check(src, dim, idx, shape=None):
            # idx is expanded to shape on each side, so the CPU copy stays compact.
            shape = shape or idx.shape
            ref = torch.gather(src.view(int_dtype).cpu(), dim, idx.cpu().expand(shape))
            self.assertEqual(torch.gather(src, dim, idx.expand(shape)).view(int_dtype).cpu(), ref, atol=0, rtol=0)

        rows = _row_sized_gather_rows(device, 1536 * dtype.itemsize)
        src = make(1024, 1536)
        idx = torch.randint(1024, (2 * rows, 1), device=device)
        check(src, 0, idx[:rows], (rows, 1536))
        check(src, 0, idx[::2], (rows, 1536))
        check(src, 0, idx[:128:2], (64, 1536))
        check(make(24, 2400), 1, torch.randint(2400, (24, 1200), device=device))
        check(make(64, 300, 40), 1, torch.randint(300, (64, 100, 1), device=device), (64, 100, 40))

    def test_gather_row_sized_launch_edges(self, device):
        # Row counts one below, at and one above the gfx1250 row-sized launch
        # thresholds (4 rows and 6144 16-byte vectors per multiprocessor), and
        # sources offset by 1, 4 and 8 elements, with a contiguous and a strided
        # index.
        cus = torch.cuda.get_device_properties(device).multi_processor_count
        for row_elems, rows in ((16384, 4 * cus), (8192, 6144 * cus // 1024)):
            src = make_tensor((1200, row_elems), device=device, dtype=torch.bfloat16)
            for r in (rows - 1, rows, rows + 1):
                idx = torch.randint(1200, (r, 1), device=device)
                ref = torch.gather(src.cpu(), 0, idx.cpu().expand(r, row_elems))
                self.assertEqual(torch.gather(src, 0, idx.expand(r, row_elems)), ref, atol=0, rtol=0)
        base = make_tensor((4096 * 1536 + 8,), device=device, dtype=torch.bfloat16)
        rows = 64 * cus + 7
        for offset in (1, 4, 8):
            src = base[offset:offset + 4096 * 1536].view(4096, 1536)
            for step in (1, 2):
                idx = torch.randint(4096, (step * rows, 1), device=device)[::step]
                ref = torch.gather(src.cpu(), 0, idx.cpu().expand(rows, 1536))
                self.assertEqual(torch.gather(src, 0, idx.expand(rows, 1536)), ref, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# CuTeDSL scatter_add override tests. Two surfaces:
#   (a) dispatch conds: call the eligibility predicates directly to verify
#       the routing matrix (dtypes, shapes, outer-strided, int32 index,
#       deterministic mode). No kernel execution.
#   (b) correctness: run torch.scatter_add on shapes the conds accept and
#       compare to a naive reference. Covers both TMA and vec-scatter
#       paths via the shape parameters.
# ---------------------------------------------------------------------------


def _expanded_idx(index_1d, trailing_shape):
    """Build the expanded-1D index (stride 0 on every axis > 0)."""
    idx = index_1d
    for s in trailing_shape:
        idx = idx.unsqueeze(-1).expand(*idx.shape, s)
    return idx


def _make_override_triple(
    M_out, M_src, shape_tail, *, dtype=torch.float32,
    idx_dtype=torch.int64, outer_pad_self=0, outer_pad_src=0,
):
    """Build a (self, idx_2d, src, idx_1d) triple for the expanded-1D
    scatter_add pattern. ``outer_pad_*`` widens the allocated buffer's
    inner dim, then slices, producing a view with stride(-1)==1 but
    outer stride != prod(shape[1:]).
    """
    N = 1
    for s in shape_tail:
        N *= s
    if outer_pad_self:
        big = torch.zeros(M_out, N + outer_pad_self, device="cuda", dtype=dtype)
        self_t = big[:, :N].view(M_out, *shape_tail)
    else:
        self_t = torch.zeros(M_out, *shape_tail, device="cuda", dtype=dtype)
    if outer_pad_src:
        big = torch.randn(M_src, N + outer_pad_src, device="cuda", dtype=dtype)
        src = big[:, :N].view(M_src, *shape_tail)
    else:
        src = torch.randn(M_src, *shape_tail, device="cuda", dtype=dtype)
    index_1d = torch.randint(0, M_out, (M_src,), device="cuda", dtype=idx_dtype)
    return self_t, _expanded_idx(index_1d, shape_tail), src, index_1d


def _naive_scatter_add(self_t, idx_1d, src, alpha=1.0):
    """Reference implementation. Works on any stride pattern."""
    ref = self_t.clone().float()
    src_f = src.float()
    for i, r in enumerate(idx_1d.tolist()):
        ref[r] += alpha * src_f[i]
    return ref.to(self_t.dtype)


def _override_tol(dtype):
    return 1e-4 if dtype == torch.float32 else 0.5


def _misaligned_view(rows, cols, dtype):
    """Allocate (rows*cols + 1) elements and slice from index 1, producing
    a contiguous (rows, cols) view whose data_ptr is one element past a
    16B-aligned base."""
    t = torch.empty(rows * cols + 1, device="cuda", dtype=dtype)[1:].view(rows, cols)
    # Sanity check: if the allocator ever hands us a base such that the
    # +1-element slice is still 16B-aligned, the test silently passes
    # without exercising the misalignment path.
    if t.data_ptr() % 16 == 0:
        raise AssertionError(
            f"test bug: data_ptr() should be misaligned, got {t.data_ptr() % 16=}"
        )
    return t


def _outer_padded_view(rows, cols, dtype):
    """Allocate (rows, cols + 1) zeros and slice the first `cols` columns,
    producing a view with stride(0) == cols + 1 (not cols)."""
    return torch.zeros(rows, cols + 1, device="cuda", dtype=dtype)[:, :cols]


# Joint matrix for the data_ptr / row-stride alignment cond checks. Each
# case names a misalignment site and what the cond should return. M_out /
# M_src / D are fixed; D=128 -> row_bytes = 128 * elem_size, which is
# 16B-aligned for fp32 and bf16, so any cond rejection here comes from
# the new data_ptr / row-stride checks (not the row_bytes check).
_M_OUT, _M_SRC, _D = 100, 50, 128


class _AlignmentCase(NamedTuple):
    name: str
    # which buffer is misaligned: "self_dp", "src_dp", "both_dp",
    # "self_rs", "src_rs"
    site: str
    dtype: torch.dtype
    expected_tma: bool
    expected_vec: bool

    @property
    def M_out(self):
        return _M_OUT

    @property
    def M_src(self):
        return _M_SRC

    @property
    def D(self):
        return _D


_ALIGNMENT_CASES = [
    # data_ptr misalignment via storage_offset=1.
    _AlignmentCase("fp32_self_dp", "self_dp", torch.float32, False, True),
    _AlignmentCase("fp32_src_dp", "src_dp", torch.float32, False, False),
    _AlignmentCase("fp32_both_dp", "both_dp", torch.float32, False, False),
    _AlignmentCase("bf16_self_dp", "self_dp", torch.bfloat16, False, False),
    # Outer row-stride misalignment via shape (D+1) slice.
    _AlignmentCase("fp32_self_rs", "self_rs", torch.float32, False, True),
    _AlignmentCase("fp32_src_rs", "src_rs", torch.float32, False, False),
    _AlignmentCase("bf16_self_rs", "self_rs", torch.bfloat16, False, False),
]


def _build_alignment_case(case):
    """Return (self, src) tensors for an alignment case."""
    dtype = case.dtype
    if case.site == "self_dp":
        self_t = _misaligned_view(case.M_out, case.D, dtype).zero_()
        src = torch.randn(case.M_src, case.D, device="cuda", dtype=dtype)
    elif case.site == "src_dp":
        self_t = torch.zeros(case.M_out, case.D, device="cuda", dtype=dtype)
        src = _misaligned_view(case.M_src, case.D, dtype).normal_()
    elif case.site == "both_dp":
        self_t = _misaligned_view(case.M_out, case.D, dtype).zero_()
        src = _misaligned_view(case.M_src, case.D, dtype).normal_()
    elif case.site == "self_rs":
        self_t = _outer_padded_view(case.M_out, case.D, dtype)
        src = torch.randn(case.M_src, case.D, device="cuda", dtype=dtype)
    elif case.site == "src_rs":
        self_t = torch.zeros(case.M_out, case.D, device="cuda", dtype=dtype)
        src = _outer_padded_view(case.M_src, case.D, dtype).normal_()
    else:
        raise ValueError(f"unknown site: {case.site}")
    return self_t, src


@unittest.skipUnless(TEST_CUDA, "needs CUDA")
@unittest.skipUnless(
    torch.version.hip is None and SM90OrLater,
    "both scatter_add kernels gate on NVIDIA sm_90+",
)
@skipIfNoCuteDSL
class TestScatterAddOverrideConds(TestCase):
    """Unit tests for the dispatch predicates in
    torch._native.ops.scatter_add.cutedsl_impl.

    The accepts-cases assert the predicates FIRE, which the leading
    _has_sm90_plus() gate makes arch-dependent; below sm_90 (e.g. the L4
    runners in trunk CI) every predicate is uniformly False and the class
    tests nothing. ROCm is excluded explicitly: SM90OrLater is a raw
    capability compare, and gfx942/gfx950 report (9, 4)/(9, 5), but the
    predicates also reject ROCm outright. Correctness-on-fallback is
    covered by TestScatterAddOverrideCorrectness, which is deliberately
    not arch-gated."""

    hw_classification = HardwareClassification.CUDA

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from torch._native.ops.scatter_add import cutedsl_impl
        cls.impl = cutedsl_impl
        cutedsl_impl.register_to_dispatch()

    def _conds(self, self_t, idx, src, dim=0):
        # _is_*_supported take (self, dim, index, src); they look up the
        # (cached) layout eligibility and check pointer alignment per call.
        return (
            self.impl._is_tma_supported(self_t, dim, idx, src),
            self.impl._is_vec_scatter_supported(self_t, dim, idx, src),
        )

    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @parametrize("N", [128, 256, 512, 1024])
    def test_accepts_contig_supported_shapes(self, dtype, N):
        self_t, idx, src, _ = _make_override_triple(100, 50, (N,), dtype=dtype)
        tma, vec = self._conds(self_t, idx, src)
        self.assertTrue(tma)
        self.assertTrue(vec)

    def test_rejects_row_bytes_not_16_aligned(self):
        # fp32 D=129 -> row_bytes=516, 516 % 16 != 0 -> TMA rejects
        # (cp.reduce.async.bulk requires 16-aligned gmem operands).
        # 129 % 4 != 0 -> vec also rejects.
        self_t, idx, src, _ = _make_override_triple(100, 50, (129,))
        self.assertEqual(self._conds(self_t, idx, src), (False, False))

    def test_alignment_is_checked_on_a_cached_layout(self):
        self_t = torch.zeros(_M_OUT, _D, device="cuda")
        aligned = torch.randn(_M_SRC, _D, device="cuda")
        misaligned = _misaligned_view(_M_SRC, _D, torch.float32).normal_()
        idx = _expanded_idx(torch.zeros(_M_SRC, dtype=torch.int64, device="cuda"), (_D,))
        self.impl._ELIGIBILITY_CACHE.clear()
        compute = self.impl._compute_eligibility
        with patch.object(self.impl, "_compute_eligibility", wraps=compute) as spy:
            self.assertEqual(self._conds(self_t, idx, aligned), (True, True))
            self.assertEqual(self._conds(self_t, idx, misaligned), (False, False))
        spy.assert_called_once()

    @parametrize("case", _ALIGNMENT_CASES, name_fn=lambda c: c.name)
    def test_alignment_cond_matrix(self, case):
        # Joint coverage of the data_ptr / row-stride alignment checks
        # in `_alignment_contract_ok`. src always needs 16B alignment
        # (LDG.128 / TMA load); self/dst needs 16B for TMA but only 4B
        # for vec-scatter, so dtype changes the vec-scatter expectation
        # whenever the dst misalignment is sub-4B (bf16 storage_offset=1
        # is 2B-aligned; bf16 row-stride pad of 1 elem leaves a 2B
        # remainder).
        #
        # bf16 cases require sm_90+: pre-sm_90 vec-scatter and TMA both
        # gate bf16 unconditionally, which would mask the alignment cond
        # under test (False return value would come from the SM gate,
        # not _alignment_contract_ok).
        if case.dtype is torch.bfloat16 and not SM90OrLater:
            self.skipTest("bf16 alignment cond requires sm_90+")
        torch.manual_seed(0)
        self_t, src = _build_alignment_case(case)
        idx = _expanded_idx(
            torch.randint(0, case.M_out, (case.M_src,), device="cuda", dtype=torch.int64),
            (case.D,),
        )
        self.assertEqual(
            self._conds(self_t, idx, src), (case.expected_tma, case.expected_vec),
            msg=lambda msg: f"{msg}\n{case.name}: expected (TMA={case.expected_tma}, vec={case.expected_vec})",
        )

    def test_out_cond_rejects_misaligned_out(self):
        # The .out impl runs the kernel on ``out``, not ``self`` (see
        # _make_impls.out_impl). A misaligned ``out`` with aligned
        # ``self`` must be rejected -- otherwise the kernel runs on
        # ``out``'s misaligned data_ptr and faults with
        # cudaErrorMisalignedAddress (the exact bug this diff prevents,
        # just on the .out variant).
        M_out, M_src, D = 100, 50, 128
        self_t = torch.zeros(M_out, D, device="cuda", dtype=torch.bfloat16)
        src = torch.randn(M_src, D, device="cuda", dtype=torch.bfloat16)
        # Misaligned out: one-element (2B) offset from a 16B boundary.
        # bf16 -> 2B-aligned, which fails both the TMA 16B and the
        # vec-scatter 4B destination alignment checks.
        out_mis = (
            torch.empty(M_out * D + 1, device="cuda", dtype=torch.bfloat16)[1:]
            .view(M_out, D)
        )
        self.assertNotEqual(
            out_mis.data_ptr() % 16, 0,
            msg=lambda msg: f"{msg}\ntest bug: out should be misaligned, got {out_mis.data_ptr() % 16=}",
        )
        idx = _expanded_idx(
            torch.randint(0, M_out, (M_src,), device="cuda", dtype=torch.int64),
            (D,),
        )
        self.assertFalse(
            self.impl._tma_out_cond(self_t, 0, idx, src, out=out_mis),
            msg=".out TMA cond accepted misaligned `out`",
        )
        self.assertFalse(
            self.impl._vs_out_cond(self_t, 0, idx, src, out=out_mis),
            msg=".out vec-scatter cond accepted misaligned `out`",
        )

    def test_tma_accepts_row_not_chunk_multiple(self):
        # bf16 D=264 -> row_bytes=528, 16-aligned but not a multiple of
        # chunk_bytes (512). TMA descriptor handles the partial final
        # chunk via OOB-clamp-to-zero; cond should accept.
        self_t, idx, src, _ = _make_override_triple(100, 50, (264,), dtype=torch.bfloat16)
        self.assertEqual(self._conds(self_t, idx, src), (True, True))

    def test_rejects_unsupported_dtype(self):
        self_t, idx, src, _ = _make_override_triple(100, 50, (128,), dtype=torch.float64)
        self.assertEqual(self._conds(self_t, idx, src), (False, False))

    def test_rejects_dim_nonzero_on_default_contig(self):
        # Default-contiguous (M, N) tensor with dim=1 permutes to (N, M) with
        # outer stride 1 and inner stride N -- inner is not packed, so the
        # post-permute eligibility check still rejects.
        self_t, idx, src, _ = _make_override_triple(100, 50, (128,))
        self.assertEqual(self._conds(self_t, idx, src, dim=1), (False, False))

    def test_accepts_dim_after_permute(self):
        # User-facing tensors are (N, M)-shaped views of (M, N)-contiguous
        # backing storage. After ``movedim(1, 0)`` the layout becomes
        # (M, N)-contiguous, which is what the kernel expects.
        M_self, M_src, N = 100, 50, 128
        big_self = torch.zeros(M_self, N, device="cuda").transpose(0, 1)
        big_src = torch.randn(M_src, N, device="cuda").transpose(0, 1)
        idx_1d = torch.randint(0, M_self, (M_src,), device="cuda", dtype=torch.int64)
        # Index broadcast pattern along the inner axis of the permuted view
        # = N axis of the user's tensor.
        idx = idx_1d.unsqueeze(0).expand(N, M_src)
        self.assertEqual(self._conds(big_self, idx, big_src, dim=1), (True, True))

    def test_rejects_non_expanded_index(self):
        # Materialized 2D index (not a broadcast view) has nonzero stride
        # on every axis -> the stride(i) == 0 check fails.
        self_t = torch.zeros(100, 128, device="cuda")
        src = torch.randn(50, 128, device="cuda")
        bad_idx = torch.randint(0, 100, (50, 128), device="cuda", dtype=torch.int64)
        self.assertEqual(self._conds(self_t, bad_idx, src), (False, False))

    def test_rejects_inner_non_contig(self):
        # permute(1, 0) -> trailing axis has stride 100 (not 1).
        big_self = torch.zeros(128, 100, device="cuda").permute(1, 0)
        big_src = torch.randn(128, 50, device="cuda").permute(1, 0)
        idx = _expanded_idx(
            torch.randint(0, 100, (50,), device="cuda", dtype=torch.int64), (128,)
        )
        self.assertEqual(self._conds(big_self, idx, big_src), (False, False))

    def test_accepts_outer_strided(self):
        self_t, idx, src, _ = _make_override_triple(
            100, 50, (128,), outer_pad_self=64
        )
        self.assertFalse(self_t.is_contiguous())
        self.assertEqual(self._conds(self_t, idx, src), (True, True))

    @parametrize("idx_dtype", [torch.int32, torch.int64])
    def test_accepts_int32_and_int64_index(self, idx_dtype):
        self_t, idx, src, _ = _make_override_triple(
            100, 50, (128,), idx_dtype=idx_dtype
        )
        self.assertEqual(self._conds(self_t, idx, src), (True, True))

    def test_rejects_deterministic_mode(self):
        # The determinism gate lives in _base_cond_ok (the shared
        # prelude), not the per-path support_check. Call the wrapped
        # cond to exercise the full dispatch-layer predicate.
        self_t, idx, src, _ = _make_override_triple(100, 50, (128,))
        with DeterministicGuard(True):
            self.assertFalse(self.impl._tma_cond(self_t, 0, idx, src))
            self.assertFalse(self.impl._vs_cond(self_t, 0, idx, src))


@unittest.skipUnless(TEST_CUDA, "needs CUDA")
@skipIfNoCuteDSL
class TestScatterAddOverrideCorrectness(TestCase):
    """End-to-end: torch.scatter_add vs a naive reference on shapes the
    conds accept (TMA-eligible and vec-scatter-only)."""

    hw_classification = HardwareClassification.CUDA

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from torch._native.ops.scatter_add import cutedsl_impl
        cutedsl_impl.register_to_dispatch()

    @parametrize("dtype,shape_tail", [
        subtest((torch.float32, (128,)), name="fp32_N128"),       # TMA, single chunk
        subtest((torch.float32, (1024,)), name="fp32_N1024"),     # TMA, full chunks
        subtest((torch.bfloat16, (128,)), name="bf16_N128"),
        subtest((torch.bfloat16, (1024,)), name="bf16_N1024"),
        subtest((torch.float16, (256,)), name="fp16_N256"),
        subtest((torch.float32, (132,)), name="fp32_N132_partial"),   # TMA partial final chunk
        subtest((torch.bfloat16, (264,)), name="bf16_N264_partial"),  # TMA partial final chunk
        subtest((torch.float32, (4, 32)), name="fp32_3d"),        # nD flatten
    ])
    def test_matches_reference(self, dtype, shape_tail):
        torch.manual_seed(0)
        self_t, idx, src, idx_1d = _make_override_triple(200, 100, shape_tail, dtype=dtype)
        got = torch.scatter_add(self_t, 0, idx, src)
        ref = _naive_scatter_add(
            self_t.reshape(self_t.shape[0], -1),
            idx_1d,
            src.reshape(src.shape[0], -1),
        ).reshape(self_t.shape)
        tol = _override_tol(dtype)
        self.assertEqual(got, ref, atol=tol, rtol=tol)

    @parametrize("path", ["tma", "vec"])
    def test_inner_dim_change_no_recompile(self, path):
        # The kernels take the slice extent N as a runtime arg, so a single
        # compile must serve every inner-dim size. Call the kernel host entry
        # at several N and assert the compile cache runs exactly one real
        # compile (misses advances once, then only hits). We drive the host
        # entry directly rather than through torch.scatter_add: TMA is
        # registered first and strictly narrower, so on sm_90+ it would win
        # every contiguous shape and the vec cache would never move.
        from torch._native.ops.scatter_add import tma_kernel, vec_scatter_kernel
        if path == "tma":
            if not SM90OrLater:
                self.skipTest("TMA path requires sm_90+")
            compile_fn = tma_kernel._compile_tma_scatter
            run = tma_kernel.tma_scatter_add_into
        else:
            compile_fn = vec_scatter_kernel._compile_vec_scatter
            run = vec_scatter_kernel.vec_scatter_add_into

        torch.manual_seed(0)
        # Same dtype and contiguity across all sizes so only N varies.
        Ns = [128, 256, 512, 1024, 2048]
        compile_fn.cache_clear()
        for N in Ns:
            self_t, _, src, idx_1d = _make_override_triple(200, 100, (N,))
            out = self_t.clone()
            run(out, idx_1d, src)
            self.assertEqual(out, _naive_scatter_add(self_t, idx_1d, src),
                             atol=1e-4, rtol=1e-4)
            misses = compile_fn.cache_info().misses
            # Every N after the first must be served from cache: misses
            # tops out at 1 (0 if the .o was already warm on disk). If N
            # were still in the key, misses would climb with each size.
            self.assertLessEqual(misses, 1, msg=f"recompiled at N={N}")
        # The decisive invariant, independent of on-disk cache state: one
        # in-memory entry serves every N. If N were in the key there'd be
        # len(Ns) entries.
        self.assertEqual(compile_fn.cache_info().currsize, 1)

    @parametrize("variant", ["functional", "out", "inplace"])
    def test_op_variants(self, variant):
        torch.manual_seed(0)
        self_t, idx, src, idx_1d = _make_override_triple(200, 100, (128,))
        ref = _naive_scatter_add(self_t, idx_1d, src)
        if variant == "functional":
            got = torch.scatter_add(self_t, 0, idx, src)
        elif variant == "out":
            got = torch.empty_like(self_t)
            torch.scatter_add(self_t, 0, idx, src, out=got)
        else:
            got = self_t.clone()
            ret = got.scatter_add_(0, idx, src)
            self.assertIs(ret, got)
        self.assertEqual(got, ref)

    @parametrize("outer_pad_self,outer_pad_src", [(64, 0), (0, 64), (64, 64)])
    def test_outer_strided(self, outer_pad_self, outer_pad_src):
        torch.manual_seed(0)
        self_t, idx, src, idx_1d = _make_override_triple(
            200, 100, (128,),
            outer_pad_self=outer_pad_self, outer_pad_src=outer_pad_src,
        )
        got = torch.scatter_add(self_t, 0, idx, src)
        ref = _naive_scatter_add(self_t, idx_1d, src)
        self.assertEqual(got, ref)

    def test_repeated_index_accumulates(self):
        # All indices target row 0: result[0] == sum(src).
        torch.manual_seed(0)
        src = torch.randn(64, 128, device="cuda")
        self_t = torch.zeros(10, 128, device="cuda")
        idx = _expanded_idx(
            torch.zeros(64, device="cuda", dtype=torch.int64), (128,)
        )
        got = torch.scatter_add(self_t, 0, idx, src)
        self.assertEqual(got[0], src.sum(0), atol=1e-3, rtol=1e-3)
        self.assertEqual(got[1:].abs().sum().item(), 0)

    def test_matches_reference_dim1_after_permute(self):
        # Build operands whose scatter axis (dim=1) becomes axis 0 after
        # ``movedim``, landing on the kernel-eligible (M, N)-contiguous
        # layout. Concretely: take a contiguous (M, N) buffer and view it
        # as (N, M) via transpose; scatter_add along dim=1 then sees
        # exactly the original buffer after movedim(1, 0).
        torch.manual_seed(0)
        M_out, M_src, N = 200, 100, 128
        self_t = torch.zeros(M_out, N, device="cuda", dtype=torch.float32).transpose(0, 1)
        src = torch.randn(M_src, N, device="cuda", dtype=torch.float32).transpose(0, 1)
        idx_1d = torch.randint(0, M_out, (M_src,), device="cuda", dtype=torch.int64)
        idx = idx_1d.unsqueeze(0).expand(N, M_src)
        got = torch.scatter_add(self_t, 1, idx, src)
        # Reference: same scatter with dim=0 on the (M, N) view, then
        # transpose back to match self_t's layout.
        ref = _naive_scatter_add(
            self_t.movedim(1, 0), idx_1d, src.movedim(1, 0)
        ).movedim(0, 1)
        self.assertEqual(got, ref, atol=1e-4, rtol=1e-4)

    def test_empty_index_is_noop(self):
        # End-to-end: empty index/src must produce the input unchanged
        # without any kernel-launch crash. In current TI behavior,
        # empty 2D shapes coalesce to ndim=1 so eligibility rejects and
        # aten handles the no-op. The numel==0 guard in _run is a
        # belt-and-braces defense (mirrors aten's pattern) for the case
        # where eligibility passes but the iter has no work.
        torch.manual_seed(0)
        self_t = torch.randn(200, 128, device="cuda", dtype=torch.float32)
        idx = torch.empty(0, 128, device="cuda", dtype=torch.int64)
        src = torch.empty(0, 128, device="cuda", dtype=torch.float32)
        for variant in ("functional", "out", "inplace"):
            ref = self_t.clone()
            if variant == "functional":
                got = torch.scatter_add(self_t, 0, idx, src)
            elif variant == "out":
                got = torch.empty_like(self_t)
                torch.scatter_add(self_t, 0, idx, src, out=got)
            else:
                got = self_t.clone()
                got.scatter_add_(0, idx, src)
            self.assertEqual(got, ref)

    def test_deterministic_mode_uses_aten(self):
        # Under use_deterministic_algorithms(True), the cond rejects and
        # scatter_add falls through to aten's deterministic path. Verify
        # end-to-end numerics match a naive reference.
        torch.manual_seed(0)
        self_t, idx, src, idx_1d = _make_override_triple(200, 100, (128,))
        ref = _naive_scatter_add(self_t, idx_1d, src)
        with DeterministicGuard(True):
            got = torch.scatter_add(self_t, 0, idx, src)
        self.assertEqual(got, ref)

    @parametrize("case", _ALIGNMENT_CASES, name_fn=lambda c: c.name)
    def test_alignment_correctness(self, case):
        # End-to-end regression for the SEV-class crash where a
        # misaligned data_ptr / row stride bypassed the cond and faulted
        # in the TMA / vec-scatter kernel (cudaErrorMisalignedAddress
        # from cp.reduce.async.bulk or LDG.128). With the alignment cond
        # in place, every case here either runs via vec-scatter (when
        # the relaxed dst-only 4B contract is met -- expected_vec=True)
        # or falls through to aten; both must produce correct numerics.
        from torch._native.ops.scatter_add import cutedsl_impl

        # See test_alignment_cond_matrix.
        if case.dtype is torch.bfloat16 and not SM90OrLater:
            self.skipTest("bf16 alignment cond requires sm_90+")
        torch.manual_seed(0)
        self_t, src = _build_alignment_case(case)
        idx_1d = torch.randint(0, case.M_out, (case.M_src,), device="cuda", dtype=torch.int64)
        idx = _expanded_idx(idx_1d, (case.D,))

        # Confirm the cond observed in the unit test matches what the
        # dispatch-layer cond returns end-to-end (no skew between
        # eligibility check and kernel execution).
        self.assertEqual(
            cutedsl_impl._is_tma_supported(self_t, 0, idx, src), case.expected_tma,
        )
        self.assertEqual(
            cutedsl_impl._is_vec_scatter_supported(self_t, 0, idx, src), case.expected_vec,
        )

        ref = _naive_scatter_add(self_t, idx_1d, src)
        got = torch.scatter_add(self_t, 0, idx, src)
        tol = _override_tol(case.dtype)
        self.assertEqual(got, ref, atol=tol, rtol=tol, msg=case.name)

    def test_misaligned_out_correctness(self):
        # End-to-end regression for the .out variant: when ``out`` is
        # misaligned the .out cond must reject so the call falls through
        # to aten (the kernel runs on ``out``, so a misaligned ``out``
        # would otherwise fault with cudaErrorMisalignedAddress -- same
        # SEV-class bug as the functional path, just on .out).
        torch.manual_seed(0)
        M_out, M_src, D = 200, 100, 128
        self_t = torch.zeros(M_out, D, device="cuda", dtype=torch.bfloat16)
        src = torch.randn(M_src, D, device="cuda", dtype=torch.bfloat16)
        # bf16 -> 2B-aligned data_ptr; fails both 16B (TMA) and 4B
        # (vec-scatter) destination alignment.
        out_mis = _misaligned_view(M_out, D, torch.bfloat16)
        self.assertNotEqual(out_mis.data_ptr() % 16, 0)
        idx_1d = torch.randint(0, M_out, (M_src,), device="cuda", dtype=torch.int64)
        idx = _expanded_idx(idx_1d, (D,))

        ref = _naive_scatter_add(self_t, idx_1d, src)
        ret = torch.scatter_add(self_t, 0, idx, src, out=out_mis)
        self.assertIs(ret, out_mis)
        tol = _override_tol(torch.bfloat16)
        self.assertEqual(out_mis, ref, atol=tol, rtol=tol)

    @parametrize("dtype,N,direct", [
        # chunk_bytes < 128 (small D): rows below the 256B dispatch floor,
        # so drive the TMA kernel directly to cover the smem stage
        # stride padding.
        subtest((torch.float32, 8, True), name="fp32_N8_cb32"),
        subtest((torch.float32, 16, True), name="fp32_N16_cb64"),
        subtest((torch.bfloat16, 8, True), name="bf16_N8_cb16"),
        subtest((torch.bfloat16, 16, True), name="bf16_N16_cb32"),
        # 128 < chunk_bytes < 512 but not a multiple of 128 -- stage 1
        # also misaligns here without the stage-stride padding. Sized to
        # stay above the 256B dispatch floor so the TMA path runs.
        subtest((torch.float32, 68, False), name="fp32_N68_cb272"),
        subtest((torch.bfloat16, 136, False), name="bf16_N136_cb272"),
    ])
    @unittest.skipUnless(SM90OrLater, "TMA path requires sm_90+")
    def test_smem_stage_alignment_multi_iter(self, dtype, N, direct):
        # Regression for TMA stage-1 smem misalignment: stage 1 of the
        # 2-stage pipeline buffer lands at offset chunk_bytes, so any
        # chunk_bytes that isn't 128B-aligned (small D < 128, or D's
        # row_bytes not a multiple of 128) makes cp.async.bulk fault
        # with cudaErrorMisalignedAddress the first time a CTA writes
        # stage 1. Stage 1 is only reached when a CTA does >= 2
        # iterations, i.e. M_src > grid_x. _plan_grid caps grid_x at
        # sm*64, so M_src must exceed that to expose the bug.
        from torch._native.ops.scatter_add import cutedsl_impl, tma_kernel

        torch.manual_seed(0)
        sm = torch.cuda.get_device_properties(0).multi_processor_count
        M_out, M_src = 1024, sm * 64 + 256
        self_t, idx, src, idx_1d = _make_override_triple(
            M_out, M_src, (N,), dtype=dtype
        )
        ref = _naive_scatter_add(self_t, idx_1d, src)
        if direct:
            # Below the dispatch floor: exercise the kernel directly.
            tma_kernel.tma_scatter_add_into(self_t, idx_1d, src)
            got = self_t
        else:
            # Assert the TMA path is the one that actually runs --
            # otherwise the test would silently regress to vec-scatter
            # (which has no smem stage stride and can't reproduce this bug).
            self.assertTrue(
                cutedsl_impl._is_tma_supported(self_t, 0, idx, src),
                msg="test bug: TMA cond rejected; this test would not exercise the regressed path",
            )
            got = torch.scatter_add(self_t, 0, idx, src)
        torch.cuda.synchronize()
        tol = _override_tol(dtype)
        self.assertEqual(got, ref, atol=tol, rtol=tol)

    @parametrize("narrow", ["self", "src"])
    def test_declines_index_wider_than_a_view(self, narrow):
        from torch._native.ops.scatter_add import cutedsl_impl
        # aten raises for this. The narrowed operand's storage is wide enough
        # that as_strided can't catch it; only the explicit shape check does.
        self_t = torch.zeros(64, 512, device="cuda")
        src = torch.randn(32, 512, device="cuda")
        if narrow == "self":
            self_t = self_t[:, :256]
        else:
            src = src[:, :256]
        idx = _expanded_idx(torch.zeros(32, dtype=torch.int64, device="cuda"), (512,))
        self.assertFalse(cutedsl_impl._is_tma_supported(self_t, 0, idx, src))
        self.assertFalse(cutedsl_impl._is_vec_scatter_supported(self_t, 0, idx, src))
        with self.assertRaisesRegex(RuntimeError, "Expected index"):
            self_t.scatter_add_(0, idx, src)

    @parametrize("base_rows", [0, 100])
    def test_rejects_empty_self(self, base_rows):
        from torch._native.ops.scatter_add import cutedsl_impl
        # self.shape[0] == 0 with a non-empty src would have every index
        # out of range. Cond must reject so aten raises the index error
        # instead of our kernel silently writing OOB. A zero-row view of a
        # larger buffer shares the bare tensor's cache key, so clear it.
        cutedsl_impl._ELIGIBILITY_CACHE.clear()
        self_t = torch.zeros(base_rows, 128, device="cuda", dtype=torch.float32)[:0]
        src = torch.randn(5, 128, device="cuda", dtype=torch.float32)
        idx = _expanded_idx(
            torch.zeros(5, device="cuda", dtype=torch.int64), (128,)
        )
        self.assertFalse(cutedsl_impl._is_tma_supported(self_t, 0, idx, src))
        self.assertFalse(cutedsl_impl._is_vec_scatter_supported(self_t, 0, idx, src))

    def test_cache_eviction_keeps_results_correct(self):
        from torch._native.ops.scatter_add import cutedsl_impl
        cutedsl_impl._ELIGIBILITY_CACHE.clear()
        with patch.object(cutedsl_impl, "_ELIGIBILITY_CACHE_MAX", 2):
            for N in (128, 256, 512, 128):
                self_t, idx, src, _ = _make_override_triple(100, 50, (N,))
                self.assertEqual(cutedsl_impl._scatter_add_eligibility(self_t, 0, idx, src), (N, 50))
                self.assertLessEqual(len(cutedsl_impl._ELIGIBILITY_CACHE), 2)

    def test_symbolic_sizes_are_not_cached(self):
        from torch._native.ops.scatter_add import cutedsl_impl
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext
        mode = FakeTensorMode(shape_env=ShapeEnv())

        def fake(t):
            ctx = StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC] * t.ndim)
            return mode.from_tensor(t, symbolic_context=ctx)

        self_t, idx, src, _ = _make_override_triple(100, 50, (128,))
        fake_self, fake_idx, fake_src = fake(self_t), fake(idx), fake(src)
        self.assertIsInstance(fake_self.shape[0], torch.SymInt)
        cutedsl_impl._ELIGIBILITY_CACHE.clear()
        with mode:
            cutedsl_impl._scatter_add_eligibility(fake_self, 0, fake_idx, fake_src)
        self.assertEqual(len(cutedsl_impl._ELIGIBILITY_CACHE), 0)



instantiate_parametrized_tests(TestScatterAddOverrideConds)
instantiate_parametrized_tests(TestScatterAddOverrideCorrectness)

instantiate_parametrized_tests(TestScatterGather)
instantiate_device_type_tests(TestScatterGatherDevice, globals(), allow_xpu=True)
instantiate_device_type_tests(TestScatterGatherCUDA, globals(), only_for="cuda")

if __name__ == '__main__':
    run_tests()
