# Owner(s): ["module: tests"]

import math
import random
from itertools import permutations, product

import numpy as np

import torch
from torch import nan
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    dtypesIfCPU,
    dtypesIfCUDA,
    dtypesIfXPU,
    instantiate_device_type_tests,
    largeTensorTest,
    onlyAccelerator,
)
from torch.testing._internal.common_dtype import (
    all_types,
    all_types_and,
    floating_types_and,
    integral_types,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    serialTest,
    skipIfTorchDynamo,
    slowTest,
    TEST_WITH_ROCM,
    TestCase,
)


def _topk_gather_order(x, kth, k, largest):
    # Indices of an unsorted topk of the rows of x in gather order: indices strictly
    # past the k-th value in ascending order, then the lowest indices equal to it.
    cols = x.shape[-1]
    pos = torch.arange(cols)
    past = x > kth if largest else x < kth
    order = torch.where(past, pos, torch.where(x == kth, cols + pos, 2 * cols))
    return order.topk(k, largest=False).values % cols


class TestSortAndSelect(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_sort_stable_none(self):
        # Called sort with stable=None used to trigger an assertion
        # See https://github.com/pytorch/pytorch/issues/117255
        x = torch.ones(10)
        y = x.sort(stable=None).values
        self.assertTrue(torch.all(y == torch.ones(10)).item())

    def test_topk_quantized_scalar_input(self):
        # Calling topk on a quantized scalar input used to segfault,
        # see https://github.com/pytorch/pytorch/issues/116324
        x = torch.quantize_per_tensor(torch.randn(()), 0.1, 10, torch.qint8)
        x.topk(1)


class SortTestHelpers:
    def assertIsOrdered(self, order, x, mxx, ixx, task):
        SIZE = x.size(1)
        if order == "descending":

            def check_order(a, b):
                # `a != a` because we put NaNs
                # at the end of ascending sorted lists,
                # and the beginning of descending ones.
                return ((a != a) | (a >= b)).all().item()

        elif order == "ascending":

            def check_order(a, b):
                # see above
                return ((b != b) | (a <= b)).all().item()

        else:
            raise ValueError(
                f'unknown order "{order}", must be "ascending" or "descending"'
            )

        for k in range(1, SIZE):
            self.assertTrue(
                check_order(mxx[:, k - 1], mxx[:, k]),
                lambda msg: f"{msg}\ntorch.sort ({order}) values unordered for {task}",
            )

        seen = set()
        size0 = x.size(0)
        size = x.size(x.dim() - 1)
        x = x.tolist()
        mxx = mxx.tolist()
        ixx = ixx.tolist()
        for k in range(size0):
            seen.clear()
            for j in range(size):
                self.assertEqual(
                    x[k][ixx[k][j]],
                    mxx[k][j],
                    msg=lambda msg: f"{msg}\ntorch.sort ({order}) indices wrong for {task}",
                )
                seen.add(ixx[k][j])
            self.assertEqual(len(seen), size)

    def _test_sort_discontiguous(self, device, dtype):
        # on CUDA 2048 vs >2048 have different code path for the dim being sorted
        sizes = (5, 7, 2049)
        for shape in permutations(sizes):
            for perm in permutations((0, 1, 2)):
                for dim in range(3):
                    t = torch.randn(shape, device=device, dtype=dtype).permute(perm)
                    r1 = t.sort(dim=dim)
                    r2 = t.contiguous().sort(dim=dim)
                    self.assertEqual(r1, r2)
                    n = t.size(dim)

                    # assert ordered
                    self.assertTrue(
                        (
                            r1.values.narrow(dim, 1, n - 1)
                            >= r1.values.narrow(dim, 0, n - 1)
                        ).all()
                    )

                    # assert that different segments does not mix, which can easily happen
                    # if the stride is not handled correctly
                    self.assertTrue(
                        (t.unsqueeze(-1).transpose(dim, -1) == r1.values.unsqueeze(-1))
                        .any(dim=dim)
                        .any(dim=-1)
                        .all()
                    )

                    # assert stride is preserved
                    if self.device_type in ("cuda", "xpu"):
                        # FIXME: this behavior should be true for all cases, not
                        # just the one specified in if condition
                        self.assertEqual(r1.values.stride(), t.stride())
                        self.assertEqual(r1.indices.stride(), t.stride())

    def _run_isin(self, path, elements, test_elements, **kwargs):
        if (
            path == "default"
            or not isinstance(elements, torch.Tensor)
            or not isinstance(test_elements, torch.Tensor)
            or elements.numel() == 0
            or test_elements.numel() == 0
        ):
            return torch.isin(elements, test_elements, **kwargs)
        # Repeated inputs aren't unique
        kwargs.pop("assume_unique", None)
        # Make the inputs big enough for every backend's isin to sort
        numel = elements.numel()
        num_repeats = math.ceil(4096 / numel)
        num_test_repeats = math.ceil(4096 / test_elements.numel())
        large_elements = elements.reshape(-1).repeat(num_repeats)
        large_test_elements = test_elements.reshape(-1).repeat(num_test_repeats)
        result = torch.isin(large_elements, large_test_elements, **kwargs)
        self.assertEqual(result, result[:numel].repeat(num_repeats))
        return result[:numel].view_as(elements)

    def _check_isin_path(self, device, path):
        # Fails if a backend's isin heuristic outgrows the inputs _run_isin builds
        a = torch.arange(4, device=device)
        b = torch.arange(8, device=device)
        with torch.profiler.profile() as prof:
            self._run_isin(path, a, b)
        ran_sorting = any(e.name == "aten::sort" for e in prof.events())
        self.assertEqual(ran_sorting, path == "sorting")


class TestSortAndSelectDevice(SortTestHelpers, TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_sort_complex_unsupported(self, device):
        x = torch.tensor([1.0 + 1j, 2.0 + 0j], device=device)
        with self.assertRaisesRegex(TypeError, "Sort does not support complex dtypes"):
            torch.sort(x)

    def test_topk_complex_unsupported(self, device):
        x = torch.tensor([1.0 + 1j, 2.0 + 0j], device=device)
        with self.assertRaisesRegex(TypeError, "topk does not support complex dtypes"):
            torch.topk(x, 1)

    def test_topk_bool_unsupported(self, device):
        x = torch.tensor([True, False], device=device)
        with self.assertRaisesRegex(
            NotImplementedError, "topk does not support bool dtypes"
        ):
            torch.topk(x, 1)

    def test_sort(self, device):
        # on CUDA 2048 vs >2048 have different code path for the dim being sorted
        for SIZE in (4, 2049):
            x = torch.rand(4, SIZE, device=device)
            res1val, res1ind = torch.sort(x)

            # Test inplace
            y = x.clone()
            y_inds = torch.tensor((), dtype=torch.int64, device=device)
            torch.sort(y, out=(y, y_inds))
            x_vals, x_inds = torch.sort(x)
            self.assertEqual(x_vals, y)
            self.assertEqual(x_inds, y_inds)

            # Test use of result tensor
            res2val = torch.tensor((), device=device)
            res2ind = torch.tensor((), device=device, dtype=torch.long)
            torch.sort(x, out=(res2val, res2ind))
            self.assertEqual(res1val, res2val, atol=0, rtol=0)
            self.assertEqual(res1ind, res2ind, atol=0, rtol=0)
            self.assertEqual(torch.argsort(x), res1ind)
            self.assertEqual(x.argsort(), res1ind)

            # Test sorting of random numbers
            self.assertIsOrdered("ascending", x, res2val, res2ind, "random")

            # Test simple sort
            self.assertEqual(
                torch.sort(torch.tensor((50, 40, 30, 20, 10), device=device))[0],
                torch.tensor((10, 20, 30, 40, 50), device=device),
                atol=0,
                rtol=0,
            )

            # Test that we still have proper sorting with duplicate keys
            x = torch.floor(torch.rand(4, SIZE, device=device) * 10)
            torch.sort(x, out=(res2val, res2ind))
            self.assertIsOrdered(
                "ascending", x, res2val, res2ind, "random with duplicate keys"
            )

            # DESCENDING SORT
            x = torch.rand(4, SIZE, device=device)
            res1val, res1ind = torch.sort(x, x.dim() - 1, True)

            # Test use of result tensor
            res2val = torch.tensor((), device=device)
            res2ind = torch.tensor((), device=device, dtype=torch.long)
            torch.sort(x, x.dim() - 1, True, out=(res2val, res2ind))
            self.assertEqual(res1val, res2val, atol=0, rtol=0)
            self.assertEqual(res1ind, res2ind, atol=0, rtol=0)
            self.assertEqual(torch.argsort(x, x.dim() - 1, True), res1ind)
            self.assertEqual(x.argsort(x.dim() - 1, True), res1ind)

            # Test sorting of random numbers
            self.assertIsOrdered("descending", x, res2val, res2ind, "random")

            # Test simple sort task
            self.assertEqual(
                torch.sort(torch.tensor((10, 20, 30, 40, 50), device=device), 0, True)[
                    0
                ],
                torch.tensor((50, 40, 30, 20, 10), device=device),
                atol=0,
                rtol=0,
            )

            # Test that we still have proper sorting with duplicate keys
            self.assertIsOrdered(
                "descending", x, res2val, res2ind, "random with duplicate keys"
            )

            # Test argument sorting with and without stable
            x = torch.tensor([1, 10, 2, 2, 3, 7, 7, 8, 9, 9] * 3)
            self.assertEqual(
                torch.argsort(x, stable=True), torch.sort(x, stable=True).indices
            )
            self.assertEqual(
                torch.argsort(x, stable=False), torch.sort(x, stable=False).indices
            )
            self.assertEqual(torch.argsort(x), torch.sort(x).indices)

            # Test sorting with NaNs
            x = torch.rand(4, SIZE, device=device)
            x[1][2] = float("NaN")
            x[3][0] = float("NaN")
            torch.sort(x, out=(res2val, res2ind))
            self.assertIsOrdered("ascending", x, res2val, res2ind, "random with NaNs")
            torch.sort(x, out=(res2val, res2ind), descending=True)
            self.assertIsOrdered("descending", x, res2val, res2ind, "random with NaNs")

    @onlyAccelerator
    def test_sort_large_slice(self, device):
        # tests direct cub path
        x = torch.randn(4, 1024000, device=device)
        res1val, res1ind = torch.sort(x, stable=True)
        torch.get_device_module().synchronize()
        # assertIsOrdered is too slow, so just compare to cpu
        res1val_cpu, res1ind_cpu = torch.sort(x.cpu(), stable=True)
        self.assertEqual(res1val, res1val_cpu.to(device))
        self.assertEqual(res1ind, res1ind_cpu.to(device))
        res1val, res1ind = torch.sort(x, descending=True, stable=True)
        torch.get_device_module().synchronize()
        res1val_cpu, res1ind_cpu = torch.sort(x.cpu(), descending=True, stable=True)
        self.assertEqual(res1val, res1val_cpu.to(device))
        self.assertEqual(res1ind, res1ind_cpu.to(device))

    @dtypes(*all_types_and(torch.bool, torch.half, torch.bfloat16))
    def test_stable_sort(self, device, dtype):
        sizes = (100, 1000, 10000)
        for ncopies in sizes:
            x = torch.tensor([0, 1] * ncopies, dtype=dtype, device=device)
            _, idx = x.sort(stable=True)
            self.assertEqual(
                idx[:ncopies],
                torch.arange(start=0, end=2 * ncopies, step=2, device=device),
            )
            self.assertEqual(
                idx[ncopies:],
                torch.arange(start=1, end=2 * ncopies, step=2, device=device),
            )

    @onlyAccelerator
    @dtypes(torch.float16)
    @largeTensorTest("200GB")  # Unfortunately 80GB A100 is not large enough
    def test_sort_large(self, device, dtype):
        t0 = torch.randperm(8192, device=device).to(dtype)
        t = t0.view(1, 8192).expand(2**18 + 1, -1).contiguous()
        v, i = t.sort()
        del t
        iv, im = torch.var_mean(i.to(dtype), dim=0)
        del i
        vv, vm = torch.var_mean(v.to(dtype), dim=0)
        del v
        self.assertEqual(vv, torch.zeros_like(vv))
        self.assertEqual(iv, torch.zeros_like(iv))
        self.assertEqual(vm, torch.arange(8192, dtype=dtype, device=device))
        self.assertEqual(im, t0.sort().indices, exact_dtype=False)

    @onlyAccelerator
    def test_sort_expanded_bool(self, device):
        # https://github.com/pytorch/pytorch/issues/202005
        # The short row takes the in-place small sort, the long one the segmented sort.
        # On ROCm also use non-standard bools (true stored as 2), which ROCm sort normalizes.
        true_byte = 2 if TEST_WITH_ROCM else 1
        for n, descending, stable in product((68, 5000), (True, False), (True, False)):
            row = (torch.arange(n, device=device) % 7 == 0).to(torch.uint8) * true_byte
            x = row.view(torch.bool)[None, :].expand(64, n)
            values, indices = x.sort(dim=-1, descending=descending, stable=stable)
            ref_values, ref_indices = (
                (row != 0)
                .cpu()[None, :]
                .expand(64, n)
                .sort(dim=-1, descending=descending, stable=stable)
            )
            self.assertEqual(values, ref_values)
            self.assertEqual(x.gather(-1, indices), values)
            if stable:
                self.assertEqual(indices, ref_indices)

    @dtypes(torch.float32)
    def test_sort_restride(self, device, dtype):
        # Input: non-contiguous (stride: 5) 3-element array
        tensor = torch.randn((3, 5), dtype=dtype, device=device)[:, 0]
        # Outputs: 0-dim tensors
        # They will need to be resized, which means they will also be
        # restrided with the input tensor's strides as base.
        values = torch.tensor(0, dtype=dtype, device=device)
        indices = torch.tensor(0, dtype=torch.long, device=device)
        torch.sort(tensor, out=(values, indices))
        # Check: outputs were restrided to dense strides
        self.assertEqual(values.stride(), (1,))
        self.assertEqual(indices.stride(), (1,))
        # Check: 'tensor'  indexed by 'indices' is equal to 'values'
        self.assertEqual(tensor[indices], values)

    @onlyAccelerator
    @dtypes(torch.float32)
    def test_sort_discontiguous(self, device, dtype):
        self._test_sort_discontiguous(device, dtype)

    @dtypes(torch.float32)
    def test_sort_1d_output_discontiguous(self, device, dtype):
        tensor = torch.randn(12, device=device, dtype=dtype)[:6]
        values = torch.empty_like(tensor)[::2]
        indices = torch.empty(18, device=device, dtype=torch.long)[::3]
        torch.sort(tensor, out=(values, indices))
        values_cont, indices_cont = tensor.sort()
        self.assertEqual(indices, indices_cont)
        self.assertEqual(values, values_cont)

    @dtypes(torch.float32)
    def test_topk_1d_output_discontiguous(self, device, dtype):
        tensor = torch.randn(12, device=device, dtype=dtype)
        values = torch.empty_like(tensor)[::2]
        indices = torch.empty(18, device=device, dtype=torch.long)[::3]
        for sorted in (True, False):
            # outputs of `sorted=False` test are not guaranteed to be the same,
            # but with current implementation they are
            torch.topk(tensor, 6, sorted=sorted, out=(values, indices))
            values_cont, indices_cont = tensor.topk(6, sorted=sorted)
            self.assertEqual(indices, indices_cont)
            self.assertEqual(values, values_cont)

    # The tests below cover both selection strategies in
    # aten/src/ATen/native/TopKImpl.h: a bounded size-k heap when
    # k * 64 <= dim_size, and a copy-then-nth_element fallback otherwise.
    # Existing tests reach the heap path only with mostly-equal input
    # (test_topk_4d) or k=1 (test_topk_integral_warp_sort_path). CPU-only:
    # CUDA topk uses a separate kernel. The dtypes give distinct comparator
    # instantiations: bfloat16 accumulates in float, half in half, and
    # integral types compile the NaN handling away.

    def _check_topk_against_sort(self, t, k, dim, largest, sorted):
        values, indices = t.topk(k, dim=dim, largest=largest, sorted=sorted)
        ref = t.sort(dim=dim, descending=largest, stable=True).values.narrow(dim, 0, k)
        # each index must point at the value reported beside it
        self.assertEqual(t.gather(dim, indices), values, atol=0, rtol=0, equal_nan=True)
        if not sorted:
            values = values.sort(dim=dim, descending=largest).values
        self.assertEqual(values, ref, atol=0, rtol=0, equal_nan=True)
        # gather alone can't tell two copies of one tied element apart
        self.assertTrue(indices.sort(dim=dim).values.diff(dim=dim).ne(0).all())

    @onlyCPU
    @dtypes(torch.float32, torch.bfloat16, torch.half, torch.int64)
    def test_topk_selection_paths(self, device, dtype):
        dim_size = 4096

        def make(*shape):
            if dtype.is_floating_point:
                return torch.randn(*shape, device=device, dtype=dtype)
            return torch.randint(-1000, 1000, shape, device=device, dtype=dtype)

        # few distinct values, so ties are the common case rather than the rare one
        ties = (torch.arange(dim_size, device=device) % 7).to(dtype)
        # non-decreasing input admits nearly every element into the heap, so it
        # drives the sift-down over most of the row
        ascending = torch.arange(dim_size, device=device).to(dtype)
        cases = [
            (make(dim_size), 0),  # contiguous
            (ties, 0),
            (ascending, 0),
            (ascending.flip(0), 0),
            (make(dim_size, 4), 0),  # non-unit stride along the reduced dim
            (make(4, dim_size), 1),  # several rows share one selection buffer
        ]
        for t, dim in cases:
            for k in (1, 63, 64, 65, dim_size):
                for largest in (True, False):
                    for sorted in (True, False):
                        self._check_topk_against_sort(t, k, dim, largest, sorted)

    @onlyCPU
    @dtypes(torch.float32, torch.bfloat16, torch.half)
    def test_topk_nan_selection_paths(self, device, dtype):
        # NaN sorts as top for numpy compatibility. The heap admits candidates
        # on a cheap compare that any NaN passes, then confirms with the
        # ordering comparator.
        dim_size = 2048
        for k in (1, 32, 64, dim_size):
            for placement in ("scattered", "leading", "all"):
                t = torch.randn(dim_size, device=device, dtype=dtype)
                if placement == "scattered":
                    idx = torch.randperm(dim_size, device=device)[: dim_size // 20]
                    t[idx] = float("nan")
                elif placement == "leading":
                    # puts a NaN at the heap root before the scan starts; for
                    # largest=False a naive `v < w` admission would never let a
                    # non-NaN displace it
                    t[:k] = float("nan")
                else:
                    t.fill_(float("nan"))
                for largest in (True, False):
                    for sorted in (True, False):
                        self._check_topk_against_sort(t, k, 0, largest, sorted)

    @onlyCPU
    @dtypes(torch.float32)
    def test_topk_out_aliases_self(self, device, dtype):
        # A non-dense `out=` view of self reports MemOverlapStatus::TooHard,
        # which compute_mem_overlaps accepts, so the kernel has to be safe on
        # its own: every input read must finish before any output write.
        # The selected elements sit exactly on the positions the output writes
        # to, in reverse order, so reading the input while writing the output
        # is guaranteed to read back an already-clobbered value.
        dim_size = 4096
        k = 32  # k * 64 = 2048 <= 4096: heap path
        for largest in (True, False):
            sign = 1 if largest else -1
            t = torch.full((dim_size,), -sign * 1e9, device=device, dtype=dtype)
            t[0 : 2 * k : 2] = sign * torch.arange(k, device=device, dtype=dtype)
            expected = t.topk(k, largest=largest).values
            aliased = t.clone()
            indices = torch.empty(k, device=device, dtype=torch.long)
            torch.topk(
                aliased,
                k,
                largest=largest,
                out=(aliased[0 : 2 * k : 2], indices),
            )
            self.assertEqual(aliased[0 : 2 * k : 2], expected, atol=0, rtol=0)

    @dtypes(*all_types_and(torch.bool, torch.half, torch.bfloat16))
    def test_stable_sort_against_numpy(self, device, dtype):
        if dtype in floating_types_and(torch.float16, torch.bfloat16):
            inf = float("inf")
            neg_inf = -float("inf")
            nan = float("nan")
        else:
            if dtype != torch.bool:
                # no torch.iinfo support for torch.bool
                inf = torch.iinfo(dtype).max
                neg_inf = torch.iinfo(dtype).min
            else:
                inf = True
                neg_inf = ~inf
            # no nan for integral types, we use inf instead for simplicity
            nan = inf

        def generate_samples():
            from itertools import chain, combinations

            for sizes in [(1025,), (10000,)]:
                size = sizes[0]
                # binary strings
                yield (torch.tensor([0, 1] * size, dtype=dtype, device=device), 0)

            if self.device_type in ("cuda", "xpu"):
                return

            yield (torch.tensor([0, 1] * 100, dtype=dtype, device=device), 0)

            def repeated_index_fill(t, dim, idxs, vals):
                res = t
                for idx, val in zip(idxs, vals):
                    res = res.index_fill(dim, idx, val)
                return res

            for sizes in [(1, 10), (10, 1), (10, 10), (10, 10, 10)]:
                size = min(*sizes)
                x = (torch.randn(*sizes, device=device) * size).to(dtype)
                yield (x, 0)

                # Generate tensors which are being filled at random locations
                # with values from the non-empty subsets of the set (inf, neg_inf, nan)
                # for each dimension.
                n_fill_vals = 3  # cardinality of (inf, neg_inf, nan)
                for dim in range(len(sizes)):
                    idxs = (
                        torch.randint(high=size, size=(size // 10,))
                        for i in range(n_fill_vals)
                    )
                    vals = (inf, neg_inf, nan)
                    subsets = chain.from_iterable(
                        combinations(list(zip(idxs, vals)), r)
                        for r in range(1, n_fill_vals + 1)
                    )
                    for subset in subsets:
                        idxs_subset, vals_subset = zip(*subset)
                        yield (
                            repeated_index_fill(x, dim, idxs_subset, vals_subset),
                            dim,
                        )

        for sample, dim in generate_samples():
            _, idx_torch = sample.sort(dim=dim, stable=True)
            if dtype is torch.bfloat16:
                sample_numpy = sample.float().cpu().numpy()
            else:
                sample_numpy = sample.cpu().numpy()
            idx_numpy = np.argsort(sample_numpy, axis=dim, kind="stable")
            self.assertEqual(idx_torch, idx_numpy)

    @dtypes(*all_types_and(torch.half, torch.bfloat16))
    def test_msort(self, device, dtype):
        def test(shape):
            tensor = make_tensor(shape, dtype=dtype, device=device, low=-9, high=9)
            if tensor.size() != torch.Size([]):
                if dtype is torch.bfloat16:
                    expected = torch.from_numpy(
                        np.sort(tensor.float().cpu().numpy(), axis=0)
                    ).bfloat16()
                else:
                    expected = torch.from_numpy(np.sort(tensor.cpu().numpy(), axis=0))
            else:
                expected = tensor  # numpy.msort() does not support empty shapes tensor

            result = torch.msort(tensor)
            self.assertEqual(result, expected)

            out = torch.empty_like(result)
            torch.msort(tensor, out=out)
            self.assertEqual(out, expected)

        shapes = (
            [],
            [0],
            [20],
            [1, 20],
            [30, 30],
            [10, 20, 30],
        )
        for shape in shapes:
            test(shape)

    @skipIfTorchDynamo("Fails on python 3.11")
    @dtypes(torch.float)
    def test_sort_expanded_tensor(self, device, dtype):
        # https://github.com/pytorch/pytorch/issues/91420
        data = torch.scalar_tensor(True, device=device, dtype=dtype)
        data = data.expand([1, 1, 1])
        ref = torch.Tensor([[[True]]])
        out = torch.sort(data, stable=True, dim=1, descending=True)
        expected = torch.sort(ref, stable=True, dim=1, descending=True)
        self.assertEqual(out, expected)

        data = torch.randn(4, 1, 10, device=device, dtype=dtype)
        data = data.expand([4, 8, 10])
        ref = data.contiguous()
        out = torch.sort(data, stable=True, dim=1, descending=True)
        expected = torch.sort(ref, stable=True, dim=1, descending=True)
        self.assertEqual(out, expected)

    def test_topk(self, device):
        def topKViaSort(t, k, dim, dir):
            sorted, indices = t.sort(dim, dir)
            return sorted.narrow(dim, 0, k), indices.narrow(dim, 0, k)

        def compareTensors(t, res1, ind1, res2, ind2, dim):
            # Values should be exactly equivalent
            self.assertEqual(res1, res2, atol=0, rtol=0)

            # Indices might differ based on the implementation, since there is
            # no guarantee of the relative order of selection
            if not ind1.eq(ind2).all():
                # To verify that the indices represent equivalent elements,
                # gather from the input using the topk indices and compare against
                # the sort indices
                vals = t.gather(dim, ind2)
                self.assertEqual(res1, vals, atol=0, rtol=0)

        def compare(t, k, dim, dir):
            topKVal, topKInd = t.topk(k, dim, dir, True)
            sortKVal, sortKInd = topKViaSort(t, k, dim, dir)
            compareTensors(t, sortKVal, sortKInd, topKVal, topKInd, dim)

        SIZE = 100
        t = torch.rand(
            random.randint(1, SIZE),
            random.randint(1, SIZE),
            random.randint(1, SIZE),
            device=device,
        )

        for _kTries in range(3):
            for _dimTries in range(3):
                for transpose in (True, False):
                    for dir in (True, False):
                        testTensor = t
                        if transpose:
                            dim1 = random.randrange(t.ndimension())
                            dim2 = dim1
                            while dim1 == dim2:
                                dim2 = random.randrange(t.ndimension())

                            testTensor = t.transpose(dim1, dim2)

                        dim = random.randrange(testTensor.ndimension())
                        k = random.randint(1, testTensor.size(dim))
                        compare(testTensor, k, dim, dir)

        # This tests the code path where on CUDA, topk is implemented with sort.
        t = torch.randn((2, 100000), device=device)
        compare(t, 2000, 1, True)
        compare(t, 2000, 1, False)

        # This tests the code path where on CUDA, topk is implemented with multiblock
        t = torch.randn((2, 10000), device=device)
        compare(t, 2000, 1, True)
        compare(t, 2000, 1, False)

    def test_topk_arguments(self, device):
        q = torch.randn(10, 2, 10, device=device)
        # Make sure True isn't mistakenly taken as the 2nd dimension (interpreted as 1)
        self.assertRaises(TypeError, lambda: q.topk(4, True))

    def test_unique_dim(self, device):
        self.assertFalse(hasattr(torch, "unique_dim"))

        def run_test(device, dtype):
            x = torch.tensor(
                [
                    [[1.0, 1.0], [0.0, 1.0], [2.0, 1.0], [0.0, 1.0]],
                    [[1.0, 1.0], [0.0, 1.0], [2.0, 1.0], [0.0, 1.0]],
                ],
                dtype=dtype,
                device=device,
            )
            x_empty = torch.empty(5, 0, dtype=dtype, device=device)
            x_ill_formed_empty = torch.empty(5, 0, 0, dtype=dtype, device=device)
            x_ill_formed_empty_another = torch.empty(
                5, 0, 5, dtype=dtype, device=device
            )
            if dtype in floating_types_and(torch.float16, torch.bfloat16):
                x_nan = torch.tensor(
                    [float("nan"), 0, 0, float("nan"), float("nan"), 1],
                    dtype=dtype,
                    device=device,
                )
            expected_unique_dim0 = torch.tensor(
                [[[1.0, 1.0], [0.0, 1.0], [2.0, 1.0], [0.0, 1.0]]],
                dtype=dtype,
                device=device,
            )
            expected_inverse_dim0 = torch.tensor([0, 0])
            expected_counts_dim0 = torch.tensor([2])
            expected_unique_dim1 = torch.tensor(
                [
                    [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]],
                    [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]],
                ],
                dtype=dtype,
                device=device,
            )
            expected_unique_dim1_bool = torch.tensor(
                [[[False, True], [True, True]], [[False, True], [True, True]]],
                dtype=torch.bool,
                device=device,
            )
            expected_inverse_dim1 = torch.tensor([1, 0, 2, 0])
            expected_inverse_dim1_bool = torch.tensor([1, 0, 1, 0])
            expected_counts_dim1 = torch.tensor([2, 1, 1])
            expected_counts_dim1_bool = torch.tensor([2, 2])
            expected_unique_dim2 = torch.tensor(
                [
                    [[1.0, 1.0], [0.0, 1.0], [2.0, 1.0], [0.0, 1.0]],
                    [[1.0, 1.0], [0.0, 1.0], [2.0, 1.0], [0.0, 1.0]],
                ],
                dtype=dtype,
                device=device,
            )
            expected_inverse_dim2 = torch.tensor([0, 1])
            expected_counts_dim2 = torch.tensor([1, 1])
            expected_unique_empty = torch.empty(5, 0, dtype=dtype, device=device)
            expected_inverse_empty = torch.tensor([], dtype=torch.long, device=device)
            expected_counts_empty = torch.tensor([], dtype=torch.long, device=device)
            if dtype in floating_types_and(torch.float16, torch.bfloat16):
                expected_unique_nan = torch.tensor(
                    [float("nan"), 0, float("nan"), float("nan"), 1],
                    dtype=dtype,
                    device=device,
                )
                expected_inverse_nan = torch.tensor(
                    [0, 1, 1, 2, 3, 4], dtype=torch.long, device=device
                )
                expected_counts_nan = torch.tensor(
                    [1, 2, 1, 1, 1], dtype=torch.long, device=device
                )
            # dim0
            x_unique = torch.unique(x, dim=0)
            self.assertEqual(expected_unique_dim0, x_unique)

            x_unique, x_inverse = torch.unique(x, return_inverse=True, dim=0)
            self.assertEqual(expected_unique_dim0, x_unique)
            self.assertEqual(expected_inverse_dim0, x_inverse)

            x_unique, x_counts = torch.unique(
                x, return_inverse=False, return_counts=True, dim=0
            )
            self.assertEqual(expected_unique_dim0, x_unique)
            self.assertEqual(expected_counts_dim0, x_counts)

            x_unique, x_inverse, x_counts = torch.unique(
                x, return_inverse=True, return_counts=True, dim=0
            )
            self.assertEqual(expected_unique_dim0, x_unique)
            self.assertEqual(expected_inverse_dim0, x_inverse)
            self.assertEqual(expected_counts_dim0, x_counts)

            # dim1
            x_unique = torch.unique(x, dim=1)
            if x.dtype == torch.bool:
                self.assertEqual(expected_unique_dim1_bool, x_unique)
            else:
                self.assertEqual(expected_unique_dim1, x_unique)

            x_unique, x_inverse = torch.unique(x, return_inverse=True, dim=1)
            if x.dtype == torch.bool:
                self.assertEqual(expected_unique_dim1_bool, x_unique)
                self.assertEqual(expected_inverse_dim1_bool, x_inverse)
            else:
                self.assertEqual(expected_unique_dim1, x_unique)
                self.assertEqual(expected_inverse_dim1, x_inverse)

            x_unique, x_counts = torch.unique(
                x, return_inverse=False, return_counts=True, dim=1
            )
            if x.dtype == torch.bool:
                self.assertEqual(expected_unique_dim1_bool, x_unique)
                self.assertEqual(expected_counts_dim1_bool, x_counts)
            else:
                self.assertEqual(expected_unique_dim1, x_unique)
                self.assertEqual(expected_counts_dim1, x_counts)

            x_unique, x_inverse, x_counts = torch.unique(
                x, return_inverse=True, return_counts=True, dim=1
            )
            if x.dtype == torch.bool:
                self.assertEqual(expected_unique_dim1_bool, x_unique)
                self.assertEqual(expected_inverse_dim1_bool, x_inverse)
                self.assertEqual(expected_counts_dim1_bool, x_counts)
            else:
                self.assertEqual(expected_unique_dim1, x_unique)
                self.assertEqual(expected_inverse_dim1, x_inverse)
                self.assertEqual(expected_counts_dim1, x_counts)

            # dim2
            x_unique = torch.unique(x, dim=2)
            self.assertEqual(expected_unique_dim2, x_unique)

            x_unique, x_inverse = torch.unique(x, return_inverse=True, dim=2)
            self.assertEqual(expected_unique_dim2, x_unique)
            self.assertEqual(expected_inverse_dim2, x_inverse)

            x_unique, x_counts = torch.unique(
                x, return_inverse=False, return_counts=True, dim=2
            )
            self.assertEqual(expected_unique_dim2, x_unique)
            self.assertEqual(expected_counts_dim2, x_counts)

            x_unique, x_inverse, x_counts = torch.unique(
                x, return_inverse=True, return_counts=True, dim=2
            )
            self.assertEqual(expected_unique_dim2, x_unique)
            self.assertEqual(expected_inverse_dim2, x_inverse)
            self.assertEqual(expected_counts_dim2, x_counts)

            # test empty tensor
            x_unique, x_inverse, x_counts = torch.unique(
                x_empty, return_inverse=True, return_counts=True, dim=1
            )
            self.assertEqual(expected_unique_empty, x_unique)
            self.assertEqual(expected_inverse_empty, x_inverse)
            self.assertEqual(expected_counts_empty, x_counts)

            # test tensor with nan
            if dtype in floating_types_and(torch.float16, torch.bfloat16):
                x_unique, x_inverse, x_counts = torch.unique(
                    x_nan, return_inverse=True, return_counts=True, dim=0
                )
                self.assertEqual(expected_unique_nan, x_unique)
                self.assertEqual(expected_inverse_nan, x_inverse)
                self.assertEqual(expected_counts_nan, x_counts)

            # test not a well formed tensor
            # Checking for runtime error, as this is the expected behaviour
            with self.assertRaises(RuntimeError):
                torch.unique(
                    x_ill_formed_empty, return_inverse=True, return_counts=True, dim=1
                )

            # test along dim2
            with self.assertRaises(RuntimeError):
                torch.unique(
                    x_ill_formed_empty_another,
                    return_inverse=True,
                    return_counts=True,
                    dim=2,
                )

            # test consecutive version
            y = torch.tensor(
                [
                    [0, 1],
                    [0, 1],
                    [0, 1],
                    [1, 2],
                    [1, 2],
                    [3, 4],
                    [0, 1],
                    [0, 1],
                    [3, 4],
                    [1, 2],
                ],
                dtype=dtype,
                device=device,
            )
            # test tensor with nan
            if dtype in floating_types_and(torch.float16, torch.bfloat16):
                y_nan = torch.tensor(
                    [float("nan"), 0, 0, float("nan"), float("nan"), 1],
                    dtype=dtype,
                    device=device,
                )

            expected_y_unique = torch.tensor(  # noqa: F841
                [[0, 1], [1, 2], [3, 4], [0, 1], [3, 4], [1, 2]],
                dtype=dtype,
                device=device,
            )
            expected_y_inverse = torch.tensor(
                [0, 0, 0, 1, 1, 2, 3, 3, 4, 5], dtype=torch.int64, device=device
            )
            expected_y_counts = torch.tensor(
                [3, 2, 1, 2, 1, 1], dtype=torch.int64, device=device
            )
            expected_y_inverse_bool = torch.tensor(
                [0, 0, 0, 1, 1, 1, 2, 2, 3, 3], dtype=torch.int64, device=device
            )
            expected_y_counts_bool = torch.tensor(
                [3, 3, 2, 2], dtype=torch.int64, device=device
            )
            if dtype in floating_types_and(torch.float16, torch.bfloat16):
                expected_y_unique_nan = torch.tensor(
                    [float("nan"), 0, float("nan"), float("nan"), 1],
                    dtype=dtype,
                    device=device,
                )
                expected_y_inverse_nan = torch.tensor(
                    [0, 1, 1, 2, 3, 4], dtype=torch.long, device=device
                )
                expected_y_counts_nan = torch.tensor(
                    [1, 2, 1, 1, 1], dtype=torch.long, device=device
                )

            y_unique, y_inverse, y_counts = torch.unique_consecutive(
                y, return_inverse=True, return_counts=True, dim=0
            )
            if x.dtype == torch.bool:
                self.assertEqual(expected_y_inverse_bool, y_inverse)
                self.assertEqual(expected_y_counts_bool, y_counts)
            else:
                self.assertEqual(expected_y_inverse, y_inverse)
                self.assertEqual(expected_y_counts, y_counts)

            # test tensor with nan
            if dtype in floating_types_and(torch.float16, torch.bfloat16):
                y_unique, y_inverse, y_counts = torch.unique_consecutive(
                    y_nan, return_inverse=True, return_counts=True, dim=0
                )
                self.assertEqual(expected_y_unique_nan, y_unique)
                self.assertEqual(expected_y_inverse_nan, y_inverse)
                self.assertEqual(expected_y_counts_nan, y_counts)

            # Test dim is sorted same as NumPy with dims >= 3
            x = torch.tensor(
                [
                    [
                        [[1, 0, 1, 0, 1, 1], [0, 1, 1, 0, 1, 1]],
                        [[0, 1, 1, 0, 0, 1], [0, 0, 0, 1, 0, 0]],
                    ],
                    [
                        [[0, 1, 0, 1, 1, 1], [0, 1, 1, 0, 1, 1]],
                        [[0, 0, 1, 1, 0, 1], [1, 1, 0, 0, 0, 0]],
                    ],
                ],
                dtype=dtype,
                device=device,
            )
            xn = x.cpu().numpy()
            for d in range(x.dim()):
                t = torch.unique(x, dim=d)
                n = np.unique(xn, axis=d)
                self.assertEqual(t.cpu().numpy(), n)

        run_test(device, torch.float)
        run_test(device, torch.double)
        run_test(device, torch.long)
        run_test(device, torch.uint8)
        run_test(device, torch.bool)

    def _test_topk_dtype(self, device, dtype, integral, size):
        if integral:
            a = torch.randint(
                torch.iinfo(dtype).min,
                torch.iinfo(dtype).max,
                size=(size,),
                dtype=dtype,
                device=device,
            )
        else:
            a = torch.randn(size=(size,), dtype=dtype, device=device)

        sort_topk = a.sort()[0][-(size // 2) :].flip(0)
        topk = a.topk(size // 2)
        self.assertEqual(sort_topk, topk[0])  # check values
        self.assertEqual(sort_topk, a[topk[1]])  # check indices

    @dtypes(torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
    def test_topk_integral(self, device, dtype):
        small = 10
        large = 4096
        verylarge = 8192  # multi_block topk on cuda
        for curr_size in (small, large, verylarge):
            self._test_topk_dtype(device, dtype, True, curr_size)

    @dtypes(torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
    def test_topk_integral_warp_sort_path(self, device, dtype):
        # Regression test for the warpMergeSortTopK integer-sentinel bug on
        # ROCm >= 7.0: slice sizes in (0, 256] and k == slice_size dispatched
        # through warpMergeSortTopK, which used numeric_limits::infinity() as a
        # padding sentinel. For integer scalar_t that evaluates to 0, a legal
        # input value, and OOB placeholder indices leaked into the output.
        #
        # Exercise the k == slice_size boundary and a few neighbouring sizes,
        # in both largest=True and largest=False modes, with enough slices to
        # flush out the bad case. On gfx1250, the 4097 slices of 400 and 512
        # elements take this path too.
        torch.manual_seed(0)
        cases = [(1024, s) for s in (1, 33, 63, 64, 65, 71, 127, 128, 129, 255, 256)]
        cases += [(4097, 400), (4097, 512)]
        for num_slices, slice_size in cases:
            iinfo = torch.iinfo(dtype)
            a = torch.randint(
                iinfo.min,
                iinfo.max,
                size=(num_slices, slice_size),
                dtype=dtype,
                device=device,
            )
            for largest in (True, False):
                for k in (1, slice_size // 2 or 1, slice_size):
                    vals, idx = a.topk(k, dim=1, largest=largest)
                    self.assertTrue(
                        (idx >= 0).all().item() and (idx < slice_size).all().item(),
                        lambda msg: f"{msg}\nOOB index from topk k={k} slice_size={slice_size} "
                        f"dtype={dtype} largest={largest}",
                    )
                    ref = a.gather(1, idx)
                    self.assertEqual(
                        vals,
                        ref,
                        lambda msg: f"{msg}\nvalue/index mismatch k={k} slice_size={slice_size} "
                        f"dtype={dtype} largest={largest}",
                    )
                    self.assertEqual(
                        vals.cpu(),
                        a.cpu().topk(k, dim=1, largest=largest).values,
                        lambda msg: f"{msg}\nvalues differ from CPU k={k} slice_size={slice_size} "
                        f"dtype={dtype} largest={largest}",
                    )

    @dtypes(torch.bfloat16, torch.half)
    def test_topk_lower_precision(self, device, dtype):
        small = 10
        large = 4096
        verylarge = 8192  # multi_block topk on cuda
        for curr_size in (small, large, verylarge):
            self._test_topk_dtype(device, dtype, False, curr_size)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.float, torch.double, torch.bfloat16, torch.half)
    def test_topk_nonfinite(self, device, dtype):
        x = torch.tensor(
            [float("nan"), float("inf"), 1e4, 0, -1e4, -float("inf")],
            device=device,
            dtype=dtype,
        )
        val, idx = x.topk(4)
        expect = torch.tensor(
            [float("nan"), float("inf"), 1e4, 0], device=device, dtype=dtype
        )
        self.assertEqual(val, expect)
        self.assertEqual(idx, [0, 1, 2, 3])

        val, idx = x.topk(4, largest=False)
        expect = torch.tensor([-float("inf"), -1e4, 0, 1e4], device=device, dtype=dtype)
        self.assertEqual(val, expect)
        self.assertEqual(idx, [5, 4, 3, 2])

    def test_topk_4d(self, device):
        small = 128
        large = 8192
        for size in (small, large):
            x = torch.ones(2, size, 2, 2, device=device)
            x[:, 1, :, :] *= 2.0
            x[:, 10, :, :] *= 1.5
            val, ind = torch.topk(x, k=2, dim=1)
            expected_ind = torch.ones(2, 2, 2, 2, dtype=torch.long, device=device)
            expected_ind[:, 1, :, :] = 10
            expected_val = torch.ones(2, 2, 2, 2, device=device)
            expected_val[:, 0, :, :] *= 2.0
            expected_val[:, 1, :, :] *= 1.5
            self.assertEqual(val, expected_val, atol=0, rtol=0)
            self.assertEqual(ind, expected_ind, atol=0, rtol=0)

    @dtypesIfCUDA(*all_types_and(torch.bfloat16))
    @dtypesIfXPU(*all_types_and(torch.bfloat16))
    @dtypes(*all_types_and(torch.bfloat16, torch.half))
    def test_topk_zero(self, device, dtype):
        # https://github.com/pytorch/pytorch/issues/49205
        t = torch.rand(2, 2, device=device).to(dtype=dtype)
        val, idx = torch.topk(t, k=0, largest=False)
        self.assertEqual(val.size(), torch.Size([2, 0]))
        self.assertEqual(idx.size(), torch.Size([2, 0]))

    def _test_unique_scalar_empty(self, dtype, device, f):
        # test scalar
        x = torch.tensor(0, dtype=dtype, device=device)
        unique, inverse, counts = f(x, return_inverse=True, return_counts=True)
        expected_unique = torch.tensor([0], dtype=dtype, device=device)
        expected_inverse = torch.tensor(0, device=device)
        expected_counts = torch.tensor([1], device=device)
        self.assertEqual(unique, expected_unique)
        self.assertEqual(inverse, expected_inverse)
        self.assertEqual(counts, expected_counts)

        # test zero sized tensor
        x = torch.zeros((0, 0, 3), dtype=dtype, device=device)
        unique, inverse, counts = f(x, return_inverse=True, return_counts=True)
        expected_unique = torch.tensor([], dtype=dtype, device=device)
        expected_inverse = torch.empty((0, 0, 3), dtype=torch.long, device=device)
        expected_counts = torch.tensor([], dtype=torch.long, device=device)
        self.assertEqual(unique, expected_unique)
        self.assertEqual(inverse, expected_inverse)
        self.assertEqual(counts, expected_counts)

    def _test_unique_with_expects(
        self,
        device,
        dtype,
        f,
        x,
        expected_unique,
        expected_inverse,
        expected_counts,
        additional_shape,
    ):
        def ensure_tuple(x):
            if isinstance(x, torch.Tensor):
                return (x,)
            return x

        for return_inverse in [True, False]:
            for return_counts in [True, False]:
                # test with expected
                ret = ensure_tuple(
                    f(x, return_inverse=return_inverse, return_counts=return_counts)
                )
                self.assertEqual(len(ret), 1 + int(return_inverse) + int(return_counts))
                self.assertEqual(expected_unique, ret[0])
                if return_inverse:
                    self.assertEqual(expected_inverse, ret[1])
                if return_counts:
                    count_index = 1 + int(return_inverse)
                    self.assertEqual(expected_counts, ret[count_index])

                # tests per-element unique on a higher rank tensor.
                y = x.view(additional_shape)
                y_unique, y_inverse, y_counts = f(
                    y, return_inverse=True, return_counts=True
                )
                self.assertEqual(expected_unique, y_unique)
                self.assertEqual(expected_inverse.view(additional_shape), y_inverse)
                self.assertEqual(expected_counts, y_counts)

    @dtypesIfCPU(*all_types_and(torch.bool, torch.float16, torch.bfloat16))
    @dtypes(*all_types_and(torch.half, torch.bool))
    def test_unique(self, device, dtype):
        def ensure_tuple(x):
            if isinstance(x, torch.Tensor):
                return (x,)
            return x

        if dtype is torch.bool:
            x = torch.tensor(
                [True, False, False, False, True, False, True, False],
                dtype=torch.bool,
                device=device,
            )
            expected_unique = torch.tensor(
                [False, True], dtype=torch.bool, device=device
            )
            expected_inverse = torch.tensor(
                [1, 0, 0, 0, 1, 0, 1, 0], dtype=torch.long, device=device
            )
            expected_counts = torch.tensor([5, 3], dtype=torch.long, device=device)
        else:
            x = torch.tensor([1, 2, 3, 2, 8, 5, 2, 3], dtype=dtype, device=device)
            expected_unique = torch.tensor([1, 2, 3, 5, 8], dtype=dtype, device=device)
            expected_inverse = torch.tensor([0, 1, 2, 1, 4, 3, 1, 2], device=device)
            expected_counts = torch.tensor([1, 3, 2, 1, 1], device=device)

        # test sorted unique
        fs = (
            lambda x, **kwargs: torch.unique(x, sorted=True, **kwargs),
            lambda x, **kwargs: x.unique(sorted=True, **kwargs),
        )
        x_sliced = torch.empty(x.size(0) * 2, dtype=dtype, device=device)[::2].copy_(x)
        xs = (x, x_sliced)
        for f, x in product(fs, xs):
            self._test_unique_with_expects(
                device,
                dtype,
                f,
                x,
                expected_unique,
                expected_inverse,
                expected_counts,
                (2, 2, 2),
            )
            self._test_unique_scalar_empty(dtype, device, f)

        # test unsorted unique
        fs = (
            lambda x, **kwargs: torch.unique(x, sorted=False, **kwargs),
            lambda x, **kwargs: x.unique(sorted=False, **kwargs),
        )
        for f, x in product(fs, xs):
            self._test_unique_scalar_empty(dtype, device, f)
            for return_inverse, return_counts in product((True, False), repeat=2):
                ret = ensure_tuple(
                    f(x, return_inverse=return_inverse, return_counts=return_counts)
                )
                self.assertEqual(len(ret), 1 + int(return_inverse) + int(return_counts))
                x_list = x.tolist()
                x_unique_list = ret[0].tolist()
                self.assertEqual(expected_unique.tolist(), sorted(x_unique_list))
                if return_inverse:
                    x_inverse_list = ret[1].tolist()
                    for i, j in enumerate(x_inverse_list):
                        self.assertEqual(x_list[i], x_unique_list[j])
                if return_counts:
                    count_index = 1 + int(return_inverse)
                    x_counts_list = ret[count_index].tolist()
                    for i, j in zip(x_unique_list, x_counts_list):
                        count = 0
                        for k in x_list:
                            if k == i:
                                count += 1
                        self.assertEqual(j, count)

    @dtypesIfCPU(*all_types_and(torch.bool, torch.float16, torch.bfloat16))
    @dtypes(*all_types_and(torch.half, torch.bool))
    def test_unique_consecutive(self, device, dtype):
        if dtype is torch.bool:
            x = torch.tensor(
                [True, False, False, False, True, True, False, False, False],
                dtype=torch.bool,
                device=device,
            )
            expected_unique = torch.tensor(
                [True, False, True, False], dtype=torch.bool, device=device
            )
            expected_inverse = torch.tensor(
                [0, 1, 1, 1, 2, 2, 3, 3, 3], dtype=torch.long, device=device
            )
            expected_counts = torch.tensor(
                [1, 3, 2, 3], dtype=torch.long, device=device
            )
        else:
            x = torch.tensor([1, 2, 2, 2, 5, 5, 2, 2, 3], dtype=dtype, device=device)
            expected_unique = torch.tensor([1, 2, 5, 2, 3], dtype=dtype, device=device)
            expected_inverse = torch.tensor([0, 1, 1, 1, 2, 2, 3, 3, 4], device=device)
            expected_counts = torch.tensor([1, 3, 2, 2, 1], device=device)

        for f in [
            torch.unique_consecutive,
            lambda x, **kwargs: x.unique_consecutive(**kwargs),
        ]:
            self._test_unique_with_expects(
                device,
                dtype,
                f,
                x,
                expected_unique,
                expected_inverse,
                expected_counts,
                (3, 3),
            )
            self._test_unique_scalar_empty(dtype, device, f)

    @dtypes(torch.double)
    def test_kthvalue(self, device, dtype):
        SIZE = 50
        x = torch.rand(SIZE, SIZE, SIZE, dtype=dtype, device=device)
        x0 = x.clone()

        k = random.randint(1, SIZE)
        res1val, res1ind = torch.kthvalue(x, k, keepdim=False)
        res2val, res2ind = torch.sort(x)

        self.assertEqual(res1val[:, :], res2val[:, :, k - 1], atol=0, rtol=0)
        self.assertEqual(res1ind[:, :], res2ind[:, :, k - 1], atol=0, rtol=0)
        # test use of result tensors
        k = random.randint(1, SIZE)
        res1val = torch.tensor([], dtype=dtype, device=device)
        res1ind = torch.tensor([], dtype=torch.long, device=device)
        torch.kthvalue(x, k, keepdim=False, out=(res1val, res1ind))
        res2val, res2ind = torch.sort(x)
        self.assertEqual(res1val[:, :], res2val[:, :, k - 1], atol=0, rtol=0)
        self.assertEqual(res1ind[:, :], res2ind[:, :, k - 1], atol=0, rtol=0)

        # test non-default dim
        k = random.randint(1, SIZE)
        res1val, res1ind = torch.kthvalue(x, k, 0, keepdim=False)
        res2val, res2ind = torch.sort(x, 0)
        self.assertEqual(res1val, res2val[k - 1], atol=0, rtol=0)
        self.assertEqual(res1ind, res2ind[k - 1], atol=0, rtol=0)

        # non-contiguous
        y = x.narrow(1, 0, 1)
        y0 = y.contiguous()
        k = random.randint(1, SIZE)
        res1val, res1ind = torch.kthvalue(y, k)
        res2val, res2ind = torch.kthvalue(y0, k)
        self.assertEqual(res1val, res2val, atol=0, rtol=0)
        self.assertEqual(res1ind, res2ind, atol=0, rtol=0)

        # non-contiguous [Reference: https://github.com/pytorch/pytorch/issues/45721]
        non_contig_t = torch.tensor([0, -1, 1, -2, 2], dtype=dtype, device=device)[::2]
        expected_val, expected_ind = non_contig_t.contiguous().kthvalue(2)
        non_contig_cpu_t = non_contig_t.cpu()
        expected_val_cpu, expected_ind_cpu = non_contig_cpu_t.kthvalue(2)

        out_val, out_ind = non_contig_t.kthvalue(2)
        self.assertEqual(expected_val, out_val, atol=0, rtol=0)
        self.assertEqual(expected_ind, out_ind, atol=0, rtol=0)
        self.assertEqual(expected_val_cpu, out_val, atol=0, rtol=0)
        self.assertEqual(expected_ind_cpu, out_ind, atol=0, rtol=0)

        # check that the input wasn't modified
        self.assertEqual(x, x0, atol=0, rtol=0)

        # simple test case (with repetitions)
        y = torch.tensor((3.0, 5, 4, 1, 1, 5), dtype=dtype, device=device)
        self.assertEqual(torch.kthvalue(y, 3)[0], 3, atol=0, rtol=0)
        self.assertEqual(torch.kthvalue(y, 2)[0], 1, atol=0, rtol=0)

        # simple test case (with NaN)
        SIZE = 50
        x = torch.rand(SIZE, SIZE, SIZE, dtype=dtype, device=device)
        x[torch.arange(SIZE), :, torch.randint(50, (50,))] = nan
        ks = [random.randint(1, SIZE), 1, SIZE, SIZE - 1]
        res2val, res2ind = torch.sort(x)
        for k in ks:
            res1val, res1ind = torch.kthvalue(x, k, keepdim=False)
            self.assertEqual(res1val[:, :], res2val[:, :, k - 1], atol=0, rtol=0)
            self.assertEqual(res1ind[:, :], res2ind[:, :, k - 1], atol=0, rtol=0)

    @dtypes(torch.float)
    def test_kthvalue_scalar(self, device, dtype):
        # Test scalar input (test case from https://github.com/pytorch/pytorch/issues/30818)
        # Tests that passing a scalar tensor or 1D tensor with 1 element work either way
        res = torch.tensor(2, device=device, dtype=dtype).kthvalue(1)
        ref = torch.tensor([2], device=device, dtype=dtype).kthvalue(1)
        self.assertEqual(res[0], ref[0].squeeze())
        self.assertEqual(res[1], ref[1].squeeze())

    @dtypes(*all_types())
    @dtypesIfCUDA(*all_types_and(torch.half))
    @dtypesIfXPU(*all_types_and(torch.half))
    @parametrize("path", ["default", "sorting"])
    def test_isin(self, device, dtype, path):
        def assert_isin_equal(a, b):
            # Compare to the numpy reference implementation.
            x = self._run_isin(path, a, b)
            a = a.cpu().numpy() if torch.is_tensor(a) else np.array(a)
            b = b.cpu().numpy() if torch.is_tensor(b) else np.array(b)
            y = np.isin(a, b)
            self.assertEqual(x, y)

        # multi-dim tensor, multi-dim tensor
        a = torch.arange(24, device=device, dtype=dtype).reshape([2, 3, 4])
        b = torch.tensor(
            [[10, 20, 30], [0, 1, 3], [11, 22, 33]], device=device, dtype=dtype
        )
        assert_isin_equal(a, b)

        # zero-dim tensor
        zero_d = torch.tensor(3, device=device, dtype=dtype)
        assert_isin_equal(zero_d, b)
        assert_isin_equal(a, zero_d)
        assert_isin_equal(zero_d, zero_d)

        # empty tensor
        empty = torch.tensor([], device=device, dtype=dtype)
        assert_isin_equal(empty, b)
        assert_isin_equal(a, empty)
        assert_isin_equal(empty, empty)

        # scalar
        assert_isin_equal(a, 6)
        assert_isin_equal(5, b)

        def define_expected(lst, invert=False):
            expected = torch.tensor(lst, device=device)
            if invert:
                expected = expected.logical_not()
            return expected

        # Adapted from numpy's in1d tests
        for invert in [False, True]:
            a = torch.tensor([5, 7, 1, 2], device=device, dtype=dtype)
            b = torch.tensor([2, 4, 3, 1, 5], device=device, dtype=dtype)
            ec = define_expected([True, False, True, True], invert=invert)
            c = self._run_isin(path, a, b, assume_unique=True, invert=invert)
            self.assertEqual(c, ec)

            a[0] = 8
            ec = define_expected([False, False, True, True], invert=invert)
            c = self._run_isin(path, a, b, assume_unique=True, invert=invert)
            self.assertEqual(c, ec)

            a[0], a[3] = 4, 8
            ec = define_expected([True, False, True, False], invert=invert)
            c = self._run_isin(path, a, b, assume_unique=True, invert=invert)
            self.assertEqual(c, ec)

            a = torch.tensor(
                [5, 4, 5, 3, 4, 4, 3, 4, 3, 5, 2, 1, 5, 5],
                device=device,
                dtype=dtype,
            )
            b = torch.tensor([2, 3, 4], device=device, dtype=dtype)
            ec = define_expected(
                [
                    False,
                    True,
                    False,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                    False,
                    True,
                    False,
                    False,
                    False,
                ],
                invert=invert,
            )
            c = self._run_isin(path, a, b, invert=invert)
            self.assertEqual(c, ec)

            b = torch.tensor([2, 3, 4, 5, 5, 4], device=device, dtype=dtype)
            ec = define_expected(
                [
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                    False,
                    True,
                    True,
                ],
                invert=invert,
            )
            c = self._run_isin(path, a, b, invert=invert)
            self.assertEqual(c, ec)

            a = torch.tensor([5, 7, 1, 2], device=device, dtype=dtype)
            b = torch.tensor([2, 4, 3, 1, 5], device=device, dtype=dtype)
            ec = define_expected([True, False, True, True], invert=invert)
            c = self._run_isin(path, a, b, invert=invert)
            self.assertEqual(c, ec)

            a = torch.tensor([5, 7, 1, 1, 2], device=device, dtype=dtype)
            b = torch.tensor([2, 4, 3, 3, 1, 5], device=device, dtype=dtype)
            ec = define_expected([True, False, True, True, True], invert=invert)
            c = self._run_isin(path, a, b, invert=invert)
            self.assertEqual(c, ec)

            a = torch.tensor([5, 5], device=device, dtype=dtype)
            b = torch.tensor([2, 2], device=device, dtype=dtype)
            ec = define_expected([False, False], invert=invert)
            c = self._run_isin(path, a, b, invert=invert)
            self.assertEqual(c, ec)

            # multi-dimensional input case
            for unique in [False, True]:
                a = torch.arange(6, device=device, dtype=dtype).reshape([2, 3])
                b = torch.arange(3, 30, device=device, dtype=dtype)
                ec = define_expected(
                    [[False, False, False], [True, True, True]], invert=invert
                )
                c = self._run_isin(path, a, b, invert=invert, assume_unique=unique)
                self.assertEqual(c, ec)

    @dtypes(*floating_types_and(torch.half, torch.bfloat16))
    @parametrize("invert", [False, True])
    @parametrize("path", ["default", "sorting"])
    def test_isin_nan(self, device, dtype, invert, path):
        elements = torch.tensor([1.0, nan, 2.0, 5.0], device=device, dtype=dtype)
        cases = [
            ([nan, 1.0, 2.0], [True, False, True, False]),
            ([nan] * 200 + [1.0, 2.0], [True, False, True, False]),
            ([nan] * 200, [False] * 4),
        ]
        for test_values, expected_values in cases:
            test_elements = torch.tensor(test_values, device=device, dtype=dtype)
            expected = torch.tensor(expected_values, device=device)
            if invert:
                expected = expected.logical_not()
            actual = self._run_isin(path, elements, test_elements, invert=invert)
            self.assertEqual(actual, expected)

    @parametrize("path", ["default", "sorting"])
    def test_isin_different_dtypes(self, device, path):
        supported_types = all_types() if device == "cpu" else all_types_and(torch.half)
        for assume_unique in [False, True]:
            for dtype1, dtype2 in product(supported_types, supported_types):
                a = torch.tensor([1, 2, 3], device=device, dtype=dtype1)
                b = torch.tensor([3, 4, 5], device=device, dtype=dtype2)
                ec = torch.tensor([False, False, True], device=device)
                c = self._run_isin(path, a, b, assume_unique=assume_unique)
                self.assertEqual(c, ec)

    @onlyAccelerator
    @dtypes(*all_types())
    def test_isin_different_devices(self, device, dtype):
        a = torch.arange(6, device=device, dtype=dtype).reshape([2, 3])
        b = torch.arange(3, 30, device="cpu", dtype=dtype)
        with self.assertRaises(RuntimeError):
            torch.isin(a, b)

        c = torch.arange(6, device="cpu", dtype=dtype).reshape([2, 3])
        d = torch.arange(3, 30, device=device, dtype=dtype)
        with self.assertRaises(RuntimeError):
            torch.isin(c, d)

    @dtypes(*integral_types())
    def test_sort_overflow(self, device, dtype):
        "Regression test for https://github.com/pytorch/pytorch/issues/111189"
        prev_num_threads = torch.get_num_threads()
        try:
            low = 0 if dtype == torch.uint8 else -1
            x = torch.full((32768,), low, dtype=dtype, device=device)
            x[:100] = torch.iinfo(x.dtype).max
            torch.set_num_threads(1)
            uv = x.sort().values.unique()
            self.assertEqual(uv.size(0), 2)
        finally:
            torch.set_num_threads(prev_num_threads)


class TestSortAndSelectCPU(SortTestHelpers, TestCase):
    hw_classification = HardwareClassification.CPU

    # TODO: consolidate with test_sort_discontiguous once slowTest supports
    # device/accelerator-level granularity.
    @slowTest  # this test is slow on CPU, but not on CUDA
    @dtypes(torch.float32)
    def test_sort_discontiguous_slow(self, device, dtype):
        self._test_sort_discontiguous(device, dtype)

    def _check_sort_1d(self, orig, vals, idxs, descending, stable):
        # Values/indices/ordering (NaN-tolerant); unsqueeze to a batch of 1.
        self.assertIsOrdered(
            "descending" if descending else "ascending",
            orig.unsqueeze(0),
            vals.unsqueeze(0),
            idxs.unsqueeze(0),
            "1d parallel",
        )
        # assertIsOrdered doesn't check NaN/zero sign fidelity against orig.
        self.assertEqual(torch.signbit(vals), torch.signbit(orig[idxs]))

        if not stable:
            return
        is_nan = vals.isnan()
        # Equal elements (incl. -0.0/0.0 and NaN/NaN) must keep their order.
        equal = (vals[:-1] == vals[1:]) | (is_nan[:-1] & is_nan[1:])
        self.assertTrue(torch.all(idxs[:-1][equal] < idxs[1:][equal]))

    @slowTest  # this test is slow on CPU
    @dtypes(*all_types_and(torch.half, torch.bfloat16))
    @parametrize("descending", [False, True])
    @parametrize("stable", [False, True])
    def test_sort_1d_parallel(self, device, dtype, descending, stable):
        # Large enough that the kernel takes its parallel path.
        size = 100000
        if dtype.is_floating_point:
            tensor = torch.randint(
                low=-128, high=127, size=(size,), device=device, dtype=torch.int8
            ).to(dtype)
            # Values random data won't produce but the fast paths must handle.
            specials = torch.tensor(
                [nan, -nan, 0.0, -0.0, float("inf"), -float("inf")],
                device=device,
                dtype=dtype,
            )
            tensor[: len(specials)] = specials
            tensor[size // 2 : size // 2 + len(specials)] = specials
        else:
            low = 0 if dtype == torch.uint8 else -128
            tensor = torch.randint(
                low=low, high=127, size=(size,), device=device, dtype=dtype
            )

        vals, idxs = torch.sort(tensor, descending=descending, stable=stable)
        self._check_sort_1d(tensor, vals, idxs, descending, stable)

    @parametrize("path", ["default", "sorting"])
    def test_isin_dispatch(self, device, path):
        self._check_isin_path(device, path)


class TestSortAndSelectCUDA(SortTestHelpers, TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_topk_noncontiguous_gpu(self, device):
        # test different topk paths on cuda
        single_block_t = torch.randn(20, device=device)[::2]
        multi_block_t = torch.randn(20000, device=device)[::2]
        sort_t = torch.randn(200000, device=device)[::2]
        for t in (single_block_t, multi_block_t, sort_t):
            for k in (5, 2000, 10000):
                if k >= t.shape[0]:
                    continue
                top1, idx1 = t.topk(k)
                top2, idx2 = t.contiguous().topk(k)
                self.assertEqual(top1, top2)
                self.assertEqual(idx1, idx2)

    @dtypes(torch.float32, torch.bfloat16, torch.float16)
    def test_topk_many_slices_up_to_512(self, device, dtype):
        # More than 4000 slices of 400 to 512 elements take the multi-block radix select, and
        # on gfx1250 the warp sort, which selects and orders as the radix select does: radix-key
        # order (+0.0 above -0.0, NaN above everything), unsorted output in gather order.
        # Values include ties, -0.0 next to +0.0, NaN and denormals.
        def check(actual, expected, msg):
            self.assertEqual(actual, expected, atol=0, rtol=0, equal_nan=True, msg=msg)

        def radix_key(x):
            bits = 32 if x.dtype == torch.float32 else 16
            mask = (1 << bits) - 1
            int_dtype = torch.int32 if bits == 32 else torch.int16
            b = x.view(int_dtype).to(torch.int64) & mask
            sign = b >> (bits - 1)
            key = torch.where(sign == 1, b ^ mask, b ^ (1 << (bits - 1)))
            return torch.where(torch.isnan(x), mask, key), mask

        shapes = [(4097, 400), (4001, 511), (4097, 512)]
        kinds = ("randn", "ties", "zeros_nan", "signed_zeros", "denormals")
        for (rows, cols), kind in product(shapes, kinds):
            if kind == "randn":
                x = torch.randn(rows, cols, device=device, dtype=dtype)
            elif kind == "denormals":
                tiny = torch.finfo(dtype).tiny / 4
                ints = torch.randint(-3, 4, (rows, cols)).double()
                x = (ints * tiny).to(dtype).to(device)
            elif kind == "signed_zeros":
                # -1.0, -0.0 and +0.0, so that the k-th value of the largest is a zero.
                x = torch.randint(-1, 1, (rows, cols), device=device).to(dtype)
                flip = (x == 0) & (torch.rand(rows, cols, device=device) < 0.5)
                x = torch.where(flip, -x, x)
            else:
                x = torch.randint(-2, 3, (rows, cols), device=device).to(dtype)
                if kind == "zeros_nan":
                    x = torch.where(torch.rand(rows, cols, device=device) < 0.5, -x, x)
                    x[torch.rand(rows, cols, device=device) < 0.05] = nan
            for largest in (True, False):
                if kind == "signed_zeros" and not largest:
                    # +1.0, -0.0 and +0.0: the k-th value of the smallest is a zero.
                    x = -x
                x_cpu = x.cpu()
                key, mask = radix_key(x_cpu)
                if not largest:
                    key = mask - key
                pos = torch.arange(cols)
                sort_key = key * (cols + 1) + (cols - pos)
                ranked_all = torch.argsort(sort_key, dim=1, descending=True)
                for k in (1, 2, 16, 17, 50, 400):
                    ranked = ranked_all[:, :k]
                    sel_key = key.gather(1, ranked)
                    tie = sel_key == sel_key[:, -1:]
                    tie_key = tie.to(torch.int64) * (cols + 1) + ranked
                    expected_idx = ranked.gather(1, torch.argsort(tie_key, dim=1))
                    for sorted_, transposed in product((False, True), (False, True)):
                        msg = f"{rows=} {cols=} {kind=} {k=} {largest=} {sorted_=} {transposed=}"
                        kw = dict(largest=largest, sorted=sorted_)
                        if transposed:
                            values, idx = torch.topk(x.t().contiguous(), k, dim=0, **kw)
                            values, idx = values.t(), idx.t()
                        else:
                            values, idx = torch.topk(x, k, **kw)
                        check(values, x.gather(1, idx), msg)
                        if sorted_:
                            actual = idx.cpu().sort().values
                            expected = expected_idx.sort().values
                            self.assertEqual(actual, expected, msg=msg)
                        else:
                            self.assertEqual(idx.cpu(), expected_idx, msg=msg)

    @dtypes(torch.float32, torch.bfloat16, torch.float16)
    def test_topk_short_slices(self, device, dtype):
        # Many short slices (on gfx1250 the wave select for k <= 16). Values include
        # ties, -0.0 next to +0.0, NaN and denormals. Slices of up to 256 elements take the warp sort
        # on ROCm 7.0 and later: GTOp/LTOp order (-0.0 == +0.0, NaN above everything), sorted output.
        # Elsewhere the radix select: radix-key order (+0.0 above -0.0), gather order.
        def check(actual, expected, msg):
            self.assertEqual(actual, expected, atol=0, rtol=0, equal_nan=True, msg=msg)

        def radix_key(x):
            bits = 32 if x.dtype == torch.float32 else 16
            mask = (1 << bits) - 1
            int_dtype = torch.int32 if bits == 32 else torch.int16
            b = x.view(int_dtype).to(torch.int64) & mask
            sign = b >> (bits - 1)
            key = torch.where(sign == 1, b ^ mask, b ^ (1 << (bits - 1)))
            return torch.where(torch.isnan(x), mask, key), mask

        # Around the gfx1250 wave select's gates: 512 slices, slices of 4096 elements, the
        # largest k for slices of up to 64, 128 and 256 elements, and the slice count that
        # slices above 256 elements need for k > 8.
        shapes = [(1000, 64), (1000, 65), (1000, 128), (1000, 129), (4097, 256)]
        shapes += [(777, 300), (2304, 300), (4097, 512), (512, 4096), (511, 2048)]
        shapes += [(600, 4097), (9, 2000)]
        kinds = ("randn", "ties", "zeros_nan", "signed_zeros", "denormals")
        hip = torch.version.hip
        hip_version = tuple(int(v) for v in hip.split(".")[:2]) if hip else (0, 0)
        for (rows, cols), kind in product(shapes, kinds):
            warp_sort = hip_version >= (7, 0) and cols <= 256
            if kind == "denormals" and warp_sort:
                # GTOp/LTOp compare floats, which the build may flush to zero.
                continue
            if kind == "randn":
                x = torch.randn(rows, cols, device=device, dtype=dtype)
            elif kind == "denormals":
                tiny = torch.finfo(dtype).tiny / 4
                ints = torch.randint(-3, 4, (rows, cols)).double()
                x = (ints * tiny).to(dtype).to(device)
            elif kind == "signed_zeros":
                # -1.0, -0.0 and +0.0, so that the k-th value of the largest is a zero.
                x = torch.randint(-1, 1, (rows, cols), device=device).to(dtype)
                flip = (x == 0) & (torch.rand(rows, cols, device=device) < 0.5)
                x = torch.where(flip, -x, x)
            else:
                x = torch.randint(-2, 3, (rows, cols), device=device).to(dtype)
                if kind == "zeros_nan":
                    x = torch.where(torch.rand(rows, cols, device=device) < 0.5, -x, x)
                    if not warp_sort:
                        x[torch.rand(rows, cols, device=device) < 0.05] = nan
            for largest in (True, False):
                if kind == "signed_zeros" and not largest:
                    # +1.0, -0.0 and +0.0: the k-th value of the smallest is a zero.
                    x = -x
                x_cpu = x.cpu()
                key, mask = radix_key(x_cpu)
                if warp_sort:
                    zero_key = radix_key(torch.zeros_like(x_cpu))[0]
                    key = torch.where(x_cpu == 0, zero_key, key)
                if not largest:
                    key = mask - key
                pos = torch.arange(cols)
                sort_key = key * (cols + 1) + (cols - pos)
                ranked_all = torch.argsort(sort_key, dim=1, descending=True)
                for k in (1, 2, 3, 4, 5, 8, 9, 12, 13, 16, 20, 50):
                    ranked = ranked_all[:, :k]
                    if warp_sort:
                        expected_idx = ranked
                    else:
                        sel_key = key.gather(1, ranked)
                        tie = sel_key == sel_key[:, -1:]
                        tie_key = tie.to(torch.int64) * (cols + 1) + ranked
                        expected_idx = ranked.gather(1, torch.argsort(tie_key, dim=1))
                    for sorted_, transposed in product((False, True), (False, True)):
                        msg = f"{rows=} {cols=} {kind=} {k=} {largest=} {sorted_=} {transposed=}"
                        kw = dict(largest=largest, sorted=sorted_)
                        if transposed:
                            values, idx = torch.topk(x.t().contiguous(), k, dim=0, **kw)
                            values, idx = values.t(), idx.t()
                        else:
                            values, idx = torch.topk(x, k, **kw)
                        check(values, x.gather(1, idx), msg)
                        if sorted_:
                            actual = idx.cpu().sort().values
                            expected = expected_idx.sort().values
                            self.assertEqual(actual, expected, msg=msg)
                        else:
                            self.assertEqual(idx.cpu(), expected_idx, msg=msg)

    @dtypes(torch.bfloat16, torch.float32)
    def test_topk_long_slices(self, device, dtype):
        # Long slices take the multi-block radix select. Each thread counts
        # several items per radix pass there, which on gfx1250 selects the
        # lane-private digit counts (4 to 7 items per thread on the many-slice
        # shapes). Few distinct values force many ties.
        shapes = [(64, 307200, 240), (16, 81920, 20), (2000, 1024, 50), (900, 1800, 17)]
        self._test_topk_multiblock_gather(device, dtype, shapes, (None, 1000))

    def _test_topk_multiblock_gather(self, device, dtype, shapes, highs):
        def check(actual, expected, msg):
            self.assertEqual(actual, expected, atol=0, rtol=0, msg=msg)

        for (rows, cols, k), high in product(shapes, highs):
            if high is None:
                x = torch.randn(rows, cols, device=device, dtype=dtype)
            else:
                x = torch.randint(0, high, (rows, cols), device=device).to(dtype)
            x_cpu = x.cpu()
            shape_msg = f"{rows=} {cols=} {k=} {high=}"
            # The same slices with a non-unit stride, and starting one element past an aligned address.
            layouts = {"contiguous": x}
            if rows != 81:
                layouts["transposed"] = x.t().contiguous()
                flat = torch.empty(rows * cols + 1, device=device, dtype=dtype)
                misaligned = flat[1:].view(rows, cols)
                layouts["misaligned"] = misaligned.copy_(x)
            for largest in (True, False):
                expected_values = x_cpu.topk(k, largest=largest).values
                kth = expected_values[:, -1:]
                expected_idx = _topk_gather_order(x_cpu, kth, k, largest)
                for sorted_, (layout, inp) in product((True, False), layouts.items()):
                    msg = f"{shape_msg} {largest=} {sorted_=} {layout=}"
                    kw = dict(largest=largest, sorted=sorted_)
                    if layout == "transposed":
                        values, idx = torch.topk(inp, k, dim=0, **kw)
                        values, idx = values.t(), idx.t()
                    else:
                        values, idx = torch.topk(inp, k, **kw)
                    check(values, x.gather(1, idx), msg)
                    if sorted_:
                        check(values.cpu(), expected_values, msg)
                        actual = idx.cpu().sort().values
                        expected = expected_idx.sort().values
                        self.assertEqual(actual, expected, msg=msg)
                    else:
                        self.assertEqual(idx.cpu(), expected_idx, msg=msg)

    @dtypes(torch.float16, torch.bfloat16, torch.float64)
    def test_topk_multiblock_gather(self, device, dtype):
        # Long slices take the multi-block radix select, whose last pass writes each block's
        # selected items at their rank in index order. A block reads rows of BLOCK_THREADS
        # (256) consecutive items, one item per thread per row, so on gfx1250 each wave ranks a
        # 32-item strip of every row. Rows are cut from the [81, 1216039] k=100 and
        # [730, 150780] k=2500 cases; (3, 100003) ends partway through a row and through a
        # wave's strip of it. Few distinct values put more items at the k-th value than fit in k.
        shapes = [(8, 1216039, 100), (64, 150780, 2500), (3, 100003, 777)]
        self._test_topk_multiblock_gather(device, dtype, shapes, (None, 4))

    @serialTest()
    @largeTensorTest("4GB", "cpu")
    @dtypes(torch.float16)
    def test_topk_multiblock_gather_full(self, device, dtype):
        # The full [81, 1216039] k=100 case: blocks hold the most rows a block allows
        # (MAX_ITEMS_PER_THREAD). The CPU reference needs about 2 GB.
        self._test_topk_multiblock_gather(device, dtype, [(81, 1216039, 100)], (None,))

    @dtypes(torch.bfloat16, torch.float16, torch.float32)
    def test_topk_deterministic_ties(self, device, dtype):
        # Single-block topk on ROCm once ordered tied values by warp arrival (#196177).
        # Slices longer than the block take the multi-round gather; few values force many ties.
        for (rows, cols), high in product(
            ((256, 257), (4097, 512), (256, 1024), (8, 3000), (8, 4097)), (4, 1000)
        ):
            x = torch.randint(0, high, (rows, cols), device=device).to(dtype)
            x_cpu = x.cpu()
            for k, largest, sorted_ in product((8, 300), (True, False), (True, False)):
                if k > cols:
                    continue
                msg = f"{rows=} {cols=} {high=} {k=} {largest=} {sorted_=}"
                values, idx = torch.topk(x, k, largest=largest, sorted=sorted_)
                self.assertEqual(values, x.gather(1, idx), atol=0, rtol=0, msg=msg)
                if sorted_:
                    expected = x_cpu.topk(k, largest=largest).values
                    self.assertEqual(values.cpu(), expected, atol=0, rtol=0, msg=msg)
                for _ in range(10):
                    rerun = torch.topk(x, k, largest=largest, sorted=sorted_)[1]
                    self.assertEqual(rerun, idx, msg=msg)
                # Same slices with a non-unit stride within the slice.
                xt = x.t().contiguous()
                idx_t = torch.topk(xt, k, dim=0, largest=largest, sorted=sorted_)[1]
                self.assertEqual(idx_t.t(), idx, msg=msg)
                if not sorted_:
                    kth = x_cpu.topk(k, largest=largest).values[:, -1:]
                    expected = _topk_gather_order(x_cpu, kth, k, largest)
                    self.assertEqual(idx.cpu(), expected, msg=msg)

    @dtypes(
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.half,
        torch.bfloat16,
        torch.float,
    )
    def test_select_ties_at_dtype_extremes(self, device, dtype):
        # Covers the steps of the ROCm register-path select (see the note in SortingRadixSelect.cuh). Its
        # reductions answer with a key and leave the all-ones key (NaN for floating types, the maximum for
        # integers) to the radix walk, so ties at the extremes near the selected rank must give exact values.
        if dtype.is_floating_point:
            lo, hi = float("-inf"), float("inf")
            tie_values = (lo, hi, float("nan"))
        else:
            lo, hi = torch.iinfo(dtype).min, torch.iinfo(dtype).max
            tie_values = (lo, hi)

        def check_topk(x_dev, x, k, msg, dim=1):
            # Compared unsorted (sorted on the CPU) so that GPU sort behavior for NaN does not enter.
            for largest in (True, False):
                got = torch.topk(x_dev, k, dim, largest, sorted=False).values
                want = torch.topk(x, k, dim, largest).values
                self.assertEqual(
                    got.cpu().sort(dim=dim).values,
                    want.sort(dim=dim).values,
                    atol=0,
                    rtol=0,
                    msg=f"{msg} {largest=}",
                )

        g = torch.Generator().manual_seed(0)
        # Slice lengths at each register-path size of a 1024-thread block (rows per thread 1, 4, 10, 14 and,
        # on GFX9, 20); k = 1 and n take the max reduction, k <= 16 from either end the small-k threshold, the
        # rest the radix walk.
        for n in (1023, 1024, 4096, 4097, 10241, 14336, 20480):
            if dtype.is_floating_point:
                x = torch.randn(3, n, generator=g).to(dtype)
            else:
                x = torch.randint(
                    max(lo, -1000), min(hi, 1000), (3, n), generator=g
                ).to(dtype)
            for value in tie_values:
                y = x.clone()
                y[:, torch.randperm(n, generator=g)[:5]] = value
                y_dev = y.to(device)
                # k near n with five tied extremes selects the extreme itself through the small-k path.
                for k in (1, 2, 16, 17, n - 16, n - 15, n - 4, n - 3, n - 1, n):
                    msg = f"{n=} {value=} {k=}"
                    self.assertEqual(
                        torch.kthvalue(y_dev, k, dim=1).values,
                        torch.kthvalue(y, k, dim=1).values,
                        atol=0,
                        rtol=0,
                        msg=msg,
                    )
                    # topk on 3 slices this long takes the multi-block path instead.
                    if n < 20000:
                        check_topk(y_dev, y, k, msg)
                for op in (torch.median, torch.nanmedian):
                    self.assertEqual(
                        op(y_dev, dim=1).values,
                        op(y, dim=1).values,
                        atol=0,
                        rtol=0,
                        msg=f"{op.__name__} {n=} {value=}",
                    )
        # Few distinct values overflow the small-k candidate buffer, so the radix walk decides.
        for n in (1000, 4000, 14336):
            x = torch.randint(0, 4, (3, n), generator=g).to(dtype)
            x_dev = x.to(device)
            for k in (2, 8, 16, n - 15, n - 7, n - 1):
                check_topk(x_dev, x, k, f"few values {n=} {k=}")
                self.assertEqual(
                    torch.kthvalue(x_dev, k, dim=1).values,
                    torch.kthvalue(x, k, dim=1).values,
                    atol=0,
                    rtol=0,
                    msg=f"few values {n=} {k=}",
                )
        # Strided slices (dim 0 of an (n, 3) tensor) load row by row instead of through loadChunks. Lengths
        # at rows per thread 4, 10 and REGS_MAX_E (20480 is past 14 * 1024, so the general path on wave32).
        for n in (4096, 4097, 10241, 20480):
            if dtype.is_floating_point:
                x = torch.randn(n, 3, generator=g).to(dtype)
            else:
                x = torch.randint(
                    max(lo, -1000), min(hi, 1000), (n, 3), generator=g
                ).to(dtype)
            for col, value in zip(range(3), tie_values * 2):
                x[torch.randperm(n, generator=g)[:5], col] = value
            x_dev = x.to(device)
            for k in (1, 2, 16, 17, n // 2, n - 16, n - 15, n):
                msg = f"strided {n=} {k=}"
                self.assertEqual(
                    torch.kthvalue(x_dev, k, dim=0).values,
                    torch.kthvalue(x, k, dim=0).values,
                    atol=0,
                    rtol=0,
                    msg=msg,
                )
                if n < 20000:
                    check_topk(x_dev, x, k, msg, dim=0)
            for op in (torch.median, torch.nanmedian):
                self.assertEqual(
                    op(x_dev, dim=0).values,
                    op(x, dim=0).values,
                    atol=0,
                    rtol=0,
                    msg=f"strided {op.__name__} {n=}",
                )
        # Step 3 ranks the `total` keys at or above T, the kEff-th largest wave maximum, by one of three
        # methods (total <= 16, <= 64, <= CAP), else the walk decides. CAP is 192 with 10 rows per thread on
        # wave64 and 160 on wave32. h distinct values in elements 0 to h - 1 (wave 0 in every load layout)
        # above c spread copies of 60 make T = 60 for kEff = 2, so total = h + c. Row 1 mirrors row 0, so
        # each end of the order takes step 3 in one row. (1-D slices this long take the sort path in topk.)
        n = 10240
        for h, c in [(16, 1)] + [(32, c) for c in (32, 33, 128, 129, 160, 161)]:
            x = torch.randint(0, 51, (n,), generator=g)
            x[:h] = torch.arange(92, 92 - h, -1)
            x[n - 1 - torch.arange(c) * ((n - h) // c)] = 60
            y = torch.stack((x, 100 - x)).to(dtype)
            y_dev = y.to(device)
            for k in (2, 16):
                msg = f"step 3 {h=} {c=} {k=}"
                check_topk(y_dev, y, k, msg)
                for kk in (k, n + 1 - k):
                    self.assertEqual(
                        torch.kthvalue(y_dev, kk, dim=1).values,
                        torch.kthvalue(y, kk, dim=1).values,
                        atol=0,
                        rtol=0,
                        msg=f"{msg} {kk=}",
                    )
        if dtype in (torch.uint8, torch.int8):
            # Seeded 8-bit input from randomized testing: ties at the maximum, with k = n - 15 reaching the
            # small-k threshold from the low end. 1-byte keys take the register path only on GFX9.
            n = 1024
            gen = torch.Generator().manual_seed(35)
            x = torch.randint(lo, hi, (n,), generator=gen)
            ties = torch.rand(n, generator=gen) < 0.003
            ties[torch.randint(0, n, (3,), generator=gen)] = True
            x[ties] = hi
            x = x.to(dtype)
            self.assertEqual(
                torch.topk(x.to(device), n - 15).values,
                torch.topk(x, n - 15).values,
                atol=0,
                rtol=0,
            )

    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @slowTest
    @largeTensorTest("170GB", "cpu")
    @largeTensorTest("72GB", "cuda")
    @parametrize("test_case", ["random", "identical"])
    def test_topk_large_k(self, device, dtype, test_case):
        """Test topk with k > 2^32 (integer overflow bug fix).

        Tests both random and edge case (all identical values) inputs.
        The edge case will force billions of elements to enter the same radix bin.

        Memory requirements (in float32 case):
        - GPU: ~72 GB (data ~16GB + values ~16GB + indices ~32GB + other ~8GB)
        - CPU: ~170 GB (indices copy ~32GB + torch.unique extra memory ~130GB + other ~8GB)
        """
        extra = random.randint(500, 2000)
        n = 2**32 + extra
        k = random.randint(2**32 + 100, n - 100)
        largest = random.choice([True, False])

        # check correctness chunkwise later to avoid OOM
        chunk_size = 100_000_000
        num_chunks = (k + chunk_size - 1) // chunk_size

        # pre-allocate GPU tensors
        data = torch.empty((1, n), device=device, dtype=dtype)
        gpu_values = torch.empty((1, k), device=device, dtype=dtype)
        gpu_indices = torch.empty((1, k), device=device, dtype=torch.long)
        gpu_chunk_values = torch.empty(chunk_size, device=device, dtype=dtype)

        # pre-allocate CPU tensors
        cpu_indices_copy = torch.empty(k, dtype=torch.long, device="cpu")

        random_constant = random.random()
        if test_case == "random":
            data.random_()
        else:
            data.fill_(random_constant)

        torch.topk(
            data, k, dim=1, largest=largest, sorted=False, out=(gpu_values, gpu_indices)
        )

        indices = gpu_indices
        values = gpu_values

        # all indices must be in valid range
        self.assertGreaterEqual(indices.min().item(), 0)
        self.assertLess(indices.max().item(), n)

        # all indices must be unique
        cpu_indices_copy.copy_(indices.squeeze(0))
        total_unique = torch.unique(cpu_indices_copy).numel()
        self.assertEqual(
            total_unique,
            k,
            lambda msg: f"{msg}\nDuplicates found in topk test: {k - total_unique}",
        )
        # for random case, values must match at returned indices (use pre-allocated tensor)
        if test_case == "random":
            for i in range(num_chunks):
                start = i * chunk_size
                end = min((i + 1) * chunk_size, k)
                chunk_size_actual = end - start

                chunk_indices = indices[0, start:end]
                chunk_values = values[0, start:end]

                actual_values = torch.index_select(
                    data[0], 0, chunk_indices, out=gpu_chunk_values[:chunk_size_actual]
                )
                self.assertEqual(
                    chunk_values,
                    actual_values,
                    msg=lambda msg: f"{msg}\nValue mismatch in chunk {i + 1}",
                )

        # for identical case, all values must equal to constant
        if test_case == "identical":
            # use .all() instead of self.assertEqualBroadcasting because the latter
            # allocates a full-size tensor with the same size as values, causing OOM
            self.assertEqual(
                (values == random_constant).all().item(),
                True,
                "Values not equal to random constant",
            )

    @slowTest
    @largeTensorTest("60GB", "cuda")
    def test_sort_slice_larger_than_int_max(self, device):
        """Sorting a dimension longer than INT_MAX.

        The sort path used to reject this outright, and behind the rejection it
        sized its batches and filled its initial indices in 32 bits. int8 keeps
        the keys cheap; the int64 indices dominate the footprint.
        """
        n = 2**31 + 2
        data = torch.empty(n, device=device, dtype=torch.int8)
        data.random_(-128, 128)

        values, indices = torch.sort(data)

        non_decreasing = torch.all(values[1:] >= values[:-1]).item()
        self.assertTrue(non_decreasing, "sorted output is not non-decreasing")
        # the initial indices used to be filled by a kernel taking `int numel`,
        # which goes negative here so the fill wrote nothing at all and left the
        # buffer uninitialized. Only the full permutation has this sum.
        self.assertEqual(indices.sum().item(), n * (n - 1) // 2)
        # spot-check past INT_MAX rather than gathering all n indices
        tail = slice(n - 1024, n)
        self.assertEqual(data[indices[tail]], values[tail])

    @slowTest
    @dtypes(torch.int8, torch.bfloat16)
    @largeTensorTest("88GB", "cuda")
    def test_topk_large_k_sorted(self, device, dtype):
        """topk(sorted=True) with k > INT_MAX.

        sorted=True is topk's default, so this is the path a caller reaches
        without asking for anything unusual. Ordering the selected values goes
        through the same sort that could not handle more than INT_MAX elements,
        which made the default fail on inputs topk itself handles. bfloat16 also
        covers should_use_sort, which only routes the half types into the ROCm
        full-sort fallback.
        """
        n = 2**31 + 2
        # k has to clear INT_MAX for the ordering step to be the one under test,
        # which at this n leaves the selection itself trivial. Non-trivial
        # selection above INT_MAX is already covered by test_topk_large_k.
        k = 2**31 + 1
        data = torch.empty(n, device=device, dtype=dtype)
        data.random_(-128, 128)

        values, indices = torch.topk(data, k, sorted=True)

        self.assertEqual(values.numel(), k)
        non_increasing = torch.all(values[1:] <= values[:-1]).item()
        self.assertTrue(non_increasing, "topk output is not non-increasing")
        # spot-check past INT_MAX rather than gathering all k indices
        tail = slice(k - 1024, k)
        self.assertEqual(data[indices[tail]], values[tail])

    @parametrize("path", ["default", "sorting"])
    def test_isin_dispatch(self, device, path):
        self._check_isin_path(device, path)


instantiate_device_type_tests(TestSortAndSelectDevice, globals(), allow_xpu=True)
instantiate_device_type_tests(TestSortAndSelectCPU, globals(), only_for="cpu")
instantiate_device_type_tests(TestSortAndSelectCUDA, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
