# Owner(s): ["module: dsl-native-ops"]
# Smoke-test K0 compilation and dispatch on non-adjacent reduced axes, which have no
# column view and so force the general path. Override OpInfo suites provide full
# numerical coverage.

import contextlib
import itertools
import os
import pathlib
import re
import sys
import unittest
from unittest import mock

import torch
from torch.testing._internal.common_cuda import SM90OrLater, TEST_CUDA
from torch.testing._internal.common_device_type import largeTensorTest
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    serialTest,
    TEST_CUTEDSL,
    TestCase,
)


# Guard before importing cutlass-dependent kernels to avoid collection errors.
if not TEST_CUTEDSL:
    sys.stderr.write("CuTeDSL not available\n")
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("CuTeDSL not available")

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from torch._native.cutedsl import hw_caps as _hw, launch as _L
from torch._native.cutedsl.plan_cache import cached_plan, LRUCache
from torch._native.ops import reductions
from torch._native.ops.reductions import (
    kernel_coltile as ct,
    kernel_general as kg,
    kernel_rowtile as rt,
    kernel_xcta as xc,
    tile,
    traits as T,
)


def _plan_tags(trait_key):
    return {key[0][1] for key in kg._PLAN if len(key[0]) > 2 and key[0][2] == trait_key}


def _route_tags(trait_key):
    """The tags of every plan trait_key's calls launched, from all reduction kernels."""
    tags = _plan_tags(trait_key)
    for cache in (rt._CACHE, ct._CACHE, xc._PLAN):
        tags |= {key[0] for key in cache if key[1] == trait_key}
    return tags


@contextlib.contextmanager
def _replays_only(test):
    """Empty the plan caches around the body and check that it left them empty. Replays
    read none of them, while every full-path launch refills the cache it launches from."""
    caches = (kg._PLAN, rt._CACHE, ct._CACHE, xc._PLAN, xc._GEOM)
    saved = [list(cache.items()) for cache in caches]
    for cache in caches:
        cache.clear()
    try:
        yield
        test.assertEqual([len(cache) for cache in caches], [0] * len(caches))
    finally:
        for cache, items in zip(caches, saved, strict=True):
            for key, value in items:
                cache[key] = value


class _DecodeProbe:
    def __init__(self, native_div):
        self.native_div = native_div

    @cute.jit
    def __call__(self, out, exts, strides, linear, stream):
        divs = (
            exts
            if cutlass.const_expr(self.native_div)
            else [cute.FastDivmodDivisorV2(e) for e in exts]
        )
        self.kernel(out, divs, strides, linear).launch(
            grid=[1, 1, 1], block=[1, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, out, divs, strides, linear):
        out[0] = tile._decode_offset(
            linear,
            divs,
            strides,
            cutlass.const_expr(2),
            cutlass.const_expr(self.native_div),
        )


@unittest.skipUnless(TEST_CUDA, "CUDA required")
@unittest.skipUnless(SM90OrLater, "Hopper+ required")
class TestKernelGeneral(TestCase):
    def setUp(self):
        super().setUp()
        # Reruns share the process; dropping earlier recordings makes each key record again.
        kg._REPLAYS.clear()

    @unittest.skipIf(
        torch.cuda.device_count() < 2 or torch.cuda.get_device_capability(1)[0] < 9,
        "requires a second Hopper+ CUDA device",
    )
    def test_plans_key_and_require_the_current_device(self):
        trait = T.SumOps(acc=cutlass.Float32)
        x = torch.randn(8, 16, 32, device="cuda:1")
        before = (set(kg._PLAN), set(kg._COMPILE_CACHE))
        with torch.cuda.device(0):
            with self.assertRaisesRegex(AssertionError, "is current"):
                kg.reduce_dim(trait, "bydevice", x, [0, 2], torch.float32)
        self.assertEqual((set(kg._PLAN), set(kg._COMPILE_CACHE)), before)
        with torch.cuda.device(1):
            got = kg.reduce_dim(trait, "bydevice", x, [0, 2], torch.float32)
        self.assertEqual(got, x.double().sum((0, 2)).float(), atol=1e-4, rtol=1e-5)
        # Neither a row nor a column layout, so every route uses _launch, which keys
        # plans with the device index first.
        keys = [k[0] for k in kg._PLAN if k[0][2] == "bydevice"]
        self.assertTrue(keys)
        self.assertEqual({k[0] for k in keys}, {1})

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_reduce_dim_general_path(self):
        # Non-adjacent reduced axes have no column view, so the general kernel serves them.
        x = torch.randn(8, 16, 16, device="cuda")
        out = kg.reduce_dim(
            T.SumOps(acc=cutlass.Float32), "general_smoke", x, [0, 2], torch.float32
        )
        self.assertEqual(_plan_tags("general_smoke"), {"reduce"})
        with torch.backends.python_native.cutedsl.disabled():
            want = x.sum(dim=(0, 2))
        torch.testing.assert_close(out, want, atol=1e-2, rtol=1e-2)

    def test_extent_one_reduced_axis(self):
        # TensorIterator coalesces away the reduced run; the kernel must fold one value.
        x = torch.randn(4, 1, 5, device="cuda")
        out = torch.empty(4, 5, device="cuda")
        red, kept = kg._ti_pairs(x, kg._probe(x, {1}))
        op = kg.ReduceBlock(
            T.SumOps(acc=cutlass.Float32),
            count=1,
            num_o=out.numel(),
            red_pairs=red,
            kept_pairs=kept,
        )
        self.assertEqual(op.npairs_red, 0)
        kg._launch(op, ("unit_red", "unit_red"), [kg._flat(x)], [out.reshape(-1)])
        with torch.backends.python_native.cutedsl.disabled():
            want = x.sum(dim=1)
        self.assertEqual(out, want)

    def test_wide_geometry_runs_kernel(self):
        trait = T.SumOps(acc=cutlass.Float32)

        # Exercise Int64 count arithmetic without allocating or reducing 2**31 elements;
        # the limit gives every lane several grid-stride steps.
        x = torch.arange(65536, dtype=torch.float32, device="cuda")
        out = torch.empty(1, device="cuda")
        wide_count = kg.ReduceBlock(
            trait,
            count=2**31,
            num_o=1,
            red_pairs=((65536, 1), (32768, 65536)),
            kept_pairs=(),
            flat_tail=True,
            limit=4096,
        )
        kg._launch(wide_count, ("wide", "wide_count"), [x], [out])
        with torch.backends.python_native.cutedsl.disabled():
            want = x[:4096].sum().reshape(1)
        self.assertEqual(out, want, atol=0, rtol=0)

        # Lower only the selection and grid limits to run the real wide-output split.
        # 7 outputs on a 3-wide grid leave two dead slots, which must not store.
        x = torch.arange(7, dtype=torch.float32, device="cuda")
        out = torch.full((9,), -1.0, device="cuda")
        with (
            mock.patch.object(kg, "_INT32_LIMIT", 4),
            mock.patch.object(kg, "_GRID_X_MAX", 3),
        ):
            wide_output = kg.ReduceBlock(
                trait, count=1, num_o=7, red_pairs=(), kept_pairs=((7, 1),)
            )
            kg._launch(wide_output, ("wide", "wide_output"), [x], [out[:7]])
        self.assertEqual(out[:7], x)
        self.assertEqual(out[7:], torch.full((2,), -1.0, device="cuda"))

    @serialTest()
    @largeTensorTest("24GB", device="cuda")
    def test_wide_outputs_store_every_output(self):
        """Bound 2^31 outputs by the output's full 64-bit size: a 64-bit extent's
        shape[0] reads back as Int32 and wraps negative, which stored nothing."""
        x = torch.ones(2**31, 2, device="cuda", dtype=torch.float16)
        out = torch.full((2**31,), -1.0, device="cuda")
        red, kept = ((2, 1),), ((2**31, 2),)
        trait = T.SumOps(acc=cutlass.Float32)
        op = kg.ReduceBlock(trait, count=2, num_o=2**31, red_pairs=red, kept_pairs=kept)
        kg._launch(op, ("wide", "wide_outputs"), [kg._flat(x)], [out])
        with torch.backends.python_native.cutedsl.disabled():
            lo, hi = out.aminmax()
        self.assertEqual((lo.item(), hi.item()), (2.0, 2.0))

    def test_two_stage_row_ragged_split(self):
        # A prime row requires ragged stage-1 chunks that stop at row boundaries.
        x = torch.randn(8, 65537, device="cuda")
        (out,) = kg._two_stage_row(
            T.SumOps(acc=cutlass.Float32), "smoke_rag", x, [torch.float32], 1
        )
        with torch.backends.python_native.cutedsl.disabled():
            want = x.sum(dim=1)
        torch.testing.assert_close(out, want, atol=1e-1, rtol=1e-3)

    def test_two_stage_row_index_is_global(self):
        # Chunk-local reductions must report global columns and preserve first-wins ties.
        x = torch.zeros(8, 65537, device="cuda")
        x[:, 40000] = 1.0
        x[:, 50000] = 1.0  # tie with the above -> the lower column must win
        (idx,) = kg._two_stage_row(
            T.ArgMaxOps(acc=cutlass.Float32), "smoke_ragidx", x, [torch.int32], 1
        )
        self.assertEqual(idx, torch.full((8,), 40000, device="cuda", dtype=torch.int32))

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_general_split_layouts_and_welford(self):
        """Split strided, offset, multi-run, and two-output reductions correctly."""
        base = torch.randn(4097, 9, 17, device="cuda")
        x = base[1::2]
        with torch.backends.python_native.cutedsl.disabled():
            expected_var, expected_mean = torch.var_mean(x, dim=0)
            expected_total = x.sum(dim=(0, 2))
        var, mean = kg.reduce_dim2(
            T.VarMeanOps(correction=1, acc=cutlass.Float32),
            "split_var_mean",
            x,
            [0],
            [torch.float32, torch.float32],
        )
        total = kg.reduce_dim(
            T.SumOps(acc=cutlass.Float32),
            "split_multi_run",
            x,
            [0, 2],
            torch.float32,
        )

        self.assertEqual(_plan_tags("split_var_mean"), {"gensplit1", "gensplit2"})
        self.assertEqual(_plan_tags("split_multi_run"), {"gensplit1", "gensplit2"})
        self.assertEqual(var, expected_var, atol=1e-5, rtol=1e-4)
        self.assertEqual(mean, expected_mean, atol=1e-5, rtol=1e-4)
        self.assertEqual(total, expected_total, atol=1e-3, rtol=1e-4)

        red, kept = kg._ti_pairs(x, kg._probe(x, {0, 2}))
        declined = kg._two_stage_general(
            T.ArgMaxOps(acc=cutlass.Float32),
            "split_index_decline",
            x,
            red,
            kept,
            num_o=x.shape[1],
            count=x.shape[0] * x.shape[2],
            out_dtypes=[torch.int32],
            nouts=1,
        )
        self.assertIsNone(declined)

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_broadcast_split_fp32_error_is_no_worse_than_aten(self):
        """Split a broadcast run with no more fp64-relative fp32 error than ATen, summed
        over a few seeds."""
        trait = T.SumOps(acc=cutlass.Float32)
        ours = aten = 0.0
        for seed in range(8):
            gen = torch.Generator("cuda").manual_seed(seed)
            x = torch.randn(8, 1, 257, device="cuda", generator=gen).expand(8, 33, 257)
            got = kg.reduce_dim(trait, "broadcast_split", x, [1, 2], torch.float32)
            with torch.backends.python_native.cutedsl.disabled():
                ref = x.sum((1, 2))
            want = x.double().sum((1, 2))
            ours += (got.double() - want).abs().mean().item()
            aten += (ref.double() - want).abs().mean().item()
        self.assertEqual(_plan_tags("broadcast_split"), {"gensplit1", "gensplit2"})
        self.assertLessEqual(ours, aten, f"CuTeDSL {ours:.3e} vs ATen {aten:.3e}")
        # At 132-148 SMs, 8 outputs split the 301 broadcast steps into 61 chunks of 5, the
        # last ragged.
        x = torch.randn(8, 1, 257, device="cuda").expand(8, 301, 257)
        got = kg.reduce_dim(trait, "broadcast_split_ragged", x, [1, 2], torch.float32)
        tags = _plan_tags("broadcast_split_ragged")
        self.assertEqual(tags, {"gensplit1", "gensplit2"})
        # The worst error over 32 seeds on B200 was 1.1e-3.
        self.assertEqual(got.double(), x.double().sum((1, 2)), atol=5e-3, rtol=0)

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_split_keys_the_accumulator(self):
        """Traits that differ only in accumulator share a trait_key without sharing kernels."""
        x = torch.randn(2, 65538, device="cuda")[:, ::2]
        kg.reduce_dim(T.SumOps(acc=cutlass.Float32), "split_acc", x, [1], torch.float32)
        trait = T.SumOps(acc=cutlass.Float64)
        got = kg.reduce_dim(trait, "split_acc", x, [1], torch.float64)
        self.assertEqual(got, x.double().sum(1), atol=1e-9, rtol=0)
        keys = {k[0] for k in kg._PLAN if k[0][1:3] == ("gensplit1", "split_acc")}
        self.assertEqual(len(keys), 2)

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_reduce_all2_route(self):
        """Route one-element two-output reductions through reduce_all2."""
        x = torch.randn(1, 65537, device="cuda")
        lo, hi = kg.reduce_dim2(
            T.AMinMaxOps(acc=cutlass.Float32),
            "reduce_all2",
            x,
            [1],
            [torch.float32, torch.float32],
        )
        self.assertEqual(_plan_tags("reduce_all2"), {"all1", "all2"})
        with torch.backends.python_native.cutedsl.disabled():
            expected_lo, expected_hi = torch.aminmax(x, dim=1)
        self.assertEqual(lo, expected_lo)
        self.assertEqual(hi, expected_hi)

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_reduce_all_grid_stride_index(self):
        """Carry global indices through both grid-stride stages for fp32 and fp64."""
        n = (1 << 20) + 3
        winner = 700000
        for dtype, acc in (
            (torch.float32, cutlass.Float32),
            (torch.float64, cutlass.Float64),
        ):
            x = torch.zeros(n, device="cuda", dtype=dtype)
            x[winner] = 1
            x[winner + 100000] = 1
            out = kg.reduce_all(
                T.ArgMaxOps(acc=acc),
                "grid_stride_index",
                x,
                torch.int32,
            )
            with self.subTest(dtype=dtype):
                self.assertEqual(out, winner)
        self.assertEqual(_plan_tags("grid_stride_index"), {"all1", "all2"})

    def test_noncontiguous_reduce_all_index_is_logical(self):
        """Report row-major logical indices for non-contiguous inputs."""
        x = torch.zeros(64, 128, device="cuda").t()
        x[0, 1] = 1
        out = kg.reduce_all(
            T.ArgMaxOps(acc=cutlass.Float32),
            "noncontiguous_index",
            x,
            torch.int32,
        )
        self.assertEqual(out, 1)

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_ti_row_and_column_views_take_the_fast_kernels(self):
        """TI views pitched, offset and channels-last layouts as rows or columns at a
        runtime pitch, so they run the row and column kernels, not the general decode."""
        trait = T.SumOps(acc=cutlass.Float32)
        base = torch.randn(256, 1032, device="cuda")
        cl = torch.randn(8, 64, 14, 14, device="cuda")
        cl = cl.contiguous(memory_format=torch.channels_last)
        cases = (
            ("pitched_rows", base[:, :1024], [1], rt._CACHE, "rowtile"),
            ("offset_rows", base[:, 8:], [1], rt._CACHE, "rowtile"),
            ("channels_last_c", cl, [1], rt._CACHE, "rowtile"),
            ("pitched_cols", base[:, :1024], [0], ct._CACHE, "coltile"),
            ("channels_last_nhw", cl, [0, 2, 3], ct._CACHE, "coltile"),
        )
        for name, x, dims, cache, tag in cases:
            with self.subTest(name):
                key = f"ti_view_{name}"
                got = kg.reduce_dim(trait, key, x, dims, torch.float32)
                want = x.double().sum(dims).float()
                self.assertEqual(got, want, atol=1e-4, rtol=1e-5)
                self.assertIn(tag, {k[0] for k in cache if k[1] == key})

    def test_overlapping_ti_views_keep_the_general_path(self):
        """Expanded rows and columns overlap: rows would pick TMA at a zero row stride and
        columns would lose the general split's broadcast rotation, so both decline."""
        trait = T.SumOps(acc=cutlass.Float32)
        t = torch.randn(64, device="cuda")
        for name, x, dim in (
            ("rows", t.expand(16384, 64), 1),
            ("cols", t.expand(4096, 64), 0),
        ):
            with self.subTest(name):
                key = f"ti_overlap_{name}"
                got = kg.reduce_dim(trait, key, x, [dim], torch.float32)
                self.assertEqual(got, x.double().sum(dim).float(), atol=1e-3, rtol=1e-5)
                self.assertFalse({k[1] for k in (*rt._CACHE, *ct._CACHE)} & {key})

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_dense_permuted_full_reduction_takes_the_reduce_all_route(self):
        """TI flattens a transposed full reduction to the storage's unit-stride run."""
        y = torch.randn(1024, 1024, device="cuda")
        trait, f32 = T.SumOps(acc=cutlass.Float32), torch.float32
        got = kg.reduce_dim(trait, "ti_flat_all", y.t(), [0, 1], f32)
        want = kg.reduce_all(trait, "ti_flat_all_ref", y, f32)
        self.assertEqual(got.view(torch.int32), want.view(torch.int32))
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(got, y.double().sum().float(), atol=1e-2, rtol=1e-5)
        # The flat run took reduce-all's cross-CTA split, not a general decode.
        self.assertTrue(any(k[1] == "ti_flat_all" for k in xc._PLAN))
        self.assertFalse(_plan_tags("ti_flat_all") & {"reduce", "gensplit1"})

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_split_index_is_relative_to_an_offset_view(self):
        """Split an offset view's strided run with a ragged last chunk; indices count
        from the view."""
        base = torch.randn(3, 2 * 100003 + 1, device="cuda")
        x = base[1:, 1::2]
        x[0, -1] = 100.0  # in the ragged last chunk
        x[1, 12345] = 100.0
        got = kg.reduce_dim(
            T.ArgMaxOps(acc=cutlass.Float32), "split_view_index", x, [1], torch.int32
        )
        self.assertEqual(_plan_tags("split_view_index"), {"gensplit1", "gensplit2"})
        with torch.backends.python_native.cutedsl.disabled():
            want = x.argmax(1)
        self.assertEqual(got, want.to(torch.int32))

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_grid_stride_reduce_all_of_a_sliced_input(self):
        """Grid-stride a prime-length slice; indices count from the slice."""
        x = torch.randn(1048583 + 3, device="cuda")[3:]
        x[-5] = 100.0
        total = kg.reduce_all(
            T.SumOps(acc=cutlass.Float32), "all_slice_sum", x, torch.float32
        )
        idx = kg.reduce_all(
            T.ArgMaxOps(acc=cutlass.Float32), "all_slice_index", x, torch.int32
        )
        self.assertEqual(_plan_tags("all_slice_sum"), {"all1", "all2"})
        self.assertEqual(_plan_tags("all_slice_index"), {"all1", "all2"})
        with torch.backends.python_native.cutedsl.disabled():
            want_total, want_idx = x.double().sum().float(), x.argmax()
        self.assertEqual(total, want_total, atol=1e-2, rtol=1e-5)
        self.assertEqual(idx, want_idx.to(torch.int32))

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_non_dense_full_reduction_splits(self):
        """Split a full reduction of a strided view, which has no kept pairs."""
        x = torch.randn(64, 4096, device="cuda")[:, ::2]
        got = kg.reduce_dim(
            T.SumOps(acc=cutlass.Float32), "split_non_dense_all", x, None, torch.float32
        )
        self.assertEqual(_plan_tags("split_non_dense_all"), {"gensplit1", "gensplit2"})
        with torch.backends.python_native.cutedsl.disabled():
            want = x.double().sum().float()
        self.assertEqual(got, want, atol=1e-3, rtol=1e-5)

    @largeTensorTest("24GB", device="cuda")
    def test_wide_rows_skip_the_row_kernels(self):
        """2^31 outputs or 2^31-element rows skip the fast row path, whose kernels need
        32-bit extents."""
        trait = T.SumOps(acc=cutlass.Float32)
        for key, shape, tags in (
            ("wide_rows_outputs", (2**31, 2), {"reduce"}),
            ("wide_rows_count", (2, 2**31), {"gensplit1", "gensplit2"}),
        ):
            with self.subTest(shape=shape):
                x = torch.ones(shape, device="cuda", dtype=torch.float16)
                got = kg.reduce_dim(trait, key, x, [1], torch.float32)
                self.assertEqual(_plan_tags(key), tags)
                with torch.backends.python_native.cutedsl.disabled():
                    lo, hi = got.aminmax()
                self.assertEqual(lo.item(), shape[1], atol=0, rtol=1e-4)
                self.assertEqual(hi.item(), shape[1], atol=0, rtol=1e-4)
                del x, got

    def test_norm2_tree_leaves_match_across_trees(self):
        """Round norm2 tree leaves alike in the row and indexed trees, whose row bits
        test_inner_tree_order pins."""
        dtypes = (
            (torch.float32, cutlass.Float32, torch.int32),
            (torch.float64, cutlass.Float64, torch.int64),
        )
        # N = 2000 plans one looped stage and N = 100003 a two-stage split.
        shapes = ((64, 2000, ("",)), (8, 100003, ("1", "2")))
        for (dtype, acc, bits), (m, n, stages) in itertools.product(dtypes, shapes):
            with self.subTest(dtype=dtype, n=n):
                x = torch.randn(m, 2 * n, device="cuda", dtype=dtype)[:, ::2]
                trait, kw = T.NormOps(2, acc=acc), {"order": "inner_tree"}
                key = f"norm2_{dtype}_{n}"
                row_key, idx_key = f"{key}_rows", f"{key}_indexed"
                rows = kg.reduce_dim(trait, row_key, x.contiguous(), [1], dtype, **kw)
                indexed = kg.reduce_dim(trait, idx_key, x, [1], dtype, **kw)
                row_tags = {k[0] for k in rt._CACHE if k[1] == row_key}
                self.assertEqual(row_tags, {f"rowitree{s}" for s in stages})
                self.assertEqual(_plan_tags(idx_key), {f"genitree{s}" for s in stages})
                self.assertEqual(rows.view(bits), indexed.view(bits))
                self.assertEqual(rows, torch.linalg.vector_norm(x, dim=1))

    def test_all_folds_zero_flags_serially(self):
        """Fold all()'s flags through the serial reduce of the unordered kernels."""
        x = torch.ones(64, 4096, device="cuda")
        x[::2, 6] = 0
        trait, i32 = T.AllOps(acc=cutlass.Float32), torch.int32
        # Contiguous rows take the row kernel; strided rows take the general kernel.
        for key, view in (("all_rows", x), ("all_strided", x[:, ::2])):
            got = kg.reduce_dim(trait, key, view, [1], i32, order="unordered")
            self.assertEqual(got, (view != 0).all(1).to(i32))
        self.assertEqual({k[0] for k in rt._CACHE if k[1] == "all_rows"}, {"rowtile"})
        self.assertEqual(_plan_tags("all_strided"), {"gensplit1", "gensplit2"})

    def test_int64_mixed_radix_decode(self):
        """Decode logical indices beyond INT32_MAX without truncating strides or extents."""
        cases = (
            (False, Int32, (65537, 65539), (3, 5), (1 << 31) + 17),
            (True, Int32, (65537, 65539), (3, 5), (1 << 32) + 17),
            (True, Int64, ((1 << 31) + 17, 3), (7, 11), (1 << 31) + 23),
        )
        for native_div, extent_type, extents, strides, linear in cases:
            out = torch.empty(1, dtype=torch.int64, device="cuda")
            fn = _L.compile_kernel(
                _DecodeProbe(native_div),
                _L.fake_compact(cutlass.Int64, (_L.sym(),)),
                [extent_type(e) for e in extents],
                [Int64(s) for s in strides],
                Int64(linear),
                _L.stream(),
            )
            fn(
                out,
                [extent_type(e) for e in extents],
                [Int64(s) for s in strides],
                Int64(linear),
                _L.stream(),
            )
            q, r = divmod(linear, extents[0])
            expected = torch.tensor([r * strides[0] + q * strides[1]], device="cuda")
            self.assertEqual(out, expected)

    # 4095 over 64 threads leaves leftover subtrees and a 63-value tail load with one masked
    # lane; count == block is a single load, and 200 over 128 one whole load and a tail.
    # Stride and the view offset are runtime geometry, so cache_sig omits them; shift scales
    # and offsets the input values.
    @parametrize(
        "count,block,dtype,stride,offset,shift,var_mean",
        [
            (1024, 128, torch.float32, 1, 0, False, False),
            (4095, 64, torch.float32, 1, 0, False, False),
            (4096, 64, torch.float32, 1, 0, False, False),
            (128, 128, torch.float32, 1, 0, False, False),
            (200, 128, torch.float32, 1, 0, False, False),
            (4095, 64, torch.float32, 2, 0, False, False),
            (4095, 64, torch.float32, 2, 1, False, False),
            (4095, 64, torch.float16, 1, 0, False, False),
            (4095, 64, torch.bfloat16, 2, 0, False, False),
            (4096, 64, torch.float32, 1, 0, True, False),
            (1024, 128, torch.float32, 1, 0, False, True),
            (4095, 64, torch.float32, 2, 1, True, True),
        ],
    )
    def test_uniform_welford_tree(
        self, count, block, dtype, stride, offset, shift, var_mean
    ):
        """Equal-count trees must retain Welford accuracy without serial counts."""
        rows = 17
        base = torch.randn(rows + offset, stride * count, device="cuda", dtype=dtype)
        if shift:
            base.mul_(8).add_(1024)
        x = base[offset:, ::stride]
        ops = T.VarMeanOps if var_mean else T.WelfordOps
        trait = ops(correction=1, acc=cutlass.Float32)
        outs = [torch.empty(rows, device="cuda") for _ in range(2 if var_mean else 1)]
        op = kg.ReduceBlock(
            trait,
            count=count,
            num_o=rows,
            red_pairs=((count, stride),),
            kept_pairs=((rows, stride * count),),
            in_base=x.storage_offset(),
            nouts=len(outs),
            block=block,
            uniform_tree=True,
        )
        x_dense = x.contiguous()
        plain = kg.ReduceBlock(
            trait,
            count=count,
            num_o=rows,
            red_pairs=((count, 1),),
            kept_pairs=((rows, count),),
            in_base=x_dense.storage_offset(),
            nouts=len(outs),
            block=block,
            uniform_tree=True,
        )
        # Strides and offsets are runtime geometry, so both views share one kernel.
        self.assertEqual(op.cache_sig, plain.cache_sig)
        # The plan compiles the tree: count // block whole loads, plus a masked tail
        # load when count % block != 0.
        self.assertEqual(op.tile.uniform_tree_loads, count // block)
        self.assertEqual(op.tile.uniform_tree_tail, count % block != 0)
        key = ("test_uniform_welford_tree", type(trait).__name__, dtype) + op.cache_sig
        # plain compiles the shared key for contiguous geometry, or reuses an earlier
        # case's kernel, so a strided or offset op runs a kernel built for other geometry.
        dense = [torch.empty_like(out) for out in outs]
        kg._launch(plain, key, [kg._flat(x_dense)], dense)
        kg._launch(op, key, [kg._flat(x)], outs)
        with torch.backends.python_native.cutedsl.disabled():
            var, mean = torch.var_mean(x.double(), dim=1)
        expected = [var.float(), mean.float()][: len(outs)]
        atol, rtol = (1e-3, 1e-4) if shift else (1e-5, 1e-5)
        for got in (dense, outs):
            self.assertEqual(got[0], expected[0], atol=atol, rtol=rtol)
            # The pairwise tree keeps the mean within the default fp32 tolerance.
            self.assertEqual(got[1:], expected[1:])

    def test_uniform_welford_tree_counts_share_kernels(self):
        # A tail kernel serves every count strictly between nloads * block and
        # (nloads + 1) * block, so 300 and 383 (2 * 128 < count < 3 * 128) share one;
        # 256 = 2 * 128 has the same whole-load count but takes a tail-free kernel, as does
        # 384 = 3 * 128.
        trait = T.WelfordOps(correction=1, acc=cutlass.Float32)
        for count in (256, 300, 383, 384):
            x = torch.randn(17, count, device="cuda")
            out = torch.empty(17, device="cuda")
            op = kg.ReduceBlock(
                trait,
                count=count,
                num_o=17,
                red_pairs=((count, 1),),
                kept_pairs=((17, count),),
                block=128,
                uniform_tree=True,
            )
            self.assertEqual(op.tile.uniform_tree_loads, count // 128)
            self.assertEqual(op.tile.uniform_tree_tail, bool(count % 128))
            kg._launch(
                op, ("uniform_share", "var") + op.cache_sig, [kg._flat(x)], [out]
            )
            with torch.backends.python_native.cutedsl.disabled():
                want = torch.var(x.double(), dim=1).float()
            self.assertEqual(out, want, atol=1e-5, rtol=1e-5)
        self.assertEqual(
            len([k for k in kg._COMPILE_CACHE if k[1] == "uniform_share"]), 3
        )

    @parametrize("where", ["last", "mid", "first_last"])
    @parametrize(
        "path,n",
        [
            ("uniform", 64),
            ("uniform", 4095),
            # Element 4095 is the rightmost leaf of thread 63's 64-leaf tree.
            ("uniform", 4096),
            ("ordered_col", 513),
        ],
    )
    def test_welford_trees_agree_with_aten_on_infinities(self, path, n, where):
        """Tree folds must give NaN where ATen does for an infinity, not var = +inf.

        With an m2 = 0 leaf, only "last" (except ("uniform", 4095)) gives +inf, so it
        guards the leaf's NaN m2; the others reach NaN through a later merge
        either way. "first_last" puts +inf and -inf in each even row.
        """
        rows = 257 if path == "ordered_col" else 17
        x = torch.randn(rows, n, device="cuda")
        # Odd rows stay finite, so the finite comparison is not empty.
        if where == "first_last":
            x[::2, 0], x[::2, -1] = torch.inf, -torch.inf
        else:
            x[::2, -1 if where == "last" else n // 2] = torch.inf
        with torch.backends.python_native.cutedsl.disabled():
            want = x.double().var(dim=1).float()
        trait = T.WelfordOps(correction=1, acc=cutlass.Float32)
        key = f"welford_inf_{path}"
        if path == "uniform":
            got = torch.empty(rows, device="cuda")
            op = kg.ReduceBlock(
                trait,
                count=n,
                num_o=rows,
                red_pairs=((n, 1),),
                kept_pairs=((rows, n),),
                block=64,
                uniform_tree=True,
            )
            kg._launch(op, (key, "var") + op.cache_sig, [kg._flat(x)], [got])
        else:
            xt = x.t().contiguous()
            ordered = ct.reduce_ordered_col(trait, key, xt, [torch.float32], 1)
            self.assertIsNotNone(ordered)
            got = ordered[0]
        self.assertEqual(got.isnan(), want.isnan())
        finite = ~got.isnan()
        self.assertEqual(got[finite], want[finite], atol=1e-5, rtol=1e-5)

    def test_uniform_welford_tree_changes_bits(self):
        """uniform_tree=True must take the tree: it compiles the tree's load count, its
        bits differ from the online chain's, and both stay within tolerance of fp64."""
        rows, count = 17, 4096
        x = torch.randn(rows, count, device="cuda")
        trait = T.WelfordOps(correction=1, acc=cutlass.Float32)
        outs = []
        for uniform_tree in (True, False):
            op = kg.ReduceBlock(
                trait,
                count=count,
                num_o=rows,
                red_pairs=((count, 1),),
                kept_pairs=((rows, count),),
                block=64,
                uniform_tree=uniform_tree,
            )
            loads = count // 64 if uniform_tree else 0
            self.assertEqual(op.tile.uniform_tree_loads, loads)
            outs.append(torch.empty(rows, device="cuda"))
            key = ("uniform_bits", "var") + op.cache_sig
            kg._launch(op, key, [kg._flat(x)], outs[-1:])
        with torch.backends.python_native.cutedsl.disabled():
            want = torch.var(x.double(), dim=1).float()
        for out in outs:
            self.assertEqual(out, want, atol=1e-5, rtol=1e-5)
        tree, online = outs
        self.assertFalse(torch.equal(tree, online))

    @parametrize(
        "op,dtype",
        [
            ("argmax", torch.float32),
            ("argmax", torch.bfloat16),
            ("argmax", torch.float16),
            ("argmin", torch.float32),
        ],
    )
    @largeTensorTest("1GB", device="cuda")
    def test_reduce_all_wide_blocks_and_waves(self, op, dtype):
        """Grid-stride 256 MiB full index reductions in B200's 512-thread, eight-wave
        launch through _reduce_all."""
        if _hw.caps(torch.device("cuda")).cc not in kg._B200_CCS:
            self.skipTest("B200 launch policy")
        x = torch.randn((256 << 20) // dtype.itemsize, device="cuda", dtype=dtype)
        L = x.numel()
        trait = {"argmax": T.ArgMaxOps, "argmin": T.ArgMinOps}[op](acc=cutlass.Float32)
        key = f"all_wide_{op}"
        # Index traits skip xcta, so this reaches the grid-striding stages.
        got = kg._reduce_all(trait, key, x, [torch.int32], 1, order="unordered")
        cfg = kg._AllConfig(block=512, grid_mult=8)
        G = kg._grid_size(L, cfg.block, _hw.caps(x.device).sm_count, cfg.grid_mult)
        chunk = -(-L // G)
        self.assertGreater(chunk, cfg.block, "threads no longer stride their chunks")
        s1 = kg.ReduceBlock(
            trait,
            count=chunk,
            num_o=G,
            red_pairs=[(chunk, 1)],
            kept_pairs=[(G, chunk)],
            limit=L,
            flat_tail=True,
            gidx_from="chunk",
            nouts=trait.nfields,
            final=False,
            block=cfg.block,
        )
        stage1 = {k for k in kg._COMPILE_CACHE if k[1:4] == ("all1", key, dtype)}
        self.assertEqual(stage1, {(x.get_device(), "all1", key, dtype) + s1.cache_sig})
        # cache_sig pins the block; the plan's geometry pins the (G, chunk) grid.
        plans = {k[1] for k in kg._PLAN if k[0][1:4] == ("all1", key, dtype)}
        self.assertEqual(plans, {s1.geom_sig})
        with torch.backends.python_native.cutedsl.disabled():
            want = (x.argmax(),) if op == "argmax" else (x.argmin(),)
        for g, ref in zip(got, want, strict=True):
            self.assertEqual(g, ref.to(g.dtype))

    @parametrize(
        "op,dtype,count",
        [
            ("sum", torch.float32, 4095),
            ("sum", torch.bfloat16, 1024),
            ("argmax", torch.float16, 1024),
        ],
    )
    def test_single_stage_warp_blocks(self, op, dtype, count):
        """Fold strided rows in one-warp general blocks, the geometry B200's strided rules
        launch from 2048 outputs."""
        rows = 2048
        x = torch.randn(rows, 2 * count, device="cuda", dtype=dtype)[:, ::2]
        trait = {"sum": T.SumOps, "argmax": T.ArgMaxOps}[op](acc=cutlass.Float32)
        out_dtype = torch.float32 if op == "sum" else torch.int32
        out = torch.empty(rows, device="cuda", dtype=out_dtype)
        block = kg.ReduceBlock(
            trait,
            count=count,
            num_o=rows,
            red_pairs=((count, 2),),
            kept_pairs=((rows, 2 * count),),
            block=32,
        )
        key = ("warp_blocks", f"warp_blocks_{op}", dtype) + block.cache_sig
        kg._launch(block, key, [kg._flat(x)], [out])
        with torch.backends.python_native.cutedsl.disabled():
            want = x.double().sum(1) if op == "sum" else x.argmax(1)
        self.assertEqual(out, want.to(out_dtype), atol=1e-4, rtol=1e-4)

    def test_internal_invariants_raise(self):
        # Each invariant must raise explicitly because python -O strips asserts. Exercise every
        # check on its documented invalid input.
        trait = T.SumOps(acc=cutlass.Float32)
        # reduce-all has no flat view of a transposed input, so it routes it through _reduce
        # (TI's flat view of this dense run) rather than refusing it.
        xt = torch.randn(64, 128, device="cuda").t()
        (flat,) = kg._reduce_all(trait, "inv", xt, [torch.float32], 1)
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(flat, xt.double().sum().float(), atol=1e-5, rtol=1e-5)
        # The general path needs a CUDA input; a CPU tensor is refused, not silently run.
        with self.assertRaisesRegex(AssertionError, "need a CUDA input"):
            kg._reduce(trait, "inv", torch.randn(8, 8), [1], [torch.float32], 1)
        # Ordinary geometry keeps the measured Int32 loop; large geometry selects Int64.
        narrow = kg.ReduceBlock(
            trait, count=2**31 - 1, num_o=1, red_pairs=((2**31 - 1, 1),), kept_pairs=()
        )
        wide = kg.ReduceBlock(
            trait, count=2**31, num_o=1, red_pairs=((2**31, 1),), kept_pairs=()
        )
        wide_output = kg.ReduceBlock(
            trait, count=1, num_o=2**31, red_pairs=(), kept_pairs=((2**31, 1),)
        )
        self.assertIs(type(kg._geom_args(narrow)[0]), Int32)
        self.assertIs(type(kg._geom_args(wide)[0]), Int64)
        self.assertIs(type(kg._geom_args(wide_output)[0]), Int32)
        with self.assertRaisesRegex(ValueError, "indices representable in Int32"):
            kg.ReduceBlock(
                T.ArgMaxOps(acc=cutlass.Float32),
                count=2**31 + 1,
                num_o=1,
                red_pairs=((2**31 + 1, 1),),
                kept_pairs=(),
            )
        # Storage bounds are absolute, while an index trait reports view-relative positions.
        offset = 2**31
        offset_op = kg.ReduceBlock(
            T.ArgMaxOps(acc=cutlass.Float32),
            count=1024,
            num_o=1,
            red_pairs=((1024, 1),),
            kept_pairs=(),
            in_base=offset,
            limit=offset + 1024,
            flat_tail=True,
            gidx_from="chunk",
        )
        self.assertEqual(offset_op.limit, offset + 1024)
        # The uniform Welford tree needs combine_equal, one unclamped Int32 reduced run, a linear
        # decoded (not partial) fold indexed by r, and 1 to UNIFORM_TREE_MAX_LOADS loads per thread.
        tree = dict(
            trait=T.WelfordOps(acc=cutlass.Float32),
            count=1024,
            num_o=1,
            red_pairs=((1024, 1),),
            kept_pairs=(),
            uniform_tree=True,
        )
        self.assertEqual(kg.ReduceBlock(**tree).tile.uniform_tree_loads, 1024 // 128)
        cap = 128 * tile.UNIFORM_TREE_MAX_LOADS
        cap64 = 64 * tile.UNIFORM_TREE_MAX_LOADS
        span = f"128 to {cap} values per output for 128 threads, got"
        fold, clamp = "a linear general-axis fold, got axis=", "an unclamped run, got"

        class OwnCombine(T.WelfordOps):
            def combine(self, a, b):
                return super().combine(a, b)

        # The flag is per class, and only traits with combine_equal can use it.
        class OptedIn(OwnCombine):
            has_combine_equal = True

        class KeepsOptIn(OptedIn):
            pass

        class FlaggedSum(T.SumOps):
            has_combine_equal = True

        opted = tree | dict(trait=OptedIn(acc=cutlass.Float32))
        self.assertEqual(kg.ReduceBlock(**opted).tile.uniform_tree_loads, 1024 // 128)
        hint = (
            "(the flag is not inherited; a WelfordOps subclass that keeps leaf, combine "
            "and their helpers must set has_combine_equal = True)"
        )
        welford = "a trait with has_combine_equal, got {} " + hint
        no_method = "a trait with combine_equal, got FlaggedSum, which sets has_combine_equal without it"
        for bad, reason in (
            (dict(trait=trait), "a trait with has_combine_equal, got SumOps"),
            (dict(trait=FlaggedSum(acc=cutlass.Float32)), no_method),
            (dict(trait=OwnCombine(acc=cutlass.Float32)), welford.format("OwnCombine")),
            (dict(trait=KeepsOptIn(acc=cutlass.Float32)), welford.format("KeepsOptIn")),
            (dict(count=0, red_pairs=((0, 1),)), f"{span} 0"),
            (dict(count=64, red_pairs=((64, 1),)), f"{span} 64"),
            (dict(count=cap + 1, red_pairs=((cap + 1, 1),)), f"{span} {cap + 1}"),
            (
                dict(block=64, count=cap64 + 1, red_pairs=((cap64 + 1, 1),)),
                f"64 to {cap64} values per output for 64 threads, got {cap64 + 1}",
            ),
            (dict(red_pairs=((32, 1), (32, 64))), "one reduced run, got 2"),
            (dict(red_pairs=()), "one reduced run, got 0"),
            (dict(from_partials=True), "a fold of inputs, not partials"),
            (dict(gidx_from="chunk"), "indices from r, got gidx_from='chunk'"),
            (dict(order="inner_tree"), f"{fold}'general' order='inner_tree'"),
            (dict(flat_tail=True), f"{clamp} flat_tail=True ragged_chunk=False"),
            (dict(ragged_chunk=True), f"{clamp} flat_tail=False ragged_chunk=True"),
        ):
            with self.subTest(bad=bad):
                msg = re.escape(f"the uniform Welford tree needs {reason}") + "$"
                with self.assertRaisesRegex(ValueError, msg):
                    kg.ReduceBlock(**(tree | bad))
        # ReduceBlock always folds the general axis.
        with self.assertRaisesRegex(ValueError, re.escape(f"{fold}'row' ")):
            tile.TileReduce(tree["trait"], None, "row", 1024, uniform_tree_count=1024)
        # The reshaping cross-CTA path also requires contiguous CUDA input.
        with self.assertRaisesRegex(AssertionError, "CUDA"):
            xc.reduce_row_xcta(trait, "inv_xcta", xt, torch.float32)

    def _assert_replays(
        self, key, make, dims, tags, trait=None, out_dtype=torch.float32, ref=None
    ):
        """Replay key's recordings on a fresh input from make() and match a fresh call and
        a torch reference, by default fp32 sums against fp64 ones. The union of plans
        created under key, by these calls and earlier ones, must be exactly `tags`."""
        trait = trait or (lambda: T.SumOps(acc=cutlass.Float32))
        # Holding x0 keeps the fresh input from reusing its allocation.
        x0 = make()
        first = kg.replay_reduce(trait, key, x0, dims, out_dtype)
        recorded = first.clone()
        entries = lambda: {k: r for k, r in kg._REPLAYS.items() if k[0] == key}  # noqa: E731
        replays = entries()
        self.assertTrue(replays)
        self.assertNotIn(None, replays.values())
        # A fresh input catches a replay that kept the recorded call's tensors.
        x = make()
        with _replays_only(self):
            got = [kg.replay_reduce(trait, key, x, dims, out_dtype) for _ in range(2)]
        self.assertEqual(entries(), replays)
        if dims is None:
            want = kg.reduce_all(trait(), key, x, out_dtype)
        else:
            want = kg.reduce_dim(trait(), key, x, dims, out_dtype)
        with torch.backends.python_native.cutedsl.disabled():
            if ref is not None:
                reference = ref(x)
            else:
                wide = x.double()
                reference = wide.sum() if dims is None else wide.sum(dims)
        tol = (1e-2, 1e-3) if out_dtype.is_floating_point else (0, 0)
        layout = lambda t: (t.shape, t.stride(), t.storage_offset())  # noqa: E731
        for out in got:
            self.assertEqual(out, want, atol=0, rtol=0)
            self.assertEqual(out, reference.to(out_dtype), atol=tol[0], rtol=tol[1])
            self.assertEqual(layout(out), layout(want))
            nbytes = out.untyped_storage().nbytes()
            self.assertEqual(nbytes, want.untyped_storage().nbytes())
            self.assertIsNone(out._base)
        self.assertNotEqual(got[0].data_ptr(), got[1].data_ptr())
        self.assertEqual(first, recorded, atol=0, rtol=0)
        self.assertEqual(_route_tags(key), tags)

    @parametrize(
        "case",
        [
            "row",
            "ragged_row",
            "wide_row",
            "prime_row",
            "column",
            "batched_column",
            "general",
            "general_split",
            "offset_row",
            "all_oneshot",
            "all_xcta",
            "all_strided",
            "argmax",
        ],
    )
    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_replay_matches_a_fresh_call(self, case):
        split, col = {"gensplit1", "gensplit2"}, {"coltile", "coltile2b"}
        shapes = {
            "row": ((64, 256), [1], {"rowtile"}),
            # B200 routes these rows to the ragged-vector rowtile kernel; elsewhere the
            # non-ragged one serves them.
            "ragged_row": ((64, 1023), [1], {"rowtile"}),
            "wide_row": ((4, 1 << 20), [1], {"xcta"}),
            "prime_row": ((3, 1000003), [1], split),
            "column": ((4096, 256), [0], col),
            "batched_column": ((8, 512, 64), [1], col),
            "general": ((8, 16, 16), [0, 2], {"reduce"}),
            "general_split": ((512, 4, 512), [0, 2], split),
            "offset_row": ((3, 64, 256), [1], {"rowtile"}),
            "all_oneshot": ((1000,), None, {"rowtile"}),
            "all_xcta": ((1 << 22,), None, {"xcta"}),
            "all_strided": ((1 << 21,), None, split),
            # Index traits skip the cross-CTA split; 256 KiB exceeds one-shot rows.
            "argmax": ((1 << 16,), None, {"all1", "all2"}),
        }
        cc = torch.cuda.get_device_capability()
        if case == "batched_column" and cc not in kg._BATCHED_COL_CCS:
            self.skipTest("the batched column route is measured on H100 and B200 only")
        shape, dims, tags = shapes[case]
        view = {"offset_row": lambda t: t[1], "all_strided": lambda t: t[::2]}
        make = lambda: view.get(case, lambda t: t)(torch.randn(shape, device="cuda"))  # noqa: E731
        key = f"replay_{case}"
        kw = {}
        if case == "argmax":
            trait = lambda: T.ArgMaxOps(acc=cutlass.Float32)  # noqa: E731
            kw = dict(trait=trait, out_dtype=torch.int64, ref=torch.argmax)
        self._assert_replays(key, make, dims, tags, **kw)

    @parametrize(
        "case",
        [
            "row",
            "ragged_row",
            "wide_row",
            "prime_row",
            "column",
            "batched_column",
            "general",
            "general_split",
            "all_oneshot",
            "all_xcta",
            "all_strided",
            "all_grid_stride",
            "row_3d",
            "row_fp16",
            "column_fp16",
            "catch_all",
        ],
    )
    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_replay_writes_out(self, case):
        """Every unordered route, and its replays, write a caller's out in place: at an
        offset for the fast routes, and also strided for the catch-all."""
        shape, dims = {
            "row": ((64, 256), [1]),
            "ragged_row": ((64, 1023), [1]),
            "wide_row": ((4, 1 << 20), [1]),
            "prime_row": ((3, 1000003), [1]),
            "column": ((4096, 256), [0]),
            "batched_column": ((8, 512, 64), [1]),
            "general": ((8, 16, 16), [0, 2]),
            "general_split": ((512, 4, 512), [0, 2]),
            "all_oneshot": ((1000,), None),
            "all_xcta": ((1 << 22,), None),
            "all_strided": ((1 << 21,), None),
            # A prime length makes the cross-CTA split decline (grid-striding all1/all2).
            "all_grid_stride": ((1000003,), None),
            "row_3d": ((4, 8, 256), [2]),
            "row_fp16": ((64, 256), [1]),
            "column_fp16": ((4096, 256), [0]),
            "catch_all": ((64, 1001), [1]),
        }[case]
        dtype = torch.float16 if case.endswith("_fp16") else torch.float32
        catch_all = case == "catch_all"
        view = {
            "all_strided": lambda t: t[::2],
            "catch_all": lambda t: t.view(-1)[1:64001].view(64, 1000),
        }.get(case, lambda t: t)
        trait = lambda: T.SumOps(acc=cutlass.Float32)  # noqa: E731
        key = f"out_{case}"
        x = view(torch.randn(shape, device="cuda", dtype=dtype))
        want = kg.replay_reduce(trait, key, x, dims, dtype, catch_all=catch_all)
        n, step = want.numel(), 2 if catch_all else 1

        def run():
            # NaN guards on both sides of out catch writes outside it; the one-element
            # offset leaves out at element alignment only.
            base = torch.full((n * step + 2,), float("nan"), device="cuda", dtype=dtype)
            out = base[1 : 1 + n * step : step].view(want.shape)
            got = kg.replay_reduce(
                trait, key, x, dims, dtype, catch_all=catch_all, out=out
            )
            self.assertIs(got, out)
            self.assertEqual(out, want, atol=0, rtol=0)
            self.assertTrue(base[0].isnan() and base[-1].isnan())

        kg._REPLAYS.clear()
        run()
        (replay,) = [r for k, r in kg._REPLAYS.items() if k[0] == key]
        self.assertTrue(replay._binds_out)
        with _replays_only(self):
            run()

    def test_replay_copies_into_outs_it_cannot_write(self):
        """Strided outs on fast routes, outs sharing x's storage and inner-tree results
        are copied into out; a mismatched out raises."""
        trait = lambda: T.SumOps(acc=cutlass.Float32)  # noqa: E731
        x = torch.randn(64, 256, device="cuda")
        want = kg.replay_reduce(trait, "copy_out", x, [1], torch.float32)
        strided = torch.empty(64, 2, device="cuda")[:, 0]
        got = kg.replay_reduce(trait, "copy_out", x, [1], torch.float32, out=strided)
        self.assertIs(got, strided)
        self.assertEqual(strided, want, atol=0, rtol=0)
        y = x.clone()
        kg.replay_reduce(trait, "copy_out", y, [1], torch.float32, out=y[:, 0])
        self.assertEqual(y[:, 0], want, atol=0, rtol=0)
        out = torch.empty(64, device="cuda")
        key = "copy_out_itree"
        with mock.patch.dict(os.environ, {rt._INNER_TREE_ENV: "1"}):
            ordered = kg.replay_reduce(trait, key, x, [1], torch.float32)
            kg._REPLAYS.clear()
            for _ in range(2):  # record, then replay the recording that ignores out
                out.fill_(float("nan"))
                kg.replay_reduce(trait, key, x, [1], torch.float32, out=out)
                self.assertEqual(out, ordered, atol=0, rtol=0)
        (replay,) = [r for k, r in kg._REPLAYS.items() if k[0] == key]
        self.assertFalse(replay._binds_out)
        with self.assertRaisesRegex(AssertionError, "want out"):
            kg.replay_reduce(trait, "copy_out", x, [0], torch.float32, out=out)

    @parametrize("case", ["row", "column", "ordered_column", "general", "all"])
    def test_replay_matches_a_fresh_inner_tree_call(self, case):
        # "column" has too few columns for the ordered column kernel, so it takes the
        # indexed tree. "ordered_column" clears the ordered kernel's split band for narrow
        # views (C = 128 from R = 32768) with exact partitions, so one stage-1 kernel's
        # partials fold through the shared indexed-tree combine.
        shape, dims, tags = {
            "row": ((64, 256), [1], {"rowitree"}),
            "column": ((4096, 256), [0], {"genitree"}),
            "ordered_column": ((65536, 128), [0], {"ordered_col1", "genitree2"}),
            "general": ((512, 4, 512), [0, 2], {"genitree1", "genitree2"}),
            "all": ((1 << 22,), None, {"rowitree1", "rowitree2"}),
        }[case]
        cc = torch.cuda.get_device_capability()
        if case == "ordered_column" and cc not in kg._ORDERED_COL_CCS:
            self.skipTest("the ordered column route is measured on B200 only")
        make = lambda: torch.randn(shape, device="cuda")  # noqa: E731
        # Record, replay and the fresh call all run under the inner-tree order.
        with mock.patch.dict(os.environ, {rt._INNER_TREE_ENV: "1"}):
            self._assert_replays(f"replay_itree_{case}", make, dims, tags)

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_replay_shares_grid_stride_plans_across_offsets(self):
        # A prime length makes the cross-CTA split decline, leaving the grid-striding
        # all1/all2 launches, whose plans box the input offset per call.
        L, key = 1000003, "replay_all_prime"
        for offset in (0, 1):
            make = lambda o=offset: torch.randn(L + o, device="cuda")[o:]  # noqa: E731
            self._assert_replays(key, make, None, {"all1", "all2"})
        plans = [k for k in kg._PLAN if k[0][2] == key]
        self.assertEqual(sorted(k[0][1] for k in plans), ["all1", "all2"])

    def test_replay_declines_work_outside_launches(self):
        # Index reduce-all copies a strided input with a torch op, which a replay cannot redo.
        x = torch.randn(1 << 16, device="cuda")[::2]
        trait = lambda: T.ArgMaxOps(acc=cutlass.Float32)  # noqa: E731
        kg.replay_reduce(trait, "replay_copy", x, None, torch.int32)
        (replay,) = [r for k, r in kg._REPLAYS.items() if k[0] == "replay_copy"]
        self.assertIsNone(replay)
        # A contiguous input of the same length and dtype records: the copy declines.
        kg.replay_reduce(trait, "replay_flat", x.contiguous(), None, torch.int32)
        (replay,) = [r for k, r in kg._REPLAYS.items() if k[0] == "replay_flat"]
        self.assertIsNotNone(replay)
        x.normal_()
        got = kg.replay_reduce(trait, "replay_copy", x, None, torch.int32)
        with torch.backends.python_native.cutedsl.disabled():
            want = x.argmax().int()
        self.assertEqual(got, want)
        # A cached decline takes the full path without recording again, so a decline stored
        # for an input that records stays a decline.
        y = torch.randn(64, 256, device="cuda")
        sums = lambda: T.SumOps(acc=cutlass.Float32)  # noqa: E731
        kg.replay_reduce(sums, "replay_seeded", y, 1, torch.float32)
        (seeded,) = [k for k in kg._REPLAYS if k[0] == "replay_seeded"]
        self.assertIsNotNone(kg._REPLAYS.get(seeded))
        kg._REPLAYS[seeded] = None
        got = kg.replay_reduce(sums, "replay_seeded", y, 1, torch.float32)
        self.assertIn(seeded, kg._REPLAYS)
        self.assertIsNone(kg._REPLAYS.get(seeded))
        with torch.backends.python_native.cutedsl.disabled():
            want = y.sum(dim=1)
        self.assertEqual(got, want)

    def test_replay_inside_a_recording_runs_unrecorded(self):
        # A call inside a recording takes the full path and stores nothing, even for a
        # warm key, so the outer recording captures its launches.
        x = torch.randn(64, 256, device="cuda")
        trait = lambda: T.SumOps(acc=cutlass.Float32)  # noqa: E731
        key = "replay_nested"
        kg.replay_reduce(trait, key, x, 1, torch.float32)
        warm = {k: r for k, r in kg._REPLAYS.items() if k[0] == key}
        self.assertTrue(warm)
        self.assertNotIn(None, warm.values())
        with _L.recording(x) as record:
            out = kg.replay_reduce(trait, key, x, 1, torch.float32)
        self.assertEqual({k: r for k, r in kg._REPLAYS.items() if k[0] == key}, warm)
        replay = record.finish([out])
        self.assertIsNotNone(replay)
        fresh = torch.randn(64, 256, device="cuda")
        with torch.backends.python_native.cutedsl.disabled():
            want, fresh_want = x.sum(dim=1), fresh.sum(dim=1)
        self.assertEqual(out, want)
        self.assertEqual(replay(fresh)[0], fresh_want)

    def test_replay_keeps_a_cow_input_shared(self):
        # The recording comes from a plain input; the replay must still not materialize x.
        trait = lambda: T.SumOps(acc=cutlass.Float32)  # noqa: E731
        base = torch.randn(64, 256, device="cuda")
        kg.replay_reduce(trait, "replay_cow", base, 1, torch.float32)
        x = torch._lazy_clone(base)
        if not torch._C._is_cow_tensor(x):
            self.skipTest("allocator does not support COW sharing")
        ptr = x.const_data_ptr()
        with _replays_only(self):
            got = kg.replay_reduce(trait, "replay_cow", x, 1, torch.float32)
        self.assertTrue(torch._C._is_cow_tensor(x))
        self.assertEqual(x.const_data_ptr(), ptr)
        with torch.backends.python_native.cutedsl.disabled():
            want = base.sum(dim=1)
        self.assertEqual(got, want)

    @unittest.skipIf(
        rt.inner_tree_order_enabled(), "requires unordered reduction order"
    )
    def test_replay_keys_on_alignment_and_inner_tree_order(self):
        trait = lambda: T.SumOps(acc=cutlass.Float32)  # noqa: E731
        aligned = torch.randn(64, 256, device="cuda")
        # A storage sliced 4 bytes in matches every other key field.
        storage = torch.randn(64 * 256 + 1, device="cuda").untyped_storage()[4:]
        shifted = torch.empty(0, device="cuda").set_(storage, 0, (64, 256), (256, 1))
        call = lambda x: kg.replay_reduce(trait, "replay_keys", x, 1, torch.float32)  # noqa: E731
        for x in (shifted, aligned):
            got = call(x)
            with torch.backends.python_native.cutedsl.disabled():
                want = x.sum(dim=1)
            self.assertEqual(got, want)
        # Unset, "" and "0" all leave the order off, so each replays the aligned entry.
        with _replays_only(self):
            for env in ({}, {rt._INNER_TREE_ENV: ""}, {rt._INNER_TREE_ENV: "0"}):
                with mock.patch.dict(os.environ, env):
                    if not env:
                        os.environ.pop(rt._INNER_TREE_ENV, None)
                    self.assertEqual(call(aligned), got, atol=0, rtol=0)
        # "1" and "strict" both select the inner tree, but strict raises where "1" falls
        # back, so each records its own entry.
        want = kg.reduce_dim(
            trait(), "x", aligned, 1, torch.float32, order="inner_tree"
        )
        for env in ("1", "strict"):
            with mock.patch.dict(os.environ, {rt._INNER_TREE_ENV: env}):
                self.assertEqual(call(aligned), want, atol=0, rtol=0)
        entries = [r for k, r in kg._REPLAYS.items() if k[0] == "replay_keys"]
        self.assertEqual(len(entries), 4)
        self.assertNotIn(None, entries)

    def test_replay_keys_on_normalized_dims(self):
        trait = lambda: T.SumOps(acc=cutlass.Float32)  # noqa: E731
        x = torch.randn(4, 8, 16, device="cuda")
        call = lambda d: kg.replay_reduce(trait, "replay_dims", x, d, torch.float32)  # noqa: E731
        # -1 and 2 share one entry, and [2, 0] and [0, -1] another, so the second of each
        # pair replays.
        for dims, same in ((-1, 2), ([2, 0], [0, -1])):
            with torch.backends.python_native.cutedsl.disabled():
                want = x.sum(dim=dims)
            self.assertEqual(call(dims), want)
            with _replays_only(self):
                self.assertEqual(call(same), want)
        entries = [r for k, r in kg._REPLAYS.items() if k[0] == "replay_dims"]
        self.assertEqual(len(entries), 2)
        self.assertNotIn(None, entries)

    @unittest.skipIf(torch.cuda.device_count() < 2, "requires 2 CUDA devices")
    def test_replay_requires_the_current_device(self):
        # The warm path skips _reduce, so replay_reduce must check the device itself.
        trait = lambda: T.SumOps(acc=cutlass.Float32)  # noqa: E731
        x = torch.randn(64, 256, device="cuda:0")
        call = lambda: kg.replay_reduce(trait, "replay_device", x, 1, torch.float32)  # noqa: E731
        with torch.cuda.device(0):
            call()
        (replay,) = [r for k, r in kg._REPLAYS.items() if k[0] == "replay_device"]
        self.assertIsNotNone(replay)
        with torch.cuda.device(1), self.assertRaisesRegex(AssertionError, "is current"):
            call()

    def test_offset_views_share_a_general_plan(self):
        base = torch.randn(3, 8, 16, 16, device="cuda")
        trait = T.SumOps(acc=cutlass.Float32)
        for x in (base[1], base[2]):
            got = kg.reduce_dim(trait, "offset_plan", x, [0, 2], torch.float32)
            with torch.backends.python_native.cutedsl.disabled():
                want = x.sum(dim=(0, 2))
            self.assertEqual(got, want)
        self.assertEqual(len([k for k in kg._PLAN if k[0][2] == "offset_plan"]), 1)

    @parametrize("op", ["sum", "mean", "prod", "amax"])
    def test_reduce_any_matches_aten(self, op):
        ops = {"sum": T.SumOps, "mean": T.MeanOps, "prod": T.ProdOps, "amax": T.AMaxOps}
        trait = ops[op](acc=cutlass.Float32)
        mk = lambda *s: (torch.rand(s, device="cuda") * 0.2 + 0.9).bfloat16()  # noqa: E731
        cases = {
            "misaligned": (mk(64 * 1001 + 1)[1:].view(64, 1001), 1),
            # Too short to split, so the single-stage block reads from a nonzero base.
            "misaligned_short": (mk(512 * 101 + 1)[1:].view(512, 101), 1),
            "cols": (mk(512, 256), 0),
            "permute": (mk(33, 257, 8).permute(2, 0, 1), 0 if op == "prod" else [0, 2]),
            "expand": (mk(64, 1).expand(64, 1000), 1),
            "step": (mk(96, 33, 514)[::3, :, ::2], 1),
            "zero_d": (mk(1).reshape(()), None),
            "all": (mk(2, 3, 17, 129), None),
            "split": (mk(3, 4096), 1),
            "empty_out": (mk(0, 8), 1),
        }
        if op != "amax":
            cases["empty_reduction"] = (mk(64, 0), 1)
        tag = f"any_{op}"
        for name, (x, dims) in cases.items():
            with torch.backends.python_native.cutedsl.disabled():
                fn = getattr(torch, op)
                want = fn(x) if dims is None else fn(x, dims)
            # A transposed, non-unit-stride, offset out as well as the default one.
            strided = torch.empty(*want.shape[::-1], 2, device="cuda", dtype=want.dtype)
            strided = strided[..., 1].permute(tuple(reversed(range(want.dim()))))
            for out in (None, strided):
                with self.subTest(name=name, strided=out is not None):
                    kg._PLAN.clear()
                    got = kg.reduce_any(trait, tag, x, dims, want.dtype, out=out)
                    self.assertEqual(got, want)
                    if out is not None:
                        self.assertIs(got, out)
                    if name == "split":
                        self.assertEqual(_plan_tags(tag), {"gensplit1", "gensplit2"})

    @parametrize("path", ["split", "single"])
    def test_reduce_any_rounds_on_load(self, path):
        # 2**-26 underflows to zero in fp16, but n of them sum to the fp16-exact n * 2**-26.
        # Few long rows split; many short ones run one stage.
        shape = (8, 4096) if path == "split" else (4096, 64)
        x = torch.full(shape, 2.0**-26, device="cuda")
        trait = T.SumOps(acc=cutlass.Float32)
        with torch.backends.python_native.cutedsl.disabled():
            want = x.sum(1, dtype=torch.float16)
        f16 = torch.float16
        kg._PLAN.clear()
        got = kg.reduce_any(trait, "any_round", x, 1, f16, load_dtype=f16)
        self.assertEqual("gensplit1" in _plan_tags("any_round"), path == "split")
        self.assertEqual(got, want, atol=0, rtol=0)
        self.assertEqual(got, torch.zeros_like(got), atol=0, rtol=0)
        unrounded = kg.reduce_any(trait, "any_round", x, 1, torch.float16)
        total = torch.full_like(got, shape[1] * 2.0**-26)
        self.assertEqual(unrounded, total, atol=0, rtol=0)

    def test_reduce_any_replays(self):
        x = torch.full((64, 1001), 2.0**-26, device="cuda")[:, 1:]
        acc = cutlass.Float32
        trait = lambda: T.SumOps(acc=acc)  # noqa: E731
        f16 = torch.float16
        call_on = lambda t, cast=None: kg.replay_reduce(  # noqa: E731
            trait, "any_replay", t, 1, f16, catch_all=True, load_dtype=cast
        )
        call = lambda cast: call_on(x, cast)  # noqa: E731
        # load_dtype keys apart: rounded loads sum to zero, unrounded ones do not.
        for cast, total in ((f16, 0.0), (None, 1000 * 2.0**-26)):
            want = torch.full((64,), total, dtype=f16, device="cuda")
            self.assertEqual(call(cast), want)
            with _replays_only(self):
                self.assertEqual(call(cast), want)
        # Empty outputs and empty reductions record nothing replayable, so they rerun.
        for empty in (x[:0], x[:, :0]):
            want = torch.zeros(empty.shape[0], dtype=f16, device="cuda")
            for _ in range(2):
                self.assertEqual(call_on(empty), want)
            # The key's input metadata follows its five call fields: dtype, device, shape.
            keys = ("any_replay", empty.shape)
            replays = [r for k, r in kg._REPLAYS.items() if (k[0], k[7]) == keys]
            self.assertEqual(replays, [None])
        with self.assertRaisesRegex(AssertionError, "cannot return indices"):
            kg.reduce_any(T.ArgMaxOps(acc=acc), "any_idx", x, 1, torch.int64)

    def test_reduce_any_stages_outputs_that_alias_the_input(self):
        trait = T.SumOps(acc=cutlass.Float32)
        # A strided column and a dense row of x, short and long enough for each path.
        cases = (
            ("col_single", (512, 64), 1, lambda x: x[:, 0]),
            ("col_split", (8, 4096), 1, lambda x: x[:, 0]),
            ("row_single", (64, 512), 0, lambda x: x[0]),
        )
        for name, shape, dim, view in cases:
            with self.subTest(name=name):
                x = torch.randn(shape, device="cuda")
                with torch.backends.python_native.cutedsl.disabled():
                    want = x.sum(dim)
                out = view(x)
                got = kg.reduce_any(trait, "any_alias", x, dim, torch.float32, out=out)
                self.assertIs(got, out)
                self.assertEqual(got, want)
        x = torch.randn(64, 8, device="cuda")
        shared = torch.empty(1, device="cuda").expand(64)
        with self.assertRaisesRegex(AssertionError, "share memory"):
            kg.reduce_any(trait, "any_alias", x, 1, torch.float32, out=shared)

    def test_reduce_any_has_no_inner_tree_order(self):
        x = torch.randn(64, 1001, device="cuda")[:, 1:]
        trait = T.SumOps(acc=cutlass.Float32)
        call = lambda t: kg.reduce_any(trait, "any_order", t, 1, torch.float32)  # noqa: E731
        with mock.patch.dict(os.environ, {rt._INNER_TREE_ENV: "strict"}):
            with self.assertRaisesRegex(ValueError, "no inner-tree order"):
                call(x)
            # One-element and empty reductions have no order to honour.
            self.assertEqual(call(x[:, :1]), x[:, 0])
            self.assertEqual(call(x[:, :0]), torch.zeros(64, device="cuda"))

    def test_no_suppressed_asserts_survive(self):
        # Reject suppressed asserts directly because lint itself can be silenced.
        root = pathlib.Path(reductions.__file__).parent
        offenders = [
            f"{path.name}:{i}"
            for path in sorted(root.glob("*.py"))
            for i, line in enumerate(path.read_text().splitlines(), 1)
            if "noqa: S101" in line
        ]
        self.assertEqual(offenders, [])


class TestReplayRecords(TestCase):
    """Host-side cache and recording checks; they launch nothing."""

    def test_lru_cache_evicts_the_least_recently_used(self):
        cache = LRUCache(2)
        cache["a"], cache["b"] = 1, 2
        cache.get("a")
        cache["c"] = 3
        self.assertEqual(list(cache), ["a", "c"])
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.pop("a"), 1)
        self.assertEqual(list(cache), ["c"])
        self.assertIsNone(cache.pop("a", None))
        with self.assertRaisesRegex(KeyError, "'a'"):
            cache.pop("a")

    def test_cached_plan_keeps_the_first_stored_build(self):
        """A build that loses a race returns the plan already stored, not its own."""
        for cache in ({}, LRUCache(2)):

            def build():
                cache["k"] = "first"  # a concurrent build stored first
                return "second"

            self.assertEqual(cached_plan(cache, "k", build), "first")
            self.assertEqual(cache.get("k"), "first")

    def test_recordings_do_not_nest(self):
        x = torch.randn(8)
        with _L.recording(x), self.assertRaisesRegex(RuntimeError, "must not nest"):
            with _L.recording(x):
                pass

    def test_launch_record_declines(self):
        """Decline recordings a replay of the launches alone could not reproduce."""
        x = torch.randn(8)
        buf = torch.empty(8)
        record = _L.LaunchRecord(x)
        record.add(None, 0, x, (buf,))
        self.assertIsNotNone(record.finish([buf[:4]]))
        # A launch may read an earlier launch's output.
        record = _L.LaunchRecord(x)
        record.add(None, 0, x, (buf,))
        record.add(None, 0, [buf], ())
        self.assertIsNotNone(record.finish([buf]))
        # A torch-op result returned without a launch writing it.
        self.assertIsNone(record.finish([buf.clone()]))
        # Outputs must view distinct buffers.
        record = _L.LaunchRecord(x)
        record.add(None, 0, x, (buf,))
        self.assertIsNone(record.finish([buf, buf[:4]]))
        # A storage first seen as both input and output of one launch.
        record = _L.LaunchRecord(x)
        record.add(None, 0, [buf], (buf,))
        self.assertIsNone(record.finish([buf]))
        cases = {
            # A launch reads a torch-op result before any launch writes it.
            "torch_op_input": (x * 2, ()),
            "dtype_view": ([buf.view(torch.int32)], ()),
            "tuple_hidden": (x, ((buf,),)),
        }
        for name, (ins, args) in cases.items():
            with self.subTest(name):
                record = _L.LaunchRecord(x)
                record.add(None, 0, x, (buf,))
                record.add(None, 0, ins, args)
                self.assertIsNone(record.finish([buf]))


instantiate_parametrized_tests(TestKernelGeneral)

if __name__ == "__main__":
    run_tests()
