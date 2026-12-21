# Owner(s): ["module: dsl-native-ops"]
#
# Inner-tree order promises upstream's exact sum and prod bits, not closeness; the norm2
# goldens pin this kernel's own mul.rn leaves. The opt-in gate leaves unsupported
# configurations on the default order; explicit requests raise.

import hashlib
import os
import sys
import unittest
from contextlib import contextmanager
from functools import partial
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


if not TEST_CUTEDSL:
    sys.stderr.write("CuTeDSL not available\n")
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("CuTeDSL not available")

import cutlass

from torch._native.ops.reductions import (
    kernel_general as kg,
    kernel_rowtile as rt,
    tile,
    traits as T,
)


@contextmanager
def _order_on():
    prev = os.environ.get(rt._INNER_TREE_ENV)
    os.environ[rt._INNER_TREE_ENV] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(rt._INNER_TREE_ENV, None)
        else:
            os.environ[rt._INNER_TREE_ENV] = prev


# Pinned bits outlive the temporary reference. This pairwise matrix covers every plan
# shape and crosses each operation and dtype through ragged and split paths.
_GOLDEN = {
    # --- norm2 (mul.rn leaves, so these bits do not depend on FMA contraction) ---
    ("norm2", "bfloat16", 8, 27): "16318bb9f336509e",
    ("norm2", "bfloat16", 8, 1024): "87399980aa7e3a22",
    ("norm2", "bfloat16", 8, 4097): "f8a3ab3b08181373",
    ("norm2", "bfloat16", 8, 100003): "7685627c784e7905",
    ("norm2", "float32", 8, 27): "ac2e163ab7294f7d",
    ("norm2", "float32", 8, 1024): "7ce6e3bd35d09470",
    ("norm2", "float32", 8, 4097): "b8d192239fc0a447",
    ("norm2", "float32", 8, 100003): "221e4548bccabcf9",
    ("norm2", "float64", 8, 27): "ba17e3c6c9e15c56",
    ("norm2", "float64", 8, 1024): "251da3e8d9f81d02",
    ("norm2", "float64", 8, 4097): "3c6103bfc0832300",
    ("norm2", "float64", 8, 100003): "85739099f72f7f3f",
    # --- sum ---
    ("sum", "float16", 8, 27): "57a3f67d5fd8f69d",
    ("sum", "float16", 8, 1024): "78a863f321707ebf",
    ("sum", "float16", 8, 4097): "0532ce6becb24fef",
    ("sum", "float16", 8, 100003): "7ca7afe152551d32",
    ("sum", "bfloat16", 8, 27): "6b35fadfb1131edf",
    ("sum", "bfloat16", 8, 1024): "e8368cc6128dc8ea",
    ("sum", "bfloat16", 8, 4097): "d82d5a0eec1a9342",
    ("sum", "bfloat16", 8, 100003): "dd0d994c351ef3d0",
    ("sum", "float32", 8, 4): "73ad01782c9262c4",
    ("sum", "float32", 8, 16): "88f7e0f77961255e",
    ("sum", "float32", 8, 27): "56b42ce6ec0dd5a2",
    ("sum", "float32", 8, 33): "2a38ee077ed8f5eb",
    ("sum", "float32", 8, 128): "1008f735a4f08798",
    ("sum", "float32", 8, 1024): "a648cd0f3c75779a",
    ("sum", "float32", 8, 4096): "c21308629158fe30",
    ("sum", "float32", 8, 4097): "61219bb1c29abdf9",
    ("sum", "float32", 8, 8192): "8928a0edee31a8e6",
    ("sum", "float32", 8, 20000): "dd3c69b9b0dd6d1e",
    ("sum", "float32", 8, 40000): "00f118660d7a6ecf",
    ("sum", "float32", 8, 100003): "7c81ed5e86748261",
    ("sum", "float32", 3, 262144): "43932e982470bb77",
    ("sum", "float64", 8, 27): "684f413c34ebd347",
    ("sum", "float64", 8, 1024): "f6d308aea49a3796",
    ("sum", "float64", 8, 4097): "986dedef9c2f194b",
    ("sum", "float64", 8, 100003): "93bc7250f8575381",
    # --- prod ---
    ("prod", "float16", 8, 4097): "68d56137046f20c2",
    ("prod", "float16", 8, 100003): "597360c473583df4",
    ("prod", "bfloat16", 8, 4097): "6289b8ed7493445d",
    ("prod", "bfloat16", 8, 100003): "6ab8e4d173cde603",
    ("prod", "float32", 8, 16): "6890938d89593965",
    ("prod", "float32", 8, 1024): "77f1b0239bc269fb",
    ("prod", "float32", 8, 4097): "a323b3f23861149f",
    ("prod", "float32", 8, 20000): "d04a833d3ef3875b",
    ("prod", "float32", 8, 100003): "4cef96575c26539a",
    ("prod", "float64", 8, 4097): "35f8e0d3a5f71bdc",
    ("prod", "float64", 8, 100003): "de84b76fd6125a71",
}


def _golden_input(m, n, dtype, prod):
    """Reproduce the table input: rounded, RNG-free, and aperiodic through the largest row."""
    v = torch.arange(m * n, device="cuda", dtype=torch.float64).reshape(m, n)
    vals = ((v % 29) - 14) / 29 + ((v % 7) - 3) / 13 + ((v % 4093) - 2046) / 4093 / 4
    if prod:
        # Bound the product without rounding narrow factors to 1.
        vals = 1.0 + vals / max(8.0, n**0.5)
    return vals.to(dtype).contiguous()


def _sha(t):
    # Hash raw bytes because NumPy lacks bfloat16 and bits are the contract.
    b = t.cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(b).hexdigest()[:16]


def _trait_key(trait):
    return f"inner_tree_test_{trait.__name__}"


@unittest.skipUnless(TEST_CUDA, "CUDA required")
@unittest.skipUnless(SM90OrLater, "Hopper+ required")
class TestInnerTreeOrder(TestCase):
    def _run(self, trait, x, key=None):
        acc = cutlass.Float64 if x.dtype is torch.float64 else cutlass.Float32
        (got,) = rt.reduce_row_tile(
            trait(acc=acc), key or _trait_key(trait), x, [x.dtype], order="inner_tree"
        )
        return got

    def test_off_by_default(self):
        self.assertFalse(rt.inner_tree_order_enabled())

    def test_plan_covers_every_n(self):
        # Every N needs a plan or silently keeps launch order. Enforce MAX_UNROLL because
        # TileMap raises above it.
        for itemsize in (2, 4, 8):
            for n in (1, 2, 3, 7, 8, 17, 33, 127, 1000, 8191, 8192, 24577, 10**6):
                for m in (1, 1024):
                    with self.subTest(itemsize=itemsize, n=n, m=m):
                        plan = rt.itree_plan(n, m, itemsize)
                        self.assertIsNotNone(plan)
                        for tm in plan.tms:
                            self.assertLessEqual(tm.vec * tm.loads, tile.MAX_UNROLL)

    @parametrize("op", ["sum", "prod", "norm2"])
    def test_exact_bits_match_golden(self, op):
        dtypes = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float64": torch.float64,
        }
        prod = op == "prod"
        trait = {"sum": T.SumOps, "prod": T.ProdOps, "norm2": partial(T.NormOps, 2)}[op]
        checked = 0
        for (kop, dname, m, n), want in _GOLDEN.items():
            if kop != op:
                continue
            dtype = dtypes[dname]
            with self.subTest(dtype=dname, shape=(m, n)):
                x = _golden_input(m, n, dtype, prod)
                got = self._run(trait, x, f"inner_tree_test_{op}")
                torch.cuda.synchronize()
                kind = rt.itree_plan(n, m, x.element_size()).shape
                self.assertEqual(
                    _sha(got),
                    want,
                    f"{op} {dname} ({m}, {n}) [{kind}]: bit pattern changed",
                )
                checked += 1
        self.assertGreater(checked, 0)

    def test_signed_zero_per_shape(self):
        # A stray identity changes -0.0 to +0.0. The reference DAG seeds only multirow.
        for m, n, bits in (
            (256, 8, -(2**31)),
            (256, 1024, 0),
            (64, 100000, 0),
        ):
            with self.subTest(shape=(m, n), shape_kind=rt.itree_plan(n, m, 4).shape):
                x = torch.full((m, n), -0.0, device="cuda")
                got = self._run(T.SumOps, x)
                self.assertEqual(
                    got.view(torch.int32),
                    torch.full((m,), bits, device="cuda", dtype=torch.int32),
                )

    # B200 is the only profile that stages split batches; force it on every SM90+ device.
    @parametrize("name", ["float16_sum", "var_mean", "negzero_sum"])
    def test_staged_split_preserves_reduction_trees(self, name):
        """Ensure split staging keeps the same tree as the corresponding direct fold."""
        with mock.patch.object(rt, "_itree_arch", return_value=rt._ITREE_ARCH[(10, 0)]):
            m, n = 3, 1 << 18
            x = torch.randn(m, n, device="cuda")
            self.assertEqual(rt.itree_plan(n + 1, m, 4, device=x.device).stage_e, 0)
            self.assertEqual(rt.itree_plan(n, m, 8, device=x.device).stage_e, 0)
            trait, src, out_dtypes = {
                "float16_sum": (T.SumOps(), x.to(torch.float16), [torch.float16]),
                "var_mean": (T.VarMeanOps(), x, [torch.float32, torch.float32]),
                "negzero_sum": (T.SumOps(), torch.full_like(x, -0.0), [torch.float32]),
            }[name]
            staged = rt.itree_plan(n, m, src.element_size(), device=x.device)
            unstaged = rt.itree_plan(
                n, m, src.element_size(), stage=False, device=x.device
            )
            self.assertGreater(staged.stage_e, 0)
            nouts = len(out_dtypes)
            got = rt._run_itree(
                trait, f"staged_split_{name}", src, out_dtypes, staged, nouts
            )
            ref = rt._run_itree(
                trait, f"unstaged_split_{name}", src, out_dtypes, unstaged, nouts
            )
            torch.cuda.synchronize()
            for actual, expected in zip(got, ref):
                self.assertEqual(
                    actual.cpu().view(torch.uint8), expected.cpu().view(torch.uint8)
                )

    def test_order_is_reproducible_across_batch(self):
        # An N-only DAG makes each row independent of batch size, unlike the default order.
        n = 4096
        big = torch.randn(64, n, device="cuda")
        trait = T.SumOps(acc=cutlass.Float32)
        (whole,) = rt.reduce_row_tile(
            trait, _trait_key(T.SumOps), big, [torch.float32], order="inner_tree"
        )
        for m in (1, 3, 16):
            with self.subTest(rows=m):
                part = big[:m].contiguous()
                (sub,) = rt.reduce_row_tile(
                    trait,
                    _trait_key(T.SumOps),
                    part,
                    [torch.float32],
                    order="inner_tree",
                )
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(sub.view(torch.int32), whole[:m].view(torch.int32)),
                    f"rows={m}: the order's bits changed with the batch size",
                )

    @parametrize("m", [1, 33])
    def test_async_combine_short_blocks_preserve_bits(self, m):
        """Handle short async-combine blocks without reading padded partials as data."""
        n = 1 << 20
        torch.manual_seed(0)
        x = torch.randn(m, n, device="cuda")
        with mock.patch.object(rt, "_itree_arch", return_value=rt._ITREE_ARCH[(10, 0)]):
            plan = rt.itree_plan(n, m, 4, device=x.device)
            trait = T.SumOps(acc=cutlass.Float32)
            combine = rt.itree_combine_plan(plan, 4, x.device, nrows=m, trait=trait)
            self.assertGreater(combine.combine_tile, 0)
            got = self._run(T.SumOps, x)
        with mock.patch.object(
            rt, "_itree_arch", return_value=rt._ITREE_ARCH["default"]
        ):
            ref = self._run(T.SumOps, x)
        self.assertEqual(got.view(torch.int32), ref.view(torch.int32))

    @parametrize("name", ["contiguous", "strided", "strided_welford"])
    def test_grouped_combine_matches_the_default_chain(self, name):
        """Fold split partials in grouped global-memory links with the default chain's bits."""
        grouped = rt._ITREE_ARCH[(10, 0)]._replace(combine_async=0)
        torch.manual_seed(0)
        base = torch.randn(3, 2 << 20, device="cuda")
        trait, x = {
            "contiguous": (T.SumOps, base[:, : 1 << 20].contiguous()),
            "strided": (T.SumOps, base[:, ::2]),
            "strided_welford": (T.WelfordOps, base[:, ::2]),
        }[name]
        key, contiguous = f"inner_tree_test_grouped_{name}", x.is_contiguous()
        op = trait(acc=cutlass.Float32)

        def reduce():
            if contiguous:
                (out,) = rt.reduce_row_tile(op, key, x, [x.dtype], order="inner_tree")
                return out
            with _order_on():
                return kg.reduce_dim(op, key, x, [1], x.dtype)

        m, n = x.shape
        with mock.patch.object(rt, "_itree_arch", return_value=grouped):
            # The plans the launch builds; general addressing cannot stage rows.
            stage = None if contiguous else False
            plan = rt.trait_itree_plan(op, n, m, 4, stage=stage, device=x.device)
            combine = rt.itree_combine_plan(plan, 4, nrows=m, trait=op)
            got = reduce()
        self.assertGreater(combine.combine_grp, 1)
        self.assertEqual(combine.combine_tile, 0)
        self.assertEqual(combine.rows_per_block, rt._MULTIROW_ROWS_PER_BLOCK)
        # Stage two compiled this plan: row keys end with its sig, and general keys have
        # the partials' alignments after it.
        if contiguous:
            sigs = {k[-1] for k in rt._CACHE if k[:2] == ("rowitree2", key)}
        else:
            sigs = {k[-2] for k in kg._COMPILE_CACHE if k[1:3] == ("genitree2", key)}
        self.assertIn(combine.sig, sigs)
        with mock.patch.object(
            rt, "_itree_arch", return_value=rt._ITREE_ARCH["default"]
        ):
            ref = reduce()
        self.assertEqual(got.view(torch.int32), ref.view(torch.int32))

    @parametrize("layout", ["row_stride", "storage_offset"])
    def test_misaligned_rows_skip_row_staging(self, layout):
        """Serve misaligned multirow inputs unstaged; cp.async needs aligned rows."""
        torch.manual_seed(0)
        if layout == "row_stride":
            x = torch.randn(4096, 33, device="cuda")[:, :32]
        else:
            x = torch.randn(4096 * 32 + 1, device="cuda")[1:].view(4096, 32)
        with mock.patch.object(rt, "_itree_arch", return_value=rt._ITREE_ARCH[(9, 0)]):
            self.assertTrue(rt.itree_plan(32, 4096, 4).stage_rows)
            got = self._run(T.SumOps, x)
            ref = self._run(T.SumOps, x.contiguous())
        self.assertEqual(got.view(torch.int32), ref.view(torch.int32))

    @parametrize("name", ["sum_fp32", "sum_fp16", "var_mean_fp32"])
    def test_row_staging_matches_the_unstaged_fold(self, name):
        """Stage 128-byte rows, including a short last block, to the unstaged bits."""
        trait, dtype, n, nouts = {
            "sum_fp32": (T.SumOps(acc=cutlass.Float32), torch.float32, 32, 1),
            "sum_fp16": (T.SumOps(acc=cutlass.Float32), torch.float16, 64, 1),
            "var_mean_fp32": (T.VarMeanOps(acc=cutlass.Float32), torch.float32, 32, 2),
        }[name]
        m = 4096 + 37  # not a multiple of the 128 rows per staged block
        x = torch.randn(m, n, device="cuda", dtype=dtype)
        outs = {}
        for profile in ((9, 0), "default"):
            arch = rt._ITREE_ARCH[profile]
            with mock.patch.object(rt, "_itree_arch", return_value=arch):
                self.assertEqual(
                    rt.itree_plan(n, m, x.element_size()).stage_rows,
                    profile != "default",
                )
                outs[profile] = rt.reduce_row_tile(
                    trait,
                    f"rowstage_{name}_{profile}",
                    x,
                    [dtype] * nouts,
                    nouts=nouts,
                    order="inner_tree",
                )
        for g, w in zip(outs[(9, 0)], outs["default"]):
            self.assertEqual(g.view(torch.int16), w.view(torch.int16))

    def test_no_plan_pairs_an_exact_tile_with_a_bound_or_an_offset_base(self):
        # Exact only covers the tile's N from column 0; a bound or offset invalidates its
        # unpredicated load. No plan may pair them because wrong columns can look plausible.
        checked = paired = 0
        for itemsize in (2, 4, 8):
            for n in list(range(1, 512)) + [
                1024,
                2048,
                4097,
                8192,
                40000,
                100003,
                262144,
            ]:
                for m in (1, 8, 256, 4096):
                    plan = rt.itree_plan(n, m, itemsize)
                    if plan is None:
                        continue
                    for b, tm in enumerate(plan.tms):
                        checked += 1
                        if tm.vec * tm.loads * tm.threads_per_row != tm.N:
                            continue  # not exact: takes the predicated path either way
                        base = plan.batches[b][0] if b < len(plan.batches) else 0
                        paired += plan.shape == "split" or bool(base)
        self.assertGreater(checked, 1000, "the sweep stopped covering plans")
        self.assertEqual(
            paired,
            0,
            "a plan now pairs an exact tile with a bound or an offset base; tile.load's "
            "unpredicated wide load does not consult either",
        )

    def test_golden_input_can_detect_a_reorder(self):
        # Verify the input distinguishes orders in fp32/fp64; narrowing can erase differences.
        cases = [
            ("sum", torch.float32, 8, 16),
            ("sum", torch.float64, 8, 1024),
            ("prod", torch.float64, 8, 4097),
            ("prod", torch.float32, 3, 100003),
        ]
        for op, dtype, m, n in cases:
            trait = T.ProdOps if op == "prod" else T.SumOps
            acc = cutlass.Float64 if dtype is torch.float64 else cutlass.Float32
            with self.subTest(op=op, dtype=dtype, shape=(m, n)):
                x = _golden_input(m, n, dtype, op == "prod")
                (tree,) = rt.reduce_row_tile(
                    trait(acc=acc),
                    _trait_key(trait),
                    x,
                    [dtype],
                    order="inner_tree",
                )
                (launch,) = rt.reduce_row_tile(
                    trait(acc=acc), _trait_key(trait), x, [dtype]
                )
                torch.cuda.synchronize()
                self.assertNotEqual(
                    _sha(tree),
                    _sha(launch),
                    "the golden input cannot distinguish the two fold orders, so the "
                    "pinned hashes would pass with the wrong DAG",
                )

    def test_the_gate_routes_the_dispatcher_through_the_order(self):
        # Test dispatcher routing because wrong paths still compute valid reductions.
        for m, n in [(524288, 16), (64, 100000), (8192, 1024)]:
            with self.subTest(shape=(m, n)):
                x = torch.randn(m, n, device="cuda")
                want = self._run(T.SumOps, x)
                with _order_on():
                    self.assertTrue(rt.inner_tree_order_enabled())
                    got = kg.reduce_dim(
                        T.SumOps(acc=cutlass.Float32),
                        _trait_key(T.SumOps),
                        x,
                        [1],
                        torch.float32,
                    )
                torch.cuda.synchronize()
                self.assertEqual(
                    _sha(got.reshape(-1)),
                    _sha(want),
                    f"({m}, {n}) [{rt.itree_plan(n, m, 4).shape}]: the dispatcher served this "
                    "with the launch-shape order while the gate was on",
                )

    def test_pitched_and_channels_last_rows_take_the_row_order(self):
        # TI views both as (rows, N) at a runtime pitch: the row DAG serves them with the
        # packed copy's bits (the indexed decode would match the bits too, so check the
        # caches).
        base = torch.randn(64, 1032, device="cuda")
        cl = torch.randn(4, 16, 6, 6, device="cuda")
        cl = cl.contiguous(memory_format=torch.channels_last)
        cases = (
            ("pitched", base[:, :1024], base[:, :1024].contiguous()),
            ("channels_last", cl, cl.permute(0, 2, 3, 1).reshape(-1, 16)),
        )
        for name, x, rows in cases:
            with self.subTest(name):
                key = f"inner_tree_test_rows_{name}"
                want = self._run(T.SumOps, rows)
                with _order_on():
                    got = kg.reduce_dim(
                        T.SumOps(acc=cutlass.Float32), key, x, [1], torch.float32
                    )
                self.assertEqual(
                    got.reshape(-1).view(torch.int32), want.view(torch.int32)
                )
                self.assertTrue(any(key in k for k in rt._CACHE))
                self.assertFalse(any(key in k for k in kg._COMPILE_CACHE))

    @serialTest()
    @largeTensorTest("9GB", device="cuda")
    def test_wide_load_bound_does_not_wrap_at_int32_max(self):
        # The last padded vector starts at N, where base + vec reaches 2**31; ending the
        # row at its allocation's end makes an over-wide load fault.
        n = 2**31 - 4
        x = torch.ones(2**31, device="cuda")[4:]
        got = self._run(T.SumOps, x.view(1, n))
        self.assertEqual(got.double().item(), float(n), atol=0, rtol=1e-6)

    # Step 2 takes the strided general route; n = 1 coalesces away and needs no step 2.
    @parametrize("n,step", [(1, 1), (127, 1), (127, 2), (4096, 1), (4096, 2)])
    def test_welford_infinities_give_nan_like_aten(self, n, step):
        # With an m2 = 0 leaf, a lone infinity gives var 0 and a last-position one +inf.
        # Rows cycle through +inf last, -inf mid, NaN first, +inf first with -inf last,
        # and finite.
        x = torch.randn(20, n * step, device="cuda")[:, ::step]
        x[0::5, -1] = torch.inf
        x[1::5, n // 2] = -torch.inf
        x[2::5, 0] = torch.nan
        x[3::5, 0], x[3::5, -1] = torch.inf, -torch.inf
        with torch.backends.python_native.cutedsl.disabled():
            want = x.double().var(dim=1, correction=0).float()
        trait = T.WelfordOps(correction=0, acc=cutlass.Float32)
        key = f"inner_tree_test_welford_inf_{step}"
        with _order_on():
            got = kg.reduce_dim(trait, key, x, [1], torch.float32)
        self.assertEqual(got, want, atol=1e-5, rtol=1e-5)

    @parametrize(
        "name",
        [
            "strided",
            "welford_strided",
            "full_strided",
            "multidim",
            "offset",
            "multirow",
            "two_kept",
            "bf16",
            "var_mean",
        ],
    )
    def test_indexed_reduction_dims_preserve_the_order(self, name):
        """Preserve fold order when arbitrary reduction dimensions require index decode."""
        base = torch.randn(8, 65538, device="cuda")
        x2 = torch.randn(5, 7, 9, device="cuda")
        x3 = torch.randn(3, 600, 50, device="cuda")
        short = torch.randn(5, 300, device="cuda")
        half = base.bfloat16()
        cases = {
            "strided": (T.SumOps, base[:, ::2], [1], base[:, ::2].contiguous()),
            "welford_strided": (
                T.WelfordOps,
                base[:4, ::2],
                [1],
                base[:4, ::2].contiguous(),
            ),
            "full_strided": (
                T.SumOps,
                base[:4, ::2],
                None,
                base[:4, ::2].contiguous().reshape(1, -1),
            ),
            "multidim": (
                T.SumOps,
                x2,
                [0, 2],
                x2.permute(1, 0, 2).contiguous().reshape(7, 45),
            ),
            "offset": (T.SumOps, base[1:5, 1::2], [1], base[1:5, 1::2].contiguous()),
            "multirow": (T.SumOps, short, [0], short.t().contiguous()),
            "two_kept": (T.SumOps, x3, [1], x3.permute(0, 2, 1).reshape(150, 600)),
            "bf16": (T.SumOps, half[:, ::2], [1], half[:, ::2].contiguous()),
            "var_mean": (T.VarMeanOps, base[:4, ::2], [1], base[:4, ::2].contiguous()),
        }
        trait, x, dims, rows = cases[name]
        if name == "multirow":
            self.assertEqual(rt.itree_plan(5, 300, 4, stage=False).shape, "multirow")
        key = f"inner_tree_test_indexed_{name}"
        nouts = getattr(trait, "nouts", 1)
        dtypes = [torch.float32] * nouts
        op = trait(acc=cutlass.Float32)
        want = rt.reduce_row_tile(op, key, rows, dtypes, nouts, order="inner_tree")
        with _order_on():
            if nouts == 2:
                got = kg.reduce_dim2(op, key, x, dims, dtypes)
            else:
                got = (kg.reduce_dim(op, key, x, dims, dtypes[0]),)
        for g, w in zip(got, want, strict=True):
            self.assertEqual(g.reshape(-1).view(torch.int32), w.view(torch.int32))

    @parametrize("gate", [False, True])
    def test_index_traits_number_reduced_dims_logically(self, gate):
        """Index traits return ATen's index into the logical reshape even when TI merges
        the reduced axes in storage order."""
        y = torch.randn(48, 40, device="cuda")
        z = torch.randn(6, 50, 7, device="cuda").permute(2, 0, 1)
        cases = (
            (y.t(), [0, 1], y.t().reshape(1, -1)),
            (z, [0, 2], z.permute(1, 0, 2).reshape(6, -1)),
        )
        env = {rt._INNER_TREE_ENV: "1" if gate else "0"}
        for x, dims, rows in cases:
            with self.subTest(shape=tuple(x.shape), dims=dims):
                with mock.patch.dict(os.environ, env):
                    got = kg.reduce_dim(
                        T.ArgMaxOps(acc=cutlass.Float32),
                        "inner_tree_test_logical_index",
                        x,
                        dims,
                        torch.int32,
                    )
                want = rows.argmax(1).to(torch.int32)
                self.assertEqual(got.reshape(-1), want)

    def test_indexed_split_cache_distinguishes_partial_dtypes(self):
        """Compile distinct stage-one launchers when accumulator dtypes differ, and
        allocate Int64 partials."""
        base = torch.arange(2 * 65538, device="cuda").reshape(2, 65538) % 17
        x = base.float()[:, ::2]
        key = "inner_tree_test_partial_dtype_cache"
        for itemsize in (4, 8):
            plan = rt.itree_plan(32769, 2, itemsize, stage=False)
            self.assertEqual(plan.shape, "split")
        for acc, src, dtype in (
            (cutlass.Float32, x, torch.float32),
            (cutlass.Float64, x, torch.float64),
            (cutlass.Int64, base[:, ::2], torch.int64),
        ):
            with _order_on():
                got = kg.reduce_dim(T.SumOps(acc=acc), key, src, [1], dtype)
            with torch.backends.python_native.cutedsl.disabled():
                want = src.sum(dim=1, dtype=dtype)
            self.assertEqual(got, want)
        # Each ran the indexed split path with its own stage-one kernel.
        stage1 = [k for k in kg._COMPILE_CACHE if k[1:3] == ("genitree1", key)]
        self.assertEqual(len(stage1), 3)

    def test_strided_rows_use_the_trait_plan(self):
        """Serve strided ragged rows with the same trait-tuned DAG as contiguous rows."""
        x = torch.randn(64, 2 * 4097, device="cuda", dtype=torch.float16)[:, ::2]
        trait = T.SumOps(acc=cutlass.Float32)
        key = "inner_tree_test_strided_trait_plan"
        b200 = rt._ITREE_ARCH[(10, 0)]
        with _order_on(), mock.patch.object(rt, "_itree_arch", return_value=b200):
            plan = rt.trait_itree_plan(trait, 4097, 64, 2, stage=False, device=x.device)
            strided = kg.reduce_dim(trait, key, x, [1], torch.float16)
        # The plans differ only in kchunk, which is bit-neutral, so check that the
        # strided launch compiled the trait plan: its key ends with the plan's sig.
        self.assertEqual(plan.kchunk, 2)
        sigs = {k[-1] for k in kg._COMPILE_CACHE if k[1:3] == ("genitree", key)}
        self.assertIn(plan.sig, sigs)
        with _order_on():
            contiguous = kg.reduce_dim(trait, key, x.contiguous(), [1], torch.float16)
        self.assertEqual(strided.view(torch.int16), contiguous.view(torch.int16))

    def test_multi_field_and_two_output_traits_under_the_order(self):
        # Exercise per-field staging/partials, two outputs from one accumulator, and ragged
        # identity padding. Compare only plumbing with launch order because the DAGs differ.
        x = torch.randn(64, 4097, device="cuda")
        cases = [
            ("welford", T.WelfordOps, {"correction": 1}, 1, [torch.float32]),
            ("var_mean", T.VarMeanOps, {"correction": 1}, 2, [torch.float32] * 2),
            ("max_dim", T.MaxDimOps, {}, 2, [torch.float32, torch.int32]),
        ]
        for label, trait, kw, nouts, out_dtypes in cases:
            with self.subTest(trait=label):
                tree = rt.reduce_row_tile(
                    trait(acc=cutlass.Float32, **kw),
                    f"inner_tree_test_{label}",
                    x,
                    out_dtypes,
                    nouts=nouts,
                    order="inner_tree",
                )
                launch = rt.reduce_row_tile(
                    trait(acc=cutlass.Float32, **kw),
                    f"inner_tree_test_{label}",
                    x,
                    out_dtypes,
                    nouts=nouts,
                )
                torch.cuda.synchronize()
                self.assertEqual(len(tree), nouts)
                for k, (a, b) in enumerate(zip(tree, launch)):
                    # Compare indices exactly so tolerance cannot hide a wrong field buffer.
                    if a.dtype in (torch.int32, torch.int64):
                        self.assertEqual(a, b, msg=f"{label} field {k}")
                    else:
                        torch.testing.assert_close(
                            a, b, atol=1e-4, rtol=1e-4, msg=f"{label} field {k}"
                        )

    def test_tree_fold_matches_the_serial_fold_for_every_value_trait(self):
        # Trait law: combine(leaf(a), leaf(b)) == reduce(reduce(init(), a), b).
        # Otherwise tree order can fold raw values into plausible wrong results.
        x = (
            torch.rand(64, 512, device="cuda") + 0.5
        )  # positive: prod / norm stay finite
        cases = [
            ("sum", T.SumOps, {}),
            ("prod", T.ProdOps, {}),
            ("mean", T.MeanOps, {}),
            ("nansum", T.NanSumOps, {}),
            ("norm2", T.NormOps, {"p": 2.0}),
            ("norm3", T.NormOps, {"p": 3.0}),
            ("all", T.AllOps, {}),
            ("any", T.AnyOps, {}),
            ("count_nonzero", T.CountNonzeroOps, {}),
            ("absmax", T.AbsMaxOps, {}),
            ("absmin", T.AbsMinOps, {}),
            ("amax", T.AMaxOps, {}),
            ("amin", T.AMinOps, {}),
        ]
        for label, trait, kw in cases:
            with self.subTest(trait=label):
                (serial,) = rt.reduce_row_tile(
                    trait(acc=cutlass.Float32, **kw),
                    f"inner_tree_test_{label}",
                    x,
                    [torch.float32],
                )
                (tree,) = rt.reduce_row_tile(
                    trait(acc=cutlass.Float32, **kw),
                    f"inner_tree_test_{label}",
                    x,
                    [torch.float32],
                    order="inner_tree",
                )
                torch.testing.assert_close(tree, serial, atol=1e-4, rtol=1e-4)

    def test_staging_is_actually_used_in_the_mid_band(self):
        # Bit-neutral hashes cannot prove staging ran. Check its gate and both exclusions.
        for n in (1024, 2048, 4096, 8192):
            with self.subTest(n=n, staged=True):
                self.assertGreater(rt.itree_plan(n, 4096, 4).stage_e, 0)
        # A ragged row cannot declare cp.async's statically 16-byte-aligned source.
        self.assertEqual(rt.itree_plan(4097, 4096, 4).stage_e, 0)
        # Multi-batch is outside single-batch tiling; derive N from the plan.
        multi = next(
            n
            for n in range(9216, 65536, 1024)
            if (p := rt.itree_plan(n, 4096, 4)) is not None
            and p.shape == "looped"
            and len(p.batches) > 1
        )
        self.assertEqual(rt.itree_plan(multi, 4096, 4).stage_e, 0)

    def test_staged_fold_pads_a_short_row_bitwise(self):
        # span > N exercises identity padding through cp.async tail redirection and refill.
        # Compare bits because reading live data for padding can still look plausible.
        staged = [
            n
            for n in (1056, 3072, 6144)
            if (p := rt.itree_plan(n, 256, 4)) is not None and p.stage_e > 0
        ]
        self.assertTrue(staged, "no staged shape in the sweep -- the gate has moved")
        for n in staged:
            plan = rt.itree_plan(n, 256, 4)
            with self.subTest(
                n=n, span=plan.tms[0].vec * plan.tms[0].loads * plan.wpr * 32
            ):
                x = torch.randn(256, n, device="cuda")
                (got,) = rt.reduce_row_tile(
                    T.SumOps(acc=cutlass.Float32),
                    _trait_key(T.SumOps),
                    x,
                    [torch.float32],
                    order="inner_tree",
                )
                unstaged = rt.itree_plan(n, 256, 4, stage=False)
                (want,) = rt._run_itree(
                    T.SumOps(acc=cutlass.Float32),
                    _trait_key(T.SumOps),
                    x,
                    [torch.float32],
                    unstaged,
                )
                self.assertTrue(
                    torch.equal(got.view(torch.int32), want.view(torch.int32)),
                    f"N={n}: staged fold changed the bit pattern",
                )


instantiate_parametrized_tests(TestInnerTreeOrder)


if __name__ == "__main__":
    run_tests()
