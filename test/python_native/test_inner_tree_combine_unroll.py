# Owner(s): ["module: dsl-native-ops"]

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch.testing._internal.common_cuda import SM90OrLater, TEST_CUDA
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TEST_CUTEDSL,
    TestCase,
)


@unittest.skipUnless(TEST_CUTEDSL, "requires CuTeDSL")
class TestInnerTreeCombineUnroll(TestCase):
    hw_classification = HardwareClassification.CUDA

    @parametrize(
        "unroll,rows",
        [(0, 1), (64, 33), (4096, 1)],
    )
    def test_unroll_preserves_staging_geometry(self, unroll, rows):
        """Apply combine unroll without changing the selected staging geometry."""
        import cutlass

        from torch._native.ops.reductions import kernel_rowtile as rt, traits as T

        policy = rt._ITREE_ARCH[(10, 0)]._replace(combine_unroll=0)
        split = rt._ItreePlan(
            "split", 4, 16, 4, 2, (), (), (8192, 8192, 8192, 512, 512)
        )
        caps = SimpleNamespace(smem_per_block_optin=232448)
        unrolled = policy._replace(combine_unroll=unroll)
        kwargs = dict(trait=T.WelfordOps(acc=cutlass.Float32), nrows=rows)
        with mock.patch.object(rt._hw, "caps", return_value=caps):
            baseline = rt.itree_combine_plan(split, 4, arch=policy, **kwargs)
            plan = rt.itree_combine_plan(split, 4, arch=unrolled, **kwargs)
        self.assertGreater(plan.combine_tile, 0)
        self.assertEqual(plan.combine_unroll, min(unroll, plan.combine_tile))
        self.assertEqual(plan._replace(combine_unroll=0), baseline)

    @parametrize(
        "updates,error",
        [
            ({"combine_unroll": -1}, "combine_unroll"),
            ({"combine_rpb": 64}, "combine_rpb"),
            (
                {"uniform_combine": "weight"},
                r"^uniform_combine must be one of \('off', 'counts', 'weights'\), "
                r"got 'weight'$",
            ),
        ],
        name_fn=lambda u, e: next(iter(u)),
    )
    def test_invalid_policy(self, updates, error):
        """Reject a negative unroll, async staging with more rows than copying lanes and
        an unknown uniform_combine mode."""
        import cutlass

        from torch._native.ops.reductions import kernel_rowtile as rt, traits as T

        policy = rt._ITREE_ARCH[(10, 0)]._replace(**updates)
        trait = T.SumOps(acc=cutlass.Float32)
        with self.assertRaisesRegex(ValueError, error):
            rt.itree_combine_plan(None, 4, arch=policy, trait=trait)

    @parametrize(
        "count,last,key,mode,staged",
        [
            (8192, 8192, "welford", "counts", True),
            (8192, 8192, "welford", "weights", True),
            (8192, 8191, "welford", "weights", True),
            (8192, 8192, "sum", "weights", True),
            (8192, 8192, "fp64", "weights", True),
            # Without a staged tile the count field stays.
            (8192, 8192, "welford", "weights", False),
        ],
    )
    def test_uniform_count_eligibility(self, count, last, key, mode, staged):
        """Enable uniform counts only when every partial has the same supported shape
        and the combine stages tiles."""
        import cutlass

        from torch._native.ops.reductions import kernel_rowtile as rt, traits as T

        trait = {
            "welford": T.VarMeanOps(correction=1, acc=cutlass.Float32),
            "sum": T.SumOps(acc=cutlass.Float32),
            "fp64": T.VarMeanOps(correction=1, acc=cutlass.Float64),
        }[key]
        itemsize = trait.acc.width // 8
        split = rt._ItreePlan(
            "split", 4, 16, 1, 2, (), (), (1024, count, last, 512, 512)
        )
        arch = rt._ITREE_ARCH["default"]._replace(
            combine_rpb=32,
            combine_group_bytes=16,
            combine_async=8 if staged else 0,
            combine_max=512,
            combine_unroll=4,
        )
        uniform = arch._replace(uniform_combine=mode)
        kwargs = dict(nrows=1, trait=trait)
        caps = SimpleNamespace(smem_per_block_optin=232448)
        with mock.patch.object(rt._hw, "caps", return_value=caps):
            baseline = rt.itree_combine_plan(split, itemsize, arch=arch, **kwargs)
            candidate = rt.itree_combine_plan(split, itemsize, arch=uniform, **kwargs)
        supported = staged and (count, last, key) == (8192, 8192, "welford")
        self.assertEqual(candidate.combine_tile > 0, staged)
        self.assertEqual(candidate.uniform_combine, mode if supported else "off")
        self.assertEqual(candidate._replace(uniform_combine="off"), baseline)

    @parametrize("mode", ["counts", "weights"])
    def test_uniform_count_smem_budget(self, mode):
        """Budget uniform tiles without the count field, plus one shared weight row."""
        import cutlass

        from torch._native.ops.reductions import kernel_rowtile as rt, traits as T

        trait = T.VarMeanOps(correction=1, acc=cutlass.Float32)
        split = rt._ItreePlan(
            "split", 4, 16, 1, 2, (), (), (1024, 8192, 8192, 512, 512)
        )
        arch = rt._ITREE_ARCH["default"]._replace(
            combine_rpb=32,
            combine_group_bytes=16,
            combine_async=8,
            combine_max=512,
        )
        uniform = arch._replace(uniform_combine=mode)
        kwargs = dict(nrows=32, trait=trait)
        # 32 rows of 516 staged floats: three fields exceed the budget and two fit it, and two
        # plus one weight row of 512 fit it exactly but not a byte less.
        fit = 32 * 516 * 4 * 2 + 512 * 4
        for smem, weighted_tile in ((fit - 1, 256), (fit, 512)):
            caps = SimpleNamespace(smem_per_block_optin=smem)
            with mock.patch.object(rt._hw, "caps", return_value=caps):
                baseline = rt.itree_combine_plan(split, 4, arch=arch, **kwargs)
                candidate = rt.itree_combine_plan(split, 4, arch=uniform, **kwargs)
            self.assertEqual(baseline.combine_tile, 256)
            want = weighted_tile if mode == "weights" else 512
            self.assertEqual(candidate.combine_tile, want)
            self.assertEqual(candidate.uniform_combine, mode)

    @parametrize(
        "split", [(2**24, 8192, 8192, 512, 512), (1024, 2**24, 2**24, 512, 512)]
    )
    def test_uniform_combine_ok_limits(self, split):
        """Accept 2**24 partials and 2**24-value partials, whose counts stay exact in fp32."""
        import cutlass

        from torch._native.ops.reductions import tile, traits as T

        trait = T.VarMeanOps(correction=1, acc=cutlass.Float32)
        self.assertTrue(tile.uniform_combine_ok(trait, split, "weights"))

    def test_uniform_combine_flag_is_per_class(self):
        """Accept combine_uniform only for subclasses that declare has_combine_uniform."""
        import cutlass

        from torch._native.ops.reductions import tile, traits as T

        class OwnCombine(T.WelfordOps):
            def combine(self, a, b):
                return super().combine(a, b)

        class OptedIn(OwnCombine):
            has_combine_uniform = True

        class KeepsOptIn(OptedIn):
            pass

        split, acc = (1024, 8192, 8192, 512, 512), cutlass.Float32
        self.assertFalse(OwnCombine.has_combine_uniform)
        self.assertTrue(OptedIn.has_combine_uniform)
        self.assertFalse(OptedIn.has_combine_equal)
        self.assertFalse(KeepsOptIn.has_combine_uniform)
        self.assertFalse(tile.uniform_combine_ok(OwnCombine(acc=acc), split, "weights"))
        self.assertTrue(tile.uniform_combine_ok(OptedIn(acc=acc), split, "weights"))
        self.assertFalse(tile.uniform_combine_ok(KeepsOptIn(acc=acc), split, "weights"))

        class CountsOnly:
            has_combine_uniform = True
            acc = cutlass.Float32

            def combine_uniform(self, a, b, index, count, weight=None):
                return a

        self.assertTrue(tile.uniform_combine_ok(CountsOnly(), split, "counts"))
        self.assertFalse(tile.uniform_combine_ok(CountsOnly(), split, "weights"))
        # An unknown mode fails rather than folding as "counts".
        self.assertFalse(tile.uniform_combine_ok(CountsOnly(), split, "weight"))

    @parametrize(
        "updates,msg",
        [
            ({"uniform_combine": "weight"}, r"must be one of \('off', 'counts'"),
            ({"shape": "looped"}, "staged combine plan"),
            ({"combine_tile": 0}, "staged combine plan"),
            ({"trait": "sum"}, "combine_uniform, got SumOps"),
            ({"trait": "fp64"}, "an FP32 accumulator"),
            ({"split": (1024,)}, "a split plan, got split"),
            ({"split": (1024, 8192, 8192)}, "a split plan, got split"),
            ({"split": (0, 8192, 8192, 512, 512)}, "partials, got 0$"),
            ({"split": (2**25, 8192, 8192, 512, 512)}, "partials, got 33554432"),
            (
                {"split": (1024, 2**25, 2**25, 512, 512)},
                "two count up to .*, got 33554432",
            ),
            ({"split": (1024, 6144, 6144, 512, 512)}, "two count up to .*, got 6144"),
            ({"split": (1024, 8192, 8191, 512, 512)}, "one count, got 8192 and 8191"),
            ({"rows_per_block": 64}, "at most 32 threads per block, got 64"),
            ({"combine_tile": 64}, "of 128 partials dividing 1024, got tile_n=64"),
            ({"combine_tile": 384}, "of 128 partials dividing 1024, got tile_n=384"),
            (
                {"wpr": 2, "uniform_combine": "off"},
                "at most 32 threads per block, got 64",
            ),
            # The general axis rejects stage_e outright, so the row axis covers it.
            (
                {"axis": "row", "stage_e": 4, "rows_per_block": 2},
                "at most 32 threads per block, got 64",
            ),
        ],
        name_fn=lambda updates, msg: "_".join(
            f"{k}_{v}" for k, v in updates.items()
        ).translate(str.maketrans(",", "x", " ()")),
    )
    def test_uniform_count_tile_rejects(self, updates, msg):
        """Reject plans that stage no complete combine tile, counts outside complete
        FP32 Welford partials, staged blocks of more threads than a warp has lanes, and
        tiles that are not whole copy groups dividing the partials."""
        import cutlass

        from torch._native.ops.reductions import kernel_rowtile as rt, tile, traits as T

        traits = {
            "welford": T.VarMeanOps(correction=1, acc=cutlass.Float32),
            "sum": T.SumOps(acc=cutlass.Float32),
            "fp64": T.VarMeanOps(correction=1, acc=cutlass.Float64),
        }
        valid = rt._ItreePlan(
            "combine",
            1,
            0,
            1,
            2,
            (),
            (),
            (1024, 8192, 8192, 512, 512),
            combine_grp=4,
            combine_tile=512,
            uniform_combine="weights",
        )
        kwargs = dict(nouts=2, order="inner_tree")
        tile.TileReduce(traits["welford"], None, "general", 0, itree=valid, **kwargs)
        fields = {"trait": "welford", "axis": "general"} | updates
        trait, axis = traits[fields.pop("trait")], fields.pop("axis")
        plan = valid._replace(**fields)
        with self.assertRaisesRegex(ValueError, msg):
            tile.TileReduce(trait, None, axis, 0, itree=plan, **kwargs)


@unittest.skipUnless(
    TEST_CUDA and SM90OrLater and TEST_CUTEDSL, "requires CUDA and CuTeDSL"
)
class TestInnerTreeCombineUnrollDevice(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_unaligned_partials_rejected_with_cached_plan(self, device):
        """Reject unaligned partials even when a compatible plan is already cached."""
        import cutlass

        from torch._native.ops.reductions import (
            kernel_general as kg,
            kernel_rowtile as rt,
            traits,
        )

        plan = rt._ItreePlan(
            "combine",
            1,
            0,
            1,
            2,
            (),
            (),
            (512, 8192, 8192, 512, 512),
            combine_grp=4,
            combine_tile=512,
            combine_unroll=4,
        )
        op = kg.ReduceBlock(
            traits.SumOps(acc=cutlass.Float32),
            count=512,
            num_o=1,
            red_pairs=[],
            kept_pairs=[],
            order="inner_tree",
            itree=plan,
        )
        aligned = torch.ones(512, device=device)
        unaligned = torch.ones(513, device=device)[1:]
        output = torch.empty(1, device=device)
        key = ("test_unroll_alignment", "sum") + op.cache_sig
        kg._launch(op, key, [aligned], [output])
        torch.cuda.synchronize(device)
        self.assertEqual(output, torch.full_like(output, 512))
        with self.assertRaisesRegex(ValueError, "aligned partial buffers"):
            kg._launch(op, key, [unaligned], [output])

    @parametrize("unroll", [0, 4])
    @parametrize(
        "name,uniform",
        [
            ("sum", "off"),
            ("var_mean", "off"),
            ("var_mean", "counts"),
            ("var_mean", "weights"),
        ],
    )
    def test_multi_tile_async_combine_matches_default(
        self, device, name, uniform, unroll
    ):
        """Fold several cp.async tiles, fully and partly unrolled and with uniform Welford
        counts, to the default bits through the row, general-axis and, for var_mean,
        ordered column entry points."""
        import cutlass

        from torch._native.ops.reductions import (
            kernel_coltile as ct,
            kernel_general as kg,
            kernel_rowtile as rt,
            traits as T,
        )

        trait = (
            T.SumOps(acc=cutlass.Float32)
            if name == "sum"
            else T.VarMeanOps(correction=1, acc=cutlass.Float32)
        )
        nouts = 1 if name == "sum" else 2
        dsts = [torch.float32] * nouts
        x = torch.randn(1, 1 << 23, device=device)
        # A strided copy of the row takes the general-axis indexed tree.
        strided = torch.stack([x[0], x[0]], dim=1)[:, 0]
        # 256 split partitions per column, two 128-partial tiles.
        cols = None if name == "sum" else torch.randn(1 << 21, 32, device=device)

        def run(arch, key):
            with mock.patch.object(rt, "_itree_arch", return_value=arch):
                combine = rt.itree_combine_plan(
                    rt.trait_itree_plan(trait, x.shape[1], 1, 4, device=x.device),
                    4,
                    nrows=1,
                    trait=trait,
                )
                rows = rt.reduce_row_tile(
                    trait, key, x, dsts, nouts=nouts, order="inner_tree"
                )
                general = kg._reduce_all(
                    trait, key, strided, dsts, nouts, order="inner_tree"
                )
                if cols is None:
                    return combine, None, rows + general
                plan = rt.trait_itree_plan(trait, *cols.shape, 4, stage=False)
                col_combine = rt.itree_combine_plan(plan, 4, nrows=32, trait=trait)
                config = ct.OrderedColConfig(0)
                col = ct.reduce_ordered_col(
                    trait, f"{key}_col", cols, dsts, nouts, config=config
                )
            return combine, col_combine, rows + general + col

        *_, want = run(rt._ITREE_ARCH["default"], f"multitile_default_{name}")
        # 128-partial tiles still repeat, and keep full unrolling's compile short.
        arch = rt._ITREE_ARCH[(9, 0)]._replace(
            combine_unroll=unroll,
            combine_max=128,
            uniform_combine=uniform,
        )
        key = f"multitile_{unroll}_{uniform}_{name}"
        combine, col_combine, got = run(arch, key)
        self.assertEqual(combine.combine_tile, 128)
        self.assertGreater(combine.split[0] // combine.combine_tile, 1)
        self.assertEqual(combine.combine_unroll, unroll)
        self.assertEqual(combine.uniform_combine, uniform)
        # Both entry points ran this plan: the row stage-two key ends with its sig, and the
        # general one has the input alignments after it.
        row_sigs = {k[-1] for k in rt._CACHE if k[:2] == ("rowitree2", key)}
        general = {k[-2] for k in kg._COMPILE_CACHE if k[1:3] == ("genitree2", key)}
        self.assertEqual(row_sigs, {combine.sig})
        self.assertEqual(general, {combine.sig})
        # Uniform combines derive counts, so stage one writes no count partial.
        nparts = trait.nfields - (uniform != "off")
        row_parts = {k[3] for k in rt._CACHE if k[:2] == ("rowitree1", key)}
        gen = {k[4] for k in kg._COMPILE_CACHE if k[1:3] == ("genitree1", key)}
        self.assertEqual({len(p) for p in row_parts}, {nparts})
        self.assertEqual({len(p) for p in gen}, {nparts})
        if col_combine is not None:
            # Split columns fold their partials through the general genitree2 combine.
            self.assertEqual(col_combine.combine_tile, 128)
            self.assertEqual(col_combine.combine_unroll, unroll)
            self.assertGreater(col_combine.split[0] // col_combine.combine_tile, 1)
            self.assertEqual(col_combine.uniform_combine, uniform)
            col_key = ("genitree2", f"{key}_col")
            col_sigs = {k[-2] for k in kg._COMPILE_CACHE if k[1:3] == col_key}
            self.assertEqual(col_sigs, {col_combine.sig})
            col_one = ("ordered_col1", f"{key}_col")
            col_parts = {len(k[3]) for k in ct._CACHE if k[:2] == col_one}
            self.assertEqual(col_parts, {nparts})
        for g, w in zip(got, want):
            self.assertEqual(g.view(torch.int32), w.view(torch.int32))

    @parametrize("name", ["sum", "var1"])
    @largeTensorTest("2GB", device="cuda")
    def test_sm107_profile_reaches_every_plan(self, device, name):
        """Thread SM107's selected profile, moved off every device row, through both
        row entry points' split and combine builders, bitwise equal to the default
        profile, and keep those bits when an underaligned row re-plans unstaged."""
        import cutlass

        from torch._native.ops.reductions import kernel_rowtile as rt, traits as T

        welford = name == "var1"
        key = f"sm107_profile_{name}"
        trait = (T.WelfordOps if welford else T.SumOps)(acc=cutlass.Float32)
        x = torch.randn(1, (256 << 20) // 4, device=device)
        caps = SimpleNamespace(cc=(10, 7))
        with mock.patch.object(rt._hw, "caps", return_value=caps):
            profile = rt._full_itree_arch(trait, x, [torch.float32])
        self.assertIsNotNone(profile)
        # B200's row can equal the profile (it does for sum), so vary two bit-neutral
        # knobs away from every row: a dropped arch= then changes a plan's sig.
        profile = profile._replace(split_stage_rows=2, combine_unroll=32)
        row = rt._itree_arch(x.device)
        # The plans both entry points build under the profile.
        split = rt.trait_itree_plan(trait, x.shape[1], 1, 4, arch=profile)
        c = rt.itree_combine_plan(split, 4, nrows=1, trait=trait, arch=profile)
        row_split = rt.trait_itree_plan(trait, x.shape[1], 1, 4, arch=row)
        self.assertNotEqual(row_split.sig, split.sig)
        row_c = rt.itree_combine_plan(split, 4, nrows=1, trait=trait, arch=row)
        self.assertNotEqual(row_c.sig, c.sig)
        # Welford partials come from uniform 8192-element batches, so they are weighted.
        self.assertEqual(c.uniform_combine, "weights" if welford else "off")
        ordered = torch.empty(1, device=device)
        with mock.patch.object(rt, "_full_itree_arch", return_value=profile):
            (got,) = rt.reduce_row_tile(
                trait, key, x, [torch.float32], order="inner_tree"
            )
            # The ordered entry point compiles its own kernels under a distinct key.
            self.assertTrue(rt.reduce_row_itree(trait, key + "_ordered", x, ordered))
        self.assertEqual(ordered.view(torch.int32), got.view(torch.int32))
        # A pitch past N underaligns the staged plan, so _run_itree re-plans it
        # unstaged. Unstaged split plans read no profile knob; the bits stay the same.
        self.assertTrue(split.stage_e or split.stage_rows)
        n = x.shape[1]
        pitched = torch.empty(2, n + 1, device=device)[:1, :n]
        pitched.copy_(x)
        with mock.patch.object(rt, "_full_itree_arch", return_value=profile):
            (got_p,) = rt.reduce_row_tile(
                trait, key + "_pitched", pitched, [torch.float32], order="inner_tree"
            )
        self.assertEqual(got_p.view(torch.int32), got.view(torch.int32))
        # Split stages carry their combine's mode, so Welford stages write no count partial.
        mode = c.uniform_combine
        stage_one, _, parts = rt.split_partials(trait, split, 1, x.device, arch=profile)
        self.assertEqual(len(parts), 2 if welford else 1)
        unstaged = rt.trait_itree_plan(trait, n, 1, 4, stage=False, arch=profile)
        sigs = {e[-1] for e in rt._CACHE if e[:2] == ("rowitree1", key + "_pitched")}
        self.assertEqual(sigs, {unstaged._replace(uniform_combine=mode).sig})
        # Each stage's cache key ends with its plan's sig; stage one's lists its partials.
        for k in (key, key + "_ordered"):
            for tag, plan in (("rowitree1", stage_one), ("rowitree2", c)):
                sigs = {e[-1] for e in rt._CACHE if e[:2] == (tag, k)}
                self.assertEqual(sigs, {plan.sig})
            nparts = {len(e[3]) for e in rt._CACHE if e[:2] == ("rowitree1", k)}
            self.assertEqual(nparts, {len(parts)})
        # Every _ItreeArch knob is bit-neutral, so the default profile gives the same bits.
        default = rt._ITREE_ARCH["default"]
        ref_plan = rt.trait_itree_plan(trait, x.shape[1], 1, 4, arch=default)
        self.assertNotEqual(ref_plan.sig, split.sig)
        (want,) = rt._run_itree(
            trait, key + "_ref", x, [torch.float32], ref_plan, arch=default
        )
        self.assertEqual(got.view(torch.int32), want.view(torch.int32))

    @parametrize("mode", ["counts", "weights"])
    @parametrize("rpb", [1, 4])
    @parametrize("unroll", [0, 4])
    def test_uniform_count_bits(self, device, unroll, rpb, mode):
        """Preserve exact bits at uniform-count boundaries where staged tail guards change."""
        import cutlass

        from torch._native.ops.reductions import (
            kernel_general as kg,
            kernel_rowtile as rt,
            traits,
        )

        # 33 rows leave the last 4-row block with one live row.
        rows, partials, count = 33, 1024, 8192
        trait = traits.VarMeanOps(correction=1, acc=cutlass.Float32)
        means = torch.randn(rows, partials, device=device).mul_(8).add_(1024)
        means[0].fill_(-0.0)
        means[1, 17] = float("nan")
        means[2, 33] = float("inf")
        parts = [
            means.flatten(),
            torch.rand_like(means).flatten(),
            torch.full_like(means, count).flatten(),
        ]
        plan = rt._ItreePlan(
            "combine",
            1,
            0,
            rpb,
            2,
            (),
            (),
            (partials, count, count, 512, 512),
            combine_grp=4,
            # 128-partial tiles keep full unrolling's compile short.
            combine_tile=512 if unroll else 128,
            combine_unroll=unroll,
        )
        reference = [torch.empty(rows, device=device) for _ in range(2)]
        baseline = [torch.empty_like(t) for t in reference]
        actual = [torch.empty_like(t) for t in reference]

        def launch(selected, fields, outs):
            block = kg.ReduceBlock(
                trait,
                count=partials,
                num_o=rows,
                red_pairs=[],
                kept_pairs=[],
                project_n=count * partials,
                nouts=2,
                order="inner_tree",
                itree=selected,
            )
            key = ("test_uniform_count", "var_mean") + block.cache_sig
            kg._launch(block, key, fields, outs)
            return block.cache_sig

        candidate = plan._replace(uniform_combine=mode)
        # The production unstaged plan folds the same chain straight from global memory.
        unstaged = plan._replace(
            rows_per_block=128, combine_grp=1, combine_tile=0, combine_unroll=0
        )
        # The candidate gets no count partials, as split_partials writes none, so a fold
        # that still read counts would fail. The smem budget test checks only the
        # planner's footprint, not kernel staging.
        # Distinct kernels, so the bits below compare three compiled folds.
        sigs = (
            launch(unstaged, parts, reference),
            launch(plan, parts, baseline),
            launch(candidate, parts[:2], actual),
        )
        self.assertEqual(len(set(sigs)), 3)
        for outs in (baseline, actual):
            for got, expected in zip(outs, reference, strict=True):
                self.assertEqual(got.view(torch.uint8), expected.view(torch.uint8))


instantiate_parametrized_tests(TestInnerTreeCombineUnroll)
instantiate_device_type_tests(
    TestInnerTreeCombineUnrollDevice, globals(), only_for="cuda"
)


if __name__ == "__main__":
    run_tests()
