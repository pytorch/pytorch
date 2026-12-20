# Owner(s): ["module: dsl-native-ops"]
"""Deterministic FlyDSL segmented row scatter-add behind aten::_index_put_impl_.

The override is not registered at import yet (see flydsl_segmented_impl.py),
so the GPU tests install it explicitly: ``_forced()`` with the ungated eligibility
predicate, which every eligible call takes, and ``_registered()`` with
``_gated_cond``, the predicate ``register_to_dispatch()`` registers. They
compare against an fp64 reference and against ATen, run under
``torch.backends.python_native.flydsl.disabled()`` in the same mode.
"""

import contextlib
import math
import os
import re
import signal
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

import torch
import torch.backends.python_native as pn
from torch._native import flydsl_utils as fu
from torch._native.ops.scatter_add import flydsl_segmented_impl as impl
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_KERNELS = "torch._native.ops.scatter_add.flydsl_segmented_kernels"


def _gpu_ready(device_index: int = 0) -> bool:
    if not (TEST_CUDA and torch.version.hip and fu.runtime_available()):
        return False
    if fu._get_flydsl_device_arch(device_index) not in impl._SUPPORTED_ARCHES:
        return False
    return impl._flydsl_release_validated() and impl._compile_target_matches(
        device_index
    )


def _K():
    from torch._native.ops.scatter_add import flydsl_segmented_kernels

    return flydsl_segmented_kernels


class _Counter:
    def __init__(self):
        self.calls = 0

    def impl(self, *args, **kwargs):
        self.calls += 1
        return impl._impl(*args, **kwargs)


@contextlib.contextmanager
def _installed(cond):
    counter = _Counter()
    with impl.forced_override(cond=cond, impl=counter.impl) as installed:
        if not installed:
            raise unittest.SkipTest("FlyDSL runtime gate rejected the override")
        yield counter


def _forced():
    """Every eligible call takes the kernel (no benchmark gate)."""
    return _installed(impl._cond)


def _registered():
    """The gated predicate that register_to_dispatch() registers."""
    return _installed(impl._gated_cond)


def _rows(m: int, n: int, dist: str, device, *, dtype=torch.int64, gen=None):
    if dist == "uniform":
        r = torch.randint(0, m, (n,), generator=gen)
    elif dist == "signed":
        r = torch.randint(-m, m, (n,), generator=gen)
    elif dist == "unique":
        r = torch.randperm(m, generator=gen)[:n]
    elif dist == "hot":
        hot = torch.randint(0, m, (4,), generator=gen)
        r = torch.where(
            torch.rand(n, generator=gen) < 0.9,
            hot[torch.randint(0, 4, (n,), generator=gen)],
            torch.randint(0, m, (n,), generator=gen),
        )
    elif dist == "all1":
        r = torch.full((n,), m // 3)
    else:
        raise AssertionError(dist)
    return r.to(dtype=dtype, device=device)


def _ints(shape, dtype, device, gen, lo=-4, hi=5):
    return torch.randint(lo, hi, shape, generator=gen).to(dtype).to(device)


def _offset(t: torch.Tensor, elems: int) -> torch.Tensor:
    """A copy of ``t`` that starts ``elems`` elements into a fresh allocation."""
    buf = torch.zeros(t.numel() + 16, dtype=t.dtype, device=t.device)
    out = buf[elems : elems + t.numel()].view(t.shape)
    out.copy_(t)
    return out


def _ref_fp64(dst, rows, values):
    """Grouped sum in fp64 on the CPU from the already-rounded inputs."""
    m = dst.shape[0]
    out = dst.detach().double().cpu().reshape(m, -1).clone()
    r = rows.detach().long().cpu() % m
    out.index_add_(0, r, values.detach().double().cpu().reshape(rows.numel(), -1))
    return out.reshape(dst.shape)


def _accepted_error(dst, rows, values, ref):
    """The kernel module's documented error bound for each element.

    gamma_d times the sum of the absolute values of the destination and the
    updates, with ``d`` the longest chain of rounded fp32 additions (``n`` for
    a run of ``n <= C`` updates; ``C + ceil(W / G) + log2(G)`` for a run that
    spans at most ``W = ceil(n / C) + 1`` windows), and then the final
    rounding to the output dtype (half an ulp, taken as one).
    """
    K = _K()
    m = dst.shape[0]
    n = rows.numel()
    r = rows.detach().long().cpu() % m
    abs_sum = dst.detach().double().abs().cpu().reshape(m, -1).clone()
    abs_sum.index_add_(0, r, values.detach().double().abs().cpu().reshape(n, -1))
    f = abs_sum.shape[1]
    counts = torch.bincount(r, minlength=m).double()
    c = K.CHUNK_ROWS
    g = K.Geometry.make(f, dst.element_size(), K._OWNER_MAX_LANES).groups
    windows = torch.ceil(counts / c) + 1
    d = torch.where(counts <= c, counts, c + torch.ceil(windows / g) + math.log2(g))
    u = 2.0**-24
    gamma = (d * u / (1 - d * u))[:, None]
    eps = torch.finfo(dst.dtype).eps
    bound = gamma * abs_sum * (1 + eps) + eps * ref.reshape(m, -1).abs()
    return (bound + torch.finfo(dst.dtype).tiny).reshape(ref.shape)


@unittest.skipUnless(_gpu_ready(), "needs ROCm gfx950 with a validated FlyDSL")
class TestSegmentedRowScatterAdd(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda", 0)
        self.gen = torch.Generator().manual_seed(1930)

    # ------------------------------------------------------------------ route

    def test_registered_gate_dispatch(self):
        """The gate: fp32 only, benchmarked shapes, benchmarked vector width."""
        m, n, f = 4096, 200_000, 64
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        exp = _ref_fp64(dst, rows, vals).float()
        with _registered() as c:
            for deterministic in (False, True):
                with DeterministicGuard(deterministic):
                    before = c.calls
                    got = dst.clone().index_put_((rows,), vals, accumulate=True)
                    if deterministic:
                        dst.clone().index_add_(0, rows, vals)
                        dst.clone().scatter_add_(
                            0, rows.as_strided((n, f), (1, 0)), vals
                        )
                    self.assertEqual(c.calls, before + (3 if deterministic else 1))
                self.assertEqual(got.cpu(), exp, atol=0, rtol=0)
            # A 16-byte offset keeps full vectors; a one-element offset of
            # either operand would force scalar accesses, so ATen keeps it.
            for d_off, v_off, hits in (
                (4, 0, 1),
                (0, 4, 1),
                (1, 0, 0),
                (0, 1, 0),
                (1, 1, 0),
            ):
                before = c.calls
                d = _offset(dst, d_off)
                d.index_put_((rows,), _offset(vals, v_off), accumulate=True)
                self.assertEqual(c.calls, before + hits, msg=(d_off, v_off))
                self.assertEqual(d.cpu(), exp, atol=0, rtol=0)
            # Low precision and small N keep ATen.
            before = c.calls
            for dtype in (torch.float16, torch.bfloat16):
                dst.to(dtype).index_put_((rows,), vals.to(dtype), accumulate=True)
            dst.clone().index_put_((rows[:4096],), vals[:4096], accumulate=True)
            self.assertEqual(c.calls, before)
            with pn.flydsl.disabled():
                dst.clone().index_put_((rows,), vals, accumulate=True)
            self.assertEqual(c.calls, before)

    def test_registered_gate_measured_width_other_ranges(self):
        with _registered() as c:
            # Second range, F = 66 fp32: the aligned width is 2 elements, so a
            # one-element offset (4 bytes) is declined and a two-element one
            # is not.
            m, n, f = 4096, 1 << 20, 66
            rows = _rows(m, n, "uniform", self.device, gen=self.gen)
            vals = _ints((n, f), torch.float32, self.device, self.gen)
            dst = _ints((m, f), torch.float32, self.device, self.gen)
            exp = _ref_fp64(dst, rows, vals).float()
            for v_off, hits in ((0, 1), (2, 1), (1, 0)):
                before = c.calls
                got = dst.clone().index_put_(
                    (rows,), _offset(vals, v_off), accumulate=True
                )
                self.assertEqual(c.calls, before + hits, msg=v_off)
                self.assertEqual(got.cpu(), exp, atol=0, rtol=0)
            del rows, vals, dst, got
            # F = 1 stays on ATen, even at the shape where the kernel was
            # fastest (see test_registered_gate_keeps_width_1_on_aten).
            m, n = 65536, 1 << 22
            rows = _rows(m, n, "uniform", self.device, gen=self.gen)
            vals = _ints((n,), torch.float32, self.device, self.gen)
            dst = _ints((m,), torch.float32, self.device, self.gen)
            before = c.calls
            got = dst.clone().index_put_((rows,), vals, accumulate=True)
            self.assertEqual(c.calls, before)
            self.assertEqual(
                got.cpu(), _ref_fp64(dst, rows, vals).float(), atol=0, rtol=0
            )

    def test_three_routes_reach_the_hook(self):
        m, n, f = 97, 300, 16
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        idx2d = rows.as_strided((n, f), (1, 0))
        with _forced() as c:
            for deterministic in (False, True):
                with DeterministicGuard(deterministic):
                    before = c.calls
                    dst.clone().index_put_((rows,), vals, accumulate=True)
                    self.assertEqual(c.calls, before + 1)
                    before = c.calls
                    dst.clone().scatter_add_(0, idx2d, vals)
                    dst.clone().index_add_(0, rows, vals)
                    # Default mode keeps the existing scatter_add/index_add routes.
                    self.assertEqual(c.calls, before + (2 if deterministic else 0))
            with DeterministicGuard(True):
                before = c.calls
                dst[:, 0].clone().scatter_add_(0, rows, vals[:, 0].contiguous())  # 1D
                self.assertEqual(c.calls, before + 1)

    def test_f1_routes(self):
        m, n = 40, 200
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        vals = _ints((n, 1), torch.float32, self.device, self.gen)
        dst = _ints((m, 1), torch.float32, self.device, self.gen)
        expanded = rows[:, None].expand(n, 1)
        zero_stride = rows.as_strided((n, 1), (1, 0))
        self.assertEqual(expanded.stride(), (1, 1))
        self.assertEqual(zero_stride.stride(), (1, 0))
        with DeterministicGuard(True), _forced() as c:
            for index, hits in ((expanded, 0), (zero_stride, 1)):
                before = c.calls
                got = dst.clone().scatter_add_(0, index, vals)
                self.assertEqual(c.calls, before + hits)
                with pn.flydsl.disabled():
                    exp = dst.clone().scatter_add_(0, index, vals)
                self.assertEqual(got, exp, atol=0, rtol=0)
            before = c.calls
            got = dst[:, 0].clone().index_add_(0, rows, vals[:, 0])
            self.assertEqual(c.calls, before + 1)

    # ------------------------------------------------------------- correctness

    @parametrize("dtype", _DTYPES)
    @parametrize("dist", ("uniform", "signed", "unique", "hot", "all1"))
    @parametrize("f", (1, 3, 63, 64, 65, 130))
    def test_matches_fp64_and_aten(self, dtype, dist, f):
        m = 200 if dist != "unique" else 2000
        n = 1500
        dst = _ints((m, f), dtype, self.device, self.gen)
        vals = _ints((n, f), dtype, self.device, self.gen)
        rows = _rows(m, n, dist, self.device, gen=self.gen)
        ref = _ref_fp64(dst, rows, vals).to(dtype)
        with _forced() as c:
            got = dst.clone().index_put_((rows,), vals, accumulate=True)
            self.assertEqual(c.calls, 1)
            with pn.flydsl.disabled():
                aten = dst.clone().index_put_((rows,), vals, accumulate=True)
        # Integer data: every partial sum is exact in fp32, so only the final
        # rounding to dtype remains and fp32 accumulation rounds exactly once.
        self.assertEqual(got.cpu(), ref, atol=0, rtol=0)
        touched = torch.zeros(m, dtype=torch.bool)
        touched[rows.cpu() % m] = True
        self.assertEqual(got.cpu()[~touched], dst.cpu()[~touched], atol=0, rtol=0)
        if dtype == torch.float32:
            self.assertEqual(got, aten, atol=0, rtol=0)

    @parametrize("f", (1, 2, 63, 64, 65, 128, 256))
    def test_short_runs_match_aten_bitwise(self, f):
        """Runs of at most C updates follow ATen's order exactly.

        Up to the warp size ATen sums the updates and then adds the
        destination; above it the destination seeds a sequential sum. Both
        accumulate in fp32, so fp32 results match ATen byte for byte at every
        width, and fp16/bf16 results do up to the warp size, where ATen also
        rounds once. N straddles ATen's 200k many_indices cutoff.
        """
        K = _K()
        warp = K._warp_size(self.device.index)
        dtypes = _DTYPES if f <= warp else (torch.float32,)
        for n in (50_000, 200_000):
            # Short runs; at F == 1 also below the warp size, where ATen's
            # stride_1 kernel still sums sequentially.
            m = n // (8 if f == 1 else 40)
            rows = _rows(m, n, "uniform", self.device, gen=self.gen)
            longest = torch.bincount(rows.cpu(), minlength=m).max().item()
            self.assertLess(longest, warp if f == 1 else K.CHUNK_ROWS + 1)
            for dtype in dtypes:
                vals = torch.randn(n, f, generator=self.gen).to(dtype).to(self.device)
                dst = (
                    (torch.randn(m, f, generator=self.gen) * 4)
                    .to(dtype)
                    .to(self.device)
                )
                with _forced() as c:
                    got = dst.clone().index_put_((rows,), vals, accumulate=True)
                    self.assertEqual(c.calls, 1)
                    with pn.flydsl.disabled():
                        aten = dst.clone().index_put_((rows,), vals, accumulate=True)
                self.assertTrue(
                    torch.equal(got.view(torch.uint8), aten.view(torch.uint8)),
                    f"{dtype} n={n}: bytes differ from ATen",
                )

    @parametrize("f", (64, 128))
    def test_fp32_destination_cancellation_matches_aten(self, f):
        """Where the destination enters the sum decides these exact results."""
        m, n = 1024, 200_000
        big = 2.0**24
        # (dst[0], row 0's updates in source order, result at F <= warp size,
        # result above it). 2**24 + 1 rounds to 2**24 in fp32.
        cases = (
            (-big, [big, 1.0], 0.0, 1.0),
            (1.0, [big, -big], 1.0, 0.0),
            (-big, [big, 1.0] + [0.0] * 300, 0.0, 1.0),  # a long run (> C)
            (1.0, [big, -big] + [0.0] * 300, 1.0, 0.0),
        )
        seeded = _K().seeds_destination(f, self.device.index)
        self.assertEqual(seeded, f > 64)
        for d0, updates, narrow, wide in cases:
            k = len(updates)
            rows = torch.randint(1, m, (n,), generator=self.gen)
            pos = torch.randperm(n, generator=self.gen)[:k].sort().values
            rows[pos] = 0
            vals = torch.zeros(n, f)
            vals[pos] = torch.tensor(updates)[:, None]
            dst = torch.zeros(m, f)
            dst[0] = d0
            rows, vals, dst = (t.to(self.device) for t in (rows, vals, dst))
            with _registered() as c:
                got = dst.clone().index_put_((rows,), vals, accumulate=True)
                self.assertEqual(c.calls, 1)
                with pn.flydsl.disabled():
                    aten = dst.clone().index_put_((rows,), vals, accumulate=True)
            expected = torch.zeros(m, f)
            expected[0] = wide if seeded else narrow
            self.assertEqual(got.cpu(), expected, atol=0, rtol=0, msg=(d0, k))
            self.assertEqual(got, aten, atol=0, rtol=0, msg=(d0, k))

    def _row0_run(self, f, dtype, run, d0, at, n=200_000, m=1024):
        """Row 0 receives source rows 0 .. run - 1, which the stable sort keeps
        at positions 0 .. run - 1 (windows of C = 256); every other row ID is in
        [1, m). Updates are zero except ``at`` (position: value); ``dst[0]`` is
        ``d0`` and the rest of ``dst`` is zero."""
        rows = torch.arange(n) % (m - 1) + 1
        rows[:run] = 0
        vals = torch.zeros(n, f, dtype=torch.float64)
        for p, v in at.items():
            vals[p] = v
        dst = torch.zeros(m, f, dtype=torch.float64)
        dst[0] = d0
        return (
            rows.to(self.device),
            vals.to(dtype).to(self.device),
            dst.to(dtype).to(self.device),
        )

    @parametrize("f", (64, 128))
    def test_long_run_overflow_recomputes_in_source_order(self, f):
        """Finite inputs whose window sums or merge overflow.

        The destination seeds only a long run's first window (above the warp
        size) or is added after the sum, so a later window can overflow where
        the run's sequential sum does not, and so can the fixed merge, which
        adds window 2 to window 0 before window 1. The owner then recomputes
        the run in source order, which is ATen's fp32 order: the result equals
        ATen's and is finite wherever the exact sum and ATen's result are,
        checked apart from any error bound. bf16 (forced) covers the 16-bit
        store.
        """
        warp = _K()._warp_size(self.device.index)
        a, b, inf = 2.0**127, 1.5 * 2.0**127, math.inf
        # (run length, dst[0], {position: update}, row 0 at F <= warp size,
        # row 0 above it). At F <= warp size ATen sums the updates before
        # adding the destination, so a + a overflows there as well.
        cases = (
            (258, -a, {256: a, 257: a}, inf, a),  # both in the second window
            (258, -a, {255: a, 256: a}, inf, a),
            (258, -a, {0: a, 1: a}, inf, a),
            (600, 0.0, {0: b, 256: -b, 512: b}, b, b),  # only the merge overflows
            # +inf in window 0 and -inf from window 1 merge to NaN.
            (600, 0.0, {0: inf, 256: -a, 257: -a}, inf, inf),
        )
        for dtype, installed in (
            (torch.float32, _registered),
            (torch.bfloat16, _forced),
        ):
            for run, d0, at, narrow, wide in cases:
                case = f"{dtype} run={run} dst[0]={d0:g} updates={at}"
                rows, vals, dst = self._row0_run(f, dtype, run, d0, at)
                with installed() as c:
                    got = dst.clone().index_put_((rows,), vals, accumulate=True)
                    again = dst.clone().index_put_((rows,), vals, accumulate=True)
                    self.assertEqual(c.calls, 2, msg=case)
                    with pn.flydsl.disabled():
                        aten = dst.clone().index_put_((rows,), vals, accumulate=True)
                exact = _ref_fp64(dst, rows, vals)
                representable = exact.abs() <= torch.finfo(dtype).max
                finite = torch.isfinite(got).cpu()
                self.assertTrue(
                    bool(finite[representable & torch.isfinite(aten).cpu()].all()),
                    f"{case}: not finite where the exact sum and ATen are",
                )
                expected = torch.zeros(dst.shape, dtype=torch.float64)
                expected[0] = wide if f > warp else narrow
                self.assertEqual(got.double().cpu(), expected, atol=0, rtol=0, msg=case)
                for other, name in ((again, "a repeat"), (aten, "ATen")):
                    self.assertTrue(
                        torch.equal(got.view(torch.uint8), other.view(torch.uint8)),
                        f"{case}: bytes differ from {name}",
                    )

    @parametrize("f", (64, 128))
    def test_long_run_cancellation_within_accepted_error(self, f):
        """The accepted tolerance, tested on its own.

        dst[0] = -2**24 and the updates 2**24 and 1, so the exact sum is 1.
        With the pair in the seeded first window (0-1), or split across the
        first two windows (255-256), the result above the warp size is exact.
        At 256-257 the second window rounds 2**24 + 1 to 2**24 before the
        merge, so row 0 gets 0 where ATen's sequential order keeps the 1. At
        F <= warp size ATen, too, sums the updates first and gets 0. The
        loss is finite and inside the documented bound (about 520 here),
        which is the tolerance the kernel accepts.
        """
        warp = _K()._warp_size(self.device.index)
        big = 2.0**24
        for pos, wide in (((0, 1), 1.0), ((255, 256), 1.0), ((256, 257), 0.0)):
            rows, vals, dst = self._row0_run(
                f, torch.float32, 258, -big, {pos[0]: big, pos[1]: 1.0}
            )
            with _registered() as c:
                got = dst.clone().index_put_((rows,), vals, accumulate=True)
                self.assertEqual(c.calls, 1, msg=pos)
            ref = _ref_fp64(dst, rows, vals)
            err = (got.double().cpu() - ref).abs()
            self.assertTrue(bool(torch.isfinite(got).all()), pos)
            self.assertTrue(
                bool((err <= _accepted_error(dst, rows, vals, ref)).all()),
                f"{pos}: error exceeds the accepted bound",
            )
            row0 = got[0].cpu()
            self.assertEqual(
                row0,
                torch.full_like(row0, wide if f > warp else 0.0),
                atol=0,
                rtol=0,
                msg=pos,
            )

    @parametrize("f", (64, 128))
    def test_long_run_recomputation_replaces_only_nonfinite_features(self, f):
        """A recomputation that one feature triggers leaves the others alone.

        Row 0 gets a run of 258 updates (two windows). In every feature but
        the triggers, 2**24 at position 255 and then 1 and -2**24 in the
        second window sum exactly to 1 by windows, while ATen's source order
        rounds 2**24 + 1 to 2**24 and gets 0. A trigger feature instead gets
        -A, A, A at positions 0, 256 and 257 (A = 2**127): its second window
        overflows, so the lane recomputes the run in source order and the
        trigger gets A, as in ATen. Every other feature must keep its 1,
        whether a trigger shares its lane (E = 16 / itemsize features per
        lane), sits at a lane boundary or lies in another lane.
        """
        a, big = 2.0**127, 2.0**24
        n, m, run = 200_000, 1024, 258
        rows = torch.arange(n) % (m - 1) + 1
        rows[:run] = 0
        rows = rows.to(self.device)
        for dtype, installed in (
            (torch.float32, _registered),
            (torch.bfloat16, _forced),
        ):
            e = 16 // torch.empty(0, dtype=dtype).element_size()
            for triggers in ((), (1,), (e - 1,), (e,), (0, e - 1, e, f - 1)):
                case = f"{dtype} triggers={triggers}"
                vals = torch.zeros(n, f, dtype=torch.float64)
                vals[255], vals[256], vals[257] = big, 1.0, -big
                for j in triggers:
                    vals[[0, 255, 256, 257], j] = torch.tensor(
                        [-a, 0.0, a, a], dtype=torch.float64
                    )
                vals = vals.to(dtype).to(self.device)
                dst = torch.zeros(m, f, dtype=dtype, device=self.device)
                with installed() as c:
                    got = dst.clone().index_put_((rows,), vals, accumulate=True)
                    self.assertEqual(c.calls, 1, msg=case)
                    with pn.flydsl.disabled():
                        aten = dst.clone().index_put_((rows,), vals, accumulate=True)
                expected = torch.ones(f, dtype=torch.float64)
                expected[list(triggers)] = a
                self.assertEqual(
                    got[0].double().cpu(), expected, atol=0, rtol=0, msg=case
                )
                self.assertEqual(int(torch.count_nonzero(got[1:])), 0, msg=case)
                for j in triggers:
                    self.assertTrue(
                        torch.equal(got[0, j], aten[0, j]),
                        f"{case}: feature {j} differs from ATen",
                    )

    def test_registered_gate_keeps_width_1_on_aten(self):
        """F == 1 stays on ATen, whose order there this kernel does not follow.

        For a run of 64 or more duplicates ATen's stride_1 kernel sums
        lane-parallel, so [A, A, -A] (A = 2**127) cancels before A + A can
        overflow, while the kernel's short path and long-run recomputation sum
        in source order and overflow. The gate must decline these calls, 1D
        and [N, 1], so the results are finite wherever the exact sum and
        ATen's result are.
        """
        n, m, a = 1 << 22, 65536, 2.0**127
        with _registered() as c:
            for run, p in ((63, 0), (64, 0), (256, 0), (512, 256)):
                for width in (None, 1):
                    case = f"run={run} p={p} width={width}"
                    rows = torch.arange(n, device=self.device) % (m - 1) + 1
                    rows[:run] = 0
                    vals = torch.zeros(n, device=self.device)
                    vals[p : p + 3] = torch.tensor([a, a, -a])
                    dst = torch.zeros(m, device=self.device)
                    if width is not None:
                        vals, dst = vals[:, None], dst[:, None]
                    self.assertFalse(
                        impl._gated_cond(dst, [rows], vals, True, False), case
                    )
                    got = dst.clone().index_put_((rows,), vals, accumulate=True)
                    with pn.flydsl.disabled():
                        aten = dst.clone().index_put_((rows,), vals, accumulate=True)
                    exact = _ref_fp64(dst, rows, vals)
                    keep = (
                        exact.abs() <= torch.finfo(torch.float32).max
                    ) & torch.isfinite(aten).cpu()
                    self.assertTrue(bool(torch.isfinite(got).cpu()[keep].all()), case)
                    self.assertTrue(torch.equal(got, aten), case)
            self.assertEqual(c.calls, 0)

    @parametrize("dtype", _DTYPES)
    @parametrize("f", (64, 65, 256))
    def test_accuracy_vs_fp64_hot_and_cancellation(self, dtype, f):
        m, n = 64, 20000
        rows = _rows(m, n, "hot", self.device, gen=self.gen).cpu()
        # Cancellation: consecutive pairs hit the same row with +x and about -x.
        rows[1::2] = rows[0::2]
        x = torch.randn(n // 2, f, generator=self.gen) * 100
        vals = torch.empty(n, f)
        vals[0::2] = x
        vals[1::2] = -x + torch.randn(n // 2, f, generator=self.gen)
        vals = vals.to(dtype).to(self.device)
        rows = rows.to(self.device)
        dst = torch.randn(m, f, generator=self.gen).to(dtype).to(self.device)
        ref = _ref_fp64(dst, rows, vals)
        with _forced() as c:
            got = dst.clone().index_put_((rows,), vals, accumulate=True)
            self.assertEqual(c.calls, 1)
            with pn.flydsl.disabled():
                aten = dst.clone().index_put_((rows,), vals, accumulate=True)
        err_ours = (got.double().cpu() - ref).abs()
        err_aten = (aten.double().cpu() - ref).abs()
        print(
            f"\n[accuracy] {dtype} F={f}: max|err| vs fp64 flydsl={err_ours.max().item():.4g} "
            f"aten={err_aten.max().item():.4g} (max|ref|={ref.abs().max().item():.4g})"
        )
        bound = _accepted_error(dst, rows, vals, ref)
        self.assertTrue(
            bool((err_ours <= bound).all()), "error exceeds the accepted bound"
        )

    @parametrize("index_range", (16, 256, 2000))
    def test_large_index_concentration_vs_fp64(self, index_range):
        """test_indexing's large-index shapes, which keep ATen, against fp64.

        fp32 goes through the registered gate; bf16, which the gate declines,
        is forced. Each call must actually take the kernel.
        """
        n, m, f = 401_988, 2000, 256
        rows = torch.randint(0, index_range, (n,), generator=self.gen).to(self.device)
        for dtype, installed in (
            (torch.float32, _registered),
            (torch.bfloat16, _forced),
        ):
            dst = torch.randn(m, f, generator=self.gen).to(dtype).to(self.device)
            vals = torch.randn(n, f, generator=self.gen).to(dtype).to(self.device)
            with installed() as c:
                got = dst.clone().index_put_((rows,), vals, accumulate=True)
                self.assertEqual(c.calls, 1)
                with pn.flydsl.disabled():
                    aten = dst.clone().index_put_((rows,), vals, accumulate=True)
            if dtype != torch.float32:
                with _registered() as c:
                    dst.clone().index_put_((rows,), vals, accumulate=True)
                    self.assertEqual(c.calls, 0)
            ref = _ref_fp64(dst, rows, vals)
            err = (got.double().cpu() - ref).abs()
            err_aten = (aten.double().cpu() - ref).abs().max().item()
            print(
                f"\n[large-index] {dtype} range={index_range}: max|err| vs fp64 "
                f"flydsl={err.max().item():.4g} aten={err_aten:.4g}"
            )
            self.assertTrue(
                bool((err <= _accepted_error(dst, rows, vals, ref)).all()),
                f"{dtype}: error exceeds the accepted bound",
            )
            del dst, vals, got, aten, ref, err

    @parametrize("dtype", _DTYPES)
    def test_parity_with_aten_well_conditioned(self, dtype):
        m, n, f = 512, 4096, 32
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        vals = torch.rand(n, f, generator=self.gen).to(dtype).to(self.device)
        dst = torch.rand(m, f, generator=self.gen).to(dtype).to(self.device)
        with _forced():
            got = dst.clone().index_put_((rows,), vals, accumulate=True)
            with pn.flydsl.disabled():
                aten = dst.clone().index_put_((rows,), vals, accumulate=True)
        tol = {torch.float32: 1e-5, torch.float16: 4e-3, torch.bfloat16: 3e-2}[dtype]
        self.assertEqual(got, aten, atol=tol * 16, rtol=tol)

    def test_nan_inf(self):
        m, n, f = 16, 64, 8
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        vals[3, 1] = float("nan")
        vals[5, 2] = float("inf")
        vals[6, 2] = float("-inf")
        vals[7, 3] = float("inf")
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        with _forced():
            got = dst.clone().index_put_((rows,), vals, accumulate=True)
        self.assertEqual(got.cpu(), _ref_fp64(dst, rows, vals).float(), equal_nan=True)

    def test_repeatable_bytes(self):
        for dtype in _DTYPES:
            m, n, f = 300, 50000, 96
            rows = _rows(m, n, "hot", self.device, gen=self.gen)
            vals = torch.randn(n, f, generator=self.gen).to(dtype).to(self.device)
            dst0 = torch.randn(m, f, generator=self.gen).to(dtype).to(self.device)
            with _forced():
                outs = [
                    dst0.clone().index_put_((rows,), vals, accumulate=True)
                    for _ in range(5)
                ]
            first = outs[0].view(torch.uint8)
            for o in outs[1:]:
                self.assertTrue(
                    torch.equal(o.view(torch.uint8), first), f"bytes differ for {dtype}"
                )

    def test_cold_vs_warm_and_alignment(self):
        """flyc.compile launches once on sample arguments; it must not touch dst."""
        K = _K()
        m, n, f = 50, 4000, 24
        rows = _rows(m, n, "hot", self.device, gen=self.gen)
        vals0 = torch.randn(n, f, generator=self.gen).half()
        dst0 = torch.randn(m, f, generator=self.gen).half()
        for off in (0, 1, 2, 0, 3):
            outs = []
            for cold in (True, False):
                if cold:
                    K.clear_cache()
                    misses = K.cache_info().misses
                vbuf = torch.zeros(n * f + 8, dtype=torch.half, device=self.device)
                dbuf = torch.zeros(m * f + 8, dtype=torch.half, device=self.device)
                v = vbuf[off : off + n * f].view(n, f)
                d = dbuf[off : off + m * f].view(m, f)
                v.copy_(vals0)
                d.copy_(dst0)
                with _forced() as c:
                    d.index_put_((rows,), v, accumulate=True)
                    self.assertEqual(c.calls, 1)
                if cold:
                    self.assertGreater(K.cache_info().misses, misses)
                outs.append(d.cpu())
                # Neighbours of an offset slice are untouched.
                self.assertEqual(dbuf[:off].cpu(), torch.zeros(off, dtype=torch.half))
            self.assertTrue(
                torch.equal(outs[0], outs[1]), f"cold != warm at offset {off}"
            )
            ref = _ref_fp64(dst0, rows, vals0)
            self.assertLessEqual(
                (outs[0].double() - ref).abs().max().item(),
                2 * torch.finfo(torch.half).eps * ref.abs().max().item(),
            )

    def test_alignment_does_not_change_bits(self):
        m, n, f = 40, 3000, 32
        rows = _rows(m, n, "hot", self.device, gen=self.gen)
        vals0 = torch.randn(n, f, generator=self.gen).half()
        dst0 = torch.randn(m, f, generator=self.gen).half()
        outs = []
        for off in (0, 1, 2, 4):
            vbuf = torch.zeros(n * f + 8, dtype=torch.half, device=self.device)
            dbuf = torch.zeros(m * f + 8, dtype=torch.half, device=self.device)
            v = vbuf[off : off + n * f].view(n, f)
            d = dbuf[off : off + m * f].view(m, f)
            v.copy_(vals0)
            d.copy_(dst0)
            with _forced():
                d.index_put_((rows,), v, accumulate=True)
            outs.append(d.cpu())
        for o in outs[1:]:
            self.assertTrue(torch.equal(o, outs[0]))

    @parametrize("delta", (-1, 0, 1, 2, 300))
    @parametrize("f", (20, 96))
    def test_run_lengths_around_chunk(self, delta, f):
        K = _K()
        c_rows = K.CHUNK_ROWS
        m = 37
        # Several long runs interleaved with short ones, plus one at C + delta.
        # F = 20 adds the destination last; F = 96 seeds the sum with it.
        lens = [c_rows + delta, 3, 2 * c_rows + 5, 1, c_rows - 1, 7, 5 * c_rows + 1]
        rows = torch.cat([torch.full((ln,), (i * 5) % m) for i, ln in enumerate(lens)])
        rows = rows[torch.randperm(rows.numel(), generator=self.gen)].to(self.device)
        n = rows.numel()
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        with _forced():
            got = dst.clone().index_put_((rows,), vals, accumulate=True)
        self.assertEqual(got.cpu(), _ref_fp64(dst, rows, vals).float(), atol=0, rtol=0)

    def test_small_chunk_paths_directly(self):
        K = _K()
        m = 9
        for f in (40, 70):
            for n, dist in ((5, "all1"), (17, "all1"), (100, "hot"), (400, "uniform")):
                for chunk in (1, 2, 4, 7):
                    rows = _rows(m, n, dist, self.device, gen=self.gen)
                    vals = _ints((n, f), torch.float32, self.device, self.gen)
                    dst = _ints((m, f), torch.float32, self.device, self.gen)
                    exp = _ref_fp64(dst, rows, vals).float()
                    K.segmented_row_scatter_add_(dst, rows, vals, chunk_rows=chunk)
                    self.assertEqual(dst.cpu(), exp, atol=0, rtol=0)

    def test_negative_aliases_share_runs(self):
        m, f = 13, 4
        rows = torch.tensor([-1, 12, -13, 0, 5, -8, 12, -1, 0, -13], device=self.device)
        vals = _ints((rows.numel(), f), torch.float32, self.device, self.gen)
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        for deterministic in (False, True):
            with DeterministicGuard(deterministic), _forced() as c:
                got = dst.clone().index_put_((rows,), vals, accumulate=True)
                with pn.flydsl.disabled():
                    exp = dst.clone().index_put_((rows,), vals, accumulate=True)
                self.assertEqual(got, exp, atol=0, rtol=0)
                self.assertEqual(c.calls, 1)
                if deterministic:
                    # Deterministic index_add goes through index_put_, which
                    # wraps negative indices; the default-mode kernel asserts
                    # on them instead, so it is not exercised here.
                    got_ia = dst.clone().index_add_(0, rows, vals)
                    with pn.flydsl.disabled():
                        exp_ia = dst.clone().index_add_(0, rows, vals)
                    self.assertEqual(got_ia, exp_ia, atol=0, rtol=0)
                    self.assertEqual(c.calls, 2)

    @parametrize("m", (255, 256, 257, 32768, 32769))
    def test_key_dtype_boundaries(self, m):
        K = _K()
        f = 2
        n = 600
        rows = torch.cat(
            [torch.tensor([m - 1, 128, 255 % m, 0, -1, -m]), torch.randint(-m, m, (n,))]
        ).to(self.device)
        vals = _ints((rows.numel(), f), torch.float32, self.device, self.gen)
        dst = torch.zeros(m, f, device=self.device)
        with _forced():
            got = dst.clone().index_put_((rows,), vals, accumulate=True)
        self.assertEqual(got.cpu(), _ref_fp64(dst, rows, vals).float(), atol=0, rtol=0)
        expected_key = (
            torch.uint8 if m <= 256 else (torch.int16 if m <= 32768 else torch.int32)
        )
        self.assertEqual(K.key_dtype_for(m), expected_key)

    def test_s_equals_k_and_s_much_less_than_k(self):
        f = 8
        for m, n, dist in (
            (1000, 1000, "unique"),
            (500, 2000, "unique_m"),
            (5000, 3000, "two"),
        ):
            if dist == "unique":
                rows = torch.randperm(m, generator=self.gen)[:n]
            elif dist == "unique_m":
                rows = torch.randperm(m, generator=self.gen).repeat(n // m)
            else:
                rows = torch.randint(0, 2, (n,), generator=self.gen) * 7
            rows = rows.to(self.device)
            vals = _ints((n, f), torch.float32, self.device, self.gen)
            dst = _ints((m, f), torch.float32, self.device, self.gen)
            with _forced():
                got = dst.clone().index_put_((rows,), vals, accumulate=True)
            self.assertEqual(
                got.cpu(), _ref_fp64(dst, rows, vals).float(), atol=0, rtol=0
            )

    @parametrize("m", (200, 70000, 3_000_000))
    def test_metadata_matches_cpu(self, m):
        """Exact run metadata, including a multi-pass block-total scan (N > 1M)."""
        K = _K()
        n = (1 << 20) + 4099
        rows = torch.randint(-m, m, (n,), generator=self.gen).to(self.device)
        g, sorted_keys, _ = K.group_rows(rows, m)
        wrapped = rows.cpu() % m
        s_ref, p_ref = torch.sort(wrapped, stable=True)
        uniq, counts = torch.unique_consecutive(s_ref, return_counts=True)
        s = g.num_segments.item()
        self.assertEqual(s, uniq.numel())
        self.assertEqual(sorted_keys.cpu().long(), s_ref)
        self.assertEqual(g.perm.cpu(), p_ref)
        self.assertEqual(g.seg_rows[:s].cpu().long(), uniq)
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
        self.assertEqual(g.seg_offsets[: s + 1].cpu().long(), offsets)
        heads = torch.ones(n, dtype=torch.long)
        heads[1:] = (s_ref[1:] != s_ref[:-1]).long()
        self.assertEqual(g.scan.cpu().long(), heads.cumsum(0))

    def test_pregrouped_metadata(self):
        K = _K()
        m, n, f = 70, 5000, 12
        rows = _rows(m, n, "hot", self.device, gen=self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        grouped, _, _ = K.group_rows(rows, m)
        exp = _ref_fp64(dst, rows, vals).float()
        # int64 and int32 perm, each with and without the position-to-run
        # scan (rebuilt from offsets).
        for perm in (grouped.perm, grouped.perm.int()):
            for scan in (grouped.scan, None):
                g = K.SegmentedRows(
                    perm,
                    grouped.seg_rows,
                    grouped.seg_offsets,
                    grouped.num_segments,
                    scan,
                )
                d = dst.clone()
                K.segmented_row_scatter_add_(d, None, vals, grouped=g)
                self.assertEqual(d.cpu(), exp, atol=0, rtol=0)
        # The metadata is reusable for different values with the same rows.
        vals2 = _ints((n, f), torch.float32, self.device, self.gen)
        d = dst.clone()
        K.segmented_row_scatter_add_(d, None, vals2, grouped=grouped)
        self.assertEqual(d.cpu(), _ref_fp64(dst, rows, vals2).float(), atol=0, rtol=0)

    def test_perm_dtype_is_part_of_the_reduction_key(self):
        """An int32 perm from the private API must not reach a launcher
        compiled for int64 (or the reverse) through a warm cache."""
        K = _K()
        m, n = 2, 200_000
        rows = torch.zeros(n, dtype=torch.long, device=self.device)
        for f in (64, 128):
            vals = torch.zeros(n, f, device=self.device)
            vals[0] = 1
            exp = torch.zeros(m, f)
            exp[0] = 1
            K.clear_cache()
            g, _, _ = K.group_rows(rows, m)

            def private(perm, scan):
                d = torch.zeros(m, f, device=self.device)
                meta = K.SegmentedRows(
                    perm, g.seg_rows, g.seg_offsets, g.num_segments, scan
                )
                return K.segmented_row_scatter_add_(d, None, vals, grouped=meta)

            def public():
                with _registered() as c:
                    d = torch.zeros(m, f, device=self.device).index_put_(
                        (rows,), vals, accumulate=True
                    )
                    self.assertEqual(c.calls, 1)
                return d

            sequence = (
                ("int32", lambda: private(g.perm.int(), g.scan)),
                ("public after int32", public),
                ("int32, no scan", lambda: private(g.perm.int(), None)),
                ("int64", lambda: private(g.perm, g.scan)),
                ("int32 after int64", lambda: private(g.perm.int(), g.scan)),
                ("int64, no scan", lambda: private(g.perm, None)),
                ("public", public),
            )
            for name, fn in sequence:
                self.assertEqual(fn().cpu(), exp, atol=0, rtol=0, msg=f"F={f}: {name}")
            # Two reduction specializations (one per perm dtype), plus the
            # grouping launchers and the scan rebuild.
            keys = [k for k in K._compile.cache if k[0][0] == "reduce"]
            self.assertEqual(sorted(k[0][1][-1] for k in keys), ["int32", "int64"])

    def test_grouped_metadata_is_checked(self):
        K = _K()
        m, n, f = 16, 600, 8
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        g, _, _ = K.group_rows(rows, m)
        strided = torch.empty(2 * n, dtype=torch.long, device=self.device)[::2]
        strided.copy_(g.perm)
        cases = (
            (TypeError, dict(perm=g.perm.short())),
            (ValueError, dict(perm=strided)),
            (ValueError, dict(perm=g.perm[:-1])),
            (ValueError, dict(perm=g.perm.cpu())),
            (TypeError, dict(seg_rows=g.seg_rows.long())),
            (TypeError, dict(seg_offsets=g.seg_offsets.long())),
            (ValueError, dict(seg_offsets=g.seg_offsets[:-1])),
            (
                ValueError,
                dict(
                    num_segments=torch.zeros(2, dtype=torch.int32, device=self.device)
                ),
            ),
            (TypeError, dict(scan=g.scan.long())),
            (ValueError, dict(scan=g.scan[:-1])),
        )
        fields = ("perm", "seg_rows", "seg_offsets", "num_segments", "scan")
        for error, change in cases:
            kw = {name: change.get(name, getattr(g, name)) for name in fields}
            with self.assertRaises(error, msg=str(list(change))):
                K.segmented_row_scatter_add_(
                    dst.clone(), None, vals, grouped=K.SegmentedRows(**kw)
                )
        with self.assertRaises(TypeError):
            K.segmented_row_scatter_add_(dst.clone(), rows, vals.double())
        with self.assertRaises(TypeError):
            K.group_rows(rows.short(), m)
        with self.assertRaises(ValueError):
            K.group_rows(rows[::2], m)
        # The unchanged metadata still works.
        d = dst.clone()
        K.segmented_row_scatter_add_(d, None, vals, grouped=g)
        self.assertEqual(d.cpu(), _ref_fp64(dst, rows, vals).float(), atol=0, rtol=0)

    def test_index_dtypes_and_trailing_none(self):
        m, n = 30, 400
        dst = _ints((m, 5, 3), torch.float32, self.device, self.gen)
        vals = _ints((n, 5, 3), torch.float32, self.device, self.gen)
        for idt in (torch.int32, torch.int64):
            rows = _rows(m, n, "signed", self.device, dtype=idt, gen=self.gen)
            for indices in ((rows,), (rows, None), (rows, None, None)):
                with _forced() as c:
                    got = torch.ops.aten.index_put.default(
                        dst, list(indices), vals, True
                    )
                    with pn.flydsl.disabled():
                        exp = torch.ops.aten.index_put.default(
                            dst, list(indices), vals, True
                        )
                self.assertEqual(c.calls, 1)
                self.assertEqual(got, exp, atol=0, rtol=0)
        # More indices than dims is an ATen error, not a hook call.
        with _forced() as c, self.assertRaises((IndexError, RuntimeError)):
            torch.ops.aten.index_put_.default(
                dst.clone(), [rows, None, None, None], vals, True
            )
        self.assertEqual(c.calls, 0)

    # -------------------------------------------------- public forms and modes

    def test_functional_inplace_out_forms(self):
        m, n, f = 64, 512, 16
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        idx2d = rows.as_strided((n, f), (1, 0))

        def run_all():
            out = {}
            out["index_put"] = torch.index_put(dst, (rows,), vals, accumulate=True)
            out["index_put_"] = dst.clone().index_put_((rows,), vals, accumulate=True)
            out["scatter_add"] = torch.scatter_add(dst, 0, idx2d, vals)
            out["scatter_add_"] = dst.clone().scatter_add_(0, idx2d, vals)
            o = torch.empty_like(dst)
            out["scatter_add_out"] = torch.scatter_add(dst, 0, idx2d, vals, out=o)
            out["index_add"] = torch.index_add(dst, 0, rows, vals, alpha=0.5)
            out["index_add_"] = dst.clone().index_add_(0, rows, vals, alpha=0.0)
            o2 = torch.empty_like(dst)
            out["index_add_out"] = torch.index_add(
                dst, 0, rows, vals, alpha=-1.25, out=o2
            )
            return out

        with DeterministicGuard(True), _forced() as c:
            got = run_all()
            self.assertEqual(c.calls, 8)
            with pn.flydsl.disabled():
                exp = run_all()
        for k in got:
            self.assertEqual(got[k], exp[k], atol=0, rtol=0, msg=k)

    def test_gradients(self):
        m, n, f = 50, 700, 16
        rows = _rows(m, n, "hot", self.device, gen=self.gen)
        x = torch.randn(m, f, generator=self.gen).to(self.device).requires_grad_()
        g_up = torch.randn(n, f, generator=self.gen).to(self.device)
        idx2d = rows.as_strided((n, f), (1, 0))

        def grads():
            res = {}
            for name, fn in (
                ("index", lambda t: t[rows]),
                ("index_select", lambda t: t.index_select(0, rows)),
                ("gather", lambda t: t.gather(0, idx2d)),
            ):
                x.grad = None
                fn(x).backward(g_up)
                res[name] = x.grad.clone()
            return res

        with DeterministicGuard(True), _forced() as c:
            got = grads()
            # index backward uses unsafe=True (declined); index_select backward
            # reaches it through deterministic index_add; gather backward
            # through deterministic scatter_add with a zero-stride index.
            self.assertGreaterEqual(c.calls, 2)
            with pn.flydsl.disabled():
                exp = grads()
        for k in got:
            self.assertEqual(got[k], exp[k], atol=1e-4, rtol=1e-5, msg=k)

    def test_scatter_reduce_include_self_false(self):
        m, n, f = 30, 400, 8
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        idx2d = rows.as_strided((n, f), (1, 0))
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        for reduce in ("sum", "mean"):
            with DeterministicGuard(True), _forced():
                got = dst.clone().scatter_reduce_(
                    0, idx2d, vals, reduce, include_self=False
                )
                with pn.flydsl.disabled():
                    exp = dst.clone().scatter_reduce_(
                        0, idx2d, vals, reduce, include_self=False
                    )
            self.assertEqual(got, exp, atol=0, rtol=0, msg=reduce)

    def test_scatter_reduce_mean_registered_gate(self):
        """Deterministic scatter_reduce mean, forward and backward.

        The numerator and the count of ones are separate accumulating calls in
        the output dtype, and the backward rebuilds the count with
        scatter_add. In fp32 the gate serves them (the count is exact), so the
        results are exact here and equal ATen. fp16 and bf16 are declined,
        and so match ATen byte for byte, including where ATen itself is wrong
        (a saturated or infinite count).
        """
        m, n, f = 1024, 200_000, 128
        idx = torch.zeros(n, 1, dtype=torch.long, device=self.device).expand(n, f)
        grad_value = 1024.0
        for dtype in _DTYPES:
            for include_self in (False, True):
                for source in ("dense", "expanded"):
                    for value in (0.25, 1.0):

                        def run():
                            shape = (n, f) if source == "dense" else (1, f)
                            base = torch.full(
                                shape, value, dtype=dtype, device=self.device
                            )
                            base.requires_grad_()
                            src = base if source == "dense" else base.expand(n, f)
                            dst = torch.zeros(m, f, dtype=dtype, device=self.device)
                            dst.requires_grad_()
                            out = dst.scatter_reduce(
                                0, idx, src, "mean", include_self=include_self
                            )
                            out.backward(torch.full_like(out, grad_value))
                            return out.detach(), dst.grad, base.grad

                        case = f"{dtype} include_self={include_self} {source} {value}"
                        with DeterministicGuard(True):
                            with _registered() as c:
                                got = run()
                            with pn.flydsl.disabled():
                                aten = run()
                        for a, b in zip(got, aten):
                            self.assertTrue(
                                torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
                                f"{case}: differs from ATen",
                            )
                        if dtype != torch.float32:
                            self.assertEqual(c.calls, 0, msg=case)
                            continue
                        # Forward numerator (dense only) and count; backward count.
                        self.assertEqual(
                            c.calls, 3 if source == "dense" else 2, msg=case
                        )
                        count = n + int(include_self)
                        out, grad_dst, grad_base = got
                        mean = torch.tensor(value * n) / torch.tensor(float(count))
                        self.assertEqual(
                            out[0].cpu(), mean.expand(f), atol=0, rtol=0, msg=case
                        )
                        self.assertEqual(
                            out[1:].cpu(), torch.zeros(m - 1, f), atol=0, rtol=0
                        )
                        per_update = torch.tensor(grad_value) / torch.tensor(
                            float(count)
                        )
                        if source == "dense":
                            self.assertEqual(
                                grad_base.cpu(),
                                per_update.expand(n, f),
                                atol=0,
                                rtol=0,
                                msg=case,
                            )
                        # Without include_self the scattered positions of
                        # self get no gradient; untouched rows get grad / 1.
                        touched = per_update if include_self else torch.tensor(0.0)
                        self.assertEqual(
                            grad_dst[0].cpu(),
                            touched.expand(f),
                            atol=0,
                            rtol=0,
                            msg=case,
                        )
                        self.assertEqual(
                            grad_dst[1:].cpu(),
                            torch.full((m - 1, f), grad_value),
                            atol=0,
                            rtol=0,
                            msg=case,
                        )

    # --------------------------------------------------------------- fallback

    def test_fallbacks(self):
        m, n, f = 20, 50, 4
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        cases = {
            "fp64": (dst.double(), (rows,), vals.double(), True),
            # Unique rows: assignment with duplicates has no defined winner.
            "assign": (
                dst,
                (torch.randperm(m, device=self.device)[:f],),
                vals[:f],
                False,
            ),
            "broadcast": (dst, (rows,), vals[:1], True),
            "scalar_value": (dst, (rows,), torch.tensor(1.0, device=self.device), True),
            "mask": (
                dst,
                (torch.rand(m, device=self.device) > 0.5,),
                torch.ones(1, f, device=self.device),
                True,
            ),
            "two_indices": (dst, (rows, rows % f), vals[:, 0], True),
            "noncontig_values": (dst, (rows,), vals.t().contiguous().t(), True),
            "noncontig_dst": (dst.t().contiguous().t(), (rows,), vals, True),
            "noncontig_rows": (
                dst,
                (_rows(m, 2 * n, "uniform", self.device, gen=self.gen)[::2],),
                vals,
                True,
            ),
            "cpu_rows": (dst, (rows.cpu(),), vals, True),
            "empty": (dst, (rows[:0],), vals[:0], True),
        }
        with _forced() as c:
            for name, (d, idx, v, acc) in cases.items():
                before = c.calls
                got = d.clone().index_put_(idx, v, accumulate=acc)
                self.assertEqual(c.calls, before, msg=name)
                with pn.flydsl.disabled():
                    exp = d.clone().index_put_(idx, v, accumulate=acc)
                self.assertEqual(got, exp, atol=0, rtol=0, msg=name)

    def test_overlap_and_unsafe_decline(self):
        m, f = 32, 8
        buf = _ints((m + 16, f), torch.float32, self.device, self.gen)
        dst = buf[:m]
        vals = buf[8 : 8 + 16]  # overlaps dst
        rows = _rows(m, 16, "uniform", self.device, gen=self.gen)
        with _forced() as c:
            torch.ops.aten._index_put_impl_(
                dst.clone(), [rows], vals.clone(), True, True
            )
            self.assertEqual(c.calls, 0)  # unsafe=True
            self.assertFalse(impl._cond(dst, [rows], vals, True, False))
            with contextlib.suppress(RuntimeError):
                torch.ops.aten._index_put_impl_(dst, [rows], vals, True, False)
            self.assertEqual(c.calls, 0)  # overlap

    def test_subclass_and_cow_decline(self):
        from torch.testing._internal.two_tensor import TwoTensor

        m, n, f = 16, 40, 4
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        ref = _ref_fp64(dst, rows, vals).float()
        # A Python-dispatch subclass is declined without raising (the router
        # propagates cond exceptions and _is_cow_tensor raises for these).
        tt_dst = TwoTensor(dst.clone(), dst.clone())
        tt_vals = TwoTensor(vals, vals)
        self.assertFalse(impl._cond(tt_dst, [rows], tt_vals, True, False))
        with _forced():
            # Its __torch_dispatch__ unwraps to plain tensors, which may dispatch.
            tt_dst.index_put_((rows,), tt_vals, accumulate=True)
        self.assertEqual(tt_dst.a.cpu(), ref)
        self.assertEqual(tt_dst.b.cpu(), ref)
        cow = torch._lazy_clone(vals)
        self.assertTrue(torch._C._is_cow_tensor(cow))
        self.assertFalse(impl._cond(dst, [rows], cow, True, False))
        with _forced() as c:
            out = dst.clone().index_put_((rows,), cow, accumulate=True)
            self.assertEqual(c.calls, 0)
        self.assertEqual(out.cpu(), ref)

    def test_registered_gate_checks_cow_before_reading_pointers(self):
        """The alignment check calls data_ptr(), which materializes a
        copy-on-write tensor, so it must come after the COW decline."""
        from torch.testing._internal.two_tensor import TwoTensor

        m, n, f = 4096, 200_000, 64
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        self.assertTrue(impl._gated_cond(dst, [rows], vals, True, False))
        cow = torch._lazy_clone(vals)
        self.assertFalse(impl._gated_cond(dst, [rows], cow, True, False))
        self.assertTrue(
            torch._C._is_cow_tensor(cow), "the gate materialized a COW tensor"
        )
        # Control: data_ptr() does materialize it, so the check above can fail.
        cow.data_ptr()
        self.assertFalse(torch._C._is_cow_tensor(cow))
        tt = TwoTensor(dst.clone(), dst.clone())
        self.assertFalse(
            impl._gated_cond(tt, [rows], TwoTensor(vals, vals), True, False)
        )

    def test_device_and_release_checks_precede_the_kernel_import(self):
        m, n, f = 64, 512, 16
        rows = _rows(m, n, "uniform", self.device, gen=self.gen)
        vals = _ints((n, f), torch.float32, self.device, self.gen)
        dst = _ints((m, f), torch.float32, self.device, self.gen)
        self.assertTrue(impl._cond(dst, [rows], vals, True, False))
        # A None entry in sys.modules makes importing the kernel module fail.
        with mock.patch.dict(sys.modules, {_KERNELS: None}):
            with mock.patch.object(
                fu, "_get_flydsl_device_arch", return_value="gfx942"
            ):
                self.assertFalse(impl._cond(dst, [rows], vals, True, False))
            with mock.patch.object(
                impl, "_flydsl_release_validated", return_value=False
            ):
                self.assertFalse(impl._cond(dst, [rows], vals, True, False))
            # Control: an accepted device and release do reach the import.
            with self.assertRaises(ImportError):
                impl._cond(dst, [rows], vals, True, False)

    # ------------------------------------------------- devices and streams

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two GPUs")
    def test_non_current_device_non_default_stream(self):
        if not _gpu_ready(1):
            self.skipTest("device 1 is not a FlyDSL target")
        dev1 = torch.device("cuda", 1)
        m, n, f = 60, 3000, 40
        rows = _rows(m, n, "hot", dev1, gen=self.gen)
        vals = torch.randn(n, f, generator=self.gen).to(dev1)
        dst = torch.randn(m, f, generator=self.gen).to(dev1)
        with _forced() as c:
            # Warm on device 0 first, then run on device 1 while device 0 is
            # current and device 1's current stream is a side stream.
            ref = dst.to(0).index_put_((rows.to(0),), vals.to(0), accumulate=True)
            torch.cuda.synchronize(0)
            s = torch.cuda.Stream(device=dev1)
            out1 = torch.empty_like(dst)
            # torch.cuda.stream(s) also makes s's device current, so device 0
            # is made current again inside it.
            with torch.cuda.stream(s), torch.cuda.device(0):
                self.assertEqual(torch.cuda.current_device(), 0)
                self.assertEqual(torch.cuda.current_stream(dev1), s)
                self.assertNotEqual(s, torch.cuda.default_stream(dev1))
                out1.copy_(dst)
                out1.index_put_((rows,), vals, accumulate=True)
            s.synchronize()
            self.assertEqual(c.calls, 2)
        self.assertEqual(torch.cuda.current_device(), 0)
        # Same arch, same inputs: identical bytes on both devices.
        self.assertTrue(torch.equal(out1.cpu(), ref.cpu()))

    def test_cold_graph_capture(self):
        """A compile-cache miss inside CUDA-graph capture, then replays with
        changed inputs (the compile sample arguments make no host copies)."""
        K = _K()
        m, n, f = 4096, 200_000, 64
        rows = torch.arange(n, device=self.device) % m
        vals = torch.ones(n, f, device=self.device)
        dst0 = _ints((m, f), torch.float32, self.device, self.gen)
        for cold in (True, False):
            if cold:
                K.clear_cache()
            misses = K.cache_info().misses
            dst = dst0.clone()
            graph = torch.cuda.CUDAGraph()
            with _registered() as c:
                with torch.cuda.graph(graph):
                    dst.index_put_((rows,), vals, accumulate=True)
                self.assertEqual(c.calls, 1)
            self.assertEqual(K.cache_info().misses > misses, cold)
            for value in (1.0, 2.0):
                vals.fill_(value)
                dst.copy_(dst0)
                graph.replay()
                torch.cuda.synchronize()
                exp = _ref_fp64(dst0, rows, vals).float()
                self.assertEqual(dst.cpu(), exp, atol=0, rtol=0, msg=(cold, value))

    # ------------------------------------------------ out of range (abort)

    @parametrize("route", ("index_put", "scatter_add", "index_add"))
    @parametrize("which", ("neg_m_minus_1", "m"))
    def test_out_of_range_aborts(self, route, which):
        # The child checks the override is installed and serves a valid warm
        # call, prints a flushed marker, then launches with one bad row.
        # scatter_add and index_add use deterministic mode, which routes them
        # through index_put_.
        script = textwrap.dedent(
            """
            import sys
            import torch
            import torch.backends.python_native as pn
            from torch._native.ops.scatter_add import flydsl_segmented_impl as impl

            route, bad, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
            m, f = 11, 4
            torch.use_deterministic_algorithms(route != "index_put")
            calls = [0]

            def counting(*args, **kwargs):
                calls[0] += 1
                return impl._impl(*args, **kwargs)

            def run(rows):
                dst = torch.zeros(m, f, device="cuda")
                vals = torch.ones(rows.numel(), f, device="cuda")
                if route == "index_put":
                    dst.index_put_((rows,), vals, accumulate=True)
                elif route == "scatter_add":
                    dst.scatter_add_(0, rows.as_strided((rows.numel(), f), (1, 0)), vals)
                else:
                    dst.index_add_(0, rows, vals)
                return dst

            ctx = impl.forced_override(impl=counting) if mode == "flydsl" else pn.flydsl.disabled()
            with ctx as installed:
                assert mode != "flydsl" or installed, "override not installed"
                lo = -m if route == "index_put" else 0
                rows = torch.arange(lo, m, device="cuda").repeat(3)
                out = run(rows)
                torch.cuda.synchronize()
                ones = torch.ones(rows.numel(), f)
                expected = torch.zeros(m, f).index_add_(0, rows.cpu() % m, ones)
                assert torch.equal(out.cpu(), expected), "warm-up result is wrong"
                assert calls[0] == (1 if mode == "flydsl" else 0), calls
                rows[17] = bad
                print("WARM_OK", flush=True)
                run(rows)
                torch.cuda.synchronize()
            print("NO_ERROR", flush=True)
            """
        )
        bad = "-12" if which == "neg_m_minus_1" else "11"
        for mode in ("flydsl", "aten"):
            proc = subprocess.run(
                [sys.executable, "-c", script, route, bad, mode],
                capture_output=True,
                text=True,
                timeout=600,
                env=os.environ.copy(),
            )
            msg = f"{mode}: {proc.stdout[-500:]} {proc.stderr[-2000:]}"
            self.assertIn("WARM_OK", proc.stdout, msg=msg)
            self.assertNotIn("NO_ERROR", proc.stdout, msg=msg)
            self.assertNotEqual(proc.returncode, 0, msg=msg)
            self.assertRegex(
                proc.stderr,
                re.compile(
                    r"AcceleratorError|hipErrorLaunchFailure|unspecified launch failure|device-side assert"
                ),
                msg=msg,
            )

    # ------------------------------------- initialization order (subprocess)

    def test_initialization_orders_in_subprocesses(self):
        """FlyDSL compilation before and after Dynamo and the CUDA profiler.

        On the tested ROCm stack a FlyDSL compile followed by the first
        ``import torch._dynamo`` or the first CUDA profiler session aborts the
        process with LLVM's "Option ... registered more than once". The
        default-registered FlyDSL RMSNorm override fails the same way, so the
        stack, not this kernel, is at fault. Each order runs in a fresh
        process. An order that fails that way for this kernel and also for the
        RMSNorm control marks the stack incompatible: the test is skipped, and
        default registration must stay held there. Any other failure fails.
        """
        script = textwrap.dedent(
            """
            import sys
            import torch

            def dynamo():
                import torch._dynamo  # noqa: F401
                print("DYNAMO_OK", flush=True)

            def profiler():
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CUDA]):
                    (torch.ones(4, device="cuda") + 1).sum().item()
                print("PROFILER_OK", flush=True)

            def scatter_add():
                from torch._native.ops.scatter_add import flydsl_segmented_impl as impl
                from torch._native.ops.scatter_add import flydsl_segmented_kernels as K
                calls = [0]

                def counting(*args, **kwargs):
                    calls[0] += 1
                    return impl._impl(*args, **kwargs)

                m, n, f = 4096, 200_000, 64
                rows = torch.arange(n, device="cuda") % m
                dst = torch.zeros(m, f, device="cuda")
                with impl.forced_override(cond=impl._gated_cond, impl=counting) as ok:
                    assert ok, "override not installed"
                    dst.index_put_((rows,), torch.ones(n, f, device="cuda"), accumulate=True)
                torch.cuda.synchronize()
                assert calls[0] == 1 and K.cache_info().misses > 0, (calls, K.cache_info())
                assert dst[0, 0].item() == -(-n // m), dst[0, 0].item()
                print("COMPILE_OK", flush=True)

            def rmsnorm():
                # The default-registered FlyDSL override (gfx950).
                from torch._native.ops.norm import flydsl_rmsnorm_fwd as R
                x = torch.randn(4096, 8192, device="cuda", dtype=torch.bfloat16)
                w = torch.randn(8192, device="cuda", dtype=torch.bfloat16)
                torch.nn.functional.rms_norm(x, (8192,), w)
                torch.cuda.synchronize()
                info = R.rmsnorm_cache_info()["fwd"]
                assert info.misses > 0, info
                print("COMPILE_OK", flush=True)

            kernel, steps = sys.argv[1], sys.argv[2:]
            compile_step = scatter_add if kernel == "scatter_add" else rmsnorm
            for step in steps:
                {"compile": compile_step, "dynamo": dynamo, "profiler": profiler}[step]()
            print("DONE", flush=True)
            """
        )
        signature = re.compile(r"Option '[^']+' registered more than once")

        def run(kernel, steps):
            return subprocess.run(
                [sys.executable, "-c", script, kernel, *steps],
                capture_output=True,
                text=True,
                timeout=900,
                env=os.environ.copy(),
            )

        def aborted_after_compile(proc):
            return (
                proc.returncode == -signal.SIGABRT
                and "COMPILE_OK" in proc.stdout
                and "DONE" not in proc.stdout
                and bool(signature.search(proc.stderr))
            )

        orders = (
            ("compile", "dynamo"),
            ("compile", "profiler"),
            ("dynamo", "profiler", "compile", "profiler"),
        )
        incompatible, failures = [], []
        for steps in orders:
            order = " -> ".join(steps)
            proc = run("scatter_add", steps)
            if proc.returncode == 0 and "DONE" in proc.stdout:
                continue
            if aborted_after_compile(proc) and aborted_after_compile(
                run("rmsnorm", steps)
            ):
                incompatible.append(order)
                continue
            failures.append(
                f"{order}: rc={proc.returncode}\n{proc.stdout[-500:]}\n{proc.stderr[-2000:]}"
            )
        self.assertEqual(failures, [], "\n\n".join(failures))
        if incompatible:
            self.skipTest(
                f"incompatible stack: {'; '.join(incompatible)} aborts with an LLVM "
                "option registered more than once, for the FlyDSL RMSNorm override "
                "as well; keep default registration held"
            )


class TestSegmentedRowScatterAddHost(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _nodes(self):
        from torch._native import registry

        return [
            n for n in registry._graphs.get(impl._OP, []) if n.impl_fn is impl._impl
        ]

    def test_default_registration_is_held(self):
        # Nothing registers the override at import (see flydsl_segmented_impl.py).
        self.assertEqual(self._nodes(), [])
        available = (
            fu.runtime_available()
            and fu._version_is_ok()
            and not fu.check_native_jit_disabled()
        )
        with impl._restored_registry():
            impl.register_to_dispatch()
            nodes = self._nodes()
            if available:
                self.assertEqual(len(nodes), 1)
                self.assertIs(nodes[0].cond_fn, impl._gated_cond)
            else:
                self.assertEqual(nodes, [])
        self.assertEqual(self._nodes(), [])

    def test_enabled_ranges(self):
        r = impl._in_enabled_range
        # Full-vector widths: N in [200k, 4M] and M <= N.
        self.assertTrue(r(4, 64, 200_000, 4096))
        self.assertTrue(r(2, 1024, 1 << 22, 1 << 22))
        self.assertFalse(r(4, 64, 199_999, 4096))
        self.assertFalse(r(4, 128, 200_000, 200_001))
        self.assertFalse(r(4, 2048, 1 << 20, 1024))
        self.assertFalse(r(4, 32, 1 << 20, 1024))
        # bf16 F=68 is not a whole number of 16-byte vectors; fp32 F=68 is.
        self.assertTrue(r(4, 68, 200_000, 4096))
        self.assertFalse(r(2, 68, 200_000, 4096))
        # Other widths need N >= 1M and 16 updates per row on average.
        self.assertTrue(r(4, 65, 1 << 20, 65536))
        self.assertFalse(r(4, 65, 1 << 20, 65537))
        self.assertFalse(r(4, 63, (1 << 20) - 1, 1024))
        # F == 1 stays on ATen, including where the kernel was fastest.
        for m in (1, 1024, 65536):
            self.assertFalse(r(4, 1, 1 << 22, m))
        self.assertFalse(any(lo <= 1 <= hi for lo, hi, *_ in impl._ENABLED_RANGES))
        # The registered gate applies them to fp32 only.
        self.assertEqual(impl._GATED_DTYPES, (torch.float32,))

    def test_size_guards_without_large_tensors(self):
        self.assertTrue(impl._span_ok(2**31 - 1, 1))
        self.assertFalse(impl._span_ok(2**31, 1))
        self.assertFalse(impl._span_ok(2**30, 2))
        self.assertTrue(impl._span_ok(2**29 - 1, 4))
        self.assertFalse(impl._span_ok(0, 4))

    def test_cond_declines_cpu_and_flags(self):
        dst = torch.zeros(4, 2)
        rows = torch.tensor([0, 1])
        vals = torch.ones(2, 2)
        self.assertFalse(impl._cond(dst, [rows], vals, True, False))
        self.assertFalse(impl._cond(dst, [rows], vals, False, False))
        self.assertFalse(impl._cond(dst, [rows], vals, True, True))
        self.assertFalse(impl._gated_cond(dst, [rows], vals, True, False))


instantiate_parametrized_tests(TestSegmentedRowScatterAdd)


if __name__ == "__main__":
    run_tests()
