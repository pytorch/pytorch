# Owner(s): ["module: dsl-native-ops"]
"""FlyDSL overrides of index_add_, scatter_add_ and embedding_dense_backward for small
destinations (torch/_native/ops/scatter_add/flydsl_lds_*.py).

Nothing registers these overrides at import, so the GPU tests register them for the
length of the test class. Most tests also lift the two conditions that come from
benchmarks (``kernels(gated=False)``), so that any shape reaches the kernels.
"""

import contextlib
import copy
import math
import random
import subprocess
import sys
import textwrap
import unittest
from fractions import Fraction
from unittest import mock

import torch
import torch.backends.python_native as pn
from torch._native import registry
from torch._native.ops.scatter_add import flydsl_lds_impl as impl
from torch._native.ops.scatter_add.flydsl_lds_gate import ENABLED_RANGES
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfNoFlyDSL,
    TEST_FLYDSL,
    TestCase,
)
from torch.testing._internal.two_tensor import TwoTensor


AVAILABLE = (
    TEST_CUDA
    and torch.version.hip is not None
    and bool(TEST_FLYDSL)
    and impl._device_ok(torch.cuda.current_device())
)
if AVAILABLE:
    from torch._native.ops.scatter_add import flydsl_lds_kernels as K

OPS = ("index_add_", "scatter_add_", "embedding")
DTYPES = (torch.float32, torch.bfloat16, torch.float16)
KEYS = [("aten", op, "CUDA") for op, *_ in impl._OVERRIDES]


def make_keys(m, n, dist, seed=0):
    g = torch.Generator().manual_seed(seed)
    keys = torch.randint(0, m, (n,), generator=g)
    if dist == "sorted":
        keys = keys.sort().values
    elif dist == "hot":  # 90% to one row
        keys[torch.rand(n, generator=g) < 0.9] = m // 2
    elif dist == "one":
        keys[:] = m // 2
    return keys.cuda()


def run(op, src, idx, dst, padding_idx=-1):
    """``op`` with a copy of ``dst`` as destination. Embedding backward starts from zero
    and takes only the number of rows from it."""
    if op == "embedding":
        return torch.ops.aten.embedding_dense_backward(
            src, idx, dst.shape[0], padding_idx, False
        )
    dst = dst.clone()
    if op == "index_add_":
        return dst.index_add_(0, idx, src)
    return dst.scatter_add_(0, idx[:, None].expand_as(src), src)


def reference(op, src, idx, dst, padding_idx=None):
    """The same sum on the CPU in fp64."""
    out = torch.zeros_like(dst) if op == "embedding" else dst.detach()
    out, idx, src = out.double().cpu(), idx.long().cpu(), src.detach().double().cpu()
    if padding_idx is not None:
        keep = idx != padding_idx
        idx, src = idx[keep], src[keep]
    return out.index_add(0, idx, src)


def bits(t):
    return t.contiguous().view(torch.int32 if t.element_size() == 4 else torch.int16)


# Precision, largest and smallest exponent of the normal numbers.
FORMAT = {
    torch.float32: (24, 127, -126),
    torch.bfloat16: (8, 127, -126),
    torch.float16: (11, 15, -14),
}


def round_exact(x, dtype):
    """The rational ``x`` rounded once to ``dtype``, as a Python float."""
    p, emax, emin = FORMAT[dtype]
    a = abs(Fraction(x))
    if a == 0:
        return 0.0
    e = a.numerator.bit_length() - a.denominator.bit_length()
    e -= Fraction(2) ** e > a  # now 2**e <= a < 2**(e + 1)
    ulp = Fraction(2) ** (max(e, emin) - p + 1)
    v = round(a / ulp) * ulp  # ties to even
    if v > Fraction(torch.finfo(dtype).max):
        v = math.inf
    return math.copysign(float(v), x)


def threshold(dtype):
    """The midpoint between the largest finite value and the next power of two. Sums
    round to infinity from here on."""
    p, emax, _ = FORMAT[dtype]
    return torch.finfo(dtype).max + 2.0 ** (emax - p)


# The distance from the threshold to the closest sums tested: the spacing of fp64 just
# below 2**128, or the smallest fp16 number.
STEP = {torch.float32: 2.0**75, torch.bfloat16: 2.0**75, torch.float16: 2.0**-24}


def order_free(terms):
    """Whether every partial sum of ``terms``, in any order, is an fp64 number."""
    sums = {0}  # in units of 2**-149, which divides every value of the dtypes
    for t in terms:
        sums |= {s + int(t * 2.0**149) for s in sums}
    return all((abs(s) // (s & -s or 1)).bit_length() <= 53 for s in sums)


@contextlib.contextmanager
def registered():
    """Registers the overrides as an import-time ``register_to_dispatch()`` would."""
    maps = (
        registry._dsl_name_to_lib_graph,
        registry._op_symbol_to_lib_graph,
        registry._dispatch_key_to_lib_graph,
    )
    saved_maps = copy.deepcopy(maps)
    saved = {key: list(registry._graphs.get(key, [])) for key in KEYS}

    def install(key):
        registry._register_overrides_from_graph(
            *key, registry._graphs[key], filter_state=registry._filter_state
        )

    impl.register_to_dispatch()
    for key in KEYS:
        install(key)
    try:
        yield
    finally:
        for live, before in zip(maps, saved_maps):
            live.clear()
            live.update(before)
        for key in KEYS:
            registry._graphs[key] = saved[key]
            install(key)
            if not saved[key]:
                del registry._graphs[key]


class TestLdsScatterAddDispatch(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_ranges(self):
        for (op, dtype), widths in ENABLED_RANGES.items():
            for f, ranges in widths.items():
                below = 0
                for m_max, n_min, n_max in ranges:
                    self.assertLess(below, m_max)
                    self.assertLessEqual(n_min, n_max)
                    self.assertLessEqual(n_max, impl._N_MAX)
                    for m in (below + 1, m_max):
                        got = [
                            impl._in_ranges(op, dtype, m, f, n)
                            for n in (n_min - 1, n_min, n_max, n_max + 1)
                        ]
                        self.assertEqual(got, [False, True, True, False], (op, f, m))
                    below = m_max
                self.assertFalse(impl._in_ranges(op, dtype, below + 1, f, n_min))
                if f + 1 not in widths:
                    self.assertFalse(impl._in_ranges(op, dtype, 1, f + 1, 1 << 20))
        for op in ("index_add_", "scatter_add_"):  # see flydsl_lds_gate.py
            for dtype in (torch.bfloat16, torch.float16):
                self.assertNotIn((op, dtype), ENABLED_RANGES)

    def test_not_registered_at_import(self):
        conds = {cond for _, cond, _ in impl._OVERRIDES}
        for key in KEYS:
            for node in registry._graphs.get(key, []):
                self.assertNotIn(node.cond_fn, conds)

    @skipIfNoFlyDSL
    def test_registration_loads_no_runtime(self):
        script = """
            import sys
            import torch
            from torch._native import registry
            from torch._native.ops.scatter_add import flydsl_lds_impl as impl

            impl.register_to_dispatch()
            for op, cond, _ in impl._OVERRIDES:
                if registry._graphs["aten", op, "CUDA"][-1].cond_fn is not cond:
                    raise RuntimeError(f"{op} is not registered")
            if "flydsl" in sys.modules or torch.cuda.is_initialized():
                raise RuntimeError("registration loaded FlyDSL or initialized the GPU")
        """
        subprocess.run([sys.executable, "-c", textwrap.dedent(script)], check=True)

    def test_subclasses_decline_before_any_shape(self):
        # The predicate also runs on FakeTensors when a graph is decomposed. Their
        # sizes can be symbolic, and looking one up in the table would raise.
        mode = FakeTensorMode(shape_env=ShapeEnv())
        dst = mode.from_tensor(torch.zeros(4, 64), static_shapes=False)
        src = mode.from_tensor(torch.zeros(999, 64), static_shapes=False)
        idx = mode.from_tensor(torch.zeros(999, dtype=torch.long), static_shapes=False)
        self.assertIsInstance(src.shape[1], torch.SymInt)
        wrapped = TwoTensor(torch.zeros(999, 64), torch.zeros(999, 64))
        keys = torch.zeros(999, dtype=torch.long)
        for d, i, s in ((dst, idx, src), (torch.zeros(4, 64), keys, wrapped)):
            self.assertFalse(impl._index_add_cond(d, 0, i, s))
            self.assertFalse(impl._scatter_add_cond(d, 0, i, s))
            self.assertFalse(impl._embedding_cond(s, i, 4, -1, False))


@unittest.skipIf(not AVAILABLE, "requires gfx950 and FlyDSL")
class TestLdsScatterAdd(TestCase):
    hw_classification = HardwareClassification.CUDA

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        overrides = registered()
        overrides.__enter__()
        cls.addClassCleanup(overrides.__exit__, None, None, None)

    @contextlib.contextmanager
    def kernels(self, calls=1, *, gated=False):
        """Expects ``calls`` calls into the kernels, or any number but 0 for None."""
        with contextlib.ExitStack() as stack:
            if not gated:
                for name in ("_in_ranges", "_full_width_loads"):
                    lifted = mock.patch.object(impl, name, return_value=True)
                    stack.enter_context(lifted)
            entries = [
                stack.enter_context(mock.patch.object(K, name, wraps=getattr(K, name)))
                for name in ("row_scatter_add_", "embedding_backward")
            ]
            yield
        count = sum(entry.call_count for entry in entries)
        self.assertEqual(count, max(count, 1) if calls is None else calls)

    def aten(self, fn):
        with pn.flydsl.disabled():
            return fn()

    def assert_rounded(self, out, ref, msg=None):
        """``out`` is the fp64 sum ``ref`` in ``out``'s dtype, to one unit in the last
        place: a sum next to a tie can round either way."""
        eps = torch.finfo(out.dtype).eps
        out = out.detach().double().cpu()
        self.assertEqual(out, ref, rtol=eps, atol=1e-10, msg=msg)

    # Results

    @parametrize("op", OPS)
    @parametrize("dtype", DTYPES)
    def test_matches_reference(self, op, dtype):
        for i, (m, n, f, dist) in enumerate(
            (
                (1, 4096, 64, "one"),
                (3, 7, 300, "uniform"),
                (3, 255, 300, "hot"),
                (2, 70000, 63, "uniform"),
                (7, 33000, 65, "hot"),
                (32, 100000, 129, "uniform"),
                (100, 50000, 130, "sorted"),  # several feature tiles
                (5, 20000, 1, "uniform"),
                (2048, 40000, 15, "uniform"),
                (17, 300000, 127, "hot"),
            )
        ):
            idx = make_keys(m, n, dist, i)
            if i % 2 and op != "scatter_add_":
                idx = idx.int()
            src = torch.randn(n, f, device="cuda").to(dtype)
            dst = torch.randn(m, f, device="cuda").to(dtype)
            with self.kernels():
                out = run(op, src, idx, dst)
            self.assertEqual(out.dtype, dtype)
            self.assert_rounded(out, reference(op, src, idx, dst), (m, n, f, dist))

    @parametrize("dtype", DTYPES)
    def test_equals_aten_when_no_partial_rounds(self, dtype):
        idx = make_keys(6, 200, "uniform")
        src = torch.randint(-1, 2, (200, 66), device="cuda").to(dtype)
        dst = torch.randint(-8, 9, (6, 66), device="cuda").to(dtype)
        for op in OPS:
            with self.kernels():
                out = run(op, src, idx, dst)
            expected = self.aten(lambda op=op: run(op, src, idx, dst))
            self.assertEqual(bits(out), bits(expected))

    @parametrize("slices", (1, 3, 97))
    def test_slices_and_chunks(self, slices):
        # From one workgroup with 49 chunks to 97 with less than one each.
        m, n, f = 3, 50000, 40
        idx = torch.arange(n, device="cuda") % m
        src = torch.randn(n, f, device="cuda")
        dst = torch.randn(m, f, device="cuda")
        with mock.patch.object(K, "choose_slices", return_value=slices):
            with self.kernels():
                out = run("index_add_", src, idx, dst)
        self.assert_rounded(out, reference("index_add_", src, idx, dst))

    @parametrize("dtype", DTYPES)
    def test_many_rows_on_one_key(self, dtype):
        n, f = 1 << 20, 64
        idx = torch.zeros(n, dtype=torch.long, device="cuda")
        src = (torch.rand(n, f, device="cuda") / 64).to(dtype)
        # Partial sums reach 2**19 * 1000 here, far beyond fp16. The total is 0.
        src[: n // 2, 0], src[n // 2 :, 0] = 1000.0, -1000.0
        dst = torch.zeros(1, f, device="cuda", dtype=dtype)
        with self.kernels():
            out = run("index_add_", src, idx, dst)
        self.assertEqual(out[0, 0].item(), 0.0)
        self.assert_rounded(out, reference("index_add_", src, idx, dst))

    @parametrize("dtype", DTYPES)
    def test_untouched_rows_keep_their_bits(self, dtype):
        m, n, f = 9, 5000, 33
        dst = torch.randn(m, f, device="cuda").to(dtype)
        dst[1] = -0.0
        dst[3] = math.nan
        dst[5] = math.inf
        bits(dst)[7] = bits(dst)[5] + 1  # signaling NaNs: any arithmetic changes them
        idx = torch.arange(n, device="cuda") % 5 * 2  # the even rows
        src = torch.randn(n, f, device="cuda").to(dtype)
        with self.kernels():
            out = run("index_add_", src, idx, dst)
        self.assertEqual(bits(out[1::2]), bits(dst[1::2]))
        self.assert_rounded(out[::2], reference("index_add_", src, idx, dst)[::2])

    @parametrize("dtype", DTYPES)
    def test_negative_zeros(self, dtype):
        # -0.0 + -0.0 is -0.0 and 0.0 + -0.0 is 0.0, so nothing may change here.
        m, n, f = 4, 3000, 272
        dst = torch.zeros(m, f, device="cuda", dtype=dtype)
        dst[::2] = -0.0
        idx = make_keys(m, n, "uniform")
        src = torch.full((n, f), -0.0, device="cuda", dtype=dtype)
        with self.kernels(2):
            out = run("index_add_", src, idx, dst)
            grad = run("embedding", src, idx, dst)
        self.assertEqual(bits(out), bits(dst))
        self.assertEqual(bits(grad), bits(torch.zeros_like(dst)))

    @parametrize("op", OPS)
    def test_nan_and_inf(self, op):
        m, n, f = 5, 4000, 8
        dst = torch.randn(m, f, device="cuda")
        src = torch.randn(n, f, device="cuda")
        src[3, 1] = math.nan
        src[10, 2] = math.inf
        src[11, 4] = -math.inf
        idx = make_keys(m, n, "uniform")
        with self.kernels():
            out = run(op, src, idx, dst)
        self.assert_rounded(out, reference(op, src, idx, dst))

    # Exact sums

    def sums(self, op, dtype, columns, n=65536):
        """``op`` on one column per ``(destination, {row: value})``, zero in the other
        rows, with every key 0. Returns the results as Python floats."""
        src = torch.zeros(n, -(-len(columns) // 8) * 8, dtype=torch.float64)
        dst = torch.zeros(2, src.shape[1], dtype=torch.float64)
        for j, (d, rows) in enumerate(columns):
            dst[0, j] = d
            src[list(rows), j] = torch.tensor(list(rows.values()), dtype=torch.float64)
        for t in (src, dst):  # the dtype holds the chosen values
            self.assertEqual(t.to(dtype).double(), t, atol=0, rtol=0)
        idx = torch.zeros(n, dtype=torch.long, device="cuda")
        with self.kernels():
            out = run(op, src.to(dtype).cuda(), idx, dst.to(dtype).cuda())
        self.assertEqual(out[1].abs().sum().item(), 0.0)
        return out[0].tolist()[: len(columns)]

    @staticmethod
    def terms(op, column):
        dst, rows = column
        return list(rows.values()) + ([] if op == "embedding" else [dst])

    @parametrize("op", OPS)
    @parametrize("dtype", DTYPES)
    @parametrize("slices", (None, 8))
    def test_exact_sums_round_once(self, op, dtype, slices):
        # Around the overflow threshold, where a rounded partial sum decides between
        # the largest finite value and infinity. Fp64 holds every partial sum.
        n = 65536
        big, u = torch.finfo(dtype).max, STEP[dtype]
        h = threshold(dtype) - big  # half a unit in the last place of big
        a = 2.0 ** FORMAT[dtype][1]
        lists = [
            (0.0, [big, h]),
            (0.0, [big, h, -u]),
            (0.0, [big, h, u]),
            (0.0, [big, h / 2, h / 2, -u]),
            (0.0, [big] + [h / 1024] * 1024),
            (0.0, [big] + [h / 1024] * 1023),
            (0.0, [big - 2 * h, h]),
            (0.0, [big, big, -big, h]),
            (0.0, [a, a, -a, -a]),
            (-1.5 * a, [a, a]),
            (big, [h]),
            (big, [h, -u]),
            (-u, [big, h]),
        ]
        columns = []
        for d, values in lists:
            near = {3 * i + 1: v for i, v in enumerate(values)}
            far = {i * 12289 % n: v for i, v in enumerate(values)}
            self.assertEqual(len(far), len(values))
            columns += [(d, near), (d, far)]
        # Of 8 slices, the second holds both +a, or the second and third one each.
        for rows in ((8191, 8192, 16383, 16384), (8191, 8192, 16384, 24576)):
            columns.append((0.0, dict(zip(rows, (-a, a, a, -a)))))
        columns += [(-d, {r: -v for r, v in rows.items()}) for d, rows in columns]
        choose = K.choose_slices if slices is None else lambda *args: slices
        with mock.patch.object(K, "choose_slices", choose):
            got = self.sums(op, dtype, columns, n)
        for j, column in enumerate(columns):
            terms = self.terms(op, column)
            self.assertTrue(order_free(terms))
            want = round_exact(sum(map(Fraction, terms)), dtype)
            self.assertEqual(got[j], want, atol=0, rtol=0, msg=f"column {j}")

    @parametrize("op", OPS)
    @parametrize("dtype", DTYPES)
    def test_tiny_inputs_are_exact(self, op, dtype):
        fi = torch.finfo(dtype)
        ulp = fi.tiny * fi.eps  # the smallest subnormal
        values = [ulp, 8 * ulp, fi.tiny, 1.5 * fi.tiny, -fi.tiny, 2**20 * fi.tiny]
        n = 1 << 19
        src = torch.tensor(values, dtype=torch.float64).to(dtype).expand(n, -1)
        dst = torch.zeros(1, len(values), device="cuda", dtype=dtype)
        idx = torch.zeros(n, dtype=torch.long, device="cuda")
        with self.kernels():
            out = run(op, src.contiguous().cuda(), idx, dst)
        want = [round_exact(n * Fraction(v), dtype) for v in values]
        self.assertEqual(out[0].double().tolist(), want, atol=0, rtol=0)

    # The accepted error (see the kernels' docstring): the workspace is within
    # E = g * sum(|x|) of the exact sum of the source rows, g = n u / (1 - n u).

    @parametrize("op", OPS)
    @parametrize("dtype", DTYPES)
    def test_overflow_is_right_beyond_the_error_bound(self, op, dtype):
        # A thousand terms of both signs up to the largest finite value, completed so
        # that the exact sum is a little more than E from the threshold.
        p, emax, emin = FORMAT[dtype]
        big, t = torch.finfo(dtype).max, Fraction(threshold(dtype))
        n, k, extra = 6000, 1000, 200
        rng = random.Random(7)
        g = Fraction(k + extra, 2**53 - k - extra)
        columns, want = [], []
        for c in range(32):
            terms = []
            for _ in range(k):
                v = rng.uniform(0, big)
                if c % 2:  # any exponent
                    v = min(big, 2.0 ** rng.uniform(emin - p + 1, emax + 1))
                terms.append(rng.choice((-1, 1)) * round_exact(v, dtype))
            start = int(op != "embedding" and c % 3 == 0)  # term 0 is the destination
            partial = sum(map(Fraction, terms))
            size = sum(abs(Fraction(v)) for v in terms[start:])
            delta = g * (size + 2 * (abs(partial) + t))
            delta = Fraction(2) ** math.ceil(math.log2(delta))
            over, sign = c % 4 > 1, (-1, 1)[c // 4 % 2]
            total = sign * (t + delta if over else t - delta)
            rest = total - partial
            while rest:
                terms.append(max(-big, min(big, round_exact(rest, dtype))))
                rest -= Fraction(terms[-1])
            self.assertLessEqual(len(terms), k + extra)
            self.assertGreater(delta, g * sum(abs(Fraction(v)) for v in terms[start:]))
            rows = rng.sample(range(n), len(terms) - start)
            columns.append((terms[0] if start else 0.0, dict(zip(rows, terms[start:]))))
            want.append(sign * (math.inf if over else big))
        self.assertEqual(self.sums(op, dtype, columns, n), want, atol=0, rtol=0)

    @parametrize("op", OPS)
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_overflow_within_the_error_bound(self, op, dtype):
        # Closer to the threshold than E, both of its sides are accepted.
        n = 65536
        big, u = torch.finfo(dtype).max, STEP[dtype]
        h = threshold(dtype) - big
        columns = [
            (0.0, {128: big, 129: h, 130: -u / 2}),
            (0.0, {0: big, 1: h, n - 2048: -3 * u / 8, n - 1024: 3 * u / 8}),
            (-1.0, {0: big, 1: h, 2: 2.0}),
        ]
        if dtype == torch.float32:
            columns.append((0.0, {0: big, n - 128: h - 16 * u, n - 32: 61 * u / 4}))
        for column, got in zip(columns, self.sums(op, dtype, columns, n)):
            total = sum(map(Fraction, self.terms(op, column)))
            size = sum(abs(Fraction(v)) for v in column[1].values())
            distance = abs(total - Fraction(threshold(dtype)))
            self.assertLess(distance, Fraction(n, 2**53 - n) * size)
            self.assertIn(got, (big, math.inf), str(column))

    @parametrize("op", OPS)
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_severe_cancellation(self, op, dtype):
        # -a + a + 1. Up to 2**52 fp64 keeps the 1. At 2**60 a partial sum a + 1
        # rounds to a, so 0 is accepted as well.
        for a, accepted in ((2.0**52, (1.0,)), (2.0**60, (0.0, 1.0))):
            columns = [
                (0.0, {127: -a, 128: a, 129: 1.0}),
                (0.0, {0: -a, 40000: a, 65535: 1.0}),
                (0.0, {65535: -a, 1: a, 0: 1.0}),
            ]
            if op != "embedding":
                columns += [(-a, {0: a, 65535: 1.0}), (-a, {128: a, 129: 1.0})]
            for column, got in zip(columns, self.sums(op, dtype, columns)):
                self.assertIn(got, accepted, str(column))

    def epilogue(self, dtype, out, ws, inplace):
        """The values of ``ws`` rounded into ``out`` by the epilogue alone."""
        out = torch.tensor(out, dtype=torch.float64).to(dtype).cuda().view(4, -1)
        ws = torch.tensor(ws, dtype=torch.float64, device="cuda").view(4, -1)
        K._epilogue(out, ws, inplace=inplace)()
        return out.view(-1).cpu()

    @parametrize("dtype", DTYPES)
    def test_epilogue_rounds_the_workspace_once(self, dtype):
        # Ties, the fp64 numbers next to them, subnormal results, the threshold,
        # infinities and NaN.
        p, emax, emin = FORMAT[dtype]
        ws = [math.inf, -math.inf, math.nan]
        for e in (emin - p, emin - p + 1, emin - 2, emin, -1, 0, 3, emax - 1, emax):
            ulp, lead = 2.0 ** (max(e, emin) - p + 1), 2.0**e
            for base in (lead, lead + ulp, 2 * lead - ulp):
                for v in (base, base + ulp / 2, base + ulp):
                    near = (v, math.nextafter(v, 0.0), math.nextafter(v, math.inf))
                    ws += [s * x for x in near for s in (1, -1)]
        self.assertIn(threshold(dtype), ws)
        ws += [-0.0] * (-len(ws) % 4)
        want = [round_exact(v, dtype) if math.isfinite(v) else v for v in ws]
        got = self.epilogue(dtype, [1.0] * len(ws), ws, inplace=False)
        want = torch.tensor(want, dtype=torch.float64).to(dtype)
        self.assertEqual(got, want, atol=0, rtol=0)

    @parametrize("dtype", DTYPES)
    def test_epilogue_adds_the_destination_exactly(self, dtype):
        # dst + ws can need about 100 bits. Rounding it to fp64 first would go wrong
        # next to a tie and give infinity just below the threshold.
        p, emax, emin = FORMAT[dtype]
        big = torch.finfo(dtype).max
        pairs = []
        for e in (emin - p + 1, emin, -1, 0, 5, emax - 1, emax):
            ulp = 2.0 ** (max(e, emin) - p + 1)
            for d in (2.0**e, 2.0**e + ulp, 2.0 ** (e + 1) - ulp):
                for s in (ulp / 4, ulp / 2, ulp, 1.5 * ulp, -ulp / 2, -1.5 * ulp):
                    for x in (0.0, 2.0**-52, -(2.0**-53), 2.0**-30, -(2.0**-30)):
                        pairs.append((d, s * (1 + x)))
        rng = random.Random(3)
        for _ in range(3000):
            d = round_exact(2.0 ** rng.uniform(emin - p, emax), dtype)
            s = 2.0 ** (math.log2(d or 1.0) + rng.uniform(-60, 30))
            pairs.append((d, rng.choice((1, -1)) * s * rng.uniform(1, 2)))
        pairs += [(-d, -s) for d, s in pairs]
        want = [round_exact(Fraction(d) + Fraction(s), dtype) for d, s in pairs]
        twice = [round_exact(d + s, dtype) for d, s in pairs]
        # The pairs tell one rounding from two, at the threshold as well.
        self.assertGreater(sum(a != b for a, b in zip(want, twice)), 100)
        self.assertIn((big, math.inf), list(zip(want, twice)))
        for s in (math.inf, -math.inf, math.nan, -0.0):  # adding -0.0 changes nothing
            pairs.append((1.0, s))
            want.append(1.0 + s)
        self.assertEqual(len(pairs) % 4, 0)
        dst, ws = zip(*pairs)
        got = self.epilogue(dtype, dst, ws, inplace=True)
        want = torch.tensor(want, dtype=torch.float64).to(dtype)
        self.assertEqual(got, want, atol=0, rtol=0)

    # Embedding padding

    @parametrize("dtype", DTYPES)
    def test_embedding_padding(self, dtype):
        # Keys equal to padding_idx are skipped whatever its value.
        m, n, f = 16, 6000, 64
        src = torch.randn(n, f, device="cuda").to(dtype)
        dst = torch.zeros(m, f)
        for padding_idx in (-5, -1, 0, 3, 40):
            for every in (1, 2):
                idx = make_keys(m, n, "uniform")
                idx[::every] = padding_idx
                with self.kernels():
                    out = run(
                        "embedding",
                        src.view(2, -1, f),
                        idx.view(2, -1),
                        dst,
                        padding_idx,
                    )
                ref = reference("embedding", src, idx, dst, padding_idx)
                self.assert_rounded(out, ref, (padding_idx, every))

    # Layouts, streams, devices and autograd

    @parametrize("offsets", ((1, 0), (0, 1), (1, 1), (16, 32)))
    def test_offset_views(self, offsets):
        s0, d0 = offsets
        m, n, f = 6, 9000, 24
        src = torch.randn(n * f + 64, device="cuda")[s0 : s0 + n * f].view(n, f)
        buffer = torch.randn(m * f + 64, device="cuda")
        before = buffer.clone()
        dst = buffer[d0 : d0 + m * f].view(m, f)
        idx = make_keys(m, n, "hot")
        ref = reference("index_add_", src, idx, dst)
        with self.kernels():
            dst.index_add_(0, idx, src)
        self.assert_rounded(dst, ref)
        self.assertEqual(bits(buffer[:d0]), bits(before[:d0]))
        self.assertEqual(bits(buffer[d0 + m * f :]), bits(before[d0 + m * f :]))

    def test_compiling_adds_nothing(self):
        # flyc.compile launches the kernels once, on operands of its own.
        K.cache_clear()
        idx = make_keys(3, 5000, "uniform")
        src = torch.randint(-2, 3, (5000, 20), device="cuda").float()
        dst = torch.zeros(3, 20, device="cuda")
        ref = reference("index_add_", src, idx, dst)
        for calls in (1, 2):
            with self.kernels():
                dst.index_add_(0, idx, src)
            self.assertEqual(dst.double().cpu(), calls * ref, atol=0, rtol=0)
            self.assertEqual(K._compile_accumulate.cache_info().misses, 1)

    def test_other_stream(self):
        idx = make_keys(8, 200000, "uniform")
        src = torch.randn(200000, 64, device="cuda")
        dst = torch.randn(8, 64, device="cuda")
        ref = reference("index_add_", src, idx, dst)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with self.kernels(), torch.cuda.stream(stream):
            dst.index_add_(0, idx, src)
            out = dst * 1.0
        torch.cuda.current_stream().wait_stream(stream)
        self.assert_rounded(out, ref)

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two GPUs")
    def test_other_device(self):
        # FlyDSL compiles for and launches on the current device. With peer access the
        # wrong one can still give the right sums, so check the device itself.
        idx = make_keys(8, 50000, "uniform").to("cuda:1")
        src = torch.randn(50000, 64, device="cuda:1")
        dst = torch.randn(8, 64, device="cuda:1")
        accumulate, current = K._accumulate, []

        def spy(*args):
            current.append(torch.cuda.current_device())
            accumulate(*args)

        with torch.cuda.device(0), mock.patch.object(K, "_accumulate", spy):
            with self.kernels():
                out = run("index_add_", src, idx, dst)
            self.assertEqual((current, torch.cuda.current_device()), ([1], 0))
        self.assert_rounded(out, reference("index_add_", src, idx, dst))

    def test_autograd(self):
        idx = make_keys(12, 8000, "hot")
        weight = torch.randn(12, 32, device="cuda", requires_grad=True)
        g = torch.randn(8000, 32, device="cuda")
        with self.kernels():
            torch.nn.functional.embedding(idx, weight).backward(g)
        self.assert_rounded(weight.grad, reference("embedding", g, idx, weight))
        src = torch.randn(8000, 32, device="cuda", requires_grad=True)
        with self.kernels():
            weight.clone().index_add_(0, idx, src).sum().backward()
        self.assertEqual(src.grad, torch.ones_like(src))

    def test_mean_reductions(self):
        # They count through these ops and sum elsewhere.
        m, n, f = 7, 442000, 16
        idx = make_keys(m, n, "hot")
        wide = idx[:, None].expand(n, f)
        x0, s0 = torch.rand(m, f, device="cuda"), torch.rand(n, f, device="cuda")

        def means():
            outs = []
            for include_self in (True, False):
                for op, i in (("scatter_reduce", wide), ("index_reduce", idx)):
                    x, s = x0.clone().requires_grad_(), s0.clone().requires_grad_()
                    y = getattr(x, op)(0, i, s, "mean", include_self=include_self)
                    y.sum().backward()
                    outs += [y.detach(), x.grad, s.grad]
            return outs

        with self.kernels(None, gated=True):
            got = means()
        self.assertEqual(got, self.aten(means), atol=1e-5, rtol=1e-4)

    def test_counts_stay_exact_in_fp32(self):
        # From 2**24 rows on a count of ones would no longer fit fp32, so the kernels
        # leave it to ATen, whose sums stall there as well.
        ones = torch.ones(1 << 24, 2, device="cuda")
        idx = torch.zeros(1 << 24, dtype=torch.long, device="cuda")
        for n, calls in (((1 << 24) - 1, 1), (1 << 24, 0)):
            with self.kernels(calls):
                count = run("index_add_", ones[:n], idx[:n], ones[:3])
            self.assertEqual(count[0].tolist(), [2.0**24] * 2)

    # Dispatch

    def test_ranges_through_the_public_ops(self):
        for (op, dtype), widths in ENABLED_RANGES.items():
            f, (m, n, _) = min(
                ((f, r) for f, ranges in widths.items() for r in ranges),
                key=lambda x: x[0] * x[1][1],
            )
            padding_idx = 0 if op == "embedding_padding" else -1
            op = op.removesuffix("_padding")
            idx = make_keys(m, n, "uniform")
            src = torch.randn(n, f, device="cuda").to(dtype)
            dst = torch.randn(m, f, device="cuda").to(dtype)
            with self.kernels(gated=True):
                out = run(op, src, idx, dst, padding_idx)
            ref = reference(op, src, idx, dst, padding_idx)
            self.assert_rounded(out, ref, (op, dtype, m, f, n))
            with self.kernels(0, gated=True):
                run(op, src[1:], idx[1:], dst, padding_idx)

    def test_misaligned_source_declines(self):
        # Only the source is read in vectors, so its address alone matters.
        m, n, f = 2, 10880, 64
        idx = make_keys(m, n, "uniform")
        src = torch.randn(n * f + 1, device="cuda")
        dst = torch.randn(m * f + 1, device="cuda")
        for s0, d0, calls in ((0, 0, 1), (1, 0, 0), (0, 1, 1)):
            with self.kernels(calls, gated=True):
                dst[d0 : d0 + m * f].view(m, f).index_add_(
                    0, idx, src[s0 : s0 + n * f].view(n, f)
                )

    def test_declined_calls(self):
        m, n, f = 8, 4000, 32
        idx = make_keys(m, n, "uniform")
        src = torch.randn(n, f, device="cuda")
        dst = torch.randn(m, f, device="cuda")
        wide = idx[:, None].expand_as(src)
        square = torch.randn(m, m, device="cuda")
        backward = torch.ops.aten.embedding_dense_backward
        calls = {
            "alpha": lambda: dst.index_add_(0, idx, src, alpha=2),
            "dim 1": lambda: square.index_add_(1, idx[:m], src[:m, :m].contiguous()),
            "fp64": lambda: dst.double().index_add_(0, idx, src.double()),
            "integers": lambda: dst.int().index_add_(0, idx, src.int()),
            "strided source": lambda: dst.index_add_(0, idx[: n // 2], src[::2]),
            "strided index": lambda: dst.index_add_(0, idx[::2], src[: n // 2]),
            "no rows": lambda: dst.index_add_(0, idx[:0], src[:0]),
            "strided scatter index": lambda: dst.scatter_add_(
                0, wide[::2], src[: n // 2]
            ),
            "int32 scatter index": lambda: dst.scatter_add_(
                0, idx.int()[:, None].expand_as(src), src
            ),
            "index per element": lambda: dst.scatter_add_(0, wide.contiguous(), src),
            "transposed index": lambda: dst.scatter_add_(
                0, wide.t().contiguous().t(), src
            ),
            "narrow index": lambda: dst.scatter_add_(0, wide[:, :8], src),
            "scale_grad_by_freq": lambda: backward(src, idx, m, -1, True),
            "wide padding_idx": lambda: backward(src, idx, m, 1 << 31, False),
            "two rows per key": lambda: backward(src, idx[: n // 2], m, -1, False),
            "overlap": lambda: src[:m].index_add_(0, idx, src),
        }
        for name, call in calls.items():
            with self.subTest(name), self.kernels(0):
                with contextlib.suppress(RuntimeError):  # ATen rejects some of them
                    call()
        for warn_only in (False, True):
            with DeterministicGuard(True, warn_only=warn_only), self.kernels(0):
                for op in OPS:
                    run(op, src, idx, dst)

    def test_byte_limit(self):
        # The workspace is the largest operand of the first shape, the source of the
        # second.
        for m, n, limit in ((8, 15, 8 * 8 * 32), (2, 500, 500 * 32 * 4)):
            idx = make_keys(m, n, "uniform")
            src = torch.randn(n, 32, device="cuda")
            dst = torch.randn(m, 32, device="cuda")
            for op in OPS:
                for bound, calls in ((limit, 1), (limit - 1, 0)):
                    with mock.patch.object(impl, "_INT32_MAX", bound):
                        with self.kernels(calls):
                            run(op, src, idx, dst)

    def test_no_geometry_declines(self):
        # LDS cannot hold 2048 rows of one 4-element vector each.
        src = torch.randn(4096, 16, device="cuda")
        idx = make_keys(2048, 4096, "uniform")
        with self.kernels(0):
            run("index_add_", src, idx, torch.zeros(2048, 16, device="cuda"))

    def test_rank_limit(self):
        # ATen raises from 25 dims on, or takes another path.
        m, n, f = 2, 4096, 16
        idx = make_keys(m, n, "uniform")
        for rank, calls in ((24, 1), (25, 0)):
            ones = (1,) * (rank - 2)
            src = torch.randn(n, f, *ones, device="cuda")
            dst = torch.zeros(m, f, *ones, device="cuda")
            wide = idx.view(n, 1, *ones).expand_as(src)
            grad, keys = src.view(*ones, n, f), idx.view(*ones, n)
            backward = torch.ops.aten.embedding_dense_backward
            for call in (
                lambda d=dst, s=src: d.index_add_(0, idx, s),
                lambda d=dst, s=src, i=wide: d.scatter_add_(0, i, s),
                lambda g=grad, i=keys: backward(g, i, m, -1, False),
            ):
                with self.kernels(calls), contextlib.suppress(RuntimeError):
                    call()

    @parametrize("gated", (False, True))
    @parametrize("which", ("src", "idx"))
    def test_copy_on_write_operands_stay_lazy(self, gated, which):
        dst = torch.zeros(2, 64, device="cuda")
        for op in OPS:
            operands = {
                "src": torch.ones(65536, 64, device="cuda"),
                "idx": torch.zeros(65536, dtype=torch.long, device="cuda"),
            }
            lazy = operands[which] = operands[which]._lazy_clone()
            address = lazy.const_data_ptr()
            with self.kernels(0, gated=gated):
                out = run(op, **operands, dst=dst)
            self.assertTrue(torch._C._is_cow_tensor(lazy), op)
            self.assertEqual(lazy.const_data_ptr(), address, op)
            self.assertEqual(out[0], torch.full_like(out[0], 65536.0), msg=op)

    def test_slices_keep_a_row_floor(self):
        for m, f in ((512, 64), (2, 64), (32, 1024)):
            geo = K.geometry(m, f, 4)
            tiles = -(-f // geo.ft)
            floor = max(4 * m, 8 * geo.row_groups)
            for n in (100, floor - 1, floor, 2 * floor - 1, 10**5, 10**6):
                slices = K.choose_slices(n, m, tiles, geo, 256)
                rows = [(s + 1) * n // slices - s * n // slices for s in range(slices)]
                self.assertGreaterEqual(min(rows), min(n, floor), (m, f, n))

    # A key out of range traps the wave, which ends the process: use a child.

    @parametrize(
        "op,key",
        (
            ("rows", -1),
            ("rows", 5),
            ("rows", 2**32 + 1),
            ("embedding", -2),
            ("embedding", 5),
        ),
    )
    def test_key_out_of_range_traps(self, op, key):
        script = """
            import sys
            import torch
            from torch._native.ops.scatter_add import flydsl_lds_kernels as K

            def call():
                if sys.argv[1] == "rows":
                    K.row_scatter_add_(torch.zeros(5, 32, device="cuda"), idx, src)
                else:
                    K.embedding_backward(src, idx, 5, -1)
                torch.cuda.synchronize()

            src = torch.ones(4096, 32, device="cuda")
            idx = torch.arange(4096, device="cuda") % 5
            call()
            print("VALID KEYS PASS", flush=True)
            idx[1234] = int(sys.argv[2])
            call()
            print("BAD KEY PASSES", flush=True)
        """
        child = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script), op, str(key)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(child.stdout.strip(), "VALID KEYS PASS", msg=child.stderr)
        self.assertNotEqual(child.returncode, 0)
        # Which error reports the trap depends on the GPU.
        self.assertRegex(
            child.stderr,
            "hipErrorIllegalAddress|hipErrorLaunchFailure|HSA_STATUS_ERROR_EXCEPTION",
        )


instantiate_parametrized_tests(TestLdsScatterAdd)


if __name__ == "__main__":
    run_tests()
