# Owner(s): ["module: inductor"]

import functools
import math
import re
import types
import unittest.mock

import torch
import torch._dynamo
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.choices import InductorChoices
from torch._inductor.heuristics.template.triton import (
    _shared_memory_per_block,
    BaseHeuristicSingleton,
    CUDAConfigHeuristic,
    ROCmConfigHeuristic,
    ScatterPreaggConfig,
    ScatterPreaggTarget,
    XPUConfigHeuristic,
)
from torch._inductor.kernel import scatter_preagg
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.select_algorithm import NoValidChoicesError
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import HAS_GPU_AND_TRITON


def _hot_indices(n, num_rows, device, hot_fraction=0.5, dtype=torch.int64):
    tail = torch.randint(0, num_rows, (n,), device=device, dtype=dtype)
    hot = torch.rand(n, device=device) < hot_fraction
    return torch.where(hot, torch.zeros_like(tail), tail)


def _inputs(device, rows, tokens, inner, dtype=None, hot=True):
    """A zero output of ``rows`` rows, indices into them (half to row 0 if
    ``hot``) and values to scatter."""
    x = torch.zeros(rows, inner, device=device, dtype=dtype)
    if hot:
        idx = _hot_indices(tokens, rows, device)
    else:
        idx = torch.randint(0, rows, (tokens,), device=device)
    return x, idx, torch.randn(tokens, inner, device=device, dtype=dtype)


def _decomposes_embedding_backward(device):
    # XPU keeps embedding_dense_backward as an ATen fallback.
    return torch.device(device).type != "xpu"


def _count(name):
    return counters["inductor"][f"scatter_preagg_{name}"]


def _copies(code):
    """The output copies a generated scatter kernel takes turns over."""
    (copies,) = re.findall(r"COPIES : tl\.constexpr = (\d+)", code)
    return int(copies)


_SCATTER_FNS = {
    "index_put": lambda x, i, v: torch.index_put(x, (i,), v, accumulate=True),
    "index_add": lambda x, i, v: x.index_add(0, i, v),
    "scatter_add": lambda x, i, v: x.scatter_add(0, i[:, None].expand_as(v), v),
    "scatter_reduce": lambda x, i, v: x.scatter_reduce(
        0, i[:, None].expand_as(v), v, "sum", include_self=False
    ),
    "scatter_reduce_add": lambda x, i, v: x.scatter(
        0, i[:, None].expand_as(v), v, reduce="add"
    ),
}


class _IndexPut(torch.nn.Module):
    def forward(self, x, i, v):
        return _SCATTER_FNS["index_put"](x, i, v)


def _cfg(block_t, block_d, d_iters, num_warps):
    return ScatterPreaggConfig(block_t, block_d, d_iters, 1, num_warps)


def _isolate_heuristics(case):
    """Build config heuristics without querying a device or importing Triton."""
    heuristics = "torch._inductor.heuristics.template.triton"
    case.enterContext(
        unittest.mock.patch.dict(BaseHeuristicSingleton._instances, clear=True)
    )
    case.enterContext(
        unittest.mock.patch(f"{heuristics}.get_backend_num_stages", return_value=2)
    )
    case.enterContext(
        unittest.mock.patch(f"{heuristics}.kpack_supported", return_value=False)
    )


def _require_template(case):
    device = torch.device(case.device_type)
    if not HAS_GPU_AND_TRITON or device.type not in ("cuda", "xpu"):
        case.skipTest("requires a CUDA, ROCm or XPU device and Triton")
    # Fail rather than skip, so a broken gate cannot pass as skipped tests.
    with config.patch(scatter_preagg_template=True):
        case.assertTrue(
            V.choices.should_use_scatter_preagg_template(device),
            f"no scatter pre-aggregation template on {device.type}",
        )


def _with_configs(*cfgs):
    return unittest.mock.patch.object(
        InductorChoices, "get_scatter_preagg_configs", return_value=list(cfgs)
    )


class TestScatterPreagg(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        _require_template(self)
        self.enterContext(config.patch(scatter_preagg_template=True))
        # Deterministic mode declines the template; other suites can leave it
        # on.
        self.enterContext(DeterministicGuard(False))
        torch._dynamo.reset()
        counters.clear()
        torch.manual_seed(0)

    def _check(self, fn, *args, applied=True, atol=1e-3, rtol=1e-4):
        """Compare with eager and check whether the template applied; returns
        the generated code."""
        expect = fn(*[a.clone() for a in args])
        actual, codes = run_and_get_code(
            torch.compile(fn, fullgraph=True), *[a.clone() for a in args]
        )
        self.assertEqual(actual, expect, atol=atol, rtol=rtol)
        self.assertEqual(
            _count("applied") > 0,
            applied,
            msg=f"counters={dict(counters['inductor'])}",
        )
        return "\n".join(codes)

    @parametrize("scale_grad_by_freq", [False, True])
    def test_embedding_dense_backward(self, device, scale_grad_by_freq):
        n, v, d = 50_000, 24, 32
        idx = _hot_indices(n, v, device, dtype=torch.int32)
        x = torch.randn(n, 224, device=device)

        def fn(i, a):
            return torch.ops.aten.embedding_dense_backward(
                a[:, 184 : 184 + d], i, v, -1, scale_grad_by_freq
            )

        self._check(
            fn,
            idx,
            x,
            applied=_decomposes_embedding_backward(device),
            atol=1e-2,
            rtol=1e-3,
        )

    @parametrize("scale_grad_by_freq", [False, True])
    def test_embedding_padding_idx(self, device, scale_grad_by_freq):
        # The padding row's gradient is masked off.
        padding_idx = 3
        idx = _hot_indices(20_000, 24, device)
        idx[::7] = padding_idx
        grad = torch.randn(20_000, 16, device=device)

        def fn(g, i):
            return torch.ops.aten.embedding_dense_backward(
                g, i, 24, padding_idx, scale_grad_by_freq
            )

        self._check(fn, grad, idx, applied=_decomposes_embedding_backward(device))

    @parametrize("dim", [1, -1])
    @parametrize("op", ["scatter_add", "scatter_reduce"])
    def test_narrow_index_nonzero_dim(self, device, dim, op):
        # An index narrower than the output and src outside the scatter dim
        # writes only the positions it covers.
        x = torch.randn(8, 16, 32, device=device)
        size = [s // 2 for s in x.shape]
        size[dim] = 512
        idx = torch.randint(0, 4, size, device=device)
        src = torch.randn([s + 3 for s in size], device=device)

        def fn(x, i, s):
            if op == "scatter_add":
                return x.scatter_add(dim, i, s)
            return x.scatter_reduce(dim, i, s, "sum", include_self=False)

        self._check(fn, x, idx, src, rtol=1e-3)

    def test_index_put_broadcast_values_nonzero_dim(self, device):
        # A 2-D index on dim 1, with values broadcast over the index dims.
        x = torch.zeros(16, 64, 32, device=device)
        idx = torch.randint(0, 8, (32, 16), device=device)
        v = torch.randn(16, 1, 1, 32, device=device)

        def fn(x, i, v):
            return torch.ops.aten.index_put(x, [None, i], v, True)

        self._check(fn, x, idx, v, rtol=1e-3)

    def test_masked_accumulate_broadcast_values_nonzero_dim(self, device):
        # The masked index_put of embedding backward, on dim 1 with values and
        # mask broadcast over different dims.
        x = torch.zeros(16, 64, 32, device=device)
        idx = torch.randint(0, 64, (512,), device=device)
        mask = torch.rand(512, 1, device=device) < 0.9
        v = torch.randn(16, 1, 32, device=device)

        def fn(x, m, i, v):
            return torch.ops.aten._unsafe_masked_index_put_accumulate(
                x, m, [None, i], v
            )

        self._check(fn, x, mask, idx, v, rtol=1e-3)

    @parametrize("mask_shape", ["index", "rows", "tokens", "inner"])
    def test_masked_accumulate(self, device, mask_shape):
        # The lowering zeroes masked-off values and clamps their indices, which
        # may be out of range, before the template sees them.
        a, b, d = 64, 128, 4
        idx = torch.randint(0, 8, (a, b), device=device)
        vals = torch.randn(a, b, d, device=device)
        shape = {"index": (a, b, 1), "rows": (a, 1, 1), "tokens": (b, 1), "inner": (d,)}
        mask = torch.rand(shape[mask_shape], device=device) > 0.3
        if mask_shape == "index":
            idx[0, 0] = -50
            mask[0, 0] = False

        def fn(out, mask, i, v):
            return torch.ops.aten._unsafe_masked_index_put_accumulate(out, mask, [i], v)

        self._check(fn, torch.zeros(8, d, device=device), mask, idx, vals)

    def test_multi_index_non_adjacent(self, device):
        x = torch.zeros(8, 16, 6, device=device)
        i0 = torch.randint(0, 8, (20_000,), device=device)
        i1 = torch.randint(0, 6, (20_000,), device=device)
        v = torch.randn(20_000, 16, device=device)

        def fn(x, i0, i1, v):
            x[i0, :, i1] += 0
            return torch.ops.aten.index_put(x, [i0, None, i1], v, True)

        self._check(fn, x, i0, i1, v)

    def test_fused_value_producer(self, device):
        x = torch.zeros(32, 64, device=device)
        idx = _hot_indices(20_000, 32, device)
        a = torch.randn(20_000, 64, device=device)
        b = torch.randn(64, device=device)

        def fn(x, i, a, b):
            return torch.index_put(x, (i,), (a * b).relu() + 1, accumulate=True)

        self._check(fn, x, idx, a, b)

    def test_index_add_dim1_alpha(self, device):
        x = torch.randn(16, 48, device=device)
        idx = _hot_indices(30_000, 48, device)
        src = torch.randn(16, 30_000, device=device)

        def fn(x, i, s):
            return x.index_add(1, i, s, alpha=2.5)

        self._check(fn, x, idx, src, atol=1e-2)

    def test_declines_without_device_target(self, device):
        # A device that does not report the target's properties (e.g. no
        # shared memory size) declines rather than failing the compile.
        x, idx, v = _inputs(device, 64, 20_000, 32)
        with unittest.mock.patch.object(
            InductorChoices,
            "get_scatter_preagg_target",
            side_effect=NotImplementedError,
        ):
            self._check(_SCATTER_FNS["index_add"], x, idx, v, applied=False)
        self.assertEqual(_count("skipped_device_target"), 1)

    @config.patch(epilogue_fusion_with_atomic_add=True)
    def test_declines_for_atomic_epilogue_fusion(self, device):
        # The regular lowering's atomics can fuse into a template epilogue.
        x, idx, v = _inputs(device, 64, 20_000, 32)
        self._check(_SCATTER_FNS["index_add"], x, idx, v, applied=False)
        self.assertEqual(
            _count("skipped_epilogue_fusion_with_atomic_add"),
            1,
        )

    @parametrize("op", list(_SCATTER_FNS))
    def test_deterministic_left_to_eager(self, device, op):
        # Deterministic mode keeps eager's kernels. The lowerings fall back
        # before the template sees these scatters, so its own deterministic
        # decline is only a backstop.
        x = torch.zeros(32, 256, device=device)
        idx = _hot_indices(1 << 16, 32, device)
        v = torch.randn(1 << 16, 256, device=device)
        self.enterContext(DeterministicGuard(True))
        # index_put runs the same kernel as eager, summing in the same order.
        tol = {"atol": 0, "rtol": 0} if op == "index_put" else {}
        code = self._check(_SCATTER_FNS[op], x, idx, v, applied=False, **tol)
        self.assertRegex(code, r"aten\.(index_put_|index_add|scatter)")

    def test_inplace_graph_inputs(self, device):
        # Mutating graph inputs in place still reaches the template.
        b, n, rows, d = 2, 8192, 8, 4
        idx = torch.randint(0, 4, (n,), device=device)
        scatter_idx = idx.view(1, n, 1).expand(b, n, d)
        vals = torch.randn(b, n, d, device=device)

        def fn(index_out, scatter_out, idx, scatter_idx, vals):
            index_out.index_add_(1, idx, vals)
            scatter_out.scatter_add_(1, scatter_idx, vals)
            return index_out, scatter_out

        outs = (torch.zeros(b, rows, d, device=device),) * 2
        with config.patch(scatter_preagg_template_min_numel=0):
            self._check(fn, *outs, idx, scatter_idx, vals, atol=1e-2, rtol=1e-3)
        self.assertEqual(_count("applied"), 2)

    @parametrize(
        "producer",
        ["cumsum_values", "cumsum_indices", "layer_norm_embedding", "cumsum_embedding"],
    )
    def test_realized_unfrozen_inputs(self, device, producer):
        # Values and indices from realized buffers whose layouts are still
        # flexible are traced while planning, which needs them fixed.
        n, rows, d = 20_000, 64, 32
        x, idx, v = _inputs(device, rows, n, d)
        # Inductor keeps embedding_dense_backward itself in eager on some
        # backends and modes, so trace its decomposition.
        embedding_backward = torch._decomp.decompositions.embedding_dense_backward

        def fn(x, i, v):
            if producer == "cumsum_values":
                return x.index_add(0, i, v.cumsum(1))
            if producer == "cumsum_indices":
                return x.index_add(0, i.cumsum(0) % rows, v)
            if producer == "layer_norm_embedding":
                grad = torch.nn.functional.layer_norm(v, (d,))
                return embedding_backward(grad, i, rows, -1, False)
            return embedding_backward(v, i.cumsum(0) % rows, rows, -1, False)

        self._check(fn, x, idx, v, atol=1e-1, rtol=1e-3)

    def _no_valid_choices(self, fail_on):
        """Make the ``fail_on``-th (1-based) template selection find no valid
        choice, and record the selections made."""
        selected = []
        select = scatter_preagg.autotune_select_algorithm

        def autotune_select_algorithm(name, *args, **kwargs):
            selected.append(name)
            if len(selected) == fail_on:
                raise NoValidChoicesError
            return select(name, *args, **kwargs)

        self.enterContext(
            unittest.mock.patch.object(
                scatter_preagg,
                "autotune_select_algorithm",
                autotune_select_algorithm,
            )
        )
        return selected

    @parametrize(
        "cfgs,num_inner,reason",
        [
            ([], 32, "invalid_configs"),
            ([_cfg(48, 16, 1, 4)], 32, "invalid_configs"),
            ([_cfg(0, 16, 1, 4)], 32, "invalid_configs"),
            # 1 << 16 programs along the inner dim.
            ([_cfg(32, 1, 1, 4)], 1 << 16, "grid"),
        ],
        name_fn=lambda cfgs, num_inner, reason: (
            "empty" if not cfgs else f"{reason}_{cfgs[0].block_t}x{cfgs[0].block_d}"
        ),
    )
    def test_invalid_configs_decline(self, device, cfgs, num_inner, reason):
        x, idx, v = _inputs(device, 64, 256, num_inner)
        with _with_configs(*cfgs):
            self._check(_SCATTER_FNS["index_add"], x, idx, v, applied=False)
        self.assertEqual(_count(f"skipped_{reason}"), 1)

    def test_grid_limit_guarded(self, device):
        # A larger inner size than the graph was compiled for must not launch
        # more programs along it than the grid allows.
        fn = _SCATTER_FNS["index_add"]
        compiled = torch.compile(fn, dynamic=True, fullgraph=True)
        idx = _hot_indices(256, 100, device)
        with _with_configs(_cfg(32, 1, 1, 4)):
            for num_inner in (64, 1 << 16):
                x = torch.randn(100, num_inner, device=device)
                v = torch.randn(256, num_inner, device=device)
                self.assertEqual(
                    compiled(x.clone(), idx, v), fn(x, idx, v), atol=1e-3, rtol=1e-4
                )
        self.assertEqual(_count("applied"), 1)
        self.assertEqual(_count("skipped_grid"), 1)

    @parametrize("case", ["negative_dim", "amax"])
    def test_dim_and_reduction(self, device, case):
        x, idx, v = _inputs(device, 64, 20_000, 32)
        if case == "negative_dim":
            self._check(lambda x, i, v: x.index_add(-2, i, v), x, idx, v)
        else:
            # Only sums take the template.
            self._check(
                lambda x, i, v: x.scatter_reduce(
                    0, i[:, None].expand_as(v), v, "amax", include_self=False
                ),
                x,
                idx,
                v,
                applied=False,
            )

    def test_no_valid_choices_falls_back(self, device):
        # With no valid template choice nothing has been emitted, so the regular
        # lowering takes the scatter.
        selected = self._no_valid_choices(fail_on=1)
        x, idx, v = _inputs(device, 64, 20_000, 32)
        code = self._check(_SCATTER_FNS["index_add"], x, idx, v, applied=False)
        self.assertEqual(len(selected), 1)
        self.assertEqual(_count("skipped_codegen_failed"), 1)
        self.assertIn("tl.atomic_add(", code)

    @config.patch(scatter_preagg_template_min_saved=-1.0)
    @parametrize("dups", [False, True])
    def test_wide_slices(self, device, dups):
        # Wide slices of blocks with and without duplicates.
        x = torch.zeros(1024, 256, device=device)
        tok = torch.arange(65_536, device=device)
        idx = (tok // 2 if dups else tok) % 1024
        v = torch.randn(65_536, 256, device=device)
        fn = _SCATTER_FNS["index_put"]
        ref = fn(x.double(), idx, v.double())
        with _with_configs(_cfg(64, 64, 4, 4)):
            out, (code,) = run_and_get_code(
                torch.compile(fn, fullgraph=True), x.clone(), idx, v
            )
        self.assertEqual(out.double(), ref, atol=ref.abs().max().item() * 1e-5, rtol=0)
        self.assertEqual(_count("applied"), 1)
        self.assertIn("BLOCK_D : tl.constexpr = 64", code)

    def test_static_inner_shifted(self, device):
        # A static row size no inner block divides shifts its last block back
        # over part of the one before it, whose lanes it masks.
        x, idx, v = _inputs(device, 100, 20_000, 1040, hot=False)
        with _with_configs(_cfg(64, 64, 4, 4)):
            code = self._check(_SCATTER_FNS["index_add"], x, idx, v)
        self.assertIn("INNER_SHIFT : tl.constexpr = True", code)

    def test_plain_rows_keep_tokens(self, device):
        # Widening plain rows over many inner blocks of a custom config never
        # leaves a chunk without tokens.
        x, idx, v = _inputs(device, 1024, 8192, 128, hot=False)
        with _with_configs(_cfg(32, 2, 64, 1)):
            code = self._check(_SCATTER_FNS["index_add"], x, idx, v)
        self.assertIn("ADAPTIVE : tl.constexpr = True", code)
        self.assertIn("PLAIN_T : tl.constexpr = 32", code)

    @parametrize("rows", [512, 1 << 16])
    def test_exact_histogram(self, device, rows):
        # Destinations that fit the histogram get a bin each, rather than
        # hashed bins whose count linear counting would overestimate. The bins
        # scale with the block, which the default config sizes by CU count.
        x, idx, v = _inputs(device, rows, 65_536, 32, hot=False)
        with _with_configs(_cfg(256, 16, 1, 2)):
            code = self._check(_SCATTER_FNS["index_put"], x, idx, v)
        self.assertIn("ADAPTIVE : tl.constexpr = True", code)
        self.assertEqual("HIST_EXACT : tl.constexpr = True" in code, rows == 512)

    def test_gathered_values_config(self, device):
        # A message-passing scatter of gathered rows, on a config whose plain
        # path miscompiles with buffer ops and index bounds assertions into a
        # memory fault when its chunks are a regular loop.
        x = torch.zeros(65_536, 64, device=device)
        h = torch.randn(65_536, 64, device=device)
        src = torch.randint(0, 65_536, (524_288,), device=device)
        dst = torch.randint(0, 65_536, (524_288,), device=device)
        w = torch.rand(524_288, device=device)

        def fn(x, dst, h, src, w):
            return x.index_add(0, dst, h[src] * w[:, None])

        with _with_configs(_cfg(512, 16, 4, 4)):
            self._check(fn, x, dst, h, src, w, atol=1e-3)

    def test_plain_vec_narrower_than_block(self, device):
        # Single columns have 1-wide plain blocks, which vector atomics must not
        # be promised.
        x = torch.zeros(1024, device=device)
        idx = torch.randint(0, 1024, (50_000,), device=device)
        v = torch.randn(50_000, device=device)

        fn = _SCATTER_FNS["index_add"]
        code = self._check(fn, x, idx, v)
        self.assertIn("PLAIN_D : tl.constexpr = 1", code)
        plain_vec = re.search(r"PLAIN_VEC : tl.constexpr = (\d+)", code)
        self.assertIsNotNone(plain_vec)
        self.assertLessEqual(int(plain_vec.group(1)), 1)

    def test_scatter_add_int32_index(self, device):
        # A narrow index loads as int32 and widens, so it still reads as an index.
        x = torch.zeros(8, 4, device=device)
        idx = torch.randint(0, 4, (8192, 4), device=device, dtype=torch.int32)
        src = torch.randn(8192, 4, device=device)

        def fn(x, i, s):
            return x.scatter_add(0, i.long(), s)

        self._check(fn, x, idx, src)

    @parametrize("include_self", [False, True])
    def test_scatter_reduce_sum(self, device, include_self):
        x = torch.randn(16, 8, device=device)
        idx = torch.randint(0, 16, (20_000, 8), device=device)
        src = torch.randn(20_000, 8, device=device)

        def fn(x, i, s):
            return x.scatter_reduce(0, i, s, "sum", include_self=include_self)

        self._check(fn, x, idx, src)

    @parametrize("op", ["index_put", "scatter_add", "scatter_reduce"])
    def test_declined_emits_regular_lowering(self, device, op):
        # A scatter the template declines must still be lowered, to atomics.
        fn = _SCATTER_FNS[op]
        x = torch.randn(4096, 8, device=device)
        idx = torch.randint(0, 4096, (20_000,), device=device)
        v = torch.randn(20_000, 8, device=device)
        ref = fn(x.double(), idx, v.double())
        with unittest.mock.patch.object(
            scatter_preagg,
            "_try_template",
            side_effect=scatter_preagg._Decline("test"),
        ):
            out, codes = run_and_get_code(
                torch.compile(fn, fullgraph=True), x.clone(), idx, v
            )
        self.assertEqual(out.double(), ref, atol=ref.abs().max().item() * 2e-2, rtol=0)
        self.assertIn("tl.atomic_add(", "\n".join(codes))

    def test_too_small_declines(self, device):
        x, idx, v = _inputs(device, 64, 100, 32)
        self._check(_SCATTER_FNS["index_add"], x, idx, v, applied=False)
        self.assertEqual(_count("skipped_too_small"), 1)

    @parametrize("op", ["scatter", "index_put"])
    def test_skip_overwriting_scatter(self, device, op):
        # Only accumulating scatters reach the template.
        x = torch.randn(64, 32, device=device)
        idx = torch.randint(0, 64, (20_000, 32), device=device)
        # Equal values make the duplicate writes' order irrelevant.
        v = torch.ones(20_000, 32, device=device)

        def fn(x, i, v):
            if op == "scatter":
                return x.scatter(0, i, v)
            return torch.index_put(x, (i[:, 0],), v, accumulate=False)

        self._check(fn, x, idx, v, applied=False)

    @config.patch(max_autotune=True)
    def test_autotune_index_inputs(self, device):
        # Autotuning randomizes index inputs only within the size each one
        # indexes.
        x = torch.zeros(4096, 64, device=device)
        v = torch.randn(8192, 64, device=device)
        idx = torch.randint(0, 1000, (8192,), device=device)
        remap = torch.randint(0, 4096, (1000,), device=device)
        generated = []
        index_gen_fns = scatter_preagg._index_gen_fns

        def record(fn, node):
            t = fn(node)
            generated.append(t.clone())
            return t

        def spy(*args):
            fns = index_gen_fns(*args)
            return {i: functools.partial(record, fn) for i, fn in fns.items()}

        with unittest.mock.patch.object(scatter_preagg, "_index_gen_fns", spy):
            self._check(lambda x, i, r, v: x.index_add(0, r[i], v), x, idx, remap, v)
        bounds = {idx.numel(): remap.numel(), remap.numel(): x.shape[0]}
        self.assertEqual({t.numel() for t in generated}, bounds.keys())
        for t in generated:
            self.assertGreaterEqual(t.min().item(), 0)
            self.assertLess(t.max().item(), bounds[t.numel()])
            self.assertGreater(t.unique().numel(), 100)

    @config.patch(max_autotune=True)
    @parametrize("shared", ["key_and_value", "two_values"])
    def test_autotune_shared_index_bounds(self, device, shared):
        # An index addressing two sizes is randomized within the smaller,
        # whether it is the key and gathers values, or gathers two values.
        x = torch.zeros(100, 32, device=device)
        idx = torch.randint(0, 100, (8192,), device=device)
        key = torch.randint(0, 100, (8192,), device=device)
        small = torch.randn(100, 32, device=device)
        table = torch.randn(4096, 32, device=device)
        generated = []
        index_gen_fns = scatter_preagg._index_gen_fns

        def record(fn, node):
            t = fn(node)
            generated.append(t.clone())
            # Benchmark in bounds either way, so a wrong bound fails below
            # rather than aborting the process.
            return t % 100

        def spy(*args):
            fns = index_gen_fns(*args)
            return {i: functools.partial(record, fn) for i, fn in fns.items()}

        def fn(x, i, k, a, b):
            if shared == "key_and_value":
                return x.index_add(0, i, b[i])
            return x.index_add(0, k, a[i] + b[i])

        with unittest.mock.patch.object(scatter_preagg, "_index_gen_fns", spy):
            self._check(fn, x, idx, key, small, table)
        self.assertTrue(generated)
        for t in generated:
            self.assertLess(t.max().item(), 100)

    @config.patch(max_autotune=True)
    def test_autotune_expanded_index(self, device):
        # An expanded index input overlaps itself in memory (cloning it, as
        # _check does, would not).
        x = torch.zeros(512, 64, device=device)
        idx = torch.randint(0, 512, (16384,), device=device)[:, None].expand(-1, 64)
        v = torch.randn(16384, 64, device=device)

        def fn(x, i, v):
            return x.scatter_add(0, i, v)

        self.assertEqual(
            torch.compile(fn, fullgraph=True)(x, idx, v),
            fn(x, idx, v),
            atol=1e-3,
            rtol=1e-4,
        )
        self.assertEqual(_count("applied"), 1)

    @config.patch(max_autotune=True)
    @parametrize(
        "index", ["offset", "float", "value_gather", "key_gather", "unchecked_key"]
    )
    def test_autotune_computed_index(self, device, index):
        # Benchmark inputs (zeros, or random floats) put an index computed from
        # them out of bounds. Such scatters take the default config
        # unbenchmarked, unless the index only addresses unchecked writes,
        # which the template masks.
        checked = index in ("offset", "float")
        x = torch.zeros(100, 32, device=device)
        v = torch.randn(20_000, 32, device=device)
        idx = torch.randint(int(index == "offset"), 100, (20_000,), device=device)
        if index == "float":
            u = torch.randint(0, 100, (20_000,), device=device).float()
        else:
            u = torch.rand(20_000, device=device)
        table = torch.randn(1000, 32, device=device)
        remap = torch.randint(0, 100, (1000,), device=device)

        def fn(x, idx, u, v, table, remap):
            if index == "offset":
                i = idx - 1
            elif index == "float":
                i = u.long()
            elif index == "key_gather":
                i = remap[(u * 1000).long()]
            elif index == "unchecked_key":
                i = (u * 100).long()
            else:
                i = idx
                v = table[(u * 1000).long()]
            return x.scatter_add(0, i[:, None].expand(-1, 32), v)

        # Benchmarking would hit the bounds assert or read out of bounds, and
        # abort the process, so only record whether max_autotune was requested.
        requested = []
        get_configs = InductorChoices.get_scatter_preagg_configs

        def configs(self, *args, max_autotune, **kwargs):
            requested.append(max_autotune)
            safe = max_autotune and index == "unchecked_key"
            return get_configs(self, *args, max_autotune=safe, **kwargs)

        with (
            unittest.mock.patch.object(
                InductorChoices, "get_scatter_preagg_configs", configs
            ),
            config.patch(assert_indirect_indexing=checked),
        ):
            self._check(fn, x, idx, u, v, table, remap)
        self.assertEqual(requested, [index == "unchecked_key"])

    @parametrize("max_autotune", [False, True])
    def test_dynamic_tokens_no_recompile(self, device, max_autotune):
        # Neither the token count in a value stride nor the guards of
        # unselected autotuning configs may specialize the graph.
        def fn(x, i, v_t):
            return x.index_add(0, i, v_t.t())

        compiled = torch.compile(fn, fullgraph=True, dynamic=True)
        with config.patch(
            max_autotune=max_autotune, scatter_preagg_template_min_numel=0
        ):
            # Down to fewer tokens than a block.
            for n in (100_000, 8208, 8193, 300, 100):
                x = torch.zeros(1024, 64, device=device)
                idx = torch.randint(0, 1024, (n,), device=device)
                v_t = torch.randn(64, n, device=device)
                expect = fn(x.clone(), idx, v_t)
                self.assertEqual(compiled(x, idx, v_t), expect, atol=1e-3, rtol=1e-3)
        self.assertEqual(counters["stats"]["unique_graphs"], 1)
        self.assertEqual(_count("applied"), 1)

    @parametrize("wrapper", ["cpp", "aoti"])
    def test_wrappers(self, device, wrapper):
        x, idx, v = _inputs(device, 24, 20_000, 32)
        model = _IndexPut()
        if wrapper == "cpp":
            with config.patch(cpp_wrapper=True):
                self._check(model, x, idx, v)
        else:
            exported = torch.export.export(model, (x, idx, v))
            path = torch._inductor.aoti_compile_and_package(exported)
            out = torch._inductor.aoti_load_package(path)(x, idx, v)
            self.assertEqual(out, model(x, idx, v), atol=1e-3, rtol=1e-4)
        self.assertEqual(_count("applied"), 1)

    def test_aoti_dynamic_rows(self, device):
        # AOTI never checks guards, so a model exported at 1000 rows must not
        # pick int32 sort keys from that hint: they overflow past 2**23 rows.
        x, idx, v = _inputs(device, 1000, 50_000, 64, hot=False)
        rows, tokens = (
            torch.export.Dim(name, max=1 << 24) for name in ("rows", "tokens")
        )
        # Wider rows could exceed the grid along the inner dim.
        inner = torch.export.Dim("inner", max=1 << 16)
        dynamic_shapes = ({0: rows, 1: inner}, {0: tokens}, {0: tokens, 1: inner})
        # 256-token blocks put the int32 limit below the rows tested; the
        # default config's block depends on the CU count.
        with _with_configs(_cfg(256, 16, 1, 2)):
            path = torch._inductor.aoti_compile_and_package(
                torch.export.export(
                    _IndexPut(), (x, idx, v), dynamic_shapes=dynamic_shapes
                )
            )
        self.assertEqual(_count("applied"), 1)
        n = 9_000_000
        x = torch.zeros(n, 2, device=device)
        idx = n - 1 - torch.randint(0, 8, (50_000,), device=device)
        v = torch.randn(50_000, 2, device=device)
        out = torch._inductor.aoti_load_package(path)(x, idx, v)
        self.assertEqual(out, _IndexPut()(x, idx, v), atol=1e-3, rtol=1e-4)

    @dtypes(torch.float64, torch.int32)
    def test_dtypes(self, device, dtype):
        x = torch.zeros(20, 16, device=device, dtype=dtype)
        idx = _hot_indices(20_000, 20, device)
        if dtype.is_floating_point:
            v = torch.randn(20_000, 16, device=device).to(dtype)
        else:
            v = torch.randint(-5, 5, (20_000, 16), device=device, dtype=dtype)
        self._check(_SCATTER_FNS["index_put"], x, idx, v, atol=1e-6, rtol=1e-6)

    @config.patch(scatter_preagg_template_min_numel=0)
    @parametrize(
        "n,d",
        [(1000, 32), (4096, 32), (4097, 32), (50001, 32)]
        + [(30_000, d) for d in (1, 48, 37, 300)],
        name_fn=lambda n, d: f"{n}x{d}",
    )
    def test_sizes(self, device, n, d):
        # Token tails, and inner sizes no tile divides.
        x, idx, v = _inputs(device, 12, n, d)
        self._check(_SCATTER_FNS["index_put"], x, idx, v)

    @config.patch(max_autotune=True)
    def test_max_autotune(self, device):
        # Several configs are benchmarked on example inputs; the in-place
        # output must only be accumulated into once, by the chosen kernel.
        x, idx, v = _inputs(device, 24, 50_000, 64)

        def fn(x, i, v):
            return x.index_put_((i,), v, accumulate=True)

        self._check(fn, x, idx, v, atol=2e-3, rtol=1e-4)

    @parametrize(
        "min_saved,hot_fraction",
        [(-1.0, 0.5), (2.0, 0.0)],
        name_fn=lambda min_saved, hot_fraction: (
            "always_sorted" if min_saved < 0 else "hot_only"
        ),
    )
    def test_adaptive_forced_path(self, device, min_saved, hot_fraction):
        # -1 always sorts; 2 sorts only blocks with a hot destination, of which
        # uniform keys have none. This covers both paths of each chunk.
        fn = _SCATTER_FNS["index_put"]
        x = torch.zeros(4096, 64, device=device)
        idx = _hot_indices(50_000, 4096, device, hot_fraction=hot_fraction)
        v = torch.randn(50_000, 64, device=device)
        with config.patch(scatter_preagg_template_min_saved=min_saved):
            code = self._check(fn, x, idx, v, atol=1e-2, rtol=1e-3)
        self.assertIn("ADAPTIVE : tl.constexpr = True", code)
        self.assertIn(f"SORT_SAVED : tl.constexpr = {min_saved}", code)

    @parametrize("d", [1, 32])
    def test_adaptive_runs(self, device, d):
        # Runs of a few recurring keys, which the sort must not merge across
        # the runs between them, and a ragged last block whose shared tokens
        # must count once.
        idx = torch.randint(0, 4, (8192,), device=device).repeat_interleave(8)
        idx = idx[:-37]
        shape = (4096, d) if d > 1 else (4096,)
        x = torch.zeros(shape, device=device)
        v = torch.randn(idx.numel(), *shape[1:], device=device)

        fn = _SCATTER_FNS["index_put"]
        code = self._check(fn, x, idx, v, atol=1e-2, rtol=1e-3)
        # Single columns sort at half the saving.
        min_saved = config.scatter_preagg_template_min_saved / (2 if d == 1 else 1)
        self.assertIn(f"SORT_SAVED : tl.constexpr = {min_saved}", code)

    def test_dynamic_shapes(self, device):
        fn = _SCATTER_FNS["index_put"]
        compiled = torch.compile(fn, fullgraph=True)
        # Symbolic token and key counts; covers fewer tokens than a block and
        # an inner size no tile divides.
        for n, rows in [(100, 3), (20_000, 16), (30_001, 24)]:
            x, idx, v = _inputs(device, rows, n, 72, hot=False)
            expect = fn(x.clone(), idx, v)
            for t in (x, idx, v):
                torch._dynamo.mark_dynamic(t, 0)
            self.assertEqual(compiled(x, idx, v), expect, atol=1e-3, rtol=1e-3)
        self.assertEqual(_count("applied"), 1)
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    @parametrize("dim", ["inner", "batch"])
    def test_dynamic_inner_shifted(self, device, dim):
        # Aligned row sizes no tile divides shift their last inner block back
        # rather than recompiling per tile, including a batch dimension the
        # destination does not index, which is part of the inner size.
        def fn(x, i, v):
            return x.index_add(1 if dim == "batch" else 0, i, v)

        compiled = torch.compile(fn, fullgraph=True, dynamic=True)
        for size in (12, 8, 6, 10) if dim == "batch" else (2048, 1040, 1536, 1296):
            if dim == "batch":
                x = torch.zeros(size, 100, 64, device=device)
                v = torch.randn(size, 20_000, 64, device=device)
            else:
                x = torch.zeros(100, size, device=device)
                v = torch.randn(20_000, size, device=device)
            idx = _hot_indices(20_000, 100, device)
            expect = fn(x.clone(), idx, v)
            if size in (12, 2048):
                out, (code,) = run_and_get_code(compiled, x, idx, v)
                self.assertIn("INNER_SHIFT : tl.constexpr = True", code)
                if torch.version.hip is not None:
                    self.assertIn("tt.pointer_range", code)
            else:
                out = compiled(x, idx, v)
            self.assertEqual(out, expect, atol=1e-3, rtol=1e-3)
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_materialized_keys_read_output(self, device):
        x = torch.randint(0, 16, (16, 32), device=device).float()
        v = torch.randn(16 * 64, 32, device=device)

        def fn(x, v):
            i = x[:, 0].long().clamp(0, 15).repeat(64)
            return x.index_put_((i,), v, accumulate=True)

        self._check(fn, x, v)
        self.assertEqual(_count("materialized_keys"), 1)

    @parametrize("padded", ["keys", "values"])
    def test_materialized_unsupported(self, device, padded):
        x, idx, v = _inputs(device, 16, 20_000, 32)
        if padded == "keys":
            v = torch.randn(20_016, 32, device=device)
        else:
            x = torch.zeros(16, 40, device=device)

        def fn(x, i, v):
            if padded == "keys":
                i = torch.nn.functional.pad(i, (8, 8))
            else:
                v = torch.nn.functional.pad(v, (4, 4))
            return torch.index_put(x, (i,), v, accumulate=True)

        self._check(fn, x, idx, v)
        self.assertEqual(_count(f"materialized_{padded}"), 1)

    def test_output_view(self, device):
        def fn(i, v):
            base = v.new_zeros(64, 16)
            base[32:].t().index_add_(0, i, v)
            return base

        idx = _hot_indices(20_000, 16, device)
        v = torch.randn(20_000, 32, device=device)
        self._check(fn, idx, v, rtol=1e-3)

    def test_output_view_copy_on_unviewable_output(self, device):
        # An output that cannot be scattered through in place is scattered into
        # a copy, which is then copied back.
        output_storage = scatter_preagg._output_storage
        calls = []

        def first_call_fails(out, **kwargs):
            calls.append(out)
            return None if len(calls) == 1 else output_storage(out, **kwargs)

        x, idx, v = _inputs(device, 16, 20_000, 32)
        with unittest.mock.patch.object(
            scatter_preagg, "_output_storage", first_call_fails
        ):
            self._check(lambda x, i, v: x.index_add_(0, i, v), x, idx, v, rtol=1e-3)
        self.assertEqual(_count("output_copy"), 1)

    def test_output_copies(self, device):
        # Many writes per element spread over copies of the output; rows no
        # token writes keep -0.0.
        n = 1 << 18
        x = torch.full((64, 32), -0.0, device=device)
        idx = _hot_indices(n, 32, device)
        v = torch.randn(n, 32, device=device)

        fn = _SCATTER_FNS["index_put"]
        code = self._check(fn, x, idx, v, atol=0.1, rtol=1e-3)
        self.assertGreater(_copies(code), 1)
        self.assertEqual(_count("copies"), 1)
        out = torch.compile(fn, fullgraph=True)(x, idx, v)
        self.assertTrue(out[32:].signbit().all())

    @parametrize(
        "rows,tokens",
        [(1 << 16, 1 << 18), (64, 50_000)],
        name_fn=lambda rows, tokens: "few_writes" if rows > 1024 else "few_tokens",
    )
    def test_no_output_copies(self, device, rows, tokens):
        # Few writes per element, or too few tokens to serialize a hot
        # destination's atomics, do not pay for the copies.
        x, idx, v = _inputs(device, rows, tokens, 32)

        fn = _SCATTER_FNS["index_put"]
        self._check(fn, x, idx, v, atol=0.1, rtol=1e-3)
        self.assertEqual(_count("copies"), 0)

    def test_output_copies_dynamic_rows(self, device):
        # Symbolic sizes keep the output from being sized for copies.
        fn = _SCATTER_FNS["index_put"]
        compiled = torch.compile(fn, fullgraph=True, dynamic=True)
        n = 1 << 18
        values = torch.randn(n, 32, device=device)
        for rows in (64, 48):
            x = torch.zeros(rows, 32, device=device)
            idx = _hot_indices(n, rows, device)
            self.assertEqual(
                compiled(x, idx, values), fn(x, idx, values), atol=0.1, rtol=1e-3
            )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)
        self.assertGreater(_count("applied"), 0)
        self.assertEqual(_count("copies"), 0)

    def test_output_copies_single_column(self, device):
        # A single column's cheaper blocks pay for copies at fewer tokens.
        x = torch.zeros(64, device=device)
        idx = _hot_indices(1 << 14, 64, device)
        values = torch.randn(1 << 14, device=device)
        self._check(_SCATTER_FNS["index_add"], x, idx, values, rtol=1e-3)
        self.assertEqual(_count("copies"), 1)

    def test_output_copies_scale_with_writes(self, device):
        # More writes per element take more copies.
        fn = _SCATTER_FNS["index_put"]
        values = torch.randn(1 << 20, 32, device=device)
        copies = []
        for rows in (8192, 64):
            counters.clear()
            x = torch.zeros(rows, 32, device=device)
            idx = _hot_indices(1 << 20, rows, device)
            code = self._check(fn, x, idx, values, atol=0.1, rtol=1e-3)
            copies.append(_copies(code))
        self.assertGreater(copies[0], 1)
        self.assertGreater(copies[1], copies[0])

    @config.patch(
        comprehensive_padding=True,
        padding_alignment_bytes=128,
        padding_stride_threshold=1024,
    )
    def test_output_copies_padded_stride(self, device):
        # The copies of a 1700-element output are padded to a stride of 1728,
        # which the template must address them by. Small integer values make
        # every summation order exact.
        n = 1 << 18
        x = torch.randint(-2, 3, (17, 100), device=device).float()
        idx = torch.randint(0, 17, (n,), device=device)
        v = torch.randint(-1, 2, (n, 100), device=device).float()

        def fn(x, i, v):
            return x.t().index_add(1, i, v.t()).t()

        code = self._check(fn, x, idx, v, atol=0, rtol=0)
        self.assertIn("COPY_NUMEL : tl.constexpr = 1728", code)
        self.assertEqual(_count("copies"), 1)

    @parametrize("transposed", [False, True])
    def test_replan_when_output_layout_changes(self, device, transposed):
        # The output is planned against its layout so far and frozen only after
        # the plan's declines pass. A computed output that decide_layout() gives
        # other strides than that is planned again.
        x = torch.randint(-2, 3, (17, 100), device=device).float()
        idx = torch.randint(0, 17, (30_000,), device=device)
        v = torch.randint(-1, 2, (30_000, 100), device=device).float()

        def fn(x, i, v):
            if transposed:
                return x.t().index_add(1, i, v.t()).t()
            return x.index_add(0, i, v)

        with unittest.mock.patch.object(
            scatter_preagg, "_plan", wraps=scatter_preagg._plan
        ) as plan:
            self._check(fn, x, idx, v, atol=0, rtol=0)
        self.assertEqual(plan.call_count, 2 if transposed else 1)
        if transposed:
            first, replanned = (call.args[0] for call in plan.call_args_list)
            self.assertNotEqual(first.stride, replanned.stride)
            self.assertEqual(first.size, replanned.size)

    def test_index_width_covers_tokens(self, device):
        # Broadcast indices into a small output can iterate past int32 tokens.
        n, rows = 50_000, 64
        x = torch.zeros(rows, rows, device=device)
        i0 = torch.randint(0, rows, (n, 1), device=device)
        i1 = torch.randint(0, rows, (1, n), device=device)
        v = torch.ones((), device=device)

        def fn(x, i0, i1, v):
            return torch.index_put(x, (i0, i1), v, accumulate=True)

        out, (code,) = run_and_get_code(torch.compile(fn), x, i0, i1, v)
        expect = torch.outer(
            torch.bincount(i0.view(-1), minlength=rows).double(),
            torch.bincount(i1.view(-1), minlength=rows).double(),
        )
        self.assertEqual(out.double(), expect, atol=0, rtol=1e-6)
        self.assertIn("INDEX_DTYPE : tl.constexpr = tl.int64", code)
        self.assertEqual(_count("applied"), 1)

    @parametrize("expanded", [False, True])
    def test_broadcast_values_dynamic_index(self, device, expanded):
        # Values with the index's dynamic leading size, and values expanded to
        # it, compile once for every size.
        def fn(out, i, v):
            return out.index_put([i], v, accumulate=True)

        def fn_expanded(out, i, seed):
            v = seed.expand(i.shape[0], i.shape[1], -1)
            return out.index_put([i], v, accumulate=True)

        f = fn_expanded if expanded else fn
        out = torch.zeros(512, 4, device=device)
        seed = torch.randn(1, 1, 4, device=device)
        compiled = torch.compile(f, fullgraph=True)
        for n in (16, 24):
            idx = torch.randint(0, 4, (n, 512), device=device)
            torch._dynamo.mark_dynamic(idx, 0)
            if expanded:
                v = seed
            else:
                v = torch.randn(n, 512, 4, device=device)
                torch._dynamo.mark_dynamic(v, 0)
            self.assertEqual(
                compiled(out.clone(), idx, v),
                f(out.clone(), idx, v),
                atol=1e-2,
                rtol=1e-4,
            )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)
        self.assertEqual(_count("applied"), 1)

    def test_target_from_device(self, device):
        device = torch.device(device)
        props = get_interface_for_device(device).get_device_properties(device)
        target = V.choices.get_scatter_preagg_target(device)
        device_props = DeviceProperties.create(device)
        self.assertEqual(target.warp_size, device_props.warp_size_or_default)
        self.assertEqual(target.shared_mem_bytes, _shared_memory_per_block(props))
        self.assertEqual(target.num_sms, device_props.multi_processor_count)
        rocm = torch.version.hip is not None
        self.assertEqual(target.atomic_vec, 2 if rocm else 0)
        self.assertEqual(target.plain_atomic_bytes, 4 if rocm else 0)

    @config.patch(scatter_preagg_template=False)
    def test_disabled(self, device):
        x, idx, v = _inputs(device, 24, 20_000, 32)

        fn = _SCATTER_FNS["index_put"]
        self._check(fn, x, idx, v, applied=False)

    def test_epilogue_fusion_disabled(self, device):
        # The template's own output is a placeholder; fusing a consumer onto it
        # would never generate the consumer's code. The placeholder holds
        # (tokens + the largest block) * inner elements; a pointwise consumer of
        # the scattered output with exactly that many must still see the
        # scatter's result.
        selected = []
        select = scatter_preagg.autotune_select_algorithm

        def spy(*args, **kwargs):
            result = select(*args, **kwargs)
            selected.append(result[0].data.data)
            return result

        block_t, rows, d = 256, 4096, 16
        x, idx, v = _inputs(device, rows, rows - block_t, d)
        with (
            _with_configs(_cfg(block_t, 16, 1, 2)),
            unittest.mock.patch.object(
                scatter_preagg, "autotune_select_algorithm", spy
            ),
        ):
            self._check(
                lambda x, i, v: x.index_add(0, i, v).relu(), x, idx, v, atol=1e-3
            )
        (template_buf,) = selected
        self.assertIs(template_buf.allow_epilogue_fusion, False)


class TestScatterPreaggConfigs(TestCase):
    """Config heuristics for given device targets, gating and selection, without
    a device."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        _isolate_heuristics(self)

    def _configs(self, target, *args, rocm=True, **kwargs):
        cls = ROCmConfigHeuristic if rocm else CUDAConfigHeuristic
        return cls().get_scatter_preagg_configs(*args, target=target, **kwargs)

    def _assert_config_invariants(self, target, cfg, num_inner):
        self.assertEqual(cfg.block_t & (cfg.block_t - 1), 0)
        self.assertEqual(cfg.block_d & (cfg.block_d - 1), 0)
        self.assertGreaterEqual(cfg.block_t, 32)
        self.assertLessEqual(cfg.block_t, 1024)
        self.assertLessEqual(cfg.block_d, 1 << (num_inner - 1).bit_length())
        # Configs keep the lanes per program across warp sizes: 128 or 256
        # threads.
        self.assertIn(cfg.num_warps * target.warp_size, (128, 256))
        if num_inner % cfg.block_d:
            # Ragged sort/scan tiles use about 16 bytes of LDS per element.
            self.assertLessEqual(
                cfg.block_t * cfg.block_d * 16, target.shared_mem_bytes
            )

    @parametrize("rocm", [False, True])
    def test_configs(self, rocm):
        target = ScatterPreaggTarget(64, 64 << 10, 80)
        default = self._configs(target, 50_000, 32, torch.float32, rocm=rocm)
        self.assertEqual(len(default), 1)
        cases = [
            (32, torch.float32, True),
            (128, torch.float64, True),
            (512, torch.float32, True),
            (16, torch.int32, True),
            (256, torch.float32, False),
        ]
        for num_inner, dtype, contiguous in cases:
            (cfg,) = self._configs(
                target,
                50_000,
                num_inner,
                dtype,
                inner_contiguous=contiguous,
                rocm=rocm,
            )
            self._assert_config_invariants(target, cfg, num_inner)
        tuned = self._configs(
            target, 1 << 20, 32, torch.float32, max_autotune=True, rocm=rocm
        )
        self.assertGreater(len(tuned), 1)
        self.assertEqual(
            tuned[0], self._configs(target, 1 << 20, 32, torch.float32, rocm=rocm)[0]
        )
        for cfg in tuned:
            self._assert_config_invariants(target, cfg, 32)

    def test_rocm_occupancy_configs(self):
        target = ScatterPreaggTarget(64, 64 << 10, 80)
        # Narrow fp32 rows take more threads and a register cap; wide slices
        # take as many threads.
        (narrow,) = self._configs(target, 1 << 20, 4, torch.float32)
        self.assertGreater(narrow.waves_per_eu, 0)
        (wide,) = self._configs(target, 1 << 20, 1024, torch.float32)
        self.assertEqual(wide.num_warps, narrow.num_warps)
        # Neither applies to other dtypes or strided rows.
        for args, kwargs in [
            ((1 << 20, 4, torch.float64), {}),
            ((1 << 20, 4, torch.float32), {"inner_contiguous": False}),
        ]:
            (cfg,) = self._configs(target, *args, **kwargs)
            self.assertLess(cfg.num_warps, narrow.num_warps)
            self.assertEqual(cfg.waves_per_eu, 0)

    def test_ragged_tile_scales_with_shared_memory(self):
        # Ragged tiles take about 16 bytes of shared memory per element, so the
        # tile shrinks to fit a smaller limit and does not grow past the default
        # on a larger one.
        tiles = {}
        for shared_mem_kb in (16, 32, 64, 160):
            target = ScatterPreaggTarget(64, shared_mem_kb << 10, 80)
            (cfg,) = self._configs(target, 1 << 20, 37, torch.float32)
            tiles[shared_mem_kb] = cfg.block_t * cfg.block_d
            self.assertLessEqual(tiles[shared_mem_kb] * 16, shared_mem_kb << 10)
        self.assertLess(tiles[16], tiles[32])
        self.assertLess(tiles[32], tiles[64])
        self.assertEqual(tiles[64], tiles[160])

    @parametrize(
        "warp_size,shared_mem_kb,num_sms",
        [(64, 64, 80), (64, 160, 256), (32, 320, 128), (32, 64, 96)],
        name_fn=lambda *a: "_".join(map(str, a)),
    )
    def test_target_configs(self, warp_size, shared_mem_kb, num_sms):
        # Configs keep the lanes per program across warp sizes, scale the ragged
        # tile with shared memory and the small-grid split with the SM count.
        target = ScatterPreaggTarget(warp_size, shared_mem_kb << 10, num_sms)
        (cfg,) = self._configs(target, 50_000, 32, torch.float32)
        self._assert_config_invariants(target, cfg, 32)
        tuned = self._configs(target, 1 << 20, 37, torch.float32, max_autotune=True)
        for candidate in tuned:
            self._assert_config_invariants(target, candidate, 37)
        # Small scatters keep at least two programs per SM.
        (cfg,) = self._configs(target, 256 * num_sms, 16, torch.float32)
        programs = math.ceil(256 * num_sms / cfg.block_t) * math.ceil(16 / cfg.block_d)
        self.assertGreaterEqual(programs, 2 * num_sms)

    def test_copy_tuning_on_target(self):
        # Output copy choices belong to the target, so a backend overrides them
        # there. Each bound limits the copies when it is the tightest.
        storage = 64 * 32
        layout = types.SimpleNamespace(storage_size=lambda: storage)
        tokens, inner = 1 << 20, 32
        writes = tokens * inner // storage

        def copies(num_tokens=tokens, num_inner=inner, **kwargs):
            kwargs = {"writes_per_copy": 1, "min_copy_tokens": 0} | kwargs
            kwargs.setdefault("min_copy_tokens_single_column", 0)
            target = ScatterPreaggTarget(64, 64 << 10, 80, **kwargs)
            return scatter_preagg._num_copies(
                layout, torch.float32, num_tokens, num_inner, target
            )

        # With the other bounds loose, copies follow max_copies, rounded down to
        # a power of two.
        for max_copies, expect in [(1, 1), (2, 2), (3, 2), (4, 4), (8, 8), (16, 16)]:
            self.assertEqual(copies(max_copies=max_copies), expect)
        # Each copy takes at least writes_per_copy writes per element.
        for divisor, expect in [(1, 1), (2, 2), (3, 2), (4, 4)]:
            self.assertEqual(
                copies(max_copies=16, writes_per_copy=writes // divisor), expect
            )
        # All the copies together stay within max_copy_bytes.
        copy_bytes = storage * torch.float32.itemsize
        for num_copies, expect in [(1, 1), (2, 2), (3, 2), (4, 4)]:
            self.assertEqual(
                copies(max_copies=16, max_copy_bytes=num_copies * copy_bytes), expect
            )
        # Too few tokens take no copies, and single columns have their own
        # minimum.
        floor, never = 1 << 12, 1 << 40
        for num_tokens, num_inner, kwargs, expect in [
            (floor - 1, inner, {"min_copy_tokens": floor}, False),
            (floor, inner, {"min_copy_tokens": floor}, True),
            (floor, inner, {"min_copy_tokens_single_column": floor}, True),
            (floor - 1, 1, {"min_copy_tokens_single_column": floor}, False),
            (floor, 1, {"min_copy_tokens_single_column": floor}, True),
            (floor, 1, {"min_copy_tokens": floor}, True),
            (floor, 1, {"min_copy_tokens": never}, True),
            (floor, 1, {"min_copy_tokens_single_column": never}, False),
            (floor, inner, {"min_copy_tokens": never}, False),
        ]:
            self.assertEqual(
                copies(num_tokens, num_inner, max_copies=8, **kwargs) > 1,
                expect,
                msg=f"{num_tokens=} {num_inner=} {kwargs=}",
            )

    def test_configs_use_choices_target(self):
        # A choices subclass that overrides the target sizes the configs by it,
        # not by the heuristics' own.
        custom = ScatterPreaggTarget(32, 64 << 10, 80)

        class Choices(InductorChoices):
            def get_scatter_preagg_target(self, device):
                return custom

        choices = Choices()
        heuristics = ROCmConfigHeuristic()
        with (
            unittest.mock.patch.object(
                choices, "get_config_heuristics", return_value=heuristics
            ),
            unittest.mock.patch.object(heuristics, "get_scatter_preagg_target") as base,
        ):
            cfgs = choices.get_scatter_preagg_configs(
                1 << 20,
                32,
                torch.float32,
                device=torch.device("cuda", 0),
                max_autotune=True,
            )
        base.assert_not_called()
        self.assertGreater(len(cfgs), 1)
        for cfg in cfgs:
            self.assertIn(cfg.num_warps * custom.warp_size, (128, 256))

    def test_shared_memory_per_block(self):
        # The opt-in limit where there is one; XPU reports local memory.
        props = types.SimpleNamespace(
            shared_memory_per_block_optin=160 << 10, shared_memory_per_block=64 << 10
        )
        self.assertEqual(_shared_memory_per_block(props), 160 << 10)
        del props.shared_memory_per_block_optin
        self.assertEqual(_shared_memory_per_block(props), 64 << 10)
        xpu = types.SimpleNamespace(local_mem_size=128 << 10)
        self.assertEqual(_shared_memory_per_block(xpu), 128 << 10)
        self.assertIsNone(_shared_memory_per_block(types.SimpleNamespace()))

    def test_select_no_valid_choices_declines(self):
        def no_choices(*args, **kwargs):
            raise NoValidChoicesError("no choices")

        with unittest.mock.patch.object(
            scatter_preagg, "autotune_select_algorithm", no_choices
        ):
            with self.assertRaisesRegex(scatter_preagg._Decline, "codegen_failed"):
                scatter_preagg._select("scatter", [], [], None)

    def test_target_without_warp_size_declines(self):
        # The template declines a device without a warp size rather than
        # failing compilation.
        props = DeviceProperties(
            type="cuda", index=0, multi_processor_count=80, cc=80, warp_size=None
        )
        iface = unittest.mock.Mock()
        iface.get_device_properties.return_value = types.SimpleNamespace(
            shared_memory_per_block=48 << 10
        )
        with (
            unittest.mock.patch.object(DeviceProperties, "create", return_value=props),
            unittest.mock.patch(
                "torch._inductor.heuristics.template.triton.get_interface_for_device",
                return_value=iface,
            ),
            self.assertRaisesRegex(NotImplementedError, "no warp size"),
        ):
            CUDAConfigHeuristic().get_scatter_preagg_target(torch.device("cuda", 0))

    @config.patch(scatter_preagg_template=True)
    def test_opt_in_on_gpu_off_on_cpu(self):
        # Enabling it offers the template on ROCm, CUDA and XPU, and never on
        # CPU.
        enabled = V.choices.should_use_scatter_preagg_template
        for heuristic, device in (
            (ROCmConfigHeuristic(), torch.device("cuda", 0)),
            (CUDAConfigHeuristic(), torch.device("cuda", 0)),
            (XPUConfigHeuristic(), torch.device("xpu", 0)),
        ):
            with unittest.mock.patch.object(
                V.choices, "get_config_heuristics", return_value=heuristic
            ):
                self.assertTrue(enabled(device))
                self.assertFalse(enabled(torch.device("cpu")))
                self.assertFalse(enabled(None))
                with config.patch(scatter_preagg_template=False):
                    self.assertFalse(enabled(device))
        # Nor for a backend without Triton templates.
        with (
            unittest.mock.patch.object(
                V.choices, "get_config_heuristics", return_value=ROCmConfigHeuristic()
            ),
            config.patch(cuda_backend="halide"),
        ):
            self.assertFalse(enabled(torch.device("cuda", 0)))


instantiate_device_type_tests(
    TestScatterPreagg, globals(), except_for="cpu", allow_xpu=True
)
instantiate_parametrized_tests(TestScatterPreaggConfigs)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
