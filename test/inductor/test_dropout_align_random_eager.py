# Owner(s): ["module: inductor"]

import itertools
import struct
import time
import unittest

import torch
from torch._inductor import config
from torch._inductor.test_case import run_tests, TestCase as InductorTestCase
from torch._inductor.utils import run_and_get_code, run_fw_bw_and_get_code
from torch.testing import FileCheck
from torch.testing._internal.common_utils import skipIfXpu
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU_AND_TRITON,
    requires_gpu,
)
from torch.testing._internal.triton_utils import requires_cuda_and_triton
from torch.utils.checkpoint import checkpoint


# ───────────────────────────────────────────────────────────────
# Global config
# ───────────────────────────────────────────────────────────────
BASE_SEED = 1234
DROPOUT_P = 0.5
FFN_DIM = 3072
HIDDEN_DIM = 1024
BATCH = 3
SEQ_LEN = 512


# ───────────────────────────────────────────────────────────────
# Model under test
# ───────────────────────────────────────────────────────────────
class LinearBlock(torch.nn.Module):
    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float = DROPOUT_P):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, ffn_dim),
            torch.nn.Dropout(dropout),
            torch.nn.ReLU(inplace=False),
            torch.nn.Linear(ffn_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


class MultiDropoutBlock(torch.nn.Module):
    """Block with multiple Dropout ops to stress RNG alignment."""

    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float = DROPOUT_P):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, ffn_dim),
            torch.nn.Dropout(dropout),
            torch.nn.ReLU(inplace=False),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(ffn_dim, hidden_dim),
            torch.nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


def build_models(dropout: float, *, mode=None, dynamic: bool = False):
    eager = LinearBlock(HIDDEN_DIM, FFN_DIM, dropout)
    compiled = LinearBlock(HIDDEN_DIM, FFN_DIM, dropout)
    compiled.load_state_dict(eager.state_dict())
    compiled = torch.compile(compiled, mode=mode, dynamic=dynamic)
    return eager, compiled


# ───────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────
def _set_seed(base: int = BASE_SEED):
    torch.manual_seed(base)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(base)


def _sync(x: torch.Tensor):
    torch.accelerator.synchronize()


def _timed_run(model, x, backward: bool = False):
    _sync(x)
    t0 = time.perf_counter()
    y = model(x)
    if backward:
        (y.square().mean()).backward()
    _sync(x)
    return (time.perf_counter() - t0) * 1e3, y


def _cuda_rng_u64_seed_off():
    """Return (seed, offset) extracted from torch.cuda.get_rng_state()."""
    st = (
        torch.xpu.get_rng_state()
        if torch.xpu.is_available()
        else torch.cuda.get_rng_state()
    )
    seed = struct.unpack("<Q", st[0:8].cpu().numpy().tobytes())[0]
    off = struct.unpack("<Q", st[8:24].cpu().numpy().tobytes())[0]
    return seed, off


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def dropout_parity(shape, p=0.3, dtype=torch.float32, seed=1234):
    """Returns (masks_equal, eager_out, compiled_out)."""
    DEVICE = torch.device(GPU_TYPE)
    torch._dynamo.reset()
    x = torch.ones(shape, device=DEVICE, dtype=dtype)
    drop_e = torch.nn.Dropout(p).to(DEVICE).train()
    drop_c = torch.compile(torch.nn.Dropout(p).to(DEVICE).train())

    set_seed(seed)
    out_e = drop_e(x)
    set_seed(seed)
    out_c = drop_c(x)

    masks_eq = torch.equal(out_e != 0, out_c != 0)
    return masks_eq, out_e, out_c


# ───────────────────────────────────────────────────────────────
# Test class (Inductor idioms)
# ───────────────────────────────────────────────────────────────
@unittest.skipIf(
    not HAS_GPU_AND_TRITON,
    "Inductor dropout alignment tests require a GPU with Triton",
)
@config.patch(align_random_eager=True)
class TestDropoutAlignRandomEager(InductorTestCase):
    def assertSmallMismatchFraction(self, a, b, atol=1e-5, max_fraction=1e-3):
        """Assert that only a small fraction of elements differ significantly.

        The Philox uint32→float32 conversion can produce values on opposite
        sides of the dropout threshold for ~1 in 10⁶ elements (architecture-
        and seed-dependent).  One wrong mask bit is then amplified by the
        downstream linear layer, so we check the *fraction* of large
        mismatches rather than requiring every element to be close.
        """
        diff = (a - b).abs()
        bad = (diff > atol).sum().item()
        total = diff.numel()
        fraction = bad / total
        self.assertLessEqual(
            fraction,
            max_fraction,
            f"Mismatch fraction {fraction:.6f} ({bad}/{total}) exceeds {max_fraction}",
        )

    @requires_gpu()
    @skipIfXpu(msg="intel/torch-xpu-ops/issue/4851")
    def test_linear_block_compile_parity_forward(self):
        device = torch.device(GPU_TYPE)

        for training in (False, True):
            eager, compiled = build_models(DROPOUT_P)
            eager.to(device)
            compiled.to(device)

            if training:
                eager.train()
                compiled.train()
            else:
                eager.eval()
                compiled.eval()

            x = torch.randn(BATCH, SEQ_LEN, HIDDEN_DIM, device=device)

            # same seed before both runs (align dropout masks)
            _set_seed(BASE_SEED)
            with torch.no_grad():
                y_eager = eager(x)

            _set_seed(BASE_SEED)
            with torch.no_grad():
                y_comp = compiled(x)

            self.assertSmallMismatchFraction(y_eager, y_comp)

    @requires_gpu()
    @skipIfXpu(msg="intel/torch-xpu-ops/issue/4851")
    def test_linear_block_compile_parity_backward(self):
        device = torch.device(GPU_TYPE)

        eager, compiled = build_models(DROPOUT_P)
        eager.to(device)
        compiled.to(device)
        eager.train()
        compiled.train()

        x = torch.randn(BATCH, SEQ_LEN, HIDDEN_DIM, device=device)

        # eager fwd+bwd
        _set_seed(BASE_SEED)
        y_eager = eager(x)
        (y_eager.square().mean()).backward()

        # compiled fwd+bwd (Re-seed)
        for p in compiled.parameters():
            p.grad = None
        _set_seed(BASE_SEED)
        y_comp = compiled(x)
        (y_comp.square().mean()).backward()

        # outputs
        self.assertSmallMismatchFraction(y_eager.detach(), y_comp.detach())
        # grads
        for p_ref, p_new in zip(eager.parameters(), compiled.parameters()):
            self.assertIsNotNone(p_ref.grad)
            self.assertIsNotNone(p_new.grad)
            self.assertSmallMismatchFraction(p_ref.grad, p_new.grad)

    @requires_gpu()
    @skipIfXpu(msg="intel/torch-xpu-ops/issue/4851")
    def test_dropout_mask_parity_and_rng_offset_cuda(self):
        device = torch.device(GPU_TYPE)
        props = torch.cuda.get_device_properties(device)
        threads = props.multi_processor_count * props.max_threads_per_multi_processor
        # 4 * threads elements is where fp16/bf16 (VEC=8) need more offset than fp32 (VEC=4).
        shapes = [(BATCH * SEQ_LEN, FFN_DIM), (4 * threads,)]

        dtypes = [torch.float32, torch.float16, torch.bfloat16]
        for shape, dtype in itertools.product(shapes, dtypes):
            if dtype is torch.bfloat16 and (
                torch.cuda.is_available() and not torch.cuda.is_bf16_supported()
            ):
                continue

            x = torch.ones(shape, device=device, dtype=dtype)

            # Eager
            _set_seed(BASE_SEED)
            seed0_e, off0_e = _cuda_rng_u64_seed_off()
            drop_e = torch.nn.Dropout(DROPOUT_P).to(device=device, dtype=dtype).train()
            mask_e = drop_e(x) != 0
            seed1_e, off1_e = _cuda_rng_u64_seed_off()
            delta_e = off1_e - off0_e

            # Compiled
            _set_seed(BASE_SEED)
            seed0_c, off0_c = _cuda_rng_u64_seed_off()
            drop_c = torch.nn.Dropout(DROPOUT_P).to(device=device, dtype=dtype)
            drop_c = torch.compile(drop_c)
            drop_c.train()
            mask_c = drop_c(x) != 0
            seed1_c, off1_c = _cuda_rng_u64_seed_off()
            delta_c = off1_c - off0_c

            mismatch_ratio = (mask_e != mask_c).float().mean().item()
            self.assertLessEqual(
                mismatch_ratio,
                1e-4,
                msg=lambda msg: f"{msg}\nDropout mask mismatch ratio too high: {mismatch_ratio:.8f}",
            )
            self.assertEqual(seed0_e, BASE_SEED)
            self.assertEqual(seed0_c, BASE_SEED)
            self.assertEqual(
                delta_e,
                delta_c,
                msg=lambda msg: f"{msg}\nRNG offset delta mismatch: eager={delta_e}, compiled={delta_c}",
            )

    # ───────────────────────────────────────────────────────────
    # multiple dropouts + multiple iterations
    # ───────────────────────────────────────────────────────────
    @requires_gpu()
    @skipIfXpu(msg="intel/torch-xpu-ops/issue/4851")
    def test_multi_dropout_multi_iterations_parity(self):
        device = torch.device(GPU_TYPE)

        eager = MultiDropoutBlock(HIDDEN_DIM, FFN_DIM, DROPOUT_P).to(device)
        compiled = MultiDropoutBlock(HIDDEN_DIM, FFN_DIM, DROPOUT_P).to(device)
        compiled.load_state_dict(eager.state_dict())
        compiled = torch.compile(compiled)

        eager.train()
        compiled.train()

        num_iters = 10
        for i in range(num_iters):
            seed = BASE_SEED + i
            x = torch.randn(BATCH, SEQ_LEN, HIDDEN_DIM, device=device)

            _set_seed(seed)
            y_eager = eager(x)

            _set_seed(seed)
            y_comp = compiled(x)

            mismatch_ratio = ((y_eager != 0) != (y_comp != 0)).float().mean().item()
            self.assertLessEqual(mismatch_ratio, 1e-5)

    # ───────────────────────────────────────────────────────────
    # dynamic shapes test (a)
    # ───────────────────────────────────────────────────────────
    @requires_gpu()
    @skipIfXpu(msg="intel/torch-xpu-ops/issue/4851")
    def test_dropout_parity_dynamic_shapes(self):
        device = torch.device(GPU_TYPE)

        eager = LinearBlock(HIDDEN_DIM, FFN_DIM, DROPOUT_P).to(device)
        compiled = LinearBlock(HIDDEN_DIM, FFN_DIM, DROPOUT_P).to(device)
        compiled.load_state_dict(eager.state_dict())
        compiled = torch.compile(compiled, dynamic=True)

        eager.train()
        compiled.train()

        shapes = [
            (BATCH, 512, HIDDEN_DIM),
            (BATCH, 128, HIDDEN_DIM),
        ]

        for shape in shapes:
            x = torch.randn(*shape, device=device)

            _set_seed(BASE_SEED)
            y_eager = eager(x)

            _set_seed(BASE_SEED)
            y_comp = compiled(x)

            self.assertSmallMismatchFraction(y_eager, y_comp)

    # ───────────────────────────────────────────────────────────
    # cudagraphs test via mode='reduce-overhead' (b)
    # ───────────────────────────────────────────────────────────
    @requires_gpu()
    @skipIfXpu(msg="intel/torch-xpu-ops/issue/4851")
    def test_dropout_parity_cudagraphs_reduce_overhead(self):
        device = torch.device(GPU_TYPE)

        eager = LinearBlock(HIDDEN_DIM, FFN_DIM, DROPOUT_P).to(device)
        compiled = LinearBlock(HIDDEN_DIM, FFN_DIM, DROPOUT_P).to(device)
        compiled.load_state_dict(eager.state_dict())
        compiled = torch.compile(compiled, mode="reduce-overhead")

        eager.train()
        compiled.train()

        x = torch.randn(BATCH, SEQ_LEN, HIDDEN_DIM, device=device)

        _set_seed(BASE_SEED)
        y_eager = eager(x)

        _set_seed(BASE_SEED)
        y_comp = compiled(x)

        self.assertSmallMismatchFraction(y_eager, y_comp)

    # ───────────────────────────────────────────────────────────
    # Codegen sanity: run_and_get_code + FileCheck
    # ───────────────────────────────────────────────────────────
    @requires_gpu()
    def test_inductor_generated_code_contains_dropout(self):
        device = torch.device(GPU_TYPE)
        x = torch.randn(BATCH, SEQ_LEN, HIDDEN_DIM, device=device)

        model = LinearBlock(HIDDEN_DIM, FFN_DIM, DROPOUT_P).to(device)
        model.train()
        compiled = torch.compile(model)

        def fn(inp):
            return compiled(inp)

        _, codes = run_and_get_code(fn, x)
        self.assertTrue(codes, msg="Expected inductor to generate at least one kernel")

        # Minimal sanity check that generated code mentions dropout.
        FileCheck().check("dropout").run(codes[0])

    # ───────────────────────────────────────────────────────────
    # Optional: perf smoke (GPU only)
    # ───────────────────────────────────────────────────────────
    @requires_gpu()
    def test_perf_smoke_cuda(self):
        device = torch.device(GPU_TYPE)
        x = torch.randn(BATCH, SEQ_LEN, HIDDEN_DIM, device=device)

        eager, compiled = build_models(DROPOUT_P)
        eager.to(device)
        compiled.to(device)
        eager.eval()
        compiled.eval()

        # warm up
        _timed_run(eager, x, backward=False)
        _timed_run(compiled, x, backward=False)

        t_eager, _ = _timed_run(eager, x, backward=False)
        t_comp, _ = _timed_run(compiled, x, backward=False)

        self.assertGreater(t_comp, 0)
        self.assertGreater(t_eager, 0)

    # ───────────────────────────────────────────────────────────
    # Helper for primitive random parity (rand / randn / randint)
    # ───────────────────────────────────────────────────────────
    def _run_primitive_random_parity(self, kind, device, shape):
        if kind == "rand":

            def eager():
                return torch.rand(shape, device=device)

            compiled = torch.compile(eager)

        elif kind == "randn":

            def eager():
                return torch.randn(shape, device=device)

            compiled = torch.compile(eager)

        elif kind == "randint":

            def eager():
                return torch.randint(0, 2**31 - 1, shape, device=device)

            compiled = torch.compile(eager)

        else:
            raise AssertionError(f"unknown primitive random kind: {kind}")

        _set_seed(BASE_SEED)
        out_eager = eager()

        _set_seed(BASE_SEED)
        out_comp = compiled()

        torch.testing.assert_close(out_eager, out_comp, rtol=0.0, atol=0.0)

    # ───────────────────────────────────────────────────────────
    # Primitive random fns: rand / randn / randint -> mark as XFAIL
    # ───────────────────────────────────────────────────────────
    @unittest.expectedFailure
    @requires_gpu()
    def test_primitive_rand_parity(self):
        device = torch.device(GPU_TYPE)
        shape = (BATCH, SEQ_LEN, HIDDEN_DIM)
        self._run_primitive_random_parity("rand", device, shape)

    @unittest.expectedFailure
    @requires_gpu()
    def test_primitive_randn_parity(self):
        device = torch.device(GPU_TYPE)
        shape = (BATCH, SEQ_LEN, HIDDEN_DIM)
        self._run_primitive_random_parity("randn", device, shape)

    @unittest.expectedFailure
    @requires_gpu()
    def test_primitive_randint_parity(self):
        device = torch.device(GPU_TYPE)
        shape = (BATCH, SEQ_LEN, HIDDEN_DIM)
        self._run_primitive_random_parity("randint", device, shape)

    @requires_cuda_and_triton
    @config.patch(align_random_eager=False, use_rand4x=True)
    def test_checkpoint_recompute_dropout_mask_differs_from_forward_rand4x(self):
        # rand4x is used by the 1-D recompute kernel but not the 2-D forward kernel, so
        # backward applies a different dropout mask (#201046). If assertNotEqual fails,
        # the recompute is fixed: switch to assertEqual, rename the test and consider
        # turning use_rand4x back on. If an assertIn fails, the kernels changed and the
        # test no longer reproduces the bug: update the test, not the flag.
        device = torch.device(GPU_TYPE)

        def block(t):
            t = t.transpose(1, 2).contiguous()
            return torch.nn.functional.dropout(t, DROPOUT_P, training=True)

        fn = torch.compile(lambda t: checkpoint(block, t, use_reentrant=False))
        x = torch.ones((8, 64, 4096), device=device, requires_grad=True)
        _set_seed(BASE_SEED)
        y, (fwd_code, bwd_code) = run_fw_bw_and_get_code(lambda: fn(x))
        self.assertIn("tl.rand(", fwd_code)
        self.assertIn("triton_helpers.rand4x", bwd_code)
        fwd = y != 0
        rec = x.grad.transpose(1, 2) != 0
        self.assertNotEqual(rec, fwd)

    # ───────────────────────────────────────────────────────────
    # nn.Dropout as primitive RNG consumer (should PASS)
    # ───────────────────────────────────────────────────────────
    @requires_gpu()
    @skipIfXpu(msg="intel/torch-xpu-ops/issue/4851")
    def test_primitive_nn_dropout_parity(self):
        device = torch.device(GPU_TYPE)
        shape = (BATCH, SEQ_LEN, HIDDEN_DIM)

        x = torch.ones(shape, device=device)

        drop_eager = torch.nn.Dropout(DROPOUT_P).to(device).train()
        drop_compiled = torch.nn.Dropout(DROPOUT_P).to(device).train()
        drop_compiled.load_state_dict(drop_eager.state_dict())
        drop_compiled = torch.compile(drop_compiled)

        _set_seed(BASE_SEED)
        out_eager = drop_eager(x)

        _set_seed(BASE_SEED)
        out_comp = drop_compiled(x)

        torch.testing.assert_close(out_eager, out_comp, rtol=0.0, atol=0.0)

    # ───────────────────────────────────────────────────────────
    # Large seed (>32-bit) packing truncation
    # Seed and base are packed into int64 as (seed << 32) | base.
    # Seeds > 2^32 overflow.
    # ───────────────────────────────────────────────────────────
    @requires_gpu()
    @skipIfXpu(msg="intel/torch-xpu-ops/issue/4851")
    def test_large_seed(self):
        for seed in [2**33 + 1, 2**40 + 12345]:
            with self.subTest(seed=seed):
                masks_eq, _, _ = dropout_parity((1024,), seed=seed)
                self.assertTrue(
                    masks_eq, lambda msg: f"{msg}\nseed={seed}: mask mismatch"
                )


if __name__ == "__main__":
    if HAS_GPU_AND_TRITON:
        run_tests(needs="filelock")
