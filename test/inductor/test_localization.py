# Owner(s): ["module: inductor"]
"""
Tests for torch.cuda.localize / _LocalizedTensor.

These tests exercise the tensor-subclass-based localization path:
``torch.cuda.localize(module)`` rewrites every ``nn.Linear``'s weight (and
bias) into a ``_LocalizedTensor`` whose halves live in per-locality-domain
green-context-backed memory pools.  ``__torch_function__`` then forks each
``F.linear`` call into per-branch matmuls on green streams, with a final
``aten.cat`` joining the per-branch outputs.

Pointwise tails (relu, bias-add, gelu, ...) consume the concatenated output.
"""

import contextlib
import copy
import functools
import gc
import io
import unittest
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TEST_CUDA,
    TestCase,
)


@functools.cache
def _localization_supported():
    # After init, the query uses the driver instead of NVML's best-effort guess.
    torch.cuda.init()
    return torch.cuda.green_contexts.is_localization_supported(0)


def _requires_green_contexts(test_func):
    """Skip unless device 0 supports localization. Failures past that check,
    such as a failing green context split, fail the test instead of skipping."""

    @functools.wraps(test_func)
    def wrapper(*args, **kwargs):
        if not TEST_CUDA or not _localization_supported():
            raise unittest.SkipTest("requires a GPU with multiple locality domains")
        return test_func(*args, **kwargs)

    return wrapper


def _cublas_version_int():
    """Return cuBLAS version as a single int (MMmmpp), or None if unavailable.

    Used to gate tests around bugs fixed in specific cuBLAS releases.
    13.4.1 returns 130401; 13.6.0 returns 130600.
    """
    import ctypes

    try:
        cublas = ctypes.CDLL("libcublas.so.13")
    except OSError:
        return None
    cublas.cublasCreate_v2.restype = ctypes.c_int
    cublas.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cublas.cublasDestroy_v2.restype = ctypes.c_int
    cublas.cublasDestroy_v2.argtypes = [ctypes.c_void_p]
    cublas.cublasGetVersion_v2.restype = ctypes.c_int
    cublas.cublasGetVersion_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    # cublasCreate needs a current CUDA context.
    if torch.cuda.is_available():
        torch.zeros(1, device="cuda")
    h = ctypes.c_void_p(0)
    if cublas.cublasCreate_v2(ctypes.byref(h)) != 0:
        return None
    v = ctypes.c_int(0)
    rc = cublas.cublasGetVersion_v2(h.value, ctypes.byref(v))
    cublas.cublasDestroy_v2(h)
    return v.value if rc == 0 else None


def _requires_cublas_tensorop_on_green_streams(test_func):
    """Skip if cuBLAS's TensorOp GEMM path fails on green-context-backed
    streams.  Reproducible in <10 lines: create a green context, get its
    stream, call ``F.linear`` with fp16 / bf16 inputs on the stream.

    Some cuBLAS versions return ``CUBLAS_STATUS_EXECUTION_FAILED``
    from ``cublasGemmEx(..., CUBLAS_GEMM_DEFAULT_TENSOR_OP)`` when the
    stream is bound to a green context, regardless of whether the green
    context is currently pushed.  The fp32 codepath (non-TensorOp)
    works fine on the same stream.

    Fixed in cuBLAS 13.6.
    """

    @functools.wraps(test_func)
    def wrapper(*args, **kwargs):
        v = _cublas_version_int()
        if v is not None and v < 130600:
            raise unittest.SkipTest(
                f"cuBLAS {v} has a TensorOp-on-green-stream bug; upgrade cuBLAS"
            )
        return test_func(*args, **kwargs)

    return wrapper


def _is_localized_tensor(t):
    from torch.cuda._localized_tensor import _LocalizedTensor

    return isinstance(t, _LocalizedTensor)


# ---------------------------------------------------------------------------
# Helper modules.  Each holds its weights inside ``nn.Linear``s so
# ``torch.cuda.localize`` can replace them with ``_LocalizedTensor``
# parameters.
# ---------------------------------------------------------------------------


class _OneLinear(nn.Module):
    """Single linear over its input."""

    def __init__(self, in_f, out_f, bias=False, dtype=torch.float32):
        super().__init__()
        self.fc = nn.Linear(in_f, out_f, bias=bias, dtype=dtype)

    def forward(self, x):
        return self.fc(x)


class _LinearThen(nn.Module):
    def __init__(self, in_f, out_f, tail, bias=False):
        super().__init__()
        self.fc = nn.Linear(in_f, out_f, bias=bias)
        self.tail = tail

    def forward(self, x):
        return self.tail(self.fc(x))


class _TwoSequentialLinears(nn.Module):
    def __init__(self, k, n, p, bias=False):
        super().__init__()
        self.fc1 = nn.Linear(k, n, bias=bias)
        self.fc2 = nn.Linear(n, p, bias=bias)

    def forward(self, x):
        return self.fc2(self.fc1(x))


class _TwoIndependentLinears(nn.Module):
    """y1 = fc1(x); y2 = fc2(x); return y1 + y2."""

    def __init__(self, in_f, out_f, bias=False):
        super().__init__()
        self.fc1 = nn.Linear(in_f, out_f, bias=bias)
        self.fc2 = nn.Linear(in_f, out_f, bias=bias)

    def forward(self, x):
        return self.fc1(x) + self.fc2(x)


class _AttentionQKV(nn.Module):
    """Per-head MHA forward with three independent Q/K/V projections.

    The Q/K/V projections become nn.Linear and get localized; the
    rest of the attention (view/transpose/bmm/softmax) runs unchanged
    on the main stream.
    """

    def __init__(self, hidden, num_heads, head_dim):
        super().__init__()
        self.hidden = hidden
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x, batch, seq_len):
        q = (
            self.q(x)
            .view(batch, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k(x)
            .view(batch, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v(x)
            .view(batch, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        q = q.reshape(batch * self.num_heads, seq_len, self.head_dim)
        k = k.reshape(batch * self.num_heads, seq_len, self.head_dim)
        v = v.reshape(batch * self.num_heads, seq_len, self.head_dim)
        scores = torch.bmm(q, k.transpose(1, 2)) / (self.head_dim**0.5)
        scores = torch.softmax(scores, dim=-1)
        out = torch.bmm(scores, v)
        out = out.view(batch, self.num_heads, seq_len, self.head_dim).transpose(1, 2)
        return out.contiguous().view(batch * seq_len, self.hidden)


class _FFNResidualLN(nn.Module):
    def __init__(self, hidden, ffn_dim):
        super().__init__()
        self.hidden = hidden
        self.ffn = nn.Linear(hidden, ffn_dim, bias=True)
        self.down = nn.Linear(ffn_dim, hidden, bias=False)

    def forward(self, x):
        out = self.ffn(x)
        out = self.down(out) + x
        return F.layer_norm(out, (self.hidden,))


class _FusedQKV(nn.Module):
    """Single nn.Linear for fused QKV; the rest is unchanged."""

    def __init__(self, hidden, num_heads, head_dim):
        super().__init__()
        self.hidden = hidden
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)

    def forward(self, x, batch, seq_len):
        qkv = self.qkv(x).view(batch, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = (
            q.transpose(1, 2)
            .contiguous()
            .reshape(batch * self.num_heads, seq_len, self.head_dim)
        )
        k = (
            k.transpose(1, 2)
            .contiguous()
            .reshape(batch * self.num_heads, seq_len, self.head_dim)
        )
        v = (
            v.transpose(1, 2)
            .contiguous()
            .reshape(batch * self.num_heads, seq_len, self.head_dim)
        )
        scores = torch.softmax(
            torch.bmm(q, k.transpose(1, 2)) / (self.head_dim**0.5), dim=-1
        )
        out = torch.bmm(scores, v)
        out = out.view(batch, self.num_heads, seq_len, self.head_dim).transpose(1, 2)
        return out.contiguous().view(batch * seq_len, self.hidden)


class _LinearGELULinear(nn.Module):
    def __init__(self, k, n, p, bias=False):
        super().__init__()
        self.fc1 = nn.Linear(k, n, bias=bias)
        self.fc2 = nn.Linear(n, p, bias=bias)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class _LinearHeadEscapes(nn.Module):
    """Return the first layer's output alongside the end of the chain."""

    def __init__(self, k, n, p, q):
        super().__init__()
        self.fc1 = nn.Linear(k, n, bias=False)
        self.fc2 = nn.Linear(n, p, bias=False)
        self.fc3 = nn.Linear(p, q, bias=False)

    def forward(self, x):
        head = self.fc1(x)
        return head, self.fc3(self.fc2(head))


class _MultiConsumerHead(nn.Module):
    """One linear's output feeds two downstream linears that get summed."""

    def __init__(self, k, n, p, q, bias=False):
        super().__init__()
        self.fc1 = nn.Linear(k, n, bias=bias)
        self.fc2 = nn.Linear(n, p, bias=bias)
        self.fc3 = nn.Linear(n, q, bias=bias)

    def forward(self, x):
        mm1 = self.fc1(x)
        return self.fc2(mm1) + self.fc3(mm1)


class _SharedLinearTwoCalls(nn.Module):
    """One nn.Linear called on two different inputs.  The same
    _LocalizedTensor weight is read from both call sites; numerics must
    match eager."""

    def __init__(self, in_f, out_f, bias=False):
        super().__init__()
        self.fc = nn.Linear(in_f, out_f, bias=bias)

    def forward(self, x1, x2):
        return self.fc(x1) + self.fc(x2)


# ---------------------------------------------------------------------------
# Drive helpers.
# ---------------------------------------------------------------------------


def _eager_and_localized(
    module_cls, ctor_args, forward_args, dtype=torch.float32, *, device="cuda"
):
    """Build two copies of the module, localize one, and return
    (eager_out, loc_out, localized_module).

    ``forward_args`` is a list of inputs (CUDA tensors / non-tensor scalars)
    passed positionally to forward().  Both module copies start from the
    same RNG seed so their parameters are bit-identical before localization.
    """
    torch.manual_seed(0)
    eager = module_cls(*ctor_args).to(device=device, dtype=dtype).eval()
    torch.manual_seed(0)
    loc = module_cls(*ctor_args).to(device=device, dtype=dtype).eval()
    with torch.inference_mode():
        torch.cuda.localize(loc)
        y_eager = eager(*forward_args)
        y_loc = loc(*forward_args)
        torch.cuda.synchronize()
    return y_eager, y_loc, loc


# ---------------------------------------------------------------------------
# Tests: parameter-shape / type contract
# ---------------------------------------------------------------------------


@instantiate_parametrized_tests
class TestLocalizeContract(TestCase):
    """The user-facing contract of torch.cuda.localize on an nn.Module."""

    hw_classification = HardwareClassification.CUDA

    @_requires_green_contexts
    @parametrize("fail_at", [0, 1])
    def test_branch_failure_joins_queued_work(self, fail_at):
        from torch.cuda._localized_tensor import _LocalizedTensor

        m = nn.Linear(8, 8, bias=False, device="cuda")
        x = torch.ones(2, 8, device="cuda")
        copies = [torch.zeros_like(x), torch.zeros_like(x)]
        visited = []

        def failing_linear(input, weight, bias=None):
            index = len(visited)
            visited.append(index)
            torch.cuda._sleep(20_000_000)
            copies[index].copy_(input)
            if index == fail_at:
                raise RuntimeError("branch failed")
            return F.linear(input, weight, bias)

        dispatch = _LocalizedTensor._localized_dispatch

        with torch.inference_mode():
            torch.cuda.localize(m)
            caller = torch.cuda.Stream()
            caller.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(caller):
                with (
                    mock.patch.object(
                        _LocalizedTensor,
                        "_localized_dispatch",
                        side_effect=lambda func, args, kwargs, meta: dispatch(
                            failing_linear, args, kwargs, meta
                        ),
                    ),
                    self.assertRaisesRegex(RuntimeError, "branch failed"),
                ):
                    m(x)
                x.zero_()
                observed = [copy.clone() for copy in copies]
            caller.synchronize()

        self.assertEqual(visited, list(range(fail_at + 1)))
        for index, value in enumerate(observed):
            expected = torch.ones_like(x) if index <= fail_at else torch.zeros_like(x)
            self.assertEqual(value, expected)

    @_requires_green_contexts
    @torch.inference_mode()
    def test_localization_pool_lifetime(self):
        a = torch.cuda.localize(
            nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64)).cuda()
        )
        b = torch.cuda.localize(nn.Linear(64, 64, device="cuda"))
        x = torch.randn(8, 64, device="cuda")
        a(x)
        alias = a[0].weight.detach()
        self.assertIs(alias._pools, a[1].bias._pools)
        self.assertIsNot(alias._pools, b.weight._pools)
        self.assertIs(alias._streams, a[1].weight._streams)
        self.assertIs(alias._streams, b.weight._streams)
        pools = alias._pools
        pool_ids = [p.id for p in (*pools.weight_pools, *pools.mempools)]
        for pool_id in pool_ids:
            self.assertTrue(torch.cuda.memory_snapshot(pool_id, include_traces=False))
        del pools, a
        F.linear(x, alias, b.bias)
        del alias
        gc.collect()
        torch.cuda.empty_cache()
        for pool_id in pool_ids:
            self.assertEqual(
                torch.cuda.memory_snapshot(pool_id, include_traces=False), []
            )
        b(x)

    @_requires_green_contexts
    def test_localize_replaces_linear_weight_with_subclass(self):
        """nn.Linear.weight should become a _LocalizedTensor after localize."""
        m = _OneLinear(64, 128, bias=True).cuda()
        with torch.inference_mode():
            torch.cuda.localize(m)
        self.assertTrue(_is_localized_tensor(m.fc.weight))
        self.assertTrue(_is_localized_tensor(m.fc.bias))
        # Public-shape contract: from outside, the parameter still looks
        # like (out_features, in_features).
        self.assertEqual(tuple(m.fc.weight.shape), (128, 64))
        self.assertEqual(tuple(m.fc.bias.shape), (128,))

    @_requires_green_contexts
    @torch.inference_mode()
    def test_cross_thread_localization(self):
        model = nn.Linear(8, 8, device="cuda")
        other_device = (model.weight.get_device() + 1) % torch.cuda.device_count()
        other = nn.Linear(8, 8, device=f"cuda:{other_device}")
        x = torch.ones(2, 8, device="cuda")
        torch.cuda.localize(model)

        with ThreadPoolExecutor(1) as pool:
            with self.assertRaisesRegex(RuntimeError, "single host thread"):
                pool.submit(torch.inference_mode()(torch.cuda.localize), other).result()
            # Re-recording this event can corrupt an in-flight owner forward.
            with mock.patch.object(model.weight._default_event, "record") as record:
                with self.assertRaisesRegex(RuntimeError, "single host thread"):
                    pool.submit(torch.inference_mode()(model), x).result()
                record.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "single host thread"):
                pool.submit(torch.inference_mode()(model.weight.sum)).result()
        self.assertFalse(_is_localized_tensor(other.weight))
        model(x)

    @_requires_green_contexts
    def test_inplace_update_of_localized_param_raises(self):
        m = _OneLinear(64, 128).cuda()
        sd = {k: torch.zeros_like(v) for k, v in m.state_dict().items()}
        with torch.inference_mode():
            torch.cuda.localize(m)
            with self.assertRaisesRegex(NotImplementedError, "in place"):
                m.fc.weight.copy_(torch.zeros(128, 64, device="cuda"))
            with self.assertRaisesRegex(RuntimeError, "in place"):
                m.load_state_dict(sd)
            with self.assertRaisesRegex(NotImplementedError, "in place"):
                torch._foreach_add_([m.fc.weight], 1.0)
            with self.assertRaisesRegex(NotImplementedError, "in place"):
                torch.mul(torch.ones(128, 64, device="cuda"), 0, out=m.fc.weight)
            m(torch.randn(4, 64, device="cuda"))

    @_requires_green_contexts
    @parametrize("state_dict", [False, True])
    def test_localized_serialization(self, state_dict):
        with torch.inference_mode():
            m = torch.cuda.localize(nn.Linear(8, 8, device="cuda"))
            obj = m.state_dict() if state_dict else m
            with self.assertRaisesRegex(NotImplementedError, "Cannot serialize"):
                torch.save(obj, io.BytesIO())
            with self.assertRaisesRegex(NotImplementedError, "Cannot deep copy"):
                copy.deepcopy(obj)

    @_requires_green_contexts
    def test_localize_lazy_linear(self):
        m = nn.Sequential(nn.Linear(8, 8), nn.LazyLinear(8)).cuda()
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, "requires initialized parameters"):
                torch.cuda.localize(m)
            self.assertFalse(_is_localized_tensor(m[0].weight))
            m(torch.randn(2, 8, device="cuda"))
            torch.cuda.localize(m)
            self.assertTrue(_is_localized_tensor(m[1].weight))

    @_requires_green_contexts
    @unittest.skipUnless(torch.distributed.is_available(), "requires distributed")
    def test_localize_dtensor(self):
        from torch.distributed.tensor import DeviceMesh, DTensor, Replicate

        mesh = DeviceMesh("cuda", [0], _init_backend=False, _rank=0)
        m = nn.Linear(8, 8, device="cuda")
        m.bias = nn.Parameter(DTensor.from_local(m.bias, mesh, [Replicate()]))
        with torch.inference_mode():
            with self.assertRaisesRegex(NotImplementedError, "DTensor parameters"):
                torch.cuda.localize(m)
        self.assertFalse(_is_localized_tensor(m.weight))

    @_requires_green_contexts
    def test_localize_rejects_cuda_graph_capture(self):
        m = nn.Linear(8, 8, bias=False, device="cuda")
        weight = m.weight
        original = weight.detach().clone()
        x = torch.randn(2, 8, device="cuda")
        error = "does not support CUDA graph capture"
        with torch.inference_mode():
            localized = torch.cuda.localize(nn.Linear(8, 8, bias=False, device="cuda"))
            with torch.cuda.graph(torch.cuda.CUDAGraph()):
                with self.assertRaisesRegex(RuntimeError, error):
                    torch.cuda.localize(m)
                with self.assertRaisesRegex(RuntimeError, error):
                    localized(x)
                # Keep the capture nonempty after both calls are rejected.
                _ = x + 1

        self.assertIs(m.weight, weight)
        self.assertFalse(_is_localized_tensor(m.weight))
        self.assertEqual(m.weight, original, atol=0, rtol=0)

    @_requires_green_contexts
    def test_localize_idempotent(self):
        """Re-localizing should be a no-op."""
        m = _OneLinear(64, 128).cuda()
        with torch.inference_mode():
            torch.cuda.localize(m)
        w_id = id(m.fc.weight)
        with torch.inference_mode():
            torch.cuda.localize(m)
        self.assertEqual(id(m.fc.weight), w_id)

    @_requires_green_contexts
    def test_localize_returns_module_for_chaining(self):
        m = _OneLinear(64, 128).cuda()
        with torch.inference_mode():
            ret = torch.cuda.localize(m)
        self.assertIs(ret, m)

    @_requires_green_contexts
    def test_localize_filter_fn(self):
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 7)).cuda()

        def select_layer(layer, fqn):
            return isinstance(layer, nn.Linear) and fqn == "0"

        with torch.inference_mode():
            torch.cuda.localize(model, filter_fn=select_layer)
        self.assertTrue(all(_is_localized_tensor(p) for p in model[0].parameters()))
        self.assertFalse(any(_is_localized_tensor(p) for p in model[1].parameters()))

    @_requires_green_contexts
    @parametrize("parametrized", [False, True])
    def test_localize_filter_fn_shared_parameter(self, parametrized):
        from torch.nn.utils.parametrize import register_parametrization

        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)).cuda()
        model[1].weight = model[0].weight
        if parametrized:
            register_parametrization(model[1], "weight", nn.Identity())
        with (
            torch.inference_mode(),
            self.assertRaisesRegex(ValueError, "shares a parameter.*filter_fn"),
        ):
            torch.cuda.localize(model, filter_fn=lambda layer, fqn: fqn == "0")
        self.assertIs(model[0].weight, model[1].weight)
        self.assertFalse(any(_is_localized_tensor(p) for p in model.parameters()))

    @_requires_green_contexts
    def test_localize_skips_instance_forward_override(self):
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)).cuda()
        model[0].forward = mock.Mock(wraps=model[0].forward)
        with (
            torch.inference_mode(),
            self.assertWarnsRegex(UserWarning, "skipping Linear"),
        ):
            torch.cuda.localize(model)
        self.assertFalse(any(_is_localized_tensor(p) for p in model[0].parameters()))
        self.assertTrue(_is_localized_tensor(model[1].weight))

    @_requires_green_contexts
    def test_localize_rejects_parameter_shared_with_overridden_forward(self):
        class OverriddenLinear(nn.Linear):
            def forward(self, x):
                return super().forward(x).relu()

        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8), OverriddenLinear(8, 8))
        model.cuda()
        model[2].weight = model[1].weight

        with (
            torch.inference_mode(),
            self.assertWarnsRegex(UserWarning, "skipping OverriddenLinear"),
            self.assertRaisesRegex(ValueError, "shares a parameter"),
        ):
            torch.cuda.localize(model)
        self.assertIs(model[1].weight, model[2].weight)
        self.assertFalse(any(_is_localized_tensor(p) for p in model.parameters()))

    @unittest.skipIf(not TEST_CUDA, "CUDA not available")
    def test_localize_rejects_weight_norm(self):
        from torch.nn.utils.parametrizations import weight_norm

        with torch.inference_mode():
            m = nn.Sequential(
                nn.Linear(8, 8, device="cuda"),
                weight_norm(nn.Linear(8, 8, device="cuda")),
            )
            with self.assertRaisesRegex(NotImplementedError, "parametrized weight"):
                torch.cuda.localize(m)
        self.assertFalse(_is_localized_tensor(m[0].weight))

    @unittest.skipIf(not TEST_CUDA, "CUDA not available")
    @parametrize("hook", ["pruning", "spectral_norm"])
    def test_localize_rejects_recomputed_weight(self, hook):
        from torch.nn.utils import prune, spectral_norm

        m = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)).cuda().eval()
        if hook == "pruning":
            prune.identity(m[1], "weight")
        else:
            spectral_norm(m[1])

        with torch.inference_mode():
            with self.assertRaisesRegex(NotImplementedError, "registered parameter"):
                torch.cuda.localize(m)
            self.assertFalse(any(_is_localized_tensor(p) for p in m.parameters()))
            m(torch.ones(2, 8, device="cuda"))

    def test_rejects_graph_module(self):
        gm = torch.fx.symbolic_trace(_OneLinear(64, 128))
        with torch.inference_mode():
            with self.assertRaisesRegex(
                NotImplementedError, "does not support torch.fx.GraphModule"
            ):
                torch.cuda.localize(gm)

    @_requires_green_contexts
    @parametrize("requires_grad", [True, False])
    @parametrize("clear_to_zero", [True, False])
    def test_localize_rejects_existing_gradients(self, requires_grad, clear_to_zero):
        m = nn.Linear(8, 8, device="cuda")
        m.bias.requires_grad_(requires_grad)
        grad = torch.ones_like(m.bias)
        m.bias.grad = grad

        with torch.inference_mode():
            if clear_to_zero:
                m.zero_grad(set_to_none=False)
            expected = grad.clone()
            with self.assertRaisesRegex(RuntimeError, "zero_grad"):
                torch.cuda.localize(m)
            self.assertFalse(any(_is_localized_tensor(p) for p in m.parameters()))
            self.assertIs(m.bias.grad, grad)
            self.assertEqual(m.bias.grad, expected)

            m.zero_grad(set_to_none=True)
            torch.cuda.localize(m)
            self.assertTrue(all(_is_localized_tensor(p) for p in m.parameters()))

    @_requires_green_contexts
    @parametrize("case", ["weakref", "slots", "view", "frozen_view", "two_views"])
    def test_localize_checks_swaps_before_converting(self, case):
        m = nn.Linear(8, 8, device="cuda")
        if case == "weakref":
            ref = weakref.ref(m.bias)
            error = "weakref"
        elif case == "slots":

            class SlottedParameter(nn.Parameter):
                __slots__ = ("extra",)

            m.bias = SlottedParameter(m.bias.detach())
            error = "slots"
        else:
            if case == "frozen_view":
                m.bias.requires_grad_(False)
            count = 2 if case == "two_views" else 1
            with torch.no_grad():
                views = [m.bias.view(-1) for _ in range(count)]
            error = "use count"

        with torch.inference_mode():
            x = torch.ones(2, 8, device="cuda")
            expected = m(x)
            with self.assertRaisesRegex(RuntimeError, error):
                torch.cuda.localize(m)
            self.assertFalse(any(_is_localized_tensor(p) for p in m.parameters()))
            self.assertEqual(m(x), expected)
            if case == "weakref":
                self.assertIs(ref(), m.bias)
            elif case != "slots":
                self.assertEqual(views[0], m.bias)

    @_requires_green_contexts
    def test_localize_accepts_existing_accumulate_grad(self):
        m = nn.Linear(8, 8, device="cuda")
        x = torch.ones(2, 8, device="cuda")
        output = m(x)
        with torch.inference_mode():
            torch.cuda.localize(m)
            self.assertTrue(all(_is_localized_tensor(p) for p in m.parameters()))
            self.assertEqual(m(x), output)

    @_requires_green_contexts
    def test_rejects_odd_output_dim(self):
        """Splitting an odd output dim must error rather than silently
        miscompute, before any layer is localized."""
        m = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 17)).cuda()
        with self.assertRaisesRegex(ValueError, "divisible"):
            with torch.inference_mode():
                torch.cuda.localize(m)
        self.assertFalse(_is_localized_tensor(m[0].weight))

    @_requires_green_contexts
    def test_localize_warns_once_for_cpu_parameters(self):
        m = nn.Sequential(nn.Linear(8, 8, device="cpu"), nn.Linear(8, 8, device="cuda"))
        with (
            mock.patch("torch.cuda._localized_tensor._WARNED_MESSAGES", set()),
            warnings.catch_warnings(record=True) as caught,
            torch.inference_mode(),
        ):
            warnings.simplefilter("always")
            torch.cuda.localize(m[0], filter_fn=lambda mod, fqn: False)
            self.assertFalse(caught)
            torch.cuda.localize(m)
            torch.cuda.localize(m)

        self.assertEqual(len(caught), 1)
        self.assertIn("skips CPU parameters", str(caught[0].message))
        self.assertFalse(_is_localized_tensor(m[0].weight))
        self.assertTrue(_is_localized_tensor(m[1].weight))

    @unittest.skipIf(not TEST_CUDA, "CUDA not available")
    def test_localize_skips_and_warns_once_when_unsupported(self):
        """On devices without locality-domain support, localize must leave
        the module untouched and warn once per process instead of raising.
        Runs on any CUDA device: support is mocked away."""
        m = _OneLinear(64, 128, bias=True).cuda()
        with (
            mock.patch("torch.cuda._localized_tensor._WARNED_MESSAGES", set()),
            mock.patch(
                "torch.cuda.green_contexts.is_localization_supported",
                return_value=False,
            ),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            with torch.inference_mode():
                ret = torch.cuda.localize(m)
            with torch.inference_mode():
                torch.cuda.localize(m)  # second call: no second warning

        self.assertIs(ret, m)
        self.assertFalse(_is_localized_tensor(m.fc.weight))
        self.assertFalse(_is_localized_tensor(m.fc.bias))
        relevant = [w for w in caught if "localization" in str(w.message)]
        self.assertEqual(len(relevant), 1)
        self.assertEqual(relevant[0].filename, __file__)
        # The unlocalized module must still work.
        x = torch.randn(4, 64, device="cuda")
        y = m(x)
        self.assertEqual(tuple(y.shape), (4, 128))


# ---------------------------------------------------------------------------
# Tests: localizable-op registry
# ---------------------------------------------------------------------------


class TestLocalizableOpRegistry(TestCase):
    """``_LOCALIZABLE_OPS`` drives every localization decision: which ops
    fork across branches, and which module types ``localize`` rewrites.
    Nothing keys on ``linear`` specifically."""

    hw_classification = HardwareClassification.CUDA

    @_requires_green_contexts
    def test_linear_is_registered_not_special_cased(self):
        """F.linear is an ordinary registry entry, carrying the arg names
        needed to match keyword args and the module type localize walks."""
        from torch.cuda._localized_tensor import (
            _LOCALIZABLE_OPS,
            _register_default_localizable_ops,
        )

        _register_default_localizable_ops()
        meta = _LOCALIZABLE_OPS[F.linear]
        self.assertEqual(meta.localized_args, (1, 2))
        self.assertEqual(meta.arg_names, ("input", "weight", "bias"))
        self.assertIs(meta.module_type, nn.Linear)
        # aten.linear is the exported shape; its names come from the schema.
        aten_meta = _LOCALIZABLE_OPS[torch.ops.aten.linear.default]
        self.assertEqual(aten_meta.arg_names, ("input", "weight", "bias"))

    @_requires_green_contexts
    def test_localized_args_may_be_passed_by_keyword(self):
        """A localized position is resolved whether the caller passed it
        positionally, by keyword, or omitted it entirely."""
        m = _OneLinear(64, 128, bias=True).cuda()
        x = torch.randn(32, 64, device="cuda")
        with torch.inference_mode():
            torch.cuda.localize(m)
            w, b = m.fc.weight, m.fc.bias
            positional = F.linear(x, w, b)
            for by_keyword in (
                F.linear(x, w, bias=b),
                F.linear(x, weight=w, bias=b),
                F.linear(input=x, weight=w, bias=b),
            ):
                self.assertEqual(by_keyword, positional, atol=0, rtol=0)
            # Omitted entirely must mean "no bias", not "a bias of zeros by
            # accident" -- match an explicit None, and differ from the biased call.
            self.assertEqual(F.linear(x, w), F.linear(x, w, None), atol=0, rtol=0)
            self.assertFalse(torch.equal(F.linear(x, w), positional))

    @_requires_green_contexts
    def test_keyword_localized_arg_matches_unlocalized(self):
        """Numerics, not just self-consistency: a keyword-passed localized
        weight must match the same call on the reified tensor."""
        m = _OneLinear(64, 128, bias=True).cuda()
        ref_w = m.fc.weight.detach().clone()
        ref_b = m.fc.bias.detach().clone()
        x = torch.randn(32, 64, device="cuda")
        expected = F.linear(x, ref_w, bias=ref_b)

        with torch.inference_mode():
            torch.cuda.localize(m)
            got = F.linear(x, weight=m.fc.weight, bias=m.fc.bias)
        self.assertEqual(got, expected, atol=1e-4, rtol=1e-4)


class _ScaledLinear(nn.Module):
    """Module whose stock forward calls a registered custom op."""

    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.empty(out_f))
        nn.init.normal_(self.weight)
        nn.init.normal_(self.bias)

    def forward(self, x):
        return torch.ops.test_localization.scaled_linear.default(
            x, self.weight, bias=self.bias, scale=2.0
        )


class TestLocalizableOpRegistryCustomOp(TestCase):
    """A downstream op registered with ``_register_localizable_op`` gets the
    same treatment the built-in linear does, including through kwargs and
    the module walk."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        from torch.cuda._localized_tensor import (
            _LOCALIZABLE_OPS,
            _register_localizable_op,
        )

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self._lib = stack.enter_context(
            torch.library._scoped_library("test_localization", "FRAGMENT")
        )
        self._lib.define(
            "scaled_linear(Tensor input, Tensor weight, Tensor? bias=None, "
            "float scale=1.0) -> Tensor"
        )

        def _scaled_linear(input, weight, bias=None, scale=1.0):
            return F.linear(input, weight, bias) * scale

        self._lib.impl("scaled_linear", _scaled_linear, "CUDA")
        self._op = torch.ops.test_localization.scaled_linear.default
        _register_localizable_op(
            self._op, localized_args=(1, 2), module_type=_ScaledLinear
        )
        self._registry = _LOCALIZABLE_OPS
        # The registry is process-global; leaving this op in it would leak
        # into every later test's module walk.
        self.addCleanup(self._registry.pop, self._op, None)

    @_requires_green_contexts
    def test_arg_names_derived_from_schema(self):
        meta = self._registry[self._op]
        self.assertEqual(meta.arg_names, ("input", "weight", "bias", "scale"))

    @_requires_green_contexts
    def test_custom_op_forks_with_keyword_args(self):
        """The op's bias arrives by keyword and its non-localized ``scale``
        must reach every branch untouched."""
        m = _ScaledLinear(64, 128).cuda()
        x = torch.randn(32, 64, device="cuda")
        expected = m(x)

        with torch.inference_mode():
            torch.cuda.localize(m)
            got = m(x)
        self.assertTrue(_is_localized_tensor(m.weight))
        self.assertTrue(_is_localized_tensor(m.bias))
        self.assertEqual(got, expected, atol=1e-4, rtol=1e-4)

    @_requires_green_contexts
    def test_module_walk_is_registry_driven(self):
        """localize() rewrites a registered module type it has never heard
        of, and leaves an unregistered one alone."""

        class _Unregistered(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.empty(128, 64))
                nn.init.normal_(self.weight)

            def forward(self, x):
                return x @ self.weight.t()

        m = nn.Sequential(_ScaledLinear(64, 128), _Unregistered()).cuda()
        with torch.inference_mode():
            torch.cuda.localize(m)
        self.assertTrue(_is_localized_tensor(m[0].weight))
        self.assertFalse(_is_localized_tensor(m[1].weight))

    @_requires_green_contexts
    def test_subclass_overriding_forward_is_skipped(self):
        """The stock-forward guard is keyed on the registered module type,
        so an override still opts the layer out."""

        class _Overridden(_ScaledLinear):
            def forward(self, x):
                return F.linear(x, self.weight, self.bias)

        m = nn.Sequential(*(_Overridden(64, 128) for _ in range(3))).cuda()
        with (
            mock.patch("torch.cuda._localized_tensor._WARNED_MESSAGES", set()),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            with torch.inference_mode():
                torch.cuda.localize(m)
        self.assertFalse(any(_is_localized_tensor(c.weight) for c in m))
        relevant = [w for w in caught if "_Overridden" in str(w.message)]
        self.assertEqual(len(relevant), 1)
        self.assertEqual(relevant[0].filename, __file__)


# ---------------------------------------------------------------------------
# Tests: eager vs. localized numerics.  Each layer's fork-join is
# self-contained, so chains must match eager layer by layer; pointwise / view
# tails run on the main stream after the cat.
# ---------------------------------------------------------------------------


class _NumericsCase(NamedTuple):
    module_cls: type
    ctor_args: tuple
    x_shape: tuple
    tol: float
    extra_forward_args: tuple = ()


_NUMERICS_CASES = {
    "basic_linear": _NumericsCase(_OneLinear, (64, 128), (32, 64), 1e-4),
    "linear_with_bias": _NumericsCase(_OneLinear, (64, 128, True), (32, 64), 1e-4),
    "linear_bias_relu": _NumericsCase(
        _LinearThen, (64, 128, torch.relu, True), (32, 64), 1e-4
    ),
    "two_sequential_linears": _NumericsCase(
        _TwoSequentialLinears, (64, 128, 64), (32, 64), 1e-3
    ),
    "two_independent_linears": _NumericsCase(
        _TwoIndependentLinears, (64, 128), (32, 64), 1e-4
    ),
    "attention_qkv": _NumericsCase(_AttentionQKV, (64, 4, 16), (16, 64), 1e-3, (2, 8)),
    "ffn_residual_layernorm": _NumericsCase(_FFNResidualLN, (64, 128), (16, 64), 1e-3),
    "fused_qkv_split": _NumericsCase(_FusedQKV, (64, 4, 16), (16, 64), 1e-3, (2, 8)),
    "chain_mm_gelu_mm": _NumericsCase(_LinearGELULinear, (64, 64, 32), (32, 64), 1e-3),
    "chain_head_escapes": _NumericsCase(
        _LinearHeadEscapes, (64, 64, 48, 32), (16, 64), 1e-3
    ),
    "chain_multiple_consumers": _NumericsCase(
        _MultiConsumerHead, (64, 64, 32, 32), (16, 64), 1e-3
    ),
    "reduction_after_linear": _NumericsCase(
        _LinearThen, (64, 128, torch.sum, True), (32, 64), 1e-3
    ),
    "transpose_after_linear": _NumericsCase(
        _LinearThen, (64, 128, torch.t), (32, 64), 1e-4
    ),
    "view_merge_inner_split": _NumericsCase(
        _LinearThen, (3, 8, lambda y: y.view(6, 2, 4).view(12, 4)), (6, 3), 1e-4
    ),
}


class TestLocalizationNumerics(TestCase):
    """The localized forward must match the eager forward across common
    model patterns."""

    hw_classification = HardwareClassification.CUDA

    @parametrize("case", list(_NUMERICS_CASES), name_fn=lambda case: case)
    @_requires_green_contexts
    def test_numerics(self, device, case):
        c = _NUMERICS_CASES[case]
        torch.manual_seed(0)
        x = torch.randn(c.x_shape, device=device)
        y_e, y_l, _ = _eager_and_localized(
            c.module_cls, c.ctor_args, (x, *c.extra_forward_args), device=device
        )
        self.assertEqual(y_l, y_e, atol=c.tol, rtol=c.tol)


# ---------------------------------------------------------------------------
# Tests: shared-weight nn.Linear used at multiple call sites.
# ---------------------------------------------------------------------------


class TestLocalizationSharedWeight(TestCase):
    hw_classification = HardwareClassification.CUDA

    @_requires_green_contexts
    def test_linear_called_twice(self):
        """One nn.Linear, two inputs.  The same _LocalizedTensor weight is
        read by two F.linear sites; both should produce eager-equivalent
        output."""
        x1 = torch.randn(32, 64, device="cuda")
        x2 = torch.randn(32, 64, device="cuda")
        y_e, y_l, _ = _eager_and_localized(_SharedLinearTwoCalls, (64, 128), (x1, x2))
        self.assertEqual(y_l, y_e, atol=1e-4, rtol=1e-4)

    @_requires_green_contexts
    def test_tied_embedding_lm_head(self):
        """head.weight = embed.weight: the tie must survive localize so
        both call sites see the same _LocalizedTensor."""

        class TiedGPT(nn.Module):
            def __init__(self, vocab=64, dim=32):
                super().__init__()
                self.embed = nn.Embedding(vocab, dim)
                self.head = nn.Linear(dim, vocab, bias=False)
                self.head.weight = self.embed.weight

            def forward(self, x):
                return self.head(self.embed(x))

        torch.manual_seed(0)
        eager = TiedGPT().cuda().eval()
        torch.manual_seed(0)
        loc = TiedGPT().cuda().eval()
        with torch.inference_mode():
            torch.cuda.localize(loc)
        self.assertIs(loc.head.weight, loc.embed.weight)
        self.assertTrue(_is_localized_tensor(loc.head.weight))

        x = torch.tensor([0, 1, 2, 3], device="cuda")
        with torch.inference_mode():
            self.assertEqual(loc(x), eager(x), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Tests: dtype variants
# ---------------------------------------------------------------------------


class TestLocalizationDtypes(TestCase):
    hw_classification = HardwareClassification.CUDA

    @dtypes(torch.float16, torch.bfloat16)
    @_requires_green_contexts
    @_requires_cublas_tensorop_on_green_streams
    def test_dtype(self, device, dtype):
        x = torch.randn(32, 64, device=device, dtype=dtype)
        y_e, y_l, _ = _eager_and_localized(
            _OneLinear, (64, 128), (x,), dtype=dtype, device=device
        )
        self.assertEqual(y_l, y_e, atol=5e-3, rtol=5e-3)


class TestLocalizationRequiresInferenceMode(TestCase):
    """``localize`` refuses to run outside inference mode.

    Localization is inference-only: the split halves are not set up to
    backprop through the fork/join, so a module localized in a training
    context would look trainable and silently fail to learn.  Rejecting the
    call is the contract for supported ``nn.Module`` inputs.
    """

    hw_classification = HardwareClassification.CUDA

    @_requires_green_contexts
    def test_module_path_raises_outside_inference_mode(self):
        m = _OneLinear(64, 128).cuda()
        with self.assertRaisesRegex(RuntimeError, "requires inference mode"):
            torch.cuda.localize(m)
        # The module is left untouched, so a caller can retry correctly.
        self.assertFalse(_is_localized_tensor(m.fc.weight))

    @_requires_green_contexts
    def test_no_grad_is_not_sufficient(self):
        """``no_grad`` is the easy thing to reach for and is not enough --
        it stops gradient recording but leaves inference mode off."""
        m = _OneLinear(64, 128).cuda()
        with torch.no_grad():
            with self.assertRaisesRegex(RuntimeError, "requires inference mode"):
                torch.cuda.localize(m)


instantiate_device_type_tests(TestLocalizationNumerics, globals(), only_for="cuda")
instantiate_device_type_tests(TestLocalizationDtypes, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
