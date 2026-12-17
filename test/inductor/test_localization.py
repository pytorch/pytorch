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

import ast
import contextlib
import copy
import functools
import gc
import io
import os
import re
import unittest
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple
from unittest import mock

import torch
import torch._inductor.config as inductor_config
import torch.nn as nn
import torch.nn.functional as F
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    get_cycles_per_ms,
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


def _capture_localized_aot(module, *forward_args):
    """Compile *module* (which must already be localized) through the
    AOT path and return the post-AOT FX graph.

    The capture goes through ``aot_module_simplified`` directly so that
    inductor's own lowering is bypassed -- we only need the desugared FX
    graph.  Localization writes per-branch ``aten.mm`` / ``aten.addmm``
    nodes there, plus an ``aten.cat`` per linear, plus
    ``meta["custom"]["stream"] = idx`` on each per-branch node.
    """
    captured = []

    def aot_compiler(gm_aot, example_inputs):
        captured.append(gm_aot)
        return gm_aot

    def capturing_backend(gm, example_inputs):
        from torch._functorch.aot_autograd import aot_module_simplified

        return aot_module_simplified(
            gm,
            example_inputs,
            fw_compiler=aot_compiler,
        )

    compiled = torch.compile(module, backend=capturing_backend, fullgraph=True)
    with torch.inference_mode():
        compiled(*forward_args)
        torch.cuda.synchronize()
    (graph,) = captured
    return graph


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
    @_requires_green_contexts
    def test_mark_static_halves_default_marks_halves(self):
        """By default, ``torch.cuda.localize`` marks each per-domain
        half of every localized weight/bias with
        ``mark_static_address``.  Cudagraph_trees then knows the halves'
        data pointers are stable across iters and can skip the per-iter
        copy it would otherwise emit for non-static inputs.

        Implementation note: the mark has to be applied *after*
        ``swap_tensors``.  ``nn.Parameter(_LocalizedTensor)`` detach()es
        its input, which rebuilds the halves in the detach handler as
        fresh Python objects (same storage).
        Marking pre-Parameter would silently get dropped, hence this
        test.
        """
        m = _OneLinear(64, 128, bias=True).cuda()
        with torch.inference_mode():
            torch.cuda.localize(m)  # default: mark_static_halves=True
        w = m.fc.weight
        b = m.fc.bias
        self.assertEqual(
            getattr(w._half0, "_dynamo_static_input_type", None),
            "unguarded",
        )
        self.assertEqual(
            getattr(w._half1, "_dynamo_static_input_type", None),
            "unguarded",
        )
        self.assertEqual(
            getattr(b._half0, "_dynamo_static_input_type", None),
            "unguarded",
        )
        self.assertEqual(
            getattr(b._half1, "_dynamo_static_input_type", None),
            "unguarded",
        )

    @_requires_green_contexts
    def test_mark_static_halves_false_leaves_halves_unmarked(self):
        """``mark_static_halves=False`` must leave the halves unmarked."""
        m = _OneLinear(64, 128, bias=True).cuda()
        with torch.inference_mode():
            torch.cuda.localize(m, mark_static_halves=False)
        w = m.fc.weight
        b = m.fc.bias
        self.assertIsNone(getattr(w._half0, "_dynamo_static_input_type", None))
        self.assertIsNone(getattr(w._half1, "_dynamo_static_input_type", None))
        self.assertIsNone(getattr(b._half0, "_dynamo_static_input_type", None))
        self.assertIsNone(getattr(b._half1, "_dynamo_static_input_type", None))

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


class TestConcatMemPool(TestCase):
    hw_classification = HardwareClassification.CUDA

    @inductor_config.patch({"triton.cudagraphs": False, "force_disable_caches": True})
    @parametrize(
        "placement", ["default", "same", "to_default", "from_default", "different"]
    )
    def test_cat_pool_placement(self, device, placement):
        from torch._inductor.utils import run_and_get_code

        torch._dynamo.reset()
        pool = torch.cuda.MemPool()
        other_pool = torch.cuda.MemPool()
        src_pool = None if placement in ("default", "from_default") else pool
        dst_pool = {
            "default": None,
            "same": pool,
            "to_default": None,
            "from_default": pool,
            "different": other_pool,
        }[placement]

        def fn(x, w0, w1):
            with (
                torch.cuda.use_mem_pool(src_pool)
                if src_pool is not None
                else contextlib.nullcontext()
            ):
                y0 = x @ w0
                y1 = x @ w1
            with (
                torch.cuda.use_mem_pool(dst_pool)
                if dst_pool is not None
                else contextlib.nullcontext()
            ):
                return torch.cat((y0, y1), dim=-1)

        x = torch.randn(64, 128, device=device)
        w0 = torch.randn(128, 256, device=device)
        w1 = torch.randn(128, 256, device=device)
        expected = fn(x, w0, w1)
        actual, codes = run_and_get_code(torch.compile(fn, fullgraph=True), x, w0, w1)
        self.assertEqual(actual, expected)
        code = "\n".join(codes)
        allocations = len(re.findall(r" = empty_strided_cuda\(", code))
        copies = len(re.findall(r"^\s+triton_poi_\w+\.run\(", code, re.MULTILINE))
        self.assertEqual(allocations, 1)
        self.assertEqual(copies, 0)

    @_requires_green_contexts
    @inductor_config.patch({"triton.cudagraphs": False, "force_disable_caches": True})
    @parametrize("bias", [False, True])
    @parametrize("backend", ["ATEN", "TRITON"])
    def test_localized_cat_preserves_copies(self, device, bias, backend):
        from torch._inductor.utils import run_and_get_code
        from torch.testing._internal.common_cuda import tf32_off

        torch._dynamo.reset()
        model = nn.Linear(128, 512, bias=bias, device=device).eval()
        x = torch.randn(64, 128, device=device)
        with torch.inference_mode(), tf32_off():
            expected = model(x)
            torch.cuda.localize(model)
            with inductor_config.patch(
                max_autotune=backend == "TRITON", max_autotune_gemm_backends=backend
            ):
                compiled = torch.compile(model, fullgraph=True)
                actual, codes = run_and_get_code(compiled, x)
        self.assertEqual(actual, expected)
        code = "\n".join(codes)
        self.assertEqual(len(re.findall(r" = empty_strided_cuda\(", code)), 3)
        copies = re.findall(r"^\s+triton_poi_\w+\.run\(", code, re.MULTILINE)
        self.assertEqual(len(copies), 2)
        self.assertEqual(code.count("with torch.cuda.use_mem_pool("), 2)


instantiate_device_type_tests(TestConcatMemPool, globals(), only_for="cuda")


class TestLocalizationCudagraphs(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def _assert_localized_replay(self, device_index):
        from torch._inductor.cudagraph_trees import ExecutionState, get_manager

        manager = get_manager(device_index, create_if_none_exists=False)
        self.assertIsNotNone(manager)
        self.assertEqual(manager.path_state, ExecutionState.EXECUTION)
        self.assertTrue(manager.external_pools)

    @_requires_green_contexts
    @torch.inference_mode()
    @parametrize("case", ("fused_qkv", "bf16_linear"))
    def test_localized_replay_numerics(self, device, case):
        torch.manual_seed(0)
        if case == "fused_qkv":
            model = _FusedQKV(64, 4, 16).to(device).eval()
            dtype, extra_args = torch.float32, (2, 8)
        else:
            model = nn.Linear(64, 128, bias=False, device=device, dtype=torch.bfloat16)
            dtype, extra_args = torch.bfloat16, ()
        inputs = [torch.randn(16, 64, device=device, dtype=dtype) for _ in range(3)]
        expected = [model(x, *extra_args) for x in inputs]
        torch.cuda.localize(model)
        compiled = torch.compile(model, fullgraph=True, mode="reduce-overhead")
        for x, ref in zip(inputs, expected):
            torch.compiler.cudagraph_mark_step_begin()
            self.assertEqual(compiled(x, *extra_args), ref, rtol=1e-2, atol=1e-2)
        self._assert_localized_replay(inputs[-1].device.index)

    @_requires_green_contexts
    @torch.inference_mode()
    @inductor_config.patch({"triton.slow_path_cudagraph_asserts": True})
    @parametrize("out_features", (128, 256))
    def test_models_share_graph_pools_by_domain(self, device, out_features):
        from torch._inductor.cudagraph_trees import get_manager

        a = nn.Linear(128, 128, device=device)
        b = nn.Linear(128, out_features, device=device)
        inputs = [torch.randn(8, 128, device=device) for _ in range(8)]
        refs = [(a if i % 2 == 0 else b)(x) for i, x in enumerate(inputs)]
        torch.cuda.localize(a)
        torch.cuda.localize(b)
        fa = torch.compile(a, mode="reduce-overhead", fullgraph=True)
        fb = torch.compile(b, mode="reduce-overhead", fullgraph=True)
        # With matching shapes, the first capture can use a different model
        # from warmup even though they share the compiled callable.
        for i, (x, ref) in enumerate(zip(inputs, refs)):
            torch.compiler.cudagraph_mark_step_begin()
            fn = fa if i % 2 == 0 else fb
            self.assertEqual(fn(x), ref, rtol=1e-4, atol=1e-5)
        index = inputs[0].device.index
        self._assert_localized_replay(index)
        manager = get_manager(index, create_if_none_exists=False)
        self.assertEqual(set(manager.external_pools), {0, 1})
        for domain, pool in manager.external_pools.items():
            pa = a.weight._pools.mempools[domain]
            pb = b.weight._pools.mempools[domain]
            self.assertIsNot(pa, pb)
            self.assertIs(pa.cudagraph_pool, pool)
            self.assertIs(pb.cudagraph_pool, pool)

    @_requires_green_contexts
    @torch.inference_mode()
    def test_localized_non_current_device(self, device):
        if torch.cuda.device_count() < 2:
            self.skipTest("requires a second CUDA device")
        model = nn.Linear(128, 128, device=device)
        inputs = [torch.randn(8, 128, device=device) for _ in range(4)]
        refs = [model(x) for x in inputs]
        torch.cuda.localize(model)
        with torch.cuda.device(1 if inputs[0].device.index == 0 else 0):
            # TODO: Also verify CUDA graph replay once non-current device capture works.
            # https://github.com/pytorch/pytorch/issues/209871
            compiled = torch.compile(model, mode="reduce-overhead", fullgraph=True)
            for x, ref in zip(inputs, refs):
                torch.compiler.cudagraph_mark_step_begin()
                self.assertEqual(compiled(x), ref, rtol=1e-4, atol=1e-5)

    @_requires_green_contexts
    @torch.inference_mode()
    @parametrize("compiled", (False, True))
    def test_different_caller_streams(self, device, compiled):
        model = nn.Linear(8, 8, bias=False, device=device)
        model.weight.fill_(1)
        x1 = torch.ones(4, 8, device=device)
        x2 = torch.zeros_like(x1)
        torch.cuda.localize(model)
        fn = (
            torch.compile(model, fullgraph=True, options={"triton.cudagraphs": False})
            if compiled
            else model
        )
        first, second = torch.cuda.Stream(), torch.cuda.Stream()
        first.wait_stream(torch.cuda.current_stream())
        # Warm up allocations so the test exercises buffer reuse.
        with torch.cuda.stream(first):
            fn(x1)
        torch.cuda.synchronize()
        # Delay cat so the second call can overwrite the first branch's output.
        delay = int(50 * get_cycles_per_ms())
        with torch.cuda.stream(model.weight._streams[1]):
            torch.cuda._sleep(delay)
        with torch.cuda.stream(first):
            out = fn(x1)
        with torch.cuda.stream(second):
            fn(x2)
        torch.cuda.synchronize()
        self.assertEqual(out, torch.full_like(out, 8))

    @_requires_green_contexts
    @torch.inference_mode()
    @parametrize(
        "caller",
        ("eager", "no_cudagraphs", "cudagraph_skip", "uncaptured_size", "aot_eager"),
    )
    def test_call_concurrent_with_replay(self, device, caller):
        # A localized call that does not replay a CUDA graph must not get the
        # blocks a concurrent replay on another stream writes to.
        model = nn.Linear(8, 8, bias=False, device=device)
        model.weight.fill_(1)
        x1 = torch.ones(4, 8, device=device)
        x2 = torch.zeros_like(x1)
        torch.cuda.localize(model)
        graphed = torch.compile(model, mode="reduce-overhead", fullgraph=True)
        # Under reduce-overhead, a dynamic graph is either skipped by cudagraphs
        # or, for a size not in cudagraph_capture_sizes, run without capture.
        fn = {
            "eager": model,
            "no_cudagraphs": torch.compile(
                model, fullgraph=True, options={"triton.cudagraphs": False}
            ),
            "cudagraph_skip": torch.compile(
                lambda x: model(x), mode="reduce-overhead", dynamic=True
            ),
            "uncaptured_size": torch.compile(
                lambda x: model(x), mode="reduce-overhead", dynamic=True
            ),
            "aot_eager": torch.compile(model, backend="aot_eager"),
        }[caller]
        config = {
            "triton.cudagraph_skip_dynamic_graphs": caller == "cudagraph_skip",
            # TODO: Re-enable partitioning for cudagraph_skip once Inductor
            # binds side streams in the partitioned wrapper.
            # https://github.com/pytorch/pytorch/issues/206053
            # Minimal repro: https://github.com/pytorch/pytorch/issues/206053#issuecomment-7764724681
            "graph_partition": caller != "cudagraph_skip",
            "triton.cudagraph_capture_sizes": (
                (None, 6) if caller == "uncaptured_size" else None
            ),
        }
        replay_stream, call_stream = torch.cuda.Stream(), torch.cuda.Stream()
        replay_stream.wait_stream(torch.cuda.current_stream())
        call_stream.wait_stream(torch.cuda.current_stream())
        with inductor_config.patch(config):
            with torch.cuda.stream(replay_stream):
                for _ in range(3):
                    torch.compiler.cudagraph_mark_step_begin()
                    graphed(x2)
            with torch.cuda.stream(call_stream):
                for _ in range(3):
                    fn(x1)
            torch.cuda.synchronize()
            # Delay the call's cat past a replay on another stream: the replay
            # must not write to the call's branch outputs.
            delay = int(50 * get_cycles_per_ms())
            with torch.cuda.stream(model.weight._streams[1]):
                torch.cuda._sleep(2 * delay)
            with torch.cuda.stream(call_stream):
                out = fn(x1)
            with torch.cuda.stream(replay_stream):
                torch.cuda._sleep(delay)
                torch.compiler.cudagraph_mark_step_begin()
                replayed = graphed(x2)
            torch.cuda.synchronize()
        self.assertEqual(out, torch.full_like(out, 8))
        self.assertEqual(replayed, torch.zeros_like(replayed))
        self._assert_localized_replay(x1.device.index)

    @_requires_green_contexts
    @torch.inference_mode()
    @inductor_config.patch("triton.slow_path_cudagraph_asserts", True)
    def test_localize_after_replay(self, device):
        from torch._inductor.cudagraph_trees import get_container

        x = torch.randn(8, 256, device=device)
        a = nn.Linear(256, 256, device=device)
        ref_a = a(x)
        torch.cuda.localize(a)
        compiled_a = torch.compile(a, mode="reduce-overhead", fullgraph=True)
        for _ in range(3):
            compiled_a(x)

        b = nn.Linear(256, 256, device=device)
        ref_b = b(x)
        torch.cuda.localize(b)
        h = torch.compile(torch.sin, mode="reduce-overhead", fullgraph=True)
        h(x)

        c = nn.Linear(256, 256, device=device)
        ref_c = c(x)
        torch.cuda.localize(c)
        self.assertEqual(a(x), ref_a)
        self.assertEqual(b(x), ref_b)
        self.assertEqual(c(x), ref_c)
        manager = get_container(x.device.index).tree_manager
        self.assertIsNotNone(manager)
        self.assertGreater(manager.debug_checkpointing_counter, 0)

    @torch.inference_mode()
    def test_rejects_cached_workspace(self, device):
        model = nn.Linear(8, 8, device=device)
        with mock.patch.dict(os.environ, TORCH_CUBLAS_WORKSPACE_CACHE="1"):
            with self.assertRaisesRegex(RuntimeError, "TORCH_CUBLAS_WORKSPACE_CACHE"):
                torch.cuda.localize(model)
        for param in model.parameters():
            self.assertIs(type(param), nn.Parameter)


instantiate_device_type_tests(TestLocalizationCudagraphs, globals(), only_for="cuda")


class TestLocalizationAllocatorMeta(TestCase):
    """Per-branch matmul outputs (and any pointwise tail duplicates) are
    routed into the matching locality-domain mempool.  These tests pin
    three layers of that contract:

    * the localized dispatch stamps ``meta['custom']['mempool']`` on
      every per-branch FX node, paired by branch with the existing
      ``stream`` index;
    * the inductor wrapper consumes that meta and emits
      ``with torch.cuda.use_mem_pool(...)`` around the matching
      scheduler node's allocations;
    * non-localized compiles still produce single-pool allocations.
    """

    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    @_requires_green_contexts
    def test_localized_branch_and_join_metadata(self):
        model = _OneLinear(64, 128).cuda().eval()
        x = torch.randn(16, 64, device="cuda")
        with torch.inference_mode():
            torch.cuda.localize(model)
        gm = _capture_localized_aot(model, x)

        num_domains = torch.cuda.green_contexts.get_num_locality_domains(x.device.index)
        aten = torch.ops.aten
        matmuls = [
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.target in (aten.mm.default, aten.addmm.default)
        ]
        self.assertEqual(len(matmuls), num_domains)
        streams, pools = set(), set()
        for node in matmuls:
            meta = node.meta.get("custom", {})
            self.assertIs(meta.get("localization"), True)
            self.assertIsNotNone(
                meta.get("stream"), f"{node} is missing stream metadata"
            )
            self.assertIsNotNone(
                meta.get("mempool"), f"{node} is missing pool metadata"
            )
            streams.add(meta["stream"])
            pools.add(meta["mempool"])
        self.assertEqual(len(streams), num_domains)
        self.assertEqual(len(pools), num_domains)

        cats = gm.graph.find_nodes(op="call_function", target=aten.cat.default)
        self.assertTrue(cats, "expected a cat joining the localized branches")
        for node in cats:
            meta = node.meta.get("custom", {})
            self.assertTrue(
                {"localization", "stream", "mempool"}.isdisjoint(meta),
                f"{node} unexpectedly carries branch metadata: {meta}",
            )

    @_requires_green_contexts
    def test_non_localized_compile_has_no_use_mem_pool_wrap(self):
        """A baseline (non-localized) compile of the same kind of model
        must NOT contain any ``use_mem_pool`` wrap.  This is the
        non-localized-user-code invariant the mempool path commits to."""
        from torch._inductor.utils import run_and_get_code

        model = _LinearThen(4096, 4096, torch.relu).cuda().eval().to(torch.bfloat16)
        x = torch.randn(16, 4096, dtype=torch.bfloat16, device="cuda")
        with torch.inference_mode():
            _, codes = run_and_get_code(torch.compile(model, fullgraph=True), x)

        self.assertTrue(codes, "no codegen captured from compile")
        self.assertNotIn("use_mem_pool", "\n\n".join(codes))

    @_requires_green_contexts
    def test_localized_allocations_and_numerics(self):
        from torch._inductor.utils import run_and_get_code

        torch.manual_seed(0)
        model = _LinearThen(4096, 4096, torch.relu).cuda().eval().to(torch.bfloat16)
        x = torch.randn(16, 4096, dtype=torch.bfloat16, device="cuda")
        with torch.inference_mode():
            expected = model(x)
            torch.cuda.localize(model)
            actual, codes = run_and_get_code(torch.compile(model, fullgraph=True), x)
        self.assertEqual(actual, expected, rtol=1e-2, atol=1e-2)
        self.assertTrue(codes, "no codegen captured from compile")

        pool_lookups, pools_with_allocations = set(), set()
        for code in codes:
            for node in ast.walk(ast.parse(code)):
                if not isinstance(node, ast.With):
                    continue
                for context in (item.context_expr for item in node.items):
                    if not isinstance(context, ast.Call):
                        continue
                    if ast.unparse(context.func) != "torch.cuda.use_mem_pool":
                        continue
                    self.assertTrue(context.args, "expected a runtime pool lookup")
                    lookup = ast.unparse(context.args[0])
                    self.assertRegex(lookup, r"^get_external_object_by_index\(\d+\)$")
                    keywords = [ast.unparse(keyword) for keyword in context.keywords]
                    self.assertIn(f"device={x.device.index}", keywords)
                    pool_lookups.add(lookup)
                    if any(
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == "empty_strided_cuda"
                        for statement in node.body
                        for call in ast.walk(statement)
                    ):
                        pools_with_allocations.add(lookup)

        num_domains = torch.cuda.green_contexts.get_num_locality_domains(x.device.index)
        self.assertEqual(len(pool_lookups), num_domains)
        self.assertEqual(pools_with_allocations, pool_lookups)

    @_requires_green_contexts
    def test_compiled_numerics_match_eager_triton_fused(self):
        """Use max_autotune_gemm_backends="TRITON" so the matmul lowers to a
        Triton template instead of extern_kernels.mm, and on a workload
        (Linear -> GELU -> Linear) that gives the template a fusible
        epilogue.  The default-backend numerics path is already covered
        above; this exercises the Triton-template path for the same
        localized forward."""
        torch.manual_seed(0)
        eager_model = _LinearGELULinear(64, 64, 32).cuda().eval().to(torch.bfloat16)
        loc_model = _LinearGELULinear(64, 64, 32).cuda().eval().to(torch.bfloat16)
        loc_model.load_state_dict(eager_model.state_dict())
        with torch.inference_mode():
            torch.cuda.localize(loc_model)

        x = torch.randn(16, 64, dtype=torch.bfloat16, device="cuda")
        with inductor_config.patch(
            {
                "max_autotune_gemm": True,
                "max_autotune_gemm_backends": "TRITON",
            }
        ):
            with torch.inference_mode():
                ref = eager_model(x)
                opt = torch.compile(loc_model, fullgraph=True)
                out = opt(x)
                torch.cuda.synchronize()
        self.assertEqual(out, ref, rtol=1e-2, atol=1e-2)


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
