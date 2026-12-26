# Owner(s): ["module: sdpa"]
import math
import os
import unittest
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from itertools import accumulate, pairwise
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.attention.varlen as varlen_attention
import torch.nn.functional as F
from torch.nn.attention import (
    activate_flash_attention_impl,
    restore_flash_attention_impl,
    sdpa_kernel,
    SDPBackend,
)
from torch.nn.attention.varlen import AuxRequest, varlen_attn, varlen_attn_out
from torch.testing._internal.common_cuda import (
    IS_SM90,
    PLATFORM_SUPPORTS_CK_SDPA,
    PLATFORM_SUPPORTS_CUDNN_ATTENTION,
    PLATFORM_SUPPORTS_FLASH_ATTENTION,
    SM100OrLater,
    SM120OrLater,
    SM90OrLater,
)
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_nn import NNTestCase
from torch.testing._internal.common_utils import (
    decorateIf,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    setSdpaBackendsToDefaultFinally,
    skipIfRocm,
    TEST_WITH_ROCM,
)
from torch.utils._python_dispatch import TorchDispatchMode


@contextmanager
def use_fa3():
    try:
        activate_flash_attention_impl("FA3")
    except (ModuleNotFoundError, RuntimeError) as err:
        raise unittest.SkipTest(
            "FA3 backend not available (flash_attn_interface missing)"
        ) from err
    try:
        yield
    finally:
        restore_flash_attention_impl()


@contextmanager
def use_fa4():
    try:
        activate_flash_attention_impl("FA4")
    except (ModuleNotFoundError, RuntimeError) as err:
        raise unittest.SkipTest("FA4 backend not available") from err
    try:
        yield
    finally:
        restore_flash_attention_impl()


@contextmanager
def _use_backend(backend):
    """Pin the SDPA backend so each parametrization exercises what it names."""
    if backend == "cudnn":
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            yield
        return
    activate_impl = {"fa2": nullcontext, "fa3": use_fa3, "fa4": use_fa4}[backend]
    with activate_impl(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        yield


_skip_cudnn_varlen_unsupported = decorateIf(
    unittest.skip("cuDNN varlen attention is not supported on this device"),
    lambda p: not PLATFORM_SUPPORTS_CUDNN_ATTENTION
    or not varlen_attention._should_use_cudnn(torch.device(p["device"]).index),
)


def _check_cudnn_varlen_supported(device):
    if not PLATFORM_SUPPORTS_CUDNN_ATTENTION:
        raise unittest.SkipTest("cuDNN Attention is not supported on this system")
    cudnn_version = torch.backends.cudnn.version()
    if cudnn_version is None or cudnn_version < 91800:
        raise unittest.SkipTest("cuDNN 9.18.0.64 is needed for correct support")

    device_index = torch.device(device).index
    if device_index is None:
        device_index = torch.cuda.current_device()
    if not varlen_attention._should_use_cudnn(device_index):
        raise unittest.SkipTest(
            "cuDNN varlen attention is not supported on this device"
        )


def _make_causal_varlen_inputs(
    device: str | torch.device, *, requires_grad: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = 256
    q = torch.randn(
        seq_len,
        2,
        64,
        device=device,
        dtype=torch.bfloat16,
        requires_grad=requires_grad,
    )
    k = torch.randn_like(q, requires_grad=requires_grad)
    v = torch.randn_like(q, requires_grad=requires_grad)
    cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
    return q, k, v, cu_seq


@contextmanager
def _use_cudnn_varlen(_should_use_cudnn, device):
    if _should_use_cudnn:
        _check_cudnn_varlen_supported(device)

    with patch.object(
        varlen_attention, "_should_use_cudnn", return_value=_should_use_cudnn
    ):
        yield


def _varlen_backends(*, include_fa4_paged_kv: bool) -> list[str]:
    fa4_supported = (
        SM100OrLater if include_fa4_paged_kv else SM90OrLater
    ) and torch.cuda.get_device_capability()[0] in (9, 10)
    return ["fa2"] + (["fa3"] if IS_SM90 else []) + (["fa4"] if fa4_supported else [])


VarlenShape = namedtuple(
    "VarlenShape",
    ["batch_size", "max_seq_len", "embed_dim", "num_heads", "num_kv_heads"],
    defaults=[None],
)


class OpLoggingMode(TorchDispatchMode):
    """Logging mode that captures all dispatched operations"""

    def __init__(self):
        self.called_ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        op_name = str(func)
        self.called_ops.append(op_name)
        return func(*args, **(kwargs or {}))


class AttentionBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        device: torch.device,
        dtype: torch.dtype,
        num_kv_heads: int | None = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(
            embed_dim,
            num_heads * self.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.kv_proj = nn.Linear(
            embed_dim,
            2 * self.num_kv_heads * self.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.out_proj = nn.Linear(
            embed_dim, embed_dim, bias=False, device=device, dtype=dtype
        )

    @property
    def enable_gqa(self):
        return self.num_kv_heads != self.num_heads

    def get_varlen_qkv(
        self,
        x_packed: torch.Tensor,
    ):
        q = self.q_proj(x_packed).view(-1, self.num_heads, self.head_dim)
        kv = self.kv_proj(x_packed).view(-1, 2, self.num_kv_heads, self.head_dim)
        k, v = kv[:, 0], kv[:, 1]
        return q, k, v

    def forward_varlen(
        self,
        x_packed: torch.Tensor,
        cu_seq: torch.Tensor,
        max_len: int,
        scale: float | None = None,
        window_size: tuple[int, int] = (-1, -1),
    ):
        q, k, v = self.get_varlen_qkv(x_packed)

        attn_out = varlen_attn(
            q,
            k,
            v,
            cu_seq,
            cu_seq,
            max_len,
            max_len,
            scale=scale,
            window_size=window_size,
            enable_gqa=self.enable_gqa,
        )
        attn_out = attn_out.view(-1, self.embed_dim)

        return self.out_proj(attn_out)

    def forward_sdpa(
        self,
        x_padded: torch.Tensor,
        seq_lengths: torch.Tensor,
        scale: float | None = None,
        window_size: tuple[int, int] = (-1, -1),
    ):
        batch_size, seq_len, _ = x_padded.shape

        q = self.q_proj(x_padded)
        kv = self.kv_proj(x_padded)
        k, v = kv.view(batch_size, seq_len, 2, self.num_kv_heads, self.head_dim).unbind(
            dim=2
        )

        padding_mask = (
            torch.arange(seq_len, device=x_padded.device)[None, :]
            < seq_lengths[:, None]
        )

        attn_mask = padding_mask[:, None, None, :].expand(
            batch_size, self.num_heads, seq_len, seq_len
        )

        if window_size == (-1, 0):
            causal_mask = torch.tril(
                torch.ones(seq_len, seq_len, device=x_padded.device, dtype=torch.bool)
            )
            # Combine: attention allowed where BOTH padding is valid AND causal constraint is met
            attn_mask = attn_mask & causal_mask[None, None, :, :]

        if window_size[0] >= 0 or window_size[1] >= 0:
            window_mask = torch.zeros(
                seq_len, seq_len, dtype=torch.bool, device=x_padded.device
            )
            for i in range(seq_len):
                start = i - window_size[0] if window_size[0] >= 0 else 0
                end = i + window_size[1] + 1 if window_size[1] >= 0 else seq_len
                start = max(start, 0)
                end = min(end, seq_len)
                window_mask[i, start:end] = True
            attn_mask = attn_mask & window_mask[None, None, :, :]

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(
            1, 2
        )
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(
            1, 2
        )

        # Don't pass is_causal since we already incorporated it into attn_mask.
        if self.enable_gqa:
            # Force math backend for GQA
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    scale=scale,
                    enable_gqa=True,
                )
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                scale=scale,
            )

        attn_out = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.embed_dim)
        )

        return self.out_proj(attn_out)


def pack_sequences(seqs, device):
    x_packed = torch.cat(seqs, dim=0)
    seq_lens = torch.tensor([len(s) for s in seqs], device=device)
    cu_seq = torch.zeros(len(seqs) + 1, device=device, dtype=torch.int32)
    cu_seq[1:] = seq_lens.cumsum(0)
    max_len = seq_lens.max().item()

    return x_packed, cu_seq, max_len


def make_cu_seq(lengths: list[int], device) -> torch.Tensor:
    """int32 offsets ``[0, l0, l0 + l1, ...]`` of sequences with the given lengths."""
    return torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)


def decode_attention_reference(q, k, v, q_lens, kv_lens, dtype):
    """Output ``(T_q, H, D)`` and LSE ``(H, T_q)`` of attention for sequences of at most
    one query token over contiguous varlen KV, per sequence with the math SDPA backend
    in ``dtype``. A one-token query is the last position, so causal masking would
    mask nothing."""
    group = q.size(1) // k.size(1)
    outs, lses = [], []
    for q_seq, k_seq, v_seq in zip(q.split(q_lens), k.split(kv_lens), v.split(kv_lens)):
        if q_seq.numel() == 0:
            continue
        q_seq, k_seq, v_seq = (
            x.to(dtype).transpose(0, 1) for x in (q_seq, k_seq, v_seq)
        )
        with sdpa_kernel(SDPBackend.MATH):
            out = F.scaled_dot_product_attention(q_seq, k_seq, v_seq, enable_gqa=True)
        outs.append(out.transpose(0, 1))
        scores = q_seq @ k_seq.repeat_interleave(group, dim=0).transpose(1, 2)
        lses.append((scores * q.size(-1) ** -0.5).logsumexp(-1))
    return torch.cat(outs), torch.cat(lses, dim=1)


def decode_golden(q, k, v, q_lens, kv_lens, dtype):
    """fp64 golden output and LSE from decode_attention_reference, and the error bound
    for a ``dtype`` kernel: 5x the math backend's error in ``dtype``, as _check_equal
    in test_transformers.py does."""
    golden_out, golden_lse = decode_attention_reference(
        q, k, v, q_lens, kv_lens, torch.float64
    )
    reference_out, _ = decode_attention_reference(q, k, v, q_lens, kv_lens, dtype)
    threshold = max(1e-5, 5 * (reference_out - golden_out).abs().max().item())
    return golden_out, golden_lse, threshold


DecodeKV = namedtuple(
    "DecodeKV",
    ["k", "v", "cu_seq_k", "max_k", "kwargs", "k_contiguous", "v_contiguous"],
)


def make_decode_kv(
    kv_lens, num_kv_heads, head_dim, *, paged, device, dtype, page_size=256
):
    """Random KV for sequences of the given lengths: contiguous, or a page pool with one
    randomly placed row of pages per sequence. ``kwargs`` holds ``seqused_k`` and
    ``block_table`` for paged KV; ``k_contiguous`` and ``v_contiguous`` hold each
    sequence's KV in order, for references."""
    batch_size = len(kv_lens)
    if not paged:
        k = torch.randn(
            sum(kv_lens), num_kv_heads, head_dim, device=device, dtype=dtype
        )
        v = torch.randn_like(k)
        return DecodeKV(k, v, make_cu_seq(kv_lens, device), max(kv_lens), {}, k, v)
    pages_per_seq = (max(kv_lens) + page_size - 1) // page_size
    max_k = pages_per_seq * page_size
    k = torch.randn(
        batch_size * pages_per_seq,
        page_size,
        num_kv_heads,
        head_dim,
        device=device,
        dtype=dtype,
    )
    v = torch.randn_like(k)
    block_table = torch.randperm(
        batch_size * pages_per_seq, device=device, dtype=torch.int32
    ).view(batch_size, pages_per_seq)
    # FA2 needs cu_seq_k for paged KV: each sequence spans its whole page row.
    cu_seq_k = torch.arange(
        0, (batch_size + 1) * max_k, max_k, device=device, dtype=torch.int32
    )
    kwargs = {
        "seqused_k": torch.tensor(kv_lens, device=device, dtype=torch.int32),
        "block_table": block_table,
    }
    k_contiguous, v_contiguous = (
        torch.cat(
            [
                pages[:length]
                for pages, length in zip(
                    gather_paged_cache(cache, block_table), kv_lens
                )
            ]
        )
        for cache in (k, v)
    )
    return DecodeKV(k, v, cu_seq_k, max_k, kwargs, k_contiguous, v_contiguous)


def _make_packed_attention_inputs(
    device, dtype, seq_lens, num_heads_q, num_heads_kv, head_dim=64
):
    q = torch.randn(sum(seq_lens), num_heads_q, head_dim, device=device, dtype=dtype)
    k = torch.randn(sum(seq_lens), num_heads_kv, head_dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    cu_seq = torch.tensor([0, *accumulate(seq_lens)], device=device, dtype=torch.int32)
    return q, k, v, cu_seq, max(seq_lens)


def _reference_varlen_attention(q, k, v, cu_seq, is_causal):
    """Per-sequence attention returning out (T, Hq, D) and lse (Hq, T)."""
    group = q.size(1) // k.size(1)
    k, v = (t.repeat_interleave(group, dim=1) for t in (k, v))
    outs, lses = [], []
    for start, end in pairwise(cu_seq.tolist()):
        scores = torch.einsum("qhd,khd->hqk", q[start:end], k[start:end])
        scores = scores * q.size(-1) ** -0.5
        if is_causal:
            mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        lse = scores.logsumexp(-1)
        probs = (scores - lse.unsqueeze(-1)).exp()
        outs.append(torch.einsum("hqk,khd->qhd", probs, v[start:end]))
        lses.append(lse)
    return torch.cat(outs), torch.cat(lses, dim=-1)


def _sink_rescale_loss(out, lse, sink):
    """GPT-OSS attention-sink rescale, whose loss depends on lse."""
    rescale = torch.sigmoid(lse - sink.unsqueeze(-1)).T.unsqueeze(-1)
    return (out * rescale).float().square().sum()


def _assert_sink_rescale_grads_match_reference(
    test, grads, q, k, v, sink, cu_seq, is_causal
):
    """Compare (dq, dk, dv, dsink) with an fp32 reference by relative L2 error.

    dsink comes from autograd outside the attention backward; dq, dk, and dv are the
    gradients that exercise the lse gradient.
    """
    leaves = [t.detach().float().requires_grad_() for t in (q, k, v)]
    sink_leaf = sink.detach().clone().requires_grad_()
    out, lse = _reference_varlen_attention(*leaves, cu_seq, is_causal)
    ref_grads = torch.autograd.grad(
        _sink_rescale_loss(out, lse, sink_leaf), (*leaves, sink_leaf)
    )
    for name, got, ref in zip(("dq", "dk", "dv", "dsink"), grads, ref_grads):
        error = ((got.float() - ref).norm() / ref.norm()).item()
        test.assertLessEqual(error, 1e-2, f"{name}: relative L2 error {error:.2e}")


def gather_paged_cache(cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
    """Gather a logical batched KV cache from a physical page pool."""
    page_size, num_heads, head_dim = cache.shape[1:]
    index = block_table.flatten().long().view(-1, 1, 1, 1)
    index = index.expand(-1, page_size, num_heads, head_dim)
    return cache.gather(0, index).view(block_table.size(0), -1, num_heads, head_dim)


def split_paged_kv_cache(
    key: torch.Tensor, value: torch.Tensor, block_table: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose test cache pages as power-of-two sub-pages for cuDNN."""
    page_size = key.size(1)
    sub_page_size = page_size & -page_size
    if sub_page_size == page_size:
        return key, value, block_table
    factor = page_size // sub_page_size
    sub_page_table = (
        block_table.unsqueeze(-1) * factor
        + torch.arange(factor, device=block_table.device, dtype=block_table.dtype)
    ).flatten(1)
    return (
        key.view(-1, sub_page_size, key.size(2), key.size(3)),
        value.view(-1, sub_page_size, value.size(2), value.size(3)),
        sub_page_table,
    )


def create_variable_length_batch(
    shape: VarlenShape,
    device: torch.device,
    dtype: torch.dtype,
    seq_lengths: list[int] | None = None,
):
    if seq_lengths is None:
        seq_lengths = []
        for _ in range(shape.batch_size):
            length = torch.randint(1, shape.max_seq_len // 64 + 1, (1,)).item() * 64
            seq_lengths.append(min(length, shape.max_seq_len))
    elif len(seq_lengths) != shape.batch_size:
        raise ValueError("seq_lengths must have one entry per batch element")

    sequences_fp32 = [
        torch.randn(seq_len, shape.embed_dim, device=device, dtype=torch.float32)
        for seq_len in seq_lengths
    ]

    x_packed_fp32, cu_seq, max_len = pack_sequences(sequences_fp32, device)
    seq_lengths = torch.tensor(seq_lengths, device=device)

    x_padded_fp32 = torch.zeros(
        shape.batch_size, max_len, shape.embed_dim, device=device, dtype=torch.float32
    )
    start_idx = 0
    for i, seq_len in enumerate(seq_lengths):
        end_idx = start_idx + seq_len
        x_padded_fp32[i, :seq_len] = x_packed_fp32[start_idx:end_idx]
        start_idx = end_idx

    x_packed = x_packed_fp32.detach().clone().to(dtype).requires_grad_(True)
    x_padded = x_padded_fp32.detach().clone().to(dtype).requires_grad_(True)
    x_padded_ref = x_padded_fp32.detach().clone().requires_grad_(True)

    return {
        "seq_lengths": seq_lengths,
        "cu_seq": cu_seq,
        "x_packed": x_packed,
        "x_padded": x_padded,
        "x_padded_ref": x_padded_ref,
        "max_len": max_len,
    }


class TestVarlenAttentionDevice(NNTestCase):
    # varlen_attn validates the scale and resolves a backend before dispatching
    # any kernel, so these checks hold on every device.
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("scale", [0.0, -0.125, float("nan")])
    def test_varlen_invalid_scale(self, device, scale):
        q, k, v, cu_seq = _make_causal_varlen_inputs(device)
        seq_len = q.size(0)

        with self.assertRaisesRegex(ValueError, "scale must be greater than 0"):
            varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len, scale=scale)

        with self.assertRaisesRegex(ValueError, "scale must be greater than 0"):
            varlen_attn_out(
                torch.empty_like(q),
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                seq_len,
                seq_len,
                scale=scale,
            )

    def test_sdpa_kernel_backend_errors(self, device):
        """Report an unusable backend selection instead of silently falling back."""
        q, k, v, cu_seq = _make_causal_varlen_inputs(device)
        seq_len = q.size(0)

        with (
            sdpa_kernel(SDPBackend.MATH),
            self.assertRaisesRegex(RuntimeError, "No viable backend"),
        ):
            varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len)

        with (
            sdpa_kernel(SDPBackend.MATH),
            self.assertRaisesRegex(RuntimeError, "No viable backend"),
        ):
            varlen_attn_out(
                torch.empty_like(q), q, k, v, cu_seq, cu_seq, seq_len, seq_len
            )

    @parametrize("compile", [False, True])
    def test_lse_gradient_backend_priority(self, device, compile):
        """FA4 takes a differentiable lse unless the user set a backend priority."""
        q, k, v, cu_seq = _make_causal_varlen_inputs(device, requires_grad=True)
        args = (q, k, v, cu_seq, cu_seq, q.size(0), [-1, 0])

        def select_default(x):
            return x + varlen_attention._select_backend(*args, return_lse=True)

        def select_cudnn_first(x):
            order = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]
            with sdpa_kernel(order, set_priority=True):
                return x + varlen_attention._select_backend(*args, return_lse=True)

        # Backend selection happens before dispatch, so this needs neither FA4 nor cuDNN.
        with (
            patch(
                "torch.nn.attention._registry._FLASH_ATTENTION_ACTIVE", ("FA4", None)
            ),
            patch.object(
                varlen_attention, "_cudnn_rejection_reasons", new=lambda *_args: []
            ),
            patch.object(torch._C, "_is_cudnn_sdp_deprioritized", return_value=False),
        ):
            for select, expected in (
                (select_default, SDPBackend.FLASH_ATTENTION),
                (select_cudnn_first, SDPBackend.CUDNN_ATTENTION),
            ):
                torch._dynamo.reset()
                fn = (
                    torch.compile(select, backend="eager", fullgraph=True)
                    if compile
                    else select
                )
                backend = fn(torch.zeros((), device=device)).item()
                self.assertEqual(backend, expected.value)


@instantiate_parametrized_tests
class TestVarlenAttentionGeneric(NNTestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("deprioritized", [False, True])
    def test_cudnn_deprioritized_env(self, deprioritized):
        # The variable is read once per process, so check it in a fresh process.
        code = "from torch.nn.attention import varlen; print(varlen._get_sdp_priority_order()[0])"
        env = os.environ | {"TORCH_CUDNN_SDPA_DEPRIORITIZED": str(int(deprioritized))}
        stdout, stderr = self.run_process_no_exception(code, env=env)
        expected = (
            SDPBackend.FLASH_ATTENTION if deprioritized else SDPBackend.CUDNN_ATTENTION
        )
        self.assertEqual(stdout.decode().strip(), str(expected.value), stderr.decode())


class _VarlenVsSdpaMixin:
    # Shared by the flash and the cuDNN test class, which cannot inherit from
    # each other: each would then run the other's tests.

    def _test_varlen_vs_sdpa(
        self,
        device,
        dtype,
        scale,
        window_size,
        backend,
        enable_gqa,
        _should_use_cudnn=False,
        sdpa_backend=None,
    ):
        if TEST_WITH_ROCM:
            torch.backends.cuda.preferred_rocm_fa_library(sdpa_backend)

        torch.manual_seed(42)

        num_heads = 16
        num_kv_heads = 4 if enable_gqa else num_heads
        shape = VarlenShape(
            batch_size=4,
            max_seq_len=1024,
            embed_dim=1024,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
        )

        seq_lengths = [256, 192, 128, 64] if _should_use_cudnn else None
        batch_data = create_variable_length_batch(
            shape, device, dtype, seq_lengths=seq_lengths
        )
        seq_lengths = batch_data["seq_lengths"]
        cu_seq = batch_data["cu_seq"]
        max_len = batch_data["max_len"]
        x_packed = batch_data["x_packed"]
        x_padded = batch_data["x_padded"]
        x_padded_ref = batch_data["x_padded_ref"]

        golden_attention_block = AttentionBlock(
            shape.embed_dim,
            shape.num_heads,
            device,
            torch.float32,
            num_kv_heads=num_kv_heads,
        )
        attention_block = AttentionBlock(
            shape.embed_dim,
            shape.num_heads,
            device,
            dtype,
            num_kv_heads=num_kv_heads,
        )
        with torch.no_grad():
            attention_block.q_proj.weight.copy_(
                golden_attention_block.q_proj.weight.to(dtype)
            )
            attention_block.kv_proj.weight.copy_(
                golden_attention_block.kv_proj.weight.to(dtype)
            )
            attention_block.out_proj.weight.copy_(
                golden_attention_block.out_proj.weight.to(dtype)
            )

        forward_context = (
            patch.object(
                torch.ops.aten,
                "_cudnn_attention_forward",
                wraps=torch.ops.aten._cudnn_attention_forward,
            )
            if _should_use_cudnn
            else nullcontext()
        )
        with (
            _use_backend(backend),
            _use_cudnn_varlen(_should_use_cudnn, device),
            forward_context as cudnn_forward,
        ):
            varlen_output = attention_block.forward_varlen(
                x_packed,
                cu_seq,
                max_len,
                scale=scale,
                window_size=window_size,
            )
        sdpa_output = attention_block.forward_sdpa(
            x_padded,
            seq_lengths,
            scale=scale,
            window_size=window_size,
        )
        golden_sdpa_output = golden_attention_block.forward_sdpa(
            x_padded_ref,
            seq_lengths,
            scale=scale,
            window_size=window_size,
        )

        if _should_use_cudnn and cudnn_forward.call_count == 0:
            raise AssertionError(
                "cuDNN varlen attention forward should have been called"
            )

        start_idx = 0
        for i, seq_len in enumerate(seq_lengths):
            end_idx = start_idx + seq_len

            varlen_seq = varlen_output[start_idx:end_idx]
            sdpa_seq = sdpa_output[i, :seq_len]
            golden_seq = golden_sdpa_output[i, :seq_len]

            fwd_atol = 2 * (golden_seq + 0.3 - 0.3 - golden_seq).abs().max().item()

            varlen_error = (varlen_seq - golden_seq.to(dtype)).abs().max().item()
            sdpa_error = (sdpa_seq - golden_seq.to(dtype)).abs().max().item()

            self.assertLessEqual(
                varlen_error,
                2 * sdpa_error + fwd_atol,
            )

            start_idx = end_idx

        grad_out = torch.randn_like(varlen_output)
        sdpa_grad_out = torch.zeros_like(sdpa_output)
        golden_sdpa_grad_out = torch.zeros(
            shape.batch_size,
            max_len,
            shape.embed_dim,
            device=device,
            dtype=torch.float32,
        )
        start_idx = 0
        for i, seq_len in enumerate(seq_lengths):
            end_idx = start_idx + seq_len
            sdpa_grad_out[i, :seq_len] = grad_out[start_idx:end_idx]
            golden_sdpa_grad_out[i, :seq_len] = grad_out[start_idx:end_idx].to(
                torch.float32
            )
            start_idx = end_idx

        backward_context = (
            patch.object(
                torch.ops.aten,
                "_cudnn_attention_backward",
                wraps=torch.ops.aten._cudnn_attention_backward,
            )
            if _should_use_cudnn
            else nullcontext()
        )
        with (
            _use_backend(backend),
            _use_cudnn_varlen(_should_use_cudnn, device),
            backward_context as cudnn_backward,
        ):
            varlen_grad = torch.autograd.grad(
                outputs=varlen_output,
                inputs=x_packed,
                grad_outputs=grad_out,
            )[0]

        if _should_use_cudnn and cudnn_backward.call_count == 0:
            raise AssertionError(
                "cuDNN varlen attention backward should have been called"
            )

        sdpa_grad = torch.autograd.grad(
            outputs=sdpa_output,
            inputs=x_padded,
            grad_outputs=sdpa_grad_out,
        )[0]

        golden_sdpa_grad = torch.autograd.grad(
            outputs=golden_sdpa_output,
            inputs=x_padded_ref,
            grad_outputs=golden_sdpa_grad_out,
        )[0]

        start_idx = 0
        for i, seq_len in enumerate(seq_lengths):
            end_idx = start_idx + seq_len

            varlen_grad_seq = varlen_grad[start_idx:end_idx]
            sdpa_grad_seq = sdpa_grad[i, :seq_len]
            golden_grad_seq = golden_sdpa_grad[i, :seq_len]

            bwd_atol = (
                2 * (golden_grad_seq + 0.3 - 0.3 - golden_grad_seq).abs().max().item()
            )

            varlen_error = (
                (varlen_grad_seq - golden_grad_seq.to(dtype)).abs().max().item()
            )
            sdpa_error = (sdpa_grad_seq - golden_grad_seq.to(dtype)).abs().max().item()

            self.assertLessEqual(
                varlen_error,
                2 * sdpa_error + bwd_atol,
            )

            start_idx = end_idx


class TestVarlenAttentionCUDA(_VarlenVsSdpaMixin, NNTestCase):
    # NOTE: These tests exercise the flash backends, which every accelerator can in
    # principle provide, but they stay CUDA-specific for now: the backend matrix is
    # spelled in terms of FA2/FA3/FA4 and SM capabilities, and only CUDA has a varlen
    # flash kernel behind aten::_flash_attention_forward. Reclassifying this as
    # ACCELERATOR needs the planned Capability mechanism, through which each backend
    # reports the flash implementations it supports.
    # test_varlen_lse_is_differentiable, test_varlen_lse_gradient_requires_fa4,
    # test_varlen_lse_gradient_prefers_fa4, and test_batch_invariance also use cuDNN:
    # they compare flash against cuDNN rather than being cuDNN-specific, so they stay
    # here while both classes are CUDA-only. That cuDNN use has to be split off before
    # this class can go ACCELERATOR.
    hw_classification = HardwareClassification.CUDA

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize(
        "sdpa_backend",
        ["aotriton", "ck"] if PLATFORM_SUPPORTS_CK_SDPA else ["aotriton"],
    )
    @parametrize(
        "backend",
        _varlen_backends(include_fa4_paged_kv=False),
    )
    def test_basic_functionality(self, device, dtype, backend, sdpa_backend=None):
        if TEST_WITH_ROCM:
            torch.backends.cuda.preferred_rocm_fa_library(sdpa_backend)

        torch.manual_seed(42)

        shape = VarlenShape(batch_size=2, max_seq_len=512, embed_dim=1024, num_heads=16)

        attention_block = AttentionBlock(
            shape.embed_dim, shape.num_heads, device, dtype
        )

        total_tokens = shape.batch_size * shape.max_seq_len
        x_packed = torch.randn(
            total_tokens,
            shape.embed_dim,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        cu_seq = torch.tensor(
            [0, shape.max_seq_len, total_tokens], device=device, dtype=torch.int32
        )

        with _use_backend(backend):
            output = attention_block.forward_varlen(x_packed, cu_seq, shape.max_seq_len)

            self.assertEqual(output.shape, (total_tokens, shape.embed_dim))
            self.assertEqual(output.device, torch.device(device))
            self.assertEqual(output.dtype, dtype)

            # varlen_attn_out should produce the same result and write into the buffer
            with torch.no_grad():
                q, k, v = attention_block.get_varlen_qkv(x_packed)
                expected = varlen_attn(
                    q, k, v, cu_seq, cu_seq, shape.max_seq_len, shape.max_seq_len
                )
                out_buf = torch.empty_like(expected)
                actual = varlen_attn_out(
                    out_buf,
                    q,
                    k,
                    v,
                    cu_seq,
                    cu_seq,
                    shape.max_seq_len,
                    shape.max_seq_len,
                )
                self.assertEqual(actual.data_ptr(), out_buf.data_ptr())
                # The allocating path may use cuDNN while the out path uses Flash.
                self.assertEqual(
                    out_buf,
                    expected,
                    atol=5e-4 if dtype is torch.bfloat16 else 1e-4,
                    rtol=0.016 if dtype is torch.bfloat16 else 0.001,
                )

            varlen_grad_out = torch.ones_like(output)

            varlen_grad = torch.autograd.grad(
                outputs=output,
                inputs=x_packed,
                grad_outputs=varlen_grad_out,
                retain_graph=True,
                create_graph=False,
                allow_unused=False,
            )[0]

            self.assertIsNotNone(varlen_grad)
            self.assertEqual(varlen_grad.shape, x_packed.shape)
            self.assertEqual(varlen_grad.dtype, x_packed.dtype)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize(
        "sdpa_backend",
        ["aotriton", "ck"] if PLATFORM_SUPPORTS_CK_SDPA else ["aotriton"],
    )
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_custom_op_compliance(self, device, dtype, sdpa_backend=None):
        if TEST_WITH_ROCM:
            torch.backends.cuda.preferred_rocm_fa_library(sdpa_backend)
        torch.manual_seed(42)

        shape = VarlenShape(batch_size=2, max_seq_len=512, embed_dim=1024, num_heads=16)

        attention_block = AttentionBlock(
            shape.embed_dim, shape.num_heads, device, dtype
        )

        total_tokens = shape.batch_size * shape.max_seq_len
        x_packed = torch.randn(
            total_tokens,
            shape.embed_dim,
            device=device,
            dtype=dtype,
        )
        cu_seq = torch.tensor(
            [0, shape.max_seq_len, total_tokens], device=device, dtype=torch.int32
        )

        q, k, v = attention_block.get_varlen_qkv(x_packed)

        torch.library.opcheck(
            torch.ops.torch_attn._varlen_attn,
            (q, k, v, cu_seq, cu_seq, shape.max_seq_len, shape.max_seq_len, False),
        )

        out, lse, rng_state = torch.ops.torch_attn._varlen_attn(
            q, k, v, cu_seq, cu_seq, shape.max_seq_len, shape.max_seq_len, False
        )
        grad_out = torch.randn_like(out)

        # we don't support double backward
        # skipping test_autograd_registration, test_aot_dispatch_dynamic, test_aot_dispatch_static
        torch.library.opcheck(
            torch.ops.torch_attn._varlen_attn_backward,
            (
                grad_out,
                q,
                k,
                v,
                out,
                lse,
                cu_seq,
                cu_seq,
                shape.max_seq_len,
                shape.max_seq_len,
                False,
                rng_state,
                None,
                None,
                SDPBackend.FLASH_ATTENTION.value,
            ),
            test_utils=["test_schema", "test_faketensor"],
        )

        # opcheck for _varlen_attn_out (no backward)
        out_buf = torch.empty_like(q)
        torch.library.opcheck(
            torch.ops.torch_attn._varlen_attn_out,
            (
                out_buf,
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                shape.max_seq_len,
                shape.max_seq_len,
                False,
            ),
            test_utils=["test_schema", "test_faketensor"],
        )

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize(
        "sdpa_backend",
        ["aotriton", "ck"] if PLATFORM_SUPPORTS_CK_SDPA else ["aotriton"],
    )
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_custom_op_registration(self, device, dtype, sdpa_backend=None):
        if TEST_WITH_ROCM:
            torch.backends.cuda.preferred_rocm_fa_library(sdpa_backend)
        torch.manual_seed(42)

        shape = VarlenShape(batch_size=2, max_seq_len=512, embed_dim=1024, num_heads=16)

        attention_block = AttentionBlock(
            shape.embed_dim, shape.num_heads, device, dtype
        )

        total_tokens = shape.batch_size * shape.max_seq_len
        x_packed = torch.randn(
            total_tokens,
            shape.embed_dim,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        cu_seq = torch.tensor(
            [0, shape.max_seq_len, total_tokens], device=device, dtype=torch.int32
        )

        compiled_forward = torch.compile(
            attention_block.forward_varlen, backend="eager"
        )
        with OpLoggingMode() as mode:
            output = compiled_forward(x_packed, cu_seq, shape.max_seq_len)

            varlen_grad_out = torch.ones_like(output)
            _ = torch.autograd.grad(
                outputs=output,
                inputs=x_packed,
                grad_outputs=varlen_grad_out,
                retain_graph=True,
                create_graph=False,
                allow_unused=False,
            )[0]

        called_ops = mode.called_ops

        custom_ops_called = any(
            "torch_attn._varlen_attn" in op for op in called_ops
        ) and any("torch_attn._varlen_attn_backward" in op for op in called_ops)
        if not custom_ops_called:
            raise AssertionError("custom varlen attention ops should have been called")

        # Also verify _varlen_attn_out dispatches correctly under compile
        q, k, v = attention_block.get_varlen_qkv(x_packed.detach())

        def run_varlen_out(q, k, v, cu_seq, max_len):
            out_buf = torch.empty_like(q)
            varlen_attn_out(out_buf, q, k, v, cu_seq, cu_seq, max_len, max_len)
            return out_buf

        compiled_out = torch.compile(run_varlen_out, backend="eager")
        with OpLoggingMode() as out_mode:
            compiled_out(q, k, v, cu_seq, shape.max_seq_len)

        if not any("torch_attn._varlen_attn_out" in op for op in out_mode.called_ops):
            raise AssertionError("custom _varlen_attn_out op should have been called")

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize(
        "sdpa_backend",
        ["aotriton", "ck"] if PLATFORM_SUPPORTS_CK_SDPA else ["aotriton"],
    )
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("scale", [None, 0.1])
    @parametrize(
        "window_size",
        [
            (-1, -1),
            (-1, 0),
            (4, 0),
            (-1, 4),
            (0, 0),
            (1, 0),
            (0, 1),
            (0, -1),
            (4, 4),
            (8, 2),
            (1025, 1025),
        ],
    )
    @parametrize(
        "backend",
        _varlen_backends(include_fa4_paged_kv=False),
    )
    @parametrize("enable_gqa", [False, True])
    def test_varlen_vs_sdpa(
        self, device, dtype, scale, window_size, backend, enable_gqa, sdpa_backend=None
    ):
        self._test_varlen_vs_sdpa(
            device,
            dtype,
            scale,
            window_size,
            backend,
            enable_gqa,
            _should_use_cudnn=False,
            sdpa_backend=sdpa_backend,
        )

    @unittest.skipUnless(
        "fa4" in _varlen_backends(include_fa4_paged_kv=False), "FA4 not supported"
    )
    @parametrize("is_causal", [False, True])
    @parametrize("dense", [False, True])
    def test_flash_attention_backward_grad_logsumexp(self, device, is_causal, dense):
        torch.manual_seed(0)
        seq_lens = [128, 128] if dense else [100, 77, 123]
        q, k, v, cu_seq, max_len = _make_packed_attention_inputs(
            device, torch.bfloat16, seq_lens, num_heads_q=4, num_heads_kv=2
        )
        # Near typical lse values, so the rescale (and grad_lse) is far from saturated.
        sink = (torch.randn(q.size(1), device=device) + 4).requires_grad_()
        if dense:
            # Equal-length sequences as a (B, S, H, D) batch with lse (B, H, S).
            batch = len(seq_lens)
            inputs = [t.view(batch, max_len, *t.shape[1:]) for t in (q, k, v)]
            cu_seq_arg = None
        else:
            inputs, cu_seq_arg = [q, k, v], cu_seq
        flash_args = (cu_seq_arg, cu_seq_arg, max_len, max_len, 0.0, is_causal)

        with _use_backend("fa4"):
            out, lse, *_ = torch.ops.aten._flash_attention_forward(
                *inputs, *flash_args, False
            )
            out, lse = (t.detach().requires_grad_() for t in (out, lse))
            packed_out = out.flatten(0, 1) if dense else out
            packed_lse = lse.transpose(0, 1).flatten(1) if dense else lse
            grad_out, grad_lse, dsink = torch.autograd.grad(
                _sink_rescale_loss(packed_out, packed_lse, sink), (out, lse, sink)
            )
            rng_state = torch.zeros(2, dtype=torch.uint64, device=device)
            grads = torch.ops.aten._flash_attention_backward(
                grad_out,
                *inputs,
                out,
                lse,
                *flash_args,
                rng_state,
                torch.empty(0, device=device),
                grad_logsumexp=grad_lse,
            )

        dq, dk, dv = (g.flatten(0, 1) if dense else g for g in grads)
        _assert_sink_rescale_grads_match_reference(
            self, (dq, dk, dv, dsink), q, k, v, sink, cu_seq, is_causal
        )

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @parametrize(
        "backend",
        [b for b in _varlen_backends(include_fa4_paged_kv=False) if b != "fa4"],
    )
    def test_flash_attention_backward_grad_logsumexp_requires_fa4(
        self, device, backend
    ):
        q, k, v, cu_seq = _make_causal_varlen_inputs(device)
        seq_len = q.size(0)
        flash_args = (cu_seq, cu_seq, seq_len, seq_len, 0.0, True)
        with _use_backend(backend):
            out, lse, *_ = torch.ops.aten._flash_attention_forward(
                q, k, v, *flash_args, False
            )
            backward_args = (
                torch.randn_like(out),
                q,
                k,
                v,
                out,
                lse,
                *flash_args,
                torch.zeros(2, dtype=torch.uint64, device=device),
                torch.empty(0, device=device),
            )
            torch.ops.aten._flash_attention_backward(*backward_args)
            message = "not supported on ROCm" if TEST_WITH_ROCM else "requires the FA4"
            with self.assertRaisesRegex(NotImplementedError, message):
                torch.ops.aten._flash_attention_backward(
                    *backward_args, grad_logsumexp=torch.zeros_like(lse)
                )

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @parametrize("backend", [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION])
    @decorateIf(
        unittest.skip("cuDNN varlen attention is not supported on this device"),
        lambda p: p["backend"] == SDPBackend.CUDNN_ATTENTION
        and (
            not PLATFORM_SUPPORTS_CUDNN_ATTENTION
            or not varlen_attention._should_use_cudnn(torch.device(p["device"]).index)
        ),
    )
    def test_varlen_lse_is_differentiable(self, device, backend):
        if backend == SDPBackend.CUDNN_ATTENTION:
            _check_cudnn_varlen_supported(device)
        q, k, v, cu_seq = _make_causal_varlen_inputs(device, requires_grad=True)
        seq_len = q.size(0)

        with sdpa_kernel(backend):
            out, lse = varlen_attn(
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                seq_len,
                seq_len,
                window_size=(-1, 0),
                return_aux=AuxRequest(lse=True),
            )

        self.assertTrue(out.requires_grad)
        self.assertTrue(lse.requires_grad)
        torch.autograd.grad(out.sum(), (q, k, v))

    @unittest.skipUnless(
        "fa4" in _varlen_backends(include_fa4_paged_kv=False), "FA4 not supported"
    )
    @parametrize("is_causal", [False, True])
    @parametrize("compile", [False, True])
    def test_varlen_lse_gradient(self, device, is_causal, compile):
        torch.manual_seed(0)
        q, k, v, cu_seq, max_len = _make_packed_attention_inputs(
            device, torch.bfloat16, [100, 77, 123], num_heads_q=4, num_heads_kv=2
        )
        q, k, v = (t.requires_grad_() for t in (q, k, v))
        sink = (torch.randn(q.size(1), device=device) + 4).requires_grad_()

        def attention_with_sink(q, k, v, sink):
            out, lse = varlen_attn(
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                max_len,
                max_len,
                window_size=(-1, 0) if is_causal else (-1, -1),
                enable_gqa=True,
                return_aux=AuxRequest(lse=True),
            )
            return _sink_rescale_loss(out, lse, sink)

        fn = (
            torch.compile(attention_with_sink, fullgraph=True)
            if compile
            else attention_with_sink
        )
        with _use_backend("fa4"):
            grads = torch.autograd.grad(fn(q, k, v, sink), (q, k, v, sink))

        _assert_sink_rescale_grads_match_reference(
            self, grads, q, k, v, sink, cu_seq, is_causal
        )

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @parametrize("backend", ["fa2", "cudnn"])
    @parametrize("compile", [False, True])
    @decorateIf(
        unittest.skip("cuDNN varlen attention is not supported on this device"),
        lambda p: p["backend"] == "cudnn"
        and (
            not PLATFORM_SUPPORTS_CUDNN_ATTENTION
            or not varlen_attention._should_use_cudnn(torch.device(p["device"]).index)
        ),
    )
    def test_varlen_lse_gradient_requires_fa4(self, device, backend, compile):
        """Backends without a dLSE input accept an unused lse and reject its gradient."""
        torch.manual_seed(0)
        q, k, v, cu_seq, max_len = _make_packed_attention_inputs(
            device, torch.bfloat16, [160, 200], num_heads_q=2, num_heads_kv=2
        )
        q, k, v = (t.requires_grad_() for t in (q, k, v))

        def loss_fn(q, k, v, return_lse, use_lse):
            result = varlen_attn(
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                max_len,
                max_len,
                return_aux=AuxRequest(lse=return_lse),
            )
            out, lse = result if return_lse else (result, None)
            loss = out.float().square().sum()
            return loss + lse.sum() if use_lse else loss

        # Backend selection is baked into compiled graphs, so start each case fresh.
        torch._dynamo.reset()
        message = (
            "not supported by the cuDNN backend"
            if backend == "cudnn"
            else "requires the FA4 flash attention implementation"
        )
        fn = torch.compile(loss_fn, fullgraph=True) if compile else loss_fn
        with _use_backend(backend):
            expected = torch.autograd.grad(loss_fn(q, k, v, False, False), (q, k, v))
            grads = torch.autograd.grad(fn(q, k, v, True, False), (q, k, v))
            self.assertEqual(grads, expected)
            with self.assertRaisesRegex(NotImplementedError, message):
                torch.autograd.grad(fn(q, k, v, True, True), (q, k, v))
            if compile:
                # An unused lse returned from a compiled region gets a zero gradient,
                # which is rejected without a sync; detaching it in the region avoids it.
                def region(q, k, v, detach):
                    out, lse = varlen_attn(
                        q,
                        k,
                        v,
                        cu_seq,
                        cu_seq,
                        max_len,
                        max_len,
                        return_aux=AuxRequest(lse=True),
                    )
                    return out, lse.detach() if detach else lse

                region = torch.compile(region, fullgraph=True)
                out, _ = region(q, k, v, False)
                with self.assertRaisesRegex(NotImplementedError, message):
                    torch.autograd.grad(out.float().square().sum(), (q, k, v))
                out, _ = region(q, k, v, True)
                grads = torch.autograd.grad(out.float().square().sum(), (q, k, v))
                self.assertEqual(grads, expected)

    @unittest.skipUnless(
        "fa4" in _varlen_backends(include_fa4_paged_kv=False), "FA4 not supported"
    )
    def test_varlen_lse_gradient_prefers_fa4(self, device):
        """With FA4 active, default selection skips cuDNN for a differentiable lse."""
        _check_cudnn_varlen_supported(device)
        q, k, v, cu_seq, max_len = _make_packed_attention_inputs(
            device, torch.bfloat16, [256], num_heads_q=2, num_heads_kv=2
        )
        q.requires_grad_()

        def select(return_lse):
            return varlen_attention._select_backend(
                q, k, v, cu_seq, cu_seq, max_len, [-1, -1], return_lse=return_lse
            )

        self.assertEqual(select(True), SDPBackend.CUDNN_ATTENTION.value)
        with use_fa4():
            self.assertEqual(select(False), SDPBackend.CUDNN_ATTENTION.value)
            self.assertEqual(select(True), SDPBackend.FLASH_ATTENTION.value)
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                self.assertEqual(select(True), SDPBackend.CUDNN_ATTENTION.value)
            explicit = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]
            with sdpa_kernel(explicit, set_priority=True):
                self.assertEqual(select(True), SDPBackend.CUDNN_ATTENTION.value)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("num_splits", [1, None])
    @parametrize(
        "window_size",
        [
            (-1, -1),
            (-1, 0),
            (1025, 1025),
            (384, 0),  # edge case
        ],
    )
    @parametrize(
        "backend",
        ["fa2"]
        + (["fa3"] if IS_SM90 else [])
        + (["fa4"] if SM100OrLater and not SM120OrLater else [])
        + ["cudnn"],
    )
    @decorateIf(
        unittest.skip("cuDNN does not support this window_size or num_splits"),
        lambda p: p["backend"] == "cudnn"
        and (
            p["window_size"] not in ((-1, -1), (-1, 0)) or p["num_splits"] is not None
        ),
    )
    @decorateIf(
        unittest.skip("num_splits is not supported on ROCm"),
        lambda p: TEST_WITH_ROCM and p["num_splits"] is not None,
    )
    def test_batch_invariance(
        self, device, dtype, num_splits, window_size, backend, sdpa_backend=None
    ):
        use_cudnn = backend == "cudnn"
        if use_cudnn and (
            window_size not in ((-1, -1), (-1, 0)) or num_splits is not None
        ):
            self.skipTest("cuDNN does not support this window_size or num_splits")
        if TEST_WITH_ROCM:
            if num_splits is not None:
                self.skipTest("num_splits is not supported on ROCm")
            torch.backends.cuda.preferred_rocm_fa_library(sdpa_backend)
        torch.manual_seed(42)

        num_heads, head_dim = 2, 128
        target_seq_len = 512
        extra_seq_len = 1024

        target_q = torch.randn(
            target_seq_len, num_heads, head_dim, device=device, dtype=dtype
        )
        target_k = torch.randn(
            target_seq_len, num_heads, head_dim, device=device, dtype=dtype
        )
        target_v = torch.randn(
            target_seq_len, num_heads, head_dim, device=device, dtype=dtype
        )

        extra_q = torch.randn(
            extra_seq_len, num_heads, head_dim, device=device, dtype=dtype
        )
        extra_k = torch.randn(
            extra_seq_len, num_heads, head_dim, device=device, dtype=dtype
        )
        extra_v = torch.randn(
            extra_seq_len, num_heads, head_dim, device=device, dtype=dtype
        )

        cu_seq_solo = torch.tensor(
            [0, target_seq_len], device=device, dtype=torch.int32
        )
        cu_seq_batch = torch.tensor(
            [0, target_seq_len, target_seq_len + extra_seq_len],
            device=device,
            dtype=torch.int32,
        )

        all_q = torch.cat([target_q, extra_q], dim=0)
        all_k = torch.cat([target_k, extra_k], dim=0)
        all_v = torch.cat([target_v, extra_v], dim=0)

        forward_context = (
            patch.object(
                torch.ops.aten,
                "_cudnn_attention_forward",
                wraps=torch.ops.aten._cudnn_attention_forward,
            )
            if use_cudnn
            else nullcontext()
        )
        # cuDNN is batch invariant by default
        with (
            _use_backend(backend),
            _use_cudnn_varlen(use_cudnn, device),
            forward_context as cudnn_forward,
            torch.no_grad(),
        ):
            solo_output = varlen_attn(
                target_q,
                target_k,
                target_v,
                cu_seq_solo,
                cu_seq_solo,
                target_seq_len,
                target_seq_len,
                window_size=window_size,
                num_splits=num_splits,
            )

            batched_output = varlen_attn(
                all_q,
                all_k,
                all_v,
                cu_seq_batch,
                cu_seq_batch,
                extra_seq_len,
                extra_seq_len,
                window_size=window_size,
                num_splits=num_splits,
            )

            solo_out_buf = torch.empty_like(target_q)
            varlen_attn_out(
                solo_out_buf,
                target_q,
                target_k,
                target_v,
                cu_seq_solo,
                cu_seq_solo,
                target_seq_len,
                target_seq_len,
                window_size=window_size,
                num_splits=num_splits,
            )

            batched_out_buf = torch.empty_like(all_q)
            varlen_attn_out(
                batched_out_buf,
                all_q,
                all_k,
                all_v,
                cu_seq_batch,
                cu_seq_batch,
                extra_seq_len,
                extra_seq_len,
                window_size=window_size,
                num_splits=num_splits,
            )
            if num_splits == 1:
                self.assertEqual(solo_output, batched_output[:target_seq_len])
                self.assertEqual(solo_out_buf, batched_out_buf[:target_seq_len])
                self.assertEqual(solo_output, solo_out_buf)
            elif use_cudnn:
                self.assertEqual(solo_output, batched_output[:target_seq_len])
                self.assertEqual(solo_out_buf, batched_out_buf[:target_seq_len])
            else:
                if backend == "fa3":
                    self.assertNotEqual(solo_output, batched_output[:target_seq_len])
                    self.assertNotEqual(solo_out_buf, batched_out_buf[:target_seq_len])

        if use_cudnn and cudnn_forward.call_count == 0:
            raise AssertionError(
                "cuDNN varlen attention forward should have been called"
            )

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @decorateIf(
        unittest.expectedFailure,
        lambda params: params["backend"] != "fa2"
        and any(kv_len < 128 for kv_len in params["actual_kv_lens"]),
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize(
        "sdpa_backend",
        ["aotriton", "ck"] if PLATFORM_SUPPORTS_CK_SDPA else ["aotriton"],
    )
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize(
        "actual_kv_lens",
        [
            [32, 64, 96, 48],
            [1, 1, 1, 1],
            [128, 128, 128, 128],
            [1, 128, 1, 128],
            [127, 63, 33, 17],
        ],
    )
    @parametrize("backend", _varlen_backends(include_fa4_paged_kv=False))
    def test_seqused_k_kv_cache(
        self, device, dtype, actual_kv_lens, backend, sdpa_backend=None
    ):
        if TEST_WITH_ROCM:
            torch.backends.cuda.preferred_rocm_fa_library(sdpa_backend)

        torch.manual_seed(42)

        batch_size = 4
        num_heads = 8
        head_dim = 64
        cache_size = 128

        q_seqs = [
            torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)
            for _ in range(batch_size)
        ]
        q_packed, cu_seq_q, max_q = pack_sequences(q_seqs, device)

        k_seqs = [
            torch.randn(kv_len, num_heads, head_dim, device=device, dtype=dtype)
            for kv_len in actual_kv_lens
        ]
        v_seqs = [
            torch.randn(kv_len, num_heads, head_dim, device=device, dtype=dtype)
            for kv_len in actual_kv_lens
        ]

        k_cache_slots = []
        v_cache_slots = []
        for i in range(batch_size):
            k_slot = torch.full(
                (cache_size, num_heads, head_dim),
                float("nan"),
                device=device,
                dtype=dtype,
            )
            v_slot = torch.full(
                (cache_size, num_heads, head_dim),
                float("nan"),
                device=device,
                dtype=dtype,
            )
            k_slot[: actual_kv_lens[i]] = k_seqs[i]
            v_slot[: actual_kv_lens[i]] = v_seqs[i]
            k_cache_slots.append(k_slot)
            v_cache_slots.append(v_slot)

        k_cache_packed = torch.cat(k_cache_slots, dim=0)
        v_cache_packed = torch.cat(v_cache_slots, dim=0)
        cu_seq_k_cache = torch.arange(
            0,
            (batch_size + 1) * cache_size,
            cache_size,
            device=device,
            dtype=torch.int32,
        )
        seqused_k = torch.tensor(actual_kv_lens, device=device, dtype=torch.int32)

        with _use_backend(backend), torch.no_grad():
            output_cached = varlen_attn(
                q_packed,
                k_cache_packed,
                v_cache_packed,
                cu_seq_q,
                cu_seq_k_cache,
                max_q,
                cache_size,
                seqused_k=seqused_k,
            )

        k_real_packed, cu_seq_k_real, max_k_real = pack_sequences(k_seqs, device)
        v_real_packed = torch.cat(v_seqs, dim=0)

        with _use_backend(backend), torch.no_grad():
            output_reference = varlen_attn(
                q_packed,
                k_real_packed,
                v_real_packed,
                cu_seq_q,
                cu_seq_k_real,
                max_q,
                max_k_real,
            )

        self.assertFalse(output_cached.isnan().any())
        self.assertEqual(output_cached, output_reference)

        # varlen_attn_out with seqused_k should match
        with _use_backend(backend), torch.no_grad():
            out_buf = torch.empty_like(q_packed)
            output_out = varlen_attn_out(
                out_buf,
                q_packed,
                k_cache_packed,
                v_cache_packed,
                cu_seq_q,
                cu_seq_k_cache,
                max_q,
                cache_size,
                seqused_k=seqused_k,
            )
            self.assertEqual(output_out.data_ptr(), out_buf.data_ptr())
            self.assertEqual(out_buf, output_cached)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @unittest.skipIf(TEST_WITH_ROCM, "ROCm does not support block_table")
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("page_size", [32, 64, 128, 256])
    @parametrize("compile", [False, True])
    @parametrize(
        "actual_kv_lens",
        [
            [32, 64, 96, 48],
            [1, 1, 1, 1],
            [128, 128, 128, 128],
            [1, 128, 1, 128],
            [127, 63, 33, 17],
        ],
    )
    @parametrize(
        "backend",
        _varlen_backends(include_fa4_paged_kv=True),
    )
    @decorateIf(
        unittest.skip("FA2 paged KV requires page_size divisible by 256"),
        lambda p: p["backend"] == "fa2" and p["page_size"] % 256 != 0,
    )
    def test_block_table_kv_cache(
        self, device, dtype, page_size, compile, actual_kv_lens, backend
    ):
        if backend == "fa2" and page_size % 256 != 0:
            self.skipTest("FA2 paged KV requires page_size divisible by 256")

        # varlen_attn lives in a Dynamo skipfile, so torch.compile wraps it onto
        # the process-global wrap_inline "inner" frame - the same code object the
        # fa3/fa4 aten-op compile below uses. Compiling this whole matrix in one
        # process accumulates recompiles on that shared cache until it hits
        # recompile_limit; the non-fullgraph aten-op compile then pins "inner" to
        # RUN_ONLY, and a later fullgraph compile silently finds no compiled
        # frames. Reset per parametrization so each stays independent.
        torch._dynamo.reset()

        torch.manual_seed(42)

        batch_size = 4
        num_heads = 8
        head_dim = 64
        max_kv = max(actual_kv_lens)
        max_pages_per_seq = (max_kv + page_size - 1) // page_size
        cache_size = max_pages_per_seq * page_size
        total_pages = batch_size * max_pages_per_seq

        q_seqs = [
            torch.randn(1, num_heads, head_dim, device=device, dtype=dtype)
            for _ in range(batch_size)
        ]
        q_packed, cu_seq_q, max_q = pack_sequences(q_seqs, device)

        k_pages = torch.randn(
            total_pages, page_size, num_heads, head_dim, device=device, dtype=dtype
        )
        v_pages = torch.randn(
            total_pages, page_size, num_heads, head_dim, device=device, dtype=dtype
        )
        block_table = torch.randperm(
            total_pages, device=device, dtype=torch.int32
        ).view(batch_size, max_pages_per_seq)
        seqused_k = torch.tensor(actual_kv_lens, device=device, dtype=torch.int32)

        k_gathered = gather_paged_cache(k_pages, block_table)
        v_gathered = gather_paged_cache(v_pages, block_table)
        k_seqs = [k_gathered[i, : actual_kv_lens[i]] for i in range(batch_size)]
        v_seqs = [v_gathered[i, : actual_kv_lens[i]] for i in range(batch_size)]

        k_real_packed, cu_seq_k_real, max_k_real = pack_sequences(k_seqs, device)
        v_real_packed = torch.cat(v_seqs, dim=0)

        attn_fn = torch.compile(varlen_attn, fullgraph=True) if compile else varlen_attn

        # Reference: no block_table
        with _use_backend(backend), torch.no_grad():
            output_reference = varlen_attn(
                q_packed,
                k_real_packed,
                v_real_packed,
                cu_seq_q,
                cu_seq_k_real,
                max_q,
                max_k_real,
            )

        cu_seq_k = torch.arange(
            0,
            (batch_size + 1) * cache_size,
            cache_size,
            device=device,
            dtype=torch.int32,
        )

        # FA2 requires cu_seq_k for paged KV; FA3/FA4 pass None
        cu_seq_k_paged = cu_seq_k if backend == "fa2" else None

        with _use_backend(backend), torch.no_grad():
            output_paged = attn_fn(
                q_packed,
                k_pages,
                v_pages,
                cu_seq_q,
                cu_seq_k_paged,
                max_q,
                cache_size,
                seqused_k=seqused_k,
                block_table=block_table,
            )

        self.assertEqual(output_paged, output_reference)

        # varlen_attn_out with paged KV cache should match
        with _use_backend(backend), torch.no_grad():
            out_buf = torch.empty_like(q_packed)
            output_out = varlen_attn_out(
                out_buf,
                q_packed,
                k_pages,
                v_pages,
                cu_seq_q,
                cu_seq_k_paged,
                max_q,
                cache_size,
                seqused_k=seqused_k,
                block_table=block_table,
            )
            self.assertEqual(output_out.data_ptr(), out_buf.data_ptr())
            self.assertEqual(out_buf, output_paged)

        # compile the lower level aten op (FA3 only, will cause graph break)
        if compile and backend != "fa2":
            compiled_aten_op = torch.compile(
                torch.ops.aten._flash_attention_forward_no_dropout_inplace
            )
            with _use_backend(backend), torch.no_grad():
                out_buf = torch.empty_like(q_packed)
                compiled_aten_op(
                    out_buf,
                    q_packed,
                    k_pages,
                    v_pages,
                    cu_seq_q,
                    None,
                    max_q,
                    cache_size,
                    0.0,
                    False,
                    False,
                    seqused_k=seqused_k,
                    block_table=block_table,
                )
            self.assertEqual(out_buf, output_reference)

        # With num_splits=1, paged and contiguous must be bit-identical
        if backend == "fa2":
            with _use_backend(backend), torch.no_grad():
                ref_num_splits = varlen_attn(
                    q_packed,
                    k_real_packed,
                    v_real_packed,
                    cu_seq_q,
                    cu_seq_k_real,
                    max_q,
                    max_k_real,
                    num_splits=1,
                )
                paged_num_splits = varlen_attn(
                    q_packed,
                    k_pages,
                    v_pages,
                    cu_seq_q,
                    cu_seq_k_paged,
                    max_q,
                    cache_size,
                    seqused_k=seqused_k,
                    block_table=block_table,
                    num_splits=1,
                )
            self.assertTrue(torch.equal(paged_num_splits, ref_num_splits))

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize(
        "backend",
        ["fa2"]
        + (["fa3"] if IS_SM90 else [])
        + (["fa4"] if SM100OrLater and not SM120OrLater else []),
    )
    def test_enable_gqa(self, device, dtype, backend):
        torch.manual_seed(42)

        head_dim = 64
        seq_len = 512
        num_heads_q, num_heads_k = 16, 4
        total_tokens = 2 * seq_len

        q = torch.randn(total_tokens, num_heads_q, head_dim, device=device, dtype=dtype)
        k = torch.randn(total_tokens, num_heads_k, head_dim, device=device, dtype=dtype)
        v = torch.randn(total_tokens, num_heads_k, head_dim, device=device, dtype=dtype)
        cu_seq = torch.tensor(
            [0, seq_len, total_tokens], device=device, dtype=torch.int32
        )

        with self.assertRaisesRegex(ValueError, "enable_gqa=True"):
            varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len)

        with self.assertRaisesRegex(ValueError, "enable_gqa=True"):
            varlen_attn_out(
                torch.empty_like(q), q, k, v, cu_seq, cu_seq, seq_len, seq_len
            )

        k_bad = torch.randn(total_tokens, 3, head_dim, device=device, dtype=dtype)
        v_bad = torch.randn(total_tokens, 3, head_dim, device=device, dtype=dtype)
        with self.assertRaisesRegex(ValueError, "multiple of kv heads"):
            varlen_attn(
                q, k_bad, v_bad, cu_seq, cu_seq, seq_len, seq_len, enable_gqa=True
            )

        with _use_backend(backend), torch.no_grad():
            out = varlen_attn(
                q, k, v, cu_seq, cu_seq, seq_len, seq_len, enable_gqa=True
            )
            out_buf = torch.empty_like(q)
            varlen_attn_out(
                out_buf, q, k, v, cu_seq, cu_seq, seq_len, seq_len, enable_gqa=True
            )
            self.assertEqual(out_buf, out)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @unittest.skipIf(TEST_WITH_ROCM, "Tests the CUDA FA2 kernels")
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("window_size", [(-1, -1), (-1, 0)])
    @parametrize("paged", [False, True])
    @parametrize("empty_sequence", [False, True])
    @parametrize("num_splits", [1, None])
    def test_fa2_gqa_decode_matches_mha(
        self, device, dtype, window_size, paged, empty_sequence, num_splits
    ):
        """FA2 packs a GQA call with one query token per sequence: the query heads of
        a KV head become one query. It packs both windows; calls with a sequence that
        has no query token stay unpacked. Either way varlen_attn_out must fill the
        caller's ``out``, and the output and LSE, like those of the same call with the
        KV heads repeated to MHA (never packed), must match an fp64 golden."""
        torch.manual_seed(42)
        num_heads, num_kv_heads, head_dim, page_size = 8, 2, 64, 256
        # 5 sequences against 4 query heads per KV head, so that the packed LSE layouts
        # (nheads_kv, ngroups, b) and (nheads_kv, b, ngroups) differ in shape.
        kv_lens = [300, 1, 520, 256, 77]
        q_lens = [1, 0, 1, 1, 1] if empty_sequence else [1, 1, 1, 1, 1]
        group = num_heads // num_kv_heads

        q = torch.randn(sum(q_lens), num_heads, head_dim, device=device, dtype=dtype)
        kv = make_decode_kv(
            kv_lens,
            num_kv_heads,
            head_dim,
            paged=paged,
            device=device,
            dtype=dtype,
            page_size=page_size,
        )

        def run(key, value, cu_seq_k, max_k, **kwargs):
            out = torch.full_like(q, float("nan"))
            with _use_backend("fa2"), torch.no_grad():
                _, lse = varlen_attn_out(
                    out,
                    q,
                    key,
                    value,
                    make_cu_seq(q_lens, device),
                    cu_seq_k,
                    1,
                    max_k,
                    window_size=window_size,
                    return_aux=AuxRequest(lse=True),
                    **kwargs,
                )
            return out, lse

        out_gqa, lse_gqa = run(
            kv.k,
            kv.v,
            kv.cu_seq_k,
            kv.max_k,
            enable_gqa=True,
            num_splits=num_splits,
            **kv.kwargs,
        )
        out_mha, lse_mha = run(
            kv.k_contiguous.repeat_interleave(group, dim=1),
            kv.v_contiguous.repeat_interleave(group, dim=1),
            make_cu_seq(kv_lens, device),
            max(kv_lens),
        )
        golden_out, golden_lse, threshold = decode_golden(
            q, kv.k_contiguous, kv.v_contiguous, q_lens, kv_lens, dtype
        )
        for out, lse in ((out_gqa, lse_gqa), (out_mha, lse_mha)):
            self.assertFalse(out.isnan().any())
            self.assertLessEqual((out - golden_out).abs().max().item(), threshold)
            self.assertEqual(lse.double(), golden_lse, atol=1e-4, rtol=1e-5)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @unittest.skipIf(TEST_WITH_ROCM, "Tests the CUDA FA2 kernels")
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("num_kv_heads", [8, 2])
    @parametrize("paged", [False, True])
    @parametrize("window_size", [(-1, -1), (-1, 0)])
    @parametrize("head_dim", [32, 64, 96, 128, 160, 192, 224, 256])
    def test_fa2_decode_batch_invariance(
        self, device, dtype, num_kv_heads, paged, window_size, head_dim
    ):
        """With num_splits=1, decode tokens get the same bits in a decode-only batch as
        next to a prefill. FA2 packs a decode-only GQA batch and runs it, if causal, on
        the split-KV kernel; a mixed batch runs unpacked on the standard kernel (split-KV
        with paged KV), so the KV tiles must match at every head dim. Head dim 128 is
        where the standard kernel's KV tile depends on causality (sm86/sm89)."""
        torch.manual_seed(42)
        num_heads = 8
        decode_kv_lens = [300, 1, 520]
        kv_lens = [*decode_kv_lens, 200]
        q_lens = [1, 1, 1, 200]
        num_decode = len(decode_kv_lens)
        q = torch.randn(sum(q_lens), num_heads, head_dim, device=device, dtype=dtype)
        kv = make_decode_kv(
            kv_lens, num_kv_heads, head_dim, paged=paged, device=device, dtype=dtype
        )

        def run(num_seqs):
            """Attention for the first ``num_seqs`` sequences."""
            cu_seq_q = make_cu_seq(q_lens[:num_seqs], device)
            cu_seq_k = kv.cu_seq_k[: num_seqs + 1]
            if paged:
                key, value, max_k = kv.k, kv.v, kv.max_k
                kwargs = {name: t[:num_seqs] for name, t in kv.kwargs.items()}
            else:
                key, value = kv.k[: cu_seq_k[-1]], kv.v[: cu_seq_k[-1]]
                max_k, kwargs = max(kv_lens[:num_seqs]), {}
            with _use_backend("fa2"), torch.no_grad():
                return varlen_attn(
                    q[: cu_seq_q[-1]],
                    key,
                    value,
                    cu_seq_q,
                    cu_seq_k,
                    max(q_lens[:num_seqs]),
                    max_k,
                    window_size=window_size,
                    enable_gqa=num_kv_heads < num_heads,
                    num_splits=1,
                    **kwargs,
                )

        decode_out = run(num_decode)
        mixed_out = run(len(kv_lens))
        self.assertEqual(mixed_out[:num_decode], decode_out, atol=0, rtol=0)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @unittest.skipIf(TEST_WITH_ROCM, "Tests the CUDA FA2 kernels")
    def test_fa2_paged_split_kv_writes_only_out(self, device):
        """Split-KV's combine kernel writes max_seqlen_q rows per sequence whatever
        cu_seqlens_q says. A paged call whose one sequence is shorter than max_seqlen_q
        must therefore not split, or it writes past ``out``."""
        torch.manual_seed(42)
        num_heads, head_dim, page_size, num_pages = 4, 64, 256, 4
        q_len, max_q, kv_len = 1, 4, num_pages * page_size
        # A finite sentinel: rows written from uninitialized split buffers can be NaN.
        sentinel = 3.0
        buffer = torch.full(
            (max_q, num_heads, head_dim),
            sentinel,
            device=device,
            dtype=torch.bfloat16,
        )
        out = buffer[:q_len]
        q = torch.randn_like(out)
        k = torch.randn(
            num_pages,
            page_size,
            num_heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        v = torch.randn_like(k)
        args = (
            q,
            k,
            v,
            make_cu_seq([q_len], device),
            make_cu_seq([kv_len], device),
            max_q,
            kv_len,
        )
        paged_kwargs = {
            "seqused_k": torch.tensor([kv_len], device=device, dtype=torch.int32),
            "block_table": torch.arange(
                num_pages, device=device, dtype=torch.int32
            ).view(1, num_pages),
        }
        with _use_backend("fa2"), torch.no_grad():
            varlen_attn_out(out, *args, num_splits=2, **paged_kwargs)
            expected = varlen_attn(*args, num_splits=1, **paged_kwargs)
        self.assertEqual(out, expected)
        self.assertEqual(
            buffer[q_len:], torch.full_like(buffer[q_len:], sentinel), atol=0, rtol=0
        )

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @unittest.skipIf(TEST_WITH_ROCM, "Tests the CUDA FA2 kernels")
    @parametrize("paged", [False, True])
    def test_fa2_causal_gqa_decode_honors_num_splits(self, device, paged):
        """Causal decode-only GQA takes the packed path, the only path on which FA2
        splits KV for several sequences. So num_splits=2 must change the reduction
        order (different bits from one split) and both must match an fp64 golden; an
        unpacked call would run one split whatever num_splits says."""
        torch.manual_seed(42)
        num_heads, num_kv_heads, head_dim = 8, 2, 64
        # Every sequence has KV in both splits (2 x 512 tokens at head dim 64).
        kv_lens = [600, 700, 520, 1000, 800]
        q_lens = [1] * len(kv_lens)
        q = torch.randn(
            len(kv_lens), num_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        kv = make_decode_kv(
            kv_lens,
            num_kv_heads,
            head_dim,
            paged=paged,
            device=device,
            dtype=torch.bfloat16,
        )
        with _use_backend("fa2"), torch.no_grad():
            one_split, two_splits = (
                varlen_attn(
                    q,
                    kv.k,
                    kv.v,
                    make_cu_seq(q_lens, device),
                    kv.cu_seq_k,
                    1,
                    kv.max_k,
                    window_size=(-1, 0),
                    enable_gqa=True,
                    num_splits=n,
                    **kv.kwargs,
                )
                for n in (1, 2)
            )
        self.assertFalse(torch.equal(one_split, two_splits))
        golden, _, threshold = decode_golden(
            q, kv.k_contiguous, kv.v_contiguous, q_lens, kv_lens, torch.bfloat16
        )
        for out in (one_split, two_splits):
            self.assertLessEqual((out - golden).abs().max().item(), threshold)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize(
        "q_len,k_len,window_size",
        [
            (1, 64, (8, 0)),  # pytorch/pytorch#203417 reproducer
            (16, 64, (32, 0)),
            (16, 64, (8, 4)),
            (16, 64, (-1, 0)),  # already bottom-right aligned
            # seqlen_q > seqlen_k + 1, where FA2's normalization changes the
            # mask; with a left bound the first rows see no key.
            (64, 16, (8, 48)),  # right >= max_seqlen_k becomes max_seqlen_k
            (64, 16, (8, -1)),  # unbounded right becomes max_seqlen_k
            (64, 16, (-1, 20)),  # right >= max_seqlen_k is dropped: no mask
        ],
    )
    def test_numeric_window_bottom_right(
        self, device, dtype, q_len, k_len, window_size
    ):
        # Numeric sliding windows follow flash-attention 2 (the CUDA build): both
        # edges are anchored at each sequence's bottom-right diagonal,
        # j - i = seqlen_k - seqlen_q, after FA2's host-side normalization in
        # flash_api.cpp. Rows whose window holds no key give zeros.
        # Covers the dense (_flash_attention_forward without cu_seqlens) and the
        # varlen path; the varlen batch mixes two different seqlen_k - seqlen_q.
        if TEST_WITH_ROCM:
            # CK does not support these windows; pin AOTriton.
            torch.backends.cuda.preferred_rocm_fa_library("aotriton")
        torch.manual_seed(0)
        H, D = 2, 64
        left, right = window_size

        def fa2_window(max_k):
            # A side >= max_seqlen_k is unbounded (-1); a lone unbounded side is
            # then replaced by max_seqlen_k. (-1, 0) is causal, which this
            # replacement reproduces as well.
            wl = -1 if left >= max_k else left
            wr = -1 if right >= max_k else right
            if wl < 0 and wr < 0:
                return None
            return (max_k if wl < 0 else wl, max_k if wr < 0 else wr)

        def ref_attn(q, k, v, max_k):
            # q: (sq, H, D), k/v: (sk, H, D), computed in fp32
            sq, sk = q.shape[0], k.shape[0]
            i = torch.arange(sq, device=q.device)[:, None]
            j = torch.arange(sk, device=q.device)[None, :]
            d = sk - sq
            mask = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
            window = fa2_window(max_k)
            if window is not None:
                wl, wr = window
                mask &= (j >= i + d - wl) & (j <= i + d + wr)
            qf, kf, vf = (t.float().transpose(0, 1) for t in (q, k, v))
            with sdpa_kernel(SDPBackend.MATH):
                out = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=mask)
            return out.transpose(0, 1)

        # The expected masks follow FA2's host-side window normalization, so do
        # not parametrize this test over the other CUDA backends.
        with _use_backend("fa2"):
            # Dense
            q = torch.randn(1, q_len, H, D, device=device, dtype=dtype)
            k = torch.randn(1, k_len, H, D, device=device, dtype=dtype)
            v = torch.randn(1, k_len, H, D, device=device, dtype=dtype)
            out = torch.ops.aten._flash_attention_forward(
                q,
                k,
                v,
                None,
                None,
                q_len,
                k_len,
                0.0,
                False,
                False,
                window_size_left=left if left >= 0 else None,
                window_size_right=right if right >= 0 else None,
            )[0]
            self.assertEqual(
                out[0].float(),
                ref_attn(q[0], k[0], v[0], k_len),
                atol=2e-2,
                rtol=2e-2,
            )

            # Varlen, forward and backward
            q_lens = [q_len, max(q_len // 2, 1)]
            k_lens = [k_len, k_len - 8 if k_len > 8 else k_len]
            cu_q = torch.tensor(
                [0, q_lens[0], sum(q_lens)], device=device, dtype=torch.int32
            )
            cu_k = torch.tensor(
                [0, k_lens[0], sum(k_lens)], device=device, dtype=torch.int32
            )
            qv = torch.randn(
                sum(q_lens), H, D, device=device, dtype=dtype, requires_grad=True
            )
            kv = torch.randn(
                sum(k_lens), H, D, device=device, dtype=dtype, requires_grad=True
            )
            vv = torch.randn(
                sum(k_lens), H, D, device=device, dtype=dtype, requires_grad=True
            )
            out = varlen_attn(
                qv,
                kv,
                vv,
                cu_q,
                cu_k,
                max(q_lens),
                max(k_lens),
                window_size=window_size,
            )
            grad = torch.randn_like(out)
            out.backward(grad)

            qr, kr, vr = (
                t.detach().float().clone().requires_grad_() for t in (qv, kv, vv)
            )
            refs = []
            for b in range(2):
                qs = slice(int(cu_q[b]), int(cu_q[b + 1]))
                ks = slice(int(cu_k[b]), int(cu_k[b + 1]))
                refs.append(ref_attn(qr[qs], kr[ks], vr[ks], max(k_lens)))
            ref = torch.cat(refs, dim=0)
            ref.backward(grad.float())
            self.assertEqual(out.float(), ref, atol=2e-2, rtol=2e-2)
            self.assertEqual(qv.grad.float(), qr.grad, atol=3e-2, rtol=3e-2)
            self.assertEqual(kv.grad.float(), kr.grad, atol=3e-2, rtol=3e-2)
            self.assertEqual(vv.grad.float(), vr.grad, atol=3e-2, rtol=3e-2)


class TestVarlenAttentionCuDNN(_VarlenVsSdpaMixin, NNTestCase):
    # cuDNN is the only varlen backend with dedicated aten ops
    # (_cudnn_attention_forward/_backward) and it is only ever selected for a
    # CUDA query, so these tests cannot be shared with other backends.
    hw_classification = HardwareClassification.CUDA

    @skipIfRocm
    @setSdpaBackendsToDefaultFinally
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("window_size", [(-1, -1), (-1, 0), [-1, 0]])
    @parametrize("_should_use_cudnn", [True])
    def test_cudnn_attention_varlen(
        self, device, dtype, window_size, _should_use_cudnn
    ):
        self._test_varlen_vs_sdpa(
            device,
            dtype,
            scale=None,
            window_size=window_size,
            backend="cudnn",
            enable_gqa=False,
            _should_use_cudnn=_should_use_cudnn,
        )

    @skipIfRocm
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("is_causal", [False, True])
    @parametrize("enable_gqa", [False, True])
    @parametrize("layout", ["fused_qkv", "padded_head_major"])
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_backward_query_layout(
        self, device, dtype, is_causal, enable_gqa, layout
    ):
        _check_cudnn_varlen_supported(device)
        torch.manual_seed(42)
        total, num_heads, head_dim = 512, 8, 128
        num_kv_heads = 2 if enable_gqa else num_heads
        if layout == "fused_qkv":
            head_sizes = (num_heads, num_kv_heads, num_kv_heads)
            qkv = torch.randn(
                total, sum(head_sizes), head_dim, device=device, dtype=dtype
            )
            q, k, v = qkv.split(head_sizes, dim=1)
        else:
            # Padding changes Q's token stride; dQ stays dense and head-major.
            q = torch.randn(num_heads, total, 2 * head_dim, device=device, dtype=dtype)
            q = q[..., :head_dim].transpose(0, 1)
            k, v = (
                torch.randn(total, num_kv_heads, head_dim, device=device, dtype=dtype)
                for _ in range(2)
            )
        q, k, v = (t.requires_grad_() for t in (q, k, v))
        boundaries = [0, 193, 352, total]
        cu_seq = torch.tensor(boundaries, device=device, dtype=torch.int32)
        max_len = max(b - a for a, b in pairwise(boundaries))
        grad_out = torch.randn(total, num_heads, head_dim, device=device, dtype=dtype)

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out = varlen_attn(
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                max_len,
                max_len,
                window_size=(-1, 0) if is_causal else (-1, -1),
                enable_gqa=enable_gqa,
            )
            grads = torch.autograd.grad(out, (q, k, v), grad_out)

        q_ref, k_ref, v_ref = (t.detach().float().requires_grad_() for t in (q, k, v))
        with sdpa_kernel(SDPBackend.MATH):
            out_ref = torch.cat(
                [
                    F.scaled_dot_product_attention(
                        q_ref[start:end].transpose(0, 1),
                        k_ref[start:end].transpose(0, 1),
                        v_ref[start:end].transpose(0, 1),
                        is_causal=is_causal,
                        enable_gqa=enable_gqa,
                    ).transpose(0, 1)
                    for start, end in pairwise(boundaries)
                ]
            )
        grads_ref = torch.autograd.grad(
            out_ref, (q_ref, k_ref, v_ref), grad_out.float()
        )
        self.assertEqual(out.float(), out_ref, atol=2e-2, rtol=2e-2)
        for actual, expected in zip(grads, grads_ref):
            self.assertEqual(actual.float(), expected, atol=3e-2, rtol=3e-2)

    @skipIfRocm
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_causal_varlen_requires_shared_cu_seq(self, device):
        _check_cudnn_varlen_supported(device)
        seq_len = 256
        q = torch.randn(
            seq_len,
            4,
            64,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        cu_seq_q = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        cu_seq_k = cu_seq_q.clone()

        with (
            _use_cudnn_varlen(True, device),
            patch.object(
                torch.ops.aten,
                "_cudnn_attention_forward",
                wraps=torch.ops.aten._cudnn_attention_forward,
            ) as cudnn_forward,
            patch.object(
                torch.ops.aten,
                "_cudnn_attention_backward",
                wraps=torch.ops.aten._cudnn_attention_backward,
            ) as cudnn_backward,
        ):
            out = varlen_attn(
                q,
                k,
                v,
                cu_seq_q,
                cu_seq_k,
                seq_len,
                seq_len,
                window_size=(-1, 0),
            )
            torch.autograd.grad(out, (q, k, v), torch.randn_like(out))

        self.assertEqual(cudnn_forward.call_count, 0)
        self.assertEqual(cudnn_backward.call_count, 0)

    @skipIfRocm
    @parametrize("different_kv_stride", [False, True])
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_shared_cu_seq(self, device, different_kv_stride):
        """Reusing shared Q/K metadata preserves forward and backward results."""
        _check_cudnn_varlen_supported(device)
        torch.manual_seed(42)
        total, num_heads, head_dim = 512, 4, 64
        q = torch.randn(
            total, num_heads, head_dim, device=device, dtype=torch.bfloat16
        ).requires_grad_()

        def make_kv():
            shape = (total, num_heads, head_dim + 8) if different_kv_stride else q.shape
            tensor = torch.randn(shape, device=device, dtype=torch.bfloat16)
            return tensor[..., :head_dim].requires_grad_()

        k, v = make_kv(), make_kv()
        cu_seq = torch.tensor([0, 192, total], device=device, dtype=torch.int32)
        grad_out = torch.randn_like(q)

        def run(cu_seq_k):
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                out = varlen_attn(q, k, v, cu_seq, cu_seq_k, 320, 320)
                return (out, *torch.autograd.grad(out, (q, k, v), grad_out))

        expected = run(cu_seq.clone())
        actual = run(cu_seq)
        self.assertEqual(actual, expected)

    @skipIfRocm
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("different_kv_stride", [False, True])
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_cumulative_sequence_lengths(
        self, device, dtype, different_kv_stride
    ):
        """Direct cumulative lengths match the legacy per-sequence path."""
        _check_cudnn_varlen_supported(device)
        torch.manual_seed(42)
        total, num_heads, head_dim = 512, 4, 64
        q = torch.randn(
            total, num_heads, head_dim, device=device, dtype=dtype
        ).requires_grad_()

        def make_kv():
            shape = (total, num_heads, head_dim + 8) if different_kv_stride else q.shape
            tensor = torch.randn(shape, device=device, dtype=dtype)
            return tensor[..., :head_dim].requires_grad_()

        k, v = make_kv(), make_kv()
        cu_seq_q = torch.tensor([-1, 0, 192, total], device=device, dtype=torch.int32)[
            1:
        ]
        cu_seq_k = torch.tensor([-1, 0, 256, total], device=device, dtype=torch.int32)[
            1:
        ]
        self.assertNotEqual(cu_seq_q.data_ptr() % 16, 0)
        self.assertNotEqual(cu_seq_k.data_ptr() % 16, 0)

        def run(seqused_k):
            with torch.no_grad(), sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return varlen_attn(
                    q,
                    k,
                    v,
                    cu_seq_q,
                    cu_seq_k,
                    320,
                    256,
                    seqused_k=seqused_k,
                    return_aux=AuxRequest(lse=True),
                )

        direct = run(None)
        legacy = run(torch.diff(cu_seq_k))
        direct_again = run(None)
        self.assertEqual(direct, legacy)
        self.assertEqual(direct_again, direct)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out = varlen_attn(q, k, v, cu_seq_q, cu_seq_k, 320, 256)
            grads = torch.autograd.grad(out, (q, k, v), torch.randn_like(out))
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all())

    @skipIfRocm
    @parametrize("tensor_idx", [0, 1, 2])
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_unaligned_input_raises(self, device, tensor_idx):
        """Reject varlen inputs whose row strides are not 16-byte aligned.

        cuDNN's varlen kernels silently produce wrong results (forward) or
        fault (backward) on such layouts.
        """
        _check_cudnn_varlen_supported(device)
        seq_len, num_heads, head_dim = 256, 2, 8

        def make(unaligned):
            if unaligned:
                # Row stride (head_dim + 3) * 2 bytes is not 16-byte aligned.
                storage = torch.randn(
                    seq_len, num_heads, head_dim + 3, device=device, dtype=torch.float16
                )
                return storage[..., :head_dim]
            return torch.randn(
                seq_len, num_heads, head_dim, device=device, dtype=torch.float16
            )

        q, k, v = (make(i == tensor_idx) for i in range(3))
        cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            with self.assertRaisesRegex(RuntimeError, "16-byte-aligned"):
                varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len)

    @skipIfRocm
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_unaligned_grad_out(self, device, dtype):
        """Unaligned grad_output row strides are contiguified, not crashed on."""
        _check_cudnn_varlen_supported(device)
        torch.manual_seed(42)
        seq_len, num_heads, head_dim = 256, 2, 8
        tensors = [
            torch.randn(
                seq_len, num_heads, head_dim, device=device, dtype=dtype
            ).requires_grad_()
            for _ in range(3)
        ]
        q, k, v = tensors
        cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)

        def grads(grad_out, use_cudnn):
            with _use_cudnn_varlen(use_cudnn, device):
                out = varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len)
                return torch.autograd.grad(out, tensors, grad_out)

        # Row stride (head_dim + 3) * itemsize is not 16-byte aligned.
        storage = torch.randn(
            seq_len, num_heads, head_dim + 3, device=device, dtype=dtype
        )
        unaligned = storage[..., :head_dim]
        self.assertNotEqual(unaligned.stride(-2) * unaligned.element_size() % 16, 0)
        expected = grads(unaligned.clone(), use_cudnn=False)
        actual = grads(unaligned, use_cudnn=True)
        for got, want in zip(actual, expected):
            self.assertEqual(got.float(), want.float(), atol=2e-2, rtol=2e-2)

    @skipIfRocm
    @unittest.skipUnless(SM100OrLater, "large varlen head dimensions require SM100")
    @parametrize(
        "qk_dim,value_dim,requires_backward,supported",
        [
            (192, 128, False, True),
            (192, 192, False, True),
            (256, 128, False, True),
            (256, 256, False, True),
            (128, 256, False, False),
            (192, 128, True, True),
            (192, 192, True, False),
            (256, 128, True, False),
            (256, 256, True, False),
        ],
    )
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_large_head_dims(
        self, device, qk_dim, value_dim, requires_backward, supported
    ):
        """Select only large head-dimension combinations supported by cuDNN."""
        _check_cudnn_varlen_supported(device)
        cudnn_version = torch.backends.cudnn.version() or 0
        required_version = 91900 if requires_backward else 92400
        is_supported = supported and cudnn_version >= required_version
        torch.manual_seed(42)
        seq_len, num_heads = 256, 2
        q = torch.randn(
            seq_len, num_heads, qk_dim, device=device, dtype=torch.bfloat16
        ).requires_grad_(requires_backward)
        k = torch.randn_like(q, requires_grad=requires_backward)
        v = torch.randn(
            seq_len, num_heads, value_dim, device=device, dtype=torch.bfloat16
        ).requires_grad_(requires_backward)
        cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)

        q_ref, k_ref, v_ref = (
            tensor.detach().double().requires_grad_(requires_backward)
            for tensor in (q, k, v)
        )
        scores = torch.einsum("thd,shd->hts", q_ref, k_ref) / math.sqrt(qk_dim)
        expected = torch.einsum("hts,shd->thd", scores.softmax(-1), v_ref)

        if not is_supported:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                with self.assertRaisesRegex(
                    RuntimeError, "unsupported for cuDNN varlen"
                ):
                    varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len)
                if requires_backward and cudnn_version >= 92400:
                    with torch.no_grad():
                        out = varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len)
                    self.assertEqual(
                        out.float(), expected.float(), atol=2e-2, rtol=2e-2
                    )
            return

        grad_out = torch.randn_like(v)
        if requires_backward:
            expected_grads = torch.autograd.grad(
                expected, (q_ref, k_ref, v_ref), grad_out.double()
            )

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out = varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len)
            self.assertEqual(out.float(), expected.float(), atol=2e-2, rtol=2e-2)
            if requires_backward:
                grads = torch.autograd.grad(out, (q, k, v), grad_out)
                for grad, expected_grad in zip(grads, expected_grads):
                    self.assertEqual(
                        grad.float(), expected_grad.float(), atol=2e-2, rtol=2e-2
                    )

    @skipIfRocm
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_key_head_dim_mismatch_raises(self, device):
        """A mismatched key head dim must raise instead of overreading K."""
        _check_cudnn_varlen_supported(device)
        seq_len, num_heads = 256, 2
        q = torch.randn(seq_len, num_heads, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(seq_len, num_heads, 32, device=device, dtype=torch.bfloat16)
        v = torch.randn(seq_len, num_heads, 64, device=device, dtype=torch.bfloat16)
        cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            with self.assertRaisesRegex(
                RuntimeError, "key head dimension to match query"
            ):
                varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len)

    @skipIfRocm
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_empty_batch(self, device):
        """Zero-token batches return well-formed empties, matching Flash."""
        _check_cudnn_varlen_supported(device)
        num_heads, head_dim = 2, 64
        q = torch.randn(0, num_heads, head_dim, device=device, dtype=torch.bfloat16)
        k, v = torch.randn_like(q), torch.randn_like(q)
        cu_seq = torch.tensor([0, 0], device=device, dtype=torch.int32)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out, lse = varlen_attn(
                q, k, v, cu_seq, cu_seq, 256, 256, return_aux=AuxRequest(lse=True)
            )
        self.assertEqual(out.shape, torch.Size([0, num_heads, head_dim]))
        self.assertEqual(lse.shape, torch.Size([num_heads, 0]))

    @skipIfRocm
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_empty_kv(self, device):
        """Empty KV returns constant outputs and zero gradients."""
        _check_cudnn_varlen_supported(device)
        num_heads, head_dim = 2, 64
        q = torch.randn(
            256, num_heads, head_dim, device=device, dtype=torch.bfloat16
        ).requires_grad_()
        k = torch.randn(
            0, num_heads, head_dim, device=device, dtype=torch.bfloat16
        ).requires_grad_()
        v = torch.randn_like(k, requires_grad=True)
        cu_seq_q = torch.tensor([0, 256], device=device, dtype=torch.int32)
        cu_seq_k = torch.tensor([0, 0], device=device, dtype=torch.int32)

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out, lse = varlen_attn(
                q,
                k,
                v,
                cu_seq_q,
                cu_seq_k,
                256,
                0,
                return_aux=AuxRequest(lse=True),
            )
            grads = torch.autograd.grad(out, (q, k, v), torch.randn_like(out))

        self.assertEqual(out, torch.zeros_like(out))
        self.assertEqual(lse, torch.full_like(lse, -torch.inf))
        for grad in grads:
            self.assertEqual(grad, torch.zeros_like(grad))

    @skipIfRocm
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_compile_noncontiguous_query(self, device):
        """The real and fake ops preserve the query's dimension order."""
        _check_cudnn_varlen_supported(device)
        torch.manual_seed(42)
        seq_len, num_heads, head_dim = 256, 4, 64

        def make():
            # Head-major storage: strides (head_dim, seq_len * head_dim, 1).
            return torch.randn(
                num_heads, seq_len, head_dim, device=device, dtype=torch.bfloat16
            ).permute(1, 0, 2)

        q, k, v = make(), make(), make()
        cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)

        def fn(q, k, v):
            return varlen_attn(q, k, v, cu_seq, cu_seq, seq_len, seq_len)

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            eager = fn(q, k, v)
            compiled = torch.compile(fn, fullgraph=True)(q, k, v)
        # The real output matches the query's layout, like Flash and the fake.
        self.assertEqual(eager.stride(), q.stride())
        self.assertEqual(compiled, eager)

    @skipIfRocm
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("compile", [False, True])
    def test_sdpa_kernel_backend_selection(self, device, dtype, compile):
        """Honor forced backends and preserve the forward choice for backward."""
        torch.manual_seed(42)
        seq_len = 256
        num_heads, head_dim = 4, 64
        cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        tensors = [
            torch.randn(seq_len, num_heads, head_dim, device=device, dtype=dtype)
            for _ in range(3)
        ]
        grad_out = torch.randn_like(tensors[0])
        _check_cudnn_varlen_supported(device)

        for backend, backward_backend in (
            (SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION),
            (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION),
        ):
            with (
                patch.object(
                    torch.ops.aten,
                    "_cudnn_attention_forward",
                    wraps=torch.ops.aten._cudnn_attention_forward,
                ) as cudnn_forward,
                patch.object(
                    torch.ops.aten,
                    "_cudnn_attention_backward",
                    wraps=torch.ops.aten._cudnn_attention_backward,
                ) as cudnn_backward,
            ):
                q, k, v = [
                    tensor.detach().clone().requires_grad_() for tensor in tensors
                ]
                if compile:
                    # SDP enablement is captured when the graph is traced.
                    torch._dynamo.reset()
                attn = (
                    torch.compile(varlen_attn, backend="eager", fullgraph=True)
                    if compile
                    else varlen_attn
                )
                with sdpa_kernel(backend):
                    out = attn(
                        q,
                        k,
                        v,
                        cu_seq,
                        cu_seq,
                        seq_len,
                        seq_len,
                        window_size=(-1, 0),
                    )
                with sdpa_kernel(backward_backend):
                    torch.autograd.grad(out, (q, k, v), grad_out)
                expected_calls = int(backend == SDPBackend.CUDNN_ATTENTION)
                self.assertEqual(cudnn_forward.call_count, expected_calls)
                self.assertEqual(cudnn_backward.call_count, expected_calls)

    @parametrize("compile", [False, True])
    def test_sdpa_kernel_backend_priority(self, device, compile):
        q, k, v, cu_seq = _make_causal_varlen_inputs(device)
        args = (q, k, v, cu_seq, cu_seq, q.size(0), [-1, 0])

        with (
            patch.object(
                varlen_attention, "_should_use_cudnn", new=lambda _device_index: True
            ),
            patch.object(torch._C, "_is_cudnn_sdp_deprioritized", return_value=False),
        ):
            for backend_order in (
                [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION],
                [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION],
            ):
                if compile:
                    torch._dynamo.reset()

                    def select_inside(x):
                        with sdpa_kernel(backend_order, set_priority=True):
                            return x + varlen_attention._select_backend(*args)

                    compiled_inside = torch.compile(
                        select_inside, backend="eager", fullgraph=True
                    )
                    backend = compiled_inside(torch.zeros((), device=device)).item()
                    self.assertEqual(backend, backend_order[0].value)
                    self.assertFalse(torch._C._has_user_sdp_priority_order())

                with sdpa_kernel(backend_order, set_priority=True):
                    if compile:
                        torch._dynamo.reset()
                        get_priority = torch.compile(
                            lambda x: x + varlen_attention._get_sdp_priority_order()[0],
                            backend="eager",
                            fullgraph=True,
                        )
                        priority = get_priority(torch.zeros((), device=device)).item()
                        self.assertEqual(priority, backend_order[0].value)
                    backend = varlen_attention._select_backend(*args)
                self.assertEqual(backend, backend_order[0].value)
            self.assertEqual(
                varlen_attention._select_backend(*args),
                SDPBackend.CUDNN_ATTENTION.value,
            )

    @parametrize("compile", [False, True])
    def test_cudnn_deprioritized(self, device, compile):
        q, k, v, cu_seq = _make_causal_varlen_inputs(device)
        args = (q, k, v, cu_seq, cu_seq, q.size(0), [-1, 0])

        with (
            patch.object(
                varlen_attention, "_should_use_cudnn", new=lambda _device_index: True
            ),
            patch.object(torch._C, "_is_cudnn_sdp_deprioritized", return_value=True),
        ):
            if compile:
                torch._dynamo.reset()
                select_default = torch.compile(
                    lambda x: x + varlen_attention._select_backend(*args),
                    backend="eager",
                    fullgraph=True,
                )
                backend = select_default(torch.zeros((), device=device)).item()
            else:
                backend = varlen_attention._select_backend(*args)
            self.assertEqual(backend, SDPBackend.FLASH_ATTENTION.value)

            # Explicit set_priority=True overrides the deprioritization.
            if compile:
                torch._dynamo.reset()

                def select_cudnn_priority(x):
                    with sdpa_kernel(
                        [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION],
                        set_priority=True,
                    ):
                        return x + varlen_attention._select_backend(*args)

                compiled_override = torch.compile(
                    select_cudnn_priority, backend="eager", fullgraph=True
                )
                override_backend = compiled_override(
                    torch.zeros((), device=device)
                ).item()
            else:
                with sdpa_kernel(
                    [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION],
                    set_priority=True,
                ):
                    override_backend = varlen_attention._select_backend(*args)
            self.assertEqual(override_backend, SDPBackend.CUDNN_ATTENTION.value)

            # Explicitly requesting only cuDNN still selects it.
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                self.assertEqual(
                    varlen_attention._select_backend(*args),
                    SDPBackend.CUDNN_ATTENTION.value,
                )

    def test_cudnn_backend_constraint_errors(self, device):
        """Name the cuDNN constraints that rejected a forced cuDNN selection."""
        # Backend selection happens before dispatch, so this needs no cuDNN.
        seq_len = 256
        q = torch.randn(seq_len, 4, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)

        short_seq = torch.tensor([0, 128], device=device, dtype=torch.int32)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            with self.assertRaises(RuntimeError) as error:
                varlen_attn(
                    q[:128],
                    k[:128],
                    v[:128],
                    short_seq,
                    short_seq,
                    128,
                    128,
                    num_splits=1,
                )
        self.assertIn("num_splits", str(error.exception))
        if (torch.backends.cudnn.version() or 0) < 92400:
            self.assertIn("max_q <= 128", str(error.exception))

        with (
            sdpa_kernel(SDPBackend.CUDNN_ATTENTION),
            self.assertRaisesRegex(RuntimeError, "same cu_seq tensor"),
        ):
            varlen_attn(
                q,
                k,
                v,
                cu_seq,
                cu_seq.clone(),
                seq_len,
                seq_len,
                window_size=(-1, 0),
            )

    @skipIfRocm
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention not supported"
    )
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_decode_falls_back_to_flash(self, device):
        """Affected cuDNN versions do not receive max_q == 1 varlen calls."""
        _check_cudnn_varlen_supported(device)
        device_index = torch.device(device).index
        if device_index is None:
            device_index = torch.cuda.current_device()
        if not varlen_attention._cudnn_decode_disabled(device_index):
            self.skipTest("cuDNN decode is enabled on this device")

        q = torch.randn(1, 4, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(64, 4, 64, device=device, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        cu_seq_q = torch.tensor([0, 1], device=device, dtype=torch.int32)
        cu_seq_k = torch.tensor([0, 64], device=device, dtype=torch.int32)
        with (
            _use_cudnn_varlen(True, device),
            patch.object(
                torch.ops.aten,
                "_cudnn_attention_forward",
                wraps=torch.ops.aten._cudnn_attention_forward,
            ) as cudnn_forward,
            torch.no_grad(),
        ):
            varlen_attn(q, k, v, cu_seq_q, cu_seq_k, 1, 64)
        self.assertEqual(cudnn_forward.call_count, 0)

    @skipIfRocm
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize(
        "paged,page_size,strided_table",
        [
            (False, 64, False),
            (True, 32, False),
            (True, 64, False),
            (True, 128, True),
            (True, 256, False),
        ],
    )
    def test_cudnn_kv_cache(self, device, dtype, paged, page_size, strided_table):
        """Test cuDNN seqused_k with packed and paged KV caches."""
        torch.manual_seed(42)
        actual_kv_lens = [200, 128, 7, 300]
        batch_size = len(actual_kv_lens)
        num_heads, head_dim = 8, 64
        q_seqs = [
            torch.randn(n, num_heads, head_dim, device=device, dtype=dtype)
            for n in [192, 256, 192, 129]
        ]
        q_packed, cu_seq_q, max_q = pack_sequences(q_seqs, device)

        pages_per_seq = math.ceil(max(actual_kv_lens) / page_size)
        cache_size = pages_per_seq * page_size
        if paged:
            total_pages = batch_size * pages_per_seq
            k_cache = torch.randn(
                total_pages, page_size, num_heads, head_dim, device=device, dtype=dtype
            )
            v_cache = torch.randn_like(k_cache)
            block_table = torch.randperm(
                total_pages, device=device, dtype=torch.int32
            ).view(batch_size, pages_per_seq)
            if strided_table:
                padded_table = torch.empty(
                    batch_size, pages_per_seq + 1, device=device, dtype=torch.int32
                )
                padded_table[:, :pages_per_seq].copy_(block_table)
                block_table = padded_table[:, :pages_per_seq]
            k_logical = gather_paged_cache(k_cache, block_table)
            v_logical = gather_paged_cache(v_cache, block_table)
            cu_seq_k = None
        else:
            k_logical = torch.randn(
                batch_size, cache_size, num_heads, head_dim, device=device, dtype=dtype
            )
            v_logical = torch.randn_like(k_logical)
            k_cache, v_cache = k_logical.flatten(0, 1), v_logical.flatten(0, 1)
            block_table = None
            cu_seq_k = torch.arange(
                0,
                (batch_size + 1) * cache_size,
                cache_size,
                device=device,
                dtype=torch.int32,
            )

        seqused_k = torch.tensor(actual_kv_lens, device=device, dtype=torch.int32)
        cudnn_forward = patch.object(
            torch.ops.aten,
            "_cudnn_attention_forward",
            wraps=torch.ops.aten._cudnn_attention_forward,
        )
        with (
            _use_cudnn_varlen(True, device),
            cudnn_forward as spy,
            torch.no_grad(),
        ):
            output = varlen_attn(
                q_packed,
                k_cache,
                v_cache,
                cu_seq_q,
                cu_seq_k,
                max_q,
                cache_size,
                seqused_k=seqused_k,
                block_table=block_table,
            )
        self.assertEqual(spy.call_count, 1, "expected the cuDNN backend to be used")

        scale = 1.0 / math.sqrt(head_dim)
        expected = torch.empty_like(q_packed)
        for i, kv_len in enumerate(actual_kv_lens):
            lo, hi = int(cu_seq_q[i]), int(cu_seq_q[i + 1])
            q_i = q_packed[lo:hi].float()
            k_i, v_i = k_logical[i, :kv_len].float(), v_logical[i, :kv_len].float()
            attn = (torch.einsum("qhd,khd->hqk", q_i, k_i) * scale).softmax(-1)
            expected[lo:hi] = torch.einsum("hqk,khd->qhd", attn, v_i).to(dtype)
        self.assertEqual(output.float(), expected.float(), atol=2e-2, rtol=2e-2)

    @skipIfRocm
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("head_dim", [128, 256])
    @parametrize("page_size", [16, 256, 528])
    @unittest.skipIf(
        (torch.backends.cudnn.version() or 0) < 92400,
        "cuDNN >= 9.24 is required for causal KV caches",
    )
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_causal_gqa_paged_kv_cache(self, device, dtype, head_dim, page_size):
        """cuDNN serves causal GQA paged prefill with max_q <= 128."""
        _check_cudnn_varlen_supported(device)
        if (torch.backends.cudnn.version() or 0) < 92400:
            self.skipTest("cuDNN >= 9.24 is required for causal KV caches")
        if head_dim == 256 and not varlen_attention._cudnn_supports_head_dims(
            torch.empty(0, 1, 256, device=device),
            torch.empty(0, 1, 256, device=device),
            needs_backward=False,
        ):
            self.skipTest("cuDNN head_dim 256 varlen forward is unsupported here")

        torch.manual_seed(42)
        # Query lengths and used KV lengths differ, so the causal diagonal must
        # align to the bottom right of each sequence as Flash does. Covers equal
        # lengths, a short sequence, a single decode token, a multi-page KV,
        # and an empty KV sequence.
        q_lens = [128, 7, 1, 100, 1]
        kv_lens = [128, 7, 300, 2 * page_size + 130, 0]
        num_heads_q, num_heads_k = 16, 4
        batch_size = len(q_lens)
        pages_per_seq = math.ceil(max(kv_lens) / page_size)
        total_pages = batch_size * pages_per_seq

        q_seqs = [
            torch.randn(n, num_heads_q, head_dim, device=device, dtype=dtype)
            for n in q_lens
        ]
        q_packed, cu_seq_q, max_q = pack_sequences(q_seqs, device)
        k_cache = torch.randn(
            total_pages, page_size, num_heads_k, head_dim, device=device, dtype=dtype
        )
        v_cache = torch.randn_like(k_cache)
        block_table = torch.randperm(
            total_pages, device=device, dtype=torch.int32
        ).view(batch_size, pages_per_seq)
        seqused_k = torch.tensor(kv_lens, device=device, dtype=torch.int32)
        k_logical = gather_paged_cache(k_cache, block_table)
        v_logical = gather_paged_cache(v_cache, block_table)
        # cuDNN requires power-of-two pages. Keep the 528-token source-cache
        # coverage, but make the caller-side metadata adaptation explicit.
        k_cache, v_cache, block_table = split_paged_kv_cache(
            k_cache, v_cache, block_table
        )
        cache_size = block_table.size(1) * k_cache.size(1)

        kwargs = dict(
            window_size=(-1, 0),
            enable_gqa=True,
            seqused_k=seqused_k,
            block_table=block_table,
        )
        cudnn_forward = patch.object(
            torch.ops.aten,
            "_cudnn_attention_forward",
            wraps=torch.ops.aten._cudnn_attention_forward,
        )
        cudnn_forward_out = patch.object(
            torch.ops.aten,
            "_cudnn_attention_forward_no_dropout_inplace",
            wraps=torch.ops.aten._cudnn_attention_forward_no_dropout_inplace,
        )
        out_buf = torch.empty_like(q_packed)
        with (
            _use_cudnn_varlen(True, device),
            cudnn_forward as spy,
            cudnn_forward_out as spy_out,
            torch.no_grad(),
        ):
            output, lse = varlen_attn(
                q_packed,
                k_cache,
                v_cache,
                cu_seq_q,
                None,
                max_q,
                cache_size,
                return_aux=AuxRequest(lse=True),
                **kwargs,
            )
            _, lse_out = varlen_attn_out(
                out_buf,
                q_packed,
                k_cache,
                v_cache,
                cu_seq_q,
                None,
                max_q,
                cache_size,
                return_aux=AuxRequest(lse=True),
                **kwargs,
            )
        self.assertEqual(spy.call_count, 1, "expected the cuDNN backend to be used")
        self.assertEqual(spy_out.call_count, 1, "expected the cuDNN backend to be used")

        scale = 1.0 / math.sqrt(head_dim)
        repeats = num_heads_q // num_heads_k
        expected = torch.empty_like(q_packed, dtype=torch.float32)
        expected_lse = torch.empty_like(lse)
        for i, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
            lo, hi = int(cu_seq_q[i]), int(cu_seq_q[i + 1])
            q_i = q_packed[lo:hi].float()
            k_i = k_logical[i, :kv_len].float().repeat_interleave(repeats, dim=1)
            v_i = v_logical[i, :kv_len].float().repeat_interleave(repeats, dim=1)
            scores = torch.einsum("qhd,khd->hqk", q_i, k_i) * scale
            row = torch.arange(q_len, device=device).view(-1, 1)
            col = torch.arange(kv_len, device=device).view(1, -1)
            scores.masked_fill_(col > row + (kv_len - q_len), float("-inf"))
            probs = torch.nan_to_num(scores.softmax(-1))
            expected[lo:hi] = torch.einsum("hqk,khd->qhd", probs, v_i)
            # Fully masked rows (empty KV) have an LSE of -inf.
            expected_lse[:, lo:hi] = scores.logsumexp(-1)
        self.assertEqual(output.float(), expected, atol=2e-2, rtol=2e-2)
        self.assertEqual(lse, expected_lse, atol=2e-2, rtol=2e-2)
        self.assertEqual(out_buf, output)
        self.assertEqual(lse_out, lse)

    @skipIfRocm
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_non_power_of_two_page_rejected(self, device):
        """Callers must expose paged KV to cuDNN with power-of-two pages."""
        _check_cudnn_varlen_supported(device)
        q = torch.randn(128, 4, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 528, 4, 64, device=device, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        cu_seq_q = torch.tensor([0, 128], device=device, dtype=torch.int32)
        seqused_k = torch.tensor([128], device=device, dtype=torch.int32)
        block_table = torch.tensor([[0]], device=device, dtype=torch.int32)
        with (
            sdpa_kernel(SDPBackend.CUDNN_ATTENTION),
            self.assertRaisesRegex(RuntimeError, "power-of-two page size"),
        ):
            varlen_attn(
                q,
                k,
                v,
                cu_seq_q,
                None,
                128,
                128,
                window_size=(-1, 0),
                seqused_k=seqused_k,
                block_table=block_table,
            )

    @skipIfRocm
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @unittest.skipIf(
        (torch.backends.cudnn.version() or 0) < 92400,
        "cuDNN >= 9.24 is required for max_q <= 128",
    )
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_short_query_gqa_backward(self, device, dtype):
        """cuDNN supports GQA forward/backward when max_q <= 128."""
        _check_cudnn_varlen_supported(device)
        if (torch.backends.cudnn.version() or 0) < 92400:
            self.skipTest("cuDNN >= 9.24 is required for max_q <= 128")

        torch.manual_seed(42)
        seq_len, num_heads_q, num_heads_k, head_dim = 128, 16, 4, 64
        q = torch.randn(
            seq_len,
            num_heads_q,
            head_dim,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        k = torch.randn(
            seq_len,
            num_heads_k,
            head_dim,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        v = torch.randn_like(k, requires_grad=True)
        cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        grad = torch.randn_like(q)

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            output = varlen_attn(
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                seq_len,
                seq_len,
                enable_gqa=True,
            )
            grads = torch.autograd.grad(output, (q, k, v), grad)

        q_ref = q.detach().float().transpose(0, 1).requires_grad_()
        k_ref = k.detach().float().transpose(0, 1).requires_grad_()
        v_ref = v.detach().float().transpose(0, 1).requires_grad_()
        output_ref = F.scaled_dot_product_attention(
            q_ref, k_ref, v_ref, enable_gqa=True
        )
        grads_ref = torch.autograd.grad(
            output_ref, (q_ref, k_ref, v_ref), grad.float().transpose(0, 1)
        )
        self.assertEqual(
            output.float(), output_ref.transpose(0, 1), atol=2e-2, rtol=2e-2
        )
        for actual, expected in zip(grads, grads_ref):
            self.assertEqual(
                actual.float(), expected.transpose(0, 1), atol=3e-2, rtol=3e-2
            )

    @skipIfRocm
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_out_layout_validation(self, device):
        """The cuDNN out variant validates the preallocated output."""
        _check_cudnn_varlen_supported(device)
        seq_len = 256
        q = torch.randn(seq_len, 4, 64, device=device, dtype=torch.bfloat16)
        k, v = torch.randn_like(q), torch.randn_like(q)
        cu_seq = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        args = (q, k, v, cu_seq, cu_seq, seq_len, seq_len)
        for message, out in (
            ("query dtype", torch.empty_like(q, dtype=torch.float16)),
            ("to be on", torch.empty_like(q, device="cpu")),
            ("single memory location", q),
            ("shape", torch.empty(seq_len, 4, 32, device=device, dtype=q.dtype)),
            (
                "16-byte-aligned",
                torch.empty(seq_len, 4, 65, device=device, dtype=q.dtype)[:, :, 1:],
            ),
        ):
            with (
                sdpa_kernel(SDPBackend.CUDNN_ATTENTION),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                varlen_attn_out(out, *args)

    @skipIfRocm
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_cudnn_varlen_lse(self, device, dtype):
        """cuDNN returns log-sum-exp in (num_heads, total_q) layout."""
        torch.manual_seed(42)
        num_heads, head_dim = 4, 64
        q_lens, kv_lens = [192, 256, 192], [256, 300, 192]
        q_seqs = [
            torch.randn(n, num_heads, head_dim, device=device, dtype=dtype)
            for n in q_lens
        ]
        k_seqs = [
            torch.randn(n, num_heads, head_dim, device=device, dtype=dtype)
            for n in kv_lens
        ]
        q, cu_seq_q, max_q = pack_sequences(q_seqs, device)
        k, cu_seq_k, max_k = pack_sequences(k_seqs, device)

        cudnn_forward = patch.object(
            torch.ops.aten,
            "_cudnn_attention_forward",
            wraps=torch.ops.aten._cudnn_attention_forward,
        )
        with (
            _use_cudnn_varlen(True, device),
            cudnn_forward as spy,
            torch.no_grad(),
        ):
            _, lse = varlen_attn(
                q,
                k,
                torch.randn_like(k),
                cu_seq_q,
                cu_seq_k,
                max_q,
                max_k,
                return_aux=AuxRequest(lse=True),
            )

        self.assertEqual(spy.call_count, 1, "expected the cuDNN backend to be used")
        self.assertEqual(lse.shape, (num_heads, q.size(0)))
        scale = 1.0 / math.sqrt(head_dim)
        expected = torch.empty_like(lse)
        for i, k_i in enumerate(k_seqs):
            lo, hi = int(cu_seq_q[i]), int(cu_seq_q[i + 1])
            scores = torch.einsum("qhd,khd->hqk", q[lo:hi].float(), k_i.float())
            expected[:, lo:hi] = (scores * scale).logsumexp(-1)
        self.assertEqual(lse, expected, atol=2e-2, rtol=2e-2)

    @skipIfRocm
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_cudnn_varlen_cached_graph_grad_out_layout(self, device, dtype):
        """Key cached backward graphs by grad_output layout."""
        torch.manual_seed(42)
        num_heads, head_dim = 4, 64
        q_lens = [192, 256]
        total, max_len = sum(q_lens), max(q_lens)
        cu_seq_q = torch.tensor([0, q_lens[0], total], device=device, dtype=torch.int32)
        tensors = [
            torch.randn(
                total, num_heads, head_dim, device=device, dtype=dtype
            ).requires_grad_()
            for _ in range(3)
        ]
        q, k, v = tensors

        def grads(grad_out, use_cudnn):
            with _use_cudnn_varlen(use_cudnn, device):
                out = varlen_attn(q, k, v, cu_seq_q, cu_seq_q, max_len, max_len)
                return torch.autograd.grad(out, tensors, grad_out)

        contiguous = torch.randn(total, num_heads, head_dim, device=device, dtype=dtype)
        # Same shape and innermost stride 1, but a wider row stride.
        padded = torch.randn(
            total, num_heads, head_dim * 2, device=device, dtype=dtype
        )[..., :head_dim]
        self.assertEqual(padded.stride(-1), 1)
        self.assertNotEqual(padded.stride(-2), contiguous.stride(-2))
        expanded = torch.randn(
            total, num_heads, 1, device=device, dtype=dtype
        ).expand_as(contiguous)
        self.assertEqual(expanded.stride(-1), 0)
        storage = torch.empty(contiguous.numel() + 1, device=device, dtype=dtype)
        misaligned = torch.as_strided(
            storage, contiguous.shape, contiguous.stride(), storage_offset=1
        )
        misaligned.copy_(contiguous)
        self.assertEqual(misaligned.stride(), contiguous.stride())
        self.assertNotEqual(misaligned.data_ptr() % 16, 0)

        cudnn_backward = patch.object(
            torch.ops.aten,
            "_cudnn_attention_backward",
            wraps=torch.ops.aten._cudnn_attention_backward,
        )
        # Prime the cache before exercising alternate strides and alignment.
        with cudnn_backward as spy:
            for grad_out in (contiguous, padded, expanded, misaligned):
                expected = grads(grad_out.clone(), use_cudnn=False)
                actual = grads(grad_out, use_cudnn=True)
                for got, want in zip(actual, expected):
                    self.assertEqual(got.float(), want.float(), atol=2e-2, rtol=2e-2)
        self.assertEqual(spy.call_count, 4, "expected the cuDNN backend to be used")

    @skipIfRocm
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @_skip_cudnn_varlen_unsupported
    def test_cudnn_varlen_cached_graph_aux_layouts(self, device, dtype):
        """Key cached backward graphs by output and LSE layouts."""
        _check_cudnn_varlen_supported(device)
        torch.manual_seed(42)
        total, num_heads, head_dim, max_len = 384, 4, 64, 192
        cu_seq = torch.tensor([0, max_len, total], device=device, dtype=torch.int32)
        q, k, v = (
            torch.randn(total, num_heads, head_dim, device=device, dtype=dtype)
            for _ in range(3)
        )
        grad_out = torch.randn_like(q)

        with torch.no_grad():
            result = torch.ops.aten._cudnn_attention_forward(
                q,
                k,
                v,
                None,
                cu_seq,
                cu_seq,
                max_len,
                max_len,
                True,
                0.0,
                False,
                False,
            )
        out, lse, seed, offset = result[0], result[1], result[6], result[7]

        def backward(output, output_grad, stats):
            return torch.ops.aten._cudnn_attention_backward(
                output_grad,
                q,
                k,
                v,
                output,
                stats,
                seed,
                offset,
                None,
                cu_seq,
                cu_seq,
                max_len,
                max_len,
                0.0,
                False,
            )

        # Prime the cache with contiguous auxiliary tensors.
        expected = backward(out, grad_out, lse)
        out_permuted = (
            torch.empty(num_heads, total, head_dim, device=device, dtype=dtype)
            .permute(1, 0, 2)
            .copy_(out)
        )
        grad_permuted = (
            torch.empty(num_heads, total, head_dim, device=device, dtype=dtype)
            .permute(1, 0, 2)
            .copy_(grad_out)
        )
        out_padded = torch.empty(
            total, num_heads, 2 * head_dim, device=device, dtype=dtype
        )[..., :head_dim]
        out_padded.copy_(out)
        lse_padded = torch.empty(num_heads, 2 * total, device=device, dtype=lse.dtype)[
            :, :total
        ]
        lse_padded.copy_(lse)

        cases = [
            (out_permuted, grad_permuted, lse),
            (out_padded, grad_out, lse),
            (out, grad_out, lse_padded),
        ]
        for output, output_grad, stats in cases:
            actual = backward(output, output_grad, stats)
            for got, want in zip(actual, expected):
                self.assertEqual(got.float(), want.float(), atol=2e-2, rtol=2e-2)

    @skipIfRocm
    def test_cudnn_kv_cache_validation(self, device):
        """Validate cuDNN KV-cache metadata and inference-only inputs."""
        dtype = torch.bfloat16
        batch_size, num_heads, head_dim, page_size = 2, 8, 64, 64
        pages_per_seq = 4
        cache_size = pages_per_seq * page_size

        q = torch.randn(2 * 192, num_heads, head_dim, device=device, dtype=dtype)
        cu_seq_q = torch.tensor([0, 192, 384], device=device, dtype=torch.int32)
        k = torch.randn(
            batch_size * pages_per_seq,
            page_size,
            num_heads,
            head_dim,
            device=device,
            dtype=dtype,
        )
        v = torch.randn_like(k)
        block_table = torch.arange(
            batch_size * pages_per_seq, device=device, dtype=torch.int32
        ).view(batch_size, pages_per_seq)
        seqused_k = torch.tensor([200, 128], device=device, dtype=torch.int32)

        def run(query=q, key=k, value=v, **overrides):
            kwargs = dict(seqused_k=seqused_k, block_table=block_table)
            kwargs.update(overrides)
            with _use_cudnn_varlen(True, device), torch.no_grad():
                return varlen_attn(
                    query, key, value, cu_seq_q, None, 192, cache_size, **kwargs
                )

        bad_inputs = [
            ("seqused_k must have shape", {"seqused_k": seqused_k[:1]}),
            ("seqused_k must be on the same", {"seqused_k": seqused_k.cpu()}),
            ("seqused_k must have dtype int32", {"seqused_k": seqused_k.long()}),
            ("block_table must have shape", {"block_table": block_table[:1]}),
            ("block_table must have dtype int32", {"block_table": block_table.long()}),
            ("block_table must be on the same", {"block_table": block_table.cpu()}),
        ]
        for message, override in bad_inputs:
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    run(**override)

        value_head_dim = 32
        v_narrow = torch.randn(
            *v.shape[:-1], value_head_dim, device=device, dtype=dtype
        )
        output = run(value=v_narrow)
        self.assertEqual(output.shape, (q.size(0), num_heads, value_head_dim))

        k_logical = gather_paged_cache(k, block_table)
        v_logical = gather_paged_cache(v_narrow, block_table)
        expected = torch.empty_like(output)
        scale = 1.0 / math.sqrt(head_dim)
        for i, kv_len in enumerate((200, 128)):
            lo, hi = int(cu_seq_q[i]), int(cu_seq_q[i + 1])
            q_i = q[lo:hi].float()
            k_i = k_logical[i, :kv_len].float()
            v_i = v_logical[i, :kv_len].float()
            attn = (torch.einsum("qhd,khd->hqk", q_i, k_i) * scale).softmax(-1)
            expected[lo:hi] = torch.einsum("hqk,khd->qhd", attn, v_i).to(dtype)
        self.assertEqual(output.float(), expected.float(), atol=2e-2, rtol=2e-2)

        with self.assertRaisesRegex(RuntimeError, "head dimension must match query"):
            run(key=k[..., :32])

        mismatched_values = [
            ("page count", v[:-1]),
            ("page size", v[:, :-1]),
            ("number of heads", v[:, :, :-1]),
        ]
        for axis, bad_value in mismatched_values:
            with self.subTest(axis=axis):
                with self.assertRaisesRegex(RuntimeError, "matching page count"):
                    run(value=bad_value)

        with self.assertRaisesRegex(RuntimeError, "same dtype"):
            run(key=k.half(), value=v.half())

        aten_kwargs = dict(
            query=q,
            key=k,
            value=v,
            attn_bias=None,
            cum_seq_q=cu_seq_q,
            cum_seq_k=None,
            max_q=192,
            max_k=cache_size,
            compute_log_sumexp=True,
            dropout_p=0.0,
            is_causal=False,
            return_debug_mask=False,
            seqused_k=seqused_k,
            block_table=block_table,
        )
        with self.assertRaisesRegex(RuntimeError, "only supports float16"):
            torch.ops.aten._cudnn_attention_forward(
                **(aten_kwargs | {"query": q.float()})
            )

        storage = torch.empty(k.numel() + 1, device=device, dtype=dtype)
        misaligned_k = torch.as_strided(storage, k.shape, k.stride(), storage_offset=1)
        misaligned_k.copy_(k)
        with self.assertRaisesRegex(RuntimeError, "16-byte-aligned"):
            run(key=misaligned_k)

        # Exercise both the custom-op and direct-aten autograd guards.
        q_grad = q.clone().requires_grad_()
        with _use_cudnn_varlen(True, device):
            with self.assertRaisesRegex(RuntimeError, "inference-only parameter"):
                varlen_attn(
                    q_grad,
                    k,
                    v,
                    cu_seq_q,
                    None,
                    192,
                    cache_size,
                    seqused_k=seqused_k,
                    block_table=block_table,
                )
        with self.assertRaisesRegex(
            RuntimeError, "seqused_k and block_table are inference-only"
        ):
            torch.ops.aten._cudnn_attention_forward(**(aten_kwargs | {"query": q_grad}))


instantiate_device_type_tests(TestVarlenAttentionDevice, globals(), allow_xpu=True)
instantiate_device_type_tests(TestVarlenAttentionCUDA, globals(), only_for=("cuda",))
instantiate_device_type_tests(TestVarlenAttentionCuDNN, globals(), only_for=("cuda",))

if __name__ == "__main__":
    run_tests()
