# Owner(s): ["oncall: distributed"]


import copy
import gc
import importlib.util
import logging
import os
import subprocess
import sys
import time
import unittest
import weakref
from dataclasses import dataclass, fields, replace
from datetime import timedelta
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch._C._distributed_c10d import ReconfigureOptions
from torch.distributed._token_switch import (
    _import_mori,
    _import_nccl_ep,
    Routing,
    TokenSwitch,
    TokenSwitchMoRI,
    TokenSwitchNCCL,
)
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    MultiProcessTestCase,
    requires_nccl_version,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skip_but_pass_in_sandcastle_if,
    TestCase,
)


log = logging.getLogger(__name__)


def _nccl_ep_available() -> bool:
    # The torch._nccl_ep extension is built only with USE_NCCL_EP, and a
    # USE_SYSTEM_NCCL=ON build additionally needs the nccl-extensions wheel at runtime.
    # Actually importing it is the real check: find_spec would only locate the
    # extension without dlopening it, so it would miss a missing libnccl_ep.so.
    if not torch.cuda.is_available():
        return False
    if any(
        torch.cuda.get_device_capability(i) < (9, 0)
        for i in range(torch.cuda.device_count())
    ):
        return False
    try:
        _import_nccl_ep()
    except Exception:
        log.debug("torch._nccl_ep unavailable; skipping EP tests", exc_info=True)
        return False
    return True


def requires_nccl_ep():
    return skip_but_pass_in_sandcastle_if(
        not _nccl_ep_available(),
        "Test requires sm_90+ and a USE_NCCL_EP build (plus nccl-extensions for USE_SYSTEM_NCCL=ON)",
    )


def _mori_available() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    try:
        _import_mori()
    except Exception:
        log.debug("MoRI unavailable; skipping MoRI tests", exc_info=True)
        return False
    return True


def requires_mori():
    return skip_but_pass_in_sandcastle_if(
        not _mori_available(), "Test requires MoRI EP v2 with flydsl on ROCm"
    )


@unittest.skipIf(
    not torch.cuda.is_available() or importlib.util.find_spec("torch._nccl_ep") is None,
    "Test requires CUDA and a USE_NCCL_EP build",
)
class TokenSwitchNCCLLoadingTest(TestCase):
    hw_classification = HardwareClassification.CUDA

    def _run_script(self, script):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_import_without_python_bindings(self):
        self._run_script("""
import sys
from unittest.mock import patch

from torch.distributed._token_switch import _import_nccl_ep

with patch.dict(sys.modules, {"nccl.ep": None, "nccl._extensions": None}):
    _import_nccl_ep()
""")

    def test_without_runtime_package(self):
        self._run_script("""
import sys
from unittest.mock import patch

from torch.distributed._token_switch import _import_nccl_ep
from torch.testing._internal.common_utils import TestCase

checks = TestCase()
with patch.dict(sys.modules, {"nccl": None, "nccl.ep": None}):
    try:
        import torch._nccl_ep
    except ImportError:
        with checks.assertRaisesRegex(ImportError, "nccl-extensions"):
            _import_nccl_ep()
    else:
        native = _import_nccl_ep()
        checks.assertTrue(hasattr(native, "_NcclEpGroup"))
""")

    @requires_nccl_ep()
    def test_release_nccl_ep_ignores_non_process_group(self):
        _import_nccl_ep()
        mock_pg = object()
        dist.distributed_c10d._release_nccl_ep_process_group(mock_pg, abort=False)
        dist.distributed_c10d._release_nccl_ep_process_group(mock_pg, abort=True)


NUM_TOKENS = 16
TOP_K = 1
HIDDEN = 64
TOKEN_SIZE_BYTES = HIDDEN * 2
NUM_MULTI_ROUND_DISPATCH_COMBINE = 3
# Four experts per rank keep the HT dispatch layout aligned on any local team.
NCCL_EXPERTS_PER_RANK = 4


def _generate_topk(rank, world_size, num_tokens, top_k, device, *, experts_per_rank=1):
    remote_expert = (rank + 1) % world_size * experts_per_rank
    topk_idx = torch.full(
        (num_tokens, top_k), remote_expert, dtype=torch.int64, device=device
    )
    topk_weights = torch.full(
        (num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )
    return topk_idx, topk_weights


# Contract tests: top-k > 1 with several experts per rank, so a token can hit a
# destination rank more than once and several ranks at once.
CONTRACT_TOP_K = 2
CONTRACT_EXPERTS_PER_RANK = 2


def _to_local(idx, weights, first_expert, experts_per_rank):
    """Local expert ids in the token's top-k positions, -1 / weight 0 elsewhere."""
    local = idx - first_expert
    mine = (local >= 0) & (local < experts_per_rank)
    return torch.where(mine, local, -1), torch.where(mine, weights, 0)


@dataclass
class _ReferenceHandle:
    topk_idx_all: torch.Tensor  # [world_size, N, K], every rank's routing
    recv_src: torch.Tensor  # [num_recv, 2] (src rank, src token) per receive slot
    send_token: torch.Tensor  # [num_send] own token per (token, dest rank) pair
    send_flat_slot: torch.Tensor  # [num_send] dest_rank * max_recv + slot on dest


class _ReferenceTokenSwitch(TokenSwitch):
    """Test-only TokenSwitch built on all_gather, flat layout only.

    It implements the contract on any process group (gloo on CPU here), so the
    contract tests run without an EP library. Every rank must pass the same
    number of tokens. Receive slots on a rank are ordered by (src rank, src token).
    """

    def __init__(self, pg, num_experts, max_dispatch_tokens_per_rank):
        self._pg = pg
        self._rank = dist.get_rank(pg)
        self._world_size = dist.get_world_size(pg)
        self._experts_per_rank = num_experts // self._world_size
        self._max_recv = self._world_size * max_dispatch_tokens_per_rank

    @property
    def max_recv_tokens_per_rank(self):
        return self._max_recv

    def _all_gather(self, t):
        parts = [torch.empty_like(t) for _ in range(self._world_size)]
        dist.all_gather(parts, t.contiguous(), group=self._pg)
        return torch.stack(parts)

    def create_routing(self, topk_idx, per_expert_token_counts=None, *, layout):
        if layout != "flat":
            raise ValueError(f"reference TokenSwitch is flat-only; got {layout!r}")
        idx_all = self._all_gather(topk_idx)
        epr = self._experts_per_rank
        dest = [[set((row // epr).tolist()) for row in r] for r in idx_all]
        recv_src, send_token, send_slot = [], [], []
        for d in range(self._world_size):
            srcs = [
                (r, t)
                for r in range(self._world_size)
                for t in range(len(dest[r]))
                if d in dest[r][t]
            ]
            if d == self._rank:
                recv_src = srcs
            for slot, (r, t) in enumerate(srcs):
                if r == self._rank:
                    send_token.append(t)
                    send_slot.append(d * self._max_recv + slot)
        if per_expert_token_counts is not None:
            local = idx_all.flatten() - self._rank * epr
            counts = torch.bincount(local[(local >= 0) & (local < epr)], minlength=epr)
            per_expert_token_counts[:epr].copy_(counts)
        handle = _ReferenceHandle(
            idx_all,
            torch.tensor(recv_src, dtype=torch.int64).reshape(-1, 2),
            torch.tensor(send_token, dtype=torch.int64),
            torch.tensor(send_slot, dtype=torch.int64),
        )
        return Routing(handle=handle, topk_idx=topk_idx, layout=layout)

    def _alloc_dispatch_outputs(
        self, routing, tokens, topk_weights, max_recv_tokens, H, K
    ):
        return (
            tokens.new_zeros(max_recv_tokens, H),
            topk_weights.new_zeros(max_recv_tokens, K),
            tokens.new_zeros(max_recv_tokens, K, dtype=torch.int64),
        )

    def _dispatch(
        self, routing, tokens, topk_weights, out_tokens, out_topk_weights, out_topk_idx
    ):
        h = routing.handle
        r, t = h.recv_src[:, 0], h.recv_src[:, 1]
        n = len(r)
        out_tokens[:n].copy_(self._all_gather(tokens)[r, t])
        epr = self._experts_per_rank
        w_all = self._all_gather(topk_weights)
        first = self._rank * epr
        idx, w = _to_local(h.topk_idx_all[r, t], w_all[r, t], first, epr)
        out_topk_idx[:n].copy_(idx)
        out_topk_weights[:n].copy_(w)

    def _combine(self, routing, expert_tokens, out_tokens):
        h = routing.handle
        padded = expert_tokens.new_zeros(self._max_recv, expert_tokens.shape[-1])
        padded[: expert_tokens.shape[0]].copy_(expert_tokens)
        rows = self._all_gather(padded).flatten(0, 1)[h.send_flat_slot]
        out_tokens.zero_().index_add_(0, h.send_token, rows)

    def _combine_backward(self, routing, grad_tokens, out_expert_grads):
        h = routing.handle
        r, t = h.recv_src[:, 0], h.recv_src[:, 1]
        out_expert_grads[: len(r)].copy_(self._all_gather(grad_tokens)[r, t])

    def _dispatch_backward(
        self,
        routing,
        grad_recv_tokens,
        grad_recv_topk_weights,
        out_token_grads,
        out_topk_weight_grads,
    ):
        self._combine(routing, grad_recv_tokens, out_token_grads)
        h = routing.handle
        r, t = h.recv_src[:, 0], h.recv_src[:, 1]
        epr = self._experts_per_rank
        _, weights = _to_local(
            h.topk_idx_all[r, t],
            grad_recv_topk_weights[: len(r)],
            self._rank * epr,
            epr,
        )
        self._combine(routing, weights, out_topk_weight_grads)


class _TokenSwitchContractTests:
    """Contract tests (see TokenSwitch's docstring) shared by every backend.

    The host class provides ``device``, ``_init()``, ``contract_dtype`` and
    ``get_contract_token_switch()`` (world_size * contract_experts_per_rank experts,
    top-k CONTRACT_TOP_K, flat layout).
    """

    contract_experts_per_rank = CONTRACT_EXPERTS_PER_RANK

    def _contract_inputs(self, seed):
        # Every rank builds every rank's inputs, so it knows exactly what it receives.
        K, epr = CONTRACT_TOP_K, self.contract_experts_per_rank
        E = self.world_size * epr
        idx, xs = [], []
        for r in range(self.world_size):
            g = torch.Generator().manual_seed(seed * 100 + r)
            rows = [torch.randperm(E, generator=g)[:K] for _ in range(NUM_TOKENS)]
            idx.append(torch.stack(rows))
            x = torch.randn(NUM_TOKENS, HIDDEN, generator=g)
            x[:, 0] = r  # col0/col1 encode (src rank, src token)
            x[:, 1] = torch.arange(NUM_TOKENS)
            xs.append(x.to(self.contract_dtype))
        dest = [[{int(e) // epr for e in row} for row in i.tolist()] for i in idx]
        ndest = torch.tensor([float(len(d)) for d in dest[self.rank]]).unsqueeze(1)
        expected = sorted(
            (r, t)
            for r in range(self.world_size)
            for t in range(NUM_TOKENS)
            if self.rank in dest[r][t]
        )
        # distinct weight per top-k slot, so the receiver's weight alignment is checkable
        weights = (0.1 * torch.arange(1, K + 1)).expand(NUM_TOKENS, K).contiguous()
        return (
            idx[self.rank].to(self.device),
            weights.to(self.device),
            xs[self.rank].to(self.device),
            ndest.to(self.device),
            expected,
            idx,
        )

    def _contract_out_buffers(self, ts):
        max_recv, K, dev = ts.max_recv_tokens_per_rank, CONTRACT_TOP_K, self.device
        return (
            torch.zeros(max_recv, HIDDEN, dtype=self.contract_dtype, device=dev),
            torch.zeros(max_recv, K, dtype=torch.float32, device=dev),
            torch.zeros(max_recv, K, dtype=torch.int64, device=dev),
        )

    def _sources(self, rows):
        return [(int(a), int(b)) for a, b in rows[:, :2].float().tolist()]

    def test_contract_per_expert_counts(self):
        self._init()
        ts = self.get_contract_token_switch()
        topk_idx, _w, _x, _nd, _expected, all_idx = self._contract_inputs(seed=1)
        epr = self.contract_experts_per_rank
        counts = torch.zeros(epr, dtype=torch.int32, device=self.device)
        ts.create_routing(topk_idx, counts, layout="flat")
        # counts are received (token, local expert) pairs, not received rows
        all_ids = torch.cat(all_idx).flatten()
        per_expert = torch.bincount(all_ids, minlength=self.world_size * epr)
        lo = self.rank * epr
        self.assertEqual(counts.cpu().long(), per_expert[lo : lo + epr])

    def test_contract_flat_dispatch_rows_and_topk(self):
        self._init()
        ts = self.get_contract_token_switch()
        topk_idx, w, x, _nd, expected, all_idx = self._contract_inputs(seed=2)
        routing = ts.create_routing(topk_idx, layout="flat")
        out_tokens, out_w, out_idx = self._contract_out_buffers(ts)
        ts.dispatch(routing, x, w, out=(out_tokens, out_w, out_idx))
        n = len(expected)
        srcs = self._sources(out_tokens[:n].cpu())
        # one row per (source token, destination rank), carrying that token's payload
        self.assertEqual(sorted(srcs), expected)
        # each row: this rank's (local expert, weight) pairs from the source token's
        # top-k, in any order, and -1 with weight 0 in the remaining entries
        epr = self.contract_experts_per_rank
        lo = self.rank * epr
        got_idx, got_w = out_idx[:n].tolist(), out_w[:n].tolist()
        for row, (r, t) in enumerate(srcs):
            want = sorted(
                (int(e) - lo, round(0.1 * (k + 1), 4))
                for k, e in enumerate(all_idx[r][t])
                if 0 <= int(e) - lo < epr
            )
            pairs = list(zip(got_idx[row], got_w[row]))
            got = sorted((i, round(w, 4)) for i, w in pairs if i != -1)
            self.assertEqual(got, want)
            pad = [w for i, w in pairs if i == -1]
            self.assertEqual(pad, [0.0] * (CONTRACT_TOP_K - len(want)))

    def test_contract_flat_combine_sums_per_destination_rank(self):
        self._init()
        ts = self.get_contract_token_switch()
        topk_idx, w, x, ndest, expected, _ = self._contract_inputs(seed=3)
        routing = ts.create_routing(topk_idx, layout="flat")
        out_tokens, out_w, out_idx = self._contract_out_buffers(ts)
        ts.dispatch(routing, x, w, out=(out_tokens, out_w, out_idx))
        combined = torch.zeros_like(x)
        ts.combine(routing, out_tokens[: len(expected)].contiguous(), out=combined)
        self.assertEqual(combined.float(), ndest * x.float())

    def test_contract_redispatch_keeps_layout(self):
        # A second dispatch on the same Routing (what combine's backward does) must put
        # the new payload into the first dispatch's slots.
        self._init()
        ts = self.get_contract_token_switch()
        topk_idx, w, x, _nd, expected, _ = self._contract_inputs(seed=4)
        routing = ts.create_routing(topk_idx, layout="flat")
        n = len(expected)
        out_tokens, out_w, out_idx = self._contract_out_buffers(ts)
        ts.dispatch(routing, x, w, out=(out_tokens, out_w, out_idx))
        first = out_tokens[:n].clone()
        x2 = x.clone()
        x2[:, 2:] = -x2[:, 2:]
        ts.dispatch(routing, x2, w, out=(out_tokens, out_w, out_idx))
        self.assertEqual(out_tokens[:n, :2], first[:, :2])
        self.assertEqual(out_tokens[:n, 2:], -first[:, 2:])

    def test_contract_autograd_roundtrip(self):
        self._init()
        ts = self.get_contract_token_switch()
        topk_idx, w, x, ndest, expected, _ = self._contract_inputs(seed=5)
        routing = ts.create_routing(topk_idx, layout="flat")
        tokens = x.clone().requires_grad_(True)
        dispatched, _, _ = ts.dispatch(routing, tokens, w, ts.max_recv_tokens_per_rank)
        combined = ts.combine(routing, dispatched[: len(expected)].contiguous())
        combined.sum().backward()
        self.assertEqual(combined.float(), ndest * x.float())
        self.assertEqual(tokens.grad.float(), ndest.expand(NUM_TOKENS, HIDDEN))

    def test_contract_combine_backward_uses_forward_slots(self):
        self._init()
        ts = self.get_contract_token_switch()
        topk_idx, w, x, _nd, expected, _ = self._contract_inputs(seed=6)
        routing = ts.create_routing(topk_idx, layout="flat")
        out_tokens, out_w, out_idx = self._contract_out_buffers(ts)
        ts.dispatch(routing, x, w, out=(out_tokens, out_w, out_idx))
        n = len(expected)
        expert_tokens = out_tokens[:n].contiguous().requires_grad_(True)
        # scale each combined row by its token id so every gradient row is distinct
        scale = torch.arange(1.0, NUM_TOKENS + 1, device=self.device).unsqueeze(1)
        (ts.combine(routing, expert_tokens).float() * scale).sum().backward()
        want = (out_tokens[:n, 1].float() + 1)[:, None].expand(n, HIDDEN)
        self.assertEqual(expert_tokens.grad.float(), want)

    def test_contract_two_routings_autograd(self):
        # Two live Routings: layer 1's backward runs after layer 2's forward dispatch.
        self._init()
        ts = self.get_contract_token_switch()
        idx1, w1, x, nd1, exp1, _ = self._contract_inputs(seed=7)
        idx2, w2, _x2, nd2, exp2, _ = self._contract_inputs(seed=8)
        r1 = ts.create_routing(idx1, layout="flat")
        r2 = ts.create_routing(idx2, layout="flat")
        max_recv = ts.max_recv_tokens_per_rank
        tokens = x.clone().requires_grad_(True)
        d1, _, _ = ts.dispatch(r1, tokens, w1, max_recv)
        h = ts.combine(r1, d1[: len(exp1)].contiguous())
        d2, _, _ = ts.dispatch(r2, h, w2, max_recv)
        y = ts.combine(r2, d2[: len(exp2)].contiguous())
        y.sum().backward()
        self.assertEqual(y.float(), nd1 * nd2 * x.float())
        self.assertEqual(tokens.grad.float(), (nd1 * nd2).expand(NUM_TOKENS, HIDDEN))

    def test_contract_interleaved_routings(self):
        # Two dispatches before either combine (e.g. running one layer or micro-batch
        # ahead); their backwards then run two combines and two dispatches back to back.
        self._init()
        ts = self.get_contract_token_switch()
        max_recv = ts.max_recv_tokens_per_rank
        for seed in range(9, 15, 2):
            idx1, w1, x1, nd1, exp1, _ = self._contract_inputs(seed=seed)
            idx2, w2, x2, nd2, exp2, _ = self._contract_inputs(seed=seed + 1)
            r1 = ts.create_routing(idx1, layout="flat")
            r2 = ts.create_routing(idx2, layout="flat")
            t1 = x1.clone().requires_grad_(True)
            t2 = x2.clone().requires_grad_(True)
            d1, _, _ = ts.dispatch(r1, t1, w1, max_recv)
            d2, _, _ = ts.dispatch(r2, t2, w2, max_recv)
            y1 = ts.combine(r1, d1[: len(exp1)].contiguous())
            y2 = ts.combine(r2, d2[: len(exp2)].contiguous())
            (y1.sum() + 2 * y2.sum()).backward()
            self.assertEqual(y1.float(), nd1 * x1.float())
            self.assertEqual(y2.float(), nd2 * x2.float())
            self.assertEqual(t1.grad.float(), nd1.expand(NUM_TOKENS, HIDDEN))
            self.assertEqual(t2.grad.float(), (2 * nd2).expand(NUM_TOKENS, HIDDEN))


class TokenSwitchReferenceTest(_TokenSwitchContractTests, MultiProcContinuousTest):
    """Runs the contract tests on the gloo reference backend (no GPU, no EP library)."""

    world_size = 2
    contract_dtype = torch.float32
    _cached_contract_token_switch: _ReferenceTokenSwitch | None = None

    @classmethod
    def backend_str(cls, device):
        return "gloo"

    @property
    def device_type(self):
        return "cpu"

    @property
    def device(self):
        return torch.device("cpu")

    @classmethod
    def get_contract_token_switch(cls):
        if cls._cached_contract_token_switch is None:
            pg = dist.distributed_c10d._get_default_group()
            cls._cached_contract_token_switch = _ReferenceTokenSwitch(
                pg, dist.get_world_size(pg) * CONTRACT_EXPERTS_PER_RANK, NUM_TOKENS
            )
        return cls._cached_contract_token_switch

    def _init(self):
        dist.barrier()

    def test_backend_requires_dispatch_backward(self):
        class IncompleteTokenSwitch(_ReferenceTokenSwitch):
            _dispatch_backward = TokenSwitch._dispatch_backward

        with self.assertRaisesRegex(TypeError, "_dispatch_backward"):
            IncompleteTokenSwitch(
                None, self.world_size * CONTRACT_EXPERTS_PER_RANK, NUM_TOKENS
            )

    @parametrize("loss_target", ["tokens", "weights", "both", "tokens_frozen"])
    def test_dispatch_weight_gradients(self, loss_target):
        self._init()
        ts = self.get_contract_token_switch()
        ids, weights, tokens, copies, _, _ = self._contract_inputs(seed=15)
        tokens.requires_grad_(loss_target != "tokens_frozen")
        weights.requires_grad_()
        routing = ts.create_routing(ids, layout="flat")
        received, scores, _ = ts.dispatch(
            routing, tokens, weights, ts.max_recv_tokens_per_rank
        )
        score_grads = scores.new_empty(scores.numel() * 2)[::2].view_as(scores)
        score_grads.copy_(
            2 * scores.detach()
            + received[:, :1].detach() / 8
            + received[:, 1:2].detach() / 16
            + self.rank
            + 1
        )
        self.assertFalse(score_grads.is_contiguous())
        loss = received.new_zeros(())
        if loss_target in ("tokens", "both"):
            loss = loss + received.sum()
        if loss_target != "tokens":
            loss = loss + (scores * score_grads).sum()
        loss.backward()
        expected = (
            torch.zeros_like(tokens)
            if loss_target == "weights"
            else copies.expand_as(tokens)
        )
        if loss_target == "tokens_frozen":
            self.assertIsNone(tokens.grad)
        else:
            self.assertEqual(tokens.grad, expected)
        expected_weights = (
            2 * weights.detach()
            + tokens[:, :1] / 8
            + tokens[:, 1:2] / 16
            + ids // CONTRACT_EXPERTS_PER_RANK
            + 1
        )
        if loss_target == "tokens":
            expected_weights.zero_()
        self.assertEqual(weights.grad, expected_weights)


instantiate_parametrized_tests(TokenSwitchReferenceTest)


@instantiate_parametrized_tests
class _TokenSwitchFlatTests:
    """Flat-layout tests with TOP_K=1 and ``experts_per_rank`` experts per rank.

    The host class provides ``device``, ``_init()``, ``get_token_switch()``
    (world_size * experts_per_rank experts, top-k TOP_K) and
    ``get_weight_grad_token_switch(capacity)`` (at least two experts per rank,
    top-k 3).
    """

    experts_per_rank = 1

    def _topk(self, *args):
        return _generate_topk(*args, experts_per_rank=self.experts_per_rank)

    def _counts(self):
        return torch.zeros(self.experts_per_rank, dtype=torch.int32, device=self.device)

    def _weight_grad_inputs(self):
        epr = max(2, self.experts_per_rank)
        token = torch.arange(NUM_TOKENS, device=self.device)
        destination = (token + self.rank) % self.world_size
        ids = torch.stack(
            (
                destination * epr,
                destination * epr + 1,
                (destination + 1) % self.world_size * epr,
            ),
            dim=1,
        )
        ids = torch.where(token[:, None] % 2 == 0, ids, ids.flip(1))
        tokens = (
            torch.arange(HIDDEN, device=self.device).expand(NUM_TOKENS, -1).float() / 8
        )
        tokens = tokens.contiguous()
        tokens[:, 0] = self.rank + 1
        tokens[:, 1] = token + 1
        weights = (
            torch.arange(NUM_TOKENS * 3, device=self.device)
            .reshape(NUM_TOKENS, 3)
            .float()
        )
        weights = weights / 32 + 0.125 + self.rank / 16
        return ids, tokens.to(torch.bfloat16), weights

    @skip_if_lt_x_gpu(2)
    @parametrize("layout", ["flat", "expert_major"])
    @parametrize(
        "loss_target", ["tokens", "weights", "both", "tokens_frozen", "weights_frozen"]
    )
    def test_dispatch_weight_gradients(self, layout, loss_target):
        self._init()
        ids, tokens, weights = self._weight_grad_inputs()
        capacity = NUM_TOKENS * self.world_size * 3
        ts = self.get_weight_grad_token_switch(capacity)
        routing = ts.create_routing(ids, layout=layout)
        tokens.requires_grad_(loss_target != "tokens_frozen")
        weights.requires_grad_(loss_target != "weights_frozen" or self.rank != 0)
        received, scores, _ = ts.dispatch(routing, tokens, weights, capacity)
        token_grads = received.new_empty(received.numel() * 2)[::2].view_as(received)
        token_grads.copy_(received.detach() / 16)
        score_grads = scores.new_empty(scores.numel() * 2)[::2].view_as(scores)
        coefficient = received[:, 0].detach() / 8 + received[:, 1].detach() / 16 + 1
        coefficient = coefficient[:, None] if layout == "flat" else coefficient
        # Nonzero gradients in invalid flat slots must not reach source weights.
        score_grads.copy_(2 * scores.detach() + coefficient)
        self.assertFalse(token_grads.is_contiguous())
        self.assertFalse(score_grads.is_contiguous())
        outputs, gradients = [], []
        if loss_target in ("tokens", "both", "weights_frozen"):
            outputs.append(received)
            gradients.append(token_grads)
        if loss_target != "tokens":
            outputs.append(scores)
            gradients.append(score_grads)
        torch.autograd.backward(outputs, gradients)
        if loss_target == "tokens_frozen":
            self.assertIsNone(tokens.grad)
        else:
            copies = 2 if layout == "flat" else 3
            expected_tokens = tokens.detach() * (copies / 16)
            if loss_target == "weights":
                expected_tokens.zero_()
            self.assertEqual(tokens.grad, expected_tokens, rtol=0, atol=0)
        expected_weights = (
            2 * weights.detach() + tokens[:, :1] / 8 + tokens[:, 1:2] / 16 + 1
        )
        if loss_target == "tokens":
            expected_weights.zero_()
        if weights.requires_grad:
            self.assertEqual(weights.grad, expected_weights, rtol=0, atol=0)
        else:
            self.assertIsNone(weights.grad)
        torch.cuda.synchronize()
        dist.barrier()
        del received, scores, outputs, gradients
        routing = None
        ts = None

    @skip_if_lt_x_gpu(2)
    @parametrize("layout", ["flat", "expert_major"])
    def test_dispatch_data_dependent_weights(self, layout):
        self._init()
        ids, tokens, _ = self._weight_grad_inputs()
        tokens.requires_grad_()
        weights = tokens[:, :3].float().softmax(dim=1)
        weights.retain_grad()
        capacity = NUM_TOKENS * self.world_size * 3
        ts = self.get_weight_grad_token_switch(capacity)
        routing = ts.create_routing(ids, layout=layout)
        received, scores, _ = ts.dispatch(routing, tokens, weights, capacity)
        routed_weights = scores.sum(dim=1) if layout == "flat" else scores
        expert_tokens = received.float() * (self.rank + 1)
        expert_tokens = (expert_tokens * routed_weights[:, None]).to(received.dtype)
        result = ts.combine(routing, expert_tokens)
        loss = result.float().sum()
        loss.backward()
        reference = tokens.detach().clone().requires_grad_()
        reference_weights = reference[:, :3].float().softmax(dim=1)
        reference_weights.retain_grad()
        rank_scale = ids // max(2, self.experts_per_rank) + 1
        coefficient = (reference_weights * rank_scale).sum(dim=1, keepdim=True)
        expected = reference.float() * coefficient
        expected.sum().backward()
        self.assertEqual(result.float(), expected, rtol=0.02, atol=0.004)
        self.assertEqual(weights.grad, reference_weights.grad, rtol=0, atol=0)
        self.assertEqual(tokens.grad, reference.grad, rtol=0.02, atol=0.004)
        torch.cuda.synchronize()
        dist.barrier()
        del received, scores, expert_tokens, result, loss
        routing = None
        ts = None

    @skip_if_lt_x_gpu(2)
    def test_create_routing(self):
        self._init()
        ts = self.get_token_switch()
        num_local_experts = self.experts_per_rank
        topk_idx, _topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        per_expert_counts = torch.zeros(
            num_local_experts, dtype=torch.int32, device=self.device
        )
        routing = ts.create_routing(topk_idx, per_expert_counts, layout="flat")
        if isinstance(ts, TokenSwitchNCCL):
            self.assertEqual(routing.handle.get_num_recv_tokens(), NUM_TOKENS)
        self.assertEqual(per_expert_counts.dtype, torch.int32)
        self.assertEqual(per_expert_counts.numel(), num_local_experts)
        self.assertEqual(per_expert_counts.sum().item(), NUM_TOKENS)
        self.assertEqual(per_expert_counts[0].item(), NUM_TOKENS)
        torch.cuda.synchronize()

    @skip_if_lt_x_gpu(2)
    @parametrize("dtype", [torch.float32, torch.int16, torch.bool])
    def test_create_routing_invalid_dtype(self, dtype):
        self._init()
        ts = self.get_token_switch()
        topk_idx = torch.zeros(NUM_TOKENS, TOP_K, dtype=dtype, device=self.device)
        with self.assertRaisesRegex(
            TypeError, "topk_idx must have dtype int32 or int64"
        ):
            ts.create_routing(topk_idx, layout="flat")

    @skip_if_lt_x_gpu(2)
    def test_create_routing_with_then_without_counts(self):
        self._init()
        ts = self.get_token_switch()
        num_recv_tokens = self.world_size * NUM_TOKENS
        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        per_expert_counts = self._counts()
        ts.create_routing(topk_idx, per_expert_counts, layout="flat")
        routing = ts.create_routing(topk_idx, layout="flat")

        tokens = torch.full(
            (NUM_TOKENS, HIDDEN),
            float(self.rank + 1),
            dtype=torch.bfloat16,
            device=self.device,
        )
        out_tokens = torch.zeros(
            (num_recv_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        out_topk_weights = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.float32, device=self.device
        )
        out_topk_idx = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.int64, device=self.device
        )
        ts.dispatch(
            routing,
            tokens,
            topk_weights,
            out=(out_tokens, out_topk_weights, out_topk_idx),
        )
        torch.cuda.synchronize()

        src_rank = (self.rank - 1) % self.world_size
        expected = torch.full(
            (NUM_TOKENS, HIDDEN),
            float(src_rank + 1),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.assertEqual(out_tokens[:NUM_TOKENS], expected)

    @skip_if_lt_x_gpu(2)
    def test_create_routing_invalid_counts(self):
        self._init()
        ts = self.get_token_switch()
        epr = self.experts_per_rank
        topk_idx, _topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        for bad_counts in (
            torch.zeros(epr, dtype=torch.int64, device=self.device),
            torch.zeros(0, dtype=torch.int32, device=self.device),
            torch.zeros(epr + 1, dtype=torch.int32, device=self.device),
            torch.zeros((1, epr), dtype=torch.int32, device=self.device),
            torch.zeros(epr, dtype=torch.int32),
        ):
            with self.assertRaisesRegex(
                (RuntimeError, ValueError), "must be a 1D int32 tensor"
            ):
                ts.create_routing(topk_idx, bad_counts, layout="flat")

    @skip_if_lt_x_gpu(2)
    def test_dispatch(self):
        self._init()
        ts = self.get_token_switch()
        num_recv_tokens = self.world_size * NUM_TOKENS

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        per_expert_counts = self._counts()
        routing = ts.create_routing(topk_idx, per_expert_counts, layout="flat")

        token_val = float(self.rank + 1)
        tokens = torch.full(
            (NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16, device=self.device
        )
        out_tokens = torch.zeros(
            (num_recv_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        out_topk_weights = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.float32, device=self.device
        )
        out_topk_idx = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.int64, device=self.device
        )

        ts.dispatch(
            routing,
            tokens,
            topk_weights,
            out=(out_tokens, out_topk_weights, out_topk_idx),
        )
        torch.cuda.synchronize()

        src_rank = (self.rank - 1) % self.world_size
        expected_val = float(src_rank + 1)
        received = out_tokens[:NUM_TOKENS].float()
        self.assertTrue(
            received.eq(expected_val).all(),
            lambda msg: (
                f"{msg}\nrank {self.rank}: expected {expected_val}, got {received[0, 0].item()}"
            ),
        )

    @skip_if_lt_x_gpu(2)
    def test_dispatch_combine_roundtrip(self):
        self._init()
        ts = self.get_token_switch()
        num_recv_tokens = self.world_size * NUM_TOKENS

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        per_expert_counts = self._counts()
        routing = ts.create_routing(topk_idx, per_expert_counts, layout="flat")

        token_val = float(self.rank + 1)
        tokens = torch.full(
            (NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16, device=self.device
        )
        out_tokens = torch.zeros(
            (num_recv_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        out_topk_weights = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.float32, device=self.device
        )
        out_topk_idx = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.int64, device=self.device
        )

        ts.dispatch(
            routing,
            tokens,
            topk_weights,
            out=(out_tokens, out_topk_weights, out_topk_idx),
        )
        torch.cuda.synchronize()

        expert_tokens = out_tokens[:NUM_TOKENS].contiguous()
        combined = torch.zeros(
            (NUM_TOKENS, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        ts.combine(routing, expert_tokens, out=combined)
        torch.cuda.synchronize()

        expected = torch.full((NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16)
        self.assertEqual(combined.cpu(), expected)

    @skip_if_lt_x_gpu(2)
    def test_dispatch_autograd_backward(self):
        self._init()
        ts = self.get_token_switch()
        num_recv_tokens = self.world_size * NUM_TOKENS

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        per_expert_counts = self._counts()
        routing = ts.create_routing(topk_idx, per_expert_counts, layout="flat")

        tokens = torch.full(
            (NUM_TOKENS, HIDDEN),
            float(self.rank + 1),
            dtype=torch.bfloat16,
            device=self.device,
            requires_grad=True,
        )
        out_tokens, _out_weights, _out_idx = ts.dispatch(
            routing, tokens, topk_weights, num_recv_tokens
        )
        out_tokens.sum().backward()
        torch.cuda.synchronize()
        self.assertEqual(_out_idx.dtype, torch.int64)

        # grad_out_tokens is all-ones; combine routes them back: each token gets 1.0 per top-k slot
        self.assertIsNotNone(tokens.grad)
        self.assertEqual(tokens.grad, torch.ones_like(tokens))

    @skip_if_lt_x_gpu(2)
    def test_combine_autograd_backward(self):
        self._init()
        ts = self.get_token_switch()
        num_recv_tokens = self.world_size * NUM_TOKENS

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        per_expert_counts = self._counts()
        routing = ts.create_routing(topk_idx, per_expert_counts, layout="flat")

        # Pre-dispatch so the routing handle is primed, then test combine autograd
        tokens = torch.full(
            (NUM_TOKENS, HIDDEN),
            float(self.rank + 1),
            dtype=torch.bfloat16,
            device=self.device,
        )
        out_tokens_buf = torch.zeros(
            num_recv_tokens, HIDDEN, dtype=torch.bfloat16, device=self.device
        )
        out_weights_buf = torch.zeros(
            num_recv_tokens, TOP_K, dtype=torch.float32, device=self.device
        )
        out_idx_buf = torch.zeros(
            num_recv_tokens, TOP_K, dtype=torch.int64, device=self.device
        )
        ts.dispatch(
            routing,
            tokens,
            topk_weights,
            out=(out_tokens_buf, out_weights_buf, out_idx_buf),
        )
        torch.cuda.synchronize()

        expert_tokens = (
            out_tokens_buf[:NUM_TOKENS].contiguous().detach().requires_grad_(True)
        )
        combined = ts.combine(routing, expert_tokens)
        combined.sum().backward()
        torch.cuda.synchronize()

        # grad_out_tokens is all-ones; dispatch routes them back to expert ranks
        self.assertIsNotNone(expert_tokens.grad)
        self.assertEqual(expert_tokens.grad, torch.ones_like(expert_tokens))

    @skip_if_lt_x_gpu(2)
    def test_dispatch_combine_autograd_roundtrip(self):
        self._init()
        ts = self.get_token_switch()
        num_recv_tokens = self.world_size * NUM_TOKENS

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        per_expert_counts = self._counts()
        routing = ts.create_routing(topk_idx, per_expert_counts, layout="flat")

        token_val = float(self.rank + 1)
        tokens = torch.full(
            (NUM_TOKENS, HIDDEN),
            token_val,
            dtype=torch.bfloat16,
            device=self.device,
            requires_grad=True,
        )
        dispatched, _weights, _idx = ts.dispatch(
            routing, tokens, topk_weights, num_recv_tokens
        )
        expert_out = dispatched[:NUM_TOKENS].contiguous()
        combined = ts.combine(routing, expert_out)
        combined.sum().backward()
        torch.cuda.synchronize()

        # With identity expert (no-op), gradient should round-trip back as all-ones
        self.assertIsNotNone(tokens.grad)
        self.assertEqual(tokens.grad, torch.ones_like(tokens))

    @skip_if_lt_x_gpu(2)
    def test_dispatch_combine_multiple_rounds(self):
        self._init()
        ts = self.get_token_switch()
        num_recv_tokens = self.world_size * NUM_TOKENS

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        per_expert_counts = self._counts()
        routing = ts.create_routing(topk_idx, per_expert_counts, layout="flat")

        out_tokens = torch.zeros(
            (num_recv_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        out_topk_weights = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.float32, device=self.device
        )
        out_topk_idx = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.int64, device=self.device
        )
        combined = torch.zeros(
            (NUM_TOKENS, HIDDEN), dtype=torch.bfloat16, device=self.device
        )

        for r in range(NUM_MULTI_ROUND_DISPATCH_COMBINE):
            token_val = float(self.rank + 1 + r)
            tokens = torch.full(
                (NUM_TOKENS, HIDDEN),
                token_val,
                dtype=torch.bfloat16,
                device=self.device,
            )
            ts.dispatch(
                routing,
                tokens,
                topk_weights,
                out=(out_tokens, out_topk_weights, out_topk_idx),
            )
            torch.cuda.synchronize()

            expert_tokens = out_tokens[:NUM_TOKENS].contiguous()
            ts.combine(routing, expert_tokens, out=combined)
            torch.cuda.synchronize()

        expected = torch.full(
            (NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16, device=self.device
        )
        self.assertEqual(combined, expected)


class _TokenSwitchExpertMajorTests:
    """Expert-major layout tests, shared by the backends that support it."""

    @skip_if_lt_x_gpu(2)
    def test_dispatch_expert_major(self):
        """Expert-major layout: out_topk_weights is 1-D, out_topk_idx is absent."""
        self._init()
        ts = self.get_token_switch()
        num_recv_tokens = self.world_size * NUM_TOKENS

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        routing = ts.create_routing(topk_idx, layout="expert_major")

        token_val = float(self.rank + 1)
        tokens = torch.full(
            (NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16, device=self.device
        )
        out_tokens = torch.zeros(
            (num_recv_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        # 1-D weights: one scalar per received slot (no topk dim).
        out_topk_weights = torch.zeros(
            num_recv_tokens, dtype=torch.float32, device=self.device
        )

        ts.dispatch(
            routing,
            tokens,
            topk_weights,
            out=(out_tokens, out_topk_weights, None),
        )
        torch.cuda.synchronize()

        src_rank = (self.rank - 1) % self.world_size
        expected_val = float(src_rank + 1)
        received = out_tokens[:NUM_TOKENS].float()
        self.assertTrue(
            received.eq(expected_val).all(),
            f"rank {self.rank}: expected {expected_val}, got {received[0, 0].item()}",
        )

    @skip_if_lt_x_gpu(2)
    def test_dispatch_combine_roundtrip_expert_major(self):
        """Expert-major HT roundtrip: user applies 1-D weights before combine."""
        self._init()
        ts = self.get_token_switch()
        num_recv_tokens = self.world_size * NUM_TOKENS

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        routing = ts.create_routing(topk_idx, layout="expert_major")

        token_val = float(self.rank + 1)
        tokens = torch.full(
            (NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16, device=self.device
        )
        out_tokens = torch.zeros(
            (num_recv_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        out_topk_weights = torch.zeros(
            num_recv_tokens, dtype=torch.float32, device=self.device
        )

        ts.dispatch(
            routing,
            tokens,
            topk_weights,
            out=(out_tokens, out_topk_weights, None),
        )
        torch.cuda.synchronize()

        # HT+expert_major: multiply by weights before combine.
        # out_topk_weights[:NUM_TOKENS] covers this rank's expert zone.
        expert_tokens = out_tokens[:NUM_TOKENS].contiguous()
        expert_weights = out_topk_weights[:NUM_TOKENS]
        expert_tokens_weighted = (
            (expert_tokens.float().mul_(expert_weights[:, None]))
            .to(torch.bfloat16)
            .contiguous()
        )

        combined = torch.zeros(
            (NUM_TOKENS, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        ts.combine(routing, expert_tokens_weighted, out=combined)
        torch.cuda.synchronize()

        # weights are 1/TOP_K = 1.0, so the roundtrip is lossless.
        expected = torch.full((NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16)
        self.assertEqual(combined.cpu(), expected)


@instantiate_parametrized_tests
class _TokenSwitchNCCLSymmMemTests:
    """NCCL-only symm_mem window tests; the host class is TokenSwitchNCCLTest."""

    @skip_if_lt_x_gpu(2)
    @parametrize("explicit_rendezvous", [True, False])
    def test_dispatch_symm_mem_tokens(self, explicit_rendezvous):
        """Dispatch with symm_mem-backed input and output (zero-copy window path).

        ``explicit_rendezvous`` toggles whether the caller rendezvous the symm_mem
        tensors up front; when False, dispatch's ``make_ep_tensor`` establishes the
        rendezvous implicitly on first use.
        """
        self._init()
        ts = self.get_token_switch()
        pg = dist.distributed_c10d._get_default_group()
        num_recv_tokens = self.world_size * NUM_TOKENS

        # Allocate the token buffer in symmetric memory so NCCL EP can address
        # it via the registered ncclWindow without an extra device-side copy.
        symm_tokens = symm_mem.empty(
            NUM_TOKENS, HIDDEN, dtype=torch.bfloat16, device=self.device
        )
        if explicit_rendezvous:
            symm_mem.rendezvous(symm_tokens, group=pg)

        token_val = float(self.rank + 1)
        symm_tokens.fill_(token_val)

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        routing = ts.create_routing(topk_idx, layout="flat")

        # Output is also symm_mem-backed: dispatch writes into it via the window.
        out_tokens = symm_mem.empty(
            num_recv_tokens, HIDDEN, dtype=torch.bfloat16, device=self.device
        )
        if explicit_rendezvous:
            symm_mem.rendezvous(out_tokens, group=pg)

        out_topk_weights = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.float32, device=self.device
        )
        out_topk_idx = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.int64, device=self.device
        )

        ts.dispatch(
            routing,
            symm_tokens,
            topk_weights,
            out=(out_tokens, out_topk_weights, out_topk_idx),
        )
        torch.cuda.synchronize()

        src_rank = (self.rank - 1) % self.world_size
        expected_val = float(src_rank + 1)
        received = out_tokens[:NUM_TOKENS].float()
        self.assertTrue(
            received.eq(expected_val).all(),
            f"rank {self.rank}: expected {expected_val}, got {received[0, 0].item()}",
        )

    @skip_if_lt_x_gpu(2)
    def test_dispatch_symm_mem_tokens_storage_offset(self):
        """Dispatch with symm_mem views that start past the beginning of their storage."""
        self._init()
        ts = self.get_token_switch()
        pg = dist.distributed_c10d._get_default_group()
        num_recv_tokens = self.world_size * NUM_TOKENS

        symm_buf = symm_mem.empty(
            2 * NUM_TOKENS, HIDDEN, dtype=torch.bfloat16, device=self.device
        )
        symm_mem.rendezvous(symm_buf, group=pg)
        symm_buf.fill_(-1)
        symm_tokens = symm_buf[NUM_TOKENS:]
        symm_tokens.fill_(float(self.rank + 1))

        out_buf = symm_mem.empty(
            2 * num_recv_tokens, HIDDEN, dtype=torch.bfloat16, device=self.device
        )
        symm_mem.rendezvous(out_buf, group=pg)
        out_buf.zero_()
        out_tokens = out_buf[num_recv_tokens:]

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        routing = ts.create_routing(topk_idx, layout="flat")
        out_topk_weights = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.float32, device=self.device
        )
        out_topk_idx = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.int64, device=self.device
        )
        ts.dispatch(
            routing,
            symm_tokens,
            topk_weights,
            out=(out_tokens, out_topk_weights, out_topk_idx),
        )
        torch.cuda.synchronize()

        src_rank = (self.rank - 1) % self.world_size
        expected = torch.full(
            (NUM_TOKENS, HIDDEN),
            float(src_rank + 1),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.assertEqual(out_tokens[:NUM_TOKENS], expected)
        self.assertEqual(out_buf[:num_recv_tokens], torch.zeros_like(out_tokens))

    @skip_if_lt_x_gpu(2)
    @parametrize("explicit_rendezvous", [True, False])
    def test_combine_symm_mem_tokens(self, explicit_rendezvous):
        """Combine with symm_mem-backed expert tokens (zero-copy window path).

        ``explicit_rendezvous`` toggles whether the caller rendezvous the symm_mem
        tensor up front; when False, combine's ``make_ep_tensor`` establishes the
        rendezvous implicitly on first use.
        """
        self._init()
        ts = self.get_token_switch()
        pg = dist.distributed_c10d._get_default_group()
        num_recv_tokens = self.world_size * NUM_TOKENS

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        routing = ts.create_routing(topk_idx, layout="flat")

        token_val = float(self.rank + 1)
        tokens = torch.full(
            (NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16, device=self.device
        )
        out_tokens = torch.zeros(
            (num_recv_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        out_topk_weights = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.float32, device=self.device
        )
        out_topk_idx = torch.zeros(
            (num_recv_tokens, TOP_K), dtype=torch.int64, device=self.device
        )

        ts.dispatch(
            routing,
            tokens,
            topk_weights,
            out=(out_tokens, out_topk_weights, out_topk_idx),
        )
        torch.cuda.synchronize()

        # Allocate expert_tokens in symmetric memory for zero-copy combine path.
        symm_expert_tokens = symm_mem.empty(
            NUM_TOKENS, HIDDEN, dtype=torch.bfloat16, device=self.device
        )
        if explicit_rendezvous:
            symm_mem.rendezvous(symm_expert_tokens, group=pg)
        symm_expert_tokens.copy_(out_tokens[:NUM_TOKENS])

        combined = torch.zeros(
            (NUM_TOKENS, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        ts.combine(routing, symm_expert_tokens, out=combined)
        torch.cuda.synchronize()

        expected = torch.full((NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16)
        self.assertEqual(combined.cpu(), expected)


@requires_nccl_ep()
class TokenSwitchNCCLTest(
    _TokenSwitchNCCLSymmMemTests,
    _TokenSwitchFlatTests,
    _TokenSwitchExpertMajorTests,
    _TokenSwitchContractTests,
    MultiProcContinuousTest,
):
    _cached_token_switch: TokenSwitchNCCL | None = None
    _cached_contract_token_switch: TokenSwitchNCCL | None = None
    contract_dtype = torch.bfloat16
    experts_per_rank = NCCL_EXPERTS_PER_RANK
    contract_experts_per_rank = NCCL_EXPERTS_PER_RANK

    @classmethod
    def backend_str(cls, device):
        return "nccl"

    @classmethod
    def _cleanup_worker(cls):
        cls._cached_token_switch = None
        cls._cached_contract_token_switch = None

    @property
    def device(self):
        return torch.device("cuda", self.rank)

    @classmethod
    def get_token_switch(cls) -> TokenSwitchNCCL:
        if cls._cached_token_switch is None:
            pg = dist.distributed_c10d._get_default_group()
            rank = dist.get_rank(pg)
            world_size = dist.get_world_size(pg)
            print(f"rank {rank} creating token switch")
            dist.barrier(pg)
            cls._cached_token_switch = TokenSwitchNCCL(
                pg,
                world_size * cls.experts_per_rank,
                NUM_TOKENS,
                world_size * NUM_TOKENS,
                TOKEN_SIZE_BYTES,
            )
        return cls._cached_token_switch

    @classmethod
    def get_weight_grad_token_switch(cls, capacity: int) -> TokenSwitchNCCL:
        pg = dist.distributed_c10d._get_default_group()
        return TokenSwitchNCCL(
            pg,
            dist.get_world_size(pg) * cls.experts_per_rank,
            NUM_TOKENS,
            capacity,
            TOKEN_SIZE_BYTES,
        )

    @classmethod
    def get_contract_token_switch(cls) -> TokenSwitchNCCL:
        if cls._cached_contract_token_switch is None:
            pg = dist.distributed_c10d._get_default_group()
            world_size = dist.get_world_size(pg)
            dist.barrier(pg)
            cls._cached_contract_token_switch = TokenSwitchNCCL(
                pg,
                world_size * cls.contract_experts_per_rank,
                NUM_TOKENS,
                world_size * NUM_TOKENS,
                TOKEN_SIZE_BYTES,
            )
        return cls._cached_contract_token_switch

    def _init(self):
        torch.cuda.set_device(self.device)
        # Zero-copy dispatch/combine needs NCCL window handles.
        # The default CUDA backend would silently fall back to a device-pointer copy.
        if symm_mem.get_backend(self.device) != "NCCL":
            symm_mem.set_backend("NCCL")
        self.assertEqual(symm_mem.get_backend(self.device), "NCCL")
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_dispatch_group_gemm_combine_symm_mem(self):
        """Full pipeline: dispatch (symm_mem) -> group_gemm -> weight mul -> combine (symm_mem)."""
        self._init()
        ts = self.get_token_switch()
        pg = dist.distributed_c10d._get_default_group()
        num_recv_tokens = self.world_size * NUM_TOKENS

        token_val = float(self.rank + 1)
        tokens = torch.full(
            (NUM_TOKENS, HIDDEN), token_val, dtype=torch.bfloat16, device=self.device
        )

        topk_idx, topk_weights = self._topk(
            self.rank, self.world_size, NUM_TOKENS, TOP_K, self.device
        )
        routing = ts.create_routing(topk_idx, layout="expert_major")

        out_tokens = symm_mem.empty(
            num_recv_tokens, HIDDEN, dtype=torch.bfloat16, device=self.device
        )
        symm_mem.rendezvous(out_tokens, group=pg)
        out_topk_weights = torch.zeros(
            num_recv_tokens, dtype=torch.float32, device=self.device
        )

        ts.dispatch(
            routing,
            tokens,
            topk_weights,
            out=(out_tokens, out_topk_weights, None),
        )
        torch.cuda.synchronize()

        # group_gemm: simulate with a scaled identity weight matrix.
        GEMM_SCALE = 2.0
        expert_tokens = out_tokens[:NUM_TOKENS].contiguous()
        weight = torch.eye(HIDDEN, dtype=torch.float32, device=self.device) * GEMM_SCALE
        gemm_out = expert_tokens.float().mm(weight).to(torch.bfloat16)

        # weight mul + allocate directly into symm_mem pool to avoid a copy.
        expert_weights = out_topk_weights[:NUM_TOKENS]
        with torch.cuda.use_mem_pool(symm_mem.get_mem_pool(self.device)):
            gemm_weighted = (
                (gemm_out.float().mul_(expert_weights[:, None]))
                .to(torch.bfloat16)
                .contiguous()
            )
        symm_mem.rendezvous(gemm_weighted, group=pg)

        combined = torch.zeros(
            (NUM_TOKENS, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        ts.combine(routing, gemm_weighted, out=combined)
        torch.cuda.synchronize()

        # weights are 1/TOP_K = 1.0 and GEMM_SCALE applied, so expected = token_val * GEMM_SCALE.
        expected_val = token_val * GEMM_SCALE
        expected = torch.full(
            (NUM_TOKENS, HIDDEN), expected_val, dtype=torch.bfloat16, device=self.device
        )
        self.assertEqual(combined, expected)


class TokenSwitchNCCL2Test(TokenSwitchNCCLTest):
    _cached_token_switch: TokenSwitchNCCL | None = None
    _cached_contract_token_switch: TokenSwitchNCCL | None = None

    @classmethod
    def backend_str(cls, device):
        return "nccl2"


@requires_nccl_ep()
class TokenSwitchRoutingDtypeTest(MultiProcContinuousTest):
    _cached_token_switch: TokenSwitchNCCL | None = None

    @classmethod
    def backend_str(cls, device):
        return "nccl"

    def _get_token_switch(self):
        cls = type(self)
        if cls._cached_token_switch is None:
            pg = dist.distributed_c10d._get_default_group()
            dist.barrier(pg)
            cls._cached_token_switch = TokenSwitchNCCL(
                pg,
                self.world_size * NCCL_EXPERTS_PER_RANK,
                NUM_TOKENS,
                self.world_size * NUM_TOKENS,
                TOKEN_SIZE_BYTES,
            )
        return cls._cached_token_switch

    @classmethod
    def _cleanup_worker(cls):
        cls._cached_token_switch = None

    @skip_if_lt_x_gpu(2)
    @dtypes(torch.int32, torch.int64)
    @parametrize("layout", ["flat", "expert_major"])
    def test_dispatch_combine_roundtrip(self, device, dtype, layout):
        device = torch.device(torch.device(device).type, self.rank)
        torch.cuda.set_device(device)
        ts = self._get_token_switch()
        topk_idx, topk_weights = _generate_topk(
            self.rank,
            self.world_size,
            NUM_TOKENS,
            TOP_K,
            device,
            experts_per_rank=NCCL_EXPERTS_PER_RANK,
        )
        topk_idx = topk_idx.to(dtype)
        routing = ts.create_routing(topk_idx, layout=layout)
        tokens = torch.full(
            (NUM_TOKENS, HIDDEN), self.rank + 1, dtype=torch.bfloat16, device=device
        )
        dispatched, weights, indices = ts.dispatch(
            routing, tokens, topk_weights, ts.max_recv_tokens_per_rank
        )
        src_rank = (self.rank - 1) % self.world_size
        self.assertEqual(dispatched[:NUM_TOKENS], torch.full_like(tokens, src_rank + 1))
        self.assertEqual(weights[:NUM_TOKENS], torch.ones_like(weights[:NUM_TOKENS]))
        if layout == "flat":
            self.assertEqual(indices.dtype, torch.int64)
        else:
            self.assertIsNone(indices)
        combined = ts.combine(routing, dispatched[:NUM_TOKENS].contiguous())
        self.assertEqual(combined, tokens)
        self.assertEqual(topk_idx.dtype, dtype)

    @skip_if_lt_x_gpu(2)
    @parametrize(
        "layout,output_index",
        [
            ("flat", None),
            ("flat", 0),
            ("flat", 1),
            ("flat", 2),
            ("expert_major", None),
            ("expert_major", 0),
            ("expert_major", 1),
        ],
    )
    def test_dispatch_requires_full_capacity(self, device, layout, output_index):
        device = torch.device(torch.device(device).type, self.rank)
        torch.cuda.set_device(device)
        ts = self._get_token_switch()
        topk_idx, topk_weights = _generate_topk(
            self.rank,
            self.world_size,
            NUM_TOKENS,
            TOP_K,
            device,
            experts_per_rank=NCCL_EXPERTS_PER_RANK,
        )
        routing = ts.create_routing(topk_idx, layout=layout)
        num_recv = routing.handle.get_num_recv_tokens()
        self.assertEqual(num_recv, NUM_TOKENS)
        self.assertLess(num_recv, ts.max_recv_tokens_per_rank)
        tokens = torch.zeros(NUM_TOKENS, HIDDEN, dtype=torch.bfloat16, device=device)
        error = f"require at least {ts.max_recv_tokens_per_rank} rows"
        if output_index is None:
            with self.assertRaisesRegex(ValueError, error):
                ts.dispatch(routing, tokens, topk_weights, num_recv)
        else:
            out = list(
                ts.dispatch(routing, tokens, topk_weights, ts.max_recv_tokens_per_rank)
            )
            out[output_index] = out[output_index][:num_recv]
            with self.assertRaisesRegex(ValueError, error):
                ts.dispatch(routing, tokens, topk_weights, out=tuple(out))


instantiate_device_type_tests(TokenSwitchRoutingDtypeTest, globals(), only_for="cuda")


@instantiate_parametrized_tests
class _TokenSwitchMoRIOnlyTests:
    """MoRI-only tests; the host class is TokenSwitchMoRITest."""

    @skip_if_lt_x_gpu(2)
    @parametrize(
        "layout,output_index",
        [
            ("flat", 0),
            ("flat", 1),
            ("flat", 2),
            ("expert_major", 0),
            ("expert_major", 1),
        ],
    )
    def test_dispatch_short_out_raises(self, layout, output_index):
        self._init()
        ts = self.get_contract_token_switch()
        topk_idx, w, x, _nd, _exp, _ = self._contract_inputs(seed=31)
        routing = ts.create_routing(topk_idx, layout=layout)
        need = ts.max_expert_major_slots_per_rank
        if layout == "flat":
            need = ts.max_recv_tokens_per_rank
        out = list(
            ts._alloc_dispatch_outputs(routing, x, w, need, HIDDEN, CONTRACT_TOP_K)
        )
        out[output_index] = out[output_index][: need - 1]
        with self.assertRaisesRegex(ValueError, f"require at least {need} rows"):
            ts.dispatch(routing, x, w, out=tuple(out))

    @skip_if_lt_x_gpu(2)
    @parametrize("layout", ["flat", "expert_major"])
    def test_combine_backward_zeroes_unused_rows(self, layout):
        # combine ignores rows past the received slots, so their gradient is zero.
        self._init()
        ts = self.get_contract_token_switch()
        topk_idx, w, x, _nd, expected, _ = self._contract_inputs(seed=32)
        epr = CONTRACT_EXPERTS_PER_RANK
        counts = torch.zeros(epr, dtype=torch.int32, device=self.device)
        routing = ts.create_routing(topk_idx, counts, layout=layout)
        max_recv = ts.max_recv_tokens_per_rank
        if layout == "flat":
            # Fill the receive buffers of ranks 0 and 1 first, so their rows past
            # this routing's receive count hold stale tokens.
            ids = torch.arange(CONTRACT_TOP_K, device=self.device) * epr
            fill = ts.create_routing(ids.repeat(NUM_TOKENS, 1), layout="flat")
            ts.dispatch(fill, x, w, max_recv)
        d, _, _ = ts.dispatch(routing, x, w, max_recv)
        n = len(expected) if layout == "flat" else int(counts.sum())
        d = d.detach().requires_grad_(True)
        ts.combine(routing, d).float().sum().backward()
        grad = d.grad.float()
        self.assertEqual(grad[:n], torch.ones_like(grad[:n]))
        self.assertEqual(grad[n:], torch.zeros_like(grad[n:]))


@requires_mori()
class TokenSwitchMoRITest(
    _TokenSwitchMoRIOnlyTests,
    _TokenSwitchFlatTests,
    _TokenSwitchExpertMajorTests,
    _TokenSwitchContractTests,
    MultiProcContinuousTest,
):
    _cached_token_switch: TokenSwitchMoRI | None = None
    _cached_contract_token_switch: TokenSwitchMoRI | None = None
    _cached_weight_grad_token_switch: TokenSwitchMoRI | None = None
    contract_dtype = torch.bfloat16

    @classmethod
    def backend_str(cls, device):
        return "nccl"

    @classmethod
    def _cleanup_worker(cls):
        cls._cached_token_switch = None
        cls._cached_contract_token_switch = None
        cls._cached_weight_grad_token_switch = None

    @property
    def device(self):
        return torch.device("cuda", self.rank)

    @classmethod
    def get_token_switch(cls) -> TokenSwitchMoRI:
        if cls._cached_token_switch is None:
            pg = dist.distributed_c10d._get_default_group()
            cls._cached_token_switch = TokenSwitchMoRI(
                pg, dist.get_world_size(pg), NUM_TOKENS, HIDDEN, TOP_K
            )
        return cls._cached_token_switch

    @classmethod
    def get_weight_grad_token_switch(cls, capacity: int) -> TokenSwitchMoRI:
        if cls._cached_weight_grad_token_switch is None:
            pg = dist.distributed_c10d._get_default_group()
            cls._cached_weight_grad_token_switch = TokenSwitchMoRI(
                pg, dist.get_world_size(pg) * 2, NUM_TOKENS, HIDDEN, 3
            )
        return cls._cached_weight_grad_token_switch

    @classmethod
    def get_contract_token_switch(cls) -> TokenSwitchMoRI:
        if cls._cached_contract_token_switch is None:
            pg = dist.distributed_c10d._get_default_group()
            E = dist.get_world_size(pg) * CONTRACT_EXPERTS_PER_RANK
            cls._cached_contract_token_switch = TokenSwitchMoRI(
                pg, E, NUM_TOKENS, HIDDEN, CONTRACT_TOP_K
            )
        return cls._cached_contract_token_switch

    def _init(self):
        torch.cuda.set_device(self.device)
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_expert_major_slots_and_combine(self):
        # One slot per (token, local expert), grouped by local expert; a second
        # dispatch on the Routing keeps the slots; unweighted combine of an identity
        # expert returns K * x (one row per (token, expert) pair).
        self._init()
        ts = self.get_contract_token_switch()
        epr = CONTRACT_EXPERTS_PER_RANK
        topk_idx, w, x, _nd, _exp, all_idx = self._contract_inputs(seed=21)
        counts = torch.zeros(epr, dtype=torch.int32, device=self.device)
        routing = ts.create_routing(topk_idx, counts, layout="expert_major")
        out_tokens, out_w, out_idx = ts._alloc_dispatch_outputs(
            routing, x, w, ts.max_recv_tokens_per_rank, HIDDEN, CONTRACT_TOP_K
        )
        self.assertIsNone(out_idx)
        ts.dispatch(routing, x, w, out=(out_tokens, out_w, None))
        lo = self.rank * epr
        zones = [
            sorted(
                (r, t, round(0.1 * (k + 1), 4))
                for r in range(self.world_size)
                for t in range(NUM_TOKENS)
                for k, e in enumerate(all_idx[r][t].tolist())
                if e == lo + j
            )
            for j in range(epr)
        ]
        self.assertEqual(counts.cpu().tolist(), [len(z) for z in zones])
        n = sum(len(z) for z in zones)
        rows = out_tokens[:n].float().cpu()
        wts = out_w[:n].cpu().tolist()
        start = 0
        for zone in zones:
            got = [
                (int(rows[i, 0]), int(rows[i, 1]), round(wts[i], 4))
                for i in range(start, start + len(zone))
            ]
            self.assertEqual(sorted(got), zone)
            start += len(zone)
        first = out_tokens[:n].clone()
        x2 = x.clone()
        x2[:, 2:] = -x2[:, 2:]
        ts.dispatch(routing, x2, w, out=(out_tokens, out_w, None))
        self.assertEqual(out_tokens[:n, :2], first[:, :2])
        self.assertEqual(out_tokens[:n, 2:], -first[:, 2:])
        combined = torch.zeros_like(x)
        ts.combine(routing, first, out=combined)
        self.assertEqual(combined.float(), CONTRACT_TOP_K * x.float())

    @skip_if_lt_x_gpu(2)
    def test_expert_major_interleaved_autograd(self):
        # Two expert_major Routings, two dispatches before either combine; each
        # token's gradient is its number of (token, expert) pairs, K.
        self._init()
        ts = self.get_contract_token_switch()
        max_recv = ts.max_recv_tokens_per_rank
        idx1, w1, x1, _nd1, _e1, _ = self._contract_inputs(seed=23)
        idx2, w2, x2, _nd2, _e2, _ = self._contract_inputs(seed=24)
        r1 = ts.create_routing(idx1, layout="expert_major")
        r2 = ts.create_routing(idx2, layout="expert_major")
        t1 = x1.clone().requires_grad_(True)
        t2 = x2.clone().requires_grad_(True)
        d1, _, _ = ts.dispatch(r1, t1, w1, max_recv)
        d2, _, _ = ts.dispatch(r2, t2, w2, max_recv)
        y1 = ts.combine(r1, d1)
        y2 = ts.combine(r2, d2)
        (y1.sum() + 2 * y2.sum()).backward()
        k = CONTRACT_TOP_K
        self.assertEqual(y1.float(), k * x1.float())
        self.assertEqual(y2.float(), k * x2.float())
        self.assertEqual(t1.grad.float(), torch.full_like(x1, k, dtype=torch.float32))
        self.assertEqual(
            t2.grad.float(), torch.full_like(x2, 2 * k, dtype=torch.float32)
        )


@requires_nccl_ep()
class TokenSwitchLifecycleTest(MultiProcContinuousTest):
    hw_classification = HardwareClassification.CUDA

    @classmethod
    def backend_str(cls, device):
        return "nccl"

    def _switch(self, close_on_cleanup=True, group=None):
        torch.cuda.set_device(self.rank)
        if group is None:
            dist.barrier()
            group = dist.distributed_c10d._get_default_group()
        switch = TokenSwitchNCCL(
            group,
            self.world_size * NCCL_EXPERTS_PER_RANK,
            16,
            self.world_size * 16,
            128,
        )
        if close_on_cleanup:
            self.addCleanup(switch.close)
        return switch

    def _ids(self):
        dst = (self.rank + 1) % self.world_size * NCCL_EXPERTS_PER_RANK
        return torch.full((16, 1), dst, device="cuda", dtype=torch.int64)

    def _inputs(self):
        torch.cuda.set_device(self.rank)
        dist.barrier()
        switch = TokenSwitchNCCL(
            dist.distributed_c10d._get_default_group(),
            self.world_size * NCCL_EXPERTS_PER_RANK,
            16,
            self.world_size * 16,
            128,
        )
        ids = torch.full(
            (16, 1),
            (self.rank + 1) % self.world_size * NCCL_EXPERTS_PER_RANK,
            device="cuda",
            dtype=torch.int64,
        )
        routing = switch.create_routing(ids, layout="flat")
        return switch, routing

    def _buffers(self, rank):
        capacity = self.world_size * 16
        rows = torch.arange(16, device="cuda") + rank * 16 + 1
        tokens = rows[:, None].expand(16, 64).to(torch.bfloat16)
        weights = (rows[:, None] / 100).float()
        received = tokens.new_zeros(capacity, 64)
        scores = weights.new_zeros(capacity, 1)
        ids = torch.full((capacity, 1), -1, device="cuda", dtype=torch.int64)
        return tokens, weights, received, scores, ids

    @skip_if_lt_x_gpu(2)
    def test_handle_retains_group(self):
        switch, routing = self._inputs()
        ep = switch._ep
        del switch
        gc.collect()
        self.assertEqual(routing.handle.get_num_recv_tokens(), 16)
        tokens, weights, received, scores, ids = self._buffers(self.rank)
        ep._nccl_ep_dispatch(routing.handle, tokens, weights, received, scores, ids)
        source, _, _, _, _ = self._buffers((self.rank - 1) % self.world_size)
        self.assertEqual(received[:16], source)
        del routing
        gc.collect()

    @skip_if_lt_x_gpu(2)
    def test_close_with_retained_routing(self):
        switch, routing = self._inputs()
        tokens, weights, received, scores, ids = self._buffers(self.rank)
        pg = dist.distributed_c10d._get_default_group()
        hook_counts = []
        closing = False

        def read_routing(_, handle=routing.handle):
            # Fail before trying to reacquire the native mutex during close.
            self.assertFalse(closing, "TokenSwitch close invoked a process group hook")
            hook_counts.append(handle.get_num_recv_tokens())

        pg.register_pre_hook(0, read_routing)
        pg.register_post_hook(0, read_routing)
        other_device = (self.rank + 1) % self.world_size
        try:
            dist.barrier()
            self.assertEqual(hook_counts, [16, 16])
            closing = True
            with torch.cuda.device(other_device):
                switch.close()
                switch.close()
                self.assertEqual(torch.cuda.current_device(), other_device)
        finally:
            pg.unregister_pre_hook(0)
            pg.unregister_post_hook(0)
        with self.assertRaisesRegex(dist.DistBackendError, "group is closed"):
            switch.dispatch(routing, tokens, weights, out=(received, scores, ids))
        with self.assertRaisesRegex(dist.DistBackendError, "group is closed"):
            routing.handle.get_num_recv_tokens()
        with self.assertRaisesRegex(dist.DistBackendError, "group is closed"):
            switch.create_routing(routing.topk_idx, layout="flat")
        del read_routing, routing, switch
        gc.collect()

    @skip_if_lt_x_gpu(2)
    def test_release_during_graph_capture(self):
        switch, routing = self._inputs()
        graph = torch.cuda.CUDAGraph()
        value = torch.zeros((), device="cuda")
        with torch.cuda.graph(graph):
            value.add_(1)
            with self.assertRaisesRegex(RuntimeError, "during CUDA Graph capture"):
                switch.create_routing(routing.topk_idx, layout="flat")
            del routing
        graph.replay()
        self.assertEqual(value.item(), 1)
        del graph
        routing = switch.create_routing(self._ids(), layout="flat")
        self.assertEqual(routing.handle.get_num_recv_tokens(), 16)

        original_stream = torch.cuda.current_stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            value.add_(1)
            with torch.cuda.stream(original_stream):
                if self.rank == 0:
                    del routing, switch
        graph.replay()
        self.assertEqual(value.item(), 2)
        del graph

        # Rank zero is done with the first group, but its peers still use it.
        self._switch()
        if self.rank != 0:
            del switch
            gc.collect()
            self.assertEqual(routing.handle.get_num_recv_tokens(), 16)
            del routing
        self._switch()

    @skip_if_lt_x_gpu(2)
    def test_create_on_nonblocking_debug_group(self):
        if not dist.is_gloo_available():
            self.skipTest("NCCL DETAIL wrapper requires Gloo")
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        options = dist.ProcessGroupNCCL2.Options()
        options.config.blocking = 0
        debug_level = dist.get_debug_level()
        dist.set_debug_level(dist.DebugLevel.DETAIL)
        try:
            group = dist.new_group(
                backend="nccl2", pg_options=options, device_id=device
            )
        finally:
            dist.set_debug_level(debug_level)
        self.addCleanup(dist.destroy_process_group, group)
        self.assertIsInstance(
            group._get_backend(device), dist.distributed_c10d._ProcessGroupWrapper
        )
        switch = self._switch(group=group)
        routing = switch.create_routing(self._ids(), layout="flat")
        self.assertEqual(routing.handle.get_num_recv_tokens(), 16)

    @skip_if_lt_x_gpu(2)
    def test_split_waits_for_parent_graph_cleanup(self):
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        options = dist.ProcessGroupNCCL2.Options()
        options.config.blocking = 0

        def capture(group):
            reduced = torch.ones(1, device=device)
            dist.all_reduce(reduced, group=group)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dist.all_reduce(reduced, group=group, async_op=True).wait()
            return graph

        group = dist.new_group(backend="nccl2", pg_options=options, device_id=device)
        self.addCleanup(dist.destroy_process_group, group)
        # Reset releases the graph's NCCL work asynchronously.
        capture(group).reset()
        switch = self._switch(group=group)
        routing = switch.create_routing(self._ids(), layout="flat")
        self.assertEqual(routing.handle.get_num_recv_tokens(), 16)
        doubles = torch.zeros(16, 16, device=device, dtype=torch.float64)
        with self.assertRaisesRegex(dist.DistBackendError, "invalid argument"):
            switch._ep._nccl_ep_combine(routing.handle, doubles, doubles.clone())
        with self.assertRaisesRegex(dist.DistBackendError, "group is closed"):
            routing.handle.get_num_recv_tokens()

        live_group = dist.new_group(
            backend="nccl2",
            pg_options=options,
            device_id=device,
            timeout=timedelta(seconds=5),
        )
        self.addCleanup(dist.destroy_process_group, live_group)
        self.addCleanup(capture(live_group).reset)
        with self.assertRaisesRegex(dist.DistBackendError, "destroy CUDA graphs"):
            self._switch(group=live_group)
        with self.assertRaisesRegex(dist.DistBackendError, "group is closed"):
            self._switch(group=live_group)

    @skip_if_lt_x_gpu(2)
    def test_destroy_process_group_ep_cleanup(self):
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        options = dist.ProcessGroupNCCL2.Options()
        options.lazy_init = True
        options.config.blocking = 0
        lazy_group = dist.new_group(
            backend="nccl-lazy", pg_options=options, device_id=device
        )

        def cleanup_lazy_group():
            if lazy_group in dist.distributed_c10d._world.pg_map:
                dist.destroy_process_group(lazy_group)

        self.addCleanup(cleanup_lazy_group)
        reduced = torch.ones(1, device=device)
        work = dist.all_reduce(reduced, group=lazy_group, async_op=True)
        switch = self._switch(close_on_cleanup=False, group=lazy_group)
        work.wait()
        self.assertEqual(reduced.item(), self.world_size)
        routing = switch.create_routing(self._ids(), layout="flat")
        dist.destroy_process_group(lazy_group)
        with self.assertRaisesRegex(dist.DistBackendError, "group is closed"):
            routing.handle.get_num_recv_tokens()
        switch.close()

        group = dist.new_group(backend="nccl2", device_id=device)

        def cleanup_group():
            if group in dist.distributed_c10d._world.pg_map:
                dist.destroy_process_group(group)

        self.addCleanup(cleanup_group)
        switch = self._switch(close_on_cleanup=False, group=group)
        routing = switch.create_routing(self._ids(), layout="flat")
        self.assertEqual(routing.handle.get_num_recv_tokens(), 16)
        torch.cuda.synchronize(device)
        dist.barrier(group)
        torch.cuda.synchronize(device)
        dist.barrier()
        backend = group._get_backend(device)
        self.assertNotEqual(backend.comm_ptr, 0)
        release = switch._ep._release_process_group
        release_attempts = []

        def fail_graceful_release(process_group, abort):
            self.assertIs(process_group, group)
            release_attempts.append(abort)
            if not abort:
                raise RuntimeError("injected NCCL EP cleanup error")
            release(process_group, abort)

        with patch.object(switch._ep, "_release_process_group", fail_graceful_release):
            with self.assertRaisesRegex(RuntimeError, "injected NCCL EP cleanup error"):
                dist.destroy_process_group(group)
        self.assertEqual(release_attempts, [False, True])
        self.assertEqual(backend.comm_ptr, 0)
        self.assertNotIn(group, dist.distributed_c10d._world.pg_map)
        self.assertNotIn(group, dist.distributed_c10d._world.pg_names)
        with self.assertRaisesRegex(dist.DistBackendError, "group is closed"):
            routing.handle.get_num_recv_tokens()
        switch.close()

    @skip_if_lt_x_gpu(2)
    def test_rejects_mismatched_shapes(self):
        # Every rank fails the same check before communicating, so none hangs.
        switch, routing = self._inputs()
        ep = switch._ep
        handle = routing.handle
        tokens, weights, received, scores, ids = self._buffers(self.rank)
        wide = tokens.new_zeros(16, 65)
        wide_received = received.new_zeros(received.shape[0], 65)
        unaligned = tokens.new_zeros(16, 60)
        unaligned_received = received.new_zeros(received.shape[0], 60)
        dispatch_cases = [
            ("tokens must have one row", tokens[:8], weights[:8], received, ids),
            ("above max_token_bytes", wide, weights, wide_received, ids),
            ("multiple of 16 bytes", unaligned, weights, unaligned_received, ids),
            ("topk_weights must be float32", tokens, weights.double(), received, ids),
            ("out_tokens must have at least", tokens, weights, received[:8], ids),
            (
                "match the token row width and dtype",
                tokens,
                weights,
                received.half(),
                ids,
            ),
            ("out_topk_idx must be", tokens, weights, received, ids[:8]),
            ("out_topk_idx must be int64", tokens, weights, received, ids.int()),
        ]
        for error, src, src_weights, dst, dst_ids in dispatch_cases:
            with self.assertRaisesRegex(ValueError, error):
                ep._nccl_ep_dispatch(handle, src, src_weights, dst, scores, dst_ids)
        with self.assertRaisesRegex(ValueError, "combine output must be"):
            ep._nccl_ep_combine(handle, received, tokens[:8].clone())
        with self.assertRaisesRegex(ValueError, "expert token dtype"):
            ep._nccl_ep_combine(handle, received, tokens.half().clone())
        with self.assertRaisesRegex(ValueError, "multiple of 16 bytes"):
            ep._nccl_ep_combine(handle, unaligned_received, unaligned)
        with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
            ep._nccl_ep_combine(None, received, tokens)
        with self.assertRaisesRegex(ValueError, "topk_idx must be"):
            switch.create_routing(self._ids()[:, 0], layout="flat")
        with self.assertRaisesRegex(ValueError, "positive power of two"):
            ep._NcclEpHandle.create(
                switch._group, self._ids(), None, ep.Layout.EXPERT_MAJOR, 3
            )
        pg = dist.distributed_c10d._get_default_group()
        with self.assertRaisesRegex(ValueError, "max_dispatch_tokens_per_rank"):
            TokenSwitchNCCL(pg, self.world_size * NCCL_EXPERTS_PER_RANK, 0, 16, 128)
        with self.assertRaisesRegex(ValueError, "max_token_bytes"):
            TokenSwitchNCCL(
                pg, self.world_size * NCCL_EXPERTS_PER_RANK, 16, 16, 1 << 32
            )
        solo_group = dist.new_group(ranks=[0], backend="nccl")
        if self.rank == 0:
            self.addCleanup(dist.destroy_process_group, solo_group)
            with self.assertRaisesRegex(ValueError, "experts per local NCCL team"):
                TokenSwitchNCCL(solo_group, 1, 16, 16, 128)


def _ep_roundtrip(test_case: TestCase, group: dist.ProcessGroup, phase: int):
    rank, size = group.rank(), group.size()
    switch = TokenSwitchNCCL(group, size * NCCL_EXPERTS_PER_RANK, 16, size * 16, 128)
    dst = (rank + 1) % size * NCCL_EXPERTS_PER_RANK
    ids = torch.full((16, 1), dst, device="cuda", dtype=torch.int64)
    routing = switch.create_routing(ids, layout="flat")
    test_case.assertEqual(routing.handle.get_num_recv_tokens(), 16)
    rows, src_rows = (
        torch.arange(16, device="cuda") + 16 * (r + size * phase) + 1
        for r in (rank, (rank - 1) % size)
    )
    tokens = rows[:, None].expand(16, 64).to(torch.bfloat16)
    received, scores, _ = switch.dispatch(
        routing, tokens, rows[:, None].float() / 128, size * 16
    )
    expected = src_rows[:, None].expand(16, 64).to(torch.bfloat16)
    test_case.assertEqual(received[:16], expected, rtol=0, atol=0)
    test_case.assertEqual(scores[:16], src_rows[:, None].float() / 128, rtol=0, atol=0)
    test_case.assertEqual(switch.combine(routing, received), tokens, rtol=0, atol=0)
    return switch, routing


def _assert_ep_switch_closed(test_case: TestCase, switch, routing) -> None:
    with test_case.assertRaisesRegex(dist.DistBackendError, "group is closed"):
        routing.handle.get_num_recv_tokens()
    switch.close()


def _reconfigure_options(
    store: dist.Store,
    group: dist.ProcessGroup,
    rank: int,
    uuid: int,
    ranks: list[int],
    timeout: timedelta,
    prefix: str,
) -> ReconfigureOptions:
    key = f"{prefix}/{uuid}"
    store.set(f"{key}/{rank}", group.get_reconfigure_handle())
    opts = ReconfigureOptions()
    opts.uuid = uuid
    opts.handles = [store.get(f"{key}/{r}").decode() for r in ranks]
    opts.timeout = timeout
    return opts


def _store_barrier(store: dist.Store, key: str, rank: int, ranks: list[int]) -> None:
    store.set(f"{key}/{rank}", "1")
    for r in ranks:
        store.get(f"{key}/{r}")


def _reconfigure_pg(
    store: dist.Store,
    group: dist.ProcessGroup,
    rank: int,
    uuid: int,
    ranks: list[int],
    timeout: timedelta,
    prefix: str,
) -> None:
    group.reconfigure(
        _reconfigure_options(store, group, rank, uuid, ranks, timeout, prefix)
    ).wait()


def _sync_pg(
    store: dist.Store,
    group: dist.ProcessGroup,
    device: torch.device,
    key: str,
    rank: int,
    ranks: list[int],
) -> None:
    torch.cuda.synchronize(device)
    dist.barrier(group)
    torch.cuda.synchronize(device)
    _store_barrier(store, key, rank, ranks)


@requires_nccl_ep()
class TokenSwitchAbandonCommTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    @property
    def world_size(self) -> int:
        return 2

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    def tearDown(self) -> None:
        super().tearDown()
        try:
            os.unlink(self.file_name)
        except OSError:
            pass

    @requires_nccl_version((2, 28), "Need NCCL 2.28+ for reconfigure")
    @skip_if_lt_x_gpu(2)
    def test_reconfigure_after_abort_and_borrow_abandon_with_registered_memory(self):
        # End-to-end TORCH_NCCL2_RECONFIGURE_SHRINK_GROW=0 recovery with real
        # TokenSwitchNCCL dispatch/combine + live registered MemPool memory:
        # (a) reconfigure() abandons old comm on borrow drain timeout;
        # (b) _abort_process_group() bounds drain timeout, abandons comm and keeps
        #     unfinished work inputs alive -> reconfigure;
        # (c) abort() of a non-reconfigurable subgroup, and finalize() through
        #     shutdown() of the reconfigurable WORLD group, abandon the same way.
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        timeout = timedelta(seconds=30)
        all_ranks = list(range(self.world_size))
        store = dist.FileStore(self.file_name, self.world_size)
        store.set_timeout(timeout)
        prefix = "token_switch_reconfigure"
        with patch.dict(os.environ, {"TORCH_NCCL2_RECONFIGURE_SHRINK_GROW": "0"}):
            dist.init_process_group(
                backend="nccl2",
                store=store,
                rank=self.rank,
                world_size=self.world_size,
                timeout=timeout,
                enable_reconfigure=True,
                device_id=device,
            )
            ep = _import_nccl_ep()
            try:
                group = dist.group.WORLD
                _reconfigure_pg(store, group, self.rank, 1, all_ranks, timeout, prefix)
                backend = group._get_backend(device)
                self.assertNotEqual(backend.comm_ptr, 0)

                pool = torch.cuda.MemPool()
                backend.register_mem_pool(pool)
                with torch.cuda.use_mem_pool(pool):
                    live = torch.ones(1024, device=device)

                ep1 = _ep_roundtrip(self, group, phase=1)
                _sync_pg(store, group, device, "pre_reconfigure", self.rank, all_ranks)

                # (a) Reconfigure abandons the old comm on borrow drain timeout.
                opts = _reconfigure_options(
                    store, group, self.rank, 2, all_ranks, timeout, prefix
                )
                borrow = ep._borrow_comm_for_testing(group)
                self.assertIsNotNone(borrow)
                try:
                    with patch.dict(
                        os.environ,
                        {"TORCH_NCCL_COMM_BORROW_DRAIN_TIMEOUT_MILSEC": "500"},
                    ):
                        t0 = time.monotonic()
                        group.reconfigure(opts).wait()
                        elapsed = time.monotonic() - t0
                    self.assertGreaterEqual(elapsed, 0.4)
                finally:
                    borrow.release()
                self.assertNotEqual(backend.comm_ptr, 0)
                _assert_ep_switch_closed(self, *ep1)
                ep2 = _ep_roundtrip(self, group, phase=2)

                def abandon(pg, teardown):
                    borrow = ep._borrow_comm_for_testing(pg)
                    self.assertIsNotNone(borrow)
                    try:
                        with patch.dict(os.environ, drain):
                            t0 = time.monotonic()
                            teardown()
                            self.assertGreaterEqual(time.monotonic() - t0, 0.1)
                    finally:
                        borrow.release()

                # (c) Before (b) unregisters every group, abort a subgroup.
                drain = {"TORCH_NCCL_COMM_BORROW_DRAIN_TIMEOUT_MILSEC": "150"}
                sub = dist.new_group(backend="nccl2", device_id=device)
                abandon(sub, lambda: dist.distributed_c10d._abort_process_group(sub))
                _sync_pg(store, group, device, "pre_abort", self.rank, all_ranks)

                # (b) Rank 0 aborts while its all-reduce waits for rank 1.
                borrow = ep._borrow_comm_for_testing(group)
                self.assertIsNotNone(borrow)
                pending = torch.ones(1, device=device)
                if self.rank == 0:
                    work = dist.all_reduce(pending, async_op=True)
                else:
                    _store_barrier(store, "phase_b_abandoned", self.rank, all_ranks)
                    dist.all_reduce(pending)
                try:
                    with patch.dict(
                        os.environ,
                        {"TORCH_NCCL_COMM_BORROW_DRAIN_TIMEOUT_MILSEC": "150"},
                    ):
                        t0 = time.monotonic()
                        dist.distributed_c10d._abort_process_group(group)
                        elapsed = time.monotonic() - t0
                    self.assertGreaterEqual(elapsed, 0.1)
                    self.assertEqual(backend.comm_ptr, 0)
                    self.assertIsNone(ep._borrow_comm_for_testing(group))
                    self.assertEqual(group.get_reconfigure_handle().split(":")[2], "-1")
                finally:
                    borrow.release()
                if self.rank == 0:
                    _store_barrier(store, "phase_b_abandoned", self.rank, all_ranks)
                    pending_ref = weakref.ref(pending)
                    del pending, work
                _reconfigure_pg(store, group, self.rank, 3, all_ranks, timeout, prefix)
                self.assertNotEqual(backend.comm_ptr, 0)
                if self.rank == 0:
                    gc.collect()
                    self.assertIsNotNone(pending_ref())
                _assert_ep_switch_closed(self, *ep2)
                ep3 = _ep_roundtrip(self, group, phase=3)
                ep3[0].close()

                backend.deregister_mem_pool(pool)
                del live, pool
                abandon(group, group.shutdown)
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()


@requires_nccl_ep()
@unittest.skipIf(torch.cuda.device_count() < 3, "requires at least 3 GPUs")
class TokenSwitchAbandonShrinkGrowTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    @property
    def world_size(self) -> int:
        return 3

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    def tearDown(self) -> None:
        super().tearDown()
        try:
            os.unlink(self.file_name)
        except OSError:
            pass

    @requires_nccl_version((2, 29), "Need NCCL 2.29+ for shrink/grow reconfigure")
    @skip_if_lt_x_gpu(3)
    def test_shrink_grow_reconfigure_after_borrow_abandon_with_registered_memory(self):
        # End-to-end TORCH_NCCL2_RECONFIGURE_SHRINK_GROW=1 recovery with real
        # TokenSwitchNCCL dispatch/combine + registered MemPool memory:
        # (1) tail-rank abort + borrow abandon -> 3-rank shrink/grow recovery;
        # (2) all-rank abort + borrow abandon -> fresh-init on [0, 1], grow to 3;
        # (3) quorum-formed borrow drain timeout during shrink -> raises, resets
        #     uuid to -1, and re-collection recovers.
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        timeout = timedelta(seconds=30)
        store = dist.FileStore(self.file_name, self.world_size)
        store.set_timeout(timeout)
        all_ranks, sub_ranks, prefix = [0, 1, 2], [0, 1], "token_switch_shrink_grow"
        with patch.dict(
            os.environ,
            {
                "TORCH_NCCL2_RECONFIGURE_SHRINK_GROW": "1",
                "TORCH_NCCL_COMM_BORROW_DRAIN_TIMEOUT_MILSEC": "150",
            },
        ):
            dist.init_process_group(
                backend="nccl2",
                store=store,
                rank=self.rank,
                world_size=self.world_size,
                timeout=timeout,
                enable_reconfigure=True,
                device_id=device,
            )
            ep = _import_nccl_ep()
            try:
                group = dist.group.WORLD
                _reconfigure_pg(store, group, self.rank, 1, all_ranks, timeout, prefix)
                backend = group._get_backend(device)
                self.assertNotEqual(backend.comm_ptr, 0)

                pool = torch.cuda.MemPool()
                backend.register_mem_pool(pool)
                with torch.cuda.use_mem_pool(pool):
                    live = torch.ones(1024, device=device)

                ep1 = _ep_roundtrip(self, group, phase=1)
                _sync_pg(store, group, device, "phase1_pre_abort", self.rank, all_ranks)

                # (1) Rank 2 abandons via abort() + held borrow; [0, 1] shrink/grow with 2.
                if self.rank == 2:
                    borrow = ep._borrow_comm_for_testing(group)
                    self.assertIsNotNone(borrow)
                    try:
                        group.abort()
                        self.assertEqual(backend.comm_ptr, 0)
                        self.assertEqual(
                            group.get_reconfigure_handle().split(":")[2], "-1"
                        )
                    finally:
                        borrow.release()
                _reconfigure_pg(store, group, self.rank, 2, all_ranks, timeout, prefix)
                _assert_ep_switch_closed(self, *ep1)
                ep2 = _ep_roundtrip(self, group, phase=2)
                _sync_pg(store, group, device, "phase2_pre_abort", self.rank, all_ranks)

                # (2) All ranks abandon; [0, 1] fresh-init because uuid reset to -1, then grow.
                ep3 = None
                if self.rank in sub_ranks:
                    borrow = ep._borrow_comm_for_testing(group)
                    self.assertIsNotNone(borrow)
                    try:
                        _store_barrier(store, "phase2_borrowed", self.rank, all_ranks)
                        group.abort()
                        self.assertEqual(backend.comm_ptr, 0)
                        self.assertEqual(
                            group.get_reconfigure_handle().split(":")[2], "-1"
                        )
                    finally:
                        borrow.release()
                    _reconfigure_pg(
                        store, group, self.rank, 3, sub_ranks, timeout, prefix
                    )
                    _assert_ep_switch_closed(self, *ep2)
                    ep3 = _ep_roundtrip(self, group, phase=3)
                    _sync_pg(
                        store, group, device, "phase2_post_ep3", self.rank, sub_ranks
                    )
                else:
                    _store_barrier(store, "phase2_borrowed", self.rank, all_ranks)
                    group.abort()
                    _assert_ep_switch_closed(self, *ep2)

                _reconfigure_pg(store, group, self.rank, 4, all_ranks, timeout, prefix)
                if ep3 is not None:
                    _assert_ep_switch_closed(self, *ep3)
                ep4 = _ep_roundtrip(self, group, phase=4)
                _sync_pg(
                    store, group, device, "phase3_pre_reconfigure", self.rank, all_ranks
                )

                # (3) Quorum [0, 1] fails to drain during shrink -> raises, resets uuid to -1.
                ep5 = None
                if self.rank in sub_ranks:
                    opts = _reconfigure_options(
                        store, group, self.rank, 5, sub_ranks, timeout, prefix
                    )
                    borrow = ep._borrow_comm_for_testing(group)
                    self.assertIsNotNone(borrow)
                    try:
                        t0 = time.monotonic()
                        with self.assertRaisesRegex(
                            RuntimeError, "abandoned after a borrow drain timeout"
                        ):
                            group.reconfigure(opts).wait()
                        elapsed = time.monotonic() - t0
                        self.assertGreaterEqual(elapsed, 0.1)
                        self.assertEqual(backend.comm_ptr, 0)
                        self.assertEqual(
                            group.get_reconfigure_handle().split(":")[2], "-1"
                        )
                    finally:
                        borrow.release()
                    _reconfigure_pg(
                        store, group, self.rank, 6, sub_ranks, timeout, prefix
                    )
                    _assert_ep_switch_closed(self, *ep4)
                    ep5 = _ep_roundtrip(self, group, phase=5)
                    _sync_pg(
                        store, group, device, "phase3_post_ep5", self.rank, sub_ranks
                    )

                _reconfigure_pg(store, group, self.rank, 7, all_ranks, timeout, prefix)
                _assert_ep_switch_closed(self, *(ep5 if ep5 is not None else ep4))
                ep6 = _ep_roundtrip(self, group, phase=6)
                ep6[0].close()
                backend.deregister_mem_pool(pool)
                del live, pool
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()


class TestRoutingUpdate(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_update_reuses_handle_and_normalizes_topk_idx(self):
        native = Mock()
        handle = native._NcclEpHandle.create.return_value
        seen = []
        noncontig = torch.arange(8, dtype=torch.int64).view(2, 4).t()
        self.assertFalse(noncontig.is_contiguous())
        counts = torch.zeros(2, dtype=torch.int32)

        def create(group, ids, out_counts, layout, alignment):
            seen.append(ids)
            return handle

        def update(native_handle, ids, out_counts):
            self.assertIs(native_handle, handle)
            self.assertIsNot(out_counts, counts)
            seen.append(ids)
            out_counts.fill_(3)

        native._NcclEpHandle.create.side_effect = create
        native._nccl_ep_update_handle.side_effect = update
        with patch(
            "torch.distributed._token_switch._import_nccl_ep", return_value=native
        ):
            switch = TokenSwitchNCCL(Mock(), 2, 4, 4, 128)
            routing = switch.create_routing(noncontig, counts, layout="flat")
            with self.assertRaisesRegex(ValueError, "token_counts must be contiguous"):
                switch.update_routing(routing, noncontig, counts[:1].expand_as(counts))
            with torch.inference_mode():
                inference_counts = torch.empty_like(counts)
            with self.assertRaisesRegex(ValueError, "outside inference mode"):
                switch.create_routing(noncontig, inference_counts, layout="flat")
            native._NcclEpHandle.create.assert_called_once()
            with self.assertRaisesRegex(ValueError, "outside inference mode"):
                switch.update_routing(routing, noncontig, inference_counts)

            @torch.compile(backend="eager", fullgraph=True)
            def refresh(new_counts):
                switch.update_routing(routing, noncontig, new_counts)
                return new_counts

            with self.assertRaisesRegex(ValueError, "outside inference mode"):
                refresh(inference_counts)
            native._nccl_ep_update_handle.assert_not_called()
            self.assertIs(routing.handle, handle)
            updated = switch.update_routing(routing, noncontig)
        self.assertEqual(len(seen), 2)
        for tensor in seen:
            self.assertTrue(tensor.is_contiguous())
            self.assertEqual(tensor, noncontig)
        self.assertEqual(counts, torch.full_like(counts, 3))
        self.assertIs(updated.handle, handle)
        self.assertEqual(updated.layout, routing.layout)

    def test_routing_dataclass_compatibility_and_isolation(self):
        handle = object()
        idx = torch.zeros(1, dtype=torch.int64)
        r1 = Routing(handle, idx)
        self.assertEqual(r1, Routing(handle, idx))
        self.assertEqual(hash(r1), hash(Routing(handle, idx)))
        self.assertFalse(hasattr(r1, "_opaque_handle"))
        self.assertEqual(
            replace(r1, layout="expert_major"), Routing(handle, idx, "expert_major")
        )

        native = Mock()
        counts = torch.zeros(2, dtype=torch.int32)
        with patch(
            "torch.distributed._token_switch._import_nccl_ep", return_value=native
        ):
            switch = TokenSwitchNCCL(Mock(), 2, 4, 4, 128)
            nccl_routing = switch.create_routing(
                torch.zeros(4, 1, dtype=torch.int64), counts, layout="flat"
            )
            nccl_replaced = replace(nccl_routing, layout="expert_major")
            self.assertIs(nccl_replaced._opaque_handle, nccl_routing._opaque_handle)
            self.assertIs(nccl_replaced._per_expert_token_counts, counts)
            self.assertEqual(copy.copy(nccl_routing), nccl_routing)
            nccl_fields = {f.name: f for f in fields(type(nccl_routing))}
            self.assertTrue(nccl_fields["_opaque_handle"].kw_only)
            self.assertTrue(nccl_fields["_per_expert_token_counts"].kw_only)

            rebound = replace(nccl_routing, handle=object())
            self.assertIsNot(rebound._opaque_handle, nccl_routing._opaque_handle)
            self.assertIsNone(rebound._per_expert_token_counts)

            updated = switch.update_routing(
                nccl_routing, torch.ones(4, 1, dtype=torch.int64)
            )
        self.assertIn("_NCCLRouting", repr(nccl_routing))
        self.assertEqual(copy.copy(nccl_routing), nccl_routing)
        self.assertNotEqual(nccl_routing, updated)
        self.assertIsInstance(hash(nccl_routing), int)

    def test_quantized_ops_normalize_and_validate_inputs(self):
        native = Mock()
        seen = []
        native._nccl_ep_dispatch_quantized.side_effect = (
            lambda h, tok, sc, wt, *out: seen.extend([tok, wt])
        )
        native._nccl_ep_combine_quantized.side_effect = lambda h, tok, out: seen.append(
            tok
        )
        native._nccl_ep_dispatch_backward_quantized.side_effect = (
            lambda h, tok, sc, *out: seen.append(tok)
        )
        native._nccl_ep_combine_backward_quantized.side_effect = (
            lambda h, tok, wt, *out: seen.extend([tok, wt])
        )
        with patch(
            "torch.distributed._token_switch._import_nccl_ep", return_value=native
        ):
            switch = TokenSwitchNCCL(Mock(), 2, 4, 8, 1024)
            routing = switch.create_routing(
                torch.zeros(4, 2, dtype=torch.int64), layout="flat"
            )
            em_r = switch.create_routing(
                torch.zeros(4, 2, dtype=torch.int64), layout="expert_major"
            )
            nc_fp8 = (
                torch.arange(4 * 512, dtype=torch.uint8)
                .view(512, 4)
                .t()
                .view(torch.float8_e4m3fn)
            )
            nc_bf16 = torch.arange(4 * 512, dtype=torch.bfloat16).view(512, 4).t()
            nc_wt = torch.arange(8, dtype=torch.float32).view(2, 4).t()
            nc_slot_wt = torch.arange(8, dtype=torch.float32)[::2]
            scales = torch.ones(4, 16, dtype=torch.uint8)
            switch.dispatch_quantized(routing, nc_fp8, scales, nc_wt, 8)
            switch.combine_quantized(em_r, nc_bf16)
            switch.dispatch_backward_quantized(routing, nc_fp8, scales, 8)
            switch.combine_backward_quantized(em_r, nc_bf16, nc_slot_wt)
            for tensor, exp in zip(
                seen, [nc_fp8, nc_wt, nc_bf16, nc_fp8, nc_bf16, nc_slot_wt], strict=True
            ):
                self.assertTrue(tensor.is_contiguous())
                self.assertEqual(tensor, exp, rtol=0, atol=0)

            tokens = torch.zeros(4, 512, dtype=torch.float8_e4m3fn)
            weights = torch.ones(4, 2, dtype=torch.float32)
            ok_bf16 = torch.zeros(8, 512, dtype=torch.bfloat16)
            dq, dbq = switch.dispatch_quantized, switch.dispatch_backward_quantized
            cq, cbq = switch.combine_quantized, switch.combine_backward_quantized

            def z(*s, d=torch.uint8):
                return torch.zeros(*s, dtype=d)

            f8, bf, f32 = torch.float8_e4m3fn, torch.bfloat16, torch.float32
            nc_sc = z(16, 4).t()
            invalid = [
                (
                    "max_recv_tokens_per_rank",
                    lambda: dq(routing, tokens, scales, weights, 4),
                ),
                ("max_recv_tokens_per_rank", lambda: dbq(routing, tokens, scales, 4)),
                (
                    "tokens must be 2D",
                    lambda: dq(routing, z(4, d=f8), scales, weights, 8),
                ),
                ("scales must be 2D", lambda: dq(routing, tokens, z(4), weights, 8)),
                (
                    "one row per token row",
                    lambda: dq(routing, tokens, z(3, 16), weights, 8),
                ),
                (
                    r"\.view\(torch\.uint8\)",
                    lambda: dq(
                        routing, tokens, z(4, 16, d=torch.float8_e8m0fnu), weights, 8
                    ),
                ),
                (
                    "unsupported scale dtype",
                    lambda: dq(routing, tokens, z(4, 16, d=torch.bool), weights, 8),
                ),
                (
                    "scales must be contiguous",
                    lambda: dq(routing, tokens, nc_sc, weights, 8),
                ),
                ("scales must be contiguous", lambda: dbq(routing, tokens, nc_sc, 8)),
                (
                    "positive multiple of 16 bytes",
                    lambda: dq(routing, tokens, z(4, 8), weights, 8),
                ),
                ("2D BF16 tokens", lambda: cq(routing, z(8, 512, d=torch.float16))),
                ("2D BF16 tokens", lambda: cq(routing, z(512, d=bf))),
                ("positive multiple of 512", lambda: cq(routing, z(8, 256, d=bf))),
                ("positive multiple of 512", lambda: cq(routing, z(8, 0, d=bf))),
                (
                    "1056 bytes, above max_token_bytes",
                    lambda: cq(routing, z(8, 1024, d=bf)),
                ),
                (
                    "1056 bytes, above max_token_bytes",
                    lambda: cbq(routing, z(8, 1024, d=bf), z(8, 2, d=f32)),
                ),
                ("float32", lambda: cbq(em_r, ok_bf16, z(8, d=bf))),
                ("expert_major routing", lambda: cbq(routing, ok_bf16, z(8, 2, d=f32))),
                (r"1D \[slots\]", lambda: cbq(em_r, ok_bf16, z(8, 2, d=f32))),
                (r"1D \[slots\]", lambda: cbq(em_r, ok_bf16, z(7, d=f32))),
            ]
            seen.clear()
            for regex, fn in invalid:
                with self.assertRaisesRegex(ValueError, regex):
                    fn()
            self.assertEqual(seen, [])


def _source_rows(rank):
    return torch.arange(16, device="cuda") + 16 * rank + 1


def _quantized_rows(rank, variant=0):
    # Vary exact FP8 values (including negative signs) across columns and
    # distinct E8M0 exponents across all 16 scale blocks per row. Every block
    # spans magnitudes 1..7 so MXFP8 combine roundtrips bit-exactly in BF16.
    row = torch.arange(16, device="cuda")[:, None]
    col = torch.arange(512, device="cuda")[None, :]
    in_block = col % 32
    mag = ((row + in_block + variant) % 7 + 1).float()
    sign = torch.where(((row + col + variant) % 2) == 0, 1.0, -1.0)
    payload = (sign * mag).to(torch.float8_e4m3fn)
    block = torch.arange(16, device="cuda")[None, :]
    scales = (127 + ((rank * 4 + row // 4 + block + variant * 3) % 16) - 8).to(
        torch.uint8
    )
    # Encode a unique (rank, row, variant) fingerprint into column 0 and block 0.
    scales = scales.clone()
    scales[:, 0] = (120 + (rank * 2 + variant) * 2 + (row[:, 0] // 8)).to(torch.uint8)
    payload = payload.clone()
    payload[:, 0] = ((row[:, 0] % 7) + 1).float().to(torch.float8_e4m3fn)
    return payload.contiguous(), scales.contiguous()


def _sorted_quantized_rows(payload, scales):
    p = payload.view(torch.uint8)
    active = (scales.int().sum(dim=1) + p.int().sum(dim=1)) != 0
    p, scales = p[active], scales[active]
    key = scales[:, 0].to(torch.int64) * 256 + p[:, 0].to(torch.int64)
    key = key * 256 + scales[:, 7].to(torch.int64)
    key = key * 256 + p[:, 33].to(torch.int64)
    return torch.cat((p, scales), dim=1)[key.argsort()]


@requires_nccl_ep()
class TokenSwitchRoutingTest(MultiProcContinuousTest):
    hw_classification = HardwareClassification.CUDA

    @classmethod
    def backend_str(cls, device):
        return "nccl"

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        if symm_mem.get_backend(torch.device("cuda", rank)) != "NCCL":
            symm_mem.set_backend("NCCL")
        super()._init_pg(rank, world_size, rdvz_file)

    def _switch(
        self,
        max_token_bytes=128,
        max_recv_tokens_per_rank=None,
        *,
        group=None,
        **kwargs,
    ):
        torch.cuda.set_device(self.rank)
        if max_recv_tokens_per_rank is None:
            max_recv_tokens_per_rank = self.world_size * 16
        if group is None:
            group = dist.distributed_c10d._get_default_group()
        switch = TokenSwitchNCCL(
            group,
            self.world_size * NCCL_EXPERTS_PER_RANK,
            16,
            max_recv_tokens_per_rank,
            max_token_bytes,
            **kwargs,
        )
        self.addCleanup(switch.close)
        return switch

    def _routing(self, switch, dtype, layout="flat", **kwargs):
        ids = torch.full(
            (16, 1), self.rank * NCCL_EXPERTS_PER_RANK, device="cuda", dtype=dtype
        )
        counts = torch.zeros(NCCL_EXPERTS_PER_RANK, device="cuda", dtype=torch.int32)
        routing = switch.create_routing(ids, counts, layout=layout, **kwargs)
        return ids, counts, routing

    def _phase_destination(self, phase, rank=None):
        if rank is None:
            rank = self.rank
        step = phase // 2
        if phase % 2:
            return step % self.world_size
        return (rank + step + 1) % self.world_size

    def _phase_sources(self, phase):
        return [
            source
            for source in range(self.world_size)
            if self._phase_destination(phase, source) == self.rank
        ]

    def _warmup(self, fn):
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(warmup)

    def _check_received(self, received, sources):
        values = received[:, 0].float()
        values = values[values != 0].sort().values
        empty = torch.empty(0, dtype=torch.int64, device="cuda")
        expected = torch.cat([empty, *map(_source_rows, sources)]).float()
        self.assertEqual(values, expected.sort().values, rtol=0, atol=0)

    def _check_counts(self, counts, sources):
        expected_counts = torch.zeros_like(counts)
        expected_counts[0] = 16 * len(sources)
        self.assertEqual(counts, expected_counts)

    @skip_if_lt_x_gpu(2)
    def test_changing_routes_eager_compile_and_graph(self):
        self.addCleanup(torch._dynamo.reset)
        for layout, dtype in (("flat", torch.int64), ("expert_major", torch.int32)):
            torch._dynamo.reset()
            switch = self._switch()
            ids, counts, routing = self._routing(switch, dtype, layout)
            self.assertFalse(hasattr(routing.handle, "update"))
            with self.assertRaisesRegex(TypeError, "int32 or int64"):
                switch.update_routing(routing, ids.float(), counts)
            with self.assertRaisesRegex(ValueError, "original top-k shape"):
                switch.update_routing(routing, ids[:8], counts)
            with self.assertRaisesRegex(ValueError, "original device"):
                switch.update_routing(routing, torch.zeros(16, 1, dtype=dtype), counts)
            if layout == "expert_major":
                with self.assertRaisesRegex(ValueError, "per-expert token counts"):
                    switch.update_routing(routing, ids)

            # Eager out= roundtrip and backward with changing routes.
            rows = _source_rows(self.rank)[:, None]
            tokens = rows.expand(16, 64).to(torch.bfloat16)
            weights = rows.float() / 128
            capacity = self.world_size * 16
            outputs = switch._alloc_dispatch_outputs(
                routing, tokens, weights, capacity, 64, 1
            )
            combined = torch.zeros_like(tokens)
            token_grads = torch.zeros_like(tokens)
            weight_grads = torch.zeros_like(weights)
            expert_grads = torch.zeros_like(outputs[0])
            for phase in range(2):
                dest = self._phase_destination(phase)
                ids.fill_(dest * NCCL_EXPERTS_PER_RANK)
                counts.fill_(-1)
                updated = switch.update_routing(
                    routing, ids, counts if layout == "expert_major" else None
                )
                for output in outputs:
                    if output is not None:
                        output.zero_()
                switch.dispatch(updated, tokens, weights, out=outputs)
                combined.fill_(float("nan"))
                switch.combine(updated, outputs[0], out=combined)
                token_grads.fill_(float("nan"))
                weight_grads.fill_(float("nan"))
                switch._dispatch_backward(
                    updated, outputs[0], outputs[1], token_grads, weight_grads
                )
                expert_grads.zero_()
                switch._combine_backward(updated, tokens, expert_grads)
                self.assertEqual(combined, tokens, rtol=0, atol=0)
                self.assertEqual(token_grads, tokens, rtol=0, atol=0)
                self.assertEqual(weight_grads, weights, rtol=0, atol=0)
                self.assertEqual(expert_grads, outputs[0], rtol=0, atol=0)
                sources = self._phase_sources(phase)
                self._check_received(outputs[0], sources)
                self.assertEqual(
                    outputs[1].flatten(), outputs[0][:, 0].float() / 128, rtol=0, atol=0
                )
                self._check_counts(counts, sources)

            # Fullgraph torch.compile + CUDA Graph replay with routing-sensitive grads.
            grad_tokens = rows.expand(16, 64).to(torch.bfloat16).requires_grad_()
            grad_weights = (rows.float() / 128).requires_grad_()
            grad_tokens.grad = torch.zeros_like(grad_tokens)
            grad_weights.grad = torch.zeros_like(grad_weights)
            rank_scale = float(self.rank + 1)

            def forward(t, w, cur_ids):
                upd = switch.update_routing(routing, cur_ids, counts)
                rec, sc, _ = switch.dispatch(upd, t, w, capacity)
                scaled = (rec.float() * rank_scale).to(rec.dtype)
                return switch.combine(upd, scaled), sc, rec

            compiled = torch.compile(forward, fullgraph=True)

            def train_step():
                grad_tokens.grad.zero_()
                grad_weights.grad.zero_()
                out, sc, rec = compiled(grad_tokens, grad_weights, ids)
                token_scale = grad_tokens.detach().float()
                score_scale = rec.detach()[:, 0].float().view_as(sc) * rank_scale
                loss = (out.float() * token_scale).sum() + (sc * score_scale).sum()
                loss.backward()
                return out, rec, sc

            def verify_phase(phase, out, rec, sc):
                dest_scale = float(self._phase_destination(phase) + 1)
                expected = (rows.float() * dest_scale).expand(16, 64).to(torch.bfloat16)
                self.assertEqual(out, expected, rtol=0, atol=0)
                self.assertEqual(grad_tokens.grad, expected, rtol=0, atol=0)
                self.assertEqual(
                    grad_weights.grad, rows.float() * dest_scale, rtol=0, atol=0
                )
                sources = self._phase_sources(phase)
                self._check_received(rec, sources)
                self.assertEqual(sc.flatten(), rec[:, 0].float() / 128, rtol=0, atol=0)
                self._check_counts(counts, sources)

            for phase in range(2):
                ids.fill_(self._phase_destination(phase) * NCCL_EXPERTS_PER_RANK)
                counts.fill_(-1)
                out, rec, sc = train_step()
                verify_phase(phase, out, rec, sc)
            del out, rec, sc

            self._warmup(train_step)
            graph = torch.cuda.CUDAGraph()
            self.addCleanup(graph.reset)
            with torch.cuda.graph(graph):
                out, rec, sc = train_step()
            # Replay must overwrite the shared output storage on every phase.
            for phase in range(self.world_size + 2):
                ids.fill_(self._phase_destination(phase) * NCCL_EXPERTS_PER_RANK)
                out.detach().fill_(float("nan"))
                rec.detach().fill_(float("nan"))
                sc.detach().fill_(float("nan"))
                counts.fill_(-1)
                graph.replay()
                verify_phase(phase, out, rec, sc)
            graph.reset()
            del graph, out, rec, sc
            gc.collect()
            switch.close()
            gc.collect()

    @skip_if_lt_x_gpu(2)
    def test_quantized_fullgraph_changing_routes(self):
        self.addCleanup(torch._dynamo.reset)
        torch._dynamo.reset()
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        options = dist.ProcessGroupNCCL2.Options()
        options.config.blocking = 1
        group = dist.new_group(backend="nccl2", pg_options=options, device_id=device)
        self.addCleanup(dist.destroy_process_group, group)
        capacity = ((self.world_size * 16 + 31) // 32) * 32
        # The explicit SDK flow must override the environment's incompatible flow.
        with patch.dict(os.environ, {"NCCL_EP_HT_PULL_PUSH": "1"}):
            switch = self._switch(
                1024,
                max_recv_tokens_per_rank=capacity,
                group=group,
                ht_flow="push_pull",
            )
        ids, counts, routing = self._routing(
            switch, torch.int32, layout="expert_major", alignment=32
        )
        payload, scales = _quantized_rows(self.rank, variant=0)
        bwd_payload, bwd_scales = _quantized_rows(self.rank, variant=1)
        if self.rank == 0:
            # Rank-local symmetric allocation must not trigger rendezvous.
            scales = symm_mem.empty(
                *scales.shape, dtype=scales.dtype, device=device
            ).copy_(scales)
            bwd_scales = symm_mem.empty(
                *bwd_scales.shape, dtype=bwd_scales.dtype, device=device
            ).copy_(bwd_scales)
            payload = symm_mem.empty(
                *payload.shape, dtype=payload.dtype, device=device
            ).copy_(payload)
            bwd_payload = symm_mem.empty(
                *bwd_payload.shape, dtype=bwd_payload.dtype, device=device
            ).copy_(bwd_payload)
        weights = torch.arange(16, device="cuda", dtype=torch.float32).reshape(16, 1)
        weights = weights / 1000 + self.rank / 17

        def decode(data, scale):
            factors = torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
            return (data.float() * factors).bfloat16()

        expected_fwd = decode(payload, scales)
        expected_bwd = decode(bwd_payload, bwd_scales)
        expected_score_grads = weights * 2 + 0.25

        # Verify MXFP8 combine and combine_backward overwrite every source
        # token row and score-grad slot (including -1 routes) even when
        # new_empty returns NaN-poisoned storage.
        orig_new_empty = torch.Tensor.new_empty

        def nan_new_empty(tensor, *shape, **kwargs):
            out = orig_new_empty(tensor, *shape, **kwargs)
            if out.is_floating_point():
                out.fill_(float("nan"))
            return out

        def check_poisoned_outputs(routing, weights):
            with patch.object(torch.Tensor, "new_empty", nan_new_empty):
                received, scores, _, received_scales = switch.dispatch_quantized(
                    routing, payload, scales, weights, capacity
                )
                decoded = decode(received, received_scales)
                if self.rank == 0:
                    decoded = symm_mem.empty(
                        *decoded.shape, dtype=decoded.dtype, device=device
                    ).copy_(decoded)
                combined = switch.combine_quantized(routing, decoded)
                token_grads, score_grads = switch.combine_backward_quantized(
                    routing, decoded, scores * 2 + 0.25
                )
            unrouted = routing.topk_idx == -1
            expected_tokens = expected_fwd.masked_fill(unrouted.all(1, keepdim=True), 0)
            expected_scores = (weights * 2 + 0.25).masked_fill(unrouted, 0)
            self.assertEqual(combined, expected_tokens, rtol=0, atol=0)
            self.assertEqual(token_grads, expected_tokens, rtol=0, atol=0)
            self.assertEqual(score_grads, expected_scores, rtol=0, atol=0)

        nan_ids = ids.clone()
        nan_ids[0, 0] = -1
        routing = switch.update_routing(routing, nan_ids, counts)
        check_poisoned_outputs(routing, weights)

        # Leave one row unrouted and alternate the valid top-k slot on
        # the other rows so both zeroing and slot order are observable.
        partial_ids = ids.new_full((16, 2), -1)
        remote_expert = (self.rank + 1) % self.world_size * NCCL_EXPERTS_PER_RANK
        partial_ids[1::2, 0] = remote_expert
        partial_ids[2::2, 1] = remote_expert
        partial_routing = switch.create_routing(
            partial_ids, torch.empty_like(counts), layout="expert_major", alignment=32
        )
        check_poisoned_outputs(
            partial_routing, torch.cat((weights, weights + 0.125), 1)
        )

        def protocol(payload, scales, bwd_payload, bwd_scales, weights, ids):
            updated = switch.update_routing(routing, ids, counts)
            received, scores, _, received_scales = switch.dispatch_quantized(
                updated, payload, scales, weights, capacity
            )
            decoded = decode(received, received_scales)
            combined = switch.combine_quantized(updated, decoded)
            grad_data, grad_scales = switch.dispatch_backward_quantized(
                updated, bwd_payload, bwd_scales, capacity
            )
            grad_scores = scores * 2 + 0.25
            token_grads, score_grads = switch.combine_backward_quantized(
                updated, decode(grad_data, grad_scales), grad_scores
            )
            return (
                combined,
                token_grads,
                score_grads,
                decoded,
                received,
                received_scales,
                grad_data,
                grad_scales,
            )

        compiled = torch.compile(protocol, fullgraph=True)
        self._warmup(
            lambda: compiled(payload, scales, bwd_payload, bwd_scales, weights, ids)
        )
        graph = torch.cuda.CUDAGraph()
        self.addCleanup(graph.reset)
        with torch.cuda.graph(graph):
            outputs = compiled(payload, scales, bwd_payload, bwd_scales, weights, ids)
        for phase in range(self.world_size + 2):
            ids.fill_(self._phase_destination(phase) * NCCL_EXPERTS_PER_RANK)
            outputs[0].zero_()
            outputs[1].zero_()
            outputs[2].zero_()
            graph.replay()
            (
                combined,
                token_grads,
                score_grads,
                decoded,
                received,
                received_scales,
                grad_data,
                grad_scales,
            ) = outputs
            self.assertEqual(combined, expected_fwd, rtol=0, atol=0)
            self.assertEqual(token_grads, expected_bwd, rtol=0, atol=0)
            self.assertEqual(score_grads, expected_score_grads, rtol=0, atol=0)
            sources = self._phase_sources(phase)
            empty = scales.new_empty(0, payload.shape[1] + scales.shape[1])
            fwd_rows = [
                _sorted_quantized_rows(*_quantized_rows(source, variant=0))
                for source in sources
            ]
            bwd_rows = [
                _sorted_quantized_rows(*_quantized_rows(source, variant=1))
                for source in sources
            ]
            self.assertEqual(
                _sorted_quantized_rows(received, received_scales),
                torch.cat([empty, *fwd_rows]),
            )
            self.assertEqual(
                _sorted_quantized_rows(grad_data, grad_scales),
                torch.cat([empty, *bwd_rows]),
            )
            self.assertEqual(
                decoded.double().sum(),
                sum(
                    (
                        decode(*_quantized_rows(source, variant=0)).double().sum()
                        for source in sources
                    ),
                    torch.zeros((), dtype=torch.float64, device="cuda"),
                ),
                rtol=0,
                atol=0,
            )
        graph.reset()
        del graph
        gc.collect()

    @skip_if_lt_x_gpu(2)
    def test_quantized_cpp_rejects_oversized_and_unaligned_rows(self):
        switch = self._switch(1024, ht_flow="push_pull")
        cap = self.world_size * 16
        _, _, r = self._routing(
            switch, torch.int64, layout="expert_major", alignment=32
        )
        ep, h = switch._ep, r.handle
        f8, bf, f32 = torch.float8_e4m3fn, torch.bfloat16, torch.float32

        def z(*s, d=torch.uint8):
            return torch.zeros(*s, device="cuda", dtype=d)

        tok, out, sc = z(16, 512, d=f8), z(cap, 512, d=f8), z(16, 16)
        wt, owt = torch.ones(16, 1, device="cuda", dtype=f32), z(cap, d=f32)
        wtok, wout, wsc, wosc = (
            z(16, 1024, d=f8),
            z(cap, 1024, d=f8),
            z(16, 32),
            z(cap, 32),
        )
        exp, ocomb, owg = z(cap, 512, d=bf), z(16, 512, d=bf), z(16, 1, d=f32)
        mis_exp = z(cap * 512 + 1, d=bf)[1:].view(cap, 512)
        mis_out = z(16 * 512 + 1, d=bf)[1:].view(16, 512)
        mis_sc = z(16 * 16 + 1)[1:].view(16, 16)
        mis_osc = z(cap * 16 + 1)[1:].view(cap, 16)
        short_gw = z(cap - 1, d=f32)

        def dq(t, s, o, os_):
            return ep._nccl_ep_dispatch_quantized(h, t, s, wt, o, os_, owt, None)

        def dbq(t, s, o, os_):
            return ep._nccl_ep_dispatch_backward_quantized(h, t, s, o, os_)

        over = r"1024 \+ 32 bytes, above max_token_bytes"
        cases = [
            (over, lambda: switch.dispatch_quantized(r, wtok, wsc, wt, cap)),
            (over, lambda: switch.dispatch_backward_quantized(r, wtok, wsc, cap)),
            (over, lambda: dq(wtok, wsc, wout, wosc)),
            (over, lambda: dbq(wtok, wsc, wout, wosc)),
            (
                "unsupported NCCL EP dispatch scale dtype",
                lambda: dq(tok, z(16, 16, d=torch.bool), out, z(cap, 16, d=torch.bool)),
            ),
            ("matching dtype", lambda: dq(tok, sc, out, z(cap, 16, d=f8))),
            ("matching dtype", lambda: dq(tok, sc, out, z(cap, 32))),
            ("out_tokens rows", lambda: dq(tok, sc, out, z(cap + 1, 16))),
            (
                "positive multiple of 16 bytes",
                lambda: dq(tok, z(16, 4), out, z(cap, 4)),
            ),
            (
                "positive multiple of 16 bytes",
                lambda: dbq(tok, z(16, 0), out, z(cap, 0)),
            ),
            (
                "16-byte aligned",
                lambda: switch.dispatch_quantized(r, tok, mis_sc, wt, cap),
            ),
            ("16-byte aligned", lambda: dq(tok, sc, out, mis_osc)),
            ("16-byte aligned", lambda: switch.combine_quantized(r, mis_exp)),
            ("16-byte aligned", lambda: ep._nccl_ep_combine_quantized(h, exp, mis_out)),
            (
                "same number of rows",
                lambda: ep._nccl_ep_combine_backward_quantized(
                    h, exp, short_gw, ocomb, owg
                ),
            ),
            (
                "same number of rows",
                lambda: ep._nccl_ep_combine_backward(h, exp, short_gw, ocomb, owg),
            ),
        ]
        for regex, fn in cases:
            with self.assertRaisesRegex(ValueError, regex):
                fn()

    @skip_if_lt_x_gpu(2)
    def test_quantized_combine_rejects_unsupported_routing(self):
        capacity = ((self.world_size * 16 + 31) // 32) * 32
        for layout, ht_flow, alignment in (
            ("flat", "push_pull", 1),
            ("expert_major", "push_pull", 32),
            ("expert_major", "pull_push", 32),
        ):
            supported = (layout, ht_flow) == ("expert_major", "push_pull")
            switch = self._switch(
                1024, max_recv_tokens_per_rank=capacity, ht_flow=ht_flow
            )
            _, _, routing = self._routing(
                switch, torch.int64, layout=layout, alignment=alignment
            )
            tokens = torch.ones(16, 512, device="cuda", dtype=torch.bfloat16)
            weights = torch.ones(16, 1, device="cuda", dtype=torch.float32)
            received, scores, _ = switch.dispatch(routing, tokens, weights, capacity)
            if supported:
                self.assertEqual(
                    switch.combine_quantized(routing, received), tokens, rtol=0, atol=0
                )
                token_grads, score_grads = switch.combine_backward_quantized(
                    routing, received, scores
                )
                self.assertEqual(token_grads, tokens, rtol=0, atol=0)
                self.assertEqual(score_grads, weights, rtol=0, atol=0)
            else:
                with self.assertRaisesRegex(ValueError, "expert_major|pull_push"):
                    switch.combine_quantized(routing, received)
                with self.assertRaisesRegex(ValueError, "expert_major|pull_push"):
                    switch.combine_backward_quantized(routing, received, scores)
            self.assertEqual(switch.combine(routing, received), tokens, rtol=0, atol=0)


if __name__ == "__main__":
    run_tests()
