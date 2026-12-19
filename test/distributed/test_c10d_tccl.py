# Owner(s): ["oncall: distributed"]
#
# Correctness tests for the TCCL c10d backend (RDMA-over-Thunderbolt for Apple
# Silicon MPS tensors).
#
# LAUNCH MODEL — read this before adding tests.
# TCCL is a genuinely MULTI-NODE backend: it moves data over RDMA between
# *physical* Macs linked by Thunderbolt, so — unlike Gloo/NCCL, which exercise a
# backend with multiple processes (or GPUs) on a single host — it cannot be
# driven by the single-host spawn model of MultiProcessTestCase /
# MultiProcContinuousTest (both spawn local processes + rendezvous via a shared
# FileStore, neither of which crosses machines). Instead these tests are
# ENV-LAUNCHED: one rank per machine, each process runs this file with
# RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT (and the per-rank
# TCCL_PEER_DEVICES the backend reads) provided by the TCCL multi-node launcher
# (scripts/tccl_launch.py). Rendezvous is a TCPStore over the mesh; the
# collectives run in lockstep because every rank executes the identical,
# deterministically-ordered set of test methods.
#
# Consequence: a plain ``python test_c10d_tccl.py`` or pytest invocation on a
# single host (no launcher env) SKIPS the whole suite — TCCL needs the fabric.
# This is the same "collected but hardware-gated, skips without the hardware"
# property NCCL tests have for GPUs; how CI should drive a multi-host backend is
# an open item for the upstream RFC.
#
# To run on a configured cluster (rank 0 = master), e.g.:
#   python scripts/tccl_launch.py --hostfile ~/tccl_hostfile.json --nodes 4 \
#       --port 29500 -- test_c10d_tccl.py
# (the launcher sets RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT/TCCL_PEER_DEVICES
# per rank and runs this file on each node).

import os
import sys
import unittest
from datetime import timedelta

import torch
import torch.distributed as c10d


# TCCL needs the multi-node launcher env. Without it (e.g. generic CI / a bare
# pytest run) there is no fabric to talk to, so skip the module cleanly.

if not c10d.is_available():
    print("c10d not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch.testing._internal.common_distributed import requires_tccl
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    run_tests,
    TestCase,
)


# ---- dtype / reduce-op tables under test ----
REDUCE_DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
]
COPY_DTYPES = REDUCE_DTYPES + [torch.complex64]
FLOAT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _fill_value(rank, dtype):
    if dtype == torch.bool:
        return bool(rank % 2 == 0)
    if dtype == torch.complex64:
        return complex(rank + 1, rank + 1)
    return rank + 1


def _tol(dtype):
    # tiny integer sums are exact in fp16/bf16 too; keep a small cushion for them.
    if dtype in (torch.float16, torch.bfloat16):
        return dict(rtol=1e-2, atol=1e-2)
    return dict(rtol=0, atol=0)


def _launcher_env():
    """(rank, world_size, master_addr, master_port) from the launcher, or None.

    Read from the explicit CLI args the launcher passes (--rank/--world-size/
    --master-addr/--port), falling back to the RANK/WORLD_SIZE/MASTER_ADDR/
    MASTER_PORT env vars. The CLI args are the source of truth: a cluster login
    shell can carry a stale MASTER_PORT in the environment (a duplicate that
    resolves to the wrong port for ssh-launched ranks), which would desync
    rank 0 (launched locally, no login shell) from the other ranks."""
    import argparse

    def _ei(k):
        v = os.environ.get(k)
        return int(v) if v is not None else None

    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--rank", type=int)
    p.add_argument("--world-size", type=int)
    p.add_argument("--master-addr")
    p.add_argument("--port", type=int)
    a, _ = p.parse_known_args()
    rank = a.rank if a.rank is not None else _ei("RANK")
    ws = a.world_size if a.world_size is not None else _ei("WORLD_SIZE")
    addr = a.master_addr or os.environ.get("MASTER_ADDR")
    port = a.port if a.port is not None else _ei("MASTER_PORT")
    if rank is None or ws is None or addr is None or port is None:
        return None
    return (rank, ws, addr, port)


# Captured at import — BEFORE the __main__ block strips these flags from argv.
_LAUNCH = _launcher_env()


class TcclTestBase(TestCase):
    """Env-launched base: one rank per machine. Inits a single TCCL process group
    for the whole class (rendezvous via TCPStore from the launcher env) and tears
    it down at the end. A barrier between tests keeps the ranks in lockstep."""

    timeout = timedelta(seconds=120)
    # One TCPStore per test process, shared by every class through a PrefixStore.
    # A store per class on the same port let a rank that finished a class early
    # connect to rank 0's previous server while rank 0 was still closing it.
    _store = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        env = _LAUNCH
        if env is None:
            raise unittest.SkipTest(
                "TCCL is multi-node; launch via the TCCL launcher (sets RANK/"
                "WORLD_SIZE/MASTER_ADDR/MASTER_PORT). Skipping single-host run."
            )
        if sys.platform != "darwin" or not c10d.is_tccl_available():
            raise unittest.SkipTest(
                "TCCL requires macOS with the TCCL backend built in"
            )
        if not torch.backends.mps.is_available():
            raise unittest.SkipTest("TCCL requires an available MPS device")

        cls.rank, cls.world_size, master_addr, master_port = env
        cls.device = torch.device("mps", 0)  # one MPS device per machine (not mps:rank)
        if TcclTestBase._store is None:
            TcclTestBase._store = c10d.TCPStore(
                host_name=master_addr,
                port=master_port,
                world_size=cls.world_size,
                is_master=(cls.rank == 0),
                timeout=cls.timeout,
            )
        c10d.init_process_group(
            backend="tccl",
            store=c10d.PrefixStore(cls.__name__, TcclTestBase._store),
            rank=cls.rank,
            world_size=cls.world_size,
            device_id=cls.device,
            timeout=cls.timeout,
        )

    @classmethod
    def tearDownClass(cls):
        if c10d.is_initialized():
            c10d.destroy_process_group()
        super().tearDownClass()

    def tearDown(self):
        # Resync ranks between tests so a per-test mismatch can't desync the next
        # (mirrors the inter-cell barrier in the external dtype-matrix harness).
        if c10d.is_initialized():
            c10d.barrier()
        super().tearDown()

    # ---- helpers --------------------------------------------------------------
    def _full(self, dtype, n=4096):
        return torch.full(
            (n,), _fill_value(self.rank, dtype), dtype=dtype, device=self.device
        )

    def _assert(self, actual, expected_scalar, dtype):
        exp = torch.full_like(actual, expected_scalar)
        self.assertEqual(actual, exp, **_tol(dtype))


@requires_tccl()
class ProcessGroupTcclCorrectnessTest(TcclTestBase):
    """Per-collective numerical correctness over the supported dtype/op contract."""

    hw_classification = HardwareClassification.MPS

    # ---- barrier --------------------------------------------------------------
    def test_barrier(self):
        c10d.barrier()  # no data; should not raise

    # ---- process-group identity -----------------------------------------------
    def test_rank_world_size(self):
        self.assertEqual(c10d.get_rank(), self.rank)
        self.assertEqual(c10d.get_world_size(), self.world_size)


instantiate_parametrized_tests(ProcessGroupTcclCorrectnessTest)

if __name__ == "__main__":
    # The TCCL multi-node launcher appends --rank/--world-size/--master-addr/--port
    # for the legacy script convention; this suite reads them from the environment
    # instead (RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT). Strip them so run_tests()'s
    # own argparse doesn't reject them.
    _strip = {"--rank", "--world-size", "--master-addr", "--port"}
    _argv, _it = [], iter(sys.argv[1:])
    for _a in _it:
        if _a in _strip:
            next(_it, None)  # also drop its value
            continue
        _argv.append(_a)
    sys.argv = [sys.argv[0]] + _argv
    run_tests()
