# Probe for https://github.com/pytorch/pytorch/issues/195163: MPSGraph batched
# matmuls with K >= 32767 summing memory past the end of K on Apple7/8 GPUs.
# Runs the unpatched MPSGraph path and reports which hardware/OS combos are
# affected. Exits non-zero if any over-read is observed.
import platform
import subprocess
import sys

import torch


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True).strip()
    except subprocess.CalledProcessError:
        return "?"


print("torch", torch.__version__)
print("macOS", platform.mac_ver()[0], sh("sw_vers -buildVersion"))
print("chip", sh("sysctl -n machdep.cpu.brand_string"), sh("sysctl -n hw.model"))
print(sh("system_profiler SPDisplaysDataType | grep -E 'Chipset|Cores|Metal'"))

DEV = "mps"
failures = []
results = []


def dirty():
    junk = torch.full((8_000_000,), 1000.0, device=DEV)
    del junk


def record(name, ok, detail):
    results.append((name, ok))
    print(f"{'ok   ' if ok else 'WRONG'} {name}: {detail}", flush=True)
    if not ok:
        failures.append(name)


def make(batch, m, n, k, transpose, tail, dtype):
    # Operands are views into larger buffers whose tail past K holds `tail`.
    if transpose:
        lhs = (
            torch.full((batch, k + 128, m), tail, device=DEV, dtype=dtype)[:, :k]
            .fill_(1)
            .mT
        )
    else:
        lhs = torch.full((batch, m, k + 128), tail, device=DEV, dtype=dtype)[
            :, :, :k
        ].fill_(1)
    rhs = torch.full((batch, k + 129, n), tail, device=DEV, dtype=dtype)[
        :, 1 : k + 1
    ].fill_(1)
    return lhs, rhs


OPS = {
    "bmm": lambda a, b: torch.bmm(a, b),
    "matmul": lambda a, b: torch.matmul(a, b),
    "einsum": lambda a, b: torch.einsum("bik,bkj->bij", a, b),
    "baddbmm": lambda a, b: torch.baddbmm(
        torch.zeros(a.size(0), a.size(1), b.size(2), device=DEV, dtype=a.dtype), a, b
    ),
    "addbmm": lambda a, b: torch.addbmm(
        torch.zeros(a.size(1), b.size(2), device=DEV, dtype=a.dtype), a, b
    ),
}

# K below the threshold are controls; they should never fail.
SHAPES = [
    (2, 16, 16, 16384),
    (2, 16, 16, 32766),
    (2, 16, 16, 32767),
    (2, 16, 16, 32768),
    (2, 25, 25, 40000),
    (2, 128, 128, 40000),
    (1, 992, 240, 56852),
    (2, 64, 64, 65536),
    (1, 15, 64, 65536),
]

for rep in range(3):
    for op_name, op in OPS.items():
        for batch, m, n, k in SHAPES:
            for transpose in (False, True):
                for dtype, tail in (
                    (torch.float32, float("nan")),
                    (torch.float32, 2.0),
                    (torch.float16, float("nan")),
                ):
                    lhs, rhs = make(batch, m, n, k, transpose, tail, dtype)
                    dirty()
                    out = op(lhs, rhs).float().cpu()
                    expected = k * (batch if op_name == "addbmm" else 1)
                    nans = out.isnan().sum().item()
                    if dtype == torch.float32:
                        bad = (out != expected).sum().item()
                    else:
                        bad = nans  # fp16 cannot hold K exactly; only NaN leakage is meaningful
                    name = f"rep{rep} {op_name} {dtype} B={batch} M={m} N={n} K={k} T={transpose} tail={tail}"
                    record(name, bad == 0, f"mismatches={bad}/{out.numel()} nan={nans}")

# Reproducer from the issue: random data, dirty memory, fp64 CPU reference.
torch.manual_seed(0)
for rep in range(5):
    b1, b2 = torch.randn(2, 25, 40000), torch.randn(2, 40000, 25)
    ref = torch.bmm(b1.double(), b2.double())
    b1m, b2m = b1.to(DEV), b2.to(DEV)
    dirty()
    err = (torch.bmm(b1m, b2m).cpu().double() - ref).abs().max().item()
    record(f"rep{rep} issue-repro bmm", err < 1e-2, f"max err {err:.4g}")

print(f"\n{len(failures)} / {len(results)} cases WRONG")
for op_name in OPS:
    n_bad = sum(1 for name in failures if f" {op_name} " in name)
    print(f"  {op_name:8s} wrong: {n_bad}")
sys.exit(1 if failures else 0)
