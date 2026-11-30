import csv
import math
import sys
import platform
import subprocess

import torch
from torch.utils import benchmark

SIZES = [64, 128, 256, 512, 1024, 2048]
CONDS = [1e1, 1e3, 1e5, 1e7]
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32, "float64": torch.float64}
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
norm = torch.linalg.norm
torch.manual_seed(0)
chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
macos = platform.mac_ver()[0]


def make_problem(n, cond):
    U, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    s = torch.logspace(0, -math.log10(cond), n, dtype=torch.float64)
    return (U * s) @ V.T, torch.randn(n, 1, dtype=torch.float64)


out = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
fields = ["device", "dtype", "n", "cond", "ms", "fwd_err", "bwd_err", "error", "torch", "chip", "macos"]

with open(out, "w", newline="") as f:
    """
    For each size, condition number, dtype, and device there is one CSV row containing 
    ms (median solve time), fwd_err, bwd_err, error: the exception text if torch can't run 
    that combo (ex. float16 on CPU, float64 on MPS)
    """
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for n in SIZES:
        for cond in CONDS:
            A64, b64 = make_problem(n, cond)
            for dname, dt in DTYPES.items():
                A_r, b_r = A64.to(dt).double(), b64.to(dt).double()
                x_ref = torch.linalg.solve(A_r, b_r)

                for dev in DEVICES:
                    row = dict(device=dev, dtype=dname, n=n, cond=cond, torch=torch.__version__, chip=chip, macos=macos)
                    try:
                        A, b = A64.to(dt).to(dev), b64.to(dt).to(dev)
                        x = torch.linalg.solve(A, b)
                        xd = x.cpu().double()
                        row["fwd_err"] = float(norm(xd - x_ref) / norm(x_ref))
                        row["bwd_err"] = float(norm(A_r @ xd - b_r) / (norm(A_r) * norm(xd) + norm(b_r)))
                        t = benchmark.Timer(stmt="torch.linalg.solve(A, b)", globals={"torch": torch, "A": A, "b": b})
                        row["ms"] = t.blocked_autorange(min_run_time=0.2).median * 1e3
                    except Exception as e:
                        msg = " ".join(str(e).split())
                        row["error"] = f"{type(e).__name__}: {msg[:1000]}"

                    writer.writerow(row)
                    f.flush()
                    print(row)

print("wrote", out)
