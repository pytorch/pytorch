import csv
import math
import sys
import re
import platform
import subprocess

import torch
from torch.utils import benchmark

SIZES = [64, 128, 256, 512, 1024, 2048, 4096]
SEEDS = [0, 1, 2, 3, 4]
CONDS = [1e1, 1e3, 1e5, 1e7]
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32, "float64": torch.float64}
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
norm = torch.linalg.norm
torch.manual_seed(0)
os_name = platform.system()


def get_chip():
    try:
        if os_name == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        if os_name == "Linux":
            with open("/proc/cpuinfo") as cpuinfo:
                for line in cpuinfo:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if os_name == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    # fallback if none of the above worked (like ARM linux has no model name)
    return platform.processor() or platform.machine() or "unknown"


def get_os_version():
    if os_name == "Darwin":
        return platform.mac_ver()[0]
    if os_name == "Windows":
        return platform.version()
    return platform.release()


chip = get_chip()
os_version = get_os_version()

def qr_gram_schmidt(A):
    n = A.shape[0]
    Q = torch.zeros_like(A)
    R = torch.zeros_like(A)
    remaining = A.clone()

    for k in range(n):
        R[k, k] = torch.linalg.vector_norm(remaining[:, k])
        Q[:, k] = remaining[:, k] / R[k, k]
        R[k, k + 1:] = Q[:, k] @ remaining[:, k + 1:]
        remaining[:, k + 1:] = remaining[:, k + 1:] - torch.outer(Q[:, k], R[k, k + 1:])
    return Q, R

def back_substitute(R, y):
    n = R.shape[0]
    x = torch.zeros_like(y)
    for i in reversed(range(n)):
        already_known = R[i, i + 1:] @ x[i + 1:, 0]
        x[i] = (y[i] - already_known) / R[i, i]
    return x

def solve_with_qr(A, b):
    Q, R = qr_gram_schmidt(A)
    y = Q.T @ b
    return back_substitute(R, y)

def make_problem(n, cond):
    U, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    s = torch.logspace(0, -math.log10(cond), n, dtype=torch.float64)
    return (U * s) @ V.T, torch.randn(n, 1, dtype=torch.float64)

QR_MAX_N = 1024
SOLVERS = {"torch": torch.linalg.solve, "qr": solve_with_qr}
CONFIGS = [(d, "torch") for d in DTYPES] + [(d, "qr") for d in ("float16", "bfloat16", "float32")]
default_name = re.sub(r"[^a-z0-9]", "", chip.lower()) + "Torch" + re.sub(r"[^0-9.]", "", torch.__version__.split("+")[0]) + ".csv"
out = sys.argv[1] if len(sys.argv) > 1 else default_name
fields = ["device", "dtype", "solver", "n", "cond", "seed", "ms", "fwd_err", "bwd_err", "error", "torch", "chip", "os", "os_version"]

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
            for seed in SEEDS:
                torch.manual_seed(seed)
                A64, x_true = make_problem(n, cond)
                for dname, solver_name in CONFIGS:
                    if solver_name == "qr" and n > QR_MAX_N:
                        continue
                    dt, solve = DTYPES[dname], SOLVERS[solver_name]
                    A_r = A64.to(dt).double()
                    b_r = A_r @ x_true

                    for dev in DEVICES:
                        row = dict(device=dev, dtype=dname, solver=solver_name, n=n, cond=cond, seed=seed, torch=torch.__version__, chip=chip, os=os_name, os_version=os_version)
                        try:
                            A, b = A_r.to(dt).to(dev), b_r.to(dt).to(dev)
                            x = solve(A, b)
                            xd = x.cpu().double()
                            row["fwd_err"] = float(norm(xd - x_true) / norm(x_true))
                            row["bwd_err"] = float(norm(A_r @ xd - b_r) / (norm(A_r) * norm(xd) + norm(b_r)))
                            if seed == 0:
                                t = benchmark.Timer(stmt="solve(A, b)", globals={"solve": solve, "A": A, "b": b})
                                row["ms"] = t.blocked_autorange(min_run_time=0.2).median * 1e3
                        except Exception as e:
                            msg = " ".join(str(e).split())
                            row["error"] = f"{type(e).__name__}: {msg[:1000]}"

                        writer.writerow(row)
                        f.flush()
                        print(row)

print("wrote", out)
