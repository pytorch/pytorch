#!/usr/bin/env python3
"""Temporary CI diagnostic: sample container memory about once per second.

Prints one `MEMMON ...` line per sample to stdout (the GitHub job log survives
a SIGKILL of the container, so the last lines before a kill are the evidence)
and appends the same lines to <out_dir>/mem_monitor.log for artifact upload.

Usage: mem_monitor.py [out_dir] [interval_seconds]
"""

import os
import subprocess
import sys
import time


GIB = 1024**3
CG = "/sys/fs/cgroup"


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def kv(path):
    out = {}
    for line in (read(path) or "").splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return out


def psi(path):
    # "some avg10=0.00 avg60=0.00 avg300=0.00 total=0" -> avg10 of "some"/"full"
    out = []
    for line in (read(path) or "").splitlines():
        parts = line.split()
        for p in parts[1:]:
            if p.startswith("avg10="):
                out.append(f"{parts[0]}{p[6:]}")
    return "/".join(out) or "na"


def run(cmd, timeout=5):
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        ).stdout.strip()
    except Exception:
        return ""


def meminfo():
    out = {}
    for line in (read("/proc/meminfo") or "").splitlines():
        k, _, v = line.partition(":")
        parts = v.split()
        if parts:
            out[k] = int(parts[0]) * 1024
    return out


COMPILERS = {"cc1plus", "cc1", "cicc", "ptxas", "nvcc", "cudafe++", "fatbinary", "g++", "gcc", "c++", "clang", "clang++"}


def scan_procs(n=5):
    """One pass over /proc: top-n by RSS plus compiler-process stats."""
    procs = []
    total = 0
    comp = {}
    comp_rss = 0
    page = os.sysconf("SC_PAGE_SIZE")
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/statm") as f:
                rss = int(f.read().split()[1]) * page
            with open(f"/proc/{pid}/comm") as f:
                comm = f.read().strip()
        except (OSError, ValueError, IndexError):
            continue
        total += 1
        if comm in COMPILERS:
            comp[comm] = comp.get(comm, 0) + 1
            comp_rss += rss
        if rss < 256 * 1024 * 1024:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            cmd = ""
        procs.append((rss, pid, comm, cmd))
    procs.sort(reverse=True)
    res = []
    for rss, pid, comm, cmd in procs[:n]:
        label = ""
        for tok in cmd.split():
            if tok.endswith(".py") or tok.startswith("test_") or "/test/" in tok:
                label = tok.split("/test/")[-1]
                break
        label = label or comm
        res.append(f"{pid}:{rss / GIB:.1f}G:{comm}:{label[:44]}")
    ncomp = sum(comp.values())
    cdetail = "+".join(f"{k}{v}" for k, v in sorted(comp.items())) or "0"
    return ",".join(res), total, ncomp, cdetail, comp_rss


def gpu_used_mib():
    out = run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]
    )
    first = out.splitlines()[0].strip() if out else ""
    return first if first.isdigit() else "na"


def header(emit):
    emit("MEMMON-HEADER ==== container memory limits and environment ====")
    emit(f"MEMMON-HEADER date={time.strftime('%F %T %Z')} nproc={os.cpu_count()}")
    emit(f"MEMMON-HEADER /proc/self/cgroup: {read('/proc/self/cgroup')}")
    for name in (
        "memory.max",
        "memory.high",
        "memory.low",
        "memory.min",
        "memory.swap.max",
        "memory.oom.group",
        "cpu.max",
        "memory.current",
        "memory.peak",
        "cgroup.type",
    ):
        emit(f"MEMMON-HEADER {CG}/{name} = {read(f'{CG}/{name}')}")
    # cgroup v1 fallback
    emit(
        "MEMMON-HEADER v1 memory.limit_in_bytes = "
        f"{read(f'{CG}/memory/memory.limit_in_bytes')}"
    )
    emit(f"MEMMON-HEADER memory.events = {(read(f'{CG}/memory.events') or '').replace(chr(10), ' ')}")
    mi = meminfo()
    for k in ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "Shmem", "HugePages_Total"):
        if k in mi:
            emit(f"MEMMON-HEADER meminfo {k} = {mi[k] / GIB:.2f} GiB")
    emit("MEMMON-HEADER df -h /dev/shm /tmp: " + run(["df", "-h", "/dev/shm", "/tmp"]).replace("\n", " | "))
    emit("MEMMON-HEADER ulimit -a: " + run(["bash", "-c", "ulimit -a"]).replace("\n", " | "))
    emit("MEMMON-HEADER nvidia-smi: " + run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]))
    emit("MEMMON-HEADER ==== end header; columns: cg=memory.current anon file shmem (GiB) oom=oom_kill "
         "mavail=node MemAvailable psi=memory pressure avg10 gpu=MiB nprocs=total processes ncomp=compiler processes comprss=their RSS (GiB) top=pid:rss:comm:test ====")


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "mem_monitor.log"), "a", buffering=1)

    def emit(line):
        print(line, flush=True)
        logf.write(line + "\n")

    header(emit)
    peak = 0
    while True:
        t0 = time.time()
        cur = read(f"{CG}/memory.current")
        cur = int(cur) if cur and cur.isdigit() else 0
        stat = kv(f"{CG}/memory.stat")
        events = kv(f"{CG}/memory.events")
        mi = meminfo()
        peak = max(peak, cur)
        top, nprocs, ncomp, cdetail, comp_rss = scan_procs()
        emit(
            "MEMMON "
            f"t={time.strftime('%H:%M:%S')} "
            f"cg={cur / GIB:.1f} peak={peak / GIB:.1f} "
            f"anon={stat.get('anon', 0) / GIB:.1f} "
            f"file={stat.get('file', 0) / GIB:.1f} "
            f"shmem={stat.get('shmem', 0) / GIB:.1f} "
            f"oom={events.get('oom_kill', 0)} "
            f"mavail={mi.get('MemAvailable', 0) / GIB:.0f} "
            f"psi={psi(f'{CG}/memory.pressure')} "
            f"gpu={gpu_used_mib()} "
            f"nprocs={nprocs} ncomp={ncomp}({cdetail}) comprss={comp_rss / GIB:.1f} "
            f"top={top}"
        )
        time.sleep(max(0.0, interval - (time.time() - t0)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
