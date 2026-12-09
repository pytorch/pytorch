"""Benchmark Inductor accumulating row scatters across `partitioned_scatter` and `hot_row`."""

import argparse
import json
import statistics
import time
from collections.abc import Callable

from triton.testing import do_bench

import torch
import torch._dynamo
from torch._dynamo.utils import compilation_time_metrics, counters
from torch._inductor import config as ind_config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.utils import clear_caches, fresh_cache
from torch.utils._ordered_set import OrderedSet


UNIFORM = ("uniform", None)
ZIPF08, ZIPF10, ZIPF12 = ("zipf", 0.8), ("zipf", 1.0), ("zipf", 1.2)
HOT05, HOT10, HOT50, HOT70 = ("hot", 0.05), ("hot", 0.1), ("hot", 0.5), ("hot", 0.7)
ALL = [UNIFORM, ZIPF08, ZIPF10, ZIPF12, HOT10, HOT50]
K, M = 1 << 10, 1 << 20
bf16, fp32 = torch.bfloat16, torch.float32
SHORT = {"index_add": "idxadd", "index_put": "idxput", "scatter_add": "scatadd"}


def _case(op, n, r, d, width, src_dtype, out_dtype, dists=ALL) -> tuple:
    def sz(x: int) -> str:
        return f"{x // M}M" if x % M == 0 else f"{x // K}K" if x % K == 0 else str(x)

    tag = "_bf16" if src_dtype == bf16 else ""
    return (
        f"{SHORT[op]}_n{sz(n)}_r{sz(r)}_d{d}{tag}",
        op,
        n,
        r,
        d,
        width,
        src_dtype,
        out_dtype,
        dists,
    )


CASES = [
    _case("index_add", 2 * M, 256, 16, 16, fp32, fp32),
    _case("index_put", 8 * M, 64, 64, 128, bf16, fp32),
    _case("index_add", 512 * K, 50 * K, 128, 128, fp32, fp32),
    _case("index_add", 2 * M, 50 * K, 64, 128, bf16, fp32, [*ALL, HOT05]),
    _case("index_add", 8 * M, 50 * K, 64, 128, bf16, fp32),
    _case("index_add", 32 * M, 50 * K, 64, 64, bf16, fp32),
    _case("index_put", 2 * M, 2 * K, 16, 16, fp32, fp32),
    _case("index_put", 8 * M, 2 * K, 64, 128, bf16, fp32),
    _case("scatter_add", 2 * M, 2 * K, 256, 256, fp32, fp32, [*ALL, HOT70]),
    _case("scatter_add", 8 * M, 50 * K, 256, 256, fp32, fp32),
    _case("index_add", 8 * M, 1 * M, 128, 128, fp32, fp32),
    _case("index_add", 2 * M, 1 * M, 256, 256, bf16, fp32),
    _case("scatter_add", 8 * M, 8 * M, 128, 128, bf16, bf16, [UNIFORM, ZIPF10, HOT50]),
]

ARMS = {
    "flat": {
        "partitioned_scatter_enabled": False,
        "partitioned_scatter_hot_row": False,
    },
    "part": {"partitioned_scatter_enabled": True, "partitioned_scatter_hot_row": False},
    "hot_only": {
        "partitioned_scatter_enabled": False,
        "partitioned_scatter_hot_row": True,
    },
    "part+hot": {
        "partitioned_scatter_enabled": True,
        "partitioned_scatter_hot_row": True,
    },
    "auto+hot": {"partitioned_scatter_hot_row": True},
}
DEFAULT_ARMS = list(ARMS)
COMMON = {
    "triton.coalesce_tiling_analysis": True,
    "fx_graph_cache": False,
    "fx_graph_remote_cache": False,
    "autotune_remote_cache": False,
}


def make_index(n: int, r: int, dist: tuple[str, float | None]) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(0)
    kind, p = dist
    idx = torch.randint(0, r, (n,), generator=g, device="cuda")
    if kind == "hot" and p is not None:
        hot = torch.rand(n, generator=g, device="cuda") < p
        idx = torch.where(hot, torch.full_like(idx, r - 1), idx)
    elif kind == "zipf" and p is not None:
        w = torch.arange(1, r + 1, device="cuda", dtype=torch.float64).pow(-p)
        cdf = torch.cumsum(w / w.sum(), 0)
        rank = torch.searchsorted(
            cdf, torch.rand(n, generator=g, device="cuda", dtype=torch.float64)
        ).clamp_(max=r - 1)
        idx = torch.randperm(r, generator=g, device="cuda")[rank]
    return idx


def make_fn(op: str) -> Callable[..., torch.Tensor]:
    def fn(src, idx, r: int, out_dtype: torch.dtype) -> torch.Tensor:
        out = torch.zeros(r, src.shape[1], device=src.device, dtype=out_dtype)
        src = src.to(out_dtype)
        if op == "index_add":
            return out.index_add(0, idx, src)
        if op == "index_put":
            return out.index_put((idx,), src, accumulate=True)
        return out.scatter_add(0, idx[:, None].expand(-1, src.shape[1]), src)

    return fn


def make_ref(src: torch.Tensor, idx: torch.Tensor, r: int) -> torch.Tensor:
    ref = torch.zeros(r, src.shape[1], device=src.device, dtype=torch.float64)
    for i in range(0, idx.numel(), 1 << 22):
        ref.index_add_(0, idx[i : i + (1 << 22)], src[i : i + (1 << 22)].double())
    return ref


def rel_errors(x: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    e, a = (x.double() - ref).abs(), ref.abs()
    return (
        (e.max() / a.max().clamp_min(1e-30)).item(),
        (e.mean() / a.mean().clamp_min(1e-30)).item(),
    )


def dist_name(dist: tuple) -> str:
    return dist[0] if dist[1] is None else f"{dist[0]} {dist[1]}"


def run_arm(
    arm_name: str, op: str, args: tuple, ref: torch.Tensor, rounds: int
) -> dict:
    torch._dynamo.reset()
    PyCodeCache.cache_clear(purge=True)
    clear_caches()
    counters["inductor"].clear()
    fn = make_fn(op)
    code = fn.__code__.replace(co_name=f"fn_{arm_name.replace('+', '_')}")
    fn = type(fn)(code, fn.__globals__, code.co_name, fn.__defaults__, fn.__closure__)
    with fresh_cache(), ind_config.patch({**COMMON, **ARMS[arm_name]}):
        compiled = torch.compile(fn, dynamic=False)
        err = rel_errors(compiled(*args), ref)
        ctrs = {
            k: v for k, v in counters["inductor"].items() if "partitioned_scatter" in k
        }
        ts = [
            do_bench(lambda: compiled(*args), return_mode="median")
            for _ in range(rounds)
        ]
    return {"ms": statistics.median(ts), "err": err, "counters": ctrs}


def run_case(c: tuple, arm_names: list[str], rounds: int) -> list[dict]:
    name, op, n, r, d, width, src_dtype, out_dtype, dists = c
    torch.manual_seed(0)
    src = torch.randn(n, width, device="cuda", dtype=src_dtype)[:, :d]
    rows = []
    for dist in dists:
        idx = make_index(n, r, dist)
        ref = make_ref(src, idx, r)
        arms = {
            a: run_arm(a, op, (src, idx, r, out_dtype), ref, rounds) for a in arm_names
        }
        del ref, idx
        torch.cuda.empty_cache()
        print(
            f"{name} | {dist_name(dist)} | "
            + " ".join(f"{a}={arms[a]['ms']:.3f}" for a in arm_names),
            flush=True,
        )
        rows.append(
            {
                "case": name,
                "op": op,
                "n": n,
                "r": r,
                "d": d,
                "dist": dist_name(dist),
                "arms": arms,
            }
        )
    del src
    torch.cuda.empty_cache()
    return rows


def first_call_s(fn: Callable, args: tuple) -> tuple[float, float]:
    tuning = compilation_time_metrics.setdefault(
        "CachingAutotuner.benchmark_all_configs", []
    )
    before = sum(tuning)
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn(*args)
    torch.cuda.synchronize()
    return time.perf_counter() - t, sum(tuning) - before


def run_startup(c: tuple) -> list[dict]:
    name, op, n, r, d, width, src_dtype, out_dtype, dists = c
    src = torch.randn(n, width, device="cuda", dtype=src_dtype)[:, :d]
    rows = []
    with fresh_cache(), ind_config.patch(ARMS["flat"]):
        torch.compile(make_fn(op), dynamic=False)(
            src, make_index(n, r, UNIFORM), r, out_dtype
        )
    cache_cfg = {
        "fx_graph_cache": True,
        "fx_graph_remote_cache": False,
        "autotune_local_cache": True,
        "autotune_remote_cache": False,
    }
    for dist in dists:
        args = (src, make_index(n, r, dist), r, out_dtype)
        times: dict[str, float] = {}
        for arm in ("flat", "part+hot"):
            with fresh_cache():
                for state in ("cold", "warm"):
                    torch._dynamo.reset()
                    PyCodeCache.cache_clear(purge=True)
                    with ind_config.patch({**ARMS[arm], **cache_cfg}):
                        s, tune_s = first_call_s(
                            torch.compile(make_fn(op), dynamic=False), args
                        )
                    times[f"{arm}_{state}_s"], times[f"{arm}_{state}_tune_s"] = (
                        s,
                        tune_s,
                    )
        dc = times["part+hot_cold_s"] - times["flat_cold_s"]
        dw = times["part+hot_warm_s"] - times["flat_warm_s"]
        dt = times["part+hot_warm_tune_s"] - times["flat_warm_tune_s"]
        print(
            f"| {name} | {dist_name(dist)} | cold {dc:+.2f}s | warm {dw:+.3f}s | tune {dt:+.3f}s |",
            flush=True,
        )
        rows.append({"case": name, "dist": dist_name(dist), **times})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", nargs="?", default="perf", choices=["perf"])
    parser.add_argument("--arms", default="")
    parser.add_argument("--cases", default="")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--startup", action="store_true")
    parser.add_argument("--output-json")
    args, _ = parser.parse_known_args()
    arm_names = [a for a in args.arms.split(",") if a] if args.arms else DEFAULT_ARMS
    names = OrderedSet(args.cases.split(",")) if args.cases else None
    rows = [
        r
        for c in CASES
        if names is None or c[0] in names
        for r in (
            run_startup(c) if args.startup else run_case(c, arm_names, args.rounds)
        )
    ]
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(
                {
                    "device": torch.cuda.get_device_name(),
                    "torch": torch.__version__,
                    "arms": arm_names,
                    "rows": rows,
                },
                f,
                indent=1,
            )


if __name__ == "__main__":
    main()
