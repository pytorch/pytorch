# FIXME: move this to tritonbench project.

import argparse
import contextlib
import dataclasses
import functools
import gc
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from unittest import mock

import pandas as pd
import tabulate  # noqa: F401  # needed by DataFrame.to_markdown
from triton import runtime

import torch
from torch._inductor.utils import (
    ensure_cute_available,
    ensure_nv_universal_gemm_available,
    fresh_cache,
    run_and_get_code,
)


def is_blackwell():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in [
        (10, 0),
        (10, 3),
    ]


def _major_label(is_k_major, other_major):
    return "k-major" if is_k_major else f"{other_major}-major"


def _parse_tensor_spec(value, allowed_majors, expected_str, example):
    value = value.lower()
    try:
        dim_str, layout_str = value.split(":")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected {expected_str} (e.g., {example})."
        ) from exc
    if dim_str not in {"2d", "3d"}:
        raise argparse.ArgumentTypeError(f"Expected {expected_str} (e.g., {example}).")
    major_norm = layout_str.replace("-", "").replace("_", "")
    if major_norm not in allowed_majors:
        raise argparse.ArgumentTypeError(f"Expected {expected_str} (e.g., {example}).")
    return (int(dim_str[0]), major_norm == "kmajor")


def _parse_a_spec(value):
    return _parse_tensor_spec(
        value,
        {"kmajor", "mmajor"},
        "'<2d|3d>:<k-major|m-major>'",
        "2d:k-major",
    )


def _parse_b_spec(value):
    return _parse_tensor_spec(
        value,
        {"kmajor", "nmajor"},
        "'<2d|3d>:<k-major|n-major>'",
        "3d:k-major",
    )


def _parse_gmnk(value):
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Invalid gmnk '{value}'. Expected G,M,N,K.")
    try:
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid gmnk '{value}'. Expected integers."
        ) from exc
    if any(value < 1 for value in values):
        raise argparse.ArgumentTypeError(
            f"Invalid gmnk '{value}'. Expected G,M,N,K > 0."
        )
    return values


def _positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got {value}.")
    return value


def _non_negative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError(f"Expected an integer >= 0, got {value}.")
    return value


def _non_negative_float(value):
    value = float(value)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError(f"Expected a finite number >= 0, got {value}.")
    return value


def _generate_offsets(total, groups, device, mode="random", align=1):
    if mode == "balanced":
        if align == 1:
            base = total // groups
            remainder = total - base * groups
            if remainder != 0:
                warnings.warn(
                    f"grouping='balanced' with total={total}, G={groups}: "
                    f"using base size {base} and placing tail "
                    f"{remainder} in the last group",
                    stacklevel=2,
                )
            counts = torch.full((groups,), base, device=device, dtype=torch.int64)
            if remainder > 0:
                counts[-1] += remainder
        else:
            units = total // align
            remainder = total - units * align
            base_units = units // groups
            extra_units = units - base_units * groups
            counts = torch.full(
                (groups,), base_units * align, device=device, dtype=torch.int64
            )
            if extra_units > 0:
                counts[-extra_units:] += align
            if remainder != 0 or extra_units != 0:
                warnings.warn(
                    f"grouping='balanced' with total={total}, G={groups}, "
                    f"align={align}: using aligned base size "
                    f"{base_units * align} and placing "
                    f"{extra_units * align + remainder} values in the "
                    "last groups",
                    stacklevel=2,
                )
            if remainder > 0:
                counts[-1] += remainder
    elif align == 1:
        probs = torch.full((groups,), 1.0 / groups, device=device)
        counts = torch.distributions.Multinomial(
            total_count=total, probs=probs
        ).sample()
        counts = counts.to(dtype=torch.int64)
    else:
        units = total // align
        remainder = total - units * align
        probs = torch.full((groups,), 1.0 / groups, device=device)
        if units == 0:
            counts = torch.zeros(groups, device=device, dtype=torch.int64)
        else:
            counts = torch.distributions.Multinomial(
                total_count=units, probs=probs
            ).sample()
            counts = counts.to(dtype=torch.int64) * align
        counts[-1] += remainder

    return torch.cumsum(counts, dim=0).to(dtype=torch.int32)


def _do_bench_cuda(fn, warmup, rep, cooldown_seconds):
    # Fixed iteration counts (triton.testing.do_bench takes milliseconds), an
    # L2 flush before every measured call, and an idle period before warmup so
    # every backend starts from the same thermal state.
    di = runtime.driver.active.get_device_interface()
    cache = runtime.driver.active.get_empty_cache_for_benchmark()

    fn()
    di.synchronize()
    time.sleep(cooldown_seconds)

    for _ in range(warmup):
        fn()
    di.synchronize()

    times_ms = []
    for _ in range(rep):
        runtime.driver.active.clear_cache(cache)
        start = di.Event(enable_timing=True)
        end = di.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        di.synchronize()
        times_ms.append(start.elapsed_time(end))

    return {
        "median_us": statistics.median(times_ms) * 1e3,
        "min_us": min(times_ms) * 1e3,
        "max_us": max(times_ms) * 1e3,
    }


def _capture_cuda_graph(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            out = fn()
    except Exception as e:
        cause = str(e.__context__ or e).partition("\n")[0]
        raise RuntimeError(f"CUDA graph capture failed: {cause}") from e

    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    return graph.replay, out


# key: (display name, torch.compile options or None for eager, prefix of the
# template kernel the generated code must contain)
_BACKENDS = {
    "aten": ("ATen", None, None),
    "triton": (
        "Triton",
        {"max_autotune_gemm_backends": "TRITON", "triton.gluon_mode": None},
        "triton",
    ),
    "cutedsl": ("CuTeDSL", {"max_autotune_gemm_backends": "CUTEDSL"}, None),
    "nvgemm": ("NVGEMM", {"max_autotune_gemm_backends": "NVGEMM"}, None),
    "gluon": (
        "Gluon",
        {"max_autotune_gemm_backends": "TRITON", "triton.gluon_mode": "force"},
        "gluon",
    ),
    "triton_gluon": (
        "Triton+Gluon",
        {"max_autotune_gemm_backends": "TRITON", "triton.gluon_mode": "allow"},
        None,
    ),
}
BACKEND_CHOICES = list(_BACKENDS)
EPILOGUE_CHOICES = ["none", "relu", "scale"]


def _grouped_mm_fn(epilogue, scale):
    if epilogue == "relu":
        return lambda a, b, offs: torch._grouped_mm(a, b, offs).relu()
    if epilogue == "scale":
        return lambda a, b, offs: torch._grouped_mm(a, b, offs) * scale
    return torch._grouped_mm


def _has_gluon():
    try:
        from triton.experimental import gluon  # noqa: F401
    except ImportError:
        return False
    return True


def _skip_reason(backend, a_dim, a_k_major, b_dim, b_k_major):
    if backend in ("cutedsl", "nvgemm", "gluon", "triton_gluon") and not is_blackwell():
        return "needs SM 10.0 or 10.3"
    if backend == "cutedsl":
        if (a_dim, b_dim) != (2, 3):
            return "supports 2d/3d only"
        if not ensure_cute_available():
            return "CuTeDSL (cutlass) not installed"
    if backend == "nvgemm":
        if (a_dim, b_dim) != (2, 3) or not (a_k_major and b_k_major):
            return "supports 2d/3d with k-major A and B only"
        if not ensure_nv_universal_gemm_available():
            return "cutlass.operators not installed"
    if backend in ("gluon", "triton_gluon") and not _has_gluon():
        return "Triton has no Gluon support"
    return None


def _available_backends(backends, a_dim, a_k_major, b_dim, b_k_major):
    available = []
    for b in BACKEND_CHOICES:
        if b not in backends:
            continue
        reason = _skip_reason(b, a_dim, a_k_major, b_dim, b_k_major)
        if reason is None:
            available.append(b)
        else:
            print(f"Skipping {b}: {reason}")
    return available


def _autotune_winning_config(grouped_mm_fn, A, Bt, offs):
    """Autotune the Gluon template and return the config that won.

    Timed without instrumentation, so the winner is the one that is
    actually fastest.
    """
    from torch._inductor.heuristics.template import gluon as gluon_heuristics

    seen = []
    orig_get_configs = gluon_heuristics.get_grouped_mm_configs

    def recording_get_configs(**kwargs):
        configs = orig_get_configs(**kwargs)
        seen.extend(configs)
        return configs

    with mock.patch.object(
        gluon_heuristics, "get_grouped_mm_configs", recording_get_configs
    ):
        compiled = torch.compile(
            grouped_mm_fn,
            options={
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.gluon_mode": "force",
                "fx_graph_cache": False,
            },
            dynamic=False,
        )
        _, code = run_and_get_code(compiled, A, Bt, offs)

    src = "\n".join(code)
    matches = [c for c in seen if _config_matches_source(c, src)]
    if len(matches) != 1:
        found = re.search(r"'config_args': \{[^}]*\}", src)
        raise RuntimeError(
            f"could not identify the winning Gluon config: {len(matches)} of "
            f"{len(seen)} candidates match the generated code; it says "
            f"{found.group(0) if found else 'nothing about config_args'}"
        )
    return matches[0]


def _config_matches_source(gluon_config, src):
    # Inductor emits config values either as an annotated constexpr,
    # "BLOCK_M : gl.constexpr = 128", or as a repr'd dict entry,
    # "'BLOCK_M': 128".
    for field in dataclasses.fields(gluon_config):
        value = getattr(gluon_config, field.name)
        pattern = rf"\b{field.name}\b['\"]?\s*(?::\s*[\w.]+\s*)?[:=]\s*{value}\b"
        if not re.search(pattern, src):
            return False
    return True


def _proton_profile_gluon(
    grouped_mm_fn,
    A,
    Bt,
    offs,
    proton_out,
    buffer_type,
    buffer_size,
    sample_warps,
    output_format,
    optimizations,
):
    """Profile one call of the Gluon kernel with Proton scopes.

    Proton instruments at compile time, so the compile has to happen
    inside the session. Autotuning there would put every candidate's
    trial launches into the profile, so the winner is picked first
    without instrumentation and then pinned as the only choice.
    """
    import triton.profiler as proton

    from torch._inductor.heuristics.template import gluon as gluon_heuristics

    winner = _autotune_winning_config(grouped_mm_fn, A, Bt, offs)
    pinned = winner
    if buffer_type == "shared" and winner.NUM_LOAD_BUFFERS > 1:
        # Proton's shared buffer is whatever shared memory the kernel
        # leaves unused, and at the winning config that is nothing.
        # Give up one load buffer to make room: a shallower pipeline,
        # but the same pipeline.
        pinned = dataclasses.replace(
            winner, NUM_LOAD_BUFFERS=winner.NUM_LOAD_BUFFERS - 1
        )
    num_warps = pinned.NUM_STORE_WARPS + 4
    segments = len(sample_warps.split(",")) if sample_warps else num_warps
    if buffer_size == 0 and buffer_type == "global":
        # Proton splits buffer_size across the profiled warps and wants
        # each share to be a power of 2, and caps the total, which it
        # multiplies by the CTA count, at 4GB. Take the largest share
        # that fits: a dropped event is the oldest one, so the partition
        # scopes are the first thing lost.
        num_ctas = torch.cuda.get_device_properties().multi_processor_count
        share_limit = 4 * 1024**3 // (segments * num_ctas)
        buffer_size = segments * (1 << min(23, share_limit.bit_length() - 1))
    print(f"  Proton: pinning {pinned}")
    if buffer_size:
        print(f"  Proton: {buffer_size // segments // 8} events/warp")

    mode_kwargs = {
        "granularity": "warp",
        "buffer_type": buffer_type,
        "buffer_size": buffer_size,
        "optimizations": optimizations,
    }
    if sample_warps:
        mode_kwargs["sampling_strategy"] = "selective"
        mode_kwargs["sampling_options"] = sample_warps

    with mock.patch.object(
        gluon_heuristics, "get_grouped_mm_configs", lambda **kwargs: [pinned]
    ):
        compiled = torch.compile(
            grouped_mm_fn,
            options={
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.gluon_mode": "force",
                "gluon_enable_proton_profiling": True,
                "fx_graph_cache": False,
                # Proton instruments during the Triton compile and
                # installs itself in this process only, so a kernel
                # built by an async_compile worker is uninstrumented.
                "compile_threads": 1,
            },
            dynamic=False,
        )
        # time_shift, the only knob that removes Proton's own per-record
        # cost, is applied by the trace dump and not by the tree dump.
        session = proton.start(
            proton_out,
            data="trace" if output_format == "chrome_trace" else "tree",
            backend="instrumentation",
            mode=proton.mode.Default(**mode_kwargs),
        )
        try:
            _, code = run_and_get_code(compiled, A, Bt, offs)
            torch.cuda.synchronize()
        finally:
            proton.finalize(session, output_format=output_format)
    if not _config_matches_source(pinned, "\n".join(code)):
        raise RuntimeError(f"the profiled kernel is not the pinned config {pinned}")

    path = f"{proton_out}.{output_format}"
    with open(path) as f:
        if "_partition" not in f.read():
            raise RuntimeError(
                f"{path} has no partition scopes: either no sampled warp "
                "belongs to a partition, or the kernel ran without "
                "instrumentation. Proton instruments in-process, so check "
                "that nothing moved the Triton compile off the main process "
                "or served it from a cache."
            )
    print(f"  Proton profile written to {path}")


# (num_experts, hidden_size, expert intermediate size, top_k), from each
# model's Hugging Face config.json. Each expert computes
# (silu(x @ W_gate) * (x @ W_up)) @ W_down; as in torchtitan's GroupedLinear
# (torchtitan/models/common/linear.py), W_gate and W_up are fused, giving one
# up GEMM with N = 2 * intermediate, K = hidden and one down GEMM with
# N = hidden, K = intermediate, over M = tokens * top_k routed rows.
_MOE_MODELS = {
    "Mixtral-8x7B": (8, 4096, 14336, 2),
    "Llama-4-Scout": (16, 5120, 8192, 1),
    "DeepSeek-V3": (256, 7168, 2048, 8),
    "gpt-oss-120b": (128, 2880, 2880, 4),
    "Qwen3-235B-A22B": (128, 4096, 1536, 8),
}
_MOE_TOKENS = (256, 16384)


def _moe_model_gmnk():
    gmnk = []
    for experts, hidden, intermediate, top_k in _MOE_MODELS.values():
        for tokens in _MOE_TOKENS:
            m = tokens * top_k
            gmnk.append([experts, m, 2 * intermediate, hidden])
            gmnk.append([experts, m, hidden, intermediate])
    return gmnk


def _default_gmnk(a_dim, b_dim):
    gmnk = _moe_model_gmnk()
    if a_dim == 2 and b_dim == 2:
        return [[g, n, k, m] for g, m, n, k in gmnk]
    if a_dim == 3 and b_dim == 2:
        return [[g, n, m, k] for g, m, n, k in gmnk]
    if a_dim == 3 and b_dim == 3:
        return [[g, m // g, n, k] for g, m, n, k in gmnk]
    return gmnk


def _save_progress(result_file, done, result):
    if result_file is not None:
        tmp = Path(f"{result_file}.tmp")
        tmp.write_text(json.dumps({"done": done, "result": result}))
        tmp.replace(result_file)


def _print_table(columns):
    df = pd.DataFrame(columns)
    floatfmt = tuple(
        ".0f" if pd.api.types.is_integer_dtype(dt) else ".2f" for dt in df.dtypes
    )
    df = df.astype(object).where(df.notna(), None)
    print(df.to_markdown(index=False, floatfmt=floatfmt, missingval=""))


def _print_results(results):
    if not results:
        return
    first = results[0]
    print(
        f"A: {first['A dim']}d {first['A layout']}, B: {first['B dim']}d {first['B layout']}"
        f", epilogue: {first['Epilogue']} | us = median time, x = speedup over ATen"
    )
    names = [name for name, _, _ in _BACKENDS.values()]
    shape = {k: [r[k] for r in results] for k in ("G", "M", "N", "K")}
    nan = float("nan")

    perf = dict(shape)
    for b in names:
        if not any(f"{b} (us)" in r for r in results):
            continue
        us = [r.get(f"{b} (us)", nan) for r in results]
        perf[f"{b} us"] = us
        if b != "ATen":
            perf[f"{b} x"] = [r.get("ATen (us)", nan) / t for r, t in zip(results, us)]
    _print_table(perf)

    timing = dict(shape)
    for b in names:
        if any(f"{b} compile (s)" in r for r in results):
            timing[f"{b} compile s"] = [r.get(f"{b} compile (s)", nan) for r in results]
    if len(timing) > len(shape):
        print()
        _print_table(timing)

    for suffix, title in ((" error", "No timing reported for:"), (" note", "Notes:")):
        rows = [(r, k) for r in results for k in r if k.endswith(suffix)]
        if rows:
            print(f"\n{title}")
        for r, k in rows:
            print(
                f"  G={r['G']}, M={r['M']}, N={r['N']}, K={r['K']}, "
                f"{k.removesuffix(suffix)}: {r[k]}"
            )


def benchmark_grouped_mm(
    *,
    gmnk=None,
    a_dim=2,
    a_k_major=True,
    b_dim=3,
    b_k_major=True,
    seed=0,
    rtol=1e-2,
    atol=1e-2,
    use_cuda_graphs=False,
    backends=None,
    warmup=10,
    rep=100,
    cooldown_seconds=1.0,
    grouping="random",
    proton_out=None,
    proton_buffer_size=0,
    proton_buffer_type="shared",
    proton_sample_warps="",
    proton_format="chrome_trace",
    proton_optimizations="clock32,time_shift",
    result_file=None,
    timing_details=False,
    epilogue="none",
):
    if timing_details:
        from torch._inductor.async_compile import AsyncCompile

        AsyncCompile.warm_pool()
        AsyncCompile.wait_pool_ready()
    backends = _available_backends(
        backends or BACKEND_CHOICES, a_dim, a_k_major, b_dim, b_k_major
    )
    if proton_out is not None and "gluon" not in backends:
        raise ValueError("Proton profiling needs the gluon backend")

    device = "cuda"
    dtype = torch.bfloat16
    align = 16 // dtype.itemsize

    if gmnk is None:
        gmnk = _default_gmnk(a_dim, b_dim)

    results = []

    for G, M, N, K in gmnk:
        torch.manual_seed(seed)
        K_align = (K + align - 1) // align * align
        M_align = (M + align - 1) // align * align
        N_align = (N + align - 1) // align * align

        a_is_2d = a_dim == 2
        b_is_2d = b_dim == 2

        if a_is_2d:
            if a_k_major:
                A = torch.randn(M, K_align, device=device, dtype=dtype)[:, :K]
            else:
                A = torch.randn(K, M_align, device=device, dtype=dtype).t()[:M, :]
        else:
            if a_k_major:
                A = torch.randn(G, M, K_align, device=device, dtype=dtype)[:, :, :K]
            else:
                A = torch.randn(G, K, M_align, device=device, dtype=dtype).transpose(
                    -2, -1
                )[:, :M, :]

        if b_is_2d:
            if b_k_major:
                B = torch.randn(N, K_align, device=device, dtype=dtype)[:, :K]
            else:
                B = torch.randn(K, N_align, device=device, dtype=dtype).t()[:N, :]
        else:
            if b_k_major:
                B = torch.randn(G, N, K_align, device=device, dtype=dtype)[:, :, :K]
            else:
                B = torch.randn(G, K, N_align, device=device, dtype=dtype).transpose(
                    -2, -1
                )[:, :N, :]
        Bt = B.transpose(-2, -1)

        if a_is_2d and b_is_2d:
            offs_align = 1 if (not a_k_major and not b_k_major) else align
            offs = _generate_offsets(K, G, device, mode=grouping, align=offs_align)
        elif a_is_2d and not b_is_2d:
            offs_align = 1 if a_k_major else align
            offs = _generate_offsets(M, G, device, mode=grouping, align=offs_align)
        elif not a_is_2d and b_is_2d:
            offs = _generate_offsets(N, G, device, mode=grouping, align=align)
        else:
            offs = None

        print(f"G={G}, M={M}, N={N}, K={K}")

        # For 3d/3d, M is per group; otherwise the ragged dimension is a total.
        flops = 2 * M * N * K * (G if offs is None else 1)
        result = {
            "G": G,
            "M": M,
            "N": N,
            "K": K,
            "A dim": a_dim,
            "B dim": b_dim,
            "A layout": _major_label(a_k_major, "m"),
            "B layout": _major_label(b_k_major, "n"),
            "Epilogue": epilogue,
        }

        scale = None
        if epilogue == "scale":
            rows = torch._grouped_mm(A, Bt, offs).shape[:-1]
            scale = torch.rand(rows, device=device, dtype=dtype)[..., None]
        grouped_mm_fn = _grouped_mm_fn(epilogue, scale)
        C_ref = grouped_mm_fn(A, Bt, offs)
        done = []
        # Tells the --isolate parent that the setup succeeded.
        torch.cuda.synchronize()
        _save_progress(result_file, done, result)

        for key in backends:
            name, options, kernel_prefix = _BACKENDS[key]
            try:
                with fresh_cache() if timing_details else contextlib.nullcontext():
                    if options is None:
                        fn = functools.partial(grouped_mm_fn, A, Bt, offs)
                    else:
                        compile_start = time.perf_counter()
                        compiled = torch.compile(
                            grouped_mm_fn,
                            options={"max_autotune": True, **options},
                            dynamic=False,
                        )
                        fn = functools.partial(compiled, A, Bt, offs)
                        _, code = run_and_get_code(fn)
                        torch.cuda.synchronize()
                        if timing_details:
                            result[f"{name} compile (s)"] = (
                                time.perf_counter() - compile_start
                            )
                        src = "\n".join(code)
                        kernel = f"{kernel_prefix}_tem_fused__grouped_mm"
                        if kernel_prefix and kernel not in src:
                            raise RuntimeError(f"generated code has no {kernel}")
                        if epilogue != "none" and "_poi_" in src:
                            result[f"{name} note"] = "epilogue not fused"
                    if use_cuda_graphs:
                        fn, out = _capture_cuda_graph(fn)
                    else:
                        out = fn()
                    torch.testing.assert_close(out, C_ref, rtol=rtol, atol=atol)
                    bench = _do_bench_cuda(fn, warmup, rep, cooldown_seconds)
                us = bench["median_us"]
                result[f"{name} (us)"] = us
                print(
                    f"  {name}: {us:.2f} us ({flops / us * 1e-6:.2f} TFLOPS; "
                    f"min={bench['min_us']:.2f}, max={bench['max_us']:.2f})"
                )
                if note := result.get(f"{name} note"):
                    print(f"  {name}: {note}")
            except Exception as e:
                # Raises again if the error left the CUDA context unusable.
                torch.cuda.synchronize()
                error = f"{type(e).__name__}: {e}"
                print(f"  {name}: Failed ({error})")
                result[f"{name} error"] = error.partition("\n")[0]

            if key == "gluon" and proton_out is not None and "Gluon (us)" in result:
                try:
                    _proton_profile_gluon(
                        grouped_mm_fn,
                        A,
                        Bt,
                        offs,
                        f"{proton_out}_G{G}_M{M}_N{N}_K{K}",
                        proton_buffer_type,
                        proton_buffer_size,
                        proton_sample_warps,
                        proton_format,
                        proton_optimizations,
                    )
                except Exception as e:
                    torch.cuda.synchronize()
                    print(f"  Proton: Failed ({type(e).__name__}: {e})")

            fn = out = None
            gc.collect()
            torch.cuda.empty_cache()
            done.append(key)
            _save_progress(result_file, done, result)

        results.append(result)
        print()

    if result_file is None:
        _print_results(results)
    return results


def _benchmark_isolated(gmnk, backends, child_args, layout):
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        result_file = Path(tmp) / "result.json"
        for shape in gmnk:
            remaining = list(backends)
            merged = dict(zip(("G", "M", "N", "K"), shape)) | layout
            while remaining:
                result_file.unlink(missing_ok=True)
                cmd = [
                    sys.executable,
                    __file__,
                    *child_args,
                    "--result-file",
                    str(result_file),
                ]
                cmd += ["--gmnk", ",".join(map(str, shape)), "--backends", *remaining]
                sys.stdout.flush()
                rc = subprocess.run(cmd).returncode
                if not result_file.exists():
                    # After a crash, earlier attempts may have timed some backends.
                    names = ", ".join(_BACKENDS[b][0] for b in remaining)
                    merged["Setup error"] = f"failed (exit {rc}), did not run {names}"
                    print(f"  Setup: {merged['Setup error']}\n")
                    break
                progress = json.loads(result_file.read_text())
                merged.update(progress["result"])
                remaining = [b for b in remaining if b not in progress["done"]]
                if rc == 0 or not remaining:
                    break
                crashed = _BACKENDS[remaining.pop(0)][0]
                merged[f"{crashed} error"] = (
                    f"crashed the benchmark process (exit {rc})"
                )
                print(f"  {crashed}: crashed the benchmark process (exit {rc})\n")
            results.append(merged)
    _print_results(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark bf16 grouped MM with selectable row/col-major layouts."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for input and offset generation, reset for every shape.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-2,
        help="Relative tolerance for correctness checks.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-2,
        help="Absolute tolerance for correctness checks.",
    )
    parser.add_argument(
        "--gmnk",
        nargs="+",
        type=_parse_gmnk,
        help=(
            "Problem sizes as G,M,N,K (space-separated). The dimension split "
            "into groups is given as its total: M for 2d/3d, N for 3d/2d, K "
            "for 2d/2d. For 3d/3d, M is per group."
        ),
    )
    parser.add_argument(
        "--A",
        dest="a_spec",
        type=_parse_a_spec,
        default=_parse_a_spec("2d:k-major"),
        help="A spec: <2d|3d>:<k-major|m-major>.",
    )
    parser.add_argument(
        "--B",
        dest="b_spec",
        type=_parse_b_spec,
        default=_parse_b_spec("3d:k-major"),
        help="B spec: <2d|3d>:<k-major|n-major>.",
    )
    parser.add_argument(
        "--use-cuda-graphs",
        action="store_true",
        default=False,
        help=(
            "Capture each backend's call in a CUDA graph and benchmark "
            "graph.replay(), isolating GPU execution time from Python/"
            "dispatcher overhead. Without it, launch overhead not hidden by "
            "the L2 flush before each call is part of the timing, which "
            "matters for small shapes. The correctness check runs on the replay."
        ),
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=BACKEND_CHOICES,
        default=BACKEND_CHOICES,
        help="Which backends to benchmark (space-separated). Default: all.",
    )
    parser.add_argument(
        "--warmup",
        type=_non_negative_int,
        default=10,
        help="Number of warmup iterations per shape/backend.",
    )
    parser.add_argument(
        "--iterations",
        type=_positive_int,
        default=100,
        help="Number of measured iterations per shape/backend.",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=_non_negative_float,
        default=1.0,
        help=(
            "Idle time before each shape/backend measurement, so every "
            "backend starts from the same thermal state."
        ),
    )
    parser.add_argument(
        "--grouping",
        choices=["random", "balanced"],
        default="random",
        help=(
            "How to split the ragged dimension across groups: 'random' "
            "(default, non-equal via a multinomial draw) or 'balanced' "
            "(equal-sized groups, remainder in the last group(s))."
        ),
    )
    parser.add_argument(
        "--proton-out",
        dest="proton_out",
        type=str,
        default=None,
        help=(
            "Path prefix for the Proton instrumentation profiles of the Gluon "
            "kernel, one per shape, compiled again with Proton scopes after "
            "the Gluon backend is timed. Needs the gluon backend."
        ),
    )
    parser.add_argument(
        "--proton-buffer-size",
        dest="proton_buffer_size",
        type=int,
        default=0,
        help=(
            "Proton per-CTA event buffer size in bytes, split across the "
            "profiled warps, each share a power of 2. 0 leaves the size to "
            "Proton for the shared buffer, and for the global buffer picks "
            "the largest share up to 8 MiB per warp that keeps the total "
            "(this times the CTA count) under 4GB."
        ),
    )
    parser.add_argument(
        "--proton-buffer-type",
        dest="proton_buffer_type",
        choices=["global", "shared"],
        default="shared",
        help=(
            "Where Proton stages its event buffer. 'shared' is far cheaper "
            "per event, but it only gets the shared memory the kernel leaves "
            "free, so one load buffer is given up to make room."
        ),
    )
    parser.add_argument(
        "--proton-sample-warps",
        dest="proton_sample_warps",
        type=str,
        default="",
        help=(
            "Comma-separated warp indices to profile, e.g. '6,7' for the "
            "load and compute warps, the last two of NUM_STORE_WARPS + 4 "
            "(10,11 with NUM_STORE_WARPS=8). Restricting to the warps of "
            "interest leaves a larger buffer for each of them."
        ),
    )
    parser.add_argument(
        "--proton-format",
        dest="proton_format",
        choices=["hatchet", "chrome_trace"],
        default="chrome_trace",
        help=(
            "Proton output format: 'chrome_trace' for a Perfetto timeline, "
            "the only one that gets the time_shift correction; 'hatchet' for "
            "proton-viewer aggregates, which are raw uncorrected cycles."
        ),
    )
    parser.add_argument(
        "--proton-optimizations",
        dest="proton_optimizations",
        default="clock32,time_shift",
        help=(
            "Comma-separated Proton Optimize flags. 'clock32' reads a 32-bit "
            "clock instead of a 64-bit one, and 'time_shift' subtracts Proton's "
            "own per-record cost, which only the trace dump applies. Pass '' to "
            "disable."
        ),
    )
    parser.add_argument(
        "--isolate",
        action="store_true",
        help=(
            "Run each shape in its own subprocess. If a backend crashes the "
            "process (e.g. an illegal memory access poisoning the CUDA "
            "context), it is recorded as failed and the remaining backends "
            "are rerun in a fresh process."
        ),
    )
    parser.add_argument(
        "--timing-details",
        action="store_true",
        help=(
            "Also record each compiled backend's compile time (torch.compile "
            "through the end of the first call, including autotuning), "
            "compiling every backend into a fresh, temporary cache."
        ),
    )
    parser.add_argument(
        "--epilogue",
        choices=EPILOGUE_CHOICES,
        default="none",
        help=(
            "Pointwise op applied to the grouped MM output, to measure epilogue "
            "fusion: 'relu', or 'scale' (multiply each output row by a scalar, "
            "like MoE router weights). ATen runs it eagerly, unfused."
        ),
    )
    parser.add_argument("--result-file", dest="result_file", help=argparse.SUPPRESS)
    args = parser.parse_args()
    a_dim, a_k_major = args.a_spec
    b_dim, b_k_major = args.b_spec
    if args.isolate:
        if args.proton_out is not None:
            parser.error("--isolate does not support --proton-out")
        child_args = [
            "--seed",
            str(args.seed),
            "--rtol",
            str(args.rtol),
            "--atol",
            str(args.atol),
            "--A",
            f"{a_dim}d:{_major_label(a_k_major, 'm')}",
            "--B",
            f"{b_dim}d:{_major_label(b_k_major, 'n')}",
            "--warmup",
            str(args.warmup),
            "--iterations",
            str(args.iterations),
            "--cooldown-seconds",
            str(args.cooldown_seconds),
            "--grouping",
            args.grouping,
            "--epilogue",
            args.epilogue,
        ]
        if args.use_cuda_graphs:
            child_args.append("--use-cuda-graphs")
        if args.timing_details:
            child_args.append("--timing-details")
        layout = {
            "A dim": a_dim,
            "B dim": b_dim,
            "A layout": _major_label(a_k_major, "m"),
            "B layout": _major_label(b_k_major, "n"),
            "Epilogue": args.epilogue,
        }
        _benchmark_isolated(
            args.gmnk or _default_gmnk(a_dim, b_dim),
            _available_backends(args.backends, a_dim, a_k_major, b_dim, b_k_major),
            child_args,
            layout,
        )
        sys.exit(0)
    benchmark_grouped_mm(
        gmnk=args.gmnk,
        a_dim=a_dim,
        a_k_major=a_k_major,
        b_dim=b_dim,
        b_k_major=b_k_major,
        seed=args.seed,
        rtol=args.rtol,
        atol=args.atol,
        use_cuda_graphs=args.use_cuda_graphs,
        backends=args.backends,
        warmup=args.warmup,
        rep=args.iterations,
        cooldown_seconds=args.cooldown_seconds,
        grouping=args.grouping,
        proton_out=args.proton_out,
        proton_buffer_size=args.proton_buffer_size,
        proton_buffer_type=args.proton_buffer_type,
        proton_sample_warps=args.proton_sample_warps,
        proton_format=args.proton_format,
        proton_optimizations=args.proton_optimizations,
        result_file=args.result_file,
        timing_details=args.timing_details,
        epilogue=args.epilogue,
    )
