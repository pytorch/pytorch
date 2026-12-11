import argparse
import os
import sys


os.environ["KINETO_LOG_LEVEL"] = "6"

import torch
from torch._inductor.utils import do_bench_using_profiling
from torch.nn import functional as F
from torch.nn.functional import SwizzleType
from torch.testing._internal.common_quantized import (
    mxfp8_32x32_swizzle_f,
    to_mxfp,
    to_nvfp4,
)


_KERNELS = {
    "mxfp8_dim_k_swizzle": ((-2, -1), False, True),
    "mxfp8_dim_m_swizzle": ((-1, -2), False, True),
    "mxfp8_dim_km_swizzle": ("dual", False, True),
    "mxfp8_dim_km_32x32_swizzle": ("dual", True, True),
    "mxfp8_dim_k_32x32_swizzle": ((-2, -1), True, True),
    "mxfp8_dim_k": ((-2, -1), False, False),
    "mxfp4_dim_k_swizzle": ((-2, -1), False, True),
    "mxfp4_dim_m_swizzle": ((-1, -2), False, True),
    "mxfp4_dim_km_swizzle": ("dual", False, True),
    "mxfp4_dim_k": ((-2, -1), False, False),
    "nvfp4_dim_k_swizzle": ((-2, -1), False, True),
    "nvfp4_dim_m_swizzle": ((-1, -2), False, True),
    "nvfp4_dim_km_swizzle": ("dual", False, True),
    "nvfp4_dim_k": ((-2, -1), False, False),
}
_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_OUTPUT_METRICS = ("gpu_time_ms", "tb_s")


def _parse_names(value, choices, option):
    names = [name.strip() for name in value.split(",")]
    if not all(names) or any(name not in choices for name in names):
        raise ValueError(f"invalid {option} {value!r}; choose from {tuple(choices)}")
    return list(dict.fromkeys(names))


def _parse_sizes(value, name):
    try:
        sizes = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise ValueError(f"{name} must be comma-separated positive integers") from exc
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError(f"{name} must be comma-separated positive integers")
    return sizes


def _reference_dim_k(input, square, swizzled, qformat, plane_scale=None):
    if square:
        return mxfp8_32x32_swizzle_f(input)
    swizzle_type = SwizzleType.SWIZZLE_32_4_4 if swizzled else SwizzleType.NO_SWIZZLE
    if qformat == "nvfp4":
        scales, qdata = to_nvfp4(input, plane_scale, swizzle_type)
    else:
        scales, qdata = to_mxfp(input, format=qformat, swizzle_type=swizzle_type)
    return qdata, scales


def _reference(input, dim: int, square, swizzled, qformat, plane_scale=None):
    if input.ndim != 2 or dim not in (-2, -1, 0, 1):
        raise ValueError(f"unsupported quantization dim: {dim}")
    dim %= 2
    if dim == 0:
        if not swizzled:
            raise ValueError("dim-m benchmark reference requires swizzled scales")
        qdata, scales = _reference_dim_k(
            input.t().contiguous(), square, swizzled, qformat, plane_scale
        )
        return qdata.t(), scales.t()
    return _reference_dim_k(input, square, swizzled, qformat, plane_scale)


def _benchmark_one(kernel, M, K, dtype, warmup, rep):
    torch.manual_seed(0)
    input = torch.randn(M, K, dtype=dtype, device="cuda")
    selection, square, swizzled = _KERNELS[kernel]
    qformat = kernel.split("_", 1)[0]
    qdata_dtype = (
        torch.float4_e2m1fn_x2 if qformat in ("mxfp4", "nvfp4") else torch.float8_e4m3fn
    )
    swizzle_type = SwizzleType.SWIZZLE_32_4_4 if swizzled else SwizzleType.NO_SWIZZLE
    quantize = F.quantize_tensor_dual if selection == "dual" else F.quantize_tensor
    plane_scale = (
        input.float().abs().amax().reshape(1) / (6 * 448)
        if qformat == "nvfp4"
        else None
    )
    precalculated_scale = (
        ([plane_scale], [plane_scale])
        if qformat == "nvfp4" and selection == "dual"
        else ([plane_scale] if qformat == "nvfp4" else None)
    )

    def run():
        return quantize(
            input,
            dim=(-2, -1) if selection == "dual" else selection,
            qdata_dtype=qdata_dtype,
            scaling_algorithm=F.ScalingAlgorithm.NVFP4_E4M3_RN
            if qformat == "nvfp4"
            else F.ScalingAlgorithm.MXFP_E8M0_RU,
            scaling_type=F.ScalingType.BlockWise1x16
            if qformat == "nvfp4"
            else F.ScalingType.BlockWise1x32,
            precalculated_scale=precalculated_scale,
            swizzle_type=swizzle_type,
            scaling_type_use_square_block_size=square,
        )

    outputs = run()
    torch.cuda.synchronize()
    if selection == "dual":
        expected = (
            *_reference(input, -1, square, swizzled, qformat, plane_scale),
            *_reference(input, -2, square, swizzled, qformat, plane_scale),
        )
    else:
        expected = _reference(
            input, selection[-1], square, swizzled, qformat, plane_scale
        )
    if len(outputs) != len(expected):
        raise AssertionError(f"expected {len(expected)} outputs, got {len(outputs)}")
    for index, (output, reference) in enumerate(zip(outputs, expected)):
        output_bytes = output.view(torch.uint8).flatten()
        reference_bytes = reference.view(torch.uint8).flatten()
        if not torch.equal(output_bytes, reference_bytes):
            raise AssertionError(f"{kernel}: output {index} differs from reference")

    bytes_per_iter = input.nbytes + sum(output.nbytes for output in outputs)
    for _ in range(2):
        run()
    torch.cuda.synchronize()

    gpu_time_ms = do_bench_using_profiling(run, warmup=warmup, rep=rep)
    gbps = bytes_per_iter / (gpu_time_ms * 1e6)
    return gpu_time_ms, gbps


def _format_metric(result, metric):
    gpu_time_ms, gbps = result
    if metric == "gpu_time_ms":
        return f"{gpu_time_ms:.4f}"
    return f"{gbps / 1000:.3f}"


def _print_table(headers, rows):
    widths = [
        max(len(str(header)), *(len(str(row[index])) for row in rows))
        for index, header in enumerate(headers)
    ]

    def format_row(values):
        cells = (str(value).rjust(width) for value, width in zip(values, widths))
        return "| " + " | ".join(cells) + " |"

    print(format_row(headers))
    print("|" + "|".join("-" * (width + 2) for width in widths) + "|")
    for row in rows:
        print(format_row(row))


def main():
    parser = argparse.ArgumentParser(description="Benchmark CUDA tensor quantization")
    parser.add_argument(
        "--kernel",
        default="mxfp8_dim_k_swizzle",
        help=f"comma-separated: {', '.join(_KERNELS)}",
    )
    parser.add_argument("--M", help="M or comma-separated M values (default: 16384)")
    parser.add_argument("--K", help="K or comma-separated K values (default: 16384)")
    parser.add_argument("--mk_mode", choices=("pair", "cartesian"))
    parser.add_argument(
        "--output_metrics",
        default="tb_s",
        help="comma-separated gpu_time_ms,tb_s",
    )
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bfloat16")
    parser.add_argument(
        "--warmup",
        type=int,
        default=25,
        help="profiling warmup budget in ms (default: 25)",
    )
    parser.add_argument(
        "--rep",
        type=int,
        default=100,
        help="profiling measurement budget in ms (default: 100)",
    )
    args = parser.parse_args()

    try:
        if args.warmup < 0 or args.rep <= 0:
            raise ValueError("warmup must be nonnegative and rep must be positive")
        kernels = _parse_names(args.kernel, _KERNELS, "kernel")
        metrics = _parse_names(args.output_metrics, _OUTPUT_METRICS, "output_metrics")
        m_values = _parse_sizes(args.M if args.M is not None else "16384", "M")
        k_values = _parse_sizes(args.K if args.K is not None else "16384", "K")
        mk_mode = args.mk_mode or "pair"
        if mk_mode == "pair":
            if len(m_values) != len(k_values):
                raise ValueError(
                    "pair mk_mode requires the same number of M and K values"
                )
            shapes = list(zip(m_values, k_values))
        else:
            shapes = [(m, k) for m in m_values for k in k_values]
    except ValueError as exc:
        parser.error(str(exc))

    if not torch.cuda.is_available() or torch.version.hip is not None:
        parser.error("TMA quantization requires an NVIDIA CUDA GPU")
    if torch.cuda.get_device_capability() < (10, 0):
        parser.error("TMA quantization requires CUDA capability 10.0 or newer")

    device = torch.cuda.get_device_name()
    profiler_scratch = torch.empty(1, dtype=torch.int32, device="cuda")
    do_bench_using_profiling(
        profiler_scratch.zero_, warmup=2, rep=2, is_vetted_benchmarking=True
    )

    for index, kernel in enumerate(kernels):
        results = {
            (m, k): _benchmark_one(
                kernel, m, k, _DTYPES[args.dtype], args.warmup, args.rep
            )
            for m, k in shapes
        }
        if index:
            print()
        print(f"kernel: {kernel}  dtype: {args.dtype}")
        print(f"device: {device}")
        print(f"profiling: warmup={args.warmup} ms, rep={args.rep} ms")
        if mk_mode == "pair":
            headers = ["(M, K)", *metrics]
            rows = [
                [
                    f"({m}, {k})",
                    *(_format_metric(results[(m, k)], metric) for metric in metrics),
                ]
                for m, k in shapes
            ]
            _print_table(headers, rows)
        else:
            for metric_index, metric in enumerate(metrics):
                if metric_index:
                    print()
                print(f"metric: {metric}")
                rows = [
                    [m, *(_format_metric(results[(m, k)], metric) for k in k_values)]
                    for m in m_values
                ]
                _print_table(("M \\ K", *k_values), rows)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
