import argparse
import sys
import textwrap

import pandas as pd


def check_complete_results(actual, expected):
    """Require one row per expected model and at least one successful run."""
    names = expected["name"]
    if names.empty or names.isna().any() or names.eq("").any() or not names.is_unique:
        raise ValueError("Expected model names must be present and unique")
    results = actual["name"]
    if not results.is_unique or set(results) != set(names):
        raise ValueError(
            f"Incomplete performance results: {results.tolist()}, expected {names.tolist()}"
        )
    # A failed worker writes two zeros. A truncated row is not a failure report.
    metrics = actual[["speedup", "abs_latency"]].astype(float)
    succeeded = ((metrics > 0) & (metrics < float("inf"))).all(axis=1)
    failed = (metrics == 0).all(axis=1)
    invalid = results[~(succeeded | failed)]
    if not invalid.empty:
        raise ValueError(f"Invalid speedup or latency for {invalid.tolist()}")
    if not succeeded.any():
        raise ValueError("No successful performance results")


def check_perf_csv(filename, threshold, threshold_scale):
    """
    Basic performance checking.
    """
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print(f"Error: File {filename} not found")
        sys.exit(1)

    effective_threshold = threshold * threshold_scale
    print(f"Checking {filename} (speedup threshold >= {effective_threshold:.2f}x)\n")

    failed = []
    for _, row in df.iterrows():
        model_name = row["name"]
        speedup = float(row["speedup"])
        abs_latency = float(row["abs_latency"])
        compilation_latency = float(row["compilation_latency"])
        compression_ratio = float(row["compression_ratio"])
        eager_peak_mem = float(row["eager_peak_mem"])
        dynamo_peak_mem = float(row["dynamo_peak_mem"])

        perf_summary = f"{model_name:34} speedup={speedup:.3f}x"
        if pd.notna(abs_latency):
            perf_summary += f", latency={abs_latency:.1f} ms/iter"
        if pd.notna(compilation_latency):
            perf_summary += f", compile={compilation_latency:.3f}s"
        if pd.notna(compression_ratio):
            perf_summary += f", mem_ratio={1 / compression_ratio:.2f}x"
            if pd.notna(eager_peak_mem) and pd.notna(dynamo_peak_mem):
                perf_summary += (
                    f" (eager={eager_peak_mem:.1f} GB, dynamo={dynamo_peak_mem:.1f} GB)"
                )

        if speedup < effective_threshold:
            failed.append((model_name, speedup))

        print(perf_summary)

    if failed:
        print(
            textwrap.dedent(
                f"""
                Error {len(failed)} model(s) performance regressed
                    {" ".join([name for name, _ in failed])}
                """
            )
        )
        for name, sp in sorted(failed, key=lambda x: x[1]):
            pct_from_target = (sp / effective_threshold - 1.0) * 100.0
            print(
                f"  - {name}: {sp:.3f}x (< {effective_threshold:.2f}x; {pct_from_target:.1f}% from target)"
            )
        sys.exit(1)
    else:
        print(
            f"\nAll {len(df)} model(s) passed threshold check (>= {effective_threshold:.2f}x)"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", "-f", type=str, required=True, help="csv file name")
    check = parser.add_mutually_exclusive_group(required=True)
    check.add_argument(
        "--require-complete",
        metavar="EXPECTED_CSV",
        help=(
            "require one row per name in EXPECTED_CSV (only the name column is read), "
            "with finite positive speedup and latency for at least one model "
            "and two zeros for failed models"
        ),
    )
    check.add_argument(
        "--threshold", "-t", type=float, help="threshold speedup value to check against"
    )
    parser.add_argument(
        "--threshold-scale",
        "-s",
        type=float,
        help="multiply --threshold by this value (default: 1.0)",
    )
    args = parser.parse_args()
    if args.require_complete is not None:
        if args.threshold_scale is not None:
            parser.error("--threshold-scale requires --threshold")
        try:
            check_complete_results(
                pd.read_csv(args.file, dtype=str),
                pd.read_csv(args.require_complete, dtype=str),
            )
        except (OSError, KeyError, ValueError) as exc:
            sys.exit(f"Cannot validate {args.file}: {exc}")
    else:
        scale = 1.0 if args.threshold_scale is None else args.threshold_scale
        check_perf_csv(args.file, args.threshold, scale)
