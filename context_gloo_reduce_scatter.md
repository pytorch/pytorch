# Gloo native reduce-scatter context

## Issue

PyTorch issue [#205855](https://github.com/pytorch/pytorch/issues/205855) reports that
`ProcessGroupGloo::reduce_scatter_tensor` and `reduce_scatter_single` run a full
allreduce and then copy the rank-owned chunk. This means every rank reduces and
receives all `N` bytes even though each rank needs only `N / P`.

PR [#206123](https://github.com/pytorch/pytorch/pull/206123) replaces the eligible CPU
path with a true segmented ring reduce-scatter. The algorithm performs the
reduce-scatter half of a ring collective and stops before an allgather.

## Algorithm

- Each rank partitions its input into `P` equal chunks and further partitions each
  chunk into segments no larger than 4 MiB.
- Each rank initially sends segments from chunk `rank + 1` to its predecessor and
  receives the matching segments from its successor.
- The received segment is reduced into the cloned input buffer, and the accumulated
  segment advances around the ring.
- After `P - 1` hops, each rank owns the fully reduced chunk matching its rank.
- No rank materializes or receives the complete reduced tensor.

The expected per-rank network volume is approximately:

- ring allreduce: `2 * (P - 1) / P * N`
- ring reduce-scatter: `(P - 1) / P * N`

## Review fixes

The implementation now addresses the two blocking findings from the algorithm review:

1. **Distinct pending-operation buffers:** send and receive operations use two
   independent `gloo::transport::UnboundBuffer` objects per direction. Each buffer has
   at most one pending operation, satisfying Gloo's unbound-buffer contract.
2. **Collective eligibility agreement:** each rank computes eligibility locally and then
   participates in a tiny allreduce preflight. The native ring is used only if every
   rank agrees; otherwise all ranks use the existing allreduce fallback. This prevents
   rank-local native/fallback divergence and collective-tag mismatch.

Additional hardening includes a named `kReduceScatterSlotPrefix`, input cloning for
asynchronous immutability, complex SUM/AVG support, and fallback behavior for unsupported
CPU layouts, empty tensors, CUDA tensors, and mixed-shape list inputs.

All reduce-scatter entry points intentionally reject sparse or other non-strided input or
output tensors after a collective eligibility agreement. This is an explicit policy choice
because silently densifying a sparse tensor could turn a compact representation into a
very large dense tensor and unexpectedly exhaust memory. Single-tensor and coalesced
reduce-scatter also require dimension 0 on both input and output.

## Validation

- `test/distributed/test_c10d_gloo.py -k test_reduce_scatter`
- Result: 54 tests passed in 166.901 seconds.
- Coverage includes single-tensor, list, coalesced, multidimensional, segmented,
  concurrent, low-precision, complex SUM/AVG, reduction-op, bitwise, non-power-of-two,
  two-rank, and timeout/error paths.
- `git diff --check` passes.

## Exploratory Benchmark

This section records local exploratory timing, not a reproducible upstream benchmark
artifact. A benchmark script, raw dataset, machine details, affinity, and build
configuration are still needed before presenting exact performance numbers upstream.

Local run settings:

- CPU-only local-host Gloo build
- TCP transport over loopback
- world sizes 2, 4, and 8
- input sizes 1, 4, 16, and 64 MiB
- 21 samples per configuration after warm-up
- one thread per collective rank unless noted
- median of the slowest rank in each run
- speedup is baseline median divided by reduce-scatter median

### Overall results

- Median speedup versus allreduce: **1.19x**
- Median speedup versus allreduce plus rank-chunk copy: **1.24x**
- World-size median speedup versus allreduce plus copy:
  - 2 ranks: **1.20x**
  - 4 ranks: **1.27x**
  - 8 ranks: **1.33x**
- Input-size median speedup versus allreduce plus copy:
  - 1 MiB: **1.09x**
  - 4 MiB: **1.31x**
  - 16 MiB: **1.36x**
  - 64 MiB: **1.20x**

### Per-configuration results

| World size | Threads | Input | Reduce-scatter median | Allreduce median | Allreduce + copy median | Speedup vs allreduce | Speedup vs allreduce + copy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 1 MiB | 0.469 ms | 0.601 ms | 0.561 ms | 1.28x | 1.20x |
| 2 | 1 | 4 MiB | 1.688 ms | 2.048 ms | 2.212 ms | 1.21x | 1.31x |
| 2 | 1 | 16 MiB | 5.903 ms | 6.384 ms | 7.068 ms | 1.08x | 1.20x |
| 2 | 1 | 64 MiB | 32.560 ms | 29.707 ms | 34.711 ms | 0.91x | 1.07x |
| 2 | 2 | 1 MiB | 0.634 ms | 0.703 ms | 0.753 ms | 1.11x | 1.19x |
| 2 | 2 | 4 MiB | 1.694 ms | 2.116 ms | 2.273 ms | 1.25x | 1.34x |
| 2 | 2 | 16 MiB | 5.974 ms | 6.510 ms | 7.166 ms | 1.09x | 1.20x |
| 2 | 2 | 64 MiB | 33.922 ms | 35.511 ms | 44.668 ms | 1.05x | 1.32x |
| 2 | 4 | 1 MiB | 0.788 ms | 0.710 ms | 0.727 ms | 0.90x | 0.92x |
| 2 | 4 | 4 MiB | 1.895 ms | 2.136 ms | 2.078 ms | 1.13x | 1.10x |
| 2 | 4 | 16 MiB | 5.875 ms | 6.202 ms | 7.368 ms | 1.06x | 1.25x |
| 2 | 4 | 64 MiB | 33.289 ms | 28.504 ms | 33.442 ms | 0.86x | 1.00x |
| 4 | 1 | 1 MiB | 0.731 ms | 0.926 ms | 0.939 ms | 1.27x | 1.29x |
| 4 | 1 | 4 MiB | 2.338 ms | 2.793 ms | 2.919 ms | 1.19x | 1.25x |
| 4 | 1 | 16 MiB | 8.982 ms | 8.642 ms | 12.221 ms | 0.96x | 1.36x |
| 4 | 1 | 64 MiB | 39.946 ms | 60.632 ms | 53.012 ms | 1.52x | 1.33x |
| 4 | 2 | 1 MiB | 1.090 ms | 1.140 ms | 1.185 ms | 1.05x | 1.09x |
| 4 | 2 | 4 MiB | 2.271 ms | 2.954 ms | 3.591 ms | 1.30x | 1.58x |
| 4 | 2 | 16 MiB | 7.626 ms | 11.538 ms | 11.298 ms | 1.51x | 1.48x |
| 4 | 2 | 64 MiB | 38.698 ms | 48.048 ms | 45.871 ms | 1.24x | 1.19x |
| 4 | 4 | 1 MiB | 1.040 ms | 1.126 ms | 1.157 ms | 1.08x | 1.11x |
| 4 | 4 | 4 MiB | 2.441 ms | 2.847 ms | 2.963 ms | 1.17x | 1.21x |
| 4 | 4 | 16 MiB | 7.528 ms | 8.901 ms | 9.705 ms | 1.18x | 1.29x |
| 4 | 4 | 64 MiB | 43.111 ms | 47.446 ms | 46.963 ms | 1.10x | 1.09x |
| 8 | 1 | 1 MiB | 1.595 ms | 1.569 ms | 1.627 ms | 0.98x | 1.02x |
| 8 | 1 | 4 MiB | 2.816 ms | 3.465 ms | 3.495 ms | 1.23x | 1.24x |
| 8 | 1 | 16 MiB | 8.954 ms | 12.461 ms | 12.871 ms | 1.39x | 1.44x |
| 8 | 1 | 64 MiB | 53.261 ms | 65.730 ms | 69.435 ms | 1.23x | 1.30x |
| 8 | 2 | 1 MiB | 1.668 ms | 1.804 ms | 1.733 ms | 1.08x | 1.04x |
| 8 | 2 | 4 MiB | 2.878 ms | 3.659 ms | 3.909 ms | 1.27x | 1.36x |
| 8 | 2 | 16 MiB | 9.391 ms | 13.289 ms | 13.692 ms | 1.42x | 1.46x |
| 8 | 2 | 64 MiB | 49.481 ms | 62.387 ms | 59.227 ms | 1.26x | 1.20x |
| 8 | 4 | 1 MiB | 1.958 ms | 2.238 ms | 2.082 ms | 1.14x | 1.06x |
| 8 | 4 | 4 MiB | 3.358 ms | 4.382 ms | 5.023 ms | 1.30x | 1.50x |
| 8 | 4 | 16 MiB | 11.526 ms | 15.853 ms | 16.510 ms | 1.38x | 1.43x |
| 8 | 4 | 64 MiB | 51.144 ms | 64.267 ms | 70.080 ms | 1.26x | 1.37x |

The 4 MiB segment cap was selected from local tuning experiments. These exploratory
results show improved loopback medians in most measured configurations, not an
unconditional speedup. Additional multi-node, transport-specific, and reproducible
benchmark data is still needed for a broader upstream performance conclusion.
