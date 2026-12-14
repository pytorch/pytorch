# ramjet

ramjet builds your worktree on [Modal](https://modal.com) and runs a command or tests there, on GPUs your machine does not have. It takes the worktree as it is, edits and untracked files included, so there is nothing to commit or push, and you need no local build.

## Setup

```
pip install modal
modal token new
```

## Run a command

```
python -m tools.ramjet --gpu H100 run pytest test/test_nn.py -k linear
```

Everything after `run` is the command. It runs in the directory you run ramjet from, and ramjet exits with the command's exit code. The command gets no terminal and no input, so use `bash -c '...'` for pipes and `&&`. The sandbox stays warm for up to 15 minutes, so your next run skips the start.

## Run tests

```
python -m tools.ramjet --gpu L4 test test/dynamo
python -m tools.ramjet --gpu L4 test test/test_nn.py::TestNN::test_linear test/test_nn.py::TestNN
python -m tools.ramjet --gpu L4 test test/test_nn.py -- -k linear
python -m tools.ramjet --gpu L4 test --list test/dynamo
```

`test` runs the tests under each path through `run_test.py`, as CI does. Ramjet chooses how many containers to use for each run. A path is a test file, a directory of them, or a node id such as `test/test_nn.py::TestNN` or `test/test_nn.py::TestNN::test_linear`. Fully qualified test ids skip collection and run directly. Class node ids collect only that class. Arguments after `--` go to pytest. `--list` prints the tests and shards with their estimated execution time, cost and maximum container count.

For a single explicit device test without extra pytest arguments, Ramjet can ask PyTorch to generate only the requested method. This applies to files that instantiate device classes at the end and run them directly. If pytest cannot find the method before any test starts, Ramjet retries once with full generation and the same test ID. Files, directories, and mixed requests keep normal generation even when a shard has only one test.

A run ends with a summary: what it cost, how its tests ended and where their logs are. The same result goes to stdout as JSON, and the exit code is 1 if a test failed or did not run.

On GPU runs, ramjet defaults `PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda` for files and directories (skipping CPU-only device-type tests) and `PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC` for directories (skipping hardware-agnostic `GENERIC` classes), matching CUDA CI; named files keep their `GENERIC` classes and explicit `::` node ids get neither default. Because a GPU `./test` run matches CUDA CI, run without `--gpu` (or set either variable to `""`) when you also want CPU-only and `GENERIC` test coverage. Your `PYTORCH_*` and `TORCH*` variables go to the containers, so `PYTORCH_TEST_WITH_SLOW=1` also runs the slow tests. Tests marked `@periodic` run by default (pass `--no-periodic` to exclude them).

## Benchmark Ramjet

```
python -m tools.ramjet stress
python -m tools.ramjet stress --round 1
python -m tools.ramjet --cpu 32 stress
python -m tools.ramjet --gpu L4 stress --round 6
python -m tools.ramjet --gpu A10 stress
```

`stress` runs CPU and L4 in parallel by default. Use `--gpu L4` or `--gpu A10` to benchmark one GPU type. Without `--gpu`, specifying `--cpu` or `--memory` selects CPU only. The benchmark uses the same default container sizes and automatic scheduling as `test` and ignores local build and test environment overrides.

Each trial runs eight whole files, about 15,000 cases per machine. The large binary operator suite exercises sampling and sharding. Smaller files cover masked tensors, random numbers, shapes, transforms, state loading and module hooks. Sorting and selection run in isolation. This mix measures startup, collection, packing and execution on a small fleet. It does not measure scaling to hundreds of containers.

`--round N` sets the total number of trials per machine. The default is **4 rounds**, one cold and three warm. With three warm measurements, a single unusually slow run has less influence on the median. Use `--round 1` for just the cold run or `--round 6` for five warm measurements after the cold run.

Ramjet snapshots the worktree once and prepares each build once. Each machine runs its trials in sequence, without waiting for the other machines. The cold run starts without Modal test timings. All warm runs use the cold run's frozen timing history. These trials leave the workspace timing store untouched. Each trial starts a new Modal app, and the first trial may also pay for image setup.

Ramjet announces each round when the first machine starts it and lists all machines still scheduled for that round. On a terminal, parallel runs share one collecting line and one testing line. Each percentage uses the completed and total counts for the trials currently in that phase, so it can move backward when a machine joins. Ramjet shows the processes that have spent the longest on their current file first, across all machines.

The results log starts with the estimated total and its split between tests and builds. Each machine's **Cold** line shows the first run. If there are warm runs, **Warm** shows their median time and cost. With two or more warm runs, the sample size and the fastest and slowest times appear in parentheses. Wall time includes app startup, waiting for containers, collection, execution and teardown.

Compare the warm medians for the same machine, round count and `parallel` setting before and after a change. Concurrent runs can compete for workspace capacity. Check the time range for noise and repeat if the difference is small. Check that the resources, files, build keys, CI file times and outcome digests match across revisions. Missing CI file times change the estimates for cold runs.

The JSON report includes individual trials, phase times, container-seconds, sampled test counts, outcomes and Modal links. Each trial's `initial_plan` gives the scheduler's container limit, concurrency, predicted containers, execution time and cost before sampling. Compare those estimates with the actual `containers` used and each shard's duration and CPU usage in `shard_stats`. The `timing_hits` count covers exact timings for passing tests. Ramjet logs the report path even with `--log-level warn` or `error`.

Ramjet drops a machine from the comparison if a trial fails, reports a duplicate test, shows evidence of a retry, lacks timing or container usage data, or changes test IDs or outcomes. It finishes the other machines and exits nonzero. Ramjet can detect a shard restart when it sees that shard on two containers. Keep Ramjet's Python sources unchanged while the benchmark runs. Modal reloads them for each trial, so edits stop the benchmark.

Based on recent CPU and L4 measurements, expect roughly **$0.90 for the default eight trials** with cached images. Building images from scratch adds to the total. Ramjet estimates each trial's cost using the workspace rates for the requested resources. Modal reports actual charges later, and they may differ from the estimates.

## Options

Global options go before `run`, `test` or `stress`. Use `python -m tools.ramjet stress --help` for benchmark options.

- `--gpu` selects GPUs by Modal name, such as `L4`, `A100-80GB`, `H100`, or `B200:8` for eight. By default, `run` and `test` use CPU only. `stress` defaults to CPU and L4 and accepts only `L4` or `A10` for this option.
- `--cpu`, `--memory`: physical cores, and memory in MiB.
- `test --max-containers N` overrides automatic sizing with a total limit across pools. Use 0 for the original unbounded plan.
- `stress --round N` runs one cold trial and N−1 warm trials per machine. N must be at least 1 and defaults to 4.
- `--no-periodic` (after `test`): exclude `@periodic` and `@periodic(hours=24)` tests.
- `--build-cuda`, `--python-version`: the CUDA and Python versions.
- `--build-force`: build now, even if nothing the build reads has changed since the last build.
- `--log-level`: `debug` shows more.

For `run` and `test`, build variables in your environment, such as `DEBUG=1`, `BUILD_TEST=0`, `USE_*`, or `TORCH_CUDA_ARCH_LIST`, apply as they do locally. By default these commands build for the requested GPU architecture or use a CPU-only build without `--gpu`. `stress` ignores local build variables and prepares a build for each selected machine.

## Cost

Modal bills your workspace for what ramjet uses.

- A cold single-arch CUDA build with an empty cache takes ~20-25 minutes and costs ~$2-3 (a cold CPU-only build takes ~10 minutes and costs ~$1).
- Subsequent cold builds in the workspace (new worktrees, teammates, or after a build image expires in 30 days) reuse the shared ccache volume and upstream base images, taking 0-4 minutes and costing $0.00-$0.15.
- Later builds are incremental (~1 minute, a few cents), and changes that the build does not read, such as most Python files, need no build.
- After `run`, the sandbox keeps billing while it stays warm.

### How Ramjet chooses the container count

After collection, Ramjet estimates the unbounded plan using the selected tests, previous Modal runs, file startup times and isolation requirements. The number of processes that can share a container depends on its CPU, memory and GPU. The same tests can therefore use different container counts on different machines.

Ramjet tries packing the work onto fewer containers. It picks the cheapest plan that fits all shards in one wave and stays within 5% of the unbounded execution time estimate. It estimates the cost of each container from its longest shard and the time it stays warm. If a container has idle slots, Ramjet can split the longest pooled file further when doing so reduces both estimated cost and execution time. Fully qualified tests that skip collection keep their isolated shards. Multiple tests named in one file can split across shards based on their shared timing history.

The time budget applies to predicted shard execution. Collection, worker availability and runtime variation can change the total elapsed time. To compare plans, run the following commands with your own paths. Both collect tests on Modal, which can incur charges.

```
python -m tools.ramjet --gpu L4 test --list test/dynamo
python -m tools.ramjet --gpu L4 test --list --max-containers 0 test/dynamo
```

Look for `estimate.containers`, `estimate.seconds` and `estimate.cost_usd` in the JSON output. Listing shows the initial plan without running a sample. Use `--log-level debug` before `test` to see the initial estimates, observed sample times and changes in the plan.

### First runs

By default, Ramjet can resize a large workload as the first results arrive. It samples up to 128 actual tests across the run, distributed in proportion to test class size. To qualify, a pooled file must span multiple shards and have at least 2,048 unknown cases covering at least half its pooled selection. Isolated and subprocess tests keep their normal scheduling. Either form of `--max-containers`, including zero, bypasses sampling.

Ramjet excludes each process's first case to reduce device initialization bias. It averages the cases observed in each process, including elapsed time for a running case. It can raise the estimate to the median of those averages if most processes report more than 0.1 seconds per case. For this check only, it drops the two slowest observations from processes with at least three. This limits the effect of startup outliers while still detecting a mix of fast and slow cases.

The planner sizes the remaining tests using the same price and time rules. When late samples could still change a large plan, Ramjet sends half the shards first and checks again within ten seconds. If progress reports are missing, it releases all remaining work after 45 seconds or the estimated startup plus 20 seconds, whichever is longer. The clock starts when the first sample process reports starting, or at dispatch if no start arrives. Only unsent tests move. Sampled cases contribute to the same results and timing upload as other cases. Sampling adds startup time and can miss rare slow cases.

### Shared test timings

Ramjet reads timings from the `ramjet-timings` Modal Volume v2 in your workspace and environment while it collects tests. It uses the median of the ten most recent successful runs of each test on the same machine profile, or all available runs if there are fewer than ten. The profile includes GPU type and count, CPU cores, host memory, process slots and threads. Tests running alone have separate history from tests sharing a container.

Ramjet matches the test file's contents, build toolchain and configuration, and the file's effective `PYTORCH_TEST_*` settings. If a case has no successful timing, it can reuse the duration of a previous skip on that profile. Otherwise it tries one other single-GPU profile with matching CPU, memory and threads. The GPU model determines the default CUDA architecture, so only explicit architecture overrides enter the timing key. Build images always use the full configuration. If the file changed, it can then use the latest earlier revision with a passing time for that exact test ID, file path, machine profile and execution mode. An older revision only informs the matching case. Ramjet uses the current file's median for remaining unknowns only if it knows at least five cases and at least half of the eligible cases in the same pool. This keeps a focused run of a few expensive tests from distorting the estimate for a whole file.

During collection, Ramjet also fetches PyTorch's public CI file times. It takes the larger of the overall default and matching Linux GCC CPU or CUDA times, then divides by the number of selected cases. A whole-file request keeps this estimate with `--no-periodic`.

For N selected cases, the baseline for a case without history is `min(0.1, 8 / sqrt(N))` seconds. CI data can raise this estimate. Without CI data, including for tests run directly, Ramjet allows `min(1, 32 / sqrt(N))` seconds per case or four seconds for Inductor. This fallback also caps the CI estimate for classes and pytest filters so a small selection avoids paying for a whole file. File and subprocess startup costs are separate. Ramjet waits up to five additional seconds for shared history. Debug logs show how many cases lack Modal timings.

After execution the driver uploads one compressed JSON file containing hashed test IDs, file fingerprints, execution settings and elapsed milliseconds. It records single-attempt passes and skips separately, rounding durations below 1 ms up to 1 ms. It keeps usable observations even if another case fails or a shard times out. For multi-backend handlers it can sum sequential first attempts from separate reports. It ignores retries and ambiguous results. Timings never change which tests run. Listing only reads history. A missing or unavailable store never prevents a test from running.

Each run writes a unique file without overwriting anyone else's data. An upload retry reuses the same bytes and run ID. During collection the planner combines verified snapshots with up to 128 recent files (32 MiB) per profile. It counts each run only once per test, including when two drivers publish overlapping snapshots in reverse order.

The Modal Dict `ramjet-timings-maintenance` lets one active driver per profile start a merge in each 15-minute window. A merge reads up to 256 incoming files (32 MiB) in parallel. Large snapshots split across files. The driver verifies every part before retiring the files it merged. A later run can pick up unfinished work. No scheduled service is required.

Samples expire after 30 days even if nobody runs maintenance. Active drivers remove old files and enforce a soft 1 GiB storage budget. Storage pressure can evict older data sooner. Files can remain on the Volume while the workspace is idle.
