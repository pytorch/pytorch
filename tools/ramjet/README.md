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

`test` runs the tests under each path through `run_test.py`, as CI does, on as many containers as Modal gives you. A path is a test file, a directory of them, or a node id such as `test/test_nn.py::TestNN` or `test/test_nn.py::TestNN::test_linear`. Fully qualified test ids skip collection and run directly; class node ids collect only that class. Arguments after `--` go to pytest. `--list` prints the tests instead of running them, with an estimate of the run's time and cost.

A run ends with a summary: what it cost, how its tests ended and where their logs are. The same result goes to stdout as JSON, and the exit code is 1 if a test failed or did not run.

On GPU runs, ramjet defaults `PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda` for files and directories (skipping CPU-only device-type tests) and `PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC` for directories (skipping hardware-agnostic `GENERIC` classes), matching CUDA CI; named files keep their `GENERIC` classes and explicit `::` node ids get neither default. Because a GPU `./test` run matches CUDA CI, run without `--gpu` (or set either variable to `""`) when you also want CPU-only and `GENERIC` test coverage. Your `PYTORCH_*` and `TORCH*` variables go to the containers, so `PYTORCH_TEST_WITH_SLOW=1` also runs the slow tests. Tests marked `@periodic` run by default (pass `--no-periodic` to exclude them).

## Options

Options go before `run` or `test`. `python -m tools.ramjet --help` lists every choice.

- `--gpu`: the GPUs, as Modal names them, such as `L4`, `A100-80GB`, `H100`, or `B200:8` for eight. Without it there is no GPU.
- `--cpu`, `--memory`: physical cores, and memory in MiB.
- `--max-containers` (after `test`): cap on total concurrent containers across pools (default: unbounded).
- `--no-periodic` (after `test`): exclude `@periodic` and `@periodic(hours=24)` tests.
- `--build-cuda`, `--python-version`: the CUDA and Python versions.
- `--log-level`: `debug` shows more.

Build variables in your environment, such as `DEBUG=1`, `BUILD_TEST=0`, `USE_*`, or `TORCH_CUDA_ARCH_LIST`, apply to the build as they do locally. By default, ramjet builds only for the `--gpu` architecture you asked for (or CPU-only without `--gpu`).

## Cost

Modal bills your workspace for what ramjet uses.

- A cold single-arch CUDA build with an empty cache takes ~20-25 minutes and costs ~$2-3 (a cold CPU-only build takes ~10 minutes and costs ~$1).
- Subsequent cold builds in the workspace (new worktrees, teammates, or after a build image expires in 30 days) reuse the shared ccache volume and upstream base images, taking 0-4 minutes and costing $0.00-$0.15.
- Later builds are incremental (~1 minute, a few cents), and changes that the build does not read, such as most Python files, need no build.
- After `run`, the sandbox keeps billing while it stays warm.
- By default, `test` runs with unbounded concurrent containers (up to your Modal workspace quota); pass `--max-containers N` to cap total concurrent containers across pools. Pass `--list` to inspect the planned shard count, time, and cost without running, or `--log-level debug` to log the plan before running shards.
