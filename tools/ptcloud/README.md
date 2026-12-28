# ptcloud

ptcloud builds, tests, and runs PyTorch in a remote execution environment ([Modal](https://modal.com)). Reasons for using ptcloud:

- Access various GPU types and quantities (e.g. B300s, H100s, L4s)
- Run a large number of tests or commands in parallel
- Support large-scale parallel GPU access for agentic work

## Setup

ptcloud needs Linux or macOS.

```
pip install 'modal>=1.7.1'
modal token new
```

It builds from the upstream commit your branch is based on, so your clone needs a git remote for `pytorch/pytorch` with `main` fetched. If you cloned a fork:

```
git remote add upstream https://github.com/pytorch/pytorch.git && git fetch upstream main
```

## Usage

Both `run` and `test` automatically sync your local changes (uncommitted and untracked files included) and build PyTorch incrementally, skipping rebuilds for Python-only edits. Gitignored files (e.g. `agent_space/`) and submodule edits aren't sent, and `.ci/docker` edits don't affect the base image.

Pass `--gpu` to pick a GPU (e.g. `L4`, `H100`, or `H100:2` for multiple GPUs), or omit it to run on CPUs only. Your shell's environment is not forwarded: pass build variables with `--build-env NAME=VALUE` and test container variables with `test -e NAME=VALUE` (or `run env NAME=VALUE ...`). See `--help` for other options.

### Building PyTorch

With a warm ccache (your Modal workspace shares one), the first build takes 2 to 9 minutes and costs about $0.07 for CPU or $0.27 for an L4. Later builds only recompile what changed.

Each worktree keeps a separate build per GPU architecture, CUDA version, Python version, `--build-env`, and Modal workspace. A new combination builds from scratch, and so does `--build-force`. ptcloud also rebuilds from scratch after 25 days, to pick up upstream `.ci/docker` updates.

### Running arbitrary commands: `ptcloud run`

Use `run` to execute any command in a remote sandbox:

```
python -m tools.ptcloud --gpu H100 run python repro.py
```

The sandbox stays warm for up to 5 minutes after a command finishes so follow-up runs start faster. Idle time is billed too; `run --list-warm` lists the warm sandboxes of all your worktrees and what each has cost so far. Commands time out after 4 hours.

Files that a command writes stay in the warm sandbox and don't come back to your worktree. After `run env EXPECTTEST_ACCEPT=1 pytest ...`, for example, follow-up runs pass against edits you don't have locally.

To copy a file out, `cat` it (`run` passes raw bytes through, so binary files work too). Use the same `--gpu`, `--cpu`, and `--memory` as the run that wrote it, since each size has its own sandbox:

```
python -m tools.ptcloud --gpu H100 run cat trace.json > /tmp/trace.json
```

**Never redirect to a path inside the worktree.** Your shell empties that file before ptcloud syncs, so `> trace.json` would wipe the sandbox's copy too.

### Running a large number of tests: `ptcloud test`

Use `test` to run a directory, a file, or a single test through `run_test.py` (as CI does), sharded across multiple containers in parallel:

```
python -m tools.ptcloud --gpu L4 test test/test_ops.py
python -m tools.ptcloud --gpu L4 test test/test_nn.py -- -k linear
python -m tools.ptcloud --gpu L4 test test/test_nn.py::TestNN::test_linear_broadcasting
python -m tools.ptcloud --gpu L4 test --no-periodic test/dynamo
```

On a GPU, `test` mirrors CUDA CI's device selection: it leaves out the CPU variants of device tests and, when given a directory, `GENERIC` test classes. Omit `--gpu` to run those on CPU instead. Tests that CI has disabled still run, and so do `@periodic` tests unless you pass `--no-periodic`. See `test --help` for more options.

`test` exits with 1 if anything fails and, like pytest, with 5 if no test matches.

### Choosing between `run` and `test`

You can also run tests directly with `run pytest`:

```
python -m tools.ptcloud --gpu L4 run pytest test/test_nn.py -k "linear and cuda"
```

| | `run` | `test` |
| --- | --- | --- |
| **Arbitrary commands** | ✅ Any command (including non-`run_test.py` tests) | ❌ `run_test.py` tests only |
| **Fast iteration** | ✅ ~10s after a Python edit (warm sandbox) | ⚠️ ~30s after a Python edit |
| **Large test runs (>2 min)** | ❌ Single container | ✅ Parallel across containers |
| **Idle billing** | ⚠️ Bills up to 5 min while warm | ✅ None |
| **Device filtering** | ⚠️ Manual (filter for `cuda` on a GPU) | ✅ Automatic (matches CUDA CI) |

### Finding logs and results

`test` prints its result as JSON on stdout. ptcloud keeps that and its logs in `/tmp/ptcloud-<user>/<worktree>-<hash>/` (or under `$TMPDIR`):

- `tests/<run>/result.json`: the result, plus the command that repeats the run
- `tests/<run>/tests.jsonl`: the outcome and time of each test, one per line
- `tests/<run>/shard-<N>.log`: the output of each shard's `run_test.py`
- `builds/<key>.log`: the output of the last build of each kind

### Known test behavior on Modal

A few tests fail on Modal without any local changes: 12 on CPU and 15 to 18 on an L4 in full runs on December 25, 2026. `test/distributed/elastic/test_control_plane.py` hangs, because gVisor (Modal's container runtime) doesn't wake a thread blocked on a UNIX socket when the socket is shut down. Leave it out of larger runs with `-- -k "not test_control_plane.py"` (note: runs with pytest args do not save timings for future plans).

Multi-GPU runs were checked with `--gpu L4:4` on `test/test_multigpu.py`, `test/distributed/test_c10d_spawn_nccl.py`, and `test/distributed/test_c10d_ops_nccl.py`, which all pass.

### Reporting spend by user: `ptcloud stats`

Report workspace Modal spend by user in USD as JSON across `build`, `run`, `test`, and other Modal apps (defaulting to the start of the current year through today):

```
python -m tools.ptcloud stats
python -m tools.ptcloud stats --start-date 2026-12-01 --end-date 2026-12-27
```

This needs a Team or Enterprise Modal plan. Other apps are matched to users through Modal's audit logs, which need an Enterprise plan and an Owner or Manager role; without them, that spend is listed under `unknown`.

## Developing ptcloud

- Log with `log` from `logger.py`. Use `print` only for output that belongs on stdout.
- Don't raise an error for the user to read: call `log.error`, then `sys.exit`. Code that runs in a container may raise.
- Before and after a change to how tests are scheduled, run `python -m tools.ptcloud stress` and compare the times. It costs about $0.90. Don't edit ptcloud while it runs.
