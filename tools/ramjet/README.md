# ramjet

ramjet builds your PyTorch worktree on [Modal](https://modal.com) and runs commands or tests there, on GPUs your machine doesn't have. It takes your changes as they are, uncommitted and untracked files included, so you don't need to commit, push or build anything yourself.

Edits inside submodules are not sent, and edits to `.ci/docker` don't change the image that ramjet builds on.

## Setup

```
pip install 'modal>=1.6.4'
modal token new
```

## Usage

Pick a GPU with `--gpu`, or leave it out to use only CPUs. `--help` lists the other options.

### Test

```
python -m tools.ramjet --gpu L4 test test/dynamo
python -m tools.ramjet --gpu L4 test test/test_nn.py -- -k linear
python -m tools.ramjet --gpu L4 test test/test_nn.py::TestNN::test_linear_broadcasting
```

`test` runs a directory, a file or a single test through `run_test.py`, as CI does, spread over many containers. `test --help` says more.

On a GPU, it leaves out the same tests as CUDA CI: the CPU variants of device tests and, when you name a directory, `GENERIC` classes. Run it without `--gpu` for those. Tests that CI has disabled do run.

Use `test` if you only need a few runs. If you're iterating, changing code and rerunning the same few tests over and over, `run pytest` is faster, because its sandbox stays up between runs:

```
python -m tools.ramjet --gpu L4 run pytest test/test_nn.py -k "linear and cuda"
```

After a Python change, one or two quick tests take about 10 seconds this way and 30 with `test`, but the sandbox is billed while it waits for your next run. Filter for `cuda`, or the CPU variants run too. Once pytest takes longer than about 2 minutes, `test` is faster, because it spreads the tests over containers.

### Arbitrary commands

```
python -m tools.ramjet --gpu H100 run python repro.py
```

`run` runs any command. Its sandbox stays warm for up to 5 minutes afterwards so that your next run starts faster. That time is billed too. `run --list-warm` lists your warm sandboxes, and what each has cost so far, as JSON.

## Changing ramjet

- Log with `log` from `logger.py`. Use `print` only for output that belongs on stdout.
- Don't raise an error for the user to read: call `log.error`, then `sys.exit`. Code that runs in a container may raise.
- Before and after a change to how tests are scheduled, run `python -m tools.ramjet stress` and compare the times. It costs about $0.90. Don't edit ramjet while it runs.
