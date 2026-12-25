"""Build this worktree on Modal to run commands, tests, or a scheduling benchmark."""

import argparse
import contextlib
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

import modal

from tools.ramjet import build, common, lineage, progress, run, stress, sync, test
from tools.ramjet.logger import LEVEL_NAMES, log, setup_logger


PROG = "python -m tools.ramjet"
RUN_USAGE = f"{PROG} [OPTIONS] run (COMMAND [ARGS...] | --list-warm)"
TEST_USAGE = (
    f"{PROG} [OPTIONS] test [--list] [--max-containers N] PATH... [-- PYTEST_ARGS...]"
)
STRESS_USAGE = f"{PROG} [OPTIONS] stress [--round N]"


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """ramjet's options, and what goes on as given: run's command, or the pytest
    arguments after test's --. Without a subcommand, prints the help and exits."""
    split = argv.index("--") if "--" in argv else len(argv)
    usage = f"{RUN_USAGE}\n       {TEST_USAGE}\n       {STRESS_USAGE}"
    parser = argparse.ArgumentParser(prog=PROG, usage=usage)
    # Named and given as modal shell takes them
    runner_group = parser.add_argument_group(
        "runner (the sandbox run's COMMAND runs in, or each of test's containers)"
    )
    runner_group.add_argument(
        "--gpu",
        type=str.upper,  # as Modal does
        choices=run.GPU_CHOICES,
        help="GPUs as Modal names them, with :N for N of them (default: none)",
    )
    runner_group.add_argument(
        "--cpu",
        type=int,
        choices=run.CPU_CHOICES,
        help=f"physical cores (default: {run.CORES_PER_GPU} per GPU, "
        f"or {run.CORES_PER_GPU} without one; for test, sized to the GPU)",
    )
    runner_group.add_argument(
        "--memory",
        type=int,
        choices=run.MEMORY_CHOICES,
        help=f"memory in MiB (default: {run.MIB_PER_CORE} per core; "
        f"for test, {test.MIB_PER_CORE})",
    )
    build_group = parser.add_argument_group("build")
    # What these two can be is CI's to say, at the upstream commit your branch is
    # based on: main checks them once it has that commit
    build_group.add_argument(
        "--build-cuda",
        metavar="VERSION",
        help="the CUDA version to build with, of those CI has an image for (default: "
        "that of PyTorch's default wheel)",
    )
    build_group.add_argument(
        "--build-force",
        action="store_true",
        help="build now, even if nothing the build reads has changed",
    )
    parser.add_argument(
        "--python-version",
        metavar="VERSION",
        help="the Python version of the builder and the runner, of those PyTorch "
        "ships wheels for (default: CI's image's)",
    )
    parser.add_argument(
        "--log-level",
        choices=LEVEL_NAMES,
        default="info",
        help="the least severe messages to show (default: %(default)s)",
    )
    commands = parser.add_subparsers(dest="subcommand", title="subcommands")
    run_parser = commands.add_parser(
        "run",
        usage=RUN_USAGE,
        help="run COMMAND in a sandbox of this size",
        description="Run COMMAND in a sandbox sized by --gpu, --cpu and --memory, in "
        "the directory you run ramjet from. ramjet's options go before run; what "
        "follows it is the command, as given: pytest test/test_nn.py -k linear, or "
        "bash -c '...' for pipes and &&. The command gets no terminal and no input, "
        "and ramjet exits with its exit code. The sandbox stays warm for your next "
        "run.",
    )
    run_parser.add_argument(
        "--list-warm",
        action="store_true",
        help="print the warm sandboxes of all your worktrees on this machine, and what "
        "each has cost so far, on stdout as one JSON document, and run nothing",
    )
    run_parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        metavar="COMMAND",
        help="the command and its arguments",
    )
    test_parser = commands.add_parser(
        "test",
        usage=TEST_USAGE,
        help="run the tests under each PATH that run_test.py runs",
        description="Collect each test file under the PATHs in a container sized by "
        "--gpu, --cpu and --memory. Cut the tests into single-process shards by Modal's "
        "times, and run them through run_test.py across containers, with as many "
        "concurrent shards per container as its cores, its memory and its GPU's "
        "memory fit. The run's result is one JSON document on stdout, with each test "
        "that fails, and the exit code is 1 if any does, or if something a PATH names "
        "could not be listed: a test that its file lacks, or a file that run_test.py "
        "doesn't run in the container. PYTEST_ARGS go to the "
        "collection and to every test file, so -- -k linear runs fewer tests. On GPU "
        "runs, ramjet defaults PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda for files and "
        "directories, and PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC for "
        "directories, to match CUDA CI (set either to '' to override; explicit :: "
        "node ids get neither default). When a file also runs whole and its listing "
        "holds a test that a node id names, that test runs once, under the file's "
        "defaults. Your PYTORCH_* and TORCH* variables go to the containers: with "
        "PYTORCH_TEST_WITH_SLOW=1 the slow tests run too.",
    )
    test_parser.add_argument(
        "--list",
        action="store_true",
        help="print the shards and their tests on stdout, as one JSON document, and "
        "run nothing",
    )
    test_parser.add_argument(
        "--max-containers",
        type=int,
        metavar="N",
        help="override automatic sizing with a total container limit across pools "
        "(0 for unbounded)",
    )
    test_parser.add_argument(
        "--no-periodic",
        action="store_true",
        help="exclude tests marked @periodic or @periodic(hours=24)",
    )
    test_parser.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="a test file, a directory of them, or a node id such as "
        "test/test_nn.py::TestNN or test/test_nn.py::TestNN::test_linear, "
        "that run_test.py runs (fully qualified tests skip collection)",
    )
    stress_parser = commands.add_parser(
        "stress",
        usage=STRESS_USAGE,
        help="benchmark test scheduling on CPU and L4 by default",
        description="Benchmark CPU and L4 in parallel by default. "
        "Use --gpu L4 or --gpu A10 to select one GPU. "
        "Use --cpu or --memory without --gpu for CPU only. Stress ignores local "
        "build and test environment overrides. The summary reports wall time "
        "and estimated cost per run, plus the total including builds.",
    )
    stress_parser.add_argument(
        "--round",
        dest="rounds",
        type=int,
        default=4,
        metavar="N",
        help="total runs per machine (default %(default)s). The first run is cold "
        "and the rest are warm. Use 1 for a cold run only.",
    )
    options, rest = parser.parse_args(argv[:split]), argv[split + 1 :]
    if options.subcommand is None:
        parser.print_help(sys.stderr)
        sys.exit(2)
    if options.subcommand == "run":
        # A -- right after run ends ramjet's options; a later one is the command's
        command = vars(options).pop("command")
        rest = command + argv[split:] if command else rest
        if options.list_warm and rest:
            run_parser.error("--list-warm takes no command")
        if not (options.list_warm or rest):
            run_parser.error("the command to run goes after run")
    elif options.subcommand == "test":
        if options.max_containers is not None and options.max_containers < 0:
            test_parser.error("--max-containers must be 0 (unbounded) or more")
    elif options.subcommand == "stress":
        if options.rounds < 1:
            stress_parser.error("--round must be at least 1")
        if options.gpu not in (None, "L4", "A10"):
            stress_parser.error("stress supports only --gpu L4 or --gpu A10")
        if split < len(argv):
            stress_parser.error("stress takes no pytest arguments")
    return options, rest


def main() -> int:
    setup_logger()  # first: reading the options can fail
    options, arguments = parse_args(sys.argv[1:])
    log.setLevel(LEVEL_NAMES[options.log_level])
    if options.subcommand == "stress":
        return stress.benchmark(options)
    if options.subcommand == "run" and options.list_warm:
        print(json.dumps(run.list_warm(), indent=2))
        return 0
    user_config = lineage.build_config(os.environ)
    yours = test.container_env(os.environ)
    testing = options.subcommand == "test"
    chosen: list[test.Selection] = []
    if testing:
        test.check_env(os.environ)
        table = test.default_env(yours, options.gpu, arguments)
        # Before any build, and where you are: a path run_test.py doesn't run fails fast
        chosen = test.resolve(options.paths, table)
    size = test.resources if testing else run.resources
    resources = size(options.gpu, options.cpu, options.memory)
    rates = modal.Workspace.from_context().billing.rates()
    # Before building: it exits if Modal's rate card lacks the GPU
    rate = run.hourly_rate(resources, rates, kind="" if testing else "_sandbox")
    root = common.repo_root()
    cwd = Path.cwd().resolve().relative_to(root)  # the command's, under /pytorch
    os.chdir(root)
    with build.locked(common.ramjet_dir()) as scratch:
        commit = sync.snapshot_tree()
        told = options, user_config, commit, scratch, [resources]
        ((image, usage, build_key),) = build.images(*told)
    if testing:
        meter = progress.Meter(resources.gpu, rate, build.cost(usage, rates))

        def tell(told: dict[str, Any]) -> None:
            """Keep the run's document beside its logs, with the command that repeats the
            run, and print it."""
            if logs := told.get("logs"):
                env = {**user_config, **yours}
                words = [f"{name}={shlex.quote(value)}" for name, value in env.items()]
                command = " ".join([*words, PROG, shlex.join(sys.argv[1:])])
                kept = json.dumps({"command": command, **told}, indent=2)
                with contextlib.suppress(OSError):  # it changes nothing about the run
                    Path(logs, "result.json").write_text(f"{kept}\n")
            print(json.dumps(told, indent=2), flush=True)

        return test.run_tests(
            test.Run(meter, tell),
            image,
            commit,
            resources,
            chosen,
            arguments,
            common.ramjet_dir("tests"),
            yours,
            options.list,
            build_key=build_key,
            max_containers=options.max_containers,
            no_periodic=options.no_periodic,
        )
    return run.command(image, commit, resources, rate, arguments, str(cwd))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(common.INTERRUPTED)
    except modal.exception.Error as error:  # ramjet logs its own errors and exits
        log.error("%s", error)
        sys.exit(1)
