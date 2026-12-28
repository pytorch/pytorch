"""Build this worktree on Modal to run commands, tests, or a scheduling benchmark."""

import argparse
import contextlib
import itertools
import json
import os
import re
import shlex
import signal
import sys
from datetime import date
from pathlib import Path
from typing import Any

from tools.ptcloud.logger import colored, LEVEL_NAMES, log, setup_logger


OLDEST_MODAL = (1, 7, 1)


def _check_modal() -> None:
    """Exit unless Modal's SDK, which the imports below need, is there and new enough."""
    try:
        import modal

        if tuple(map(int, re.findall(r"\d+", modal.__version__))) >= OLDEST_MODAL:
            return
        found = f"found {modal.__version__}"
    except ImportError as error:
        found = str(error)
    needs = f"modal>={'.'.join(map(str, OLDEST_MODAL))}"
    told = needs, found, needs
    setup_logger()
    log.error("ptcloud requires %s (%s); install with: pip install '%s'", *told)
    sys.exit(1)


_check_modal()

import modal

from tools.ptcloud import build, common, progress, run, stats, stress, sync, test


PROG = "python -m tools.ptcloud"
RUN_USAGE = f"{PROG} [OPTIONS] run (COMMAND [ARGS...] | --list-warm)"
TEST_USAGE = (
    f"{PROG} [OPTIONS] test [--list] [--max-containers N] [--no-periodic]"
    " [-e NAME=VALUE]... PATH... [-- PYTEST_ARGS...]"
)
STRESS_USAGE = f"{PROG} [OPTIONS] stress [--round N]"
STATS_USAGE = (
    f"{PROG} [OPTIONS] stats [--start-date YYYY-MM-DD] [--end-date YYYY-MM-DD]"
)


_BANNER_TOP = r"""
           __           ___                       __
           \ \__        \_ \                      \ \
     _____  \ ,_\   ___   \ \     ___   __  __    _\ \
     \ '__`\ \ \   /'___\  \ \   / __`\ \ \ \ \  /'_` \
      \ \ \ \ \ \_ \ \     _\ \_ \ \ \ \ \ \_\ \ \ \ \ \
       \ ,__/  \__\ \____\ \____\ \____/  \____/  \___,_\
        \ \
         \_\

""".splitlines()[1:]
_BANNER_DEPTH = r"""

          /            /                         /
          \            \//                       \
    /           /        \             /   /
    \    L        /   __/ \     /   L           /   L
     \       \            /             \       \
      \    /  \/__/\/____/\/____/\/___/  \/___/  \/__,_ /
       \
        \/_/
""".splitlines()[1:]


def _banner(*, color: bool) -> str:
    # Modal green (#7FEE64) top face, darker green (#2A7636) 3D depth
    top_c, depth_c = "\033[38;2;127;238;100m", "\033[38;2;42;118;54m"
    lines = []
    for top, depth in itertools.zip_longest(_BANNER_TOP, _BANNER_DEPTH, fillvalue=""):
        parts: list[str] = []
        active = ""
        for t, d in itertools.zip_longest(top, depth, fillvalue=" "):
            ch = t if t != " " else d
            if color and ch != " ":
                want = top_c if t != " " else depth_c
                if want != active:
                    parts.append(want)
                    active = want
            parts.append(ch)
        lines.append("".join(parts) + ("\033[0m" if active else ""))
    return "\n".join(lines)


class _Parser(argparse.ArgumentParser):
    def format_help(self, *, color: bool = False) -> str:
        return f"{_banner(color=color)}\n\n{super().format_help()}"

    def print_help(self, file: Any = None) -> None:
        stream = sys.stdout if file is None else file
        self._print_message(self.format_help(color=colored(stream)), stream)


def _gpu(spec: str) -> str:
    name, colon, count = spec.upper().partition(":")
    known = run.GPUS.get(name)
    if known and (not colon or count in map(str, range(1, known.max_count + 1))):
        return name if not colon or count == "1" else f"{name}:{count}"
    names = ", ".join(run.GPUS)
    most = f", up to {known.max_count} for {name}" if known else ""
    raise argparse.ArgumentTypeError(
        f"invalid GPU {spec!r}: expected one of {names} (with optional :N count{most})"
    )


def _env_pair(spec: str) -> tuple[str, str]:
    name, eq, value = spec.partition("=")
    if not eq or not name.isascii() or not name.isidentifier():
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    return name, value


def _iso_date(spec: str) -> date:
    try:
        return date.fromisoformat(spec)
    except ValueError:
        raise argparse.ArgumentTypeError("expected YYYY-MM-DD") from None


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """ptcloud's options, and what goes on as given: run's command, or the pytest
    arguments after test's --. Without a subcommand, prints the help and exits."""
    split = argv.index("--") if "--" in argv else len(argv)
    usage = (
        f"{RUN_USAGE}\n       {TEST_USAGE}\n       {STRESS_USAGE}\n       {STATS_USAGE}"
    )
    parser = _Parser(prog=PROG, usage=usage)
    # Named and given as modal shell takes them
    runner_group = parser.add_argument_group(
        "runner (the sandbox run's COMMAND runs in, or each of test's containers)"
    )
    runner_group.add_argument(
        "--gpu",
        type=_gpu,
        metavar="GPU[:N]",
        help=f"one of {', '.join(run.GPUS)}, with :N for N of them (default: none)",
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
        help="the CUDA version to build with, of those CI has an image for, e.g. 13.2 "
        "(default: that of PyTorch's default wheel)",
    )
    build_group.add_argument(
        "--build-force",
        action="store_true",
        help="build cold, on CI's image, even if nothing the build reads has changed",
    )
    build_group.add_argument(
        "--build-env",
        action="append",
        default=[],
        type=_env_pair,
        metavar="NAME=VALUE",
        help="environment variable for the builder (repeatable), e.g. "
        "USE_CUDA=0 or DEBUG=1",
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
        "the directory you run ptcloud from. ptcloud's options go before run; what "
        "follows it is the command, as given: pytest test/test_nn.py -k linear, or "
        "bash -c '...' for pipes and &&. The command gets no terminal and no input, "
        "and ptcloud exits with its exit code. The sandbox stays warm for your next "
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
        "doesn't run in the container, or 5 if no test matches. PYTEST_ARGS go to the "
        "collection and to every test file, so -- -k linear runs fewer tests. On GPU "
        "runs, ptcloud defaults PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda for files and "
        "directories, and PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC for "
        "directories, to match CUDA CI (pass -e NAME= to override; explicit :: "
        "node ids get neither default). When a file also runs whole and its listing "
        "holds a test that a node id names, that test runs once, under the file's "
        "defaults. Pass environment variables to the containers with -e NAME=VALUE, "
        "e.g. -e PYTORCH_TEST_WITH_SLOW=1; your shell's environment is not forwarded.",
    )
    test_parser.add_argument(
        "-e",
        "--env",
        action="append",
        default=[],
        type=_env_pair,
        metavar="NAME=VALUE",
        help="environment variable for the test containers (repeatable), e.g. "
        "PYTORCH_TEST_WITH_SLOW=1",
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
        "Use --cpu or --memory without --gpu for CPU only. The summary reports "
        "wall time and estimated cost per run, plus the total including builds.",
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
    stats_parser = commands.add_parser(
        "stats",
        usage=STATS_USAGE,
        help="report Modal spend by user across build, run, test, and other apps",
        description="Report workspace Modal spend by user email in USD as JSON, broken "
        "down by ptcloud build, run, test, and other Modal apps.",
    )
    stats_parser.add_argument(
        "--start-date",
        type=_iso_date,
        metavar="YYYY-MM-DD",
        help="inclusive UTC start date (default: start of the current year)",
    )
    stats_parser.add_argument(
        "--end-date",
        type=_iso_date,
        metavar="YYYY-MM-DD",
        help="inclusive UTC end date (default: today)",
    )
    options, unknown = parser.parse_known_args(argv[:split])
    rest = argv[split + 1 :]
    if unknown:
        # ptcloud's own options, which argparse knows only before the subcommand
        names = dict.fromkeys(arg.partition("=")[0] for arg in unknown)
        own = ", ".join(name for name in names if name in parser._option_string_actions)
        hint = f" (hint: put {own} before '{options.subcommand}')" if own else ""
        parser.error(f"unrecognized arguments: {' '.join(unknown)}{hint}")
    if options.subcommand is None:
        parser.print_help(sys.stderr)
        sys.exit(2)
    options.build_env = dict(options.build_env)
    if options.subcommand == "run":
        # A -- right after run ends ptcloud's options; a later one is the command's
        command = vars(options).pop("command")
        rest = command + argv[split:] if command else rest
        if options.list_warm and rest:
            run_parser.error("--list-warm takes no command")
        if not (options.list_warm or rest):
            run_parser.error("the command to run goes after run")
    elif options.subcommand == "test":
        options.env = dict(options.env)
        if options.max_containers is not None and options.max_containers < 0:
            test_parser.error("--max-containers must be 0 (unbounded) or more")
    elif options.subcommand == "stress":
        if options.rounds < 1:
            stress_parser.error("--round must be at least 1")
        if options.gpu not in (None, "L4", "A10"):
            stress_parser.error("stress supports only --gpu L4 or --gpu A10")
        if options.build_env:
            stress_parser.error("stress takes no --build-env")
        if split < len(argv):
            stress_parser.error("stress takes no pytest arguments")
    elif options.subcommand == "stats":
        if (
            options.start_date is not None
            and options.end_date is not None
            and options.start_date > options.end_date
        ):
            stats_parser.error("--start-date must not be after --end-date")
        if split < len(argv):
            stats_parser.error("stats takes no extra arguments")
    return options, rest


def main() -> int:
    setup_logger()  # first: reading the options can fail
    options, arguments = parse_args(sys.argv[1:])
    log.setLevel(LEVEL_NAMES[options.log_level])
    if options.subcommand == "stress":
        return stress.benchmark(options)
    if options.subcommand == "stats":
        print(
            json.dumps(stats.report(options.start_date, options.end_date), indent=2),
            flush=True,
        )
        return 0
    if options.subcommand == "run" and options.list_warm:
        print(json.dumps(run.list_warm(), indent=2), flush=True)
        return 0
    testing = options.subcommand == "test"
    yours = options.env if testing else {}
    chosen: list[test.Selection] = []
    if testing:
        test.check_env(yours, arguments)
        ignored = sorted(
            name
            for name in os.environ
            if name.startswith("PYTORCH_TEST") and name not in yours
        )
        if ignored:
            log.warning(
                "ignoring %s from your shell; pass with -e NAME=VALUE",
                ", ".join(ignored),
            )
        table = test.default_env(yours, options.gpu, arguments)
        # Before any build, and where you are: a path run_test.py doesn't run fails fast
        chosen = test.resolve(options.paths, table)
    size = test.resources if testing else run.resources
    resources = size(options.gpu, options.cpu, options.memory)
    ws = modal.Workspace.from_context()
    rates = ws.billing.rates()  # ws has no name until this asks Modal
    # Before building: it exits if Modal's rate card lacks the GPU
    rate = run.hourly_rate(resources, rates, kind="" if testing else "_sandbox")
    root = common.repo_root()
    cwd = Path.cwd().resolve().relative_to(root)  # the command's, under /pytorch
    os.chdir(root)
    with build.locked(common.ptcloud_dir()) as scratch:
        commit = sync.snapshot_tree(scratch)
        told = options, ws.name, commit, scratch, [resources]
        ((image, usage, build_key),) = build.images(*told)
    if testing:
        meter = progress.Meter(resources.gpu, rate, build.cost(usage, rates))

        def tell(told: dict[str, Any]) -> None:
            """Keep the run's document beside its logs, with the command that repeats the
            run, and print it."""
            if logs := told.get("logs"):
                command = f"{PROG} {shlex.join(sys.argv[1:])}"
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
            common.ptcloud_dir("tests"),
            yours,
            options.list,
            build_key=build_key,
            max_containers=options.max_containers,
            no_periodic=options.no_periodic,
        )
    return run.command(image, commit, resources, rate, arguments, str(cwd))


if __name__ == "__main__":
    try:
        with common.killable():
            sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(common.INTERRUPTED)
    except BrokenPipeError:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        sys.exit(128 + signal.SIGPIPE)
    except modal.exception.Error as error:  # ptcloud logs its own errors and exits
        log.error("%s", error)
        build.hint(error)
        sys.exit(1)
