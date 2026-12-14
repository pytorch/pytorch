"""Build this worktree on Modal to run commands, tests, or a scheduling benchmark.

    python -m tools.ramjet [OPTIONS] run COMMAND [ARGS...]
    python -m tools.ramjet [OPTIONS] test [--list] PATH... [-- PYTEST_ARGS...]
    python -m tools.ramjet [OPTIONS] stress [--round N]

As in modal shell, --gpu, --cpu and --memory size the runner. The run and test
commands use CPU by default. A 64-core builder keeps an incremental build of
your worktree, and the runner stays warm between runs.
"""

import argparse
import fcntl
import os
import sys
import time
from pathlib import Path

import modal

from tools.ramjet import build, common, lineage, run, stress, sync, test
from tools.ramjet.logger import detail_level, LEVEL_NAMES, log, setup_logger


PROG = "python -m tools.ramjet"
RUN_USAGE = f"{PROG} [OPTIONS] run COMMAND [ARGS...]"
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
    build_group.add_argument(
        "--build-cuda",
        choices=build.ci_images(),
        default=build.stable_cuda(),
        help="the CUDA version to build with (default: %(default)s)",
    )
    build_group.add_argument(
        "--build-force",
        action="store_true",
        help="build now, even if nothing the build reads has changed",
    )
    parser.add_argument(
        "--python-version",
        choices=build.python_versions(),
        help="the Python version of the builder and the runner (default: CI's image's)",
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
        "that fails, and the exit code is 1 if any does. PYTEST_ARGS go to the "
        "collection and to every test file, so -- -k linear runs fewer tests. On GPU "
        "runs, ramjet defaults PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda for files and "
        "directories, and PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC for "
        "directories, to match CUDA CI (set either to '' to override; explicit :: "
        "node ids get neither default). Your PYTORCH_* and TORCH* variables go to "
        "the containers: with PYTORCH_TEST_WITH_SLOW=1 the slow tests run too.",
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
        if not rest:
            run_parser.error("the command to run goes after run")
    elif options.subcommand == "stress":
        if options.rounds < 1:
            stress_parser.error("--round must be at least 1")
        if options.gpu not in (None, "L4", "A10"):
            stress_parser.error("stress supports only --gpu L4 or --gpu A10")
        if split < len(argv):
            stress_parser.error("stress takes no pytest arguments")
    return options, rest


def image_for(
    commit: str,
    ramjet_dir: Path,
    cuda: str,
    python: str | None,
    config: dict[str, str],
    force: bool = False,
) -> tuple[lineage.Build, build.Usage, str]:
    """The build image to run the commit on, the builder's resource usage (zero
    for a reused build), and its toolchain ID. Python None is CI's image's own.
    With force, the commit itself is built now, whatever changed, and only for this
    worktree: no upstream base is built or shared in its place."""
    ci_image = build.ci_images()[cuda]
    python = python or ci_image.python
    toolchain = build.toolchain_id(ci_image, python)
    key = lineage.key(toolchain, config)
    state, inputs = ramjet_dir / "lineage.json", ramjet_dir / f"{key}.inputs"
    builds = lineage.load(state)
    now = time.time()
    last = lineage.usable(builds.get(key), now) if inputs.exists() else None
    head = common.git("rev-parse", f"{commit}^")  # the snapshot's parent
    log.debug("snapshot %.7s on HEAD %.7s", commit, head)

    adopted_inputs: frozenset[str] | None = None
    shared_base: lineage.Build | None = None
    shared_ok = True
    if last is None:
        lookup = build.load_shared(key, now)
        shared_ok = lookup.ok
        if lookup.entry is not None:
            shared_build, shared_inputs_text = lookup.entry
            if sync.has_commit(shared_build.commit):
                last = shared_build
                adopted_inputs = frozenset(shared_inputs_text.splitlines())
                log.debug(
                    "using workspace base build %s (%.7s)",
                    shared_build.image_id,
                    shared_build.commit,
                )
            else:
                shared_base = shared_build
                log.debug("starting from workspace base %s", shared_build.image_id)

    changes: dict[str, str] | None = None
    ensure_commit: str | None = None
    share_upstream = False
    target = commit

    if last is None:
        since = sync.merge_base(commit)
        if shared_base is not None:
            start = modal.Image.from_id(shared_base.image_id)
            cold = False
            ensure_commit = since
            log.info("building pytorch: starting from workspace base")
        else:
            why = "no build image for this build config"
            if key in builds and inputs.exists():
                why = "last build image expired"
            log.warning("building cold pytorch: %s", why)
            # CI publishes its images for main's .ci/docker, not for your edits to it
            start = build.toolchain(since, ci_image, python)
            cold = True
            edits = sync.diff(since, commit)
            if shared_ok and not force and not lineage.might_affect_build(edits):
                # Build clean upstream merge_base so the whole workspace can share it
                target = since
                share_upstream = True
    else:
        if adopted_inputs is None:
            # In use: cleaners of /tmp delete files by when they were last written
            state.touch()
            inputs.touch()
            build_inputs = frozenset(inputs.read_text().splitlines())
        else:
            build_inputs = adopted_inputs
        changes = sync.diff(last.commit, commit)
        used, due = lineage.read_by_build(changes, build_inputs), lineage.due(last, now)
        n = len(changes)
        if used:
            more = f" and {len(used) - 1} more" if len(used) > 1 else ""
            reason = f"build affected by {used[0]}{more}"
        elif due:
            days = int((now - last.taken) // (24 * 3600))
            reason = f"renewing {days}-day-old image before it expires"
        elif force:
            reason = "forced by --build-force"
        elif n:
            reason = f"build not affected by {common.count(n, 'changed file')}"
        else:
            reason = "no changes since last build"
        building = bool(used) or due or force
        if not building:
            log.log(detail_level.get(), "not building pytorch: %s", reason)
            return last, build.Usage(), toolchain
        log.info("building pytorch: %s", reason)
        start, since, cold = modal.Image.from_id(last.image_id), last.commit, False
        if adopted_inputs is not None and not force:
            # Advance the shared base forward when main moved ahead and local edits
            # don't touch the build (never overwrite it with an older commit)
            base = sync.merge_base(commit)
            if (
                sync.is_ancestor(last.commit, base)
                and (base != last.commit or due)
                and not lineage.might_affect_build(sync.diff(base, commit))
            ):
                target = base
                changes = sync.diff(last.commit, base)
                share_upstream = True

    bundle = None if target == since else sync.bundle(target, since, ramjet_dir)
    image_id, usage = build.build(
        start,
        bundle,
        config,
        inputs,
        clone=cold,
        target=target,
        ensure_commit=ensure_commit,
        changes=changes,
        prune=share_upstream,
    )
    built = lineage.Build(image_id, target, time.time())
    builds[key] = built
    lineage.save(state, builds)
    log.debug("saved build image %s", image_id)
    if share_upstream:
        build.save_shared(key, built, inputs)
        # Verify our conservative check didn't miss any file read by ninja
        if target != commit:
            extra = sync.diff(target, commit)
            built_inputs = frozenset(inputs.read_text().splitlines())
            if lineage.read_by_build(extra, built_inputs):
                follow_bundle = sync.bundle(commit, target, ramjet_dir)
                image_id, more = build.build(
                    modal.Image.from_id(built.image_id),
                    follow_bundle,
                    config,
                    inputs,
                    clone=False,
                    target=commit,
                    changes=extra,
                )
                built = lineage.Build(image_id, commit, time.time())
                builds[key] = built
                lineage.save(state, builds)
                usage = usage + more
    return built, usage, toolchain


def _build_configs(
    cuda: str, gpu: str | None, user: dict[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    defaults = build.default_config(cuda, gpu, user)
    config = {**defaults, **user}
    # The timing profile already identifies the GPU. Ignore its implicit arch
    # so a related GPU can supply estimates, keeping explicit overrides.
    if gpu is not None:
        defaults.pop("TORCH_CUDA_ARCH_LIST", None)
    return config, {**defaults, **user}


def main() -> int:
    setup_logger()  # first: reading the options can fail
    options, arguments = parse_args(sys.argv[1:])
    log.setLevel(LEVEL_NAMES[options.log_level])
    cuda, python = options.build_cuda, options.python_version
    stressing = options.subcommand == "stress"
    user_config = {} if stressing else lineage.build_config(os.environ)

    def prepare(
        commit: str, ramjet_dir: Path, resources: run.Resources
    ) -> tuple[lineage.Build, build.Usage, str]:
        gpu = resources.gpu
        config, timing_config = _build_configs(cuda, gpu, user_config)
        if gpu is not None:
            if "TORCH_CUDA_ARCH_LIST" not in user_config:
                run.check_archs(gpu, build.official_archs(cuda))
            if config.get("USE_CUDA") != "0" and "TORCH_CUDA_ARCH_LIST" in config:
                run.check_archs(gpu, config["TORCH_CUDA_ARCH_LIST"])
        image, usage, toolchain = image_for(
            commit, ramjet_dir, cuda, python, config, options.build_force
        )
        return image, usage, lineage.key(toolchain, timing_config)

    if stressing:
        return stress.benchmark(options, prepare)
    testing = options.subcommand == "test"
    # Before any build, and where you are: a path run_test.py doesn't run fails fast
    names = test.names(options.paths) if testing else {}
    dir_files = test.directory_files(options.paths) if testing else set()
    size = test.resources if testing else run.resources
    resources = size(options.gpu, options.cpu, options.memory)
    # Fail before building if Modal's rate card lacks the requested GPU.
    rates = modal.Workspace.from_context().billing.rates()
    idle = run.idle_timeout(resources, rates)
    root = common.repo_root()
    cwd = Path.cwd().resolve().relative_to(root)  # the command's, under /pytorch
    os.chdir(root)
    ramjet_dir = common.ramjet_dir()
    with build.locked(ramjet_dir):
        commit = sync.snapshot_tree()
        image, usage, build_key = prepare(commit, ramjet_dir, resources)
    if testing:
        rate = run.hourly_rate(resources, rates, kind="")
        work = (image, commit, resources, names, arguments, ramjet_dir)
        built = build.cost(usage, rates)
        return test.run_tests(
            *work,
            os.environ,
            options.list,
            rate,
            built,
            build_key=build_key,
            max_containers=options.max_containers,
            no_periodic=options.no_periodic,
            dir_files=dir_files,
        )
    # The warm runner of this size
    gpu, cpu, memory = resources
    saved = ramjet_dir / f"runner-{gpu or 'no-gpu'}-{cpu}-{memory}.json"
    with open(saved.with_suffix(".lock"), "w") as busy:
        try:
            fcntl.flock(busy, fcntl.LOCK_EX | fcntl.LOCK_NB)
            keep = True
        except BlockingIOError:
            keep = False
        if keep:
            runner, synced, reused = run.warm(image, resources, idle, saved)
        else:
            if note := run.noted(saved):
                log.warning("warm sandbox %s is busy", note["sandbox"])
            else:
                log.warning("warm sandbox is busy")
            runner, synced = run.start(image, resources, idle), image.commit
            reused = False
        run.show(runner.object_id, reused, resources, run.hourly_rate(resources, rates))
        try:
            run.sync_files(runner, synced, commit, ramjet_dir)
            if keep:
                run.remember(saved, runner, image, commit)
            code = run.execute(runner, arguments, str(cwd))
        finally:
            if not keep:
                runner.terminate()
    log.debug("%s exited %d", arguments[0], code)
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(common.INTERRUPTED)
    except modal.exception.Error as error:  # ramjet logs its own errors and exits
        log.error("%s", error)
        sys.exit(1)
