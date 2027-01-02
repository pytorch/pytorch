import hashlib
import importlib.util
import platform
import re
import shutil
import subprocess
import sys
import sysconfig

# tomllib is built in on Python 3.11+, and spin depends on tomli for older versions.
import tomllib
from pathlib import Path
from tempfile import gettempdir, mktemp

import click
import spin


CWD = Path(__file__).absolute().parent.parent
sys.path.insert(0, str(CWD))  # this only affects the current process
from tools.clean import clean as _clean


def file_digest(file, algorithm: str):
    try:
        return hashlib.file_digest(file, algorithm)
    except AttributeError:
        pass  # Fallback to manual implementation below
    hash = hashlib.new(algorithm)
    while chunk := file.read(8192):
        hash.update(chunk)
    return hash


def _hash_file(file):
    with open(file, "rb") as f:
        hash = file_digest(f, "sha256")
    return hash.hexdigest()


def _hash_files(files):
    hashes = {file: _hash_file(file) for file in files}
    return hashes


def _read_hashes(hash_file: Path):
    if not hash_file.exists():
        return {}
    with hash_file.open("r") as f:
        lines = f.readlines()
    hashes = {}
    for line in lines:
        hash = line[:64]
        file = line[66:].strip()
        hashes[file] = hash
    return hashes


def _updated_hashes(hash_file, files_to_hash):
    old_hashes = _read_hashes(hash_file)
    new_hashes = _hash_files(files_to_hash)
    if new_hashes != old_hashes:
        return new_hashes
    return None


@click.command()
def regenerate_version():
    """Regenerate version.py."""
    cmd = [
        sys.executable,
        "-m",
        "tools.generate_torch_version",
        "--is-debug=false",
    ]
    spin.util.run(cmd)


TYPE_STUBS = [
    (
        "Pytorch type stubs",
        Path(".lintbin/.pytorch-type-stubs.sha256"),
        [
            "aten/src/ATen/native/native_functions.yaml",
            "aten/src/ATen/native/tags.yaml",
            "tools/autograd/deprecated.yaml",
        ],
        [
            sys.executable,
            "-m",
            "tools.pyi.gen_pyi",
            "--native-functions-path",
            "aten/src/ATen/native/native_functions.yaml",
            "--tags-path",
            "aten/src/ATen/native/tags.yaml",
            "--deprecated-functions-path",
            "tools/autograd/deprecated.yaml",
        ],
    ),
    (
        "Datapipes type stubs",
        None,
        [],
        [
            sys.executable,
            "torch/utils/data/datapipes/gen_pyi.py",
        ],
    ),
]


@click.command()
def regenerate_type_stubs():
    """Regenerate type stubs."""
    for name, hash_file, files_to_hash, cmd in TYPE_STUBS:
        if hash_file:
            if hashes := _updated_hashes(hash_file, files_to_hash):
                click.echo(
                    f"Changes detected in type stub files for {name}. Regenerating..."
                )
                spin.util.run(cmd)
                hash_file.parent.mkdir(parents=True, exist_ok=True)
                with hash_file.open("w") as f:
                    for file, hash in hashes.items():
                        f.write(f"{hash}  {file}\n")
                click.echo("Type stubs and hashes updated.")
            else:
                click.echo(f"No changes detected in type stub files for {name}.")
        else:
            click.echo(f"No hash file for {name}. Regenerating...")
            spin.util.run(cmd)
            click.echo("Type stubs regenerated.")


@click.command()
def regenerate_clangtidy_files():
    """Regenerate clang-tidy files."""
    cmd = [
        sys.executable,
        "-m",
        "tools.linter.clang_tidy.generate_build_files",
    ]
    spin.util.run(cmd)


#: These linters are expected to need less than 3s cpu time total
VERY_FAST_LINTERS = {
    "ATEN_CPU_GPU_AGNOSTIC",
    "C10_NODISCARD",
    "C10_UNUSED",
    "CALL_ONCE",
    "CMAKE_INSTALL_PREFIX_ROOT",
    "CMAKE_MINIMUM_REQUIRED",
    "CMAKE_PLATLIB_DESTINATION",
    "CODEOWNERS_GENERATED",
    "CODEOWNERS_TAXONOMY",
    "CONTEXT_DECORATOR",
    "COPYRIGHT",
    "CUBINCLUDE",
    "DEPLOY_DETECTION",
    "ERROR_PRONE_ISINSTANCE",
    "EXEC",
    "HEADER_ONLY_LINTER",
    "IMPORT_LINTER",
    "INCLUDE",
    "ISINSTANCE_FAKE_TENSOR",
    "LAMBDA_GUARD",
    "LINTRUNNER_VERSION",
    "MERGE_CONFLICTLESS_CSV",
    "META_NO_CREATE_UNBACKED",
    "NEWLINE",
    "NOQA",
    "NO_WORKFLOWS_ON_FORK",
    "ONCE_FLAG",
    "PYBIND11_INCLUDE",
    "PYBIND11_SPECIALIZATION",
    "PYPIDEP",
    "PYPROJECT",
    "RAWCUDA",
    "RAWCUDADEVICE",
    "RAWTHROW",
    "ROOT_LOGGING",
    "SYMPY_MINMAX",
    "TABS",
    "TESTOWNERS",
    "TYPEIGNORE",
    "TYPENOSKIP",
    "UNSPECIFIED_BACKEND",
    "WORKFLOWDUP",
    "WORKFLOWSYNC",
}


#: These linters are expected to take a few seconds, but less than 10s cpu time total
FAST_LINTERS = {
    "CLANGTIDY_EXECUTORCH_COMPATIBILITY",
    "CMAKE",
    "DOCSTRING_LINTER",
    "GHA",
    "NATIVEFUNCTIONS",
    "PYREFLY",
    "RAW_VT_CONSTRUCTION",
    "RUFF",
    "SET_LINTER",
    "SHELLCHECK",
    "SPACES",
}


#: These linters are expected to take more than 10s cpu time total;
#: some need more than 1 hour.
SLOW_LINTERS = {
    "ACTIONLINT",
    "CLANGFORMAT",
    "CLANGTIDY",
    "CODESPELL",
    "CPYTHON_DIFF_SYNC",
    "FLAKE8",
    "GB_REGISTRY",
    "GENERATED_SHIMS_VERSION",
    "LICENSE_FILES",
    "PYFMT",
    "STABLE_SHIM_USAGE",
    "STABLE_SHIM_VERSION",
    "TEST_DEVICE_BIAS",
    "TEST_HAS_MAIN",
    "SCOPED_LIBRARY",
    "TEST_LINTER",
}


ALL_LINTERS = VERY_FAST_LINTERS | FAST_LINTERS | SLOW_LINTERS


LINTRUNNER_CACHE_INFO = (
    Path(".lintbin/.lintrunner.sha256"),
    [
        "requirements.txt",
        "pyproject.toml",
        ".lintrunner.toml",
    ],
)


LINTRUNNER_BASE_CMD = [
    "uvx",
    "--python",
    # Lintrunner 0.12.7 has no native Windows ARM64 wheel.
    "3.11-windows-x86_64"
    if sys.platform == "win32" and platform.machine().lower() == "arm64"
    else "3.11",
    "lintrunner@0.12.7",
]


def _check_linter_python_versions(linters):
    invalid_linters = []

    for linter in linters:
        command = linter.get("command", [])
        if command[:2] != ["uv", "run"] or "--script" not in command:
            continue
        try:
            python_index = command.index("--python")
        except ValueError:
            python_index = -1
        if python_index == -1 or command[python_index + 1 : python_index + 2] != [
            "3.11"
        ]:
            invalid_linters.append(linter["code"])

    if invalid_linters:
        raise click.ClickException(
            "Linters using `uv run --script` must specify `--python 3.11`: "
            + ", ".join(invalid_linters)
        )


@click.command()
def setup_lint(*, take=None):
    """Set up lintrunner with current CI version."""
    cmd = LINTRUNNER_BASE_CMD + ["init"]
    if take:
        cmd.extend(["--take", ",".join(sorted(take))])
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _check_linters():
    cmd = LINTRUNNER_BASE_CMD + ["list"]
    ret = spin.util.run(cmd, output=False, stderr=subprocess.PIPE)
    linters = {l.strip() for l in ret.stdout.decode().strip().split("\n")[1:]}
    unknown_linters = linters - ALL_LINTERS
    missing_linters = ALL_LINTERS - linters
    if unknown_linters:
        raise click.ClickException(
            f"Unknown linters found; please add them to the correct category "
            f"in .spin/cmds.py: {', '.join(sorted(unknown_linters))}"
        )
    if missing_linters:
        raise click.ClickException(
            f"Missing linters found; please update the corresponding category "
            f"in .spin/cmds.py: {', '.join(sorted(missing_linters))}"
        )
    return unknown_linters, missing_linters


@spin.util.extend_command(
    setup_lint,
    doc=f"""
        If configuration has changed, update lintrunner.

        Compares the stored old hashes of configuration files with new ones and
        performs setup via setup-lint if the hashes have changed.
        Hashes are stored in {LINTRUNNER_CACHE_INFO[0]}; the following files are
        considered: {", ".join(LINTRUNNER_CACHE_INFO[1])}.
        """,
)
@click.pass_context
def lazy_setup_lint(ctx, parent_callback, take=None, skip=None, **kwargs):
    with Path(".lintrunner.toml").open("rb") as config_file:
        linters = tomllib.load(config_file)["linter"]
    _check_linter_python_versions(linters)
    native = {linter["code"] for linter in linters if "init_command" in linter}
    selected = native if take is None else native & take
    selected = selected - (skip or set())
    if not selected:
        click.echo("Selected linters do not require initialization.")
    elif selected != native:
        # A partial init must not populate the cache for a full setup.
        parent_callback(take=selected, **kwargs)
    elif hashes := _updated_hashes(*LINTRUNNER_CACHE_INFO):
        click.echo(
            "Changes detected in lint configuration files. Setting up linting tools..."
        )
        parent_callback(**kwargs)
        hash_file = LINTRUNNER_CACHE_INFO[0]
        hash_file.parent.mkdir(parents=True, exist_ok=True)
        with hash_file.open("w") as f:
            for file, hash in hashes.items():
                f.write(f"{hash}  {file}\n")
        click.echo("Linting tools set up and hashes updated.")
    else:
        click.echo("No changes detected in lint configuration files. Skipping setup.")
    click.echo("Regenerating version...")
    ctx.invoke(regenerate_version)
    click.echo("Regenerating type stubs...")
    ctx.invoke(regenerate_type_stubs)
    click.echo("Done.")
    _check_linters()


def _check_arg(check_arg, arg, args_iter):
    if arg.startswith(check_arg):
        found_arg, sep, value = arg.partition("=")
        if sep == "=":
            if found_arg == check_arg:
                return value.strip()
        else:
            if arg == check_arg:
                return next(args_iter).strip()
    return None


def _process_lintrunner_args(lintrunner_args):
    take = None
    skip = None
    args_iter = iter(arg.strip() for arg in lintrunner_args)
    remaining_args = []
    tee_file = None
    has_paths = False
    has_all_files = False
    for arg in args_iter:
        if _take := _check_arg("--take", arg, args_iter):
            take = set(_take.split(","))
        elif _skip := _check_arg("--skip", arg, args_iter):
            skip = set(_skip.split(","))
        elif _tee_file := _check_arg("--tee-json", arg, args_iter):
            tee_file = _tee_file.strip()
        elif arg == "--all-files":
            has_all_files = True
        else:
            if not arg.startswith("-"):
                has_paths = True
            remaining_args.append(arg)
    return remaining_args, take, skip, tee_file, has_paths, has_all_files


def _run_lintrunner(
    default_linters,
    take,
    skip,
    apply_patches=False,
    all_files=False,
    lintrunner_args=None,
    return_json_output=False,
):
    cmd = LINTRUNNER_BASE_CMD
    if return_json_output:
        tee_file = mktemp(prefix="spinlint_", suffix=".json")
        tee_cmd = ["--tee-json", tee_file]
    else:
        tee_file = None
        tee_cmd = []
    linters = default_linters.copy()
    if take is not None:
        linters &= take
    if skip is not None:
        linters -= skip
    if not linters:
        click.echo("No linters to run after applying --take/--skip filters.")
        click.echo("Skipping lintrunner execution.")
        lint_found = False
        if return_json_output:
            json_output = ""
        else:
            json_output = None
    else:
        full_cmd = (
            cmd
            + tee_cmd
            + [
                "--take",
                ",".join(linters),
            ]
            + (["--apply-patches"] if apply_patches else [])
            + (["--all-files"] if all_files else [])
            + (list(lintrunner_args) if lintrunner_args else [])
        )
        p = spin.util.run(full_cmd, sys_exit=False)
        lint_found = bool(p.returncode)
        if tee_file:
            tee_path = Path(tee_file)
            json_output = tee_path.read_text()
            tee_path.unlink()
        else:
            json_output = None
    return lint_found, json_output


@click.command()
@click.option("-a", "--apply-patches", is_flag=True)
@click.argument("lintrunner_args", metavar="", nargs=-1)
@click.pass_context
def lint(ctx, *, lintrunner_args, apply_patches, **kwargs):
    """Lint all files."""
    lintrunner_args, take, skip, tee_file, has_paths, has_all_files = (
        _process_lintrunner_args(lintrunner_args)
    )
    ctx.invoke(lazy_setup_lint, take=take, skip=skip)
    all_files = has_all_files or not has_paths
    all_files_linters = VERY_FAST_LINTERS | FAST_LINTERS
    changed_files_linters = SLOW_LINTERS
    write_json_output = bool(tee_file)
    lint_found_all, json_output_all = _run_lintrunner(
        all_files_linters,
        take=take,
        skip=skip,
        apply_patches=apply_patches,
        all_files=all_files,
        lintrunner_args=lintrunner_args,
        return_json_output=write_json_output,
    )
    # Slow linters default to changed files only so a bare `spin lint` stays
    # fast locally, but must honor an explicit --all-files (e.g. trunk CI) so
    # they continuously check the whole tree rather than just the merge-base diff.
    lint_found_changed, json_output_changed = _run_lintrunner(
        changed_files_linters,
        take=take,
        skip=skip,
        apply_patches=apply_patches,
        all_files=has_all_files,
        lintrunner_args=lintrunner_args,
        return_json_output=write_json_output,
    )
    lint_found = lint_found_all or lint_found_changed
    if write_json_output:
        Path(tee_file).write_text(json_output_all + json_output_changed)
    if lint_found:
        click.secho("Lint failed!", fg="red")
        raise SystemExit(1)


@click.command()
@click.argument("lintrunner_args", metavar="", nargs=-1)
@click.pass_context
def fixlint(ctx, *, lintrunner_args, **kwargs):
    """Autofix all files."""
    ctx.invoke(lint, lintrunner_args=lintrunner_args, apply_patches=True)


@click.command()
@click.option("-a", "--apply-patches", is_flag=True)
@click.argument("lintrunner_args", metavar="", nargs=-1)
@click.pass_context
def quicklint(ctx, *, lintrunner_args, apply_patches, **kwargs):
    """Lint changed files."""
    _, take, skip, *_ = _process_lintrunner_args(lintrunner_args)
    ctx.invoke(lazy_setup_lint, take=take, skip=skip)
    cmd = LINTRUNNER_BASE_CMD + list(lintrunner_args)
    if apply_patches:
        cmd += ["--apply-patches"]
    spin.util.run(cmd)


@click.command()
@click.argument("lintrunner_args", metavar="", nargs=-1)
@click.pass_context
def quickfix(ctx, *, lintrunner_args, **kwargs):
    """Autofix changed files."""
    ctx.invoke(quicklint, lintrunner_args=lintrunner_args, apply_patches=True)


@click.command()
def clean():
    """Clean, that is remove all files in .gitignore except in the NOT-CLEAN-FILES section."""
    _clean()


@click.command()
def regenerate_github_workflows():
    """Regenerate GitHub workflows from templates."""
    cmd = [sys.executable, "scripts/generate_ci_workflows.py"]
    spin.util.run(cmd, cwd="./.github")


#: Canary imports for the docs build environment. If any of these are missing
#: in the active env, the `make` invocation in spin docs would fail deep inside
#: a Sphinx extension or a figure-generation script with an unhelpful traceback.
#: Listing them up-front lets us surface a single actionable hint instead.
_DOCS_DEP_CANARIES = ("sphinx", "matplotlib")


@click.command(context_settings={"ignore_unknown_options": True})
@click.argument("make_args", nargs=-1, type=click.UNPROCESSED)
def docs(make_args):
    """Build documentation.

    Wraps `make` in `docs/`. With no arguments runs `make html`. Pass any
    Make target or argument through, e.g.

    \b
        spin docs                     # html (default)
        spin docs doctest             # run doctests
        spin docs coverage            # API coverage report
        spin docs html-stable         # release-style build
        spin docs serve               # local http server on build/html
        spin docs html O="-D katex_prerender=0"  # no Node.js needed

    Requires the docs build dependencies (`docs/requirements.txt`) to be
    installed in the active environment. The default build also prerenders
    math with KaTeX, which needs Node.js (`node`) on PATH; pass
    `O="-D katex_prerender=0"` to render math in the browser instead. (Use
    `O=` rather than `SPHINXOPTS=` so the Makefile's default options are kept.)
    """
    missing = [
        name for name in _DOCS_DEP_CANARIES if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise click.ClickException(
            f"Docs build dependencies missing: {', '.join(missing)}.\n"
            f"Install them with:\n\n"
            f"    pip install -r docs/requirements.txt"
        )

    # docs/source/conf.py sets katex_prerender=True, so sphinxcontrib-katex
    # spawns a Node.js server to prerender math. Missing node otherwise fails
    # deep in the Sphinx run with a bare "No such file or directory: 'node'".
    # Only a warning: node is unnecessary when the user disables prerender.
    prerender_disabled = any("katex_prerender=0" in arg for arg in make_args)
    if not prerender_disabled and shutil.which("node") is None:
        click.echo(
            "Warning: `node` not found on PATH. The docs build prerenders math "
            "with KaTeX (katex_prerender=True), which needs Node.js. Either "
            "install nodejs, or skip prerender with:\n\n"
            '    spin docs html O="-D katex_prerender=0"\n',
            err=True,
        )
    cmd = ["make", *(make_args or ("html",))]
    spin.util.run(cmd, cwd="docs")


def _pip_install_cmd(editable):
    """Build the pip install command, preferring uv when available."""
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install"]
    else:
        cmd = [sys.executable, "-m", "pip", "install"]
    if editable:
        cmd += ["-e"]
    return cmd + [".", "-v", "--no-build-isolation"]


def _native_aot_stage2():
    # Post-install: the kernel builders import the installed torch, and
    # scikit-build-core has no post-build hook inside the PEP 517 backend. Skips when
    # AOT does not apply, but a machine with an exportable GPU needs the DSL wheels
    # installed, or TORCH_NATIVE_AOT=0.
    spin.util.run([sys.executable, "tools/native_aot/build_stage2.py"])


@click.command()
def develop():
    """Build PyTorch (editable install).

    Runs an editable pip install using uv when available, falling back to
    regular pip.  Build configuration comes from the environment, e.g.
    `BUILD_CONFIG spin develop`.  The build stages are documented at the top of
    CMakeLists.txt and the supported env vars in the "Build environment variable
    reference" section of CONTRIBUTING.md.
    """
    spin.util.run(_pip_install_cmd(editable=True))
    _native_aot_stage2()


# Alias so `spin editable` also works.
editable = click.command(name="editable")(develop.callback)
editable.help = develop.help


@click.command()
def install():
    """Install PyTorch (non-editable).

    Runs a regular pip install using uv when available, falling back to
    regular pip.  Build configuration comes from the environment, e.g.
    `BUILD_CONFIG spin install`.  The build stages are documented at the top of
    CMakeLists.txt and the supported env vars in the "Build environment variable
    reference" section of CONTRIBUTING.md.
    """
    spin.util.run(_pip_install_cmd(editable=False))
    _native_aot_stage2()


@click.command(context_settings={"ignore_unknown_options": True})
@click.option(
    "--ci",
    is_flag=True,
    help="Run through test/run_test.py, the orchestrator CI uses, instead of pytest.",
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
@click.pass_context
def test(ctx, ci, args):
    """Run tests.

    `spin test ARGS` is `pytest ARGS`, so test files, `-k` expressions and
    any pytest option pass through unchanged. `spin test --ci ARGS` is
    `python test/run_test.py ARGS` instead: the orchestrator CI uses, with
    suite selection by name, sharding, the distributed and cpp_extension
    handlers, retries and the CI pytest plugins. Examples:

    \b
        spin test test/test_nn.py                  # one file
        spin test test/test_nn.py -k Linear -x     # pytest -k, stop at first failure
        spin test test/test_nn.py --lf             # rerun the last failures
        spin test --ci -i test_nn test_torch       # suites by name, as CI runs them
        spin test --ci --core                      # the core suites only
        spin test --ci                             # the runner's help, which lists the suites

    Without arguments this prints this help; the full suite takes hours.
    Needs an importable torch (`spin develop` or `spin install`). The runner
    checks for its pytest plugins itself and names the requirements file that
    provides them.
    """
    if not args and not ci:
        click.echo(ctx.get_help())
        return
    if ci:
        cmd = [sys.executable, "test/run_test.py", *(args or ("--help",))]
    else:
        # The pytest entry point, not `python -m pytest`: `-m` puts the cwd
        # first on sys.path, so from the repository root the source tree would
        # shadow a non-editable install of torch.
        pytest_exe = shutil.which("pytest", path=sysconfig.get_path("scripts"))
        if pytest_exe is None:
            raise click.ClickException(
                "pytest is not installed in this environment; install the dev "
                "dependencies with `pip install --group dev`."
            )
        cmd = [pytest_exe, *args]
    p = spin.util.run(cmd, sys_exit=False)
    if p.returncode == 0:
        return
    # Both runners import torch while collecting, so a missing build surfaces
    # as a bare traceback; run_test.py even needs it for --help. Probe from
    # outside the checkout so the source tree cannot shadow an installed torch.
    probe = subprocess.run(
        [sys.executable, "-c", "import torch"],
        cwd=gettempdir(),
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        last = probe.stderr.strip().splitlines()[-1:]
        raise click.ClickException(
            "torch is not importable in this environment; build it first with "
            "`spin develop` or `spin install`." + "".join(f"\n{line}" for line in last)
        )
    raise SystemExit(p.returncode)


PYREFLY_LINTER_SCRIPT = CWD / "tools" / "linter" / "adapters" / "pyrefly_linter.py"
PYREFLY_CONFIG = CWD / "pyrefly.toml"


def _pyrefly_version() -> str:
    """Read the pyrefly version pinned in the linter adapter so spin stays in sync."""
    text = PYREFLY_LINTER_SCRIPT.read_text()
    match = re.search(r'"pyrefly==([^"]+)"', text)
    if not match:
        raise RuntimeError(
            f"Could not find pinned pyrefly version in {PYREFLY_LINTER_SCRIPT}"
        )
    return match.group(1)


def _pyrefly_base_cmd() -> list[str]:
    return ["uvx", "--python", "3.12", f"pyrefly@{_pyrefly_version()}"]


def _pyrefly_init():
    cmd = _pyrefly_base_cmd() + ["init"]
    spin.util.run(cmd)


@click.group()
def pyrefly():
    """Commands for managing PyRefly stubs and checks."""
    click.echo("Starting Pyrefly...")


@pyrefly.command()
@click.argument("files", metavar="", nargs=-1)
def infer(files):
    """Infer type annotations using `pyrefly infer`.

    Note: pyrefly's `infer` is still under development and has a known bug
    around imports. Review generated annotations before committing.
    """
    click.echo(
        "Warning: `pyrefly infer` is experimental and has a known bug with "
        "imports. Review the generated annotations carefully."
    )
    cmd = _pyrefly_base_cmd() + ["infer", "--config", str(PYREFLY_CONFIG)] + list(files)
    spin.util.run(cmd)
