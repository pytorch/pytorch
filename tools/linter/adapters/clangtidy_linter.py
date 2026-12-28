from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path
from sysconfig import get_paths as gp
from typing import NamedTuple


# PyTorch directory root
def scm_root() -> str:
    path = os.path.abspath(os.getcwd())
    while True:
        if os.path.exists(os.path.join(path, ".git")):
            return path
        if os.path.isdir(os.path.join(path, ".hg")):
            return path
        n = len(path)
        path = os.path.dirname(path)
        if len(path) == n:
            raise RuntimeError("Unable to find SCM root")


PYTORCH_ROOT = scm_root()

# clang-tidy is single threaded, so spare workers run these groups of checks
# separately. Checks that match no group run in every shard and are deduplicated.
CHECK_SHARDS: list[list[str]] = [
    ["clang-analyzer-*"],
    ["bugprone-*"],
    ["cppcoreguidelines-*", "hicpp-*", "misc-*"],
    ["modernize-*", "performance-*", "readability-*"],
]


def _default_num_workers() -> int | None:
    # clang-tidy is memory hungry, so respect MAX_JOBS to cap parallelism.
    max_jobs = os.environ.get("MAX_JOBS")
    if max_jobs and max_jobs.isdigit() and int(max_jobs) > 0:
        return int(max_jobs)
    return os.cpu_count()


# Returns '/usr/local/include/python<version number>'
def get_python_include_dir() -> str:
    return gp()["include"]


class LintSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    ADVICE = "advice"
    DISABLED = "disabled"


class LintMessage(NamedTuple):
    path: str | None
    line: int | None
    char: int | None
    code: str
    severity: LintSeverity
    name: str
    original: str | None
    replacement: str | None
    description: str | None


# c10/core/DispatchKey.cpp:281:26: error: 'k' used after it was moved [bugprone-use-after-move]
RESULTS_RE: re.Pattern[str] = re.compile(
    r"""(?mx)
    ^
    (?P<file>.*?):
    (?P<line>\d+):
    (?:(?P<column>-?\d+):)?
    \s(?P<severity>\S+?):?
    \s(?P<message>.*)
    \s(?P<code>\[.*\])
    $
    """
)


def run_command(
    args: list[str],
) -> subprocess.CompletedProcess[bytes]:
    logging.debug("$ %s", " ".join(args))
    start_time = time.monotonic()
    try:
        return subprocess.run(
            args,
            capture_output=True,
            check=False,
        )
    finally:
        end_time = time.monotonic()
        logging.debug("took %dms", (end_time - start_time) * 1000)


# Severity is either "error" or "note":
# https://github.com/python/mypy/blob/8b47a032e1317fb8e3f9a818005a6b63e9bf0311/mypy/errors.py#L46-L47
severities = {
    "error": LintSeverity.ERROR,
    "warning": LintSeverity.WARNING,
}


def clang_search_dirs() -> list[str]:
    # Compilers are ordered based on fallback preference
    # We pick the first one that is available on the system
    compilers = ["clang", "gcc", "cpp", "cc"]
    compilers = [c for c in compilers if shutil.which(c) is not None]
    if len(compilers) == 0:
        raise RuntimeError(f"None of {compilers} were found")
    compiler = compilers[0]

    result = subprocess.run(
        [compiler, "-E", "-x", "c++", "-", "-v"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
    )
    stderr = result.stderr.decode().strip().split("\n")
    search_start = r"#include.*search starts here:"
    search_end = r"End of search list."

    append_path = False
    search_paths = []
    for line in stderr:
        if re.match(search_start, line):
            if append_path:
                continue
            else:
                append_path = True
        elif re.match(search_end, line):
            break
        elif append_path:
            search_paths.append(line.strip())

    return search_paths


include_args = []
include_dir = [
    "/usr/lib/llvm-11/include/openmp",
    get_python_include_dir(),
    os.path.join(PYTORCH_ROOT, "third_party/pybind11/include"),
    # For header-only lints (no compile_commands.json entry) to resolve <ATen/...>.
    os.path.join(PYTORCH_ROOT, "aten/src"),
    PYTORCH_ROOT,
] + clang_search_dirs()
for dir in include_dir:
    include_args += ["--extra-arg", f"-I{dir}"]


def check_file(
    filename: str,
    binary: str,
    build_dir: Path,
    std: str | None,
    excluded_checks: list[str],
) -> list[LintMessage]:
    # Explicitly pass include path for linters that only check headers.
    # build/aten/src covers generated <ATen/...> headers (Functions.h etc.).
    build_include_args = include_args + [
        "--extra-arg",
        f"-I{build_dir}",
        "--extra-arg",
        f"-I{build_dir}/aten/src",
    ]
    cmd = [
        binary,
        f"-p={build_dir}",
        *build_include_args,
        filename,
    ]
    if excluded_checks:
        # Appended to the checks from .clang-tidy, so this only removes checks.
        cmd += ["--checks=" + ",".join(f"-{check}" for check in excluded_checks)]
    # Only add -- and -std flag if std is explicitly specified
    if std is not None:
        cmd.extend(["--", f"-std={std}"])

    try:
        proc = run_command(cmd)
    except OSError as err:
        return [
            LintMessage(
                path=filename,
                line=None,
                char=None,
                code="CLANGTIDY",
                severity=LintSeverity.ERROR,
                name="command-failed",
                original=None,
                replacement=None,
                description=(f"Failed due to {err.__class__.__name__}:\n{err}"),
            )
        ]
    lint_messages = []
    for match in RESULTS_RE.finditer(proc.stdout.decode()):
        # clang-tidy reports files relative to the build directory.
        abs_path = str((build_dir / match["file"]).resolve())
        if not abs_path.startswith(PYTORCH_ROOT):
            continue
        message = LintMessage(
            path=abs_path,
            name=match["code"],
            description=match["message"],
            line=int(match["line"]),
            char=int(match["column"])
            if match["column"] is not None and not match["column"].startswith("-")
            else None,
            code="CLANGTIDY",
            severity=severities.get(match["severity"], LintSeverity.ERROR),
            original=None,
            replacement=None,
        )
        lint_messages.append(message)

    return lint_messages


def merge_shards(messages: list[LintMessage]) -> list[LintMessage]:
    # clang-tidy reports a diagnostic shared by aliased checks once, listing all
    # of their names. Do the same when the aliases ran in different shards.
    merged: dict[LintMessage, set[str]] = {}
    for message in messages:
        names = merged.setdefault(message._replace(name=""), set())
        names.update(message.name.strip("[]").split(","))
    # Suffixes such as -warnings-as-errors come last, as in clang-tidy.
    return [
        message._replace(
            name="["
            + ",".join(sorted(names, key=lambda x: (x.startswith("-"), x)))
            + "]"
        )
        for message, names in merged.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="clang-tidy wrapper linter.",
        fromfile_prefix_chars="@",
    )
    parser.add_argument(
        "--binary",
        required=True,
        help="clang-tidy binary path",
    )
    parser.add_argument(
        "--build-dir",
        "--build_dir",
        required=True,
        help=(
            "Where the compile_commands.json file is located. "
            "Gets passed to clang-tidy -p"
        ),
    )
    parser.add_argument(
        "--std",
        default=None,
        help=(
            "C++ standard to use for compilation (e.g., c++17, c++20). "
            "If not specified, uses the standard from compile_commands.json."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="verbose logging",
    )
    parser.add_argument(
        "-j",
        "--num-workers",
        type=int,
        default=None,
        help=(
            "number of clang-tidy processes to run in parallel. Defaults to the "
            "MAX_JOBS environment variable if set, otherwise the CPU count. "
            "Lower this to reduce peak memory usage (clang-tidy is memory hungry)."
        ),
    )
    parser.add_argument(
        "filenames",
        nargs="+",
        help="paths to lint",
    )
    args = parser.parse_args()

    num_workers = args.num_workers or _default_num_workers()

    logging.basicConfig(
        format="<%(threadName)s:%(levelname)s> %(message)s",
        level=logging.NOTSET
        if args.verbose
        else logging.DEBUG
        if len(args.filenames) < 1000
        else logging.INFO,
        stream=sys.stderr,
    )

    if not os.path.exists(args.binary):
        err_msg = LintMessage(
            path="<none>",
            line=None,
            char=None,
            code="CLANGTIDY",
            severity=LintSeverity.ERROR,
            name="command-failed",
            original=None,
            replacement=None,
            description=(
                f"Could not find clang-tidy binary at {args.binary},"
                " you may need to run `lintrunner init`."
            ),
        )
        print(json.dumps(err_msg._asdict()), flush=True)
        sys.exit(0)

    abs_build_dir = Path(args.build_dir).resolve()

    binary_path = os.path.abspath(args.binary)

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=num_workers,
        thread_name_prefix="Thread",
    ) as executor:
        # Splitting repeats the parsing, so only do it for otherwise idle workers.
        split = len(args.filenames) * len(CHECK_SHARDS) <= (num_workers or 1)
        shards = CHECK_SHARDS if split else [[]]
        futures = {
            executor.submit(
                check_file,
                filename,
                binary_path,
                abs_build_dir,
                args.std,
                [c for other in shards if other is not shard for c in other],
            ): filename
            for filename in args.filenames
            for shard in shards
        }
        results: dict[str, list[list[LintMessage]]] = {}
        for future in concurrent.futures.as_completed(futures):
            try:
                file_results = results.setdefault(futures[future], [])
                file_results.append(future.result())
                if len(file_results) < len(shards):
                    continue
                lint_messages = [m for messages in file_results for m in messages]
                if split:
                    lint_messages = merge_shards(lint_messages)
                for lint_message in lint_messages:
                    print(json.dumps(lint_message._asdict()), flush=True)
            except Exception:
                logging.critical('Failed at "%s".', futures[future])
                raise


if __name__ == "__main__":
    main()
