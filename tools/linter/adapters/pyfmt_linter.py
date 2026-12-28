# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "usort==1.1.3",
#   "isort==6.0.1",
#   "ruff==0.14.4",
# ]
# ///
from __future__ import annotations

import argparse
import concurrent.futures
import functools
import json
import logging
import os
import re
import subprocess
import sys
from enum import Enum
from pathlib import Path
from typing import NamedTuple

import isort
import usort


IS_WINDOWS: bool = os.name == "nt"
REPO_ROOT = Path(__file__).absolute().parents[3]
MAX_BATCH_SIZE: int = 32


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


def as_posix(name: str) -> str:
    return name.replace("\\", "/") if IS_WINDOWS else name


def format_error_message(filename: str, err: Exception) -> LintMessage:
    return LintMessage(
        path=filename,
        line=None,
        char=None,
        code="PYFMT",
        severity=LintSeverity.ADVICE,
        name="command-failed",
        original=None,
        replacement=None,
        description=(f"Failed due to {err.__class__.__name__}:\n{err}"),
    )


@functools.cache
def get_isort_config() -> isort.Config:
    # isort caches expensive per-config state, so share one config per process.
    return isort.Config(settings_path=str(REPO_ROOT))


def run_isort(content: str, path: Path) -> str:
    is_this_file = path.samefile(__file__)
    if not is_this_file:
        content = re.sub(r"(#.*\b)usort:\s*skip\b", r"\g<1>isort: split", content)

    # isort compares resolved paths with Git's file list, which omits the
    # extended-length prefix that lintrunner supplies on Windows.
    if IS_WINDOWS:
        if path.drive.startswith("\\\\?\\UNC\\"):
            path = Path("\\\\" + str(path).removeprefix("\\\\?\\UNC\\"))
        elif path.drive.startswith("\\\\?\\") and path.drive.endswith(":"):
            path = Path(str(path).removeprefix("\\\\?\\"))
    content = isort.code(content, config=get_isort_config(), file_path=path)

    if not is_this_file:
        content = re.sub(r"(#.*\b)isort: split\b", r"\g<1>usort: skip", content)

    return content


def run_usort(content: str, path: Path) -> str:
    usort_config = usort.Config.find(path)

    return usort.usort_string(content, path=path, config=usort_config)


def run_ruff_format(content: str, path: Path) -> str:
    try:
        return subprocess.check_output(
            [
                sys.executable,
                "-m",
                "ruff",
                "format",
                "--config",
                str(REPO_ROOT / "pyproject.toml"),
                "--stdin-filename",
                str(path),
                "-",
            ],
            input=content,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(exc.output) from exc


def is_ruff_formatted(paths: list[Path]) -> bool:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "format",
            "--check",
            "--no-cache",
            "--config",
            str(REPO_ROOT / "pyproject.toml"),
            *map(str, paths),
        ],
        capture_output=True,
    )
    return proc.returncode == 0


def check_files(filenames: list[str]) -> list[LintMessage]:
    lint_messages = []
    to_format = []
    unchanged = []
    for filename in filenames:
        path = Path(filename).absolute()
        original = path.read_text(encoding="utf-8")
        try:
            # NB: run isort first to enforce style for blank lines
            replacement = run_isort(original, path=path)
            replacement = run_usort(replacement, path=path)
        except Exception as err:
            lint_messages.append(format_error_message(filename, err))
            continue
        files = unchanged if replacement == original else to_format
        files.append((filename, original, replacement))

    # Most files are already formatted, which one ruff process can confirm.
    if unchanged and not is_ruff_formatted([Path(x[0]).absolute() for x in unchanged]):
        to_format.extend(unchanged)
    for filename, original, replacement in to_format:
        lint_messages.extend(format_file(filename, original, replacement))
    return lint_messages


def format_file(filename: str, original: str, replacement: str) -> list[LintMessage]:
    try:
        replacement = run_ruff_format(replacement, path=Path(filename).absolute())

        if original == replacement:
            return []

        return [
            LintMessage(
                path=filename,
                line=None,
                char=None,
                code="PYFMT",
                severity=LintSeverity.WARNING,
                name="format",
                original=original,
                replacement=replacement,
                description="Run `lintrunner -a` to apply this patch.",
            )
        ]
    except Exception as err:
        return [format_error_message(filename, err)]


def _default_num_workers() -> int | None:
    # Forks one process per file batch, so respect MAX_JOBS to cap parallelism.
    max_jobs = os.environ.get("MAX_JOBS")
    if max_jobs and max_jobs.isdigit() and int(max_jobs) > 0:
        return int(max_jobs)
    return os.cpu_count()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Format files with usort + ruff-format.",
        fromfile_prefix_chars="@",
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
        help="number of parallel workers (defaults to MAX_JOBS or the CPU count)",
    )
    parser.add_argument(
        "filenames",
        nargs="+",
        help="paths to lint",
    )
    args = parser.parse_args()
    num_workers = args.num_workers or _default_num_workers()

    logging.basicConfig(
        format="<%(processName)s:%(levelname)s> %(message)s",
        level=logging.NOTSET
        if args.verbose
        else logging.DEBUG
        if len(args.filenames) < 1000
        else logging.INFO,
        stream=sys.stderr,
    )

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers,
    ) as executor:
        # Small batches keep every worker busy when few files changed.
        batch_size = -(-len(args.filenames) // (num_workers or 1))
        batch_size = min(batch_size, MAX_BATCH_SIZE)
        batches = [
            args.filenames[i : i + batch_size]
            for i in range(0, len(args.filenames), batch_size)
        ]
        futures = {executor.submit(check_files, x): ", ".join(x) for x in batches}
        for future in concurrent.futures.as_completed(futures):
            try:
                for lint_message in future.result():
                    print(json.dumps(lint_message._asdict()), flush=True)
            except Exception:
                logging.critical('Failed at "%s".', futures[future])
                raise


if __name__ == "__main__":
    main()
