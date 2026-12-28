# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "codespell[toml]==2.4.1",
# ]
# ///
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import subprocess
import sys
import tempfile
from enum import Enum
from pathlib import Path
from typing import NamedTuple


REPO_ROOT = Path(__file__).absolute().parents[3]
DICTIONARY = REPO_ROOT / "tools" / "linter" / "dictionary.txt"

FORBIDDEN_WORDS = {
    "multipy",  # project pytorch/multipy is dead  # codespell:ignore multipy
}

MAX_FILE_SIZE: int = 1024 * 1024 * 1024  # 1GB in bytes

# Loading codespell and its dictionaries takes far longer than checking a file.
BATCH_SIZE: int = 100

# codespell exits with os.EX_DATAERR, which Windows does not define.
EXIT_MISSPELLED: int = 65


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


def format_error_message(
    filename: str,
    error: Exception | None = None,
    *,
    message: str | None = None,
) -> LintMessage:
    if message is None and error is not None:
        message = (
            f"Failed due to {error.__class__.__name__}:\n{error}\n"
            "Please either fix the error or add the word(s) to the dictionary file.\n"
            "HINT: all-lowercase words in the dictionary can cover all case variations."
        )
    return LintMessage(
        path=filename,
        line=None,
        char=None,
        code="CODESPELL",
        severity=LintSeverity.ERROR,
        name="spelling error",
        original=None,
        replacement=None,
        description=message,
    )


def run_codespell(paths: list[Path]) -> str:
    try:
        return subprocess.check_output(
            [
                sys.executable,
                "-m",
                "codespell_lib",
                "--ignore-words",
                str(DICTIONARY),
                *map(str, paths),
            ],
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            # codespell (<= 2.4.2 and main) crashes reading a pyproject.toml that
            # has an array-of-tables directly under [tool] (e.g. the
            # [[tool.dynamic-metadata]] scikit-build-core requires): it feeds the
            # whole [tool] table to configparser.read_dict, which fails on the list
            # value. codespell also auto-reads ./pyproject.toml, so run it from a
            # directory that has none and pass the dictionary directly (the sole
            # [tool.codespell] setting we use). Upstream bug: codespell-project/codespell#3969.
            cwd=tempfile.gettempdir(),
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(exc.output) from exc


def check_file(filename: str) -> list[LintMessage]:
    try:
        run_codespell([Path(filename).absolute()])
    except Exception as err:
        return [format_error_message(filename, err)]
    return []


def check_file_size(filename: str) -> list[LintMessage]:
    path = Path(filename).absolute()

    # Check if file is too large
    try:
        file_size = os.path.getsize(path)
        if file_size > MAX_FILE_SIZE:
            return [
                LintMessage(
                    path=filename,
                    line=None,
                    char=None,
                    code="CODESPELL",
                    severity=LintSeverity.WARNING,
                    name="file-too-large",
                    original=None,
                    replacement=None,
                    description=f"File size ({file_size} bytes) exceeds {MAX_FILE_SIZE} bytes limit, skipping",
                )
            ]
    except OSError as err:
        return [
            LintMessage(
                path=filename,
                line=None,
                char=None,
                code="CODESPELL",
                severity=LintSeverity.ERROR,
                name="file-access-error",
                original=None,
                replacement=None,
                description=f"Failed to get file size: {err}",
            )
        ]

    return []


def check_files(filenames: list[str]) -> list[LintMessage]:
    lint_messages = []
    paths = {}
    for filename in filenames:
        if size_messages := check_file_size(filename):
            lint_messages.extend(size_messages)
        else:
            paths[filename] = Path(filename).absolute()
    if not paths:
        return lint_messages

    try:
        run_codespell(list(paths.values()))
        return lint_messages
    except Exception as err:
        cause = err.__cause__
        output = ""
        if (
            isinstance(cause, subprocess.CalledProcessError)
            and cause.returncode == EXIT_MISSPELLED
        ):
            output = cause.output

    # Recheck individually to get one message per file. Unless codespell reported
    # misspellings, it may have stopped early, so recheck every file.
    misspelled = [
        filename
        for filename, path in paths.items()
        if any(line.startswith(f"{path}:") for line in output.splitlines())
    ]
    for filename in misspelled or paths:
        lint_messages.extend(check_file(filename))
    return lint_messages


def check_dictionary(filename: str) -> list[LintMessage]:
    """Check the dictionary file for duplicates."""
    path = Path(filename).absolute()
    try:
        words = path.read_text(encoding="utf-8").splitlines()
        words_set = set(words)
        if len(words) != len(words_set):
            raise ValueError("The dictionary file contains duplicate entries.")
        # pyrefly: ignore [bad-argument-type]
        uncased_words = list(map(str.lower, words))
        if uncased_words != sorted(uncased_words):
            raise ValueError(
                "The dictionary file is not sorted alphabetically (case-insensitive)."
            )
        for forbidden_word in sorted(
            FORBIDDEN_WORDS & (words_set | set(uncased_words))
        ):
            raise ValueError(
                f"The dictionary file contains a forbidden word: {forbidden_word!r}. "
                "Please remove it from the dictionary file and use 'codespell:ignore' "
                "inline comment instead."
            )
    except Exception as err:
        return [format_error_message(filename, err)]
    return []


def _default_num_workers() -> int | None:
    # Forks one process per file batch, so respect MAX_JOBS to cap parallelism.
    max_jobs = os.environ.get("MAX_JOBS")
    if max_jobs and max_jobs.isdigit() and int(max_jobs) > 0:
        return int(max_jobs)
    return os.cpu_count()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check files for spelling mistakes using codespell.",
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
        batches = [
            args.filenames[i : i + BATCH_SIZE]
            for i in range(0, len(args.filenames), BATCH_SIZE)
        ]
        futures = {executor.submit(check_files, x): ", ".join(x) for x in batches}
        futures[executor.submit(check_dictionary, str(DICTIONARY))] = str(DICTIONARY)
        for future in concurrent.futures.as_completed(futures):
            try:
                for lint_message in future.result():
                    print(json.dumps(lint_message._asdict()), flush=True)
            except Exception:
                logging.critical('Failed at "%s".', futures[future])
                raise


if __name__ == "__main__":
    main()
