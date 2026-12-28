"""Tests for sandbox_args.py: each sandbox stage's harness arguments, as one string."""

from __future__ import annotations

import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandbox_args  # noqa: E402

# Imported so this module cannot run on its own without the guard against a
# shrunk suite. See _suite_manifest for why the guard is shared, not copied.
from _suite_manifest import run_this_suite, TestTheSuiteIsWhole  # noqa: E402,F401


def action_split(text: str) -> list[str]:
    """What the agent-sandbox action makes of the input: backslash-newline joined, then split."""
    return shlex.split(re.sub(r"\\\r?\n", "", text))


def read_outputs(path: Path) -> dict:
    """The heredoc entries `main` wrote, by name."""
    lines, out = path.read_text().splitlines(), {}
    i = 0
    while i < len(lines):
        name, delimiter = lines[i].split("<<", 1)
        end = lines.index(delimiter, i + 1)
        out[name] = "\n".join(lines[i + 1 : end])
        i = end + 1
    return out


class TestStageArgs(unittest.TestCase):
    def test_lines_and_quotes_split_as_a_shell_would(self):
        args = sandbox_args.stage_args(
            '--effort high\n--allowedTools "Read(//a/**),Glob(//b/**)"\n'
            '--json-schema \'{"type": "object"}\'\n',
            "",
        )
        self.assertEqual(
            args,
            [
                "--effort",
                "high",
                "--allowedTools",
                "Read(//a/**),Glob(//b/**)",
                "--json-schema",
                '{"type": "object"}',
            ],
        )

    def test_the_system_prompt_is_one_argument_at_the_end(self):
        prompt = "## Offline\nUse 'these' files: \"$HOME\" `x` \\n\n- a"
        args = sandbox_args.stage_args("--max-turns 3\n", prompt)
        self.assertEqual(args, ["--max-turns", "3", "--append-system-prompt", prompt])

    def test_no_prompt_adds_no_flag(self):
        self.assertEqual(
            sandbox_args.stage_args("--max-turns 3", ""), ["--max-turns", "3"]
        )

    def test_an_unclosed_quote_is_refused(self):
        with self.assertRaises(sandbox_args.ArgsError):
            sandbox_args.stage_args('--allowedTools "Read', "")


class TestJoined(unittest.TestCase):
    def test_the_action_gets_back_the_same_list(self):
        args = ["--a", "x y", "it's", '{"k": "$v"}', "line\nbreak", "", "back\\slash"]
        self.assertEqual(action_split(sandbox_args.joined(args)), args)

    def test_a_backslash_newline_is_refused(self):
        # The action would join it away, even inside quotes.
        with self.assertRaises(sandbox_args.ArgsError):
            sandbox_args.joined(["--append-system-prompt", "a\\\nb"])

    def test_a_nul_is_refused(self):
        with self.assertRaises(sandbox_args.ArgsError):
            sandbox_args.joined(["a\x00b"])


class TestMain(unittest.TestCase):
    ENV = {
        "A_CLAUDE_ARGS": '--effort high\n--allowedTools "Skill,Read(//x/**)"\n',
        "A_APPEND_SYSTEM_PROMPT": "## Offline\nRead /workspace/inputs/pr-diff.txt.",
        "B_CLAUDE_ARGS": '--effort medium\n--json-schema \'{"type":"object"}\'\n',
    }

    def run_main(self, env: dict):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.write_text("")
            code = sandbox_args.main({**env, "GITHUB_OUTPUT": str(out)})
            return code, out.read_text(), (read_outputs(out) if out.read_text() else {})

    def test_both_stages_are_written_and_split_back(self):
        code, _, outputs = self.run_main(self.ENV)
        self.assertEqual(code, 0)
        self.assertEqual(set(outputs), {"a", "b"})
        self.assertEqual(
            action_split(outputs["a"]),
            sandbox_args.stage_args(
                self.ENV["A_CLAUDE_ARGS"], self.ENV["A_APPEND_SYSTEM_PROMPT"]
            ),
        )
        self.assertEqual(
            action_split(outputs["b"]),
            sandbox_args.stage_args(self.ENV["B_CLAUDE_ARGS"], ""),
        )

    def test_a_bad_stage_writes_nothing(self):
        for stage in ("A", "B"):
            with self.subTest(stage=stage):
                code, written, _ = self.run_main(
                    {**self.ENV, f"{stage}_CLAUDE_ARGS": '--allowedTools "Read'}
                )
                self.assertEqual(code, 1)
                self.assertEqual(written, "")


if __name__ == "__main__":
    run_this_suite()
