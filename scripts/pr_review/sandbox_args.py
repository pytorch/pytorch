#!/usr/bin/env python3
"""Each stage's `harness-args` for the OSDC agent sandbox (the `review_sandbox` job).

A stage's arguments come from `<S>_CLAUDE_ARGS`, spelled as the `review` job's
`claude_args:` are, and its appended system prompt from `<S>_APPEND_SYSTEM_PROMPT`,
which the `review` job hands base-action as an env var and the sandbox's claude-code
harness takes as `--append-system-prompt`. Writes one shell-quoted string per stage
to $GITHUB_OUTPUT (`a`, `b`), which pytorch/ci-infra's agent-sandbox action splits
back into the same list. The dispatcher checks the flags and their size.
"""

from __future__ import annotations

import os
import re
import secrets
import shlex
import sys


STAGES = ("a", "b")


class ArgsError(ValueError):
    pass


def stage_args(claude_args: str, append_system_prompt: str) -> list[str]:
    try:
        args = shlex.split(claude_args, comments=True)
    except ValueError as e:
        raise ArgsError(f"the arguments do not parse: {e}") from e
    if append_system_prompt:
        args += ["--append-system-prompt", append_system_prompt]
    return args


def joined(args: list[str]) -> str:
    """`args` as the action's input. The action joins backslash-newline before
    splitting, even inside quotes, so an argument holding one would arrive changed."""
    text = shlex.join(args)
    if (
        any("\x00" in a for a in args)
        or shlex.split(re.sub(r"\\\r?\n", "", text)) != args
    ):
        raise ArgsError("an argument would not survive the action's splitting")
    return text


def main(env: dict | None = None) -> int:
    env = dict(os.environ) if env is None else env
    lines = []
    for stage in STAGES:
        key = stage.upper()
        try:
            args = stage_args(
                env.get(f"{key}_CLAUDE_ARGS", ""),
                env.get(f"{key}_APPEND_SYSTEM_PROMPT", ""),
            )
            text = joined(args)
        except ArgsError as e:
            print(f"::error::stage {stage}: {e}", file=sys.stderr)
            return 1
        delimiter = f"EOF_{secrets.token_hex(16)}"
        lines += [f"{stage}<<{delimiter}", text, delimiter]
        print(
            f"stage {stage}: {len(args)} args, {sum(len(a.encode()) for a in args)} bytes"
        )
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
