#!/usr/bin/env python3
"""Which review inputs the model actually opened, from its execution transcript.

The review may only recommend `likely_approve` after reading the release diff
(and the trunk diff when the two differ). The prompt asks for that; this script
checks it from what the model did rather than what it says: it reads the
agent sandbox's execution file (a JSON list of SDK messages) and collects the
inputs a `Read` or `Grep` tool call opened under /workspace/inputs, where the
agent sandbox puts them.

Only names from INPUTS are reported, so the output carries no text the model
chose. An unreadable or unfamiliar transcript yields an empty list, which makes
publish treat the diffs as unread: it fails towards `needs_info`, never towards
approval.

Usage: transcript.py EXECUTION_FILE   (prints a JSON list, e.g. ["release.diff"])
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


INPUT_DIR = "/workspace/inputs/"
INPUTS = {"release.diff", "trunk.diff", "diff_comparison.md"}


def _tool_uses(messages: Any):
    if not isinstance(messages, list):
        return
    for message in messages:
        if not isinstance(message, dict) or message.get("type") != "assistant":
            continue
        content = (message.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                yield block.get("name"), block.get("input") or {}


def files_read(messages: Any) -> list[str]:
    """The INPUTS a Read or Grep call opened, sorted."""
    seen = set()
    for name, tool_input in _tool_uses(messages):
        if not isinstance(tool_input, dict):
            continue
        if name == "Read":
            path = tool_input.get("file_path")
        elif name == "Grep":
            path = tool_input.get("path")
        else:
            continue
        if isinstance(path, str) and path.startswith(INPUT_DIR):
            leaf = path[len(INPUT_DIR) :]
            if leaf in INPUTS:
                seen.add(leaf)
    return sorted(seen)


def main(argv: list[str]) -> int:
    try:
        messages = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    except (IndexError, OSError, ValueError):
        messages = []
    print(json.dumps(files_read(messages)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
