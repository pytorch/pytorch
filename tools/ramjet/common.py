"""What the rest of ramjet shares: git, the worktree it runs in, whose Modal account it
uses, and the directory where it keeps its state."""

import asyncio
import functools
import getpass
import hashlib
import os
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

from tools.ramjet.logger import log


INTERRUPTED = 128 + signal.SIGINT  # the shell's exit code for Ctrl-C


def count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def git(*args: str, env: dict[str, str] | None = None, stdin: str = "") -> str:
    run = {"capture_output": True, "text": True, "env": env, "input": stdin}
    result = subprocess.run(["git", *args], **run)
    if result.returncode != 0:
        log.error("git %s failed: %s", shlex.join(args), result.stderr.strip())
        sys.exit(1)
    return result.stdout.strip()


@functools.cache
def repo_root() -> Path:
    """The top of the worktree you run ramjet in."""
    return Path(git("rev-parse", "--show-toplevel")).resolve()


async def modal_user() -> dict[str, str] | None:
    """Whose Modal token is in use."""
    try:
        listing = modal.Workspace.from_context().member_tokens.list.aio()
        tokens = await asyncio.wait_for(listing, 5)
        (mine,) = (t for t in tokens if t.token_id == modal.config.config["token_id"])
        return {"name": mine.username, "id": mine.user_id}
    except Exception as error:  # its callers can do without it
        log.debug("could not tell whose Modal token this is: %r", error)
        return None


def user_tag() -> dict[str, str]:
    """A sandbox's tag for whose it is: their name on Modal, not the one on this machine."""
    user = asyncio.run(modal_user())
    return {"user": user["name"]} if user else {}


def ramjet_dir(kind: str = "") -> Path:
    """/tmp/ramjet-<user>/<worktree folder>-<hash of its path>, or under $TMPDIR. With a
    kind, the directory in it for that: builds, sandboxes, tests or stress."""
    worktree = repo_root()
    user_dir = Path(tempfile.gettempdir(), f"ramjet-{getpass.getuser()}")
    user_dir.mkdir(mode=0o700, exist_ok=True)
    if user_dir.stat().st_uid != os.getuid():  # /tmp is shared with other users
        log.error("%s belongs to another user", user_dir)
        sys.exit(1)
    digest = hashlib.sha256(bytes(worktree)).hexdigest()[:8]
    path = user_dir / f"{worktree.name}-{digest}" / kind
    path.mkdir(parents=True, exist_ok=True)
    return path
