"""What the rest of ptcloud shares: git, the worktree it runs in, whose Modal account it
uses, the directory where it keeps its state, and how a signal ends it."""

import asyncio
import contextlib
import functools
import getpass
import hashlib
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from types import FrameType

import modal

from tools.ptcloud.logger import log


INTERRUPTED = 128 + signal.SIGINT  # the shell's exit code for Ctrl-C


class Killed(SystemExit):
    """SIGTERM or SIGHUP ends ptcloud, with the shell's exit code for it."""


@contextlib.contextmanager
def killable() -> Iterator[None]:
    """For the block, SIGTERM and SIGHUP raise Killed, so that what runs on Modal is ended
    too. Under nohup, SIGHUP stays ignored."""
    handled = [signal.SIGTERM]
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        handled.append(signal.SIGHUP)

    def kill(signum: int, frame: FrameType | None) -> None:
        for each in handled:  # a second one must not cut the cleanup short
            signal.signal(each, signal.SIG_IGN)
        # Once more in a second, unless an exception is already unwinding cleanup:
        # Modal's SDK drops an exception that comes just as what it waits for arrives
        signal.signal(signal.SIGALRM, lambda *_: kill(signum, None))
        signal.alarm(1)
        if sys.exception() is None:
            raise Killed(128 + signum)

    before = {each: signal.getsignal(each) for each in (*handled, signal.SIGALRM)}
    try:
        for each in handled:
            signal.signal(each, kill)
        yield
    finally:
        signal.alarm(0)
        for each, handler in before.items():
            signal.signal(each, handler)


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
    """The top of the worktree you run ptcloud in."""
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


def _modal_name(text: str, limit: int = 63) -> str:
    """Keep only characters Modal accepts in App names and tags."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-")[:limit]


def user_tag() -> dict[str, str]:
    """A tag for whose Modal object this is: their name on Modal, not on this machine."""
    user = asyncio.run(modal_user())
    name = _modal_name(user["name"]) if user else ""
    return {"user": name} if name else {}


def ptcloud_dir(kind: str = "") -> Path:
    """/tmp/ptcloud-<user>/<worktree folder>-<hash of its path>, or under $TMPDIR. With a
    kind, the directory in it for that: builds, sandboxes, tests or stress."""
    worktree = repo_root()
    user_dir = Path(tempfile.gettempdir(), f"ptcloud-{getpass.getuser()}")
    user_dir.mkdir(mode=0o700, exist_ok=True)
    if user_dir.stat().st_uid != os.getuid():  # /tmp is shared with other users
        log.error("%s belongs to another user", user_dir)
        sys.exit(1)
    digest = hashlib.sha256(bytes(worktree)).hexdigest()[:8]
    path = user_dir / f"{worktree.name}-{digest}" / kind
    path.mkdir(parents=True, exist_ok=True)
    return path
