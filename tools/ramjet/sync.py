"""Your working tree as a commit, and the bundles and tars that carry it to Modal."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tools.ramjet.common import git
from tools.ramjet.logger import log


# Untracked credential/key filenames and extensions that .gitignore does not cover
SECRET_NAMES = frozenset(
    {
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".pgpass",
        ".htpasswd",
        ".git-credentials",
        ".modal.toml",
        "credentials",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "token.txt",
    }
)
SECRET_EXTS = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx")


def is_secret_path(path: str) -> bool:
    """Whether an untracked path looks like a local credential or key file."""
    name = Path(path).name.lower()
    return (
        name in SECRET_NAMES
        or name == ".env"
        or name.startswith(".env.")
        or name.endswith(SECRET_EXTS)
    )


def snapshot_tree() -> str:
    """Commit the working tree, untracked files included, without touching
    HEAD, the index or the stash."""
    index = git("rev-parse", "--git-path", "index")
    with tempfile.NamedTemporaryFile() as scratch:
        shutil.copyfile(index, scratch.name)  # keeps stat data: only edits get hashed
        env = {**os.environ, "GIT_INDEX_FILE": scratch.name}
        # git add --all on its own runs git status in every submodule to see if it is
        # dirty, which takes seconds; ls-files finds the changed paths without that
        untracked_raw = git("ls-files", "-z", "-o", "--exclude-standard", env=env)
        untracked = [p for p in untracked_raw.split("\0") if p]
        secrets = [p for p in untracked if is_secret_path(p)]
        if secrets:
            log.error(
                "refusing to sync untracked secret file(s) to Modal: %s "
                "(remove them or add them to .gitignore)",
                ", ".join(secrets),
            )
            sys.exit(1)
        if untracked:
            shown = ", ".join(untracked[:10])
            more = f" (+{len(untracked) - 10} more)" if len(untracked) > 10 else ""
            log.info(
                "including %d untracked file(s): %s%s", len(untracked), shown, more
            )
        modified_raw = git("ls-files", "-z", "-m", env=env)
        changed = modified_raw + untracked_raw
        if changed:  # an empty list of paths would add everything
            paths = ["--pathspec-from-file=-", "--pathspec-file-nul"]
            git("--literal-pathspecs", "add", "--all", *paths, env=env, stdin=changed)
        tree = git("write-tree", env=env)
    return git("commit-tree", "--no-gpg-sign", tree, "-p", "HEAD", "-m", "ramjet")


def bundle(commit: str, since: str, ramjet_dir: Path) -> Path:
    """Pack only what the builder lacks: usually a few kilobytes."""
    path = ramjet_dir / "build.bundle"
    git("update-ref", "refs/worktree/ramjet", commit)  # refs/worktree/ is per worktree
    git("bundle", "create", str(path), "refs/worktree/ramjet", f"^{since}")
    return path


def diff(since: str, commit: str) -> dict[str, str]:
    """Paths that differ between two commits, each with its status: A, M, T or D."""
    out = git("diff", "--name-status", "--no-renames", "-z", since, commit)
    fields = out.split("\0")[:-1]
    return dict(zip(fields[1::2], fields[::2]))


def archive(commit: str, paths: list[str], path: Path) -> None:
    """These paths as of the commit: all a runner needs for a change the build doesn't
    read."""
    git("archive", "--format=tar", "-o", str(path), commit, "--", *paths)


def _succeeds(*args: str) -> bool:
    return subprocess.run(["git", *args], capture_output=True).returncode == 0


def has_commit(commit: str) -> bool:
    """Whether this git clone already has the commit."""
    return _succeeds("cat-file", "-e", f"{commit}^{{commit}}")


def is_ancestor(ancestor: str, descendant: str) -> bool:
    """Whether `ancestor` is an ancestor of `descendant` in this git clone."""
    return _succeeds("merge-base", "--is-ancestor", ancestor, descendant)


def merge_base(commit: str) -> str:
    """Where the commit left pytorch/pytorch's main, as your clone last fetched it."""
    for remote in git("remote").split():
        url = git("remote", "get-url", remote)
        if re.search(r"github\.com[:/]pytorch/pytorch(\.git)?$", url):
            return git("merge-base", commit, f"{remote}/main")
    log.error("no git remote points at github.com/pytorch/pytorch")
    sys.exit(1)
