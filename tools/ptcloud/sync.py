"""Your working tree as a commit, and the bundles and tars that carry it to Modal."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tools.ptcloud.common import git
from tools.ptcloud.logger import log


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
# A remote's URL: github.com, or an SSH host alias of it such as github.com-work
UPSTREAM = re.compile(
    r"^(?:(?:https?|git)://(?:[^/@]+@)?github\.com(?::\d+)?/"
    r"|ssh://(?:[^/@]+@)?(?:\w+\.)?github(?:\.com)?(?:[-_][^:/.\s]*)?(?::\d+)?/"
    r"|(?:[^/@:]+@)?(?:\w+\.)?github(?:\.com)?(?:[-_][^:/.\s]*)?:)"
    r"pytorch/pytorch(?:\.git)?/?$",
    re.IGNORECASE,
)


def is_secret_path(path: str) -> bool:
    """Whether an untracked path looks like a local credential or key file."""
    name = Path(path).name.lower()
    return (
        name in SECRET_NAMES
        or name == ".env"
        or name.startswith(".env.")
        or name.endswith(SECRET_EXTS)
    )


def snapshot_tree(scratch: Path) -> str:
    """Commit the working tree, untracked files included, without touching
    HEAD, the index or the stash: it works on scratch/index, a copy of the index."""
    index, mine = git("rev-parse", "--git-path", "index"), scratch / "index"
    shutil.copy2(index, mine)  # keeps mtime too: avoids racy-git misses
    env = {**os.environ, "GIT_INDEX_FILE": str(mine)}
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
        log.info("including %d untracked file(s): %s%s", len(untracked), shown, more)
    modified_raw = git("ls-files", "-z", "-m", env=env)
    changed = modified_raw + untracked_raw
    if changed:  # an empty list of paths would add everything
        paths = ["--pathspec-from-file=-", "--pathspec-file-nul"]
        git("--literal-pathspecs", "add", "--all", *paths, env=env, stdin=changed)
    tree = git("write-tree", env=env)
    return git("commit-tree", "--no-gpg-sign", tree, "-p", "HEAD", "-m", "ptcloud")


def bundle(commit: str, since: str, scratch: Path) -> tuple[str, Path]:
    """The commit's tree as a commit of ptcloud's own on since, which the builder has, so
    that your commits between them stay here, and a bundle of what it lacks of that."""
    tree, path = f"{commit}^{{tree}}", scratch / "build.bundle"
    sent = git("commit-tree", "--no-gpg-sign", tree, "-p", since, "-m", "ptcloud")
    git("update-ref", "refs/worktree/ptcloud", sent)  # refs/worktree/ is per worktree
    git("bundle", "create", str(path), "refs/worktree/ptcloud", f"^{since}")
    return sent, path


def diff(since: str, commit: str) -> dict[str, str]:
    """Paths that differ between two commits, each with its status: A, M, T or D."""
    out = git("diff", "--name-status", "--no-renames", "-z", since, commit)
    fields = out.split("\0")[:-1]
    return dict(zip(fields[1::2], fields[::2]))


def archive(commit: str, paths: list[str], path: Path) -> None:
    """These paths as of the commit: all a runner needs for a change the build doesn't
    read."""
    git("archive", "--format=tar", "-o", str(path), commit, "--", *paths)


def read(commit: str, *paths: str) -> str:
    """The text of these files as of the commit, which is what the containers have: yours
    may have changed since a build began, or be gone."""
    asked = "".join(f"{commit}:{path}\n" for path in paths).encode()
    # Of one that isn't there it says so, and goes on
    command = ["git", "cat-file", "--batch", "--follow-symlinks"]
    found = subprocess.run(command, input=asked, capture_output=True, check=True)
    return found.stdout.decode(errors="replace")


def has_commit(commit: str) -> bool:
    """Whether this git clone already has the commit."""
    command = ["git", "cat-file", "-e", f"{commit}^{{commit}}"]
    return subprocess.run(command, capture_output=True).returncode == 0


def merge_base(commit: str) -> str:
    """Where the commit left pytorch/pytorch's main, as your clone last fetched it."""
    urls = {name: git("remote", "get-url", name) for name in git("remote").split()}
    remotes = [name for name, url in urls.items() if UPSTREAM.search(url)]
    for remote in remotes:
        if has_commit(f"{remote}/main"):
            return git("merge-base", commit, f"{remote}/main")
    if remotes:
        main = f"{remotes[0]}/main"
        # A clone of a single branch only keeps another if it is told where
        fetch = f"git fetch {remotes[0]} main:refs/remotes/{main}"
        log.error("your clone has no %s yet: %s", main, fetch)
    else:
        log.error("no git remote points at github.com/pytorch/pytorch")
        url = "https://github.com/pytorch/pytorch.git"
        log.error("add it: git remote add upstream %s && git fetch upstream main", url)
    sys.exit(1)
