#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import main, TestCase


SCRIPT = Path(
    os.environ.get(
        "LINT_URLS_SCRIPT", Path(__file__).resolve().parents[2] / "scripts/lint_urls.sh"
    )
).resolve()
ZERO_SHA = "0" * 40
GOOD_URL = "https://example.test/valid"  # @lint-ignore: mocked test URL
BAD_URL = "https://example.test/missing"  # @lint-ignore: mocked test URL
MAIN_REF = "refs/remotes/origin/main"

# Real Git handles the private repository; only selected failures and HTTP are mocked.
MOCK_TOOLS = r"""
import json
import os
import sys
from pathlib import Path

name = Path(sys.argv[0]).name
args = sys.argv[1:]
if name in ("git", "curl"):
    fd = os.open(os.environ[name.upper() + "_LOG"], os.O_WRONLY | os.O_APPEND)
    try:
        os.write(fd, (json.dumps(args) + "\n").encode())
    finally:
        os.close(fd)

if name == "git":
    mode = os.environ.get("FAIL_GIT", "")
    failed = (
        (mode == "name-diff" and "diff" in args and "--name-only" in args)
        or (mode == "file-diff" and "diff" in args
            and "--name-only" not in args and "z_error.txt" in args)
        or (mode == "fetch" and "fetch" in args)
        or (mode == "merge-base" and "merge-base" in args)
    )
    if failed:
        print("injected git failure: " + mode, file=sys.stderr)
        sys.exit(73)
    os.execv(os.environ["REAL_GIT"], [os.environ["REAL_GIT"], *args])
elif name == "curl":
    if "https://check-host.net/check-http" in args:  # @lint-ignore: mocked endpoint
        print(json.dumps({"request_id": ""}))
    elif os.environ["GOOD_URL"] in args:
        print("200", end="")
    elif os.environ["BAD_URL"] in args:
        print("404", end="")
    else:
        sys.exit("unexpected curl request: " + repr(args))
elif name == "jq":
    if args == ["-r", ".request_id"]:
        print(json.load(sys.stdin)["request_id"])
    else:
        sys.exit("unexpected jq arguments: " + repr(args))
elif name != "sleep":
    sys.exit("unexpected mock tool: " + name)
"""


class TestLintUrls(TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="test-lint-urls-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source"
        self.repo = self.root / "checkout"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.git_log = self.root / "git.jsonl"
        self.curl_log = self.root / "curl.jsonl"
        self.git_log.touch()
        self.curl_log.touch()
        templates = self.root / "templates"
        templates.mkdir()
        real_git = shutil.which("git", path=os.defpath)
        if real_git is None:
            raise RuntimeError("git is required for URL-lint regression tests")
        self.real_git = real_git
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        for key in ("BASH_ENV", "ENV"):
            self.env.pop(key, None)
        self.env.update(
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_ALLOW_PROTOCOL="file",
            GIT_TEMPLATE_DIR=str(templates),
            GIT_AUTHOR_NAME="URL lint test",
            GIT_AUTHOR_EMAIL="url-lint@example.test",
            GIT_COMMITTER_NAME="URL lint test",
            GIT_COMMITTER_EMAIL="url-lint@example.test",
            HOME=str(self.root),
            XDG_CONFIG_HOME=str(self.root),
            TMPDIR=str(self.root),
            PATH=f"{self.bin}{os.pathsep}{os.defpath}",
            REAL_GIT=self.real_git,
            GIT_LOG=str(self.git_log),
            CURL_LOG=str(self.curl_log),
            GOOD_URL=GOOD_URL,
            BAD_URL=BAD_URL,
            LC_ALL="C",
        )
        tools = self.bin / "mock-tool"
        tools.write_text(f"#!{sys.executable}\n{MOCK_TOOLS}")
        tools.chmod(0o755)
        for name in ("git", "curl", "jq", "sleep"):
            (self.bin / name).symlink_to(tools)
        self.git("init", "-q", "-b", "main", str(self.source), cwd=self.root)
        self.base = self.commit(
            {"existing.txt": f"{BAD_URL}\n", "notes.txt": "Initial notes\n"},
            cwd=self.source,
        )
        self.git("clone", "-q", self.source.as_uri(), str(self.repo), cwd=self.root)

    def git(self, *args: str, cwd: Path | None = None) -> str:
        result = subprocess.run(
            [
                self.real_git,
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "commit.gpgSign=false",
                "-c",
                "tag.gpgSign=false",
                *args,
            ],
            cwd=cwd or self.repo,
            env=self.env,
            text=True,
            capture_output=True,
            check=True,
            timeout=20,
        )
        return result.stdout.strip()

    def commit(self, files: dict[str, str], cwd: Path | None = None) -> str:
        repo = cwd or self.repo
        for name, content in files.items():
            (repo / name).write_text(content)
        self.git("add", "--", *files, cwd=repo)
        self.git("commit", "-q", "-m", "Update test fixture", cwd=repo)
        return self.git("rev-parse", "HEAD", cwd=repo)

    def lint(
        self, base: str, head: str, fail_git: str = ""
    ) -> subprocess.CompletedProcess[str]:
        self.git_log.write_text("")
        self.curl_log.write_text("")
        return subprocess.run(
            ["bash", str(SCRIPT), base, head],
            cwd=self.repo,
            env={**self.env, "FAIL_GIT": fail_git},
            text=True,
            capture_output=True,
            timeout=20,
            start_new_session=True,
        )

    def calls(self, log: Path) -> list[list[str]]:
        return [json.loads(line) for line in log.read_text().splitlines()]

    def assertNoCurl(
        self, result: subprocess.CompletedProcess[str], success: bool
    ) -> None:
        output = result.stdout + result.stderr
        if success:
            self.assertEqual(result.returncode, 0, output)
        else:
            self.assertNotEqual(result.returncode, 0, output)
        self.assertEqual(self.calls(self.curl_log), [], output)

    def assertUrlChecked(
        self, result: subprocess.CompletedProcess[str], url: str
    ) -> None:
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode == 0, url == GOOD_URL, output)
        self.assertTrue(any(url in args for args in self.calls(self.curl_log)), output)

    def feature_tag(self) -> str:
        self.git("checkout", "-q", "-b", "feature", self.base)
        self.commit({"first.txt": f"{BAD_URL}\n"})
        self.commit({"notes.txt": "Later commit without URLs\n"})
        tag = "ciflow/trunk/123"
        self.git("tag", "-a", "-m", "CI fixture", tag)
        return f"refs/tags/{tag}"

    def test_same_base_and_head_is_empty(self) -> None:
        self.assertNoCurl(self.lint(self.base, self.base), success=True)

    def test_changed_file_without_urls_passes(self) -> None:
        head = self.commit({"notes.txt": "Changed without URLs\n"})
        self.assertNoCurl(self.lint(self.base, head), success=True)

    def test_annotated_url_is_skipped(self) -> None:
        head = self.commit({"links.txt": f"{BAD_URL} @lint-ignore\n"})
        self.assertNoCurl(self.lint(self.base, head), success=True)

    def test_valid_url_is_checked(self) -> None:
        head = self.commit({"links.txt": f"{GOOD_URL}\n"})
        result = self.lint(self.base, head)
        self.assertUrlChecked(result, GOOD_URL)
        self.assertFalse(any("fetch" in args for args in self.calls(self.git_log)))

    def test_404_url_fails_without_check_host_polling(self) -> None:
        head = self.commit({"links.txt": f"{BAD_URL}\n"})
        self.assertUrlChecked(self.lint(self.base, head), BAD_URL)
        calls = self.calls(self.curl_log)
        self.assertTrue(
            any(
                "https://check-host.net/check-http" in args  # @lint-ignore
                for args in calls
            )
        )
        self.assertFalse(any("check-result/" in arg for args in calls for arg in args))

    def test_pr_uses_triple_dot_and_only_added_lines(self) -> None:
        self.git("checkout", "-q", "-b", "feature", self.base)
        head = self.commit({"links.txt": f"{GOOD_URL}\n"})
        base = self.commit({"existing.txt": "URL removed on main\n"}, cwd=self.source)
        self.git("fetch", "-q", "origin")
        self.assertUrlChecked(self.lint(base, head), GOOD_URL)
        self.assertFalse(any(BAD_URL in args for args in self.calls(self.curl_log)))
        self.assertFalse(any("fetch" in args for args in self.calls(self.git_log)))

    def test_invalid_base_fails_before_curl(self) -> None:
        head = self.commit({"links.txt": f"{GOOD_URL}\n"})
        self.assertNoCurl(self.lint("missing-base", head), success=False)

    def test_invalid_head_fails_before_curl(self) -> None:
        self.assertNoCurl(self.lint(self.base, "missing-head"), success=False)

    def test_non_commit_objects_fail_before_curl(self) -> None:
        tree = self.git("rev-parse", "HEAD^{tree}")
        for base, head in ((tree, self.base), (self.base, tree)):
            with self.subTest(base=base, head=head):
                self.assertNoCurl(self.lint(base, head), success=False)

    def test_unrelated_histories_fail_before_curl(self) -> None:
        self.git("checkout", "-q", "--orphan", "unrelated")
        head = self.commit({"notes.txt": "Unrelated history\n"})
        self.assertNoCurl(self.lint(self.base, head), success=False)

    def test_name_only_diff_failure_is_not_an_empty_diff(self) -> None:
        head = self.commit({"links.txt": f"{GOOD_URL}\n"})
        result = self.lint(self.base, head, fail_git="name-diff")
        self.assertIn("injected git failure: name-diff", result.stderr)
        self.assertNoCurl(result, success=False)

    def test_per_file_diff_failure_precedes_all_curl_calls(self) -> None:
        head = self.commit(
            {"a_valid.txt": f"{GOOD_URL}\n", "z_error.txt": f"{BAD_URL}\n"}
        )
        result = self.lint(self.base, head, fail_git="file-diff")
        self.assertIn("injected git failure: file-diff", result.stderr)
        self.assertNoCurl(result, success=False)

    def test_new_feature_tag_checks_all_feature_commits(self) -> None:
        tag = self.feature_tag()
        self.assertUrlChecked(self.lint(ZERO_SHA, tag), BAD_URL)

    def test_new_feature_tag_without_added_urls_passes(self) -> None:
        self.git("checkout", "-q", "-b", "feature", self.base)
        self.commit({"notes.txt": "Feature commit without URLs\n"})
        self.git("tag", "ciflow/trunk/234")
        self.assertNoCurl(
            self.lint(ZERO_SHA, "refs/tags/ciflow/trunk/234"), success=True
        )

    def test_new_tag_fetch_recreates_missing_cached_main(self) -> None:
        tag = self.feature_tag()
        self.git("update-ref", "-d", MAIN_REF)
        self.assertUrlChecked(self.lint(ZERO_SHA, tag), BAD_URL)
        self.assertEqual(self.git("rev-parse", MAIN_REF), self.base)
        fetches = [args for args in self.calls(self.git_log) if "fetch" in args]
        self.assertEqual(
            fetches, [["fetch", "--no-tags", "origin", f"main:{MAIN_REF}"]]
        )

    def test_new_main_tag_checks_latest_commit_using_parent(self) -> None:
        head = self.commit({"links.txt": f"{BAD_URL}\n"}, cwd=self.source)
        self.git("fetch", "-q", "origin")
        self.git("reset", "-q", "--hard", MAIN_REF)
        self.git("tag", "-a", "-m", "New main tag", "ciflow/trunk/456", head)
        self.assertUrlChecked(
            self.lint(ZERO_SHA, "refs/tags/ciflow/trunk/456"), BAD_URL
        )

    def test_new_ref_invalid_head_fails_before_fetch_and_curl(self) -> None:
        self.assertNoCurl(self.lint(ZERO_SHA, "missing-head"), success=False)
        self.assertFalse(any("fetch" in args for args in self.calls(self.git_log)))

    def test_new_ref_fetch_failure_is_not_hidden_by_cached_main(self) -> None:
        tag = self.feature_tag()
        result = self.lint(ZERO_SHA, tag, fail_git="fetch")
        self.assertIn("injected git failure: fetch", result.stderr)
        self.assertNoCurl(result, success=False)

    def test_new_ref_missing_origin_fails_before_curl(self) -> None:
        tag = self.feature_tag()
        self.git("remote", "remove", "origin")
        self.assertNoCurl(self.lint(ZERO_SHA, tag), success=False)

    def test_new_ref_missing_remote_main_fails_despite_cached_main(self) -> None:
        tag = self.feature_tag()
        self.git("branch", "-m", "main", "other", cwd=self.source)
        self.assertNoCurl(self.lint(ZERO_SHA, tag), success=False)

    def test_new_ref_merge_base_failure_precedes_curl(self) -> None:
        tag = self.feature_tag()
        result = self.lint(ZERO_SHA, tag, fail_git="merge-base")
        self.assertIn("injected git failure: merge-base", result.stderr)
        self.assertNoCurl(result, success=False)

    def test_new_ref_without_parent_history_fails_before_curl(self) -> None:
        self.git("tag", "ciflow/trunk/789", self.base)
        self.assertNoCurl(
            self.lint(ZERO_SHA, "refs/tags/ciflow/trunk/789"), success=False
        )


if __name__ == "__main__":
    main()
