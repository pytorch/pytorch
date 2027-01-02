# Owner(s): ["module: ci"]

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple
from unittest import main, TestCase

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/_runner-determinator.yml"

TRUSTED = "pytorch/trusted/ci-image"
LEGACY = "pytorch/ci-image"

PULL_REQUEST = {"PR_NUMBER": "123", "GITHUB_REF": "refs/pull/123/merge"}
CIFLOW_TAG = {
    "PR_NUMBER": "",
    "GITHUB_REF": "refs/tags/ciflow/pull/123",
    "GITHUB_BASE_REF": "",
}

# Answers "<repo> token" and "<repo> manifest" requests from the JSON object in
# CI_TEST_GHCR: {"body": ...} for a token, {"code": ...} for a manifest, and
# {"exit": ...} to fail like curl does.
FAKE_CURL = """#!/usr/bin/env python3
import json, os, re, sys

url = sys.argv[-1]
token = re.fullmatch(r"https://ghcr\\.io/token\\?scope=repository:(.+):pull", url)  # @lint-ignore
manifest = re.fullmatch(r"https://ghcr\\.io/v2/(.+)/manifests/(.+)", url)  # @lint-ignore
if token:
    request = f"{token[1]} token"
else:
    request = f"{manifest[1]} manifest"
    assert manifest[2] == os.environ["CI_TEST_TAG"], url
    assert f"Authorization: Bearer token-for-{manifest[1]}" in sys.argv, sys.argv
with open(os.environ["CI_TEST_CURL_CALLS"], "a") as f:
    print(request, file=f)
answer = json.loads(os.environ["CI_TEST_GHCR"])[request]
print(answer.get("body", answer.get("code", "000")), end="")
sys.exit(answer.get("exit", 0))
"""

FAKE_GH = """#!/bin/bash
printf '%s\\n' "$2" >> "$CI_TEST_GH_CALLS"
case "$2" in
  */pulls/*) printf '%s\\n' "$CI_TEST_BASE_REF"; [[ -n "$CI_TEST_BASE_REF" ]] ;;
  */compare/*) printf '%s\\n' "$CI_TEST_MERGE_BASE"; [[ -n "$CI_TEST_MERGE_BASE" ]] ;;
  *) exit 1 ;;
esac
"""


class Result(NamedTuple):
    prefix: str
    stdout: str
    ghcr: list[str]
    gh: list[str]


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def ghcr(
    trusted: str,
    legacy: str,
    overrides: dict[str, dict[str, object]] | None = None,
) -> dict[str, dict[str, object]]:
    answers: dict[str, dict[str, object]] = {}
    for repo, code in ((TRUSTED, trusted), (LEGACY, legacy)):
        answers[f"{repo} token"] = {"body": json.dumps({"token": f"token-for-{repo}"})}
        answers[f"{repo} manifest"] = {"code": code}
    return answers | (overrides or {})


class TestCIDockerPrefix(TestCase):
    def run_step(
        self,
        answers: dict[str, dict[str, object]],
        env: dict[str, str],
        docker_changed: bool = False,
        base_ref: str = "main",
        compare_fails: bool = False,
    ) -> Result:
        workflow = yaml.safe_load(WORKFLOW.read_text())
        [script] = [
            step["run"]
            for step in workflow["jobs"]["runner-determinator"]["steps"]
            if step.get("id") == "ci-docker-hash"
        ]
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            origin = scratch / "origin"
            dockerfile = origin / ".ci/docker/Dockerfile"
            dockerfile.parent.mkdir(parents=True)
            git(origin, "init", "--quiet")
            git(origin, "config", "uploadpack.allowFilter", "true")
            git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
            dockerfile.write_text("base\n")
            git(origin, "add", ".")
            git(origin, "commit", "--quiet", "-m", "base")
            merge_base = git(origin, "rev-parse", "HEAD")
            (origin / "README.md").write_text("change\n")
            if docker_changed:
                dockerfile.write_text("changed\n")
            git(origin, "add", ".")
            git(origin, "commit", "--quiet", "-m", "head")
            git(
                scratch,
                "clone",
                "--quiet",
                "--depth=1",
                origin.as_uri(),
                "pr-head",
            )
            tree = git(origin, "rev-parse", "HEAD:.ci/docker")

            bin_dir = scratch / "bin"
            bin_dir.mkdir()
            for name, content in (("curl", FAKE_CURL), ("gh", FAKE_GH)):
                (bin_dir / name).write_text(content)
                (bin_dir / name).chmod(0o755)
            output = scratch / "output"
            curl_calls = scratch / "curl-calls"
            gh_calls = scratch / "gh-calls"
            result = subprocess.run(
                ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", script],
                cwd=scratch,
                env=os.environ
                | {
                    "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "TRUSTED_REF": "false",
                    "GITHUB_BASE_REF": "main",
                    "GITHUB_REPOSITORY": "pytorch/pytorch",
                    "GITHUB_OUTPUT": str(output),
                    "CI_TEST_GHCR": json.dumps(answers),
                    "CI_TEST_TAG": f"pytorch-linux-jammy-linter-{tree}",
                    "CI_TEST_CURL_CALLS": str(curl_calls),
                    "CI_TEST_GH_CALLS": str(gh_calls),
                    "CI_TEST_BASE_REF": base_ref,
                    "CI_TEST_MERGE_BASE": "" if compare_fails else merge_base,
                }
                | env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs = dict(
                line.split("=", 1) for line in output.read_text().splitlines()
            )
            self.assertEqual(outputs["ci-docker-hash"], tree)
            self.assertIn(
                f"::notice::ci-docker-prefix='{outputs['ci-docker-prefix']}' (",
                result.stdout,
            )
            return Result(
                outputs["ci-docker-prefix"],
                result.stdout,
                curl_calls.read_text().splitlines() if curl_calls.exists() else [],
                gh_calls.read_text().splitlines() if gh_calls.exists() else [],
            )

    def assert_legacy_not_probed(self, result: Result) -> None:
        self.assertNotIn(f"{LEGACY} token", result.ghcr)
        self.assertNotIn(f"{LEGACY} manifest", result.ghcr)

    def test_protected_ref_uses_trusted_without_lookups(self) -> None:
        for ref in ("refs/heads/main", "refs/heads/release/2.16", "refs/tags/v2.16.0"):
            with self.subTest(ref=ref):
                result = self.run_step(
                    ghcr("404", "200"),
                    {"TRUSTED_REF": "true", "PR_NUMBER": "", "GITHUB_REF": ref},
                )
                self.assertEqual(result.prefix, "trusted/")
                self.assertEqual(result.ghcr, [])
                self.assertEqual(result.gh, [])

    def test_trusted_image_wins(self) -> None:
        for env in (PULL_REQUEST, CIFLOW_TAG):
            with self.subTest(ref=env["GITHUB_REF"]):
                result = self.run_step(ghcr("200", "200"), env)
                self.assertEqual(result.prefix, "trusted/")
                self.assertEqual(
                    result.ghcr, [f"{TRUSTED} token", f"{TRUSTED} manifest"]
                )
                self.assertEqual(result.gh, [])

    def test_pr_uses_legacy_image_missing_from_trusted(self) -> None:
        for env in (PULL_REQUEST, CIFLOW_TAG):
            for docker_changed in (False, True):
                with self.subTest(ref=env["GITHUB_REF"], docker_changed=docker_changed):
                    result = self.run_step(
                        ghcr("404", "200"), env, docker_changed=docker_changed
                    )
                    self.assertEqual(result.prefix, "")
                    self.assertEqual(
                        result.ghcr,
                        [
                            f"{TRUSTED} token",
                            f"{TRUSTED} manifest",
                            f"{LEGACY} token",
                            f"{LEGACY} manifest",
                        ],
                    )
                    self.assertEqual(result.gh, [])

    def test_non_pr_runs_do_not_look_for_legacy_image(self) -> None:
        for ref in (
            "refs/heads/viable/strict",
            "refs/heads/landchecks/test",
            "refs/heads/ciflow/trunk/123",
            "refs/tags/ciflow/trunk/" + "abcdef1234" * 4,
            "refs/tags/ciflow/trunk/123/extra",
        ):
            with self.subTest(ref=ref):
                result = self.run_step(
                    ghcr("404", "200"),
                    {"PR_NUMBER": "", "GITHUB_REF": ref, "GITHUB_BASE_REF": ""},
                )
                self.assertEqual(result.prefix, "trusted/")
                self.assert_legacy_not_probed(result)
                self.assertIn("unchanged since merge-base", result.stdout)

    def test_image_in_neither_registry_compares_with_merge_base(self) -> None:
        for docker_changed, expected in ((False, "trusted/"), (True, "")):
            with self.subTest(docker_changed=docker_changed):
                result = self.run_step(
                    ghcr("404", "404"), PULL_REQUEST, docker_changed=docker_changed
                )
                self.assertEqual(result.prefix, expected)
                self.assertEqual(len(result.gh), 1)
                self.assertIn("/compare/main...", result.gh[0])

    def test_failed_trusted_lookup_compares_with_merge_base(self) -> None:
        for name, overrides in (
            ("503", {f"{TRUSTED} manifest": {"code": "503"}}),
            ("429", {f"{TRUSTED} manifest": {"code": "429"}}),
            ("manifest timeout", {f"{TRUSTED} manifest": {"exit": 28}}),
            ("404 then timeout", {f"{TRUSTED} manifest": {"code": "404", "exit": 28}}),
            ("token error", {f"{TRUSTED} token": {"body": "", "exit": 22}}),
            ("no token", {f"{TRUSTED} token": {"body": "{}"}}),
            ("invalid token JSON", {f"{TRUSTED} token": {"body": "<html>"}}),
        ):
            for docker_changed, expected in ((False, "trusted/"), (True, "")):
                with self.subTest(failure=name, docker_changed=docker_changed):
                    result = self.run_step(
                        ghcr("404", "200", overrides),
                        PULL_REQUEST,
                        docker_changed=docker_changed,
                    )
                    self.assertEqual(result.prefix, expected)
                    self.assert_legacy_not_probed(result)
                    self.assertEqual(len(result.gh), 1)

    def test_failed_legacy_lookup_compares_with_merge_base(self) -> None:
        for name, overrides in (
            ("503", {f"{LEGACY} manifest": {"code": "503"}}),
            ("manifest timeout", {f"{LEGACY} manifest": {"exit": 28}}),
            ("token error", {f"{LEGACY} token": {"body": "", "exit": 22}}),
        ):
            for docker_changed, expected in ((False, "trusted/"), (True, "")):
                with self.subTest(failure=name, docker_changed=docker_changed):
                    result = self.run_step(
                        ghcr("404", "200", overrides),
                        PULL_REQUEST,
                        docker_changed=docker_changed,
                    )
                    self.assertEqual(result.prefix, expected)
                    self.assertEqual(len(result.gh), 1)

    def test_ciflow_tag_reads_base_from_pr(self) -> None:
        for base_ref, compared in (
            ("main", "main"),
            ("release/2.16", "release/2.16"),
            ("gh/user/1/base", "main"),
        ):
            with self.subTest(base_ref=base_ref):
                result = self.run_step(
                    ghcr("404", "404"), CIFLOW_TAG, base_ref=base_ref
                )
                self.assertEqual(result.prefix, "trusted/")
                self.assertEqual(result.gh[0], "repos/pytorch/pytorch/pulls/123")
                self.assertIn(f"/compare/{compared}...", result.gh[1])

    def test_failed_github_lookups_use_trusted(self) -> None:
        for name, env, base_ref, compare_fails in (
            ("base branch", CIFLOW_TAG, "", False),
            ("merge-base", PULL_REQUEST, "main", True),
        ):
            with self.subTest(lookup=name):
                result = self.run_step(
                    ghcr("404", "404"),
                    env,
                    docker_changed=True,
                    base_ref=base_ref,
                    compare_fails=compare_fails,
                )
                self.assertEqual(result.prefix, "trusted/")
                self.assertIn("::warning::", result.stdout)


if __name__ == "__main__":
    main()
