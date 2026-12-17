#!/usr/bin/env python3
"""Validate the model's cherry-pick verdict and publish it.

The verdict comes from a model that read untrusted text (the request, PR
descriptions, diffs), so nothing it returns is trusted:

  * every enum is checked against the allowed values, and unknown keys are
    rejected;
  * the free text (`summary`, `questions_for_author`) goes through the hardened
    PR review's `neutralize`, which caps it, drops non-ASCII codepoints and
    defuses @mentions, #references, links, images and HTML, and through its
    encoded-blob check;
  * everything else in the comment comes from facts.json, which the gate
    computed, and only its numbers, booleans and fixed enums are rendered.

The comment is advisory: a reply on the release tracker issue, next to the
request. This script never touches the release pull request, and never approves
or merges anything. With --post it creates the reply, or updates it when the
request is edited; without it the reply only goes to the job summary.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from scripts.pr_review.extract_verdict import (
    check_no_encoded_blob,
    check_value_charset,
    neutralize,
    Rejected,
)


VERDICTS = {
    "likely_approve": "Likely meets the criteria",
    "needs_info": "Needs more information",
    "likely_deny": "Likely does not meet the criteria",
}
CRITERIA = {
    "regression": "Phase 1: fix to a regression against the previous minor release",
    "critical_fix": "Phase 1: critical fix (silent correctness, BC, crash, deadlock or memory leak)",
    "new_feature_fix": "Phase 1: critical fix to a feature new in the previous minor release",
    "test_ci": "Phase 1: test or CI fix",
    "docs": "Phase 1: documentation improvement",
    "build_compat": "Phase 1: compiler or third-party library compatibility fix",
    "special_dispensation": "Special dispensation (release managers only)",
    "phase2_release_blocking": "Phase 2: release-blocking critical fix",
    "none": "No criterion matches",
}
RISKS = {"low", "medium", "high"}
REQUIRED = {
    "verdict",
    "criterion",
    "risk",
    "category_matches_claim",
    "summary",
    "questions_for_author",
}
MAX_SUMMARY = 900
MAX_QUESTION = 300
MAX_QUESTIONS = 3
MAX_STRUCTURED_BYTES = 64 * 1024

MARKER = "<!-- cherry-pick-review tracker={tracker} comment={comment} -->"
# GITHUB_TOKEN posts as this account. Only its comments are updated in place, so
# a person who copies the marker into a comment cannot have it overwritten.
BOT_LOGIN = "github-actions[bot]"


def validate(raw: str) -> dict[str, Any]:
    """Return the publishable verdict or raise Rejected."""
    if len(raw.encode("utf-8")) > MAX_STRUCTURED_BYTES:
        raise Rejected("structured output is too large")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise Rejected(f"structured output is not JSON: {e.msg}") from None
    if not isinstance(obj, dict):
        raise Rejected("structured output is not an object")
    if set(obj) != REQUIRED:
        raise Rejected(f"unexpected keys: {sorted(set(obj) ^ REQUIRED)[:5]}")
    if obj["verdict"] not in VERDICTS:
        raise Rejected("verdict is not an allowed value")
    if obj["criterion"] not in CRITERIA:
        raise Rejected("criterion is not an allowed value")
    if obj["risk"] not in RISKS:
        raise Rejected("risk is not an allowed value")
    if not isinstance(obj["category_matches_claim"], bool):
        raise Rejected("category_matches_claim is not a boolean")
    if not isinstance(obj["summary"], str):
        raise Rejected("summary is not a string")
    questions = obj["questions_for_author"]
    if not isinstance(questions, list) or not all(
        isinstance(q, str) for q in questions
    ):
        raise Rejected("questions_for_author is not a list of strings")

    summary = neutralize(obj["summary"], cap=MAX_SUMMARY).strip()
    if not summary:
        raise Rejected("summary is empty after neutralization")
    cleaned = [
        neutralize(q, cap=MAX_QUESTION).strip() for q in questions[:MAX_QUESTIONS]
    ]
    cleaned = [q for q in cleaned if q]
    for text in [summary, *cleaned]:
        check_no_encoded_blob(text, "verdict text")
    result = {
        "verdict": obj["verdict"],
        "criterion": obj["criterion"],
        "risk": obj["risk"],
        "category_matches_claim": obj["category_matches_claim"],
        "summary": summary,
        "questions_for_author": cleaned,
    }
    check_value_charset(result, "verdict")
    return result


def _yes_no(value: object) -> str:
    return "yes" if value is True else "no" if value is False else "unknown"


def render(verdict: dict[str, Any], facts: dict[str, Any], run_url: str) -> str:
    """The advisory comment. Only enums, numbers and booleans come from facts."""
    tracker = facts["tracker"]
    request_id = int(facts["request"]["comment_id"])
    release_prs = ", ".join(
        f"#{int(pr['number'])}" for pr in facts.get("release_prs", [])
    )
    lines = [
        MARKER.format(
            tracker=int(tracker["number"]), comment=int(facts["request"]["comment_id"])
        ),
        "## Automated cherry-pick review (advisory)",
        "",
        f"Review of [this request](#issuecomment-{request_id}) "
        f"(release PR {release_prs}).",
        "",
        f"**{VERDICTS[verdict['verdict']]}**, judged against the Phase {int(tracker['phase'])} "
        f"cherry-pick criteria for {tracker['release_branch']}.",
        "",
        f"- Criterion: {CRITERIA[verdict['criterion']]}",
        f"- Claimed category matches the change: {_yes_no(verdict['category_matches_claim'])}",
        f"- Risk: {verdict['risk']}",
        "",
        verdict["summary"],
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for pr in facts.get("trunk_prs", []):
        n = int(pr["number"])
        lines.append(f"| Trunk PR #{n} landed in main | {_yes_no(pr['landed'])} |")
        lines.append(f"| Trunk PR #{n} reverted | {_yes_no(pr['reverted'])} |")
    for pr in facts.get("release_prs", []):
        n = int(pr["number"])
        ci = pr["ci"]
        lines += [
            f"| #{n} targets {tracker['release_branch']} | {_yes_no(pr['base_matches_tracker'])} |",
            f"| #{n} cherry-picks the landed trunk PR | {_yes_no(pr['cherry_picks_landed_trunk_pr'])} |",
            f"| #{n} size | {int(pr['changed_files'])} files, +{int(pr['additions'])} / -{int(pr['deletions'])} |",
            f"| #{n} CI ({int(ci['total'])} checks) | {int(ci['success'])} passed, "
            f"{int(ci['failure'])} failed, {int(ci['pending'])} pending |",
        ]
    comparison = facts.get("diff_comparison", {})
    status = {
        "identical": "identical to the trunk PR",
        "differs": (
            f"differs: {len(comparison.get('files_differing', []))} files changed differently, "
            f"{len(comparison.get('files_only_in_release', []))} only in the release PR, "
            f"{len(comparison.get('files_only_in_trunk', []))} only in the trunk PR"
        ),
        "no_trunk_diff": "no trunk diff to compare",
    }.get(comparison.get("status", ""), "not compared")
    lines.append(f"| Release diff vs trunk diff | {status} |")
    if verdict["questions_for_author"]:
        lines += ["", "Questions for the requester:"]
        lines += [f"- {q}" for q in verdict["questions_for_author"]]
    lines += [
        "",
        "<sub>This review is generated by a bot and is only a recommendation; the release "
        f"managers approve or deny cherry-picks. [Workflow run]({run_url})</sub>",
    ]
    return "\n".join(lines) + "\n"


class GitHub:
    def __init__(self, repo: str, token: str) -> None:
        self.repo = repo
        self.token = token

    def call(self, method: str, path: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}{path}",
            data=data,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
        return json.loads(raw) if raw else None


def post(gh: GitHub, issue: int, comment: str, marker: str) -> None:
    """Create the reply on the tracker, or update the one for this request."""
    existing = None
    page = 1
    while existing is None:
        batch = gh.call("GET", f"/issues/{issue}/comments?per_page=100&page={page}")
        if not batch:
            break
        existing = next(
            (
                c
                for c in batch
                if marker in (c.get("body") or "")
                and c.get("user", {}).get("login") == BOT_LOGIN
            ),
            None,
        )
        page += 1
    if existing:
        gh.call("PATCH", f"/issues/comments/{existing['id']}", {"body": comment})
    else:
        gh.call("POST", f"/issues/{issue}/comments", {"body": comment})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--structured-output", type=Path, required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument(
        "--repo", default=os.environ.get("GITHUB_REPOSITORY", "pytorch/pytorch")
    )
    parser.add_argument("--post", action="store_true")
    args = parser.parse_args(argv)

    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    raw = (
        args.structured_output.read_text(encoding="utf-8")
        if args.structured_output.is_file()
        else ""
    )
    try:
        verdict = validate(raw)
    except Rejected as e:
        message = f"Cherry-pick review not published: {e}"
        print(f"::warning::{message}")
        if summary_path:
            Path(summary_path).write_text(message + "\n", encoding="utf-8")
        return 0

    comment = render(verdict, facts, args.run_url)
    print(comment)
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(comment)
    if not args.post:
        print(
            "Dry run: not posting (set the repository variable CHERRY_PICK_REVIEW_POST=true)."
        )
        return 0

    gh = GitHub(args.repo, os.environ["GH_TOKEN"])
    marker = MARKER.format(
        tracker=int(facts["tracker"]["number"]),
        comment=int(facts["request"]["comment_id"]),
    )
    post(gh, int(facts["tracker"]["number"]), comment, marker)
    return 0


if __name__ == "__main__":
    sys.exit(main())
