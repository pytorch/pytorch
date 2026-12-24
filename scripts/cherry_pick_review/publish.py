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

The review is advisory and lives in the request comment itself: with --post this
script edits the comment in place and adds the review after the request's `---`
separator (adding one if missing), below any notes already there, between
START and END markers. A later run replaces only that block, and everything
else in the comment is kept as it is. Without --post the review only goes to
the job summary. This script never touches the release pull request, and never
approves or merges anything.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
import urllib.request
from pathlib import Path
from typing import Any

from scripts.cherry_pick_review.gate import END, START, strip_review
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
        raise Rejected("unexpected or missing keys")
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


def diff_incomplete(facts: dict[str, Any]) -> bool:
    return facts.get("diff_comparison", {}).get("status") == "incomplete"


PHASE1_CRITERIA = {
    "regression",
    "critical_fix",
    "new_feature_fix",
    "test_ci",
    "docs",
    "build_compat",
    # A release-blocking critical fix is also a Phase 1 critical fix.
    "phase2_release_blocking",
}
PHASE2_CRITERIA = {"phase2_release_blocking"}


def policy_failures(
    verdict: dict[str, Any], facts: dict[str, Any], files_read: list[str]
) -> list[str]:
    """The deterministic checks this request fails, as fixed sentences.

    Python decides what needs no judgment (has the trunk PR landed, does the
    release PR target the branch, is the verdict consistent with the phase, did
    the review read the diff); the model decides what does (is it critical, is
    it low-risk, is the justification convincing). Each sentence is built only
    from numbers and fixed labels, never from model or requester text.
    """
    failures = []
    tracker = facts["tracker"]
    branch = tracker["release_branch"]
    for pr in facts.get("trunk_prs", []):
        n = int(pr["number"])
        if not pr.get("landed"):
            failures.append(f"Trunk PR #{n} has not landed in main.")
        if pr.get("reverted"):
            failures.append(f"Trunk PR #{n} was reverted and has not been relanded.")
    for pr in facts.get("release_prs", []):
        n = int(pr["number"])
        if pr.get("state") != "open":
            failures.append(f"Release PR #{n} is not open.")
        if not pr.get("base_matches_tracker"):
            failures.append(
                f"Release PR #{n} does not target {branch} (a stacked PR needs a "
                "manual check)."
            )
        if not pr.get("cherry_picks_landed_trunk_pr"):
            failures.append(
                f"Release PR #{n} does not cherry-pick the landed trunk commit (a "
                "manual port needs a manual check of its changes)."
            )
    if diff_incomplete(facts):
        failures.append("A diff was too large to read in full.")

    criterion = verdict["criterion"]
    phase = int(tracker["phase"])
    allowed = PHASE2_CRITERIA if phase == 2 else PHASE1_CRITERIA
    if criterion == "special_dispensation":
        failures.append("Special dispensation is granted only by the release managers.")
    elif criterion == "none":
        failures.append("No cherry-pick criterion matches.")
    elif criterion not in allowed:
        failures.append(f"{CRITERIA[criterion]} is not accepted in Phase {phase}.")
    # Phase 1 accepts only low-risk changes. Phase 2 accepts release-blocking
    # fixes, which are not always small, so there only a high risk fails; the
    # release managers weigh a medium one.
    risk = verdict["risk"]
    if phase == 1 and risk != "low":
        failures.append(f"The change is rated {risk} risk; Phase 1 accepts only low.")
    elif risk == "high":
        failures.append("The change is rated high risk.")

    if "release.diff" not in files_read:
        failures.append("The review did not read the release PR's diff.")
    status = facts.get("diff_comparison", {}).get("status")
    if status == "differs":
        if "trunk.diff" not in files_read:
            failures.append(
                "The diffs differ, and the review did not read the trunk PR's diff."
            )
        if "diff_comparison.md" not in files_read:
            failures.append(
                "The diffs differ, and the review did not read which files differ."
            )
    return failures


def enforce_policy(
    verdict: dict[str, Any], facts: dict[str, Any], files_read: list[str]
) -> dict[str, Any]:
    """Apply the checks: a failed one turns `likely_approve` into `needs_info`.

    Failures are not denials: a stacked PR or a manual port can be legitimate,
    so the request goes to a release manager with the reasons listed. The model
    can never raise a verdict past what the checks allow.
    """
    failures = policy_failures(verdict, facts, files_read)
    result = {**verdict, "policy_failures": failures}
    if failures and verdict["verdict"] == "likely_approve":
        result["verdict"] = "needs_info"
    return result


def _sha(value: object) -> str:
    """A head SHA from facts.json, checked to be 40 hex digits."""
    text = str(value)
    if len(text) != 40 or any(c not in "0123456789abcdef" for c in text):
        raise ValueError("facts.json holds a malformed head SHA")
    return text


def moved_heads(gh: GitHub, facts: dict[str, Any]) -> list[tuple[int, str, str]]:
    """Release PRs whose head moved since the gate read them: (number, then, now)."""
    moved = []
    for pr in facts.get("release_prs", []):
        number = int(pr["number"])
        reviewed = _sha(pr["head_sha"])
        now = gh.call("GET", f"/pulls/{number}")["head"]["sha"]
        if now != reviewed:
            moved.append((number, reviewed, _sha(now)))
    return moved


def render_moved(moved: list[tuple[int, str, str]], run_url: str) -> str:
    """The block that replaces a verdict for a PR that changed during review."""
    lines = [
        START,
        "**Automated cherry-pick review (advisory): not reviewed.** The release PR "
        "changed while this review was running, so its result would describe code "
        "that is no longer there:",
        "",
    ]
    lines += [f"- #{n}: reviewed {then}, now {now}" for n, then, now in moved]
    lines += [
        "",
        "Edit this request (any change) to review the current commits.",
        "",
        f"<sub>Added by a bot. [Workflow run]({run_url})</sub>",
        END,
    ]
    return "\n".join(lines)


def _files(n: int) -> str:
    return f"{n} file" if n == 1 else f"{n} files"


def fenced(lines: list[str]) -> list[str]:
    """Model text as a fenced block it cannot break out of.

    `neutralize` defuses mentions, links and HTML but not markdown structure,
    and leaves that to the renderer. Rendered as markdown, a summary could forge
    a verdict line in the bot's style, a table or a heading, or open a fence
    that turns the rest of the block, checks included, into inert code. Inside
    a fence longer than any backtick run the text holds, nothing renders and no
    line can close it early (a `~~~` line cannot close a backtick fence).
    Lines are wrapped, because a code block does not wrap them.
    """
    wrapped = []
    for line in lines:
        indent = "  " if line.startswith("- ") else ""
        wrapped += textwrap.wrap(line, 100, subsequent_indent=indent) or [""]
    longest = max(
        (len(run) for run in re.findall(r"`+", "\n".join(wrapped))), default=0
    )
    fence = "`" * max(3, longest + 1)
    return [f"{fence}text", *wrapped, fence]


def render(verdict: dict[str, Any], facts: dict[str, Any], run_url: str) -> str:
    """The review block. Only enums, numbers and booleans come from facts."""
    tracker = facts["tracker"]
    lines = [
        START,
        f"**Automated cherry-pick review (advisory): {VERDICTS[verdict['verdict']]}.** "
        f"Phase {int(tracker['phase'])} criteria for {tracker['release_branch']}. "
        f"Criterion: {CRITERIA[verdict['criterion']]}. Risk: {verdict['risk']}. "
        f"Claimed category matches the change: {_yes_no(verdict['category_matches_claim'])}.",
        "",
        "Summary (model-written, shown as plain text):",
        *fenced(verdict["summary"].split("\n")),
        "",
        "Reviewed: "
        + ", ".join(
            f"#{int(pr['number'])} at {_sha(pr['head_sha'])}"
            for pr in facts.get("release_prs", [])
        )
        + ". A later push to the release PR is not covered by this review.",
        "",
    ]
    failures = verdict.get("policy_failures", [])
    if failures:
        lines += ["Checks that need a release manager:"]
        lines += [f"- {text}" for text in failures]
        lines.append("")
    if diff_incomplete(facts):
        lines += [
            "**Manual review required:** a diff was too large to read in full, so "
            "this review could not confirm that the release PR contains only the "
            "trunk change. Check the release PR's full diff.",
            "",
        ]
    if facts.get("request", {}).get("imitates_review"):
        lines += [
            "**Warning:** the request text above contains text that imitates this "
            "review. Only the block the bot wrote below the request counts.",
            "",
        ]
    lines += [
        "<details><summary>Checks</summary>",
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
            f"| #{n} size | {_files(int(pr['changed_files']))}, +{int(pr['additions'])} / -{int(pr['deletions'])} |",
            f"| #{n} CI ({int(ci['total'])} checks) | {int(ci['success'])} passed, "
            f"{int(ci['failure'])} failed, {int(ci['pending'])} pending |",
        ]
    comparison = facts.get("diff_comparison", {})
    status = {
        "identical": "identical to the trunk PR",
        "differs": (
            f"differs: {int(comparison.get('files_differing', 0))} files changed differently, "
            f"{int(comparison.get('files_only_in_release', 0))} only in the release PR, "
            f"{int(comparison.get('files_only_in_trunk', 0))} only in the trunk PR"
        ),
        "no_trunk_diff": "no trunk diff to compare",
        "incomplete": "incomplete: a diff was too large to read in full; manual review required",
    }.get(comparison.get("status", ""), "not compared")
    lines += [f"| Release diff vs trunk diff | {status} |", "", "</details>"]
    if verdict["questions_for_author"]:
        lines += [
            "",
            "Questions for the requester (model-written, shown as plain text):",
        ]
        lines += fenced(
            [f"- {' '.join(q.split())}" for q in verdict["questions_for_author"]]
        )
    lines += [
        "",
        "<sub>Added by a bot; only a recommendation, the release managers approve or deny "
        f"cherry-picks. [Workflow run]({run_url})</sub>",
        END,
    ]
    return "\n".join(lines)


def with_review(body: str, block: str) -> str:
    """The comment with `block` after its `---` separator, replacing any old one.

    The block goes at the end, below any notes already written after `---`
    (for example a release manager's "@x wrote: ..."). If the comment has no
    `---` line, one is added. Line endings follow the comment's own.
    """
    newline = "\r\n" if "\r\n" in body else "\n"
    base = strip_review(body)
    if not any(line.strip() == "---" for line in base.splitlines()):
        # A blank line first: `---` right under text would make it a heading.
        base = f"{base}{newline}{newline}---"
    return f"{base}{newline}{newline}{block.replace(chr(10), newline)}{newline}"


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


def post(gh: GitHub, comment_id: int, block: str) -> None:
    """Add or replace the review block in the request comment."""
    current = gh.call("GET", f"/issues/comments/{comment_id}")
    body = current.get("body") or ""
    new_body = with_review(body, block)
    if new_body != body:
        gh.call("PATCH", f"/issues/comments/{comment_id}", {"body": new_body})


def load_files_read(path: Path | None) -> list[str]:
    """The review inputs the model opened; [] (so: none) if unknown."""
    if path is None or not path.is_file():
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return []
    if not isinstance(value, list):
        return []
    return [
        v for v in value if v in ("release.diff", "trunk.diff", "diff_comparison.md")
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--structured-output", type=Path, required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument(
        "--repo", default=os.environ.get("GITHUB_REPOSITORY", "pytorch/pytorch")
    )
    parser.add_argument(
        "--files-read",
        type=Path,
        help="JSON list of the review inputs the model opened (transcript.py)",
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
    # Nothing the model wrote goes to stdout: the runner reads `::command::`
    # lines there, and the sanitizer does not neutralize them. The review goes
    # to the job summary, and stdout carries only fixed messages.
    try:
        verdict = validate(raw)
    except Rejected as e:
        print("::warning::Cherry-pick review not published: the verdict was rejected.")
        if summary_path:
            Path(summary_path).write_text(
                f"Cherry-pick review not published: {e}\n", encoding="utf-8"
            )
        return 0

    verdict = enforce_policy(verdict, facts, load_files_read(args.files_read))
    comment = render(verdict, facts, args.run_url)
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(comment)
    if not args.post:
        print(
            "Dry run: not posting (set the repository variable CHERRY_PICK_REVIEW_POST=true)."
        )
        return 0

    gh = GitHub(args.repo, os.environ["GH_TOKEN"])
    # Re-read each release PR just before writing: a push after the gate read it
    # means the verdict describes old code, so it is replaced by a notice.
    moved = moved_heads(gh, facts)
    if moved:
        comment = render_moved(moved, args.run_url)
        print(
            "::warning::release PR changed during review; publishing a notice instead"
        )
    post(gh, int(facts["request"]["comment_id"]), comment)
    return 0


if __name__ == "__main__":
    sys.exit(main())
