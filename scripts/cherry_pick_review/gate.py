#!/usr/bin/env python3
"""Collect the facts for the automated review of one cherry-pick request.

A cherry-pick request is a comment on a release tracker issue (labelled
`release tracker`) in the template the tracker asks for:

    Link to landed trunk PR (if applicable):
    * https://github.com/pytorch/pytorch/pull/<trunk>

    Link to release branch PR:
    * https://github.com/pytorch/pytorch/pull/<release>

    Criteria Category:
    * <category and justification>

This script runs from the default branch and executes no pull-request content.
It reads the comment, the tracker, the PRs and the issues they link through the
REST API, checks what can be checked without judgment (is the trunk PR landed
and not reverted, does the release PR target the tracker's branch, is it a
clean cherry-pick of the trunk PR, what does its CI say) and writes everything
under --out for the model and the publisher:

    facts.json          computed facts only: booleans, counts, numbers, states,
                        validated SHAs and repo-defined label names. No text a
                        requester, PR author or issue reporter wrote (titles,
                        logins, branch names, file paths) goes in here.
    request.md          the request comment and who posted it (untrusted text)
    trunk_pr_<n>.md     title, author and body of each trunk PR (untrusted)
    release_pr_<n>.md   title, author, base branch and body of each release PR
                        (untrusted)
    issue_<n>.md        title, labels and body of each linked issue (untrusted)
    diff_comparison.md  the file paths behind the diff comparison (untrusted)
    trunk.diff          the trunk PRs' diffs (untrusted)
    release.diff        the release PRs' diffs (untrusted)

Two kinds of request are not reviewed; the gate records `skip` and the
workflow stops:
  - release-branch-only changes;
  - a revert on the release branch of a trunk PR that was reverted on main,
    when the gate can verify it (see `verified_trunk_revert`): the release
    branch then only follows main, and there is nothing to judge.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar


T = TypeVar("T")


API = "https://api.github.com"
TRACKER_LABEL = "release tracker"
# Applied to the tracker by a release manager when Phase 2 starts. A label rather
# than a date parsed from the tracker body: the body writes dates day-first and
# its wording changes between releases.
PHASE2_LABEL = "cherry-pick phase 2"

MAX_BODY = 20_000
MAX_ISSUE_BODY = 6_000
MAX_DIFF = 400_000
MAX_ISSUES = 8
MAX_PRS = 5
MAX_TRAILERS = 10
# Who may trigger a review. pytorchbot, which posts most requests for
# `@pytorchbot cherry-pick`, is a MEMBER; CONTRIBUTOR (has a merged commit)
# admits outside requesters while keeping drive-by accounts from spending model
# runs. The workflow checks the same list before starting a runner.
TRUSTED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR", "CONTRIBUTOR"}

_TRACKER_TITLE = re.compile(r"\[v\.?(\d+)\.(\d+)\.(\d+)\]")
# The request template's three headings, matched at the start of a line (after
# list or emphasis markup) by a line-by-line parser rather than a regex over the
# whole comment, which could backtrack badly on malformed input.
_HEADINGS = {
    "link to landed trunk pr": "trunk",
    "link to release branch pr": "release",
    "criteria category": "category",
}
_HEADING_MARKUP = "*#>_ \t"
_PR_REF = re.compile(
    r"(?:https?://github\.com/pytorch/pytorch/pull/|(?<![\w/#])#)(\d+)", re.I
)
_ISSUE_URL = re.compile(r"https?://github\.com/pytorch/pytorch/issues/(\d+)", re.I)
_CLOSING_REF = re.compile(
    r"\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\b[:\s]+"
    r"(?:https?://github\.com/pytorch/pytorch/issues/|#)(\d+)",
    re.I,
)
_RELEASE_ONLY = re.compile(r"release[\s_-]*(?:branch[\s_-]*)?(?:only|specific)", re.I)
_CHERRY_PICK_TRAILER = re.compile(r"\(cherry picked from commit ([0-9a-f]{7,40})\)")
# The trailer pytorchmergebot writes on every commit it lands on main. Only this
# line identifies the PR a commit landed; other PR references in a message (a
# ghstack stack list, "see #123") do not.
_PR_RESOLVED = "Pull Request resolved: https://github.com/pytorch/pytorch/pull/"
_SHA = re.compile(r"^[0-9a-f]{40}$")
# Lines in a revert commit's message: `git revert` writes the first, and the
# `@pytorchbot cherry-pick` revert path adds the second naming the revert on
# main (a manual `git cherry-pick -x` of that revert adds the trailer above).
_REVERTS = "This reverts commit "
_REVERTED_ON_MAIN = "Reverted on main by "
MAX_COMMIT_MESSAGE = 20_000

# The publisher writes its review into the request comment between these
# markers. The gate reads the request without it, so a re-review never takes
# the previous verdict for part of the request.
START = "<!-- cherry-pick-review:start -->"
END = "<!-- cherry-pick-review:end -->"


# ---------------------------------------------------------------------------
# Pure helpers (unit tested)
# ---------------------------------------------------------------------------


def _review_spans(body: str) -> list[tuple[int, int]]:
    """Start and end offsets of each START...END block, in one linear scan."""
    spans = []
    i = 0
    while (start := body.find(START, i)) != -1:
        end = body.find(END, start + len(START))
        if end == -1:
            break  # no END after this START means none after a later one either
        spans.append((start, end + len(END)))
        i = end + len(END)
    return spans


def strip_review(body: str) -> str:
    """The comment without the bot's review block(s)."""
    parts = []
    i = 0
    for start, end in _review_spans(body):
        parts.append(body[i:start])
        i = end
    parts.append(body[i:])
    return "".join(parts).rstrip()


def review_block(body: str) -> str:
    """The bot's review block in the comment, or "" if there is none."""
    spans = _review_spans(body)
    return body[spans[0][0] : spans[0][1]] if spans else ""


def resolved_prs(message: str) -> set[int]:
    """PRs named on `Pull Request resolved:` lines of a landed commit message."""
    prs = set()
    for line in message[:MAX_COMMIT_MESSAGE].splitlines():
        line = line.strip()
        if line.startswith(_PR_RESOLVED):
            number = line[len(_PR_RESOLVED) :].rstrip("/")
            if number.isdigit():
                prs.add(int(number))
    return prs


def _sha_line(line: str, prefix: str) -> str | None:
    """The full SHA after `prefix` on `line`, e.g. `This reverts commit <sha>.`"""
    if not line.startswith(prefix):
        return None
    sha = line[len(prefix) :].rstrip(".")
    return sha if _SHA.match(sha) else None


def revert_trailers(message: str) -> tuple[list[str], list[str]]:
    """The commits a revert commit undoes, and the reverts on main it copies.

    Parsed line by line; only full SHAs count. The second list comes from
    `Reverted on main by <sha>.` and `(cherry picked from commit <sha>)`.
    """
    reverted, on_main = [], []
    for line in message[:MAX_COMMIT_MESSAGE].splitlines():
        line = line.strip()
        if sha := _sha_line(line, _REVERTS):
            reverted.append(sha)
        elif sha := _sha_line(line, _REVERTED_ON_MAIN):
            on_main.append(sha)
        elif (m := _CHERRY_PICK_TRAILER.fullmatch(line)) and _SHA.match(m.group(1)):
            on_main.append(m.group(1))
    return _unique(reverted), _unique(on_main)


def edit_changes_nothing(previous: str, current: str) -> bool:
    """An edit that changed neither the request nor the bot's block.

    An edit that changed only the block (someone rewrote the verdict) is NOT
    nothing: reviewing again puts the bot's own verdict back.
    """
    return strip_review(previous) == strip_review(current) and review_block(
        previous
    ) == review_block(current)


_IMITATION = re.compile(r"cherry-pick-review|automated cherry-pick review", re.I)


def imitates_review(request_text: str) -> bool:
    """The request (outside the bot's block) contains text that looks like it."""
    return bool(_IMITATION.search(request_text))


def parse_request(body: str) -> dict[str, Any] | None:
    """Split a request comment into its three template fields.

    Reads the comment line by line, after capping it at MAX_BODY: a line that
    starts with a template heading opens that field (text after the heading's
    colon belongs to it), and every other line belongs to the field opened last.
    Returns None when the comment is not a request (no release-branch field).
    """
    fields: dict[str, list[str]] = {}
    current = None
    body = body[:MAX_BODY]
    for line in body.splitlines():
        heading = line.lstrip(_HEADING_MARKUP)
        lowered = heading.lower()
        key = next((v for k, v in _HEADINGS.items() if lowered.startswith(k)), None)
        if key is not None and key not in fields:
            current = key
            _, _, rest = heading.partition(":")
            fields[current] = [rest]
        elif current is not None:
            fields[current].append(line)
    if "release" not in fields:
        return None

    def prs(key: str) -> list[int]:
        text = "\n".join(fields.get(key, []))
        return _unique(int(n) for n in _PR_REF.findall(text))[:MAX_PRS]

    return {
        "trunk_prs": prs("trunk"),
        "release_prs": prs("release"),
        "category": "\n".join(fields.get("category", [])).strip(),
        "issue_refs": _unique(int(n) for n in _ISSUE_URL.findall(body)),
    }


def is_release_only(request: dict[str, Any]) -> bool:
    """A release-branch-only change: no trunk PR, or a release-only category."""
    first_line = request["category"].lstrip("*- \t\n").split("\n", 1)[0]
    if _RELEASE_ONLY.search(first_line):
        return True
    return not request["trunk_prs"]


def linked_issues(text: str) -> list[int]:
    """Issues a PR body closes (`Fixes #123`) or links by URL."""
    return _unique(
        [int(n) for n in _CLOSING_REF.findall(text)]
        + [int(n) for n in _ISSUE_URL.findall(text)]
    )


def parse_diff(diff_text: str) -> dict[str, list[str]]:
    """Map each file in a unified diff to its changed lines, in order.

    Keeps the `+`/`-` lines in the order they appear, so reordered changes do
    not compare equal, and drops the hunk headers, so the same change at other
    line numbers, or split into hunks differently because the surrounding lines
    differ on the release branch, compares equal. `+++`/`---` are file headers
    only before a file's first hunk; after it they are changed lines whose text
    starts with `++` or `--`.
    """
    files: dict[str, list[str]] = {}
    current: list[str] | None = None
    in_header = False
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            path = line.rsplit(" b/", 1)[-1]
            current = files.setdefault(path, [])
            in_header = True
        elif current is None:
            continue
        elif line.startswith("@@"):
            in_header = False
        elif in_header:
            continue
        elif line.startswith(("+", "-")):
            current.append(line)
    return files


def diff_is_complete(diff_text: str, truncated: bool, changed_files: int) -> bool:
    """Whether `diff_text` holds the whole change.

    False when the diff was cut at MAX_DIFF or GitHub refused to produce it
    (`truncated`), or when it names fewer files than the PRs report changing:
    a cut that happens to fall on a file boundary still drops whole files.
    """
    return not truncated and len(parse_diff(diff_text)) >= changed_files


def compare_diffs(
    trunk_diff: str, release_diff: str, complete: bool = True
) -> dict[str, Any]:
    """Whether the release PRs change exactly what the trunk PRs changed.

    Compares the added and removed lines file by file, ignoring hunk positions,
    which differ between main and the release branch. When either diff is not
    complete the result is `incomplete`, never `identical`: the part that was
    not read may be exactly where the release PR differs.
    """
    trunk = parse_diff(trunk_diff)
    release = parse_diff(release_diff)
    only_release = sorted(set(release) - set(trunk))
    only_trunk = sorted(set(trunk) - set(release))
    differing = sorted(p for p in set(trunk) & set(release) if trunk[p] != release[p])
    if not complete:
        status = "incomplete"
    elif not trunk_diff.strip():
        status = "no_trunk_diff"
    elif not (only_release or only_trunk or differing):
        status = "identical"
    else:
        status = "differs"
    return {
        "status": status,
        "files_only_in_release": only_release[:50],
        "files_only_in_trunk": only_trunk[:50],
        "files_differing": differing[:50],
    }


def comparison_facts(comparison: dict[str, Any]) -> dict[str, Any]:
    """The comparison without file paths, which a PR author chooses."""
    return {
        "status": comparison["status"],
        "files_only_in_release": len(comparison["files_only_in_release"]),
        "files_only_in_trunk": len(comparison["files_only_in_trunk"]),
        "files_differing": len(comparison["files_differing"]),
    }


def comparison_markdown(comparison: dict[str, Any]) -> str:
    lines = [f"# Diff comparison: {comparison['status']}", ""]
    for key, title in (
        ("files_differing", "Files changed differently"),
        ("files_only_in_release", "Files only in the release PRs"),
        ("files_only_in_trunk", "Files only in the trunk PRs"),
    ):
        lines.append(f"## {title}")
        lines += [f"- `{path}`" for path in comparison[key]] or ["- none"]
        lines.append("")
    return "\n".join(lines)


def land_events(events: list[dict[str, Any]]) -> tuple[list[str], bool]:
    """The commits that closed the PR, oldest first, and whether it was
    reopened after the last of them.

    pytorchmergebot lands a PR by pushing its commit to main, which closes the
    PR with that commit (a `closed` event carrying `commit_id`); a revert,
    including one made as part of a stack, reopens it (trymerge's
    `gh_update_pr_state`). Comments cannot tell these apart: the bot posts
    "Merge started" at the start of every attempt, including ones that fail,
    and a stacked revert is worded differently. The caller still confirms the
    last commit on main.
    """
    lands: list[str] = []
    reopened = False
    for event in events:
        if event.get("event") == "closed" and event.get("commit_id"):
            lands.append(str(event["commit_id"]))
            reopened = False
        elif event.get("event") == "reopened" and lands:
            reopened = True
    return lands, reopened


def tracker_release(title: str) -> dict[str, str] | None:
    match = _TRACKER_TITLE.search(title)
    if not match:
        return None
    major, minor, patch = (int(g) for g in match.groups())
    return {
        "version": f"{major}.{minor}.{patch}",
        "release_branch": f"release/{major}.{minor}",
        "previous_minor": f"{major}.{minor - 1}" if minor > 0 else "",
    }


def ci_summary(check_runs: list[dict[str, Any]], total: int) -> dict[str, int]:
    counts = {"total": total, "success": 0, "failure": 0, "pending": 0, "other": 0}
    for run in check_runs:
        if run.get("status") != "completed":
            counts["pending"] += 1
        elif run.get("conclusion") in ("success", "neutral", "skipped"):
            counts["success"] += 1
        elif run.get("conclusion") in ("failure", "timed_out", "startup_failure"):
            counts["failure"] += 1
        else:
            counts["other"] += 1
    return counts


def _unique(values: Iterable[T]) -> list[T]:
    seen: list[T] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


# ---------------------------------------------------------------------------
# GitHub access
# ---------------------------------------------------------------------------


class GitHub:
    def __init__(self, repo: str, token: str) -> None:
        self.repo = repo
        self.token = token

    def _request(self, path: str, accept: str = "application/vnd.github+json"):
        url = path if path.startswith("https://") else f"{API}/repos/{self.repo}{path}"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": accept,
                "Authorization": f"Bearer {self.token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()

    def json(self, path: str) -> Any:
        return json.loads(self._request(path))

    def comments(self, number: int, max_pages: int = 5) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            batch = self.json(f"/issues/{number}/comments?per_page=100&page={page}")
            result += batch
            if len(batch) < 100:
                break
        return result

    def events(self, number: int, max_pages: int = 10) -> list[dict[str, Any]]:
        """The issue's events, oldest first."""
        result: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            batch = self.json(f"/issues/{number}/events?per_page=100&page={page}")
            result += batch
            if len(batch) < 100:
                break
        return result

    def check_runs(self, sha: str, max_pages: int = 10) -> dict[str, Any]:
        runs: list[dict[str, Any]] = []
        total = 0
        for page in range(1, max_pages + 1):
            batch = self.json(f"/commits/{sha}/check-runs?per_page=100&page={page}")
            total = batch.get("total_count", 0)
            runs += batch.get("check_runs", [])
            if len(runs) >= total or not batch.get("check_runs"):
                break
        return {"check_runs": runs, "total_count": total}

    def diff(self, number: int) -> tuple[str, bool]:
        """The PR's diff, capped at MAX_DIFF, and whether it was cut short.

        GitHub refuses to render a diff above its own limits (HTTP 406); that
        is reported as truncated with no text rather than failing the run.
        """
        return self._diff(f"/pulls/{number}")

    def _diff(self, path: str) -> tuple[str, bool]:
        try:
            raw = self._request(path, accept="application/vnd.github.v3.diff")
        except urllib.error.HTTPError as e:
            if e.code in (406, 422):
                e.close()
                return "", True
            raise
        return raw[:MAX_DIFF].decode("utf-8", "replace"), len(raw) > MAX_DIFF

    def commit_diff(self, sha: str) -> tuple[str, bool]:
        """A commit's diff, capped at MAX_DIFF, and whether it was cut short."""
        return self._diff(f"/commits/{sha}")

    def is_on_main(self, sha: str) -> bool:
        try:
            status = self.json(f"/compare/main...{sha}").get("status")
        except urllib.error.HTTPError:
            return False
        return status in ("behind", "identical")


def verified_trunk_revert(
    gh: GitHub, request: dict[str, Any], release_branch: str
) -> bool:
    """The request reverts, on the release branch, a trunk PR reverted on main.

    `@pytorchbot cherry-pick` makes such a request when the trunk PR landed
    before the branch cut and was later reverted on main (category "Cherry-pick
    revert - ..."). There is nothing to judge: the release branch follows main.
    The request text is not trusted to say so. All of these must hold, or the
    request is reviewed like any other:
      - one trunk PR and one release PR, the release PR on the tracker's branch
        and made of a single commit;
      - that commit says it reverts commit L and copies the revert R on main;
      - L and R are on main, R's message says it reverts L, and L is the commit
        that landed the trunk PR (its `Pull Request resolved:` line);
      - both diffs are complete and the release PR changes exactly the lines R
        changed.
    The commit messages only name L and R; what decides is main's history and
    the diff, which the requester cannot change.
    """
    if len(request["trunk_prs"]) != 1 or len(request["release_prs"]) != 1:
        return False
    trunk, number = request["trunk_prs"][0], request["release_prs"][0]
    pr = gh.json(f"/pulls/{number}")
    if pr["base"]["ref"] != release_branch:
        return False
    commits = gh.json(f"/pulls/{number}/commits?per_page=100")
    if len(commits) != 1:
        return False
    reverted, on_main = revert_trailers(commits[0]["commit"]["message"])
    if len(reverted) != 1 or len(on_main) != 1:
        return False
    landed, revert = reverted[0], on_main[0]
    if not (gh.is_on_main(revert) and gh.is_on_main(landed)):
        return False
    revert_commit = gh.json(f"/commits/{revert}")
    if revert_trailers(revert_commit["commit"]["message"])[0] != [landed]:
        return False
    if trunk not in resolved_prs(gh.json(f"/commits/{landed}")["commit"]["message"]):
        return False
    release_diff, cut = gh.diff(number)
    main_diff, main_cut = gh.commit_diff(revert)
    if not (
        diff_is_complete(release_diff, cut, pr["changed_files"])
        and diff_is_complete(main_diff, main_cut, len(revert_commit.get("files", [])))
    ):
        return False
    return compare_diffs(main_diff, release_diff)["status"] == "identical"


def land_state(gh: GitHub, number: int, state: str) -> tuple[str, str]:
    """The commit that has the trunk PR landed on main ("" if none), and
    `never`, `reverted` or `relanded`.

    Labels cannot say this: `Merged` and `Reverted` both stay after a reland.
    """
    lands, reopened = land_events(gh.events(number))
    if not lands:
        return "", "never"
    if reopened or state != "closed":
        return "", "reverted"
    sha = lands[-1]
    if not (_SHA.match(sha) and gh.is_on_main(sha)):
        return "", "never"
    if number not in resolved_prs(gh.json(f"/commits/{sha}")["commit"]["message"]):
        return "", "never"
    return sha, "relanded" if len(lands) > 1 else "never"


def _labels(obj: dict[str, Any]) -> list[str]:
    return [label["name"] for label in obj.get("labels", [])]


def _write(out: Path, name: str, text: str) -> None:
    (out / name).write_text(text, encoding="utf-8")


def collect(
    gh: GitHub,
    issue_number: int,
    comment_id: int,
    out: Path,
    previous_body: str | None = None,
) -> dict[str, Any]:
    tracker = gh.json(f"/issues/{issue_number}")
    comment = gh.json(f"/issues/comments/{comment_id}")
    facts: dict[str, Any] = {
        "tracker": {"number": issue_number},
        "request": {"comment_id": comment_id},
        "skip": False,
        "skip_reason": "",
    }

    def skip(reason: str) -> dict[str, Any]:
        facts["skip"] = True
        facts["skip_reason"] = reason
        return facts

    # A manual run names the tracker and the comment separately; make sure the
    # comment is on that tracker, so the publisher never edits another comment.
    if not comment["issue_url"].endswith(f"/issues/{issue_number}"):
        return skip("comment_not_on_tracker")
    if comment.get("author_association") not in TRUSTED_ASSOCIATIONS:
        return skip("untrusted_author")
    if previous_body is not None and edit_changes_nothing(
        previous_body, comment["body"] or ""
    ):
        return skip("edit_changed_nothing")
    if TRACKER_LABEL not in _labels(tracker):
        return skip("not_a_release_tracker")
    release = tracker_release(tracker["title"])
    if release is None:
        return skip("tracker_title_has_no_version")
    facts["tracker"].update(release)
    facts["tracker"]["phase"] = 2 if PHASE2_LABEL in _labels(tracker) else 1

    body = strip_review(comment["body"] or "")
    request = parse_request(body)
    if request is None or not request["release_prs"]:
        return skip("not_a_cherry_pick_request")
    facts["request"].update(
        {k: request[k] for k in ("trunk_prs", "release_prs", "issue_refs")}
    )
    if is_release_only(request):
        return skip("release_branch_only_change")
    if verified_trunk_revert(gh, request, release["release_branch"]):
        return skip("revert_of_a_trunk_revert")
    facts["request"]["imitates_review"] = imitates_review(body)
    _write(
        out,
        "request.md",
        f"Posted by: {comment['user']['login']}\n\n{body[:MAX_BODY]}",
    )

    issue_numbers = list(request["issue_refs"])
    trunk_diffs = []
    facts["trunk_prs"] = []
    for number in request["trunk_prs"]:
        pr = gh.json(f"/issues/{number}")
        labels = _labels(pr)
        body = pr.get("body") or ""
        _write(
            out,
            f"trunk_pr_{number}.md",
            f"# {pr['title']}\n\nAuthor: {pr['user']['login']}\n\n{body[:MAX_BODY]}",
        )
        issues = linked_issues(body[:MAX_BODY])
        issue_numbers += issues
        diff, truncated = gh.diff(number)
        trunk_diffs.append(diff)
        changed_files = gh.json(f"/pulls/{number}")["changed_files"]
        landed_commit, reverts = land_state(gh, number, pr["state"])
        facts["trunk_prs"].append(
            {
                "number": number,
                "state": pr["state"],
                "labels": labels,
                # Landed and not reverted since: the last commit that closed
                # it is on main and its `Pull Request resolved:` line names it.
                "landed": bool(landed_commit),
                "landed_commit": landed_commit,
                "reverted": reverts == "reverted",
                "revert_state": reverts,
                "linked_issues": issues,
                "changed_files": changed_files,
                "diff_complete": diff_is_complete(diff, truncated, changed_files),
            }
        )
    trunk_diff = "\n".join(trunk_diffs)
    _write(out, "trunk.diff", trunk_diff)

    release_diffs = []
    facts["release_prs"] = []
    trunk_numbers = set(request["trunk_prs"])
    for number in request["release_prs"]:
        pr = gh.json(f"/pulls/{number}")
        body = pr.get("body") or ""
        _write(
            out,
            f"release_pr_{number}.md",
            f"# {pr['title']}\n\nAuthor: {pr['user']['login']}\n"
            f"Base branch: {pr['base']['ref']}\n\n{body[:MAX_BODY]}",
        )
        diff, truncated = gh.diff(number)
        release_diffs.append(diff)
        commits = gh.json(f"/pulls/{number}/commits?per_page=100")
        picked = []
        for commit in commits:
            picked += _CHERRY_PICK_TRAILER.findall(commit["commit"]["message"])
        # A cherry-picked commit counts only if it is on main and its own
        # `Pull Request resolved:` line names a trunk PR from the request: that
        # is the commit pytorchmergebot landed for that PR.
        landed_commits = []
        picked = picked[:MAX_TRAILERS]
        for sha in picked:
            if len(sha) != 40 or not gh.is_on_main(sha):
                continue
            message = gh.json(f"/commits/{sha}")["commit"]["message"]
            if resolved_prs(message) & trunk_numbers:
                landed_commits.append(sha)
        head_sha = pr["head"]["sha"]
        if not _SHA.match(head_sha):
            raise ValueError(f"unexpected head SHA for #{number}")
        runs = gh.check_runs(head_sha)
        facts["release_prs"].append(
            {
                "number": number,
                "state": pr["state"],
                "base_matches_tracker": pr["base"]["ref"] == release["release_branch"],
                # The commit this review covers. publish re-reads the PR and
                # does not publish a verdict for a head that has moved since.
                "head_sha": head_sha,
                "additions": pr["additions"],
                "deletions": pr["deletions"],
                "changed_files": pr["changed_files"],
                "diff_complete": diff_is_complete(diff, truncated, pr["changed_files"]),
                "commits": len(commits),
                "cherry_picked_from": picked,
                "landed_commits": landed_commits,
                "cherry_picks_landed_trunk_pr": bool(landed_commits),
                "ci": ci_summary(
                    runs.get("check_runs", []), runs.get("total_count", 0)
                ),
            }
        )
    release_diff = "\n".join(release_diffs)
    _write(out, "release.diff", release_diff)
    complete = all(
        pr["diff_complete"] for pr in facts["trunk_prs"] + facts["release_prs"]
    )
    comparison = compare_diffs(trunk_diff, release_diff, complete)
    facts["diff_comparison"] = comparison_facts(comparison)
    _write(out, "diff_comparison.md", comparison_markdown(comparison))

    facts["issues"] = []
    for number in _unique(issue_numbers)[:MAX_ISSUES]:
        try:
            issue = gh.json(f"/issues/{number}")
        except urllib.error.HTTPError:
            continue
        if "pull_request" in issue:
            continue
        labels = _labels(issue)
        _write(
            out,
            f"issue_{number}.md",
            f"# {issue['title']}\n\nLabels: {', '.join(labels)}\n\n"
            f"{(issue.get('body') or '')[:MAX_ISSUE_BODY]}",
        )
        facts["issues"].append(
            {"number": number, "state": issue["state"], "labels": labels}
        )
    return facts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--repo", default=os.environ.get("GITHUB_REPOSITORY", "pytorch/pytorch")
    )
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument("--comment-id", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    gh = GitHub(args.repo, os.environ["GH_TOKEN"])
    # For an `edited` event, the body before the edit. GitHub sends it only when
    # the body changed, so an empty value means it did not.
    previous_body = (
        os.environ.get("PREVIOUS_BODY", "")
        if os.environ.get("EVENT_ACTION") == "edited"
        else None
    )
    facts = collect(gh, args.issue, args.comment_id, args.out, previous_body)
    (args.out / "facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    print(json.dumps({k: facts[k] for k in ("skip", "skip_reason")}))

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as f:
            f.write(f"skip={'true' if facts['skip'] else 'false'}\n")
            f.write(f"skip_reason={facts['skip_reason']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
