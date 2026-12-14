#!/usr/bin/env python3
"""Post the hardened PR review's verdict as a native GitHub pull-request review.

A review notifies the PR author and puts findings on their lines.

`--row-file` posts the terminal row (terminal.json) that emit_row.py already
checked. Every string is checked again with the sanitizer's predicates; anything
that fails is dropped, never repaired. `--mark-pending` and `--restore-pending`
take no row: they mark the previous review in progress for RUN_ID, or put it
back (see Invariants). `--too-large`, and a `skipped_too_large` row, post a
notice that the PR is over the size limit instead of a verdict.
`--withdraw-opted-out` takes no row either: it runs when the opt-out label is
added.

Invariants:
- A `changes_requested` verdict is REQUEST_CHANGES; anything else is COMMENT,
  never APPROVE.
- A new review is posted before earlier ones are hidden. Hiding folds the
  review's body into a collapsed section, deletes its inline comments that
  nobody replied to, resolves the replied threads where it can, and minimizes
  it as outdated. Minimizing alone leaves the inline comments listed on the
  Files tab and in GitHub Mobile, hence the deleting. A change request is
  hidden only once it no longer stands.
- Every finding goes on its line: a blocking one expanded, a non-blocking one
  collapsed under its first sentence, so each can be replied to and reacted
  to. A finding next to an earlier inline comment someone replied to goes in
  the body with a link to that thread, not on the line again. The match is by
  position only, so the link says where, not that it is the same finding.
- A newer REQUEST_CHANGES replaces an older one by the same login in the
  review decision. A COMMENT does not, so after a clean verdict earlier
  requests are dismissed. The only other dismissals are a run retracting its
  own review because the head moved, `--withdraw-opted-out`, which dismisses
  every standing request once the PR carries the opt-out label, and a request
  by another of AUTHORS that a newer request hides, since it would stand.
- While a run reviews, the newest visible review is marked in progress, its
  body collapsed under a status line (`--mark-pending`). A run that ends
  without replacing it, failed, skipped or opted out, puts the body back
  (`--restore-pending`). Another run's mark is left alone, though with no
  compare-and-set on review edits two runs writing at once can still clash.
  A too-large notice is marked like a verdict, since a smaller commit can make
  it stale.
- `@pytorchbot` is escaped in all posted text, because pytorch-bot reads
  commands from review bodies. Two exceptions stay live, each written
  mid-line inside a code span so it never matches pytorch-bot's
  `^ *@pytorch(merge|)bot .+$`: a change request's footer names
  `@pytorchbot review`, so the author can copy it, and the too-large notice
  gives its opt-out command. A notice put back or folded is defused like any
  other body. The re-run request below is the one live command, on purpose.
- A review is not posted if the PR author or a maintainer commented, reviewed
  or gave one of its findings a thumbs-down after the conversation was read
  (CONVERSATION_FETCHED_AT): the run comments `@pytorchbot review` instead, a
  fixed text with no model output, and pytorch-bot starts a fresh review. Only
  once in a row: a run that follows such a request posts. Only on a PR
  pytorch-bot will re-run (REVIEW_LABEL, not DONE_LABEL); elsewhere, and on any
  error while checking, the review is posted as before. The held-back review
  is kept as an artifact of its run, which the request links; a re-run that
  ends without a review of its own posts it instead, saying so.
- A too-large notice is a COMMENT. It hides earlier reviews like any other but
  dismisses no change request, and is not posted again while the newest
  visible review is that same notice, unmarked or marked in progress (a marked
  one gets its body back, whichever run marked it). A notice that differs,
  such as one put back defused, is replaced. A change request it leaves
  standing stays after an opt-out until a maintainer dismisses it.
- Reviews by REVIEW_AUTHOR or any login in AUTHORS are this workflow's.
- API errors are warnings. The step fails only when an earlier change request
  may still stand after a clean verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, UTC
from pathlib import Path

from extract_verdict import (
    is_neutral_prose,
    MAX_FINDINGS,
    MAX_SUMMARY,
    published_findings,
    VERDICTS,
)
from fetch_pr_comments import human_login, MAINTAINER_PERMISSIONS


# The first line of every review this script posts. `neutralize` escapes `<` in
# model prose, so no summary or finding can forge it; the author check below is
# what stops a human pasting it into their own review.
MARKER = "<!-- hardened-pr-review -->"
DEFAULT_AUTHOR = "github-actions[bot]"
# Every login this workflow has posted as: GitHub Actions, then the PR review App.
AUTHORS = (DEFAULT_AUTHOR, "pytorch-pr-review[bot]")
RETRIES = 3
MAX_WAIT = 60  # longest rate-limit wait honoured; the job has a 10-minute budget
_sleep = time.sleep
API = "https://api.github.com"

# pytorch-bot's command pattern is `^ *@pytorch(merge|)bot .+$`. Matched more
# widely here (any case, the `pytorch-bot` login too) because defusing a harmless
# mention costs nothing and missing a live one runs a command.
_BOT_MENTION = re.compile(r"@(?=pytorch(?:merge)?bot\b|pytorch-bot\b)", re.IGNORECASE)

BLOCKING_MARK = "\U0001f534"  # red circle
FOLDED_MARK = "\u26aa"  # grey circle
# "Report a bad review" links: a new pytorch/test-infra issue from the
# automated review feedback form, with this review filled in. The form's label
# puts the issue on the feedback board. The query keys are the form's field ids
# (test-infra .github/ISSUE_TEMPLATE/ai-pr-review-feedback.yml), and
# torchci/lib/prReview/prReviewReportLink.ts builds the same link for the
# Dr.CI comment; keep the three in step.
REPORT_ISSUE_URL = "https://github.com/pytorch/test-infra/issues/new"
REPORT_TEMPLATE = "ai-pr-review-feedback.yml"
# A re-review reads the PR's comments, replies to earlier findings included.
PUSH_BACK = (
    "Disagree with a finding? Reply with your reasoning, then comment "
    "`@pytorchbot review` to request a re-review."
)
_VERDICT_LINE = {
    "changes_requested": "changes requested before human review",
    "ready_for_human_review": "nothing blocking; ready for human review",
}


def warn(msg: str) -> None:
    print(f"::warning::{msg}")


def login(item: dict) -> str:
    return (item.get("user") or {}).get("login") or ""


def is_ours(review: dict, author: str) -> bool:
    """Whether this workflow posted `review`, as `author` or an earlier login."""
    return (login(review) == author or login(review) in AUTHORS) and (
        review.get("body") or ""
    ).startswith(MARKER)


def defuse_bot_commands(text: str) -> str:
    return _BOT_MENTION.sub("@ ", text)


def unescape_path(path: str) -> str:
    """Invert `neutralize_path`, for use where GitHub wants the real file name."""
    return re.sub(r"\\(.)", r"\1", path)


class GitHubError(Exception):
    def __init__(self, status: int, message: str, retry_after: int | None = None):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        # Seconds GitHub asked us to wait; set only on a rate-limit response.
        self.retry_after = retry_after


class OutOfTime(GitHubError):
    """`GitHub.deadline` passed; the step stops rather than skipping a call."""

    def __init__(self):
        super().__init__(0, "out of time for this step")


def _retry_after(headers) -> int | None:
    """The wait a rate-limit response asks for, or None if it is not one."""
    if headers is None:
        return None
    value = headers.get("Retry-After")
    if value is not None:
        try:
            return max(0, int(value))
        except ValueError:
            return None
    if headers.get("X-RateLimit-Remaining") == "0":
        try:
            return max(0, int(headers.get("X-RateLimit-Reset", "")) - int(time.time()))
        except ValueError:
            return None
    return None


class GitHub:
    """The handful of REST and GraphQL calls this script makes."""

    def __init__(self, token: str, repo: str):
        self.token = token
        self.repo = repo
        # Every comment any listed reply in this run answers: such a comment is
        # never deleted, even if a later listing misses the reply. One of the
        # deletion gates, with reactions and the thread's comment count.
        self.replies_seen: set[int] = set()
        # When set (time.monotonic()), no call starts or waits past it.
        self.deadline: float | None = None

    def request(
        self, method: str, path: str, body: dict | None = None, idempotent=None
    ):
        """One API call. Idempotent calls (GET, PUT, DELETE, our GraphQL) retry
        on transient errors; creating a review never does."""
        if idempotent is None:
            idempotent = method in ("GET", "PUT", "DELETE")
        for attempt in range(RETRIES if idempotent else 1):
            if self.deadline is not None and time.monotonic() > self.deadline:
                raise OutOfTime()
            try:
                return self._once(method, path, body)
            except GitHubError as exc:
                # A rate limit can be a 403 with Retry-After; a plain 403 is not.
                throttled = exc.retry_after is not None
                transient = exc.status in (0, 429) or exc.status >= 500 or throttled
                if not transient or attempt == RETRIES - 1 or not idempotent:
                    raise
                wait = max(
                    2**attempt, min(exc.retry_after, MAX_WAIT) if throttled else 0
                )
                if (
                    self.deadline is not None
                    and time.monotonic() + wait > self.deadline
                ):
                    raise OutOfTime() from exc
                _sleep(wait)

    def _once(self, method: str, path: str, body: dict | None):
        url = path if path.startswith("https://") else f"{API}{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace")[:500]
            except (OSError, http.client.HTTPException):
                detail = repr(exc)
            raise GitHubError(exc.code, detail, _retry_after(exc.headers)) from exc
        # Transport errors have no HTTP status but must still be GitHubError.
        except (OSError, http.client.HTTPException) as exc:
            raise GitHubError(0, repr(exc)) from exc
        try:
            return json.loads(raw) if raw else None
        except ValueError as exc:
            raise GitHubError(0, f"unparsable response: {exc}") from exc

    def graphql(self, query: str, variables: dict) -> dict:
        """One GraphQL call, retried also on errors reported inside an HTTP 200."""
        for attempt in range(RETRIES):
            out = self.request(
                "POST", "/graphql", {"query": query, "variables": variables}, True
            )
            if isinstance(out, dict) and not out.get("errors"):
                return out.get("data") or {}
            if attempt == RETRIES - 1:
                raise GitHubError(200, json.dumps((out or {}).get("errors"))[:500])
            if (
                self.deadline is not None
                and time.monotonic() + 2**attempt > self.deadline
            ):
                raise OutOfTime()
            _sleep(2**attempt)
        return {}

    def paged(self, path: str) -> list:
        items: list = []
        page = 1
        while True:
            sep = "&" if "?" in path else "?"
            batch = self.request("GET", f"{path}{sep}per_page=100&page={page}") or []
            items.extend(batch)
            if len(batch) < 100:
                return items
            page += 1


def load_review(row: dict) -> tuple[str, str, list[dict]] | None:
    """The (verdict, summary, findings) a review may publish, or None."""
    if row.get("status") != "succeeded":
        return None
    verdict, summary = row.get("verdict"), row.get("summary")
    if verdict not in VERDICTS or not is_neutral_prose(summary, MAX_SUMMARY):
        return None
    try:
        raw = json.loads((row.get("extra") or {}).get("findings") or "[]")
    except (TypeError, ValueError):
        raw = []
    return verdict, summary, published_findings({"findings": raw})


# A line starting markdown block syntax; a mark in front would break it, so the
# mark goes on its own line.
_BLOCK_START = re.compile(r"^(?: {4}|\s*(?:#|[-*+>|]|\d+[.)]|\\[`~]))")


def marked(mark: str, lines: list[str]) -> list[str]:
    if _BLOCK_START.match(lines[0]):
        return [mark, "", *lines]
    return [f"{mark} {lines[0]}", *lines[1:]]


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def run_url(repo: str, row: dict) -> str:
    """The attempt that wrote `row`: a re-run would put a later attempt's logs
    behind the bare run link. "" without a run id."""
    run_id, attempt = row.get("review_run_id"), row.get("review_run_attempt")
    if not _positive_int(run_id):
        return ""
    url = f"https://github.com/{repo}/actions/runs/{run_id}"
    return f"{url}/attempts/{attempt}" if _positive_int(attempt) else url


def report_url(
    repo: str, pr: int, sha: str, run_link: str = "", finding: dict | None = None
) -> str:
    """The feedback form for this review, or for one finding of it. Every value
    is percent-encoded, so the link cannot leave its markdown link syntax."""
    params = {
        "template": REPORT_TEMPLATE,
        "title": f"[AI PR review] {repo}#{pr}",
        "pr": f"https://github.com/{repo}/pull/{pr}",
        "commit": sha,
    }
    if run_link:
        params["run"] = run_link
    if finding is not None:
        params["finding"] = f"{unescape_path(finding['path'])}:{finding['line']}"
    return f"{REPORT_ISSUE_URL}?{urllib.parse.urlencode(params)}"


NON_BLOCKING = "Non-blocking"
MAX_HEADLINE = 150
# A sentence ends before a capital, so "e.g. `x`" does not end one.
_SENTENCE_END = re.compile(r"[.!?](?=\s+[A-Z]|\s*$)")
# The markdown escapes `neutralize` adds: on the summary line they would show
# as typed, since an HTML block's lines are not markdown. Removing them keeps
# every defused mention and reference defused (`@ x`, `# 12`). Nothing else is
# removed: `@**x**` passes `neutralize`, and stripping `**` would make it live.
_MD_ESCAPE = re.compile(r"\\([\[\]#])")
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
# The message already carries the label, at its start or as "(non-blocking)",
# "non-blocking:". A sentence about a non-blocking copy does not.
_LABELLED = re.compile(r"^\W*non-blocking\b|non-blocking\s*[:)\]]", re.IGNORECASE)
_LAST_WORD = re.compile(r"(?<!\S)\S+\Z")


def split_headline(message: str) -> tuple[str, str]:
    """`message` split into its first sentence and the rest. A first line with
    no sentence end is all headline."""
    first, _, after = message.strip().partition("\n")
    end = _SENTENCE_END.search(first)
    head, rest = (first[: end.end()], first[end.end() :]) if end else (first, "")
    return head, "\n".join(part for part in (rest.strip(), after.strip()) if part)


def summary_line(head: str) -> tuple[str, bool]:
    """The collapsed finding's summary as HTML, and whether it was cut.

    Messages arrive neutralized, already HTML-escaped and with markdown escapes,
    so the text is unescaped to what a reader should see, labelled, cut to
    MAX_HEADLINE at a word, and escaped once. Code spans become `<code>`.
    """
    text = html.unescape(_MD_ESCAPE.sub(r"\1", head))
    if not _LABELLED.search(text):
        text = f"{NON_BLOCKING}: {text}"
    cut = len(text) > MAX_HEADLINE
    if cut:
        kept = text[: MAX_HEADLINE - 1]
        if not text[len(kept)].isspace():  # the cut split a word: drop it
            kept = _LAST_WORD.sub("", kept) or kept
        text = kept.rstrip() + "…"
    escaped = html.escape(text, quote=False)
    return _CODE_SPAN.sub(lambda m: f"<code>{m.group(1)}</code>", escaped), cut


def comment_body(finding: dict, report: str = "", blocking: bool = True) -> str:
    """A blocking finding in full; a non-blocking one collapsed under its first
    sentence, which is all of it a reader sees until they open it. The report
    link stays visible below either."""
    if blocking:
        # Not contained like the body: that would break every closed code block
        # to save the link from a rare unclosed one, where it just shows as text.
        lines = marked(BLOCKING_MARK, finding["message"].split("\n"))
    else:
        head, rest = split_headline(finding["message"])
        summary, cut = summary_line(head)
        if cut:
            rest = finding["message"].strip()
        if rest:
            # Contained: an unclosed fence would swallow the closing tag.
            lines = [
                "<details>",
                f"<summary>{FOLDED_MARK} {summary}</summary>",
                "",
                *contained(rest),
                "",
                "</details>",
            ]
        else:  # one sentence: nothing to open
            lines = [f"<p>{FOLDED_MARK} {summary}</p>"]
    if report:
        lines += ["", f"<sub>[Report this finding]({report})</sub>"]
    return defuse_bot_commands("\n".join(lines))


def count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def blocking_findings(verdict: str, findings: list[dict]) -> list[dict]:
    """The `major` findings, or all of them if changes are requested without one."""
    major = [f for f in findings if f["severity"] == "major"]
    if verdict == "changes_requested" and not major:
        return list(findings)
    return major


_FENCE_RUN = re.compile(r"`{3,}|~{3,}")


def contained(text: str) -> list[str]:
    """`text` as lines with every run of 3+ backticks or tildes escaped.

    A fenced code block is the only markdown that runs past the blank line
    after a message, so an unclosed one would swallow the rest of the body.
    Escaping is used rather than balancing, which depends on list and quote
    context and can get it wrong.
    """
    escaped = _FENCE_RUN.sub(lambda m: "".join("\\" + c for c in m.group()), text)
    return escaped.split("\n")


def permalink(repo: str, sha: str, finding: dict) -> str:
    """A blob link to the finding's line in the posting repo, which GitHub
    renders as the code. The path is percent-encoded, so it cannot carry `@`.
    A deleted file has no blob at `sha`, so its link is the diff line instead."""
    if finding.get("removed"):
        return finding["removed"]
    path = urllib.parse.quote(unescape_path(finding["path"]), safe="/")
    return f"https://github.com/{repo}/blob/{sha}/{path}#L{finding['line']}"


def finding_blocks(
    repo: str, sha: str, findings: list[dict], mark: str = ""
) -> list[str]:
    """Each finding as its code link, a blank line, then the message, and the
    earlier discussion of it if there is one."""
    lines: list[str] = []
    for i, f in enumerate(findings):
        if i:
            lines += ["---", ""]
        message = contained(f["message"])
        if mark:
            message = marked(mark, message)
        lines += [permalink(repo, sha, f), "", *message, ""]
        if f.get("discussion"):
            lines += [
                f"An earlier comment near this line has replies: {f['discussion']}",
                "",
            ]
    return lines


# GitHub's limit is 65536; encoding and layout can exceed the sanitizer's caps.
MAX_BODY = 60_000


def review_body(
    verdict: str,
    summary: str,
    findings: list[dict],
    sha: str,
    repo: str,
    inline: bool,
    report: str = "",
    inline_non_blocking: bool = True,
) -> str:
    """Verdict, summary, and the findings not posted inline (non-blocking ones
    folded). With `inline`, blocking findings are inline, and non-blocking ones
    too unless `inline_non_blocking` is false. Over MAX_BODY, findings are
    dropped from the end and counted."""
    blocking = blocking_findings(verdict, findings)
    non_blocking = [f for f in findings if f not in blocking]
    if inline:
        in_body = [f for f in blocking if f.get("discussion")]
        folded = [
            f for f in non_blocking if f.get("discussion") or not inline_non_blocking
        ]
    else:
        in_body, folded = blocking, non_blocking
    keep_body, keep_folded = len(in_body), len(folded)
    while True:
        body = _compose(
            verdict,
            summary,
            sha,
            repo,
            len(blocking) - len(in_body) if inline else 0,
            in_body[:keep_body],
            folded[:keep_folded],
            len(in_body) - keep_body + len(folded) - keep_folded,
            report,
            len(non_blocking) - len(folded) if inline else 0,
        )
        if len(body) <= MAX_BODY or keep_body + keep_folded == 0:
            return body
        if keep_folded:
            keep_folded -= 1
        else:
            keep_body -= 1


def _compose(
    verdict,
    summary,
    sha,
    repo,
    n_inline,
    in_body,
    folded,
    omitted,
    report="",
    n_inline_folded=0,
) -> str:
    lines = [
        MARKER,
        f"**Automated review** of {sha[:12]}: {_VERDICT_LINE[verdict]}.",
        "",
        *contained(summary),
        "",
    ]
    if n_inline:
        lines += [
            f"{BLOCKING_MARK} {count(n_inline, 'blocking finding')} "
            f"{'is' if n_inline == 1 else 'are'} attached to the code below.",
            "",
        ]
    if n_inline_folded:
        lines += [
            f"{FOLDED_MARK} {count(n_inline_folded, 'non-blocking finding')} "
            f"{'is' if n_inline_folded == 1 else 'are'} attached to the code "
            "below, collapsed.",
            "",
        ]
    lines += finding_blocks(repo, sha, in_body, BLOCKING_MARK)
    if folded:
        lines += [
            "<details>",
            f"<summary>{FOLDED_MARK} {count(len(folded), 'non-blocking finding')}"
            "</summary>",
            "",
        ]
        lines += finding_blocks(repo, sha, folded)
        lines += ["</details>", ""]
    if omitted:
        lines += [
            f"{count(omitted, 'more finding')} did not fit in this review; the Dr.CI "
            "comment lists them.",
            "",
        ]
    if verdict == "changes_requested":
        lines += [
            "Please address the findings and push; a new commit normally gets "
            "a fresh automated review.",
            "",
        ]
    report_link = f" [Report a bad review]({report})" if report else ""
    body, report_link = map(defuse_bot_commands, ("\n".join(lines), report_link))
    # Added after defusing so the command reads as written. Mid-line, so it
    # never matches pytorch-bot's `^ *@pytorch(merge|)bot .+$`.
    push_back = f"{PUSH_BACK} " if verdict == "changes_requested" else ""
    return (
        f"{body}\n<sub>{push_back}This review is AI-generated and advisory. "
        f"Each new automated review replaces the previous one.{report_link}</sub>"
    )


def post(
    gh: GitHub, pr: int, sha: str, verdict, summary, findings, run_link: str = ""
) -> dict:
    """Create the review. GitHub refuses all inline comments if it refuses one
    (422): then only the blocking ones are tried inline, and then none, with the
    rest in the body. If it refuses REQUEST_CHANGES, the review is a COMMENT."""
    path = f"/repos/{gh.repo}/pulls/{pr}/reviews"
    report = report_url(gh.repo, pr, sha, run_link)
    event = "REQUEST_CHANGES" if verdict == "changes_requested" else "COMMENT"
    base = {"commit_id": sha, "event": event}
    blocking = blocking_findings(verdict, findings)

    def inline_comments(fs: list[dict]) -> list[dict]:
        return [
            {
                "path": unescape_path(f["path"]),
                "line": f["line"],
                "side": "LEFT" if f.get("removed") else "RIGHT",
                "body": comment_body(
                    f, report_url(gh.repo, pr, sha, run_link, f), f in blocking
                ),
            }
            for f in fs
            if not f.get("discussion")
        ]

    every, blocking_only = inline_comments(findings), inline_comments(blocking)
    attempts = [(every, True)] if every else []
    if blocking_only and len(blocking_only) < len(every):
        attempts.append((blocking_only, False))
    for comments, with_non_blocking in attempts:
        body = review_body(
            verdict,
            summary,
            findings,
            sha,
            gh.repo,
            inline=True,
            report=report,
            inline_non_blocking=with_non_blocking,
        )
        try:
            review = gh.request(
                "POST", path, {**base, "body": body, "comments": comments}
            )
        except GitHubError as exc:
            if exc.status != 422:
                raise
            warn(f"GitHub refused {count(len(comments), 'inline comment')} ({exc})")
            continue
        if not with_non_blocking:
            warn(
                "posted the blocking findings inline and the non-blocking ones "
                "in the body"
            )
        return review
    if attempts:
        warn("posting the findings in the body")
    body = review_body(
        verdict, summary, findings, sha, gh.repo, inline=False, report=report
    )
    try:
        return gh.request("POST", path, {**base, "body": body})
    except GitHubError as exc:
        if exc.status != 422 or event == "COMMENT":
            raise
        warn(f"GitHub refused {event} ({exc}); posting the review as a COMMENT")
    return gh.request("POST", path, {**base, "event": "COMMENT", "body": body})


_MINIMIZED = "query($ids: [ID!]!) { nodes(ids: $ids) { ... on PullRequestReview { id isMinimized } } }"


def earlier_reviews(
    gh: GitHub, pr: int, author: str, new_id: int, listing=None
) -> tuple[list[dict], list[dict]]:
    """This workflow's reviews older than `new_id`: (visible, minimized).

    Older, not just other, so overlapping runs never hide the newer review.
    A review whose state did not come back is in neither list.
    """
    if listing is None:
        listing = gh.paged(f"/repos/{gh.repo}/pulls/{pr}/reviews")
    mine = [
        r
        for r in listing
        if isinstance(r.get("id"), int) and r["id"] < new_id and is_ours(r, author)
    ]
    state: dict[str, bool] = {}
    for i in range(0, len(mine), 100):
        ids = [r["node_id"] for r in mine[i : i + 100]]
        nodes = gh.graphql(_MINIMIZED, {"ids": ids}).get("nodes") or []
        state |= {
            n["id"]: n["isMinimized"]
            for n in nodes
            if n and isinstance(n.get("isMinimized"), bool)
        }
    visible = [r for r in mine if state.get(r["node_id"]) is False]
    hidden = [r for r in mine if state.get(r["node_id"]) is True]
    return visible, hidden


def pr_comments(gh: GitHub, pr: int) -> list[dict] | None:
    """Every inline comment on the PR, or None if they could not be listed.

    The comment each reply answers is recorded in `gh.replies_seen` as its
    page arrives, so a reply seen before a later page fails still protects it.
    """
    comments: list[dict] = []
    page = 1
    try:
        while True:
            batch = (
                gh.request(
                    "GET",
                    f"/repos/{gh.repo}/pulls/{pr}/comments?per_page=100&page={page}",
                )
                or []
            )
            gh.replies_seen |= {
                c["in_reply_to_id"] for c in batch if c.get("in_reply_to_id")
            }
            comments.extend(batch)
            if len(batch) < 100:
                return comments
            page += 1
    except OutOfTime:
        raise
    except GitHubError as exc:
        warn(f"could not list the PR's inline comments: {exc}")
        return None


# How far a new finding may sit from an earlier discussed one and still be the
# same place.
NEARBY = 3


def ours(gh: GitHub, pr: int, author: str) -> set[int]:
    """The ids of every review this workflow posted on the PR."""
    return {
        r["id"]
        for r in gh.paged(f"/repos/{gh.repo}/pulls/{pr}/reviews")
        if is_ours(r, author)
    }


def with_discussions(gh: GitHub, pr: int, author: str, findings: list[dict]):
    """`findings`, each linked to an earlier finding of ours next to it that
    someone replied to, so the reply is not answered by a fresh comment on the
    line. Unchanged if the PR could not be read."""
    if not findings:
        return findings
    comments = pr_comments(gh, pr)
    if not comments:
        return findings
    try:
        reviews = ours(gh, pr, author)
    except GitHubError as exc:
        warn(f"could not list earlier reviews: {exc}")
        return findings
    return note_discussions(findings, comments, reviews, gh.replies_seen)


def with_removed(gh: GitHub, pr: int, findings: list[dict]) -> list[dict]:
    """`findings`, each on a file the PR deletes marked `removed` with a link to
    its diff line. The sanitizer anchors those on the deleted file's own lines,
    which GitHub takes on the diff's LEFT side. Unchanged if the files could not
    be listed: GitHub then refuses the inline comments (all of them, with the 422
    `post` falls back on), and those findings end up in the body: only the
    non-blocking ones if the deleted file holds none of the blocking ones."""
    if not findings:
        return findings
    try:
        files = gh.paged(f"/repos/{gh.repo}/pulls/{pr}/files")
    except OutOfTime:
        raise
    except GitHubError as exc:
        warn(f"could not list the PR's files: {exc}")
        return findings
    removed = {f.get("filename") for f in files if f.get("status") == "removed"}
    out = []
    for f in findings:
        path = unescape_path(f["path"])
        if path in removed:
            digest = hashlib.sha256(path.encode()).hexdigest()
            files_view = f"https://github.com/{gh.repo}/pull/{pr}/files"
            f = {**f, "removed": f"{files_view}#diff-{digest}L{f['line']}"}
        out.append(f)
    return out


def note_discussions(findings: list[dict], comments, reviews: set[int], replied):
    discussed = [
        c
        for c in comments
        if c.get("id") in replied
        and c.get("pull_request_review_id") in reviews
        and isinstance(c.get("line"), int)  # None once its line has changed
    ]
    out = []
    for f in findings:
        near = [
            c
            for c in discussed
            if c.get("path") == unescape_path(f["path"])
            and c.get("side", "RIGHT") == ("LEFT" if f.get("removed") else "RIGHT")
            and abs(c["line"] - f["line"]) <= NEARBY
        ]
        url = (near[0].get("html_url") or "") if near else ""
        if url.startswith("https://github.com/"):
            f = {**f, "discussion": url}
        out.append(f)
    return out


_MINIMIZE = "mutation($id: ID!) { minimizeComment(input: {subjectId: $id, classifier: OUTDATED}) { clientMutationId } }"


def retract(gh: GitHub, pr: int, review: dict) -> None:
    """Take back this run's review of a commit that is no longer the head.

    A change request is dismissed first, since a newer clean run may already
    have finished. If that fails, the review stays visible.
    """
    if review.get("state") == "CHANGES_REQUESTED":
        try:
            gh.request(
                "PUT",
                f"/repos/{gh.repo}/pulls/{pr}/reviews/{review['id']}/dismissals",
                {
                    "message": "Retracted: the PR changed while this review was posted.",
                    "event": "DISMISS",
                },
            )
        except GitHubError as exc:
            print(
                f"::error::could not dismiss retracted review {review['id']}; "
                f"it still requests changes on an old commit: {exc}"
            )
            return
    take_down(gh, pr, review, reason="withdrawn: the PR changed while it was posted")


SUPERSEDED = "a newer one replaces it"


def take_down(
    gh: GitHub, pr: int, review: dict, comments=None, reason=SUPERSEDED
) -> None:
    """Fold the review, delete its unreplied comments, resolve its replied
    threads, then minimize it as outdated. Its state is unchanged.

    Each step is attempted even if an earlier one fails. GITHUB_TOKEN is
    refused resolveReviewThread on pytorch/pytorch, so replied threads stay
    open, and once the review is minimized no later run retries them.
    """
    rid = review["id"]
    fold(gh, pr, review, reason)
    if comments is None:
        comments = pr_comments(gh, pr)
    kept = delete_unreplied(gh, pr, rid, comments, Budget(pause=BACKFILL_PAUSE))
    try:
        resolved = kept is not None and resolve_threads(gh, pr, kept)
    except GitHubError as exc:
        warn(f"could not resolve the threads of review {rid}: {exc}")
        resolved = False
    if not resolved:
        warn(f"hiding review {rid} with some of its threads still open")
    try:
        gh.graphql(_MINIMIZE, {"id": review["node_id"]})
        print(f"hid earlier automated review {rid} as outdated")
    except GitHubError as exc:
        warn(f"could not minimize review {rid}: {exc}")


FOLDED_REVIEW = "<details><summary>Outdated automated review"


def folded(review: dict, reason: str = SUPERSEDED) -> str:
    """The review's body inside a collapsed section, marker still first."""
    rest = unwrapped(review.get("body") or "")[len(MARKER) :].lstrip("\n")
    sha = str(review.get("commit_id") or "")[:12]
    # Defused again: the body may come from an older version of this script,
    # and pytorch-bot reads edited review bodies.
    return defuse_bot_commands(
        "\n".join(
            [
                MARKER,
                f"{FOLDED_REVIEW} of {sha}; {reason}</summary>",
                "",
                rest,
                "",
                "</details>",
            ]
        )
    )


# A review marked in progress keeps its own body collapsed under a status line.
# The tag names the run that marked it: only that run puts the body back.
# `neutralize` escapes `<` in model prose, so no summary can forge the tag.
PENDING_TAG = "<!-- hardened-pr-review-pending run="
_PENDING_LINE = re.compile(r"<!-- hardened-pr-review-pending run=(\d+) -->")
PREVIOUS_REVIEW = "<details><summary>Previous automated review"


def pending_run(body: str) -> str | None:
    """The run a review is marked in progress for, or None."""
    lines = (body or "").replace("\r\n", "\n").split("\n")
    m = len(lines) > 1 and lines[0] == MARKER and _PENDING_LINE.fullmatch(lines[1])
    return m.group(1) if m else None


def unwrapped(body: str) -> str:
    """The body as it was before it was marked in progress. A marked body that
    does not have the shape `pending` writes comes back unchanged."""
    if pending_run(body) is None:
        return body
    lines = body.replace("\r\n", "\n").split("\n")
    if (
        len(lines) < 9
        or not lines[4].startswith(PREVIOUS_REVIEW)
        or lines[5:6] != [""]
        or lines[-2:] != ["", "</details>"]
    ):
        return body
    return "\n".join([MARKER, *lines[6:-2]])


def pending(review: dict, run_id: str, sha: str, repo: str) -> str:
    """`review` marked in progress for `run_id`, which reviews `sha`."""
    rest = unwrapped(review.get("body") or "")[len(MARKER) :].lstrip("\n")
    old = str(review.get("commit_id") or "")[:12]
    return defuse_bot_commands(
        "\n".join(
            [
                MARKER,
                f"{PENDING_TAG}{run_id} -->",
                f"\u23f3 **Automated review in progress** for {sha[:12]} "
                f"([run](https://github.com/{repo}/actions/runs/{run_id})); "
                "its result will replace this review.",
                "",
                f"{PREVIOUS_REVIEW} of {old}</summary>",
                "",
                rest,
                "",
                "</details>",
            ]
        )
    )


def mark_pending(
    gh: GitHub, pr: int, sha: str, author: str, run_id: str, opt_out: str
) -> None:
    """Mark the newest visible review of this workflow in progress for `run_id`.

    A mark by a newer run (run ids only grow) is left alone, so a delayed older
    run cannot take it over and then put the body back while the newer runs.
    """
    if head_sha(gh, pr) != sha:
        print("head moved; the run for the newer head marks the review")
        return
    if opted_out(gh, pr, opt_out):
        print(f"PR carries '{opt_out}'; not marking")
        return
    visible, _ = earlier_reviews(gh, pr, author, sys.maxsize)
    if not visible:
        print("no visible automated review to mark")
        return
    newest = max(visible, key=lambda r: r["id"])
    body = newest.get("body") or ""
    owner = pending_run(body)
    if body.startswith(f"{MARKER}\n{FOLDED_REVIEW}") or (
        owner is not None and int(owner) >= int(run_id)
    ):
        return
    gh.request(
        "PUT",
        f"/repos/{gh.repo}/pulls/{pr}/reviews/{newest['id']}",
        {"body": pending(newest, run_id, sha, gh.repo)},
    )
    print(f"marked automated review {newest['id']} in progress")


def restore_pending(gh: GitHub, pr: int, author: str, run_id: str) -> None:
    """Put back the body of every review still marked in progress for `run_id`.

    A review this run replaced was folded, which drops the mark, so what is
    left is a review this run did not replace.
    """
    for r in gh.paged(f"/repos/{gh.repo}/pulls/{pr}/reviews"):
        body = r.get("body") or ""
        if not is_ours(r, author) or pending_run(body) != run_id:
            continue
        original = unwrapped(body)
        if original == body:
            warn(f"review {r['id']} is marked in progress in a shape not ours")
            continue
        try:
            gh.request(
                "PUT",
                f"/repos/{gh.repo}/pulls/{pr}/reviews/{r['id']}",
                {"body": defuse_bot_commands(original)},
            )
            print(f"put back automated review {r['id']}")
        except GitHubError as exc:
            warn(f"could not put back review {r['id']}: {exc}")


def fold(
    gh: GitHub, pr: int, review: dict, reason: str = SUPERSEDED, budget=None
) -> None:
    """Fold the review's body unless it is folded already."""
    body = review.get("body") or ""
    if not body.startswith(MARKER) or body.startswith(f"{MARKER}\n{FOLDED_REVIEW}"):
        return
    if budget is not None and not budget.take():
        return
    try:
        gh.request(
            "PUT",
            f"/repos/{gh.repo}/pulls/{pr}/reviews/{review['id']}",
            {"body": folded(review, reason)},
        )
    except OutOfTime:
        raise
    except GitHubError as exc:
        warn(f"could not fold review {review['id']}: {exc}")


def reacted(comment: dict) -> bool:
    """Whether anyone reacted to the comment: feedback that deleting it would lose."""
    return bool((comment.get("reactions") or {}).get("total_count"))


class Budget:
    """API writes a step may still start; None is unlimited. With `pause`,
    each write after the first waits that long, as GitHub asks of clients
    making many mutating requests."""

    def __init__(self, left: int | None = None, pause: float = 0):
        self.left = left
        self.pause = pause
        self.taken = 0

    def take(self) -> bool:
        if self.left is not None:
            if self.left <= 0:
                return False
            self.left -= 1
        if self.pause and self.taken:
            _sleep(self.pause)
        self.taken += 1
        return True

    def spent(self) -> bool:
        return self.left is not None and self.left <= 0


def delete_unreplied(
    gh: GitHub,
    pr: int,
    rid: int,
    comments,
    budget: Budget | None = None,
    refresh=True,
    sizes=None,
) -> set[int] | None:
    """Delete review `rid`'s inline comments nobody replied to.

    Returns the ids of the comments kept, or None if the PR's comments could
    not be listed. Replies stay, and so does a comment someone answered or
    reacted to; a reply any listing in this run saw protects its comment. A
    reply still pending in someone's unsubmitted review is invisible to the
    API and protects nothing. A comment is deleted only if its thread, read
    by cursor (`sizes`, from `thread_sizes`), holds that one comment. With
    `refresh` the comments are listed again just before deleting, which
    narrows the window for a reply landing first but cannot close it. Each
    delete spends `budget`.
    """
    budget = budget or Budget()

    def roots_of(listing):
        return [
            c
            for c in listing
            if c.get("pull_request_review_id") == rid and not c.get("in_reply_to_id")
        ]

    if comments is None:
        return None
    roots = roots_of(comments)
    if all(c["id"] in gh.replies_seen or reacted(c) for c in roots):
        return {c["id"] for c in roots}
    fresh = pr_comments(gh, pr) if refresh else comments
    if fresh is None:
        return None
    if sizes is None:
        sizes = thread_sizes(gh, pr)
        if sizes is None:
            return {c["id"] for c in roots_of(fresh)}
    kept: set[int] = set()
    for c in roots_of(fresh):
        alone = sizes.get(c["id"]) == 1
        if not alone or c["id"] in gh.replies_seen or reacted(c) or not budget.take():
            kept.add(c["id"])
            continue
        try:
            gh.request("DELETE", f"/repos/{gh.repo}/pulls/comments/{c['id']}")
        except OutOfTime:
            raise
        except GitHubError as exc:
            if exc.status != 404:  # an overlapping run deleted it first
                warn(f"could not delete comment {c['id']} of review {rid}: {exc}")
                kept.add(c["id"])
    return kept


# Writes the backfill may start in one run, and for how long; the rest waits
# for the next run. Retries of a throttled call can outlast the count, hence
# the clock, which every call (and its retry waits) honours.
MAX_BACKFILL = 50
BACKFILL_SECONDS = 90
# Also the pause between the deletes of a review `take_down` hides: most
# findings are inline, so one can cost a delete per finding.
BACKFILL_PAUSE = 1.0


def backfill(gh: GitHub, pr: int, author: str, new_id: int) -> None:
    """Fold and empty this workflow's reviews hidden before folding and
    deleting existed, or by a run whose deletes failed.

    Runs last, after any change request has been dealt with, and spends at
    most MAX_BACKFILL writes and BACKFILL_SECONDS. The comments are listed
    once, just before the first delete. Threads are not touched: one reopened
    stays open. A change request that may still stand is skipped.
    """
    gh.deadline = time.monotonic() + BACKFILL_SECONDS
    try:
        _backfill(gh, pr, author, new_id)
    except GitHubError as exc:
        warn(f"stopped tidying earlier reviews: {exc}")
    finally:
        gh.deadline = None


def _backfill(gh: GitHub, pr: int, author: str, new_id: int) -> None:
    listing = gh.paged(f"/repos/{gh.repo}/pulls/{pr}/reviews")
    _, hidden = earlier_reviews(gh, pr, author, new_id, listing)
    replaced = latest_is_request(listing, author)
    budget = Budget(MAX_BACKFILL, BACKFILL_PAUSE)
    comments = sizes = None
    for old in sorted(hidden, key=lambda r: r["id"], reverse=True):
        if old.get("state") == "CHANGES_REQUESTED" and not replaced:
            continue
        if budget.spent():
            print("more earlier reviews to tidy; the next run continues")
            return
        fold(gh, pr, old, budget=budget)
        if comments is None:
            comments = pr_comments(gh, pr)
            sizes = thread_sizes(gh, pr)
            if comments is None or sizes is None:
                return
        delete_unreplied(gh, pr, old["id"], comments, budget, False, sizes)


def latest_is_request(listing: list[dict], author: str) -> bool:
    """Whether this workflow's newest review requests changes, so that it, not
    any earlier one, is what stands. An earlier request by another login would
    stand too; `hide_earlier` dismisses it."""
    mine = [r for r in listing if is_ours(r, author) and isinstance(r.get("id"), int)]
    return bool(mine) and max(mine, key=lambda r: r["id"]).get("state") == (
        "CHANGES_REQUESTED"
    )


_THREADS = """query($o: String!, $r: String!, $n: Int!, $c: String) {
  repository(owner: $o, name: $r) { pullRequest(number: $n) {
    reviewThreads(first: 100, after: $c) {
      pageInfo { hasNextPage endCursor }
      nodes { id isResolved comments(first: 1) { totalCount nodes { databaseId } } }
    } } } }"""
_RESOLVE = "mutation($id: ID!) { resolveReviewThread(input: {threadId: $id}) { clientMutationId } }"


def thread_sizes(gh: GitHub, pr: int) -> dict[int, int] | None:
    """Comments per review thread, keyed by the thread's first comment, or None
    if the threads could not be read. Cursor pagination, unlike the REST
    listing's page offsets, does not skip a thread when an overlapping run
    deletes comments meanwhile."""
    owner, name = gh.repo.split("/")
    sizes: dict[int, int] = {}
    cursor = None
    try:
        while True:
            data = gh.graphql(_THREADS, {"o": owner, "r": name, "n": pr, "c": cursor})
            threads = data["repository"]["pullRequest"]["reviewThreads"]
            for node in threads["nodes"]:
                comments = node["comments"]
                if comments["nodes"]:
                    sizes[comments["nodes"][0]["databaseId"]] = comments["totalCount"]
            if not threads["pageInfo"]["hasNextPage"]:
                return sizes
            cursor = threads["pageInfo"]["endCursor"]
    except OutOfTime:
        raise
    except (GitHubError, KeyError, TypeError) as exc:
        warn(f"could not read the PR's review threads: {exc!r}")
        return None


def resolve_threads(gh: GitHub, pr: int, comment_ids: set[int]) -> bool:
    """Resolve the open threads started by `comment_ids`; True if all are."""
    if not comment_ids:
        return True
    owner, name = gh.repo.split("/")
    found: set[int] = set()
    ok = True
    cursor = None
    while True:
        data = gh.graphql(_THREADS, {"o": owner, "r": name, "n": pr, "c": cursor})
        threads = data["repository"]["pullRequest"]["reviewThreads"]
        for node in threads["nodes"]:
            first = node["comments"]["nodes"]
            if not first or first[0]["databaseId"] not in comment_ids:
                continue
            found.add(first[0]["databaseId"])
            if node["isResolved"]:
                continue
            try:
                gh.graphql(_RESOLVE, {"id": node["id"]})
            except GitHubError as exc:
                warn(f"could not resolve thread {node['id']}: {exc}")
                ok = False
        if not threads["pageInfo"]["hasNextPage"]:
            break
        cursor = threads["pageInfo"]["endCursor"]
    return ok and found == comment_ids


def head_sha(gh: GitHub, pr: int):
    return (
        (gh.request("GET", f"/repos/{gh.repo}/pulls/{pr}") or {}).get("head") or {}
    ).get("sha")


def standing_requests(gh: GitHub, pr: int, author: str) -> list[dict]:
    """This workflow's reviews that still show changes requested."""
    return [
        r
        for r in gh.paged(f"/repos/{gh.repo}/pulls/{pr}/reviews")
        if r.get("state") == "CHANGES_REQUESTED" and is_ours(r, author)
    ]


def in_scope(review: dict, keep_commit=None, older_than=None) -> bool:
    """Whether this run may dismiss a request: not on `keep_commit`, and older
    than `older_than`, so an overlapping run's newer request is never touched."""
    if keep_commit and review.get("commit_id") == keep_commit:
        return False
    return older_than is None or review["id"] < older_than


def withdraw(
    gh: GitHub,
    pr: int,
    author: str,
    message: str,
    head=None,
    keep_commit=None,
    older_than=None,
):
    """Dismiss this workflow's standing change requests that are in scope."""
    standing = [
        r
        for r in standing_requests(gh, pr, author)
        if in_scope(r, keep_commit, older_than)
    ]
    # List, then re-read the head: a newer run's request is either not in the
    # list or makes the head check fail.
    if head and standing and head_sha(gh, pr) != head:
        print("head moved while withdrawing; leaving change requests alone")
        return
    for r in standing:
        try:
            gh.request(
                "PUT",
                f"/repos/{gh.repo}/pulls/{pr}/reviews/{r['id']}/dismissals",
                {"message": message, "event": "DISMISS"},
            )
            print(f"withdrew automated change request {r['id']}")
        except GitHubError as exc:
            warn(f"could not dismiss review {r['id']}: {exc}")


def label_names(gh: GitHub, pr: int) -> set[str]:
    """The PR's labels, lowercased. This script reads labels and never writes them."""
    labels = (
        gh.request("GET", f"/repos/{gh.repo}/issues/{pr}/labels?per_page=100") or []
    )
    return {str(lb.get("name", "")).lower() for lb in labels}


def opted_out(gh: GitHub, pr: int, opt_out: str) -> bool:
    return opt_out.lower() in label_names(gh, pr)


# The second line of a notice that the PR was too large to review.
TOO_LARGE_TAG = "<!-- hardened-pr-review-too-large -->"
_PLAIN_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._/-]*")


def size_limits() -> tuple[int, int] | None:
    """(MAX_CHANGED_FILES, MAX_DIFF_BYTES) from the workflow env, or None."""
    files, size = os.environ.get("MAX_CHANGED_FILES"), os.environ.get("MAX_DIFF_BYTES")
    if files and size and files.isdigit() and size.isdigit():
        return int(files), int(size)
    return None


def too_large_body(opt_out: str, limits: tuple[int, int] | None) -> str:
    """Constants only, so nothing in it comes from the PR or the model."""
    if not _PLAIN_LABEL.fullmatch(opt_out):
        opt_out = "no automated review"
    limit = (
        f" of {limits[0]} changed files or {limits[1] // 1000} KB of diff"
        if limits
        else ""
    )
    return "\n".join(
        [
            MARKER,
            TOO_LARGE_TAG,
            "**Automated review:** not run, because this PR is too large.",
            "",
            f"It is over the automated review's size limit{limit}.",
            "",
            "- To get an automated review, split it into smaller PRs.",
            f'- To go ahead without one, comment `@pytorchbot label "{opt_out}"`.',
            "",
            "<sub>This notice is automated. A later automated review of a "
            "smaller commit replaces it.</sub>",
        ]
    )


def notice_stands(gh: GitHub, pr: int, review: dict, body: str) -> bool:
    """Whether `review` is the notice `body`, as posted or marked in progress.

    On the diff-size path `announce` marks the notice before `review` finds the
    PR too large; it gets its body back here, since `--restore-pending` would
    put it back defused. Clearing another run's mark costs only its status line.
    """
    text = (review.get("body") or "").replace("\r\n", "\n")
    if text == body:
        return True
    if pending_run(text) is None or unwrapped(text) != defuse_bot_commands(body):
        return False
    try:
        gh.request(
            "PUT",
            f"/repos/{gh.repo}/pulls/{pr}/reviews/{review['id']}",
            {"body": body},
        )
    except GitHubError as exc:
        warn(f"could not put back too-large notice {review['id']}: {exc}")
        return False
    return True


def decline(gh, pr, sha, author, opt_out, limits) -> int:
    """Post the too-large notice and hide earlier reviews. Never fails the step."""
    current = head_sha(gh, pr)
    if current != sha:
        print(f"head moved {sha} -> {current}; the newer head's run decides")
        return 0
    if opted_out(gh, pr, opt_out):
        print(f"PR carries '{opt_out}'; not posting")
        return 0
    body = too_large_body(opt_out, limits)
    visible, _ = earlier_reviews(gh, pr, author, sys.maxsize)
    if visible and notice_stands(gh, pr, max(visible, key=lambda r: r["id"]), body):
        print("the newest automated review already says the PR is too large")
        return 0
    try:
        new = gh.request(
            "POST",
            f"/repos/{gh.repo}/pulls/{pr}/reviews",
            {"commit_id": sha, "event": "COMMENT", "body": body},
        )
        print(f"posted too-large notice {new.get('id')}: {new.get('html_url')}")
        if isinstance(new.get("id"), int):
            replace_earlier(gh, pr, sha, author, new)
    except GitHubError as exc:
        warn(f"too-large notice not posted or earlier reviews not hidden: {exc}")
    return 0


OPTED_OUT = "Withdrawn: this PR opted out of automated review."


def withdraw_opted_out(gh: GitHub, pr: int, author: str, opt_out: str) -> None:
    """Dismiss this workflow's standing change requests if the PR carries
    `opt_out`. The label is read again, since it may have been removed since
    it triggered this run."""
    if not opted_out(gh, pr, opt_out):
        print(f"PR does not carry '{opt_out}'; withdrawing nothing")
        return
    withdraw(gh, pr, author, OPTED_OUT)


# A review reads the conversation once, when its run starts, and posts about ten
# minutes later. A reply or a thumbs-down that lands in between is one the
# review never saw, so it can post a finding the author has just answered.
# Instead of posting, the run asks pytorch-bot for a fresh review, at most once
# in a row. The first line of the request carries this tag.
RERUN_TAG = "<!-- hardened-pr-review-rerun -->"
# A line that is a pytorch-bot command (`@pytorchbot merge`, ...). A comment
# made only of such lines says nothing to the review; a reply that only starts
# with the mention ("@pytorchbot I think finding 2 is wrong") does. Matched
# line by line with an anchored pattern, so any comment is checked in linear
# time.
_COMMAND_LINE = re.compile(
    r"[ \t]*@pytorch(?:merge)?bot[ \t]+"
    r"(?:merge|revert|rebase|label|drci|review|triage|cherry-pick|help)"
    r"(?=[ \t]|$)",
    re.IGNORECASE,
)
# Findings whose thumbs-downs are read back, newest first; one call each.
MAX_REACTION_READS = 20


def _when(stamp: object) -> datetime | None:
    """A GitHub or `date -u` timestamp as an aware datetime, or None."""
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        when = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def _spoke(body: object) -> bool:
    """Whether a comment body says something: not blank, and not only
    pytorch-bot commands."""
    if not isinstance(body, str):
        return False
    lines = [line for line in body.splitlines() if line.strip()]
    return bool(lines) and not all(_COMMAND_LINE.match(line) for line in lines)


def _posted_by_us(item: dict, author: str) -> bool:
    """Whether this workflow posted a comment, as `author` or an earlier login.
    Unlike `is_ours`, for comments that do not start with MARKER."""
    return login(item) == author or login(item) in AUTHORS


def late_activity(gh: GitHub, pr: int, author: str, fetched_at: str) -> list[str]:
    """What the PR author or a maintainer did after `fetched_at`, the moment the
    review read the conversation: comments, reviews, and thumbs-downs on this
    workflow's inline findings. Plain descriptions with no logins, so posting
    them pings nobody. Empty when nothing happened or `fetched_at` is unusable.

    Who counts and what counts follow fetch_pr_comments.py, which decides what
    the next review is shown: its `human_login` and maintainer access, reviews
    with a body or a change request, and thumbs-downs on this workflow's
    findings. Times are checked first, and access is looked up only for
    activity that counts."""
    since = _when(fetched_at)
    if since is None:
        return []
    pr_author = human_login(gh.request("GET", f"/repos/{gh.repo}/pulls/{pr}") or {})
    roles: dict[str, str | None] = {}

    def role(login: str) -> str | None:
        if login not in roles:
            if login == pr_author:
                roles[login] = "the PR author"
            else:
                try:
                    resp = gh.request(
                        "GET",
                        f"/repos/{gh.repo}/collaborators/"
                        f"{urllib.parse.quote(login)}/permission",
                    )
                    perms = ((resp or {}).get("user") or {}).get("permissions") or {}
                    ok = any(perms.get(p) is True for p in MAINTAINER_PERMISSIONS)
                except GitHubError as exc:
                    # 404: not a collaborator. Anything else counts them: a
                    # needless re-run costs less than a stale review.
                    ok = exc.status != 404
                    if ok:
                        warn(f"could not check a commenter's access: {exc}")
                roles[login] = "a maintainer" if ok else None
        return roles[login]

    def after(stamp: object) -> bool:
        when = _when(stamp)
        return when is not None and when > since

    seen: list[str] = []

    def note(obj: dict, what: str, says: bool = True) -> None:
        login = human_login(obj)
        if not login or login == author:
            return
        who = role(login) if says else None
        if who and f"{who} {what}" not in seen:
            seen.append(f"{who} {what}")

    stamp = since.strftime("%Y-%m-%dT%H:%M:%SZ")
    for c in gh.paged(f"/repos/{gh.repo}/issues/{pr}/comments?since={stamp}"):
        if after(c.get("created_at")):
            note(c, "commented", _spoke(c.get("body")))
    reviews = gh.paged(f"/repos/{gh.repo}/pulls/{pr}/reviews")
    for r in reviews:
        if after(r.get("submitted_at")):
            # A review with no body is shown only when it requests changes.
            note(
                r,
                "reviewed",
                _spoke(r.get("body")) or r.get("state") == "CHANGES_REQUESTED",
            )
    # This workflow's reviews, whose inline comments are its findings.
    ours = {r.get("id") for r in reviews if is_ours(r, author)}
    inline = gh.paged(f"/repos/{gh.repo}/pulls/{pr}/comments")
    for c in inline:
        if after(c.get("created_at")):
            note(c, "commented on a line", _spoke(c.get("body")))
    # A reaction does not move a comment's updated_at, so the thumbs-downs of
    # every finding that has one are read back, newest finding first.
    downvoted = sorted(
        (
            c
            for c in inline
            if _posted_by_us(c, author)
            and c.get("pull_request_review_id") in ours
            and isinstance(c.get("id"), int)
            and ((c.get("reactions") or {}).get("-1") or 0) > 0
        ),
        key=lambda c: c["id"],
        reverse=True,
    )
    for c in downvoted[:MAX_REACTION_READS]:
        for r in gh.paged(
            f"/repos/{gh.repo}/pulls/comments/{c['id']}/reactions?content=-1"
        ):
            if after(r.get("created_at")):
                note(r, "gave a finding a thumbs-down")
    return seen


def open_request(gh: GitHub, pr: int, author: str) -> dict | None:
    """This workflow's newest re-run request, if it came after its latest
    review: then this run is that re-run and posts whatever it found."""
    asked = [
        (when, c)
        for c in gh.paged(f"/repos/{gh.repo}/issues/{pr}/comments")
        if _posted_by_us(c, author)
        and (c.get("body") or "").startswith(RERUN_TAG)
        and (when := _when(c.get("created_at"))) is not None
    ]
    if not asked:
        return None
    when, newest = max(asked, key=lambda a: a[0])
    posted = [
        _when(r.get("submitted_at"))
        for r in gh.paged(f"/repos/{gh.repo}/pulls/{pr}/reviews")
        if is_ours(r, author)
    ]
    posted = [p for p in posted if p is not None]
    return newest if not posted or when > max(posted) else None


def rerun_requested(gh: GitHub, pr: int, author: str) -> bool:
    return open_request(gh, pr, author) is not None


def rerun_body(sha: str, activity: list[str], run_link: str = "") -> str:
    """The request: written here, never from model output, and the one place
    this script writes a live pytorch-bot command. `run_link` names the run
    that held its review back, where the re-run finds it (`withheld_run`)."""
    review = f"[automated review]({run_link})" if run_link else "automated review"
    return (
        f"{RERUN_TAG}\n@pytorchbot review\n\n"
        f"The {review} of {sha[:12]} was not posted: "
        f"{'; '.join(activity)} after it read the conversation. "
        "A new review of the updated conversation has been requested."
    )


def ask_for_rerun(
    gh: GitHub,
    pr: int,
    sha: str,
    author: str,
    fetched_at: str,
    review_label: str,
    done_label: str,
    run_link: str = "",
) -> bool:
    """Ask pytorch-bot to review again instead of posting, when the PR author
    or a maintainer spoke after the conversation was read. True if asked.

    pytorch-bot re-runs only a PR labeled `review_label` and not `done_label`
    (the opt-out was checked before this), so any other PR gets the review as
    before rather than none. So does any failure here. If pytorch-bot does not
    start the re-run, the PR keeps its previous review until the next push or
    request; a re-run that ends without a review posts this one instead."""
    if not fetched_at:
        return False
    try:
        labels = label_names(gh, pr)
        if review_label.lower() not in labels or done_label.lower() in labels:
            return False
        activity = late_activity(gh, pr, author, fetched_at)
        if not activity or rerun_requested(gh, pr, author):
            return False
        gh.request(
            "POST",
            f"/repos/{gh.repo}/issues/{pr}/comments",
            {"body": rerun_body(sha, activity, run_link)},
        )
    except GitHubError as exc:
        warn(f"could not check for activity during the review; posting it: {exc}")
        return False
    print(f"asked for a re-review: {'; '.join(activity)}")
    return True


# The artifact a run that asked for a re-run keeps its review in, and the file
# in it. The re-run posts that review if it ends without one of its own.
WITHHELD_ARTIFACT = "hardened-pr-review-withheld"
WITHHELD_FILE = "withheld.json"
# The row fields `load_review` and `run_url` read.
_WITHHELD_KEYS = (
    "status",
    "verdict",
    "summary",
    "extra",
    "review_run_id",
    "review_run_attempt",
)
HELD_BACK = (
    "This review was held back because the conversation changed while it ran. "
    "The re-review requested then ended without a review, so this one is "
    "posted and may not reflect the latest comments."
)
_RUN_ID = re.compile(r"/actions/runs/(\d+)")


def hold_back(path: Path, pr: int, sha: str, row: dict) -> None:
    keep = {k: row[k] for k in _WITHHELD_KEYS if k in row}
    path.write_text(json.dumps({"pr": pr, "sha": sha, "row": keep}))


def held_back(path: Path | None, pr: int, sha: str):
    """The (row, review) an earlier run held back for this commit, or None.
    The request comment naming that run can be edited by a maintainer, so the
    file must be for this PR and commit, and is checked like any row."""
    if path is None or not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text())
    except ValueError:
        return None
    if not isinstance(saved, dict) or (saved.get("pr"), saved.get("sha")) != (pr, sha):
        return None
    row = saved.get("row")
    review = load_review(row) if isinstance(row, dict) else None
    return (row, review) if review else None


def withheld_run(gh: GitHub, row: dict, pr: int, sha: str, author: str) -> str:
    """The run whose review this run should post if it has none of its own:
    the run named by the re-run request this run answers. "" otherwise."""
    if load_review(row) is not None or row.get("status") == "skipped_too_large":
        return ""
    if head_sha(gh, pr) != sha:
        return ""
    request = open_request(gh, pr, author)
    m = _RUN_ID.search((request or {}).get("body") or "")
    return m.group(1) if m else ""


def run(
    gh: GitHub,
    row: dict,
    pr: int,
    sha: str,
    opt_out: str,
    author: str,
    limits: tuple[int, int] | None = None,
    fetched_at: str = "",
    review_label: str = "in progress",
    done_label: str = "ready for review",
    withheld_out: Path | None = None,
    withheld_in: Path | None = None,
) -> int:
    """Post the review in `row`. A review held back for a re-run is written
    to `withheld_out`; with none in `row`, the one in `withheld_in` is posted."""
    if row.get("status") == "skipped_too_large":
        return decline(gh, pr, sha, author, opt_out, limits)
    review = load_review(row)
    current = head_sha(gh, pr)
    if current != sha:
        # A run for the newer head will handle it.
        print(f"head moved {sha} -> {current}; not posting a stale review")
        return 0
    if opted_out(gh, pr, opt_out):
        print(f"PR carries '{opt_out}'; not posting")
        return 0
    if review is None:
        held = held_back(withheld_in, pr, sha)
        if held is None:
            print(f"status={row.get('status')}; no review to post")
            return 0
        print(f"status={row.get('status')}; posting the review held back earlier")
        row, (verdict, summary, findings) = held
        review = verdict, f"{HELD_BACK}\n\n{summary}", findings
    link = run_url(gh.repo, row)
    if ask_for_rerun(gh, pr, sha, author, fetched_at, review_label, done_label, link):
        if withheld_out is not None and link:
            hold_back(withheld_out, pr, sha, row)
        return 0
    verdict, summary, findings = review
    clean = verdict == "ready_for_human_review"
    try:
        new_id = publish(gh, pr, sha, author, verdict, summary, findings, link)
    except GitHubError as exc:
        if not clean:
            raise
        warn(f"automated review not posted: {exc}")
        # Without our review id, spare this commit's requests (overlapping run).
        return clear_after_clean(gh, pr, sha, author, keep_commit=sha)
    if new_id is RETRACTED:
        return 0
    if new_id is None:
        return clear_after_clean(gh, pr, sha, author, keep_commit=sha) if clean else 0
    rc = 0
    if clean:
        rc = clear_after_clean(gh, pr, sha, author, older_than=new_id)
        # Hide the requests just dismissed; any still standing stay visible.
        try:
            hide_earlier(gh, pr, author, {"id": new_id, "state": "COMMENTED"})
        except GitHubError as exc:
            warn(f"could not hide the withdrawn reviews: {exc}")
    backfill(gh, pr, author, new_id)
    return rc


def clear_after_clean(
    gh: GitHub, pr: int, sha: str, author: str, keep_commit=None, older_than=None
) -> int:
    """Dismiss earlier change requests after a clean verdict; 1 if any may remain.

    A COMMENT does not clear them, and after `ready for review` no later push
    is reviewed, so a leftover request fails the step, as does an API error.
    """
    try:
        return _clear_after_clean(gh, pr, sha, author, keep_commit, older_than)
    except GitHubError as exc:
        print(
            "::error::could not confirm that earlier automated change requests "
            f"were withdrawn after a clean verdict; check the PR's reviews: {exc}"
        )
        return 1


def _clear_after_clean(gh, pr, sha, author, keep_commit, older_than) -> int:
    withdraw(
        gh,
        pr,
        author,
        f"Withdrawn: the automated review of {sha[:12]} found nothing blocking.",
        head=sha,
        keep_commit=keep_commit,
        older_than=older_than,
    )
    left = [
        r
        for r in standing_requests(gh, pr, author)
        if in_scope(r, keep_commit, older_than)
    ]
    # A moved head means a newer run owns the PR.
    if not left or head_sha(gh, pr) != sha:
        return 0
    for r in left:
        print(
            f"::error::change request {r.get('html_url', r['id'])} still stands "
            "after a clean verdict; dismiss it by hand"
        )
    return 1 if left else 0


RETRACTED = object()


def publish(gh, pr, sha, author, verdict, summary, findings, run_link: str = ""):
    """Post the review and hide earlier ones. Returns the new id, None if GitHub
    gave none, or RETRACTED if the head moved while posting."""
    findings = with_removed(gh, pr, findings[:MAX_FINDINGS])
    findings = with_discussions(gh, pr, author, findings)
    new = post(gh, pr, sha, verdict, summary, findings, run_link)
    print(f"posted automated review {new.get('id')}: {new.get('html_url')}")
    if not isinstance(new.get("id"), int):
        warn("GitHub returned no review id; leaving earlier reviews in place")
        return None
    # The id scopes the clean-verdict check, so cleanup errors must not lose it.
    try:
        return replace_earlier(gh, pr, sha, author, new)
    except GitHubError as exc:
        warn(f"posted review {new['id']}, but cleanup failed: {exc}")
        return new["id"]


def replace_earlier(gh, pr, sha, author, new):
    """Hide `new` if the head moved, else hide earlier reviews."""
    # Re-checked after posting: a newer run may already have posted a review
    # with a smaller id, which hiding by id would wrongly take down.
    current = head_sha(gh, pr)
    if current != sha:
        print(f"head moved {sha} -> {current} while posting; retracting this review")
        retract(gh, pr, new)
        return RETRACTED
    hide_earlier(gh, pr, author, new)
    return new["id"]


REPLACED = "Replaced: a newer automated review requests changes."


def hide_earlier(gh, pr, author, new):
    """Hide this workflow's reviews older than `new`.

    An earlier change request is hidden only if `new` requests changes too;
    otherwise it waits until `clear_after_clean` has dismissed it. Earlier
    requests by another login, hidden ones too, are dismissed first, since
    `new` does not replace them; one that cannot be dismissed is not hidden.
    """
    listing = gh.paged(f"/repos/{gh.repo}/pulls/{pr}/reviews")
    # Its state now, not when posted: an overlapping run may have dismissed it.
    now = next((r for r in listing if r.get("id") == new["id"]), new)
    replaced = now.get("state") == "CHANGES_REQUESTED"
    standing = set()
    for old in listing if replaced else []:
        if (
            old.get("state") != "CHANGES_REQUESTED"
            or login(old) == login(now)
            or not is_ours(old, author)
            or not isinstance(old.get("id"), int)
            or old["id"] >= new["id"]
        ):
            continue
        try:
            gh.request(
                "PUT",
                f"/repos/{gh.repo}/pulls/{pr}/reviews/{old['id']}/dismissals",
                {"message": REPLACED, "event": "DISMISS"},
            )
        except GitHubError as exc:
            warn(f"could not dismiss replaced review {old['id']}: {exc}")
            standing.add(old["id"])
    visible, _ = earlier_reviews(gh, pr, author, new["id"], listing)
    visible = [
        r
        for r in visible
        if (r.get("state") != "CHANGES_REQUESTED" or replaced)
        and r["id"] not in standing
    ]
    comments = pr_comments(gh, pr) if visible else None
    # Newest first; one failure does not stop the rest.
    for old in sorted(visible, key=lambda r: r["id"], reverse=True):
        try:
            take_down(gh, pr, old, comments)
        except GitHubError as exc:
            warn(f"could not hide review {old['id']}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--row-file", help="terminal.json from emit_row.py")
    mode.add_argument(
        "--withheld-run",
        metavar="ROW_FILE",
        help="print the run whose held-back review to post if ROW_FILE has none",
    )
    mode.add_argument(
        "--mark-pending",
        action="store_true",
        help="mark the newest automated review in progress for RUN_ID",
    )
    mode.add_argument(
        "--restore-pending",
        action="store_true",
        help="put back reviews still marked in progress for RUN_ID",
    )
    mode.add_argument(
        "--too-large",
        action="store_true",
        help="say the PR at REVIEWED_SHA is too large to review",
    )
    mode.add_argument(
        "--withdraw-opted-out",
        action="store_true",
        help="dismiss the automated change requests of a PR that opted out",
    )
    args = ap.parse_args()
    try:
        gh = GitHub(os.environ["GH_TOKEN"], os.environ["REPO"])
        if args.too_large:
            return decline(
                gh,
                int(os.environ["PR_NUMBER"]),
                os.environ["REVIEWED_SHA"],
                os.environ.get("REVIEW_AUTHOR", DEFAULT_AUTHOR),
                os.environ.get("OPT_OUT_LABEL", "no automated review"),
                size_limits(),
            )
        if args.withdraw_opted_out:
            withdraw_opted_out(
                gh,
                int(os.environ["PR_NUMBER"]),
                os.environ.get("REVIEW_AUTHOR", DEFAULT_AUTHOR),
                os.environ.get("OPT_OUT_LABEL", "no automated review"),
            )
            return 0
        if args.mark_pending or args.restore_pending:
            run_id = os.environ["RUN_ID"]
            if not run_id.isdigit():
                raise ValueError(f"RUN_ID is not a run id: {run_id!r}")
            pr = int(os.environ["PR_NUMBER"])
            author = os.environ.get("REVIEW_AUTHOR", DEFAULT_AUTHOR)
            if args.mark_pending:
                mark_pending(
                    gh,
                    pr,
                    os.environ["REVIEWED_SHA"],
                    author,
                    run_id,
                    os.environ.get("OPT_OUT_LABEL", "no automated review"),
                )
            else:
                restore_pending(gh, pr, author, run_id)
            return 0
        row = json.loads(Path(args.row_file or args.withheld_run).read_text())
        row = row if isinstance(row, dict) else {}
        if args.withheld_run:
            print(
                withheld_run(
                    gh,
                    row,
                    int(os.environ["PR_NUMBER"]),
                    os.environ["REVIEWED_SHA"],
                    os.environ.get("REVIEW_AUTHOR", DEFAULT_AUTHOR),
                )
            )
            return 0
        withheld_in = os.environ.get("WITHHELD_FILE")
        return run(
            gh,
            row,
            int(os.environ["PR_NUMBER"]),
            os.environ["REVIEWED_SHA"],
            os.environ.get("OPT_OUT_LABEL", "no automated review"),
            os.environ.get("REVIEW_AUTHOR", DEFAULT_AUTHOR),
            size_limits(),
            fetched_at=os.environ.get("CONVERSATION_FETCHED_AT", ""),
            review_label=os.environ.get("REVIEW_LABEL", "in progress"),
            done_label=os.environ.get("DONE_LABEL", "ready for review"),
            withheld_out=Path(WITHHELD_FILE),
            withheld_in=Path(withheld_in) if withheld_in else None,
        )
    except Exception as exc:  # noqa: BLE001 - an API failure never fails the job
        if args.withheld_run:
            # stderr: the workflow reads stdout as the run id.
            print(f"::warning::no held-back review: {exc!r}", file=sys.stderr)
            return 0
        if args.row_file or args.too_large:
            what = "posted"
        elif args.mark_pending:
            what = "marked"
        elif args.restore_pending:
            what = "put back"
        else:
            what = "withdrawn"
        warn(f"automated review not {what}: {exc!r}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
