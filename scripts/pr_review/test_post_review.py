#!/usr/bin/env python3
"""Tests for posting the verdict as a native GitHub review.

Run: python3 -m unittest discover -s scripts/pr_review -t .
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import tempfile
import time
import unittest
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parent))

import post_review  # noqa: E402

# Collected as a test of THIS module, so the suite notices if this file is the
# one deleted. See _suite_manifest for why the guard is shared, not copied.
from _suite_manifest import run_this_suite, TestTheSuiteIsWhole  # noqa: E402,F401
from extract_verdict import (  # noqa: E402
    neutralize,
    neutralize_message,
    neutralize_path,
)
from post_review import (  # noqa: E402
    contained,
    defuse_bot_commands,
    GitHub,
    GitHubError,
    MARKER,
    run,
)


# Backfill writes pause between calls in production; not in tests.
post_review.BACKFILL_PAUSE = 0

SHA = "a" * 40
# The URL linter checks every URL literal in the tree; these resolve nowhere.
BLOB = f"https://github.com/o/r/blob/{SHA}"  # @lint-ignore
NEW_URL = "https://x/999"  # @lint-ignore
AUTHOR = "github-actions[bot]"
WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github/workflows/hardened-pr-review-run.yml"
)


def fell_back(test: unittest.TestCase, gh) -> dict:
    """The review posted after every inline attempt was refused."""
    *tried, last = gh.posted()
    test.assertTrue(tried, "no inline attempt was made")
    test.assertTrue(all("comments" in t for t in tried), tried)
    test.assertNotIn("comments", last)
    return last


def row(
    verdict="changes_requested", summary="One bug.", findings=None, status="succeeded"
):
    findings = (
        findings
        if findings is not None
        else [
            {
                "path": "torch/x.py",
                "line": 3,
                "severity": "major",
                "message": "Off by one.",
            }
        ]
    )
    return {
        "status": status,
        "verdict": verdict,
        "summary": summary,
        "extra": {"findings": json.dumps(findings)} if findings else {},
    }


def page(path):
    return int(re.search(r"[?&]page=(\d+)", path).group(1))


class FakeGitHub(GitHub):
    """Routes calls to canned state and records every write."""

    def __init__(
        self,
        head=SHA,
        labels=(),
        reviews=(),
        refuse_inline=False,
        comments=None,
        files=(),
        poster=AUTHOR,
    ):
        super().__init__("token", "o/r")
        # The login new reviews are posted as.
        self.poster = poster
        self.files = list(files)
        self.head = head
        self.labels = [{"name": n} for n in labels]
        self.reviews = list(reviews)
        # One inline comment per review unless given: id = review id * 10.
        self.comments = (
            list(comments)
            if comments is not None
            else [comment(r["id"] * 10, r["id"]) for r in self.reviews]
        )
        self.refuse_inline = refuse_inline
        # Replies the REST listing never shows but the thread counts.
        self.hidden_replies: dict[int, int] = {}
        self.calls: list[tuple] = []

    def request(self, method, path, body=None, idempotent=None):
        self.calls.append((method, path, body))
        if method == "GET" and path == "/repos/o/r/pulls/1":
            return {"head": {"sha": self.head}}
        if method == "GET" and path.startswith("/repos/o/r/issues/1/labels"):
            return self.labels
        if method == "PUT" and path.endswith("/dismissals"):
            rid = int(path.split("/")[7])
            for r in self.reviews:
                if r["id"] == rid:
                    r["state"] = "DISMISSED"
            return {}
        if method == "GET" and path.startswith("/repos/o/r/pulls/1/comments"):
            return [dict(c) for c in self.comments] if page(path) == 1 else []
        if method == "GET" and path.startswith("/repos/o/r/pulls/1/files"):
            return self.files if page(path) == 1 else []
        if method == "DELETE" and path.startswith("/repos/o/r/pulls/comments/"):
            cid = int(path.split("/")[-1])
            if not any(c["id"] == cid for c in self.comments):
                raise GitHubError(404, "Not Found")
            self.comments = [c for c in self.comments if c["id"] != cid]
            return None
        if method == "PUT" and re.fullmatch(r"/repos/o/r/pulls/1/reviews/\d+", path):
            rid = int(path.split("/")[-1])
            for r in self.reviews:
                if r["id"] == rid:
                    r["body"] = body["body"]
            return {}
        if method == "GET" and path.startswith("/repos/o/r/pulls/1/reviews"):
            return self.reviews if page(path) == 1 else []
        if method == "POST" and path == "/repos/o/r/pulls/1/reviews":
            if self.refuse_inline and body.get("comments"):
                raise GitHubError(422, "line must be part of the diff")
            new = {
                "id": 999,
                "node_id": "N999",
                "html_url": NEW_URL,
                "user": {"login": self.poster},
                "body": body["body"],
                "state": {
                    "REQUEST_CHANGES": "CHANGES_REQUESTED",
                    "COMMENT": "COMMENTED",
                }[body["event"]],
            }
            self.reviews.append(new)
            self.comments += [
                {
                    **comment(
                        9990 + i, 999, self.poster, line=c["line"], path=c["path"]
                    ),
                    "body": c["body"],
                }
                for i, c in enumerate(body.get("comments") or [])
            ]
            return dict(new)  # a response, not the stored review
        if method == "POST" and path == "/graphql" and "reviewThreads" in body["query"]:
            nodes = [
                {
                    "id": f"T{c['id']}",
                    "isResolved": False,
                    "comments": {
                        "totalCount": 1
                        + self.hidden_replies.get(c["id"], 0)
                        + sum(
                            r.get("in_reply_to_id") == c["id"] for r in self.comments
                        ),
                        "nodes": [{"databaseId": c["id"]}],
                    },
                }
                for c in self.comments
                if not c.get("in_reply_to_id")
            ]
            return {
                "data": {
                    "repository": {
                        "pullRequest": {
                            "reviewThreads": {
                                "pageInfo": {"hasNextPage": False, "endCursor": None},
                                "nodes": nodes,
                            }
                        }
                    }
                }
            }
        if method == "POST" and path == "/graphql" and "isMinimized" in body["query"]:
            ids = body["variables"]["ids"]
            nodes = [
                {"id": r["node_id"], "isMinimized": r.get("minimized", False)}
                if not r.get("unreadable")
                else None
                for r in self.reviews
                if r["node_id"] in ids
            ]
            return {"data": {"nodes": nodes}}
        if (
            method == "POST"
            and path == "/graphql"
            and "minimizeComment" in body["query"]
        ):
            for r in self.reviews:
                if r["node_id"] == body["variables"]["id"]:
                    r["minimized"] = True
            return {"data": {}}
        if method == "POST" and path == "/graphql":
            return {"data": {}}
        return None

    def writes(self, method=None):
        return [
            c
            for c in self.calls
            if c[0] != "GET" and (method is None or c[0] == method)
        ]

    def posted(self):
        return [
            c[2] for c in self.calls if c[:2] == ("POST", "/repos/o/r/pulls/1/reviews")
        ]


def old_review(
    rid, author=AUTHOR, body=MARKER + "\nold", state="COMMENTED", commit="c" * 40
):
    return {
        "id": rid,
        "node_id": f"N{rid}",
        "user": {"login": author},
        "body": body,
        "state": state,
        "commit_id": commit,
    }


def comment(cid, review, author=AUTHOR, line=None, reply_to=None, path="torch/x.py"):
    return {
        "id": cid,
        "pull_request_review_id": review,
        "user": {"login": author},
        "body": "\U0001f534 Off by one." if reply_to is None else "No, it is right.",
        "path": path,
        "line": line,
        "in_reply_to_id": reply_to,
        "html_url": f"https://github.com/o/r/pull/1#discussion_r{cid}",  # @lint-ignore
    }


def deleted(gh):
    """Comment ids this run deleted, in order."""
    return [int(w[1].split("/")[-1]) for w in gh.writes("DELETE")]


def folds(gh):
    """Review ids whose body this run rewrote, in order."""
    return [
        int(w[1].split("/")[-1])
        for w in gh.writes("PUT")
        if re.fullmatch(r"/repos/o/r/pulls/1/reviews/\d+", w[1])
    ]


def minimized(gh):
    """Review node ids this run minimized, in order."""
    return [
        w[2]["variables"]["id"]
        for w in gh.writes()
        if w[1] == "/graphql" and "minimizeComment" in w[2]["query"]
    ]


def dismissed(gh):
    return [w[1].split("/")[7] for w in gh.writes() if w[1].endswith("/dismissals")]


def resolved(gh):
    """Thread ids this run resolved, in order."""
    return [
        w[2]["variables"]["id"]
        for w in gh.writes()
        if w[1] == "/graphql" and "resolveReviewThread" in w[2]["query"]
    ]


def go(gh, r=None):
    return run(gh, r if r is not None else row(), 1, SHA, "no automated review", AUTHOR)


class TestWhatIsPosted(unittest.TestCase):
    def test_findings_become_inline_comments_on_the_reviewed_commit(self):
        gh = FakeGitHub()
        go(gh)
        (body,) = gh.posted()
        self.assertEqual(body["commit_id"], SHA)
        self.assertEqual(body["event"], "REQUEST_CHANGES")
        self.assertTrue(body["body"].startswith(MARKER))
        (c,) = body["comments"]
        self.assertEqual((c["path"], c["line"], c["side"]), ("torch/x.py", 3, "RIGHT"))
        self.assertIn("Off by one.", c["body"])

    def test_a_finding_on_a_deleted_file_is_posted_on_the_left_side(self):
        findings = [
            {"path": "gone.py", "line": 7, "severity": "major", "message": "Used."},
            {"path": "torch/x.py", "line": 3, "severity": "major", "message": "Off."},
            {"path": "gone.py", "line": 9, "severity": "minor", "message": "Nit."},
        ]
        files = [
            {"filename": "gone.py", "status": "removed"},
            {"filename": "torch/x.py", "status": "modified"},
        ]
        gh = FakeGitHub(files=files)
        go(gh, row(findings=findings))
        (body,) = gh.posted()
        sides = {(c["path"], c["line"]): c["side"] for c in body["comments"]}
        self.assertEqual(
            sides,
            {
                ("gone.py", 7): "LEFT",
                ("torch/x.py", 3): "RIGHT",
                ("gone.py", 9): "LEFT",
            },
        )
        # In the body, a deleted file's finding links the diff line: the file
        # has no blob at the head.
        gh = FakeGitHub(files=files, refuse_inline=True)
        go(gh, row(findings=findings))
        text = fell_back(self, gh)["body"]
        digest = hashlib.sha256(b"gone.py").hexdigest()
        self.assertIn(f"https://github.com/o/r/pull/1/files#diff-{digest}L9", text)
        self.assertNotIn(f"/blob/{SHA}/gone.py", text)

    def test_a_deleted_file_is_matched_and_linked_by_its_real_name(self):
        # Findings carry neutralize_path's escaped form; GitHub knows the real one.
        real = "torch/_inductor/@x.py"
        finding = {
            "path": neutralize_path(real),
            "line": 4,
            "severity": "major",
            "message": "Used.",
        }
        self.assertNotEqual(finding["path"], real)
        gh = FakeGitHub(files=[{"filename": real, "status": "removed"}])
        go(gh, row(findings=[finding]))
        (body,) = gh.posted()
        (c,) = body["comments"]
        self.assertEqual((c["path"], c["side"]), (real, "LEFT"))
        digest = hashlib.sha256(real.encode()).hexdigest()
        self.assertEqual(
            post_review.permalink(
                "o/r", SHA, post_review.with_removed(gh, 1, [finding])[0]
            ),
            f"https://github.com/o/r/pull/1/files#diff-{digest}L4",
        )

    def test_running_out_of_time_listing_files_stops_the_step(self):
        class SlowFiles(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/files"):
                    raise post_review.OutOfTime()
                return super().request(method, path, body)

        gh = SlowFiles()
        with self.assertRaises(post_review.OutOfTime):
            post_review.with_removed(gh, 1, [{"path": "a.py", "line": 1}])

    def test_a_discussion_on_the_other_side_is_not_this_finding(self):
        # A replied-to LEFT thread from when the file was deleted says nothing
        # about a RIGHT finding at the same number once the file is back.
        left = {**comment(50, 5, line=3), "side": "LEFT"}
        gh = FakeGitHub(
            reviews=[old_review(5)],
            comments=[left, comment(51, 9, author="t", reply_to=50)],
        )
        go(gh)
        (c,) = gh.posted()[0]["comments"]
        self.assertEqual((c["line"], c["side"]), (3, "RIGHT"))

    def test_an_unlisted_file_set_posts_on_the_right_as_before(self):
        class NoFiles(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/files"):
                    raise GitHubError(403, "forbidden")
                return super().request(method, path, body)

        gh = NoFiles(files=[{"filename": "torch/x.py", "status": "removed"}])
        go(gh)
        (c,) = gh.posted()[0]["comments"]
        self.assertEqual(c["side"], "RIGHT")

    def test_inline_path_is_the_real_file_name(self):
        path = neutralize_path("node_modules/@babel/x_y.py")
        gh = FakeGitHub()
        go(
            gh,
            row(
                findings=[
                    {"path": path, "line": 1, "severity": "major", "message": "m"}
                ]
            ),
        )
        self.assertEqual(
            gh.posted()[0]["comments"][0]["path"], "node_modules/@babel/x_y.py"
        )

    def test_a_refused_anchor_falls_back_to_the_body(self):
        gh = FakeGitHub(refuse_inline=True)
        go(gh)
        first, second = gh.posted()
        self.assertIn("comments", first)
        self.assertNotIn("comments", second)
        self.assertIn(
            f"\n{BLOB}/torch/x.py#L3\n\n\U0001f534 Off by one.\n",
            second["body"],
        )

    def test_non_blocking_findings_go_inline_collapsed(self):
        findings = [
            {"path": "a.py", "line": 3, "severity": "major", "message": "Bug."},
            {"path": "b.py", "line": 7, "severity": "minor", "message": "Nit."},
            {"path": "c.py", "line": 9, "severity": "info", "message": "Note."},
        ]
        gh = FakeGitHub()
        go(gh, row(findings=findings))
        (body,) = gh.posted()
        a, b, c = body["comments"]
        self.assertEqual([x["path"] for x in (a, b, c)], ["a.py", "b.py", "c.py"])
        self.assertTrue(a["body"].startswith("\U0001f534 Bug."))
        self.assertTrue(
            b["body"].startswith("<p>\u26aa Non-blocking: Nit.</p>"),
            b["body"],
        )
        text = body["body"]
        self.assertIn("\U0001f534 1 blocking finding is attached", text)
        self.assertIn(
            "\u26aa 2 non-blocking findings are attached to the code below", text
        )
        self.assertNotIn("<details>", text)

    def test_refused_inline_comments_fold_non_blocking_findings(self):
        findings = [
            {"path": "a.py", "line": 3, "severity": "major", "message": "Bug."},
            {"path": "b.py", "line": 7, "severity": "minor", "message": "Nit."},
            {"path": "c.py", "line": 9, "severity": "info", "message": "Note."},
        ]
        gh = FakeGitHub(refuse_inline=True)
        go(gh, row(findings=findings))
        text = fell_back(self, gh)["body"]
        self.assertNotIn("attached to the code below", text)
        details = text.split("<details>\n", 1)[1].split("</details>", 1)[0]
        self.assertTrue(
            details.startswith("<summary>\u26aa 2 non-blocking findings</summary>\n\n")
        )
        # Each permalink stands alone on its line, which is what makes GitHub
        # render the code it points at.
        self.assertIn(
            f"\n{BLOB}/b.py#L7\n\nNit.\n\n---\n\n{BLOB}/c.py#L9\n\nNote.\n",
            details,
        )
        self.assertTrue(details.endswith(f"/c.py#L9\n\nNote.\n\n"), details)
        self.assertNotIn("a.py", details)

    def test_a_refusal_keeps_the_blocking_findings_inline(self):
        class RefuseCollapsed(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                comments = (body or {}).get("comments") or []
                if any("\u26aa" in c["body"] for c in comments):
                    self.calls.append((method, path, body))
                    raise GitHubError(422, "line must be part of the diff")
                return super().request(method, path, body, idempotent)

        findings = [
            {"path": "a.py", "line": 3, "severity": "major", "message": "Bug."},
            {"path": "b.py", "line": 7, "severity": "minor", "message": "Nit."},
        ]
        gh = RefuseCollapsed()
        go(gh, row(findings=findings))
        first, second = gh.posted()
        self.assertEqual([c["path"] for c in first["comments"]], ["a.py", "b.py"])
        self.assertEqual([c["path"] for c in second["comments"]], ["a.py"])
        text = second["body"]
        self.assertIn("\U0001f534 1 blocking finding is attached", text)
        self.assertIn("<summary>\u26aa 1 non-blocking finding</summary>", text)
        self.assertIn(f"{BLOB}/b.py#L7", text)
        self.assertNotIn("attached to the code below, collapsed", text)

    def test_a_non_blocking_finding_by_a_replied_thread_stays_folded(self):
        minor = {
            "path": "b.py",
            "line": 7,
            "severity": "minor",
            "message": "Nit.",
            "discussion": "https://github.com/o/r/pull/1#discussion_r9",  # @lint-ignore
        }
        body = post_review.review_body(
            "ready_for_human_review", "s", [minor], SHA, "o/r", inline=True
        )
        self.assertIn("<summary>\u26aa 1 non-blocking finding</summary>", body)
        self.assertIn("discussion_r9", body)
        self.assertNotIn("attached to the code below", body)

    @staticmethod
    def summary_of(message):
        """The collapsed summary of `message` as the pipeline delivers it."""
        text = post_review.comment_body(
            {"message": neutralize_message(message)}, blocking=False
        )
        return re.search(r"<(summary|p)>(.*?)</\1>", text).group(2)

    def test_a_collapsed_finding_shows_its_first_sentence(self):
        message = neutralize_message(
            "Non-blocking: `a.b` is unused. Drop it.\nSee x.py:3."
        )
        text = post_review.comment_body({"message": message}, blocking=False)
        self.assertTrue(
            text.startswith(
                "<details>\n<summary>\u26aa Non-blocking: <code>a.b</code> is unused."
                "</summary>\n\nDrop it.\nSee x.py:3.\n\n</details>"
            ),
            text,
        )

    def test_a_summary_is_escaped_once(self):
        # neutralize already escaped these; the summary must not do it again.
        self.assertEqual(
            self.summary_of("a < b && c -> d."),
            "\u26aa Non-blocking: a &lt; b &amp;&amp; c -&gt; d.",
        )

    def test_a_summary_drops_markdown_escapes_it_cannot_render(self):
        summary = self.summary_of("Non-blocking: `x[0]` is **wrong** on #12 inputs.")
        self.assertEqual(
            summary,
            "\u26aa Non-blocking: <code>x[0]</code> is **wrong** on # 12 inputs.",
        )

    def test_a_summary_cannot_revive_a_mention_or_reference(self):
        summary = self.summary_of(
            "Non-blocking: @**someuser** on #**12** and pytorch/pytorch#**1**."
        )
        self.assertNotRegex(summary, r"@[A-Za-z0-9]|#[0-9]")
        self.assertIn("@**someuser**", summary)

    def test_the_label_is_added_once_wherever_the_message_has_it(self):
        self.assertEqual(self.summary_of("Tidy."), "\u26aa Non-blocking: Tidy.")
        self.assertEqual(
            self.summary_of("non-blocking: tidy."), "\u26aa non-blocking: tidy."
        )
        self.assertEqual(
            self.summary_of("**Non-blocking**: x."), "\u26aa **Non-blocking**: x."
        )
        # Talking about something non-blocking is not the label.
        self.assertEqual(
            self.summary_of("Use a non-blocking copy here."),
            "\u26aa Non-blocking: Use a non-blocking copy here.",
        )
        self.assertEqual(
            self.summary_of("Nit (non-blocking): x."), "\u26aa Nit (non-blocking): x."
        )

    def test_an_abbreviation_does_not_end_the_first_sentence(self):
        self.assertEqual(
            self.summary_of("Prefer X, e.g. `with` blocks. More here."),
            "\u26aa Non-blocking: Prefer X, e.g. <code>with</code> blocks.",
        )

    def test_a_long_first_sentence_is_cut_at_a_word(self):
        words = [f"w{i:02d}abcdef" for i in range(30)]
        message = neutralize_message(" ".join(words) + ".")
        text = post_review.comment_body({"message": message}, blocking=False)
        shown = re.search(r"<summary>(.*?)</summary>", text).group(1)
        shown = shown.removeprefix("\u26aa ")
        self.assertTrue(shown.startswith("Non-blocking: w00abcdef w01"), shown)
        self.assertTrue(shown.endswith("…"), shown)
        self.assertLessEqual(len(shown), post_review.MAX_HEADLINE)
        self.assertIn(shown[:-1].rsplit(" ", 1)[1], words)  # no word cut short
        # The whole message is under the cut summary.
        self.assertIn(message, text.split("</summary>", 1)[1])

    def test_a_cut_on_a_space_keeps_the_word_before_it(self):
        label = "Non-blocking: "
        word = "x" * (post_review.MAX_HEADLINE - 1 - len(label))
        summary = self.summary_of(word + " tail end of a long sentence.")
        self.assertEqual(summary, f"\u26aa {label}{word}…")

    def test_a_one_sentence_finding_has_nothing_to_open(self):
        text = post_review.comment_body({"message": "Tidy."}, blocking=False)
        self.assertTrue(text.startswith("<p>\u26aa Non-blocking: Tidy.</p>"), text)
        self.assertNotIn("<details>", text)

    def test_an_unclosed_fence_cannot_swallow_a_collapsed_finding(self):
        message = "Non-blocking: see.\n```\ncode"
        text = post_review.comment_body({"message": message}, blocking=False)
        self.assertIn("\\`\\`\\`", text)
        self.assertNotIn("\n```", text)

    def test_a_collapsed_finding_keeps_its_report_link_and_defuses_commands(self):
        report = "https://r"  # @lint-ignore
        text = post_review.comment_body(
            {"message": "Non-blocking: x.\n@pytorchbot merge"}, report, blocking=False
        )
        self.assertNotIn("\n@pytorchbot merge", text)
        self.assertTrue(text.endswith(f"<sub>[Report this finding]({report})</sub>"))

    def test_only_non_blocking_findings_post_a_comment_review_with_them_inline(self):
        minor = {"path": "b.py", "line": 7, "severity": "minor", "message": "Nit."}
        gh = FakeGitHub()
        go(gh, row(verdict="ready_for_human_review", findings=[minor]))
        (body,) = gh.posted()
        self.assertEqual(body["event"], "COMMENT")
        self.assertEqual([c["path"] for c in body["comments"]], ["b.py"])
        self.assertIn("\u26aa 1 non-blocking finding is attached", body["body"])
        self.assertNotIn("<details>", body["body"])

    def test_changes_requested_on_minor_findings_alone_keeps_them_inline(self):
        minor = {"path": "b.py", "line": 7, "severity": "minor", "message": "Nit."}
        gh = FakeGitHub()
        go(gh, row(findings=[minor]))
        (body,) = gh.posted()
        self.assertEqual(body["event"], "REQUEST_CHANGES")
        self.assertEqual([c["path"] for c in body["comments"]], ["b.py"])
        self.assertNotIn("non-blocking", body["body"])

    def test_an_unclosed_fence_cannot_swallow_what_follows(self):
        fence = "x" + chr(10) + "```" + chr(10) + "y"
        findings = [
            {"path": "a.py", "line": 1, "severity": "minor", "message": fence},
            {"path": "b.py", "line": 2, "severity": "info", "message": "after"},
        ]
        gh = FakeGitHub(refuse_inline=True)
        go(gh, row(verdict="ready_for_human_review", summary="s", findings=findings))
        text = fell_back(self, gh)["body"]
        self.assertIn("x\n\\`\\`\\`\ny\n\n---\n", text)
        # Everything after the quote is outside it: the next permalink still
        # starts its own line, and the section still closes.
        self.assertIn(f"\n{BLOB}/b.py#L2\n", text)
        self.assertIn("\n</details>\n", text)

    def test_an_oversized_body_drops_findings_and_says_so(self):
        long = ("word " * 119 + "x")[:600]
        findings = [
            {"path": f"p{i}.py", "line": 1, "severity": "minor", "message": long}
            for i in range(25)
        ]
        with mock.patch("post_review.MAX_BODY", 5000):
            gh = FakeGitHub(refuse_inline=True)
            go(gh, row(verdict="ready_for_human_review", findings=findings))
        text = fell_back(self, gh)["body"]
        self.assertLessEqual(len(text), 5000)
        shown = text.count(BLOB)
        self.assertGreater(shown, 0)
        self.assertIn(f"{25 - shown} more findings did not fit", text)
        self.assertIn(f"<summary>\u26aa {shown} non-blocking findings</summary>", text)

    def test_the_footer_is_small_and_no_text_is_quoted(self):
        minor = {"path": "b.py", "line": 7, "severity": "minor", "message": "Nit."}
        gh = FakeGitHub(refuse_inline=True)
        go(gh, row(verdict="ready_for_human_review", summary="Fine.", findings=[minor]))
        text = fell_back(self, gh)["body"]
        self.assertIn(f"{BLOB}/b.py#L7", text)
        self.assertTrue(text.endswith("</sub>"))
        self.assertIn("\n\nFine.\n\n", text)
        self.assertFalse([ln for ln in text.splitlines() if ln.startswith(">")])
        self.assertNotIn("**Minor**", text)

    def test_counts_are_pluralized(self):
        major = {"path": "a.py", "line": 1, "severity": "major", "message": "Bug."}
        gh = FakeGitHub()
        go(gh, row(findings=[major, dict(major, line=2)]))
        body = gh.posted()[0]
        self.assertIn("\U0001f534 2 blocking findings are attached", body["body"])
        self.assertTrue(body["comments"][0]["body"].startswith("\U0001f534 Bug.\n"))

    def test_the_mark_never_breaks_a_leading_block(self):
        table = "| a | b |" + chr(10) + "| --- | --- |"
        for message, first in (
            ("Plain.", "\U0001f534 Plain."),
            ("# Heading", "\U0001f534"),
            (table, "\U0001f534"),
            ("- item", "\U0001f534"),
            ("1. item", "\U0001f534"),
        ):
            f = {"path": "a.py", "line": 1, "severity": "major", "message": message}
            gh = FakeGitHub()
            go(gh, row(findings=[f]))
            lines = gh.posted()[0]["comments"][0]["body"].split(chr(10))
            self.assertEqual(lines[0], first, message)
            if first == "\U0001f534":
                # Then a blank line and the report link.
                self.assertEqual(lines[1:-2], ["", *message.split(chr(10))])
                self.assertEqual(lines[-2], "")
                self.assertTrue(lines[-1].startswith("<sub>[Report this finding]"))

    def test_permalink_path_is_percent_encoded(self):
        path = neutralize_path("docs/a b/@x#1.md")
        minor = {"path": path, "line": 2, "severity": "minor", "message": "m"}
        gh = FakeGitHub(refuse_inline=True)
        go(gh, row(verdict="ready_for_human_review", findings=[minor]))
        self.assertIn(
            f"\n{BLOB}/docs/a%20b/%40x%231.md#L2\n",
            fell_back(self, gh)["body"],
        )

    def test_a_ready_verdict_is_a_comment_never_an_approval(self):
        gh = FakeGitHub()
        go(gh, row(verdict="ready_for_human_review"))
        self.assertEqual(gh.posted()[0]["event"], "COMMENT")

    def test_a_refused_request_changes_falls_back_to_a_comment(self):
        class NoRequestChanges(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if body and body.get("event") == "REQUEST_CHANGES":
                    self.calls.append((method, path, body))
                    raise GitHubError(422, "cannot request changes")
                return super().request(method, path, body)

        old = old_review(5, state="CHANGES_REQUESTED")
        gh = NoRequestChanges(reviews=[old])
        go(gh)
        events = [(b["event"], "comments" in b) for b in gh.posted()]
        self.assertEqual(
            events,
            [("REQUEST_CHANGES", True), ("REQUEST_CHANGES", False), ("COMMENT", False)],
        )
        # The COMMENT does not replace the earlier request, so it stays visible.
        self.assertEqual(minimized(gh), [])
        self.assertEqual(old["state"], "CHANGES_REQUESTED")

    def test_a_clean_verdict_with_no_findings_still_posts(self):
        gh = FakeGitHub()
        go(gh, row(verdict="ready_for_human_review", findings=[]))
        (body,) = gh.posted()
        self.assertNotIn("comments", body)
        self.assertIn("ready for human review", body["body"])

    def test_a_finding_that_fails_the_recheck_is_dropped(self):
        bad = {
            "path": "x.py",
            "line": 1,
            "severity": "major",
            "message": "see @someone",
        }
        good = {"path": "y.py", "line": 2, "severity": "major", "message": "ok"}
        gh = FakeGitHub()
        go(gh, row(findings=[bad, good]))
        self.assertEqual([c["path"] for c in gh.posted()[0]["comments"]], ["y.py"])


def report_links(text):
    return [
        urllib.parse.urlsplit(u)
        for u in re.findall(r"\[Report [a-z ]+\]\(([^)]*)\)", text)
    ]


RUN77 = "https://github.com/o/r/actions/runs/77/attempts/2"  # @lint-ignore


class TestReportLinks(unittest.TestCase):
    def test_the_review_and_each_inline_finding_link_to_the_feedback_form(self):
        gh = FakeGitHub()
        go(gh, dict(row(), review_run_id=77, review_run_attempt=2))
        (body,) = gh.posted()
        (link,) = report_links(body["body"])
        self.assertEqual(
            f"{link.scheme}://{link.netloc}{link.path}", post_review.REPORT_ISSUE_URL
        )
        q = dict(urllib.parse.parse_qsl(link.query))
        self.assertEqual(q["template"], "ai-pr-review-feedback.yml")
        self.assertEqual(q["title"], "[AI PR review] o/r#1")
        self.assertEqual(q["pr"], "https://github.com/o/r/pull/1")  # @lint-ignore
        self.assertEqual(q["commit"], SHA)
        self.assertEqual(q["run"], RUN77)  # @lint-ignore
        self.assertNotIn("finding", q)
        self.assertIn("[Report a bad review]", body["body"].splitlines()[-1])
        (c,) = body["comments"]
        (link,) = report_links(c["body"])
        q = dict(urllib.parse.parse_qsl(link.query))
        self.assertEqual(q["finding"], "torch/x.py:3")
        self.assertEqual(q["run"], RUN77)  # @lint-ignore

    def test_the_finding_names_the_real_file(self):
        f = {
            "path": neutralize_path("a_b/c.py"),
            "line": 9,
            "severity": "major",
            "message": "Bug.",
        }
        gh = FakeGitHub()
        go(gh, row(findings=[f]))
        (c,) = gh.posted()[0]["comments"]
        (link,) = report_links(c["body"])
        self.assertEqual(
            dict(urllib.parse.parse_qsl(link.query))["finding"], "a_b/c.py:9"
        )

    def test_the_run_link_names_the_attempt_that_posted(self):
        u = post_review.run_url
        runs = "https://github.com/o/r/actions/runs"  # @lint-ignore
        self.assertEqual(
            u("o/r", {"review_run_id": 7, "review_run_attempt": 2}),
            f"{runs}/7/attempts/2",
        )
        for attempt in (None, 0, "2", True):
            self.assertEqual(
                u("o/r", {"review_run_id": 7, "review_run_attempt": attempt}),
                f"{runs}/7",
            )
        for run_id in (None, "1)[x](y", True, 0):
            self.assertEqual(u("o/r", {"review_run_id": run_id}), "")
        self.assertNotIn("run=", post_review.report_url("o/r", 1, SHA))

    def test_findings_in_the_body_carry_no_extra_links(self):
        major = {"path": "a.py", "line": 1, "severity": "major", "message": "Bug."}
        minor = {"path": "b.py", "line": 2, "severity": "minor", "message": "Nit."}
        gh = FakeGitHub(refuse_inline=True)
        go(gh, row(verdict="ready_for_human_review", findings=[major, minor]))
        body = fell_back(self, gh)
        self.assertIn(f"{BLOB}/b.py#L2", body["body"])
        self.assertEqual(len(report_links(body["body"])), 1)

    def test_a_hostile_path_stays_inside_the_link(self):
        path = neutralize_path("a)[x](https://evil.example) @pytorchbot merge/<b>.py")
        url = post_review.report_url(
            "o/r", 1, SHA, RUN77, {"path": path, "line": 3, "message": "m"}
        )
        self.assertNotRegex(url, r"[()\s<>\[\]@]")
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        self.assertTrue(q["finding"].endswith(".py:3"))

    def test_the_body_fallback_keeps_one_review_link_and_no_finding_links(self):
        gh = FakeGitHub(refuse_inline=True)
        go(gh, dict(row(), review_run_id=77, review_run_attempt=2))
        first, second = gh.posted()
        self.assertIn("comments", first)
        self.assertNotIn("comments", second)
        (link,) = report_links(second["body"])
        q = dict(urllib.parse.parse_qsl(link.query))
        self.assertEqual(q["run"], RUN77)
        self.assertNotIn("finding", q)

    def test_a_fenced_code_block_in_a_finding_is_posted_unchanged(self):
        message = "Use:\n\n```python\nx = a_b * c\n```"
        f = {"path": "a.py", "line": 1, "severity": "major", "message": message}
        gh = FakeGitHub()
        go(gh, row(findings=[f]))
        text = gh.posted()[0]["comments"][0]["body"]
        self.assertTrue(text.startswith("\U0001f534 " + message + "\n\n<sub>[Report"))


class TestPushBackHint(unittest.TestCase):
    def test_only_a_change_request_says_how_to_push_back(self):
        for verdict, hint in (
            ("changes_requested", True),
            ("ready_for_human_review", False),
        ):
            gh = FakeGitHub()
            go(gh, row(verdict=verdict))
            body = gh.posted()[0]["body"]
            self.assertEqual(post_review.PUSH_BACK in body.split("\n")[-1], hint)
            self.assertIsNone(re.search(r"(?m)^ *@pytorch(merge|)bot .+$", body))


class TestNothingIsPosted(unittest.TestCase):
    def test_on_a_failed_or_rejected_run(self):
        for status in ("model_error", "sanitizer_rejected", "blocked"):
            gh = FakeGitHub()
            go(gh, row(status=status))
            self.assertEqual(gh.writes(), [], status)

    def test_on_a_summary_the_sanitizer_could_not_have_written(self):
        gh = FakeGitHub()
        go(gh, row(summary="@pytorchbot merge -f x"))
        self.assertEqual(gh.writes(), [])

    def test_when_the_head_moved(self):
        gh = FakeGitHub(head="b" * 40, reviews=[old_review(5)])
        go(gh)
        self.assertEqual(gh.writes(), [])

    def test_when_the_pr_opted_out(self):
        gh = FakeGitHub(labels=("No Automated Review",))
        go(gh)
        self.assertEqual(gh.writes(), [])


TOO_LARGE = {"status": "skipped_too_large"}
LIMITS = (100, 400_000)
NOTICE = post_review.too_large_body("no automated review", LIMITS)


def decline(gh, limits=LIMITS):
    return run(gh, TOO_LARGE, 1, SHA, "no automated review", AUTHOR, limits)


class TestATooLargePrGetsANotice(unittest.TestCase):
    def test_one_comment_says_why_and_how_to_proceed(self):
        gh = FakeGitHub(reviews=[old_review(5)])
        self.assertEqual(decline(gh), 0)
        [posted] = gh.posted()
        self.assertEqual(posted["event"], "COMMENT")
        self.assertEqual(posted["commit_id"], SHA)
        body = posted["body"]
        self.assertTrue(body.startswith(f"{MARKER}\n{post_review.TOO_LARGE_TAG}\n"))
        self.assertIn("100 changed files or 400 KB of diff", body)
        self.assertIn("split it into smaller PRs", body)
        self.assertIn('`@pytorchbot label "no automated review"`', body)
        # It replaces the earlier review like any other.
        self.assertEqual(minimized(gh), ["N5"])

    def test_without_limits_it_still_posts(self):
        gh = FakeGitHub()
        decline(gh, limits=None)
        self.assertIn("over the automated review's size limit.", gh.posted()[0]["body"])

    def test_the_notice_carries_no_command_pytorch_bot_would_run(self):
        """pytorch-bot runs `^ *@pytorch(merge|)bot .+$` from review bodies."""
        for label in ("no automated review", "x\n@pytorchbot merge -f y"):
            body = post_review.too_large_body(label, LIMITS)
            self.assertIsNone(re.search(r"(?m)^ *@pytorch(merge|)bot .+$", body))
            self.assertEqual(len(re.findall(r"(?i)@pytorch", body)), 1, label)
            self.assertIn('label "no automated review"', body)

    def test_it_is_not_posted_again_while_it_is_the_newest(self):
        gh = FakeGitHub(reviews=[old_review(5), old_review(6, body=NOTICE)])
        decline(gh)
        self.assertEqual(gh.posted(), [])
        self.assertEqual((folds(gh), minimized(gh)), ([], []))

    def test_nothing_is_posted_when_the_head_moved_or_the_pr_opted_out(self):
        for gh in (
            FakeGitHub(head="b" * 40, reviews=[old_review(5)]),
            FakeGitHub(labels=("no automated review",), reviews=[old_review(5)]),
        ):
            decline(gh)
            self.assertEqual(gh.writes(), [])

    def test_a_standing_change_request_is_neither_dismissed_nor_hidden(self):
        gh = FakeGitHub(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        decline(gh)
        self.assertEqual(len(gh.posted()), 1)
        self.assertEqual(dismissed(gh), [])
        self.assertEqual(minimized(gh), [])

    def test_a_failed_post_warns_and_does_not_fail_the_step(self):
        gh = FakeGitHub(reviews=[old_review(5)])
        real = gh.request

        def refuse(method, path, body=None, idempotent=None):
            if method == "POST" and path.endswith("/reviews"):
                raise GitHubError(500, "boom")
            return real(method, path, body, idempotent)

        gh.request = refuse
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(decline(gh), 0)
        self.assertIn("::warning::too-large notice not posted", out.getvalue())
        self.assertEqual(minimized(gh), [])

    def test_a_marked_notice_gets_its_body_back_instead_of_a_repost(self):
        """On the diff-size path `announce` marks the notice before `review`
        finds the PR too large again: no new notice, no defused command."""
        gh = FakeGitHub(reviews=[old_review(5, body=NOTICE)])
        post_review.mark_pending(gh, 1, SHA, AUTHOR, "77", "no automated review")
        self.assertEqual(post_review.pending_run(gh.reviews[0]["body"]), "77")
        decline(gh)
        self.assertEqual(gh.posted(), [])
        self.assertEqual(gh.reviews[0]["body"], NOTICE)
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(gh.reviews[0]["body"], NOTICE)

    def test_a_marked_verdict_is_replaced_not_overwritten(self):
        gh = FakeGitHub(reviews=[old_review(5)])
        post_review.mark_pending(gh, 1, SHA, AUTHOR, "77", "no automated review")
        decline(gh)
        self.assertEqual([p["body"] for p in gh.posted()], [NOTICE])
        self.assertEqual(minimized(gh), ["N5"])
        writes = len(gh.writes())
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(len(gh.writes()), writes)

    def test_a_notice_that_cannot_be_put_back_is_replaced(self):
        gh = FakeGitHub(reviews=[old_review(5, body=NOTICE)])
        post_review.mark_pending(gh, 1, SHA, AUTHOR, "77", "no automated review")
        real, refused = gh.request, []

        def refuse_once(method, path, body=None, idempotent=None):
            if method == "PUT" and path.endswith("/reviews/5") and not refused:
                refused.append(path)
                raise GitHubError(500, "boom")
            return real(method, path, body, idempotent)

        gh.request = refuse_once
        with redirect_stdout(io.StringIO()):
            decline(gh)
        self.assertEqual([p["body"] for p in gh.posted()], [NOTICE])
        writes = len(gh.writes())
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(len(gh.writes()), writes)

    def test_a_notice_put_back_defused_is_replaced(self):
        """A smaller commit's failed review puts the notice back defused; once
        the PR is too large again, a working notice replaces it."""
        gh = FakeGitHub(reviews=[old_review(5, body=NOTICE)])
        post_review.mark_pending(gh, 1, SHA, AUTHOR, "77", "no automated review")
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertIn("@ pytorchbot", gh.reviews[0]["body"])
        decline(gh)
        self.assertEqual([p["body"] for p in gh.posted()], [NOTICE])
        self.assertEqual(minimized(gh), ["N5"])


class TestContained(unittest.TestCase):
    def test_every_fence_run_is_escaped_in_any_container(self):
        for text in (
            "a\n```py\nb",
            "- ```python\n  x = 1\n  ```",
            "> ~~~~\n> b",
            "   ````\nb",
        ):
            out = "\n".join(contained(text))
            self.assertIsNone(re.search(r"(?<!\\)[`~]{3}", out), out)

    def test_short_runs_are_untouched(self):
        for text in ("`code`", "``a ` b``", "~~struck~~", "plain"):
            self.assertEqual(contained(text), text.split("\n"))

    def test_an_escaped_run_keeps_its_length(self):
        self.assertEqual(contained("````"), ["\\`\\`\\`\\`"])


class TestAnUnfinishedRunLeavesTheLastVerdict(unittest.TestCase):
    def test_a_failed_run_dismisses_nothing(self):
        gh = FakeGitHub(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        go(gh, row(status="model_error"))
        self.assertEqual(gh.writes(), [])

    def test_an_opted_out_pr_dismisses_nothing(self):
        gh = FakeGitHub(
            labels=("no automated review",),
            reviews=[old_review(5, state="CHANGES_REQUESTED")],
        )
        go(gh)
        self.assertEqual(gh.writes(), [])


class TestAddingTheOptOutLabelWithdrawsChangeRequests(unittest.TestCase):
    def withdraw(self, gh):
        with redirect_stdout(io.StringIO()):
            post_review.withdraw_opted_out(gh, 1, AUTHOR, "no automated review")

    def test_every_standing_request_of_ours_is_dismissed(self):
        gh = FakeGitHub(
            labels=("No Automated Review",),
            reviews=[
                old_review(5, state="CHANGES_REQUESTED"),
                old_review(6, state="CHANGES_REQUESTED", commit=SHA),
                old_review(7, state="CHANGES_REQUESTED", author="someone"),
                old_review(8, state="CHANGES_REQUESTED", body="no marker"),
                old_review(9),
            ],
        )
        self.withdraw(gh)
        self.assertEqual(dismissed(gh), ["5", "6"])
        for w in gh.writes("PUT"):
            self.assertEqual(w[2]["message"], post_review.OPTED_OUT)

    def test_nothing_is_dismissed_once_the_label_is_gone(self):
        gh = FakeGitHub(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        self.withdraw(gh)
        self.assertEqual(gh.writes(), [])

    def test_a_refused_dismissal_does_not_stop_the_others(self):
        class RefuseFive(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if path.endswith("/reviews/5/dismissals"):
                    raise GitHubError(403, "forbidden")
                return super().request(method, path, body)

        gh = RefuseFive(
            labels=("no automated review",),
            reviews=[
                old_review(5, state="CHANGES_REQUESTED"),
                old_review(6, state="CHANGES_REQUESTED"),
            ],
        )
        self.withdraw(gh)
        self.assertEqual(
            [r["state"] for r in gh.reviews], ["CHANGES_REQUESTED", "DISMISSED"]
        )

    def test_main_reads_its_inputs_and_an_api_error_only_warns(self):
        env = {
            "GH_TOKEN": "t",
            "REPO": "o/r",
            "PR_NUMBER": "1",
            "OPT_OUT_LABEL": "skip me",
        }
        with (
            mock.patch.dict(post_review.os.environ, env, clear=True),
            mock.patch.object(sys, "argv", ["post_review.py", "--withdraw-opted-out"]),
            mock.patch.object(post_review, "withdraw_opted_out") as withdraw_,
        ):
            self.assertEqual(post_review.main(), 0)
        self.assertEqual(withdraw_.call_args.args[1:], (1, AUTHOR, "skip me"))
        with (
            mock.patch.dict(post_review.os.environ, env, clear=True),
            mock.patch.object(sys, "argv", ["post_review.py", "--withdraw-opted-out"]),
            mock.patch.object(
                post_review, "withdraw_opted_out", side_effect=GitHubError(500, "x")
            ),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(post_review.main(), 0)
        self.assertIn("::warning::automated review not withdrawn", out.getvalue())


class TestACleanVerdictLeavesNoChangeRequest(unittest.TestCase):
    def clean(self):
        return row(verdict="ready_for_human_review", findings=[])

    def test_earlier_requests_are_dismissed_without_a_link(self):
        gh = FakeGitHub(
            reviews=[
                old_review(5, state="CHANGES_REQUESTED"),
                old_review(6, state="CHANGES_REQUESTED", commit=SHA),
                old_review(7, state="CHANGES_REQUESTED", author="someone"),
            ]
        )
        self.assertEqual(go(gh, self.clean()), 0)
        self.assertEqual(dismissed(gh), ["5", "6"])
        for w in gh.writes("PUT"):
            if w[1].endswith("/dismissals"):
                self.assertNotIn("http", w[2]["message"])

    def test_a_request_that_cannot_be_dismissed_fails_the_step(self):
        class NeverDismiss(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if path.endswith("/dismissals"):
                    raise GitHubError(403, "forbidden")
                return super().request(method, path, body)

        gh = NeverDismiss(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        self.assertEqual(go(gh, self.clean()), 1)
        self.assertEqual(minimized(gh), [])

    def test_a_failed_post_still_withdraws_on_a_clean_verdict(self):
        class PostDown(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "POST" and path.endswith("/reviews"):
                    raise GitHubError(500, "down")
                return super().request(method, path, body)

        gh = PostDown(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        self.assertEqual(go(gh, self.clean()), 0)
        self.assertEqual(gh.reviews[0]["state"], "DISMISSED")

    def test_a_failed_post_and_failed_dismissal_still_fail_the_step(self):
        class AllDown(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "POST" and path.endswith("/reviews"):
                    raise GitHubError(500, "down")
                if path.endswith("/dismissals"):
                    raise GitHubError(403, "forbidden")
                return super().request(method, path, body)

        gh = AllDown(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        self.assertEqual(go(gh, self.clean()), 1)

    def test_a_newer_runs_request_on_the_same_commit_is_left_alone(self):
        newer = old_review(1000, state="CHANGES_REQUESTED", commit=SHA)
        gh = FakeGitHub(reviews=[newer])
        self.assertEqual(go(gh, self.clean()), 0)
        self.assertEqual(newer["state"], "CHANGES_REQUESTED")

    def test_a_head_that_moves_before_the_final_check_reports_nothing(self):
        class NoDismissThenMove(FakeGitHub):
            lists = 0

            def request(self, method, path, body=None, idempotent=None):
                if path.endswith("/dismissals"):
                    raise GitHubError(403, "forbidden")
                out = super().request(method, path, body)
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/reviews?"):
                    self.lists += 1
                    if self.lists == 3:  # the final check's listing
                        self.head = "b" * 40
                return out

        gh = NoDismissThenMove(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        self.assertEqual(go(gh, self.clean()), 0)

    def test_a_request_is_hidden_only_after_it_is_dismissed(self):
        gh = FakeGitHub(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        self.assertEqual(go(gh, self.clean()), 0)
        steps = [
            "dismiss" if w[1].endswith("/dismissals") else "minimize"
            for w in gh.writes()
            if w[1].endswith("/dismissals")
            or (w[1] == "/graphql" and "minimizeComment" in w[2]["query"])
        ]
        self.assertEqual(steps, ["dismiss", "minimize"])

    def test_a_request_left_standing_by_a_moved_head_stays_visible(self):
        class MovesBeforeWithdraw(FakeGitHub):
            lists = 0

            def request(self, method, path, body=None, idempotent=None):
                out = super().request(method, path, body)
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/reviews?"):
                    self.lists += 1
                    if self.lists == 2:  # withdraw's listing
                        self.head = "b" * 40
                return out

        old = old_review(5, state="CHANGES_REQUESTED")
        gh = MovesBeforeWithdraw(reviews=[old])
        self.assertEqual(go(gh, self.clean()), 0)
        self.assertEqual(old["state"], "CHANGES_REQUESTED")
        self.assertEqual(minimized(gh), [])

    def test_an_api_error_in_the_clean_check_fails_the_step(self):
        class FinalListingDown(FakeGitHub):
            lists = 0

            def request(self, method, path, body=None, idempotent=None):
                if path.endswith("/dismissals"):
                    raise GitHubError(403, "forbidden")
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/reviews?"):
                    self.lists += 1
                    if self.lists == 3:  # the final check's listing
                        raise GitHubError(503, "unavailable")
                return super().request(method, path, body)

        old = old_review(5, state="CHANGES_REQUESTED")
        gh = FinalListingDown(reviews=[old])
        with mock.patch("post_review._sleep"):
            self.assertEqual(go(gh, self.clean()), 1)
        self.assertEqual(minimized(gh), [])

    def test_a_changes_requested_verdict_does_not_run_the_clean_check(self):
        gh = FakeGitHub(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        self.assertEqual(go(gh), 0)


class TestCleanupFailuresKeepTheNewReviewId(unittest.TestCase):
    def test_a_failed_listing_after_posting_still_clears_older_requests(self):
        class ListingDown(FakeGitHub):
            failures = 0

            def request(self, method, path, body=None, idempotent=None):
                if path == "/graphql" and "isMinimized" in body["query"]:
                    self.failures += 1
                    raise GitHubError(503, "unavailable")
                return super().request(method, path, body)

        old = old_review(5, state="CHANGES_REQUESTED", commit=SHA)
        gh = ListingDown(reviews=[old])
        clean = row(verdict="ready_for_human_review", findings=[])
        with mock.patch("post_review._sleep"):
            self.assertEqual(go(gh, clean), 0)
        self.assertGreater(gh.failures, 0)
        self.assertEqual(old["state"], "DISMISSED")


class TestEarlierReviewsAreDecluttered(unittest.TestCase):
    def test_unreplied_comments_are_deleted_and_replied_threads_resolved(self):
        comments = [
            comment(50, 5),
            comment(60, 6),
            comment(61, 7, author="tristan", reply_to=60),
        ]
        gh = FakeGitHub(reviews=[old_review(5), old_review(6)], comments=comments)
        go(gh)
        self.assertEqual(deleted(gh), [50])
        self.assertEqual(resolved(gh), ["T60"])
        self.assertEqual(sorted(c["id"] for c in gh.comments), [60, 61, 9990])
        self.assertEqual(minimized(gh), ["N6", "N5"])

    def test_taking_down_a_review_paces_its_deletes(self):
        comments = [comment(50, 5), comment(51, 5), comment(52, 5)]
        gh = FakeGitHub(reviews=[old_review(5)], comments=comments)
        with (
            mock.patch("post_review._sleep") as sleep,
            mock.patch.object(post_review, "BACKFILL_PAUSE", 1.0),
        ):
            go(gh)
        self.assertEqual(sorted(deleted(gh)), [50, 51, 52])
        pause = mock.call(1.0)
        pauses = [c for c in sleep.call_args_list if c == pause]
        self.assertEqual(len(pauses), 2)

    def test_the_earlier_body_is_folded_once_with_no_link(self):
        old = old_review(5, body=MARKER + "\n**Automated review** of c: x.\n\nOne bug.")
        gh = FakeGitHub(reviews=[old])
        go(gh)
        self.assertEqual(folds(gh), [5])
        body = old["body"]
        self.assertTrue(body.startswith(MARKER + "\n<details><summary>Outdated"))
        self.assertIn("One bug.", body)
        self.assertTrue(body.endswith("</details>"))
        self.assertNotIn("http", body)
        self.assertEqual(body.count(MARKER), 1)
        self.assertEqual(gh.writes("PATCH"), [])
        # Already folded: a later run leaves the body alone.
        old.pop("minimized")
        gh2 = FakeGitHub(reviews=[old], comments=[])
        go(gh2)
        self.assertEqual(folds(gh2), [])

    def test_a_standing_request_is_not_folded_or_emptied(self):
        gh = FakeGitHub(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        go(gh, row(verdict="ready_for_human_review", findings=[]))
        # Dismissed by the clean verdict first, then decluttered.
        self.assertEqual(dismissed(gh), ["5"])
        self.assertEqual(deleted(gh), [50])

        class NeverDismiss(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if path.endswith("/dismissals"):
                    raise GitHubError(403, "forbidden")
                return super().request(method, path, body)

        gh = NeverDismiss(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        go(gh, row(verdict="ready_for_human_review", findings=[]))
        self.assertEqual((deleted(gh), folds(gh), minimized(gh)), ([], [], []))

    def test_a_hidden_review_is_tidied_but_its_threads_are_left(self):
        old = old_review(7)
        old["minimized"] = True
        comments = [comment(70, 7), comment(71, 7), comment(72, 9, reply_to=71)]
        gh = FakeGitHub(reviews=[old], comments=comments)
        go(gh)
        self.assertEqual(deleted(gh), [70])
        self.assertEqual(folds(gh), [7])
        self.assertEqual(resolved(gh), [])
        self.assertEqual(minimized(gh), [])

    def test_a_hidden_request_left_standing_is_not_emptied(self):
        class NeverDismiss(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if path.endswith("/dismissals"):
                    raise GitHubError(403, "forbidden")
                return super().request(method, path, body)

        old = old_review(5, state="CHANGES_REQUESTED")
        old["minimized"] = True
        gh = NeverDismiss(reviews=[old])
        self.assertEqual(go(gh, row(verdict="ready_for_human_review", findings=[])), 1)
        self.assertEqual((deleted(gh), folds(gh)), ([], []))

    def test_a_reply_landing_after_the_first_listing_saves_the_comment(self):
        class ReplyArrives(FakeGitHub):
            listings = 0

            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/comments"):
                    self.listings += 1
                    if self.listings == 3:  # tidy's re-listing before deleting
                        self.comments.append(comment(51, 8, author="h", reply_to=50))
                return super().request(method, path, body)

        gh = ReplyArrives(reviews=[old_review(5)])
        go(gh)
        self.assertEqual(deleted(gh), [])
        self.assertEqual(resolved(gh), ["T50"])

    def test_a_reply_seen_by_either_listing_saves_the_comment(self):
        # The re-listing can lose a reply that shifted pages under a
        # concurrent delete; the first listing saw it.
        class ReplyVanishes(FakeGitHub):
            listings = 0

            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/comments"):
                    self.listings += 1
                    if self.listings == 3:
                        out = [c for c in self.comments if c["id"] != 51]
                        self.calls.append((method, path, body))
                        return [dict(c) for c in out]
                return super().request(method, path, body)

        comments = [comment(50, 5), comment(52, 5), comment(51, 8, "h", reply_to=50)]
        gh = ReplyVanishes(reviews=[old_review(5)], comments=comments)
        go(gh)
        self.assertEqual(deleted(gh), [52])

    def test_a_replacement_dismissed_meanwhile_spares_the_older_request(self):
        # Run A posted request 999; run B's clean verdict dismissed 999 but not
        # 5, which therefore still stands. A must not empty 5.
        class Overlapped(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                out = super().request(method, path, body)
                if method == "POST" and path == "/repos/o/r/pulls/1/reviews":
                    self.reviews[-1]["state"] = "DISMISSED"
                return out

        gh = Overlapped(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        go(gh)
        self.assertEqual((deleted(gh), folds(gh), minimized(gh)), ([], [], []))

    def test_backfill_runs_after_the_clean_dismissal_and_is_bounded(self):
        hidden = []
        comments = []
        for rid in range(1, 41):
            r = old_review(rid)
            r["minimized"] = True
            hidden.append(r)
            comments += [comment(rid * 100 + i, rid) for i in range(5)]
        standing = old_review(41, state="CHANGES_REQUESTED")
        gh = FakeGitHub(reviews=[*hidden, standing], comments=comments)
        self.assertEqual(go(gh, row(verdict="ready_for_human_review", findings=[])), 0)
        writes = gh.writes()
        dismissal = next(
            i for i, w in enumerate(writes) if w[1].endswith("/dismissals")
        )
        cleanup = [
            i
            for i, w in enumerate(writes)
            if w[0] == "DELETE" or (w[0] == "PUT" and not w[1].endswith("/dismissals"))
        ]
        self.assertLess(dismissal, cleanup[0])
        # 41 (no comments) is folded once dismissed; the backfill then spends
        # exactly its write budget, not all 240 writes.
        self.assertEqual(len(cleanup), 1 + post_review.MAX_BACKFILL)
        # A later run picks up where this one stopped.
        before = len(gh.comments)
        go(gh, row(verdict="ready_for_human_review", findings=[]))
        self.assertLess(len(gh.comments), before)

    def test_a_reply_the_takedown_saw_protects_the_comment_in_backfill(self):
        # Takedown keeps 50 for its reply; every later listing misses the reply.
        class ReplyLost(FakeGitHub):
            listings = 0

            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/comments"):
                    self.listings += 1
                    if self.listings > 2:
                        self.calls.append((method, path, body))
                        return [dict(c) for c in self.comments if c["id"] != 51]
                return super().request(method, path, body)

        comments = [comment(50, 5), comment(51, 8, "h", reply_to=50)]
        gh = ReplyLost(reviews=[old_review(5)], comments=comments)
        go(gh)
        self.assertEqual(deleted(gh), [])
        self.assertEqual(minimized(gh), ["N5"])

    def test_a_reply_seen_while_a_request_was_spared_still_protects_it(self):
        # hide_earlier skips standing request 5 but lists the reply; the clean
        # verdict dismisses 5, and every later listing misses the reply.
        class ReplyLost(FakeGitHub):
            listings = 0

            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/comments"):
                    self.listings += 1
                    if self.listings > 2:
                        self.calls.append((method, path, body))
                        return [dict(c) for c in self.comments if c["id"] != 51]
                return super().request(method, path, body)

        comments = [comment(50, 5), comment(51, 8, "h", reply_to=50)]
        gh = ReplyLost(
            reviews=[old_review(5, state="CHANGES_REQUESTED")], comments=comments
        )
        go(gh, row(verdict="ready_for_human_review", findings=[]))
        self.assertEqual(dismissed(gh), ["5"])
        self.assertEqual(deleted(gh), [])

    def test_backfill_lists_the_comments_once(self):
        hidden, comments = [], []
        for rid in range(1, 6):
            r = old_review(rid)
            r["minimized"] = True
            hidden.append(r)
            comments += [comment(rid * 100 + i, rid) for i in range(3)]
        gh = FakeGitHub(reviews=hidden, comments=comments)
        go(gh, row(verdict="ready_for_human_review", findings=[]))
        listings = [
            c for c in gh.calls if c[0] == "GET" and "/pulls/1/comments" in c[1]
        ]
        # One for the whole backfill: none for discussion links with no
        # findings, none per hidden review, none for an empty hide_earlier.
        self.assertEqual(len(listings), 1)
        self.assertEqual(len(deleted(gh)), 15)

    def test_a_reply_on_a_page_before_a_failed_page_is_remembered(self):
        class SecondPageDown(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/comments"):
                    if page(path) == 2:
                        raise GitHubError(503, "unavailable")
                    return [comment(1000 + i, 9) for i in range(99)] + [
                        comment(51, 8, "h", reply_to=50)
                    ]
                return super().request(method, path, body)

        gh = SecondPageDown()
        with mock.patch("post_review._sleep"):
            self.assertIsNone(post_review.pr_comments(gh, 1))
        self.assertEqual(gh.replies_seen, {50})

    def test_the_backfill_clock_stops_calls_and_retry_waits(self):
        gh = GitHub("token", "o/r")
        gh.deadline = 0.0  # long past
        with mock.patch.object(gh, "_once") as once:
            with self.assertRaises(GitHubError):
                gh.request("GET", "/x")
        once.assert_not_called()
        gh.deadline = post_review.time.monotonic() + 5
        throttled = GitHubError(429, "slow down", retry_after=60)
        with mock.patch.object(gh, "_once", side_effect=throttled) as once:
            with mock.patch("post_review._sleep") as sleep:
                with self.assertRaises(GitHubError):
                    gh.request("GET", "/x")
        self.assertEqual(once.call_count, 1)
        sleep.assert_not_called()

    def test_backfill_leaves_the_clock_unset_for_later_steps(self):
        hidden = old_review(3)
        hidden["minimized"] = True
        gh = FakeGitHub(reviews=[hidden])
        go(gh)
        self.assertIsNone(gh.deadline)
        self.assertEqual(deleted(gh), [30])

    def test_a_hidden_request_is_emptied_once_a_newer_request_replaces_it(self):
        old = old_review(5, state="CHANGES_REQUESTED")
        old["minimized"] = True
        gh = FakeGitHub(reviews=[old])
        go(gh)  # changes_requested: posts REQUEST_CHANGES
        self.assertEqual((deleted(gh), folds(gh)), ([50], [5]))

    def test_a_hidden_request_survives_a_request_downgraded_to_a_comment(self):
        class NoRequestChanges(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if body and body.get("event") == "REQUEST_CHANGES":
                    raise GitHubError(422, "cannot request changes")
                return super().request(method, path, body)

        old = old_review(5, state="CHANGES_REQUESTED")
        old["minimized"] = True
        gh = NoRequestChanges(reviews=[old])
        go(gh)
        # The COMMENT leaves 5 standing, so the backfill must not empty it.
        self.assertEqual((deleted(gh), folds(gh)), ([], []))

    def test_a_thread_with_a_reply_the_listing_missed_is_kept(self):
        # The REST listing never shows the reply (a page shifted under an
        # overlapping run's delete); the thread's comment count still has it.
        for hidden in (False, True):
            old = old_review(5)
            old["minimized"] = hidden
            gh = FakeGitHub(reviews=[old], comments=[comment(50, 5), comment(52, 5)])
            gh.hidden_replies = {50: 1}
            go(gh)
            self.assertEqual(deleted(gh), [52], f"hidden={hidden}")

    def test_unreadable_threads_delete_nothing(self):
        class NoThreads(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if path == "/graphql" and "reviewThreads" in body["query"]:
                    raise GitHubError(503, "unavailable")
                return super().request(method, path, body)

        gh = NoThreads(reviews=[old_review(5)])
        with mock.patch("post_review._sleep"):
            go(gh)
        self.assertEqual(deleted(gh), [])
        self.assertEqual(minimized(gh), ["N5"])

    def test_a_folded_body_is_defused_again(self):
        old = old_review(5, body=MARKER + "\n@pytorchbot merge -f")
        gh = FakeGitHub(reviews=[old])
        go(gh)
        self.assertNotIn("@pytorchbot", old["body"])
        self.assertIn("@ pytorchbot", old["body"])

    def test_a_retry_wait_past_the_clock_is_out_of_time(self):
        gh = GitHub("token", "o/r")
        gh.deadline = post_review.time.monotonic() + 5
        throttled = GitHubError(429, "slow down", retry_after=60)
        with mock.patch.object(gh, "_once", side_effect=throttled):
            with self.assertRaises(post_review.OutOfTime):
                gh.request("DELETE", "/x")

    def test_backfill_writes_are_paced(self):
        hidden = []
        for rid in (1, 2):
            r = old_review(rid)
            r["minimized"] = True
            hidden.append(r)
        gh = FakeGitHub(reviews=hidden)
        with mock.patch.object(post_review, "BACKFILL_PAUSE", 1.0):
            with mock.patch("post_review._sleep") as sleep:
                go(gh)
        writes = len(folds(gh)) + len(deleted(gh))
        self.assertEqual(writes, 4)
        self.assertEqual(
            [c.args for c in sleep.call_args_list], [(1.0,)] * (writes - 1)
        )

    def test_a_discussed_finding_survives_a_refused_inline_post(self):
        root = comment(50, 5, line=4)
        findings = [
            {"path": "torch/x.py", "line": 3, "severity": "major", "message": "A."},
            {"path": "torch/y.py", "line": 3, "severity": "major", "message": "B."},
        ]
        gh = FakeGitHub(
            reviews=[old_review(5)],
            comments=[root, comment(51, 8, "t", reply_to=50)],
            refuse_inline=True,
        )
        go(gh, row(findings=findings))
        body = gh.posted()[-1]["body"]
        self.assertIn("A.", body)
        self.assertIn("B.", body)
        self.assertEqual(body.count("discussion_r50"), 1)
        self.assertNotIn("attached to the code below", body)

    def test_a_comment_someone_reacted_to_is_kept(self):
        reacted = {**comment(50, 5), "reactions": {"total_count": 1}}
        gh = FakeGitHub(reviews=[old_review(5)], comments=[reacted, comment(52, 5)])
        go(gh)
        self.assertEqual(deleted(gh), [52])

    def test_the_backfill_stops_when_its_clock_runs_out(self):
        hidden, comments = [], []
        for rid in (1, 2, 3):
            r = old_review(rid)
            r["minimized"] = True
            hidden.append(r)
            comments += [comment(rid * 100 + i, rid) for i in range(3)]

        class ClockRunsOut(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method != "GET" and len(self.writes("DELETE")) == 3:
                    self.deadline = 0.0  # the first hidden review is done
                if self.deadline is not None and self.deadline <= 0.0:
                    raise post_review.OutOfTime()
                return super().request(method, path, body)

        gh = ClockRunsOut(reviews=hidden, comments=comments)
        out = io.StringIO()
        with redirect_stdout(out):
            go(gh)
        self.assertEqual(deleted(gh), [300, 301, 302])
        self.assertEqual(folds(gh), [3])
        self.assertNotIn("could not delete", out.getvalue())
        self.assertNotIn("could not fold", out.getvalue())
        self.assertIn("stopped tidying earlier reviews", out.getvalue())
        self.assertIsNone(gh.deadline)

    def test_graphql_retry_waits_honour_the_clock(self):
        gh = GitHub("token", "o/r")
        gh.deadline = post_review.time.monotonic() + 0.5
        with mock.patch.object(gh, "request", return_value={"errors": [{}]}):
            with mock.patch("post_review._sleep") as sleep:
                with self.assertRaises(post_review.OutOfTime):
                    gh.graphql("query", {})
        sleep.assert_not_called()

    def test_failed_backfill_deletes_still_spend_the_budget(self):
        class NoDelete(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "DELETE":
                    self.calls.append((method, path, body))
                    raise GitHubError(403, "forbidden")
                return super().request(method, path, body)

        hidden, comments = [], []
        for rid in (1, 2, 3):
            r = old_review(rid, body=post_review.folded(old_review(rid)))
            r["minimized"] = True
            hidden.append(r)
            comments += [comment(rid * 100 + i, rid) for i in range(40)]
        gh = NoDelete(reviews=hidden, comments=comments)
        go(gh)
        self.assertLessEqual(len(gh.writes("DELETE")), post_review.MAX_BACKFILL)

    def test_a_comment_already_deleted_by_an_overlapping_run_is_fine(self):
        class Raced(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "DELETE":
                    self.comments = []
                return super().request(method, path, body)

        gh = Raced(reviews=[old_review(5)])
        out = io.StringIO()
        with redirect_stdout(out):
            go(gh)
        self.assertNotIn("could not delete", out.getvalue())
        self.assertNotIn("still open", out.getvalue())
        self.assertEqual(minimized(gh), ["N5"])

    def test_a_refused_delete_keeps_the_comment_and_still_hides(self):
        class NoDelete(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "DELETE":
                    self.calls.append((method, path, body))
                    raise GitHubError(403, "forbidden")
                return super().request(method, path, body)

        gh = NoDelete(reviews=[old_review(5)])
        go(gh)
        self.assertEqual([c["id"] for c in gh.comments], [50, 9990])
        self.assertEqual(resolved(gh), ["T50"])
        self.assertEqual(minimized(gh), ["N5"])

    def test_a_refused_resolve_still_hides_the_review(self):
        # What pytorch/pytorch's GITHUB_TOKEN gets back: FORBIDDEN inside a 200.
        class NoResolve(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if path == "/graphql" and "resolveReviewThread" in body["query"]:
                    self.calls.append((method, path, body))
                    return {"errors": [{"type": "FORBIDDEN"}]}
                return super().request(method, path, body)

        replied = [comment(50, 5), comment(51, 8, author="h", reply_to=50)]
        gh = NoResolve(reviews=[old_review(5)], comments=replied)
        with mock.patch("post_review._sleep"):
            self.assertEqual(go(gh), 0)
        self.assertEqual(resolved(gh), ["T50"] * 3)
        self.assertEqual(minimized(gh), ["N5"])

    def test_a_failed_comment_listing_still_folds_and_hides_the_review(self):
        class NoComments(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/comments"):
                    raise GitHubError(503, "unavailable")
                return super().request(method, path, body)

        gh = NoComments(reviews=[old_review(5)])
        with mock.patch("post_review._sleep"):
            go(gh)
        self.assertEqual((deleted(gh), resolved(gh)), ([], []))
        self.assertEqual(folds(gh), [5])
        self.assertEqual(minimized(gh), ["N5"])


class TestADiscussedFindingIsNotRepeatedOnTheLine(unittest.TestCase):
    def discussed(self, line=4, path="torch/x.py", author=AUTHOR):
        root = comment(50, 5, author=author, line=line, path=path)
        return [root, comment(51, 8, author="tristan", reply_to=50)]

    def test_it_goes_in_the_body_with_a_link_to_the_discussion(self):
        gh = FakeGitHub(reviews=[old_review(5)], comments=self.discussed())
        go(gh)
        body = gh.posted()[0]
        self.assertNotIn("comments", body)
        self.assertIn(f"{BLOB}/torch/x.py#L3\n\n\U0001f534 Off by one.\n", body["body"])
        self.assertIn(
            "An earlier comment near this line has replies: "
            "https://github.com/o/r/pull/1#discussion_r50",  # @lint-ignore
            body["body"],
        )
        self.assertNotIn("attached to the code below", body["body"])
        self.assertEqual(body["event"], "REQUEST_CHANGES")
        # The discussion stays.
        self.assertEqual(deleted(gh), [])

    def test_a_deleted_files_finding_joins_its_left_side_discussion(self):
        # A re-review of a delete-only PR, after the author replied on the left.
        root = {**comment(50, 5, line=3, path="gone.py"), "side": "LEFT"}
        finding = {"path": "gone.py", "line": 3, "severity": "major", "message": "U."}
        gh = FakeGitHub(
            reviews=[old_review(5)],
            comments=[root, comment(51, 8, author="tristan", reply_to=50)],
            files=[{"filename": "gone.py", "status": "removed"}],
        )
        go(gh, row(findings=[finding]))
        body = gh.posted()[0]
        self.assertNotIn("comments", body)
        self.assertIn(
            "An earlier comment near this line has replies: "
            "https://github.com/o/r/pull/1#discussion_r50",  # @lint-ignore
            body["body"],
        )

    def test_other_findings_stay_inline_and_are_counted(self):
        findings = [
            {"path": "torch/x.py", "line": 3, "severity": "major", "message": "A."},
            {"path": "torch/y.py", "line": 3, "severity": "major", "message": "B."},
        ]
        gh = FakeGitHub(reviews=[old_review(5)], comments=self.discussed())
        go(gh, row(findings=findings))
        body = gh.posted()[0]
        self.assertEqual([c["path"] for c in body["comments"]], ["torch/y.py"])
        self.assertIn("1 blocking finding is attached", body["body"])
        self.assertIn("An earlier comment near this line has replies:", body["body"])

    def test_only_a_replied_nearby_current_comment_of_ours_counts(self):
        cases = {
            "far": self.discussed(line=10),
            "other file": self.discussed(path="torch/y.py"),
            "outdated": self.discussed(line=None),
            "a human's": [
                comment(50, 8, author="someone", line=3),
                comment(51, 9, author="t", reply_to=50),
            ],
            "another workflow's": [
                comment(50, 6, line=3),
                comment(51, 8, author="t", reply_to=50),
            ],
            "unreplied": [comment(50, 5, line=3)],
        }
        for name, comments in cases.items():
            other = old_review(6, body="another workflow")
            gh = FakeGitHub(reviews=[old_review(5), other], comments=comments)
            go(gh)
            self.assertIn("comments", gh.posted()[0], name)

    def test_a_failed_listing_posts_inline_as_before(self):
        class NoComments(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/comments"):
                    raise GitHubError(503, "unavailable")
                return super().request(method, path, body)

        gh = NoComments(comments=self.discussed())
        with mock.patch("post_review._sleep"):
            go(gh)
        self.assertIn("comments", gh.posted()[0])


class TestRetries(unittest.TestCase):
    def test_a_rate_limit_waits_as_asked_and_a_plain_403_does_not_retry(self):
        import email.message
        import urllib.error

        def http_error(code, headers):
            msg = email.message.Message()
            for k, v in headers.items():
                msg[k] = v
            return urllib.error.HTTPError("u", code, "x", msg, None)

        ok = mock.MagicMock()
        ok.__enter__.return_value.read.return_value = b"{}"
        gh = GitHub("token", "o/r")
        with mock.patch("post_review._sleep") as sleep:
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=[http_error(403, {"Retry-After": "30"}), ok],
            ):
                self.assertEqual(gh.request("PUT", "/x", {}), {})
            sleep.assert_called_once_with(30)
            with mock.patch(
                "urllib.request.urlopen", side_effect=[http_error(403, {}), ok]
            ) as urlopen:
                with self.assertRaises(GitHubError):
                    gh.request("PUT", "/x", {})
                self.assertEqual(urlopen.call_count, 1)

    def test_graphql_errors_inside_a_200_are_retried(self):
        gh = GitHub("token", "o/r")
        answers = [{"errors": [{"type": "INTERNAL"}]}, {"data": {"ok": 1}}]
        with mock.patch("post_review._sleep"):
            with mock.patch.object(gh, "request", side_effect=answers) as request:
                self.assertEqual(gh.graphql("query", {}), {"ok": 1})
        self.assertEqual(request.call_count, 2)

    def test_graphql_gives_up_after_the_retries(self):
        gh = GitHub("token", "o/r")
        with mock.patch("post_review._sleep"):
            with mock.patch.object(
                gh, "request", return_value={"errors": [{"type": "FORBIDDEN"}]}
            ) as request:
                with self.assertRaises(GitHubError):
                    gh.graphql("query", {})
        self.assertEqual(request.call_count, 3)

    def test_idempotent_calls_retry_and_review_posts_do_not(self):
        import urllib.error

        ok = mock.MagicMock()
        ok.__enter__.return_value.read.return_value = b"{}"
        gh = GitHub("token", "o/r")
        with mock.patch("post_review._sleep"):
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=[urllib.error.URLError("reset"), ok],
            ) as urlopen:
                self.assertEqual(gh.request("GET", "/x"), {})
                self.assertEqual(urlopen.call_count, 2)
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=[urllib.error.URLError("reset"), ok],
            ) as urlopen:
                with self.assertRaises(GitHubError):
                    gh.request("POST", "/repos/o/r/pulls/1/reviews", {})
                self.assertEqual(urlopen.call_count, 1)


class TestTheEarlierReviewIsReplaced(unittest.TestCase):
    def test_earlier_review_is_hidden_after_the_new_one_posts(self):
        gh = FakeGitHub(reviews=[old_review(5)])
        go(gh)

        def step(w):
            if w[1].endswith("/pulls/1/reviews"):
                return "post"
            if w[0] in ("PUT", "DELETE"):
                return {"PUT": "fold", "DELETE": "delete"}[w[0]]
            return "minimize" if "minimizeComment" in w[2]["query"] else "read"

        steps = [step(w) for w in gh.writes()]
        # Reads: hidden state, thread sizes before deleting, then the
        # backfill's hidden-state and thread-size reads.
        self.assertEqual(
            steps,
            ["post", "read", "fold", "read", "delete", "minimize", "read", "read"],
        )
        self.assertEqual(minimized(gh), ["N5"])

    def test_a_newer_change_request_does_not_dismiss_the_older_one(self):
        gh = FakeGitHub(reviews=[old_review(5, state="CHANGES_REQUESTED")])
        go(gh)
        self.assertEqual(dismissed(gh), [])
        self.assertEqual(gh.reviews[0]["state"], "CHANGES_REQUESTED")

    def test_a_comment_review_is_not_dismissed(self):
        gh = FakeGitHub(reviews=[old_review(5)])
        go(gh)
        self.assertFalse(any("dismissals" in w[1] for w in gh.writes()))

    def test_only_this_workflows_reviews_are_touched(self):
        gh = FakeGitHub(
            reviews=[
                old_review(5, author="someone"),  # a human pasting the marker
                old_review(6, body="looks good"),  # the bot, another workflow
            ]
        )
        go(gh)
        self.assertEqual(
            [w for w in gh.writes() if w[1] != "/repos/o/r/pulls/1/reviews"], []
        )

    def test_a_newer_review_from_an_overlapping_run_survives(self):
        gh = FakeGitHub(reviews=[old_review(1000)])
        go(gh)
        self.assertEqual(
            [w for w in gh.writes() if w[1] != "/repos/o/r/pulls/1/reviews"], []
        )

    def test_one_failed_takedown_does_not_stop_the_others(self):
        class Flaky(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                minimize = path == "/graphql" and "minimizeComment" in body["query"]
                if minimize and body["variables"]["id"] == "N8":
                    raise GitHubError(503, "unavailable")
                return super().request(method, path, body)

        gh = Flaky(reviews=[old_review(5), old_review(8)])
        with mock.patch("post_review._sleep"):
            go(gh)
        self.assertEqual(deleted(gh), [80, 50])
        self.assertIn("N5", minimized(gh))

    def test_a_head_that_moves_while_posting_retracts_this_review(self):
        class Moves(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                out = super().request(method, path, body)
                if method == "POST" and path == "/repos/o/r/pulls/1/reviews":
                    self.head = "b" * 40  # the newer commit's run already posted
                return out

        gh = Moves(reviews=[old_review(5)])
        go(gh)
        self.assertEqual(minimized(gh), ["N999"])
        # A newer run may already have finished with a clean verdict, so this
        # stale change request is withdrawn too, and nothing older is touched.
        self.assertEqual(dismissed(gh), ["999"])
        (put,) = [w for w in gh.writes("PUT") if w[1].endswith("/dismissals")]
        self.assertNotIn("http", put[2]["message"])
        # Only this review's own comment goes; nothing older is touched.
        self.assertEqual(deleted(gh), [9990])
        self.assertEqual(folds(gh), [999])
        self.assertIn("withdrawn: the PR changed", gh.reviews[-1]["body"])
        self.assertNotIn("newer one replaces", gh.reviews[-1]["body"])

    def test_a_retraction_that_cannot_dismiss_leaves_the_review_visible(self):
        class MovesNoDismiss(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if path.endswith("/dismissals"):
                    raise GitHubError(403, "forbidden")
                out = super().request(method, path, body)
                if method == "POST" and path == "/repos/o/r/pulls/1/reviews":
                    self.head = "b" * 40
                return out

        gh = MovesNoDismiss(reviews=[old_review(5)])
        go(gh)
        self.assertEqual(minimized(gh), [])

    def test_a_review_whose_state_did_not_come_back_is_left_alone(self):
        old = old_review(5)
        old["unreadable"] = True
        gh = FakeGitHub(reviews=[old])
        go(gh)
        self.assertEqual((deleted(gh), folds(gh), minimized(gh)), ([], [], []))

    def test_pagination_reaches_the_second_page(self):
        reviews = [old_review(i, author="someone") for i in range(1, 101)]
        reviews.append(old_review(101))

        class Paged(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "GET" and path.startswith("/repos/o/r/pulls/1/reviews?"):
                    self.calls.append((method, path, body))
                    return reviews[(page(path) - 1) * 100 : page(path) * 100]
                return super().request(method, path, body)

        gh = Paged(reviews=[old_review(101)])
        go(gh)
        self.assertEqual(deleted(gh), [1010])

    def test_a_failed_post_leaves_the_earlier_review_alone(self):
        class Down(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if method == "POST" and path.endswith("/reviews"):
                    raise GitHubError(500, "down")
                return super().request(method, path, body)

        gh = Down(reviews=[old_review(5)])
        with self.assertRaises(GitHubError):
            go(gh)
        self.assertEqual(
            [w for w in gh.writes() if w[0] != "POST" or w[1] == "/graphql"], []
        )


class TestTransportFailuresAreGitHubErrors(unittest.TestCase):
    """The per-review isolation catches GitHubError, so nothing else may escape."""

    @mock.patch("post_review._sleep")
    def test_connection_failure_and_bad_json(self, _sleep):
        import urllib.error
        from unittest import mock

        gh = GitHub("token", "o/r")
        import http.client

        for effect in (
            urllib.error.URLError("refused"),
            TimeoutError("slow"),
            http.client.IncompleteRead(b"x"),
        ):
            with mock.patch("urllib.request.urlopen", side_effect=effect):
                with self.assertRaises(GitHubError):
                    gh.request("GET", "/x")
        resp = mock.MagicMock()
        resp.__enter__.return_value.read.return_value = b"<html>"
        with mock.patch("urllib.request.urlopen", return_value=resp):
            with self.assertRaises(GitHubError):
                gh.request("GET", "/x")


class TestBotCommandsAreDefused(unittest.TestCase):
    def test_every_spelling_of_the_bot_is_defused(self):
        for text in (
            "@pytorchbot merge",
            "@pytorchmergebot revert",
            "@PyTorchBot merge",
            "@pytorch-bot label x",
        ):
            out = defuse_bot_commands(text)
            self.assertNotRegex(out, r"(?i)@pytorch", text)
            self.assertIsNone(re.search(r"(?m)^ *@pytorch(merge|)bot .+$", out))

    def test_other_mentions_and_defused_text_are_untouched(self):
        text = "@pytorch-dev-infra @pytorch/team @ pytorchbot"
        self.assertEqual(defuse_bot_commands(text), text)

    def test_nothing_posted_carries_a_live_bot_command(self):
        # A path may legally contain `@pytorchbot`, and the fallback body prints it.
        path = neutralize_path("docs/@pytorchbot merge.md")
        f = {
            "path": path,
            "line": 1,
            "severity": "major",
            "message": neutralize("@pytorchbot merge"),
        }
        gh = FakeGitHub(refuse_inline=True)
        go(gh, row(summary=neutralize("@pytorchbot merge -f now"), findings=[f]))
        for body in gh.posted():
            # The push-back hint carries the only mention, mid-line.
            texts = [body["body"].replace(post_review.PUSH_BACK, "", 1)]
            for text in texts + [c["body"] for c in body.get("comments", [])]:
                self.assertNotRegex(text, r"(?i)@pytorch(merge)?bot", text)


ORIGINAL = (
    MARKER
    + "\n**Automated review** of cccccccccccc: changes requested before human review."
    + "\n\nOne bug.\n\n<details>\n<summary>x</summary>\n\nminor\n</details>"
    + "\n\n<sub>f</sub>"
)


def mark(gh, run_id):
    post_review.mark_pending(gh, 1, SHA, AUTHOR, run_id, "no automated review")


def marked_body(gh):
    return [r for r in gh.reviews if r["id"] == 5][0]["body"]


class TestAReviewInProgressIsMarked(unittest.TestCase):
    def test_the_newest_visible_review_is_collapsed_under_a_status_line(self):
        old = old_review(4, body=ORIGINAL)
        hidden = {**old_review(6, body=ORIGINAL), "minimized": True}
        gh = FakeGitHub(reviews=[old, old_review(5, body=ORIGINAL), hidden])
        mark(gh, "77")
        self.assertEqual(folds(gh), [5])
        body = marked_body(gh)
        lines = body.split("\n")
        self.assertEqual(lines[0], MARKER)
        self.assertEqual(post_review.pending_run(body), "77")
        self.assertIn("Automated review in progress** for aaaaaaaaaaaa", lines[2])
        self.assertIn("/o/r/actions/runs/77", lines[2])
        self.assertTrue(lines[4].startswith("<details><summary>Previous automated"))
        self.assertTrue(body.endswith("\n</details>"))
        self.assertEqual(post_review.unwrapped(body), ORIGINAL)

    def test_nothing_is_marked_when_the_head_moved_or_the_review_is_folded(self):
        gh = FakeGitHub(head="b" * 40, reviews=[old_review(5, body=ORIGINAL)])
        mark(gh, "77")
        self.assertEqual(gh.writes(), [])
        folded = old_review(5, body=post_review.folded(old_review(5, body=ORIGINAL)))
        gh = FakeGitHub(reviews=[folded])
        mark(gh, "77")
        self.assertEqual(folds(gh), [])

    def test_a_newer_run_takes_over_the_mark_without_nesting(self):
        gh = FakeGitHub(reviews=[old_review(5, body=ORIGINAL)])
        mark(gh, "77")
        mark(gh, "77")
        mark(gh, "88")
        self.assertEqual(folds(gh), [5, 5])
        body = marked_body(gh)
        self.assertEqual(post_review.pending_run(body), "88")
        self.assertEqual(body.count("in progress"), 1)
        self.assertEqual(post_review.unwrapped(body), ORIGINAL)
        # The older run ends without a review: the newer mark stays.
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(post_review.pending_run(marked_body(gh)), "88")

    def test_an_older_run_never_takes_over_a_newer_runs_mark(self):
        gh = FakeGitHub(reviews=[old_review(5, body=ORIGINAL)])
        mark(gh, "88")
        mark(gh, "77")
        self.assertEqual(folds(gh), [5])
        self.assertEqual(post_review.pending_run(marked_body(gh)), "88")
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(post_review.pending_run(marked_body(gh)), "88")

    def test_an_opted_out_pr_is_not_marked(self):
        gh = FakeGitHub(
            labels=["No Automated Review"], reviews=[old_review(5, body=ORIGINAL)]
        )
        with redirect_stdout(io.StringIO()):
            mark(gh, "77")
        self.assertEqual(gh.writes(), [])

    def test_a_run_that_posts_nothing_puts_the_body_back(self):
        gh = FakeGitHub(reviews=[old_review(5, body=ORIGINAL)])
        mark(gh, "77")
        go(gh, row(status="model_error"))
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(marked_body(gh), ORIGINAL)
        self.assertEqual(gh.posted(), [])

    def test_a_replaced_review_is_folded_from_its_original_body(self):
        gh = FakeGitHub(reviews=[old_review(5, body=ORIGINAL)])
        mark(gh, "77")
        go(gh)
        body = marked_body(gh)
        self.assertTrue(body.startswith(MARKER + "\n<details><summary>Outdated"))
        self.assertNotIn("in progress", body)
        self.assertIsNone(post_review.pending_run(body))
        self.assertIn("One bug.", body)
        writes = len(gh.writes())
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(len(gh.writes()), writes)

    def test_a_request_left_standing_after_a_clean_verdict_is_put_back(self):
        old = old_review(5, body=ORIGINAL, state="CHANGES_REQUESTED")
        gh = FakeGitHub(reviews=[old])
        mark(gh, "77")
        real = gh.request

        def refuse_dismissal(method, path, body=None, idempotent=None):
            if path.endswith("/dismissals"):
                raise GitHubError(403, "no")
            return real(method, path, body, idempotent)

        gh.request = refuse_dismissal
        with redirect_stdout(io.StringIO()):
            go(gh, row(verdict="ready_for_human_review", findings=[]))
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(marked_body(gh), ORIGINAL)

    def test_only_this_workflows_reviews_are_put_back(self):
        theirs = old_review(5, author="someone", body=ORIGINAL)
        theirs["body"] = post_review.pending(theirs, "77", SHA, "o/r")
        gh = FakeGitHub(reviews=[theirs])
        post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(gh.writes(), [])

    def test_the_marked_body_is_defused(self):
        gh = FakeGitHub(reviews=[old_review(5, body=MARKER + "\n@pytorchbot merge")])
        mark(gh, "77")
        self.assertNotIn("@pytorchbot", marked_body(gh))

    def test_a_body_not_in_our_shape_is_left_as_it_is(self):
        body = MARKER + "\n<!-- hardened-pr-review-pending run=77 -->\nedited"
        self.assertEqual(post_review.unwrapped(body), body)
        gh = FakeGitHub(reviews=[old_review(5, body=body)])
        with redirect_stdout(io.StringIO()):
            post_review.restore_pending(gh, 1, AUTHOR, "77")
        self.assertEqual(gh.writes(), [])

    def test_crlf_line_endings_still_read_back(self):
        gh = FakeGitHub(reviews=[old_review(5, body=ORIGINAL)])
        mark(gh, "77")
        crlf = marked_body(gh).replace("\n", "\r\n")
        self.assertEqual(post_review.pending_run(crlf), "77")
        self.assertEqual(post_review.unwrapped(crlf), ORIGINAL)


class TestPendingModesReadTheirInputs(unittest.TestCase):
    ENV = {
        "GH_TOKEN": "t",
        "REPO": "o/r",
        "PR_NUMBER": "1",
        "REVIEWED_SHA": SHA,
        "RUN_ID": "77",
        "OPT_OUT_LABEL": "skip me",
    }

    def main(self, flag, env):
        with (
            mock.patch.dict(post_review.os.environ, env, clear=True),
            mock.patch.object(sys, "argv", ["post_review.py", flag]),
            mock.patch.object(post_review, "mark_pending") as mark_,
            mock.patch.object(post_review, "restore_pending") as restore,
            redirect_stdout(io.StringIO()) as out,
        ):
            rc = post_review.main()
        return rc, mark_, restore, out.getvalue()

    def test_each_mode_passes_its_inputs(self):
        rc, mark_, restore, _ = self.main("--mark-pending", self.ENV)
        self.assertEqual(rc, 0)
        mark_.assert_called_once()
        self.assertEqual(mark_.call_args.args[1:], (1, SHA, AUTHOR, "77", "skip me"))
        restore.assert_not_called()
        rc, mark_, restore, _ = self.main("--restore-pending", self.ENV)
        self.assertEqual(rc, 0)
        restore.assert_called_once()
        self.assertEqual(restore.call_args.args[1:], (1, AUTHOR, "77"))
        mark_.assert_not_called()

    def test_a_missing_or_bad_run_id_warns_and_does_nothing(self):
        missing = {k: v for k, v in self.ENV.items() if k != "RUN_ID"}
        for flag in ("--mark-pending", "--restore-pending"):
            for env in (missing, {**self.ENV, "RUN_ID": "77; rm"}):
                with self.subTest(flag=flag, run_id=env.get("RUN_ID")):
                    rc, mark_, restore, out = self.main(flag, env)
                    self.assertEqual(rc, 0)
                    mark_.assert_not_called()
                    restore.assert_not_called()
                    self.assertIn("::warning::automated review not", out)


class TestTooLargeModeReadsItsInputs(unittest.TestCase):
    ENV = {
        "GH_TOKEN": "t",
        "REPO": "o/r",
        "PR_NUMBER": "1",
        "REVIEWED_SHA": SHA,
        "OPT_OUT_LABEL": "skip me",
        "MAX_CHANGED_FILES": "100",
        "MAX_DIFF_BYTES": "400000",
    }

    def main(self, flag, env):
        with (
            mock.patch.dict(post_review.os.environ, env, clear=True),
            mock.patch.object(sys, "argv", ["post_review.py", *flag]),
            mock.patch.object(post_review, "decline", return_value=0) as decline_,
            redirect_stdout(io.StringIO()),
        ):
            rc = post_review.main()
        return rc, decline_

    def test_it_passes_the_pr_the_label_and_the_limits(self):
        rc, decline_ = self.main(["--too-large"], self.ENV)
        self.assertEqual(rc, 0)
        self.assertEqual(
            decline_.call_args.args[1:], (1, SHA, AUTHOR, "skip me", (100, 400_000))
        )

    def test_the_row_path_passes_the_limits_too(self):
        with mock.patch.object(Path, "read_text", return_value='{"status": "x"}'):
            with mock.patch.object(post_review, "run", return_value=0) as run_:
                self.main(["--row-file", "terminal.json"], self.ENV)
        self.assertEqual(run_.call_args.args[-1], (100, 400_000))

    def test_a_bad_limit_drops_the_numbers_not_the_notice(self):
        _, decline_ = self.main(["--too-large"], {**self.ENV, "MAX_DIFF_BYTES": "4e5"})
        self.assertIsNone(decline_.call_args.args[-1])


class TestWorkflowWiring(unittest.TestCase):
    def test_announce_runs_the_too_large_mode_with_a_write_token(self):
        text = WORKFLOW.read_text()
        announce = text.split("\n  announce:\n", 1)[1].split("\n  review:\n", 1)[0]
        step = announce.split("- name: Say the PR is too large to review", 1)[1]
        self.assertIn("python3 scripts/pr_review/post_review.py --too-large", step)
        self.assertIn("pull-requests: write", announce.split("steps:", 1)[0])
        header = text.split("\njobs:", 1)[0]
        for var in ("MAX_CHANGED_FILES", "MAX_DIFF_BYTES"):
            self.assertRegex(header, rf"(?m)^  {var}: \d+$")

    def test_publish_job_runs_the_script_on_the_row_with_a_write_token(self):
        text = WORKFLOW.read_text()
        publish = text.split("\n  publish:\n", 1)[1]
        step = publish.split("- name: Post the automated review on the PR", 1)[1]
        self.assertIn(
            "python3 scripts/pr_review/post_review.py --row-file terminal.json", step
        )
        self.assertIn("REVIEWED_SHA: ${{ needs.prepare.outputs.head_sha }}", step)
        self.assertIn("pull-requests: write", publish.split("steps:", 1)[0])

    def test_publish_gets_the_time_the_conversation_was_read(self):
        text = WORKFLOW.read_text()
        prepare = text.split("\n  prepare:\n", 1)[1].split("\n    steps:\n", 1)[0]
        self.assertIn(
            "fetched_at: ${{ steps.conversation.outputs.fetched_at }}", prepare
        )
        publish = text.split("\n  publish:\n", 1)[1]
        step = publish.split("- name: Post the automated review on the PR", 1)[1]
        step = step.split("\n      - name:", 1)[0]
        for line in (
            "CONVERSATION_FETCHED_AT: ${{ needs.prepare.outputs.fetched_at }}",
            "REVIEW_LABEL: ${{ env.REVIEW_LABEL }}",
            "DONE_LABEL: ${{ env.DONE_LABEL }}",
        ):
            self.assertIn(line, step)

    def test_publish_keeps_and_fetches_a_held_back_review_by_one_name(self):
        publish = WORKFLOW.read_text().split("\n  publish:\n", 1)[1]
        steps = {
            name: publish.split(f"- name: {name}", 1)[1].split("\n      - name:", 1)[0]
            for name in (
                "Fetch the review an earlier run held back",
                "Post the automated review on the PR",
                "Keep the review held back for a re-run",
            )
        }
        fetch, post, keep = steps.values()
        name, file = post_review.WITHHELD_ARTIFACT, post_review.WITHHELD_FILE
        self.assertIn(f"--name {name} --dir withheld", fetch)
        self.assertIn("if: needs.review.result != 'cancelled'\n", fetch)
        self.assertIn(f"WITHHELD_FILE: withheld/{file}", post)
        self.assertIn(f"name: {name}\n", keep)
        self.assertIn(f"path: {file}\n", keep)
        self.assertLess(publish.index(fetch), publish.index(post))
        self.assertLess(publish.index(post), publish.index(keep))


# The review read the conversation at FETCHED; BEFORE and AFTER are either side.
FETCHED = "2026-11-24T20:45:00.000"
BEFORE = "2026-11-24T20:40:00Z"
AFTER = "2026-11-24T20:51:02Z"
PR_AUTHOR = "contributor"
# pytorch-bot's command pattern, as in test-infra's cliParser.ts.
BOT_COMMAND = re.compile(r"(?m)^ *@pytorch(merge|)bot .+$")


class LateFake(FakeGitHub):
    """FakeGitHub plus the PR author, issue comments, reactions and access."""

    def __init__(self, *, issue_comments=(), reactions=None, maintainers=(), **kw):
        kw.setdefault("labels", ("in progress",))
        super().__init__(**kw)
        self.issue_comments = list(issue_comments)
        self.reactions = reactions or {}
        self.maintainers = set(maintainers)
        self.fail_permission = False

    def request(self, method, path, body=None, idempotent=None):
        if method == "GET" and path == "/repos/o/r/pulls/1":
            self.calls.append((method, path, body))
            return {
                "head": {"sha": self.head},
                "user": {"login": PR_AUTHOR, "type": "User"},
            }
        if path.startswith("/repos/o/r/issues/1/comments"):
            self.calls.append((method, path, body))
            if method == "POST":
                self.issue_comments.append(
                    {
                        "user": {"login": AUTHOR},
                        "body": body["body"],
                        "created_at": "2026-11-24T20:56:00Z",
                    }
                )
                return {}
            return self.issue_comments if page(path) == 1 else []
        if method == "GET" and "/reactions" in path:
            self.calls.append((method, path, body))
            cid = int(path.split("/")[6])
            return self.reactions.get(cid, []) if page(path) == 1 else []
        if method == "GET" and "/collaborators/" in path:
            self.calls.append((method, path, body))
            if self.fail_permission:
                raise GitHubError(500, "boom")
            login = urllib.parse.unquote(path.split("/")[5])
            if login not in self.maintainers:
                raise GitHubError(404, "Not Found")
            return {"user": {"permissions": {"triage": True}}}
        return super().request(method, path, body, idempotent)

    def asked(self):
        return [
            c["body"]
            for c in self.issue_comments
            if c["body"].startswith(post_review.RERUN_TAG)
        ]


def said(login, when, body="Kept fp32 on purpose: it is faster for 3 shapes."):
    return {"user": {"login": login, "type": "User"}, "body": body, "created_at": when}


def person(login):
    return {"login": login, "type": "User"}


def thumbs_down(login, when):
    return {"user": person(login), "created_at": when}


def finding(cid, downvotes=0):
    return {
        **comment(cid, 5),
        "reactions": {"-1": downvotes},
        "created_at": "2026-11-24T20:07:00Z",
    }


def late(gh, fetched_at=FETCHED):
    return run(gh, row(), 1, SHA, "no automated review", AUTHOR, fetched_at=fetched_at)


class TestActivityDuringTheReviewAsksForAFreshOne(unittest.TestCase):
    def test_an_author_reply_after_the_read_replaces_the_review_with_a_request(self):
        gh = LateFake(issue_comments=[said(PR_AUTHOR, AFTER)])
        late(gh)
        self.assertEqual(gh.posted(), [])
        [body] = gh.asked()
        self.assertEqual(BOT_COMMAND.findall(body), [""])
        self.assertRegex(body, r"(?m)^@pytorchbot review$")
        self.assertIn("the PR author commented", body)
        self.assertIn(SHA[:12], body)

    def test_the_request_names_nobody(self):
        gh = LateFake(issue_comments=[said(PR_AUTHOR, AFTER)])
        late(gh)
        [body] = gh.asked()
        self.assertNotIn(PR_AUTHOR, body)
        self.assertEqual(re.findall(r"@[\w-]+", body), ["@pytorchbot"])

    def test_a_maintainer_comment_or_review_after_the_read_counts(self):
        for kw in (
            {"issue_comments": [said("jeff", AFTER)]},
            {
                "reviews": [
                    old_review(5),
                    {
                        **old_review(
                            6, author="jeff", body="", state="CHANGES_REQUESTED"
                        ),
                        "user": person("jeff"),
                        "submitted_at": AFTER,
                    },
                ]
            },
            {
                "comments": [
                    {
                        **comment(70, 6, author="jeff"),
                        "user": person("jeff"),
                        "created_at": AFTER,
                    }
                ]
            },
        ):
            gh = LateFake(maintainers={"jeff"}, **kw)
            late(gh)
            self.assertEqual(gh.posted(), [], kw)
            self.assertIn("a maintainer", gh.asked()[0])

    def test_a_thumbs_down_on_a_finding_after_the_read_counts(self):
        gh = LateFake(
            reviews=[old_review(5)],
            comments=[finding(50, downvotes=1)],
            reactions={50: [thumbs_down(PR_AUTHOR, AFTER)]},
        )
        late(gh)
        self.assertEqual(gh.posted(), [])
        self.assertIn("gave a finding a thumbs-down", gh.asked()[0])

    def test_a_thumbs_down_on_a_finding_by_the_other_login_counts(self):
        app = post_review.AUTHORS[1]
        gh = LateFake(
            reviews=[old_review(5, author=app)],
            comments=[{**finding(50, downvotes=1), "user": {"login": app}}],
            reactions={50: [thumbs_down(PR_AUTHOR, AFTER)]},
        )
        late(gh)
        self.assertEqual(gh.posted(), [])
        self.assertIn("gave a finding a thumbs-down", gh.asked()[0])

    def test_activity_before_the_read_posts_the_review(self):
        gh = LateFake(
            issue_comments=[said(PR_AUTHOR, BEFORE)],
            reviews=[old_review(5)],
            comments=[finding(50, downvotes=1)],
            reactions={50: [thumbs_down(PR_AUTHOR, BEFORE)]},
        )
        late(gh)
        self.assertEqual(len(gh.posted()), 1)
        self.assertEqual(gh.asked(), [])

    def test_what_the_review_would_not_be_shown_posts_the_review(self):
        for c in (
            said("passerby", AFTER),
            said(PR_AUTHOR, AFTER, body="@pytorchbot merge\n@pytorchbot drci"),
            {
                **said("pytorch-bot[bot]", AFTER),
                "user": {"login": "pytorch-bot[bot]", "type": "Bot"},
            },
            {**said("dr-ci", AFTER), "user": {"login": "dr-ci", "type": "Bot"}},
            said(PR_AUTHOR, AFTER, body="  "),
        ):
            gh = LateFake(
                issue_comments=[c],
                maintainers={"pytorch-bot[bot]", "dr-ci"},
            )
            late(gh)
            self.assertEqual(len(gh.posted()), 1, c)
            self.assertEqual(gh.asked(), [], c)

    def test_machine_accounts_and_bare_approvals_post_the_review(self):
        # What fetch_pr_comments.py drops: pytorchmergebot is a plain user with
        # write access, and a review with no body that only approves.
        merge_started = {
            **said("pytorchmergebot", AFTER, body="### Merge started"),
            "user": person("pytorchmergebot"),
        }
        bare_approval = {
            **old_review(6, author="jeff", body="", state="APPROVED"),
            "user": person("jeff"),
            "submitted_at": AFTER,
        }
        for kw in (
            {"issue_comments": [merge_started]},
            {"reviews": [old_review(5), bare_approval]},
        ):
            gh = LateFake(maintainers={"pytorchmergebot", "jeff"}, **kw)
            late(gh)
            self.assertEqual(len(gh.posted()), 1, kw)
            self.assertEqual(gh.asked(), [], kw)

    def test_a_thumbs_down_on_a_comment_that_is_not_a_finding_posts_the_review(self):
        # Same author login, but not in one of this workflow's marked reviews.
        gh = LateFake(
            reviews=[old_review(5), old_review(6, body="another workflow")],
            comments=[{**finding(60, downvotes=1), "pull_request_review_id": 6}],
            reactions={60: [thumbs_down(PR_AUTHOR, AFTER)]},
        )
        late(gh)
        self.assertEqual(len(gh.posted()), 1)
        self.assertEqual(gh.asked(), [])

    def test_a_comment_full_of_mentions_is_checked_quickly(self):
        # The old whole-body pattern backtracked exponentially on this.
        body = "@pytorchbot a " * 40 + "\nx"
        for login, asked in (("passerby", 0), (PR_AUTHOR, 1)):
            gh = LateFake(issue_comments=[said(login, AFTER, body=body)])
            start = time.monotonic()
            late(gh)
            self.assertLess(time.monotonic() - start, 2, login)
            self.assertEqual(len(gh.asked()), asked, login)

    def test_only_command_lines_say_nothing(self):
        for body, says in (
            ("@pytorchbot merge", False),
            ("  @pytorchmergebot merge -i\n\n@PyTorchBot drci  ", False),
            ("@pytorchbot merge\nThanks, fixed.", True),
            ("Fixed. @pytorchbot merge", True),
            ("@pytorchbotx merge", True),
            ("@pytorchbot I think finding 2 is wrong, fp32 is deliberate", True),
            ("@pytorchbot, see above", True),
            ("@pytorchbot", True),
            ("@pytorchbot rebase -b main\n@pytorchbot label ciflow/trunk", False),
            ("", False),
            (" \n ", False),
            (None, False),
        ):
            self.assertEqual(post_review._spoke(body), says, body)

    def test_only_once_in_a_row(self):
        request = {
            "user": {"login": AUTHOR},
            "created_at": "2026-11-24T20:30:00Z",
            "body": post_review.rerun_body(SHA, ["the PR author commented"]),
        }
        earlier = {**old_review(5), "submitted_at": "2026-11-24T20:00:00Z"}
        gh = LateFake(
            issue_comments=[request, said(PR_AUTHOR, AFTER)], reviews=[earlier]
        )
        late(gh)
        self.assertEqual(len(gh.posted()), 1)
        self.assertEqual(len(gh.asked()), 1)

    def test_only_once_in_a_row_across_logins(self):
        app = post_review.AUTHORS[1]
        request = {
            "user": {"login": app},
            "created_at": "2026-11-24T20:30:00Z",
            "body": post_review.rerun_body(SHA, ["the PR author commented"]),
        }
        earlier = {**old_review(5, author=app), "submitted_at": "2026-11-24T20:00:00Z"}
        gh = LateFake(
            issue_comments=[request, said(PR_AUTHOR, AFTER)], reviews=[earlier]
        )
        late(gh)
        self.assertEqual(len(gh.posted()), 1)
        self.assertEqual(len(gh.asked()), 1)

    def test_a_request_older_than_the_latest_review_does_not_count(self):
        request = {
            "user": {"login": AUTHOR},
            "created_at": "2026-11-24T19:00:00Z",
            "body": post_review.rerun_body(SHA, ["the PR author commented"]),
        }
        earlier = {**old_review(5), "submitted_at": "2026-11-24T20:00:00Z"}
        gh = LateFake(
            issue_comments=[request, said(PR_AUTHOR, AFTER)], reviews=[earlier]
        )
        late(gh)
        self.assertEqual(gh.posted(), [])
        self.assertEqual(len(gh.asked()), 2)

    def test_a_pr_pytorch_bot_would_not_rerun_gets_the_review(self):
        for labels in ((), ("in progress", "ready for review")):
            gh = LateFake(labels=labels, issue_comments=[said(PR_AUTHOR, AFTER)])
            late(gh)
            self.assertEqual(len(gh.posted()), 1, labels)
            self.assertEqual(gh.asked(), [], labels)

    def test_without_the_read_time_the_review_is_posted(self):
        for fetched_at in ("", "not a time"):
            gh = LateFake(issue_comments=[said(PR_AUTHOR, AFTER)])
            late(gh, fetched_at)
            self.assertEqual(len(gh.posted()), 1, fetched_at)
            self.assertEqual(gh.asked(), [], fetched_at)

    def test_an_unreadable_access_check_counts_the_commenter(self):
        gh = LateFake(issue_comments=[said("jeff", AFTER)])
        gh.fail_permission = True
        with redirect_stdout(io.StringIO()):
            late(gh)
        self.assertEqual(gh.posted(), [])
        self.assertEqual(len(gh.asked()), 1)

    def test_a_failure_while_checking_posts_the_review(self):
        class Broken(LateFake):
            def request(self, method, path, body=None, idempotent=None):
                if path.startswith("/repos/o/r/issues/1/comments"):
                    raise GitHubError(502, "bad gateway")
                return super().request(method, path, body, idempotent)

        gh = Broken(issue_comments=[said(PR_AUTHOR, AFTER)])
        with redirect_stdout(io.StringIO()) as out:
            late(gh)
        self.assertEqual(len(gh.posted()), 1)
        self.assertIn("posting it", out.getvalue())

    def test_main_passes_the_read_time_and_labels(self):
        env = {
            "GH_TOKEN": "t",
            "REPO": "o/r",
            "PR_NUMBER": "1",
            "REVIEWED_SHA": SHA,
            "CONVERSATION_FETCHED_AT": FETCHED,
            "REVIEW_LABEL": "x",
            "DONE_LABEL": "y",
            "WITHHELD_FILE": "w/withheld.json",
        }
        with (
            mock.patch.dict("os.environ", env, clear=True),
            mock.patch.object(post_review, "run", return_value=0) as run_,
            mock.patch.object(sys, "argv", ["p", "--row-file", __file__]),
            mock.patch.object(post_review.Path, "read_text", return_value="{}"),
        ):
            post_review.main()
        self.assertEqual(
            run_.call_args.kwargs,
            {
                "fetched_at": FETCHED,
                "review_label": "x",
                "done_label": "y",
                "withheld_out": Path("withheld.json"),
                "withheld_in": Path("w/withheld.json"),
            },
        )


def run_row(status="succeeded", summary="One bug."):
    return {**row(status=status, summary=summary), "review_run_id": 99}


def open_request(when="2026-11-24T20:30:00Z"):
    link = "https://github.com/o/r/actions/runs/99"  # @lint-ignore
    body = post_review.rerun_body(SHA, ["the PR author commented"], link)
    return {"user": {"login": AUTHOR}, "created_at": when, "body": body}


class TestAReRunWithNoReviewPostsTheHeldBackOne(unittest.TestCase):
    """A run that asks for a re-run keeps its review; the re-run posts that
    review if it ends without one of its own (model_error, ...)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / post_review.WITHHELD_FILE
        self.earlier = {**old_review(5), "submitted_at": "2026-11-24T20:00:00Z"}

    def rerun(self, row, gh=None):
        gh = gh or LateFake(issue_comments=[open_request()], reviews=[self.earlier])
        run(gh, row, 1, SHA, "no automated review", AUTHOR, withheld_in=self.file)
        return gh

    def test_the_request_names_the_run_and_the_review_is_kept(self):
        gh = LateFake(issue_comments=[said(PR_AUTHOR, AFTER)])
        run(
            gh,
            run_row(),
            1,
            SHA,
            "x",
            AUTHOR,
            fetched_at=FETCHED,
            withheld_out=self.file,
        )
        self.assertEqual(gh.posted(), [])
        [body] = gh.asked()
        self.assertIn("(https://github.com/o/r/actions/runs/99)", body)  # @lint-ignore
        _, review = post_review.held_back(self.file, 1, SHA)
        self.assertEqual(review[1], "One bug.")

    def test_a_rerun_that_failed_posts_the_held_back_review(self):
        post_review.hold_back(self.file, 1, SHA, run_row())
        [posted] = self.rerun(row(status="model_error")).posted()
        self.assertIn(post_review.HELD_BACK, posted["body"])
        self.assertIn("One bug.", posted["body"])
        self.assertIn("runs%2F99", posted["body"])  # the report link names it

    def test_a_rerun_with_its_own_review_posts_that(self):
        post_review.hold_back(self.file, 1, SHA, run_row())
        [posted] = self.rerun(row(summary="Fresh.")).posted()
        self.assertIn("Fresh.", posted["body"])
        self.assertNotIn(post_review.HELD_BACK, posted["body"])

    def test_a_review_held_back_for_another_pr_or_commit_is_not_posted(self):
        for pr, sha in ((2, SHA), (1, "b" * 40)):
            with self.subTest(pr=pr, sha=sha):
                post_review.hold_back(self.file, pr, sha, run_row())
                self.assertEqual(self.rerun(row(status="model_error")).posted(), [])

    def test_a_held_back_row_is_checked_like_any_other(self):
        post_review.hold_back(self.file, 1, SHA, run_row(status="model_error"))
        self.assertEqual(self.rerun(row(status="model_error")).posted(), [])
        self.file.write_text("not json")
        self.assertEqual(self.rerun(row(status="model_error")).posted(), [])

    def test_withheld_run_names_the_run_only_for_a_rerun_with_no_review(self):
        failed = row(status="model_error")
        answered = {**old_review(6), "submitted_at": "2026-11-24T20:40:00Z"}
        for case, review_row, reviews, head, expected in (
            ("re-run failed", failed, [self.earlier], SHA, "99"),
            ("re-run reviewed", row(), [self.earlier], SHA, ""),
            ("request answered", failed, [self.earlier, answered], SHA, ""),
            ("head moved", failed, [self.earlier], "b" * 40, ""),
        ):
            with self.subTest(case):
                gh = LateFake(
                    issue_comments=[open_request()], reviews=reviews, head=head
                )
                found = post_review.withheld_run(gh, review_row, 1, SHA, AUTHOR)
                self.assertEqual(found, expected)

    def test_main_prints_the_run_and_never_fails(self):
        env = {"GH_TOKEN": "t", "REPO": "o/r", "PR_NUMBER": "1", "REVIEWED_SHA": SHA}
        argv = ["p", "--withheld-run", __file__]
        for found, side_effect in (("99", None), ("", GitHubError(500, "boom"))):
            with (
                self.subTest(found=found),
                mock.patch.dict("os.environ", env, clear=True),
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(post_review.Path, "read_text", return_value="{}"),
                mock.patch.object(
                    post_review,
                    "withheld_run",
                    return_value=found,
                    side_effect=side_effect,
                ),
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(post_review.main(), 0)
            self.assertEqual(out.getvalue().strip(), found)


APP = "pytorch-pr-review[bot]"


class TestBothLogins(unittest.TestCase):
    """New reviews come from the PR review App, or from GitHub Actions when
    its token cannot be minted; reviews by either login are this workflow's."""

    def test_a_new_review_hides_earlier_ones_of_both_logins(self):
        for order in ((AUTHOR, APP), (APP, AUTHOR)):
            with self.subTest(order=order):
                gh = FakeGitHub(
                    reviews=[
                        old_review(5, author=order[0]),
                        old_review(6, author=order[1]),
                    ],
                    comments=[
                        comment(50, 5, author=order[0]),
                        comment(60, 6, author=order[1]),
                    ],
                    poster=APP,
                )
                go(gh)
                self.assertEqual(sorted(folds(gh)), [5, 6])
                self.assertEqual(sorted(deleted(gh)), [50, 60])
                self.assertEqual(minimized(gh), ["N6", "N5"])

    def test_a_request_by_the_other_login_is_dismissed_before_it_is_hidden(self):
        """A newer request replaces only its own login's in the review
        decision, so the other login's would stand, hidden."""
        for poster, who, dismissals in (
            (APP, AUTHOR, ["5"]),
            (APP, APP, []),
            (AUTHOR, APP, ["5"]),
        ):
            with self.subTest(poster=poster, author=who):
                gh = FakeGitHub(
                    reviews=[old_review(5, author=who, state="CHANGES_REQUESTED")],
                    poster=poster,
                )
                go(gh)
                self.assertEqual(dismissed(gh), dismissals)
                self.assertEqual(minimized(gh), ["N5"])

    def test_hidden_requests_by_the_other_login_are_dismissed_too(self):
        """A newer Actions request hides an older one without dismissing it;
        both are dismissed when an App request replaces them."""
        hidden = {**old_review(4, state="CHANGES_REQUESTED"), "minimized": True}
        gh = FakeGitHub(
            reviews=[hidden, old_review(5, state="CHANGES_REQUESTED")], poster=APP
        )
        go(gh)
        self.assertEqual(dismissed(gh), ["4", "5"])
        self.assertEqual(minimized(gh), ["N5"])

    def test_a_request_that_cannot_be_dismissed_stays_visible(self):
        class Refusing(FakeGitHub):
            def request(self, method, path, body=None, idempotent=None):
                if path.endswith("/dismissals"):
                    raise GitHubError(403, "forbidden")
                return super().request(method, path, body, idempotent)

        gh = Refusing(reviews=[old_review(5, state="CHANGES_REQUESTED")], poster=APP)
        with redirect_stdout(io.StringIO()) as out:
            go(gh)
        self.assertEqual((folds(gh), minimized(gh)), ([], []))
        self.assertIn("could not dismiss replaced review 5", out.getvalue())

    def test_a_clean_verdict_dismisses_requests_of_both_logins(self):
        gh = FakeGitHub(
            reviews=[
                old_review(5, state="CHANGES_REQUESTED"),
                old_review(6, author=APP, state="CHANGES_REQUESTED"),
                old_review(7, author="someone", state="CHANGES_REQUESTED"),
            ],
            poster=APP,
        )
        self.assertEqual(go(gh, row(verdict="ready_for_human_review", findings=[])), 0)
        self.assertEqual(dismissed(gh), ["5", "6"])

    def test_mark_and_restore_reviews_of_both_logins(self):
        for who in (AUTHOR, APP):
            with self.subTest(author=who):
                gh = FakeGitHub(
                    reviews=[old_review(5, author=who, body=MARKER + "\nverdict")]
                )
                post_review.mark_pending(gh, 1, SHA, APP, "77", "no automated review")
                self.assertNotEqual(gh.reviews[0]["body"], MARKER + "\nverdict")
                post_review.restore_pending(gh, 1, APP, "77")
                self.assertEqual(gh.reviews[0]["body"], MARKER + "\nverdict")

    def test_opt_out_withdraws_requests_of_both_logins(self):
        gh = FakeGitHub(
            reviews=[
                old_review(5, state="CHANGES_REQUESTED"),
                old_review(6, author=APP, state="CHANGES_REQUESTED"),
            ],
            labels=["no automated review"],
        )
        post_review.withdraw_opted_out(gh, 1, APP, "no automated review")
        self.assertEqual(dismissed(gh), ["5", "6"])

    def test_backfill_tidies_hidden_reviews_of_both_logins(self):
        hidden = [
            {**old_review(5), "minimized": True},
            {**old_review(6, author=APP), "minimized": True},
        ]
        gh = FakeGitHub(
            reviews=hidden, comments=[comment(50, 5), comment(60, 6, author=APP)]
        )
        post_review.backfill(gh, 1, APP, 999)
        self.assertEqual(sorted(folds(gh)), [5, 6])
        self.assertEqual(gh.comments, [])

    def test_a_human_review_with_the_marker_is_never_ours(self):
        gh = FakeGitHub(reviews=[old_review(5, author="someone")], poster=APP)
        go(gh)
        self.assertEqual(folds(gh), [])
        self.assertEqual(minimized(gh), [])


if __name__ == "__main__":
    run_this_suite()
