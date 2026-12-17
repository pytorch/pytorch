"""Tests for the cherry-pick request review scripts.

Run from the repository root:
    python3 -m unittest scripts.cherry_pick_review.test_cherry_pick_review
"""

from __future__ import annotations

import json
import unittest

from scripts.cherry_pick_review.gate import (
    ci_summary,
    compare_diffs,
    is_release_only,
    linked_issues,
    parse_request,
    revert_state,
    tracker_release,
)
from scripts.cherry_pick_review.publish import render, validate
from scripts.pr_review.extract_verdict import Rejected


# Requests as posted on pytorch/pytorch#207155, by a person and by pytorchbot.
RELEASE_ONLY = """Link to landed trunk PR (if applicable):
* NA

Link to release branch PR:
* https://github.com/pytorch/pytorch/pull/207156

Criteria Category:
* Release only changes"""

BOT_REQUEST = """Link to landed trunk PR (if applicable):
* https://github.com/pytorch/pytorch/pull/207152

Link to release branch PR:
* https://github.com/pytorch/pytorch/pull/207225

Criteria Category:
Critical - A nested_compile_region traced under one autocast state is reused under another, so its ops run in the wrong dtype without any error (silent correctness).

---
@someone wrote: see https://github.com/pytorch/pytorch/issues/200905"""

DIFF_A = """diff --git a/torch/foo.py b/torch/foo.py
index 111..222 100644
--- a/torch/foo.py
+++ b/torch/foo.py
@@ -10,3 +10,3 @@ def f():
     x = 1
-    return x
+    return x + 1
"""
# The same change at a different position, as on a release branch.
DIFF_A_MOVED = DIFF_A.replace("@@ -10,3 +10,3 @@", "@@ -42,3 +42,3 @@")
DIFF_B = """diff --git a/torch/bar.py b/torch/bar.py
--- a/torch/bar.py
+++ b/torch/bar.py
@@ -1 +1 @@
-a
+b
"""

FACTS = {
    "tracker": {
        "number": 207155,
        "version": "2.16.0",
        "release_branch": "release/2.16",
        "previous_minor": "2.15",
        "phase": 1,
    },
    "request": {"comment_id": 123, "trunk_prs": [207152], "release_prs": [207225]},
    "trunk_prs": [{"number": 207152, "landed": True, "reverted": False}],
    "release_prs": [
        {
            "number": 207225,
            "base_matches_tracker": True,
            "cherry_picks_landed_trunk_pr": True,
            "changed_files": 2,
            "additions": 10,
            "deletions": 3,
            "ci": {"total": 5, "success": 4, "failure": 1, "pending": 0, "other": 0},
        }
    ],
    "diff_comparison": {
        "status": "identical",
        "files_only_in_release": [],
        "files_only_in_trunk": [],
        "files_differing": [],
    },
}

VERDICT = {
    "verdict": "likely_approve",
    "criterion": "critical_fix",
    "risk": "low",
    "category_matches_claim": True,
    "summary": "Fixes a silent correctness bug in nested_compile_region.",
    "questions_for_author": [],
}


class TestParseRequest(unittest.TestCase):
    def test_bot_request(self) -> None:
        request = parse_request(BOT_REQUEST)
        self.assertEqual(request["trunk_prs"], [207152])
        self.assertEqual(request["release_prs"], [207225])
        self.assertTrue(request["category"].startswith("Critical"))
        self.assertEqual(request["issue_refs"], [200905])
        self.assertFalse(is_release_only(request))

    def test_release_only_by_category(self) -> None:
        request = parse_request(RELEASE_ONLY)
        self.assertEqual(request["release_prs"], [207156])
        self.assertTrue(is_release_only(request))

    def test_release_only_without_trunk_pr(self) -> None:
        body = RELEASE_ONLY.replace("Release only changes", "Docs")
        self.assertTrue(is_release_only(parse_request(body)))

    def test_release_branch_specific_wording(self) -> None:
        body = BOT_REQUEST.replace("Critical - A", "Release branch specific - A")
        self.assertTrue(is_release_only(parse_request(body)))

    def test_not_a_request(self) -> None:
        self.assertIsNone(parse_request("We might need to cherry-pick #208787."))

    def test_short_references(self) -> None:
        body = BOT_REQUEST.replace(
            "https://github.com/pytorch/pytorch/pull/207152", "#207152"
        )
        self.assertEqual(parse_request(body)["trunk_prs"], [207152])


class TestGateHelpers(unittest.TestCase):
    def test_linked_issues(self) -> None:
        body = (
            "Fixes #100\nCloses https://github.com/pytorch/pytorch/issues/200\n"
            "See also #300 and https://github.com/pytorch/pytorch/issues/100"
        )
        self.assertEqual(linked_issues(body), [100, 200])

    def test_compare_identical_despite_hunk_positions(self) -> None:
        self.assertEqual(compare_diffs(DIFF_A, DIFF_A_MOVED)["status"], "identical")

    def test_compare_extra_file(self) -> None:
        result = compare_diffs(DIFF_A, DIFF_A + DIFF_B)
        self.assertEqual(result["status"], "differs")
        self.assertEqual(result["files_only_in_release"], ["torch/bar.py"])

    def test_compare_changed_content(self) -> None:
        result = compare_diffs(DIFF_A, DIFF_A.replace("x + 1", "x + 2"))
        self.assertEqual(result["files_differing"], ["torch/foo.py"])

    def test_tracker_release(self) -> None:
        self.assertEqual(
            tracker_release("[v.2.16.0] Release Tracker"),
            {
                "version": "2.16.0",
                "release_branch": "release/2.16",
                "previous_minor": "2.15",
            },
        )
        self.assertIsNone(tracker_release("Release Tracker"))

    def test_revert_state(self) -> None:
        def bot(when: str, body: str) -> dict:
            return {
                "user": {"login": "pytorchmergebot"},
                "created_at": when,
                "body": body,
            }

        merged = bot(
            "2026-11-25T02:33:25Z", "### Merge started Your change will be merged"
        )
        reverted = bot(
            "2026-12-02T02:09:00Z", "@x your PR has been successfully reverted."
        )
        relanded = bot(
            "2026-12-07T14:50:26Z", "### Merge started Your change will be merged"
        )
        self.assertEqual(revert_state(["Merged"], [merged]), "never")
        self.assertEqual(
            revert_state(["Merged", "Reverted"], [merged, reverted]), "reverted"
        )
        self.assertEqual(
            revert_state(["Merged", "Reverted"], [merged, reverted, relanded]),
            "relanded",
        )
        # Only the merge bot counts.
        spoof = {**relanded, "user": {"login": "someone"}}
        self.assertEqual(
            revert_state(["Merged", "Reverted"], [merged, reverted, spoof]), "reverted"
        )

    def test_ci_summary(self) -> None:
        runs = [
            {"status": "completed", "conclusion": "success"},
            {"status": "completed", "conclusion": "failure"},
            {"status": "in_progress", "conclusion": None},
            {"status": "completed", "conclusion": "cancelled"},
        ]
        self.assertEqual(
            ci_summary(runs, 4),
            {"total": 4, "success": 1, "failure": 1, "pending": 1, "other": 1},
        )


class TestValidate(unittest.TestCase):
    def test_accepts_a_well_formed_verdict(self) -> None:
        self.assertEqual(validate(json.dumps(VERDICT))["verdict"], "likely_approve")

    def test_rejects_unknown_enum(self) -> None:
        for key, value in [
            ("verdict", "approve"),
            ("criterion", "critical"),
            ("risk", "none"),
            ("category_matches_claim", "yes"),
        ]:
            with self.subTest(key=key), self.assertRaises(Rejected):
                validate(json.dumps({**VERDICT, key: value}))

    def test_rejects_extra_and_missing_keys(self) -> None:
        with self.assertRaises(Rejected):
            validate(json.dumps({**VERDICT, "approve": True}))
        missing = dict(VERDICT)
        del missing["risk"]
        with self.assertRaises(Rejected):
            validate(json.dumps(missing))

    def test_rejects_empty_and_non_json(self) -> None:
        for raw in ["", "not json", "[]"]:
            with self.subTest(raw=raw), self.assertRaises(Rejected):
                validate(raw)

    def test_neutralizes_mentions_and_links(self) -> None:
        verdict = validate(
            json.dumps(
                {
                    **VERDICT,
                    "summary": "Ask @albanD, see [here](https://evil.example) <img src=x>",
                    "questions_for_author": ["Ping @huydhn?"] * 5,
                }
            )
        )
        text = verdict["summary"] + " ".join(verdict["questions_for_author"])
        self.assertNotIn("@albanD", text)
        self.assertNotIn("@huydhn", text)
        self.assertNotIn("](https://", text)
        self.assertNotIn("<img", text)
        self.assertEqual(len(verdict["questions_for_author"]), 3)


class TestRender(unittest.TestCase):
    def test_comment_carries_marker_checks_and_disclaimer(self) -> None:
        comment = render(validate(json.dumps(VERDICT)), FACTS, "https://run")
        self.assertTrue(
            comment.startswith("<!-- cherry-pick-review tracker=207155 comment=123 -->")
        )
        self.assertIn("Likely meets the criteria", comment)
        self.assertIn(
            "Review of [this request](#issuecomment-123) (release PR #207225).", comment
        )
        self.assertIn("| Trunk PR #207152 landed in main | yes |", comment)
        self.assertIn(
            "| #207225 CI (5 checks) | 4 passed, 1 failed, 0 pending |", comment
        )
        self.assertIn("identical to the trunk PR", comment)
        self.assertIn("only a recommendation", comment)

    def test_questions_render_only_when_present(self) -> None:
        verdict = validate(
            json.dumps(
                {**VERDICT, "verdict": "needs_info", "questions_for_author": ["Repro?"]}
            )
        )
        comment = render(verdict, FACTS, "https://run")
        self.assertIn("Questions for the requester:\n- Repro?", comment)


if __name__ == "__main__":
    unittest.main()
