#!/usr/bin/env python3

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import socket
import time
import traceback
import urllib.parse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from re import Pattern
from typing import Any, cast, Literal, NamedTuple, TYPE_CHECKING
from urllib.error import HTTPError, URLError
from warnings import warn

import yaml
from github_utils import (
    gh_close_pr,
    gh_fetch_json_dict,
    gh_fetch_json_list,
    gh_fetch_merge_base,
    gh_fetch_url,
    gh_graphql,
    gh_merge_pr,
    gh_post_commit_comment,
    gh_post_pr_comment,
    gh_update_pr_state,
    GHGraphQLError,
    GITHUB_API_URL,
    GitHubComment,
)
from gitutils import (
    are_ghstack_branches_in_sync,
    get_git_remote_name,
    get_git_repo_dir,
    GitRepo,
    patterns_to_regex,
    retries_decorator,
)
from greenlight_guard import (
    evaluate_greenlight_guard,
    GreenlightWaitWindow,
    GuardVerdict,
    PRUnderMerge,
)
from greenlight_identity import is_greenlight, normalize_login
from label_utils import (
    gh_add_labels,
    gh_remove_label,
    has_required_labels,
    LABEL_ERR_MSG,
    NOT_USER_FACING_LABEL,
)
from mergebot_status import (
    MERGE_FAILURE,
    MERGE_SUCCESS,
    REVERT_FAILURE,
    REVERT_SUCCESS,
    Status,
    with_status,
)
from native_stack import (
    branch_update_comments,
    build_native_stack_commits,
    build_native_stack_rebase,
    find_stack_dependents,
    get_native_stack,
    get_native_stack_landing_prs,
    NativeStackError,
    PR_UPDATED_ERROR,
    PULL_REQUEST_RESOLVED,
    push_branches,
    RE_GHSTACK_HEAD_REF,
    stack_dependencies_line,
)
from trymerge_explainer import get_revert_message, TryMergeExplainer


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from native_stack import NativeStack, StackEntry


# labels
MERGE_IN_PROGRESS_LABEL = "merging"
MERGE_COMPLETE_LABEL = "merged"


class JobCheckState(NamedTuple):
    name: str
    url: str
    status: str | None
    classification: str | None
    job_id: int | None
    title: str | None
    summary: str | None


JobNameToStateDict = dict[str, JobCheckState]


class WorkflowCheckState:
    def __init__(self, name: str, url: str, run_id: int, status: str | None):
        self.name: str = name
        self.url: str = url
        self.run_id: int = run_id
        self.status: str | None = status
        self.jobs: JobNameToStateDict = {}


# No bodyText: GitHub renders it per review, and on PRs with many long bot
# reviews rendering 100 of them exceeds GraphQL's ~10s limit (HTTP 502/504).
GH_PR_REVIEWS_FRAGMENT = """
fragment PRReviews on PullRequestReviewConnection {
  nodes {
    author {
      login
    }
    createdAt
    authorAssociation
    editor {
      login
    }
    databaseId
    url
    state
  }
  pageInfo {
    startCursor
    hasPreviousPage
  }
}
"""

GH_CHECKSUITES_FRAGMENT = """
fragment PRCheckSuites on CheckSuiteConnection {
  edges {
    node {
      workflowRun {
        workflow {
          name
          databaseId
        }
        databaseId
        url
      }
      checkRuns(first: 50) {
        nodes {
          name
          conclusion
          detailsUrl
          databaseId
          title
          summary
        }
        pageInfo {
          endCursor
          hasNextPage
        }
      }
      conclusion
    }
    cursor
  }
  pageInfo {
    hasNextPage
  }
}
"""

GH_COMMIT_AUTHORS_FRAGMENT = """
fragment CommitAuthors on PullRequestCommitConnection {
  nodes {
    commit {
      authors(first: 2) {
        nodes {
          user {
            login
          }
          email
          name
        }
      }
      oid
    }
  }
  pageInfo {
    endCursor
    hasNextPage
  }
}
"""

GH_GET_PR_INFO_QUERY = (
    GH_PR_REVIEWS_FRAGMENT
    + GH_CHECKSUITES_FRAGMENT
    + GH_COMMIT_AUTHORS_FRAGMENT
    + """
query ($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      closed
      isCrossRepository
      author {
        login
      }
      title
      body
      headRefName
      headRepository {
        nameWithOwner
      }
      baseRefName
      baseRefOid
      baseRepository {
        nameWithOwner
        isPrivate
        defaultBranchRef {
          name
        }
      }
      mergeCommit {
        oid
      }
      commits_with_authors: commits(first: 100) {
        ...CommitAuthors
        totalCount
      }
      commits(last: 1) {
        nodes {
          commit {
            checkSuites(first: 10) {
              ...PRCheckSuites
            }
            status {
              contexts {
                context
                state
                targetUrl
              }
            }
            oid
          }
        }
      }
      changedFiles
      files(first: 100) {
        nodes {
          path
        }
        pageInfo {
          endCursor
          hasNextPage
        }
      }
      reviews(last: 100) {
        ...PRReviews
      }
      comments(last: 5) {
        nodes {
          bodyText
          createdAt
          author {
            login
            url
          }
          authorAssociation
          editor {
            login
          }
          databaseId
          url
        }
        pageInfo {
          startCursor
          hasPreviousPage
        }
      }
      labels(first: 100) {
        edges {
          node {
            name
          }
        }
      }
    }
  }
}
"""
)

GH_GET_PR_NEXT_FILES_QUERY = """
query ($owner: String!, $name: String!, $number: Int!, $cursor: String!) {
  repository(name: $name, owner: $owner) {
    pullRequest(number: $number) {
      files(first: 100, after: $cursor) {
        nodes {
          path
        }
        pageInfo {
          endCursor
          hasNextPage
        }
      }
    }
  }
}
"""

GH_GET_PR_NEXT_CHECKSUITES = (
    GH_CHECKSUITES_FRAGMENT
    + """
query ($owner: String!, $name: String!, $number: Int!, $cursor: String!) {
  repository(name: $name, owner: $owner) {
    pullRequest(number: $number) {
      commits(last: 1) {
        nodes {
          commit {
            oid
            checkSuites(first: 10, after: $cursor) {
              ...PRCheckSuites
            }
          }
        }
      }
    }
  }
}
"""
)

GH_GET_PR_NEXT_CHECK_RUNS = """
query ($owner: String!, $name: String!, $number: Int!, $cs_cursor: String, $cr_cursor: String!) {
  repository(name: $name, owner: $owner) {
    pullRequest(number: $number) {
      commits(last: 1) {
        nodes {
          commit {
            oid
            checkSuites(first: 1, after: $cs_cursor) {
              nodes {
                checkRuns(first: 100, after: $cr_cursor) {
                  nodes {
                    name
                    conclusion
                    detailsUrl
                    databaseId
                    title
                    summary
                  }
                  pageInfo {
                    endCursor
                    hasNextPage
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
"""

GH_GET_PR_PREV_COMMENTS = """
query ($owner: String!, $name: String!, $number: Int!, $cursor: String!) {
  repository(name: $name, owner: $owner) {
    pullRequest(number: $number) {
      comments(last: 100, before: $cursor) {
        nodes {
          bodyText
          createdAt
          author {
            login
          }
          authorAssociation
          editor {
            login
          }
          databaseId
          url
        }
        pageInfo {
          startCursor
          hasPreviousPage
        }
      }
    }
  }
}
"""

# This query needs read-org permission
GH_GET_TEAM_MEMBERS_QUERY = """
query($org: String!, $name: String!, $cursor: String) {
  organization(login: $org) {
    team(slug: $name) {
      members(first: 100, after: $cursor) {
        nodes {
          login
        }
        pageInfo {
          hasNextPage
          endCursor
        }
      }
    }
  }
}
"""

GH_GET_PR_NEXT_AUTHORS_QUERY = (
    GH_COMMIT_AUTHORS_FRAGMENT
    + """
query ($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(name: $name, owner: $owner) {
    pullRequest(number: $number) {
      commits_with_authors: commits(first: 100, after: $cursor) {
        ...CommitAuthors
      }
    }
  }
}
"""
)

GH_GET_PR_PREV_REVIEWS_QUERY = (
    GH_PR_REVIEWS_FRAGMENT
    + """
query ($owner: String!, $name: String!, $number: Int!, $cursor: String!) {
  repository(name: $name, owner: $owner) {
    pullRequest(number: $number) {
      reviews(last: 100, before: $cursor) {
        ...PRReviews
      }
    }
  }
}
"""
)

# Apps that pytorch/test-infra's stripApprovalBot trusts as if they had write access
# (hasWritePermissions in torchci/lib/bot/utils.ts), by their GraphQL login.
TRUSTED_WRITE_BOT_LOGINS = frozenset(
    {"dependabot", "facebook-github-tools", "meta-codesync"}
)

# Kept out of GH_GET_PR_INFO_QUERY, whose text keys test_trymerge.py's recorded fixtures.
GH_GET_PR_APPROVAL_FRESHNESS_QUERY = """
query ($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      headRefOid
      author {
        __typename
        login
      }
      reviews(last: 100, states: [APPROVED, CHANGES_REQUESTED, DISMISSED]) {
        nodes {
          author {
            login
          }
          state
          submittedAt
          commit {
            oid
          }
        }
      }
      timelineItems(last: 1, itemTypes: [REOPENED_EVENT]) {
        nodes {
          ... on ReopenedEvent {
            createdAt
          }
        }
      }
    }
  }
}
"""

GH_GET_REPO_SUBMODULES = """
query ($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
    submodules(first: 100) {
      nodes {
        path
      }
      pageInfo {
        endCursor
        hasNextPage
      }
    }
  }
}
"""

RE_GHSTACK_DESC = re.compile(r"Stack.*:\r?\n(\* [^\r\n]+\r?\n)+", re.MULTILINE)
RE_PULL_REQUEST_RESOLVED = re.compile(
    r"(Pull Request resolved|Pull-Request-resolved|Pull-Request): "
    r"https://github.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pull/(?P<number>[0-9]+)",
    re.MULTILINE,
)
RE_PR_CC_LINE = re.compile(r"^cc:? @\w+.*\r?\n?$", re.MULTILINE)
RE_DIFF_REV = re.compile(r"^Differential Revision:.+?(D[0-9]+)", re.MULTILINE)
CIFLOW_LABEL = re.compile(r"^ciflow/.+")
CIFLOW_TRUNK_LABEL = re.compile(r"^ciflow/trunk")
MERGE_RULE_PATH = Path(".github") / "merge_rules.yaml"
REMOTE_MAIN_BRANCH = "origin/main"
DRCI_CHECKRUN_NAME = "Dr.CI"
INTERNAL_CHANGES_CHECKRUN_NAME = "Meta Internal-Only Changes Check"
HAS_NO_CONNECTED_DIFF_TITLE = (
    "There is no internal Diff connected, this can be merged now"
)
# Meta CodeSync creates this check-run in the queued state on every new head commit
# of a PR it tracks internally, and only ever completes it once someone imports that
# exact revision, so on a PR that has been rebased -- or was never imported -- it just
# stays queued ("PR has not been imported") until somebody imports again.  Because the
# merge loop waits on every check on the PR, not just the ones a merge rule requires,
# waiting on it stalls the merge until the job times out: on #189303 it sat queued for
# 29 hours, timing out one merge job and holding up the next.  So a pending one is not
# treated as blocking -- but only where CodeSync has cleared the commit through
# INTERNAL_CHANGES_CHECKRUN_NAME, which does conclude (see categorize_checks).
IMPORT_STATUS_CHECKRUN_NAME = "Import Status"
# This could be set to -1 to ignore all flaky and broken trunk failures. On the
# other hand, using a large value like 10 here might be useful in sev situation.
# Also caps how many gates one merge may skip on an AI CI Advisor verdict -- see
# categorize_checks.
IGNORABLE_FAILED_CHECKS_THESHOLD = 10
# How long merge() waits between checks of a PR's pending jobs.
MERGE_RETRY_INTERVAL_SECONDS = 5 * 60
# How long one merge treats a failed job as pending while its Dr.CI classification is
# still on the way: Dr.CI has not listed the job yet (it reads jobs from a database that
# lags GitHub), or the AI CI Advisor is still analyzing it (AI_PENDING). Either may move
# the job into a non-blocking category minutes later, and a merge that fails first makes
# the author retry by hand. Three 5-minute retries, fewer when Dr.CI answers slowly,
# cover the advisor's 6-minute p95 from dispatch to verdict. A job still blocking after
# that fails the merge as before.
CLASSIFICATION_WAIT_SECONDS = 15 * 60
# The details URL of a GitHub Actions job's check run, the only kind that can wait. App
# check runs (EasyCLA, the Meta internal-changes check) link elsewhere, and CRCR relay
# checks, which Dr.CI matches by name, link to a downstream run with no job part.
RE_GHA_JOB_URL = re.compile(r"/actions/runs/\d+/job/\d+")
# Classifications get_classifications gives a failed job whose classification is still
# on the way, and the reason with_waiting_reasons gives for it in messages.
AWAITING_CLASSIFICATIONS = {
    "DRCI_PENDING": "failed, waiting for Dr.CI to classify it",
    "AI_PENDING": "failed, waiting for the AI CI Advisor's verdict",
}
# Pauses before each retry of a failed Dr.CI call. Back-to-back retries land in the
# same second and fail together, as on #199675 and #201134, whose merges were then
# blocked by failures the AI CI Advisor had cleared.
DRCI_RETRY_DELAYS_SECONDS = (5, 15, 30)
# Longest a Dr.CI socket may sit silent. HUD caps the endpoint at 900 s
# (maxDuration in drci.ts) and sends nothing until it finishes, so only a
# connection that is truly stuck waits longer. A timed-out call is not retried.
DRCI_TIMEOUT_SECONDS = 960
# What to do after a failed Dr.CI call; see _drci_retry_kind.
DrciRetry = Literal["pause", "now", "stop"]

REVIEWS_PER_PAGE = 100
REVIEW_PAGE_LIMIT = 10

# CI docker images are keyed by the git tree hash of the .ci/docker directory
# (see .github/workflows/docker-builds.yml, which tags the images it builds with
# `git rev-parse HEAD:.ci/docker`).  A PR that touches these files must have its
# images pre-built and pushed to ECR by the docker-builds (ciflow/docker)
# workflow, and the .ci/docker tree hash of the merge commit must match the tree
# hash that was actually built.  If another docker-affecting PR lands in the
# skew window, the merge commit would reference an image tag that was never
# built, leaving every downstream trunk job unable to find its image (see the
# #190927 / #186302 land race).
DOCKER_CI_PATH = ".ci/docker"
DOCKER_BUILDS_WORKFLOW_NAME = "docker-builds"
# GitHub's GraphQL API can report a workflow by its file path instead of its
# `name:` (for example after a run of the workflow file failed to start), which
# prefixes its check names with the path.
DOCKER_BUILDS_WORKFLOW_PATH = ".github/workflows/docker-builds.yml"


def iter_issue_timeline_until_comment(
    org: str, repo: str, issue_number: int, target_comment_id: int, max_pages: int = 200
) -> Any:
    """
    Yield timeline entries in order until (and including) the entry whose id == target_comment_id
    for a 'commented' event. Stops once the target comment is encountered.
    """
    page = 1

    while page <= max_pages:
        url = (
            f"https://api.github.com/repos/{org}/{repo}/issues/{issue_number}/timeline"
        )
        params = {"per_page": 100, "page": page}

        batch = gh_fetch_json_list(url, params)

        if not batch:
            return
        for ev in batch:
            # The target is the issue comment row with event == "commented" and id == issue_comment_id
            if ev.get("event") == "commented" and ev.get("id") == target_comment_id:
                yield ev  # nothing in the timeline after this matters, so stop early
                return
            yield ev
        if len(batch) < 100:
            return
        page += 1

    # If we got here without finding the comment, then we either hit a bug or some github PR
    # has a _really_ long timeline.
    # The max # of pages found on any pytorch/pytorch PR at the time of this change was 41
    raise RuntimeError(
        f"Could not find a merge commit in the first {max_pages} pages of the timeline at url {url}."
        f"This is most likely a bug, please report it to the @pytorch/pytorch-dev-infra team."
    )


def sha_from_committed_event(ev: dict[str, Any]) -> str | None:
    """Extract SHA from committed event in timeline"""
    return ev.get("sha")


def sha_from_force_push_after(ev: dict[str, Any]) -> str | None:
    """Extract SHA from force push event in timeline"""
    # The current GitHub API format
    commit_id = ev.get("commit_id")
    if commit_id:
        return str(commit_id)

    # Legacy format
    after = ev.get("after") or ev.get("after_commit") or {}
    if isinstance(after, dict):
        return after.get("sha") or after.get("oid")
    return ev.get("after_sha") or ev.get("head_sha")


def gh_get_pr_info(org: str, proj: str, pr_no: int) -> Any:
    try:
        rc = gh_graphql(GH_GET_PR_INFO_QUERY, name=proj, owner=org, number=pr_no)
    except GHGraphQLError as e:
        # An org can forbid classic-PAT access to its resources.  When the PR
        # head lives in a fork owned by such an org, resolving headRepository
        # FORBIDs but the rest of the query still resolves.  Merging never
        # needs the field and tryrebase handles it being None, so tolerate
        # exactly that failure.
        rc = e.response
        errors = rc.get("errors") or []
        tolerable = all(
            err.get("type") == "FORBIDDEN"
            and (err.get("path") or [])[-1:] == ["headRepository"]
            for err in errors
        )
        pull_request = ((rc.get("data") or {}).get("repository") or {}).get(
            "pullRequest"
        )
        if not errors or not tolerable or pull_request is None:
            raise
        return pull_request
    return rc["data"]["repository"]["pullRequest"]


@cache
def gh_get_team_members(org: str, name: str) -> list[str]:
    rc: list[str] = []
    team_members: dict[str, Any] = {
        "pageInfo": {"hasNextPage": "true", "endCursor": None}
    }
    while bool(team_members["pageInfo"]["hasNextPage"]):
        query = gh_graphql(
            GH_GET_TEAM_MEMBERS_QUERY,
            org=org,
            name=name,
            cursor=team_members["pageInfo"]["endCursor"],
        )
        team = query["data"]["organization"]["team"]
        if team is None:
            warn(f"Requested non-existing team {org}/{name}")
            return []
        team_members = team["members"]
        rc += [member["login"] for member in team_members["nodes"]]
    return rc


def get_check_run_name_prefix(workflow_run: Any) -> str:
    if workflow_run is None:
        return ""
    else:
        return f"{workflow_run['workflow']['name']} / "


def is_passing_status(status: str | None) -> bool:
    return status is not None and status.upper() in ["SUCCESS", "SKIPPED", "NEUTRAL"]


def is_docker_affecting_files(files: Iterable[str]) -> bool:
    """Whether any of the given files change the CI docker image tree hash.

    The docker image tag is derived purely from the .ci/docker tree, so only
    changes under that directory matter (changes to docker-builds.yml or
    .lintrunner.toml re-trigger the build workflow but do not change the tag).
    """
    return any(f == DOCKER_CI_PATH or f.startswith(f"{DOCKER_CI_PATH}/") for f in files)


def get_docker_build_checks(checks: JobNameToStateDict) -> JobNameToStateDict:
    """Return the subset of checks that belong to the docker-builds workflow."""
    workflow_names = (DOCKER_BUILDS_WORKFLOW_NAME, DOCKER_BUILDS_WORKFLOW_PATH)
    return {
        name: check
        for name, check in checks.items()
        if any(
            name == workflow_name or name.startswith(f"{workflow_name} / ")
            for workflow_name in workflow_names
        )
    }


def add_workflow_conclusions(
    checksuites: Any,
    get_next_checkruns_page: Callable[[list[dict[str, dict[str, Any]]], int, Any], Any],
    get_next_checksuites: Callable[[Any], Any],
) -> JobNameToStateDict:
    # graphql seems to favor the most recent workflow run, so in theory we
    # shouldn't need to account for reruns, but do it just in case

    # workflow -> job -> job info
    workflows: dict[str, WorkflowCheckState] = {}

    # for the jobs that don't have a workflow
    no_workflow_obj: WorkflowCheckState = WorkflowCheckState("", "", 0, None)

    def add_conclusions(edges: Any) -> None:
        for edge_idx, edge in enumerate(edges):
            node = edge["node"]
            workflow_run = node["workflowRun"]
            checkruns = node["checkRuns"]

            workflow_obj: WorkflowCheckState = no_workflow_obj

            if workflow_run is not None:
                # This is the usual workflow run ID we see on GitHub
                workflow_run_id = workflow_run["databaseId"]
                # While this is the metadata name and ID of the workflow itself
                workflow_name = workflow_run["workflow"]["name"]
                workflow_id = workflow_run["workflow"]["databaseId"]

                workflow_conclusion = node["conclusion"]
                # Do not override existing status with cancelled
                if workflow_conclusion == "CANCELLED" and workflow_name in workflows:
                    continue

                # Only keep the latest workflow run for each workflow, heuristically,
                # it's the run with largest run ID
                if (
                    workflow_id not in workflows
                    or workflows[workflow_id].run_id < workflow_run_id
                ):
                    workflows[workflow_id] = WorkflowCheckState(
                        name=workflow_name,
                        status=workflow_conclusion,
                        url=workflow_run["url"],
                        run_id=workflow_run_id,
                    )
                workflow_obj = workflows[workflow_id]

            while checkruns is not None:
                for checkrun_node in checkruns["nodes"]:
                    if not isinstance(checkrun_node, dict):
                        warn(f"Expected dictionary, but got {type(checkrun_node)}")
                        continue
                    checkrun_name = f"{get_check_run_name_prefix(workflow_run)}{checkrun_node['name']}"
                    existing_checkrun = workflow_obj.jobs.get(checkrun_name)
                    if existing_checkrun is None or not is_passing_status(
                        existing_checkrun.status
                    ):
                        workflow_obj.jobs[checkrun_name] = JobCheckState(
                            checkrun_name,
                            checkrun_node["detailsUrl"],
                            checkrun_node["conclusion"],
                            classification=None,
                            job_id=checkrun_node["databaseId"],
                            title=checkrun_node["title"],
                            summary=checkrun_node["summary"],
                        )

                if bool(checkruns["pageInfo"]["hasNextPage"]):
                    checkruns = get_next_checkruns_page(edges, edge_idx, checkruns)
                else:
                    checkruns = None

    all_edges = checksuites["edges"].copy()
    while bool(checksuites["pageInfo"]["hasNextPage"]):
        checksuites = get_next_checksuites(checksuites)
        all_edges.extend(checksuites["edges"])

    add_conclusions(all_edges)

    # Flatten the dictionaries.  If there exists jobs in the workflow run, put
    # the jobs in but don't put the workflow in.  We care more about the jobs in
    # the workflow that ran than the container workflow.
    res: JobNameToStateDict = {}
    for workflow in workflows.values():
        if len(workflow.jobs) > 0:
            for job_name, job in workflow.jobs.items():
                res[job_name] = job
        else:
            res[workflow.name] = JobCheckState(
                workflow.name,
                workflow.url,
                workflow.status,
                classification=None,
                job_id=None,
                title=None,
                summary=None,
            )
    for job_name, job in no_workflow_obj.jobs.items():
        res[job_name] = job
    return res


def parse_args() -> Any:
    from argparse import ArgumentParser

    parser = ArgumentParser("Merge PR into default branch")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--revert", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--ignore-current", action="store_true")
    parser.add_argument("--check-mergeability", action="store_true")
    parser.add_argument("--comment-id", type=int)
    parser.add_argument("--reason", type=str)
    parser.add_argument("pr_num", type=int)
    return parser.parse_args()


def _unedited_comment_author(
    pr: GitHubPR, comment_id: int | None
) -> tuple[str, str | None] | None:
    """(author_login, author_url) of the triggering comment.

    None when there is no comment or it has been edited, so a caller can never
    act on an identity someone may have rewritten.
    """
    if comment_id is None:
        return None
    comment = pr.get_comment_by_id(comment_id)
    if comment.editor_login is not None:
        return None
    return comment.author_login, comment.author_url


def can_skip_internal_checks(pr: GitHubPR, comment_id: int | None = None) -> bool:
    author = _unedited_comment_author(pr, comment_id)
    if author is None:
        return False
    author_login, author_url = author
    if author_login == "facebook-github-bot":
        return True
    # facebook-github-tools is a GitHub App; identify by its app URL.
    return author_url == "https://github.com/apps/facebook-github-tools"


# Bot identities that auto-merge a co-dev PR once its internal Phabricator diff
# has landed. `meta-codesync` took this over from `facebook-github-tools`, so
# both are listed: the older one still appears on long-lived PRs.
#
# Matched on login rather than on the App URL that can_skip_internal_checks
# uses. Only `comments(last: 5)` selects `author { url }` — GH_GET_PR_PREV_COMMENTS
# and the reviews fragment select `login` alone, so author_url is silently None
# for any comment older than the prefetched window (see _comment_from_node's
# `.get("url", None)`). `login` is selected everywhere, and a `[bot]` suffix is
# unforgeable because GitHub usernames cannot contain brackets.
#
# Deliberately NOT reusing can_skip_internal_checks' allowlist. That predicate
# also waives the "must be landed via Phabricator" guard, so adding an identity
# to it is a trust decision; this list only decides whether a missing
# release-notes label is auto-filled.
CODEV_MERGE_BOT_LOGINS = frozenset(
    {
        "facebook-github-bot",
        "facebook-github-tools[bot]",
        "meta-codesync[bot]",
    }
)
# Same identities by App URL, for the queries that do select it.
CODEV_MERGE_BOT_APP_URLS = frozenset(
    {
        "https://github.com/apps/facebook-github-tools",
        "https://github.com/apps/meta-codesync",
    }
)


def is_bot_initiated_codev_merge(pr: GitHubPR, comment_id: int | None) -> bool:
    # A co-dev merge is initiated by one of the Meta export bots once the
    # internal Phabricator diff has landed. Such a PR always carries a
    # "Differential Revision:" line (get_diff_revision); the local check runs
    # first so a human merge does not pay a comment fetch just to be rejected.
    if pr.get_diff_revision() is None:
        return False
    author = _unedited_comment_author(pr, comment_id)
    if author is None:
        return False
    author_login, author_url = author
    return (
        author_login in CODEV_MERGE_BOT_LOGINS or author_url in CODEV_MERGE_BOT_APP_URLS
    )


def post_pr_comment(
    org: str,
    project: str,
    pr_num: int,
    comment: str,
    *,
    status: Status | None,
    comment_id: int | None = None,
    dry_run: bool = False,
) -> None:
    """Post a mergebot comment on a PR. Every comment trymerge posts goes through here.

    `status` is required: a reply that reports how a merge or revert command went
    passes its outcome, which is appended as a hidden machine-readable tag (see
    mergebot_status.py); any other comment (a notice, a waiting message) passes None.
    A tagged reply also passes `comment_id`, the comment that issued the command.
    """
    gh_post_pr_comment(
        org,
        project,
        pr_num,
        with_status(comment, status, comment_id),
        dry_run=dry_run,
    )


def ensure_mergeable_labels(
    pr: GitHubPR, comment_id: int | None, dry_run: bool
) -> None:
    if has_required_labels(pr):
        return
    # A co-dev merge runs after the internal diff already landed, so the author
    # can no longer act on a missing release-notes label. Auto-apply
    # "topic: not user facing" to unblock (as maintainers do manually today) and
    # leave a comment so the choice is auditable and can be corrected if the
    # change is in fact user facing. Human-initiated merges still fail.
    if is_bot_initiated_codev_merge(pr, comment_id):
        # Comment BEFORE labeling. If the label went on first and the comment
        # then failed, the merge would abort with the PR already satisfying
        # has_required_labels — so the retry would take the early return above
        # and the promised audit trail would never be written.
        post_pr_comment(
            pr.org,
            pr.project,
            pr.pr_num,
            f"Adding the `{NOT_USER_FACING_LABEL}` label automatically: this co-dev "
            "PR is being merged after its internal diff landed, without a "
            "release-notes label. If this change is user facing, please replace "
            "the label with the appropriate `release notes: ...` one.",
            status=None,
            dry_run=dry_run,
        )
        gh_add_labels(pr.org, pr.project, pr.pr_num, [NOT_USER_FACING_LABEL], dry_run)
    else:
        raise RuntimeError(LABEL_ERR_MSG.lstrip(" #"))


def _revlist_to_prs(
    repo: GitRepo,
    pr: GitHubPR,
    rev_list: Iterable[str],
    should_skip: Callable[[int, GitHubPR], bool] | None = None,
) -> list[tuple[GitHubPR, str]]:
    rc: list[tuple[GitHubPR, str]] = []
    for idx, rev in enumerate(rev_list):
        msg = repo.commit_message(rev)
        # findall doesn't return named captures, so we need to use finditer
        all_matches = list(RE_PULL_REQUEST_RESOLVED.finditer(msg))
        if len(all_matches) != 1:
            raise RuntimeError(
                f"Found an unexpected number of PRs mentioned in commit {rev}: "
                f"{len(all_matches)}.  This is probably because you are using an "
                "old version of ghstack.  Please update ghstack and resubmit "
                "your PRs"
            )

        m = all_matches[0]
        if pr.org != m.group("owner") or pr.project != m.group("repo"):
            raise RuntimeError(
                f"PR {m.group('number')} resolved to wrong owner/repo pair"
            )
        pr_num = int(m.group("number"))
        candidate = GitHubPR(pr.org, pr.project, pr_num) if pr_num != pr.pr_num else pr
        if should_skip is not None and should_skip(idx, candidate):
            continue
        rc.append((candidate, rev))
    return rc


def get_ghstack_prs(
    repo: GitRepo, pr: GitHubPR, open_only: bool = True
) -> list[tuple[GitHubPR, str]]:
    """
    Get the PRs in the stack that are below this PR (inclusive).  Throws error if any of the open PRs are out of sync.
    @:param open_only: Only return open PRs
    """
    # For ghstack, cherry-pick commits based from origin
    orig_ref = f"{repo.remote}/{pr.get_ghstack_orig_ref()}"
    rev_list = repo.revlist(f"{pr.default_branch()}..{orig_ref}")

    def skip_func(idx: int, candidate: GitHubPR) -> bool:
        if not open_only or not candidate.is_closed():
            return False
        print(
            f"Skipping {idx + 1} of {len(rev_list)} PR (#{candidate.pr_num}) as its already been merged"
        )
        return True

    if not pr.is_ghstack_pr():
        raise AssertionError(
            f"Expected PR #{pr.pr_num} to be a ghstack PR, but head_ref is {pr.head_ref()}"
        )
    entire_stack = _revlist_to_prs(repo, pr, reversed(rev_list), skip_func)
    print(
        f"Found {len(entire_stack)} PRs in the stack for {pr.pr_num}: {[x[0].pr_num for x in entire_stack]}"
    )

    for stacked_pr, rev in entire_stack:
        if stacked_pr.is_closed():
            continue
        base_ref = stacked_pr.base_ref()
        if base_ref == pr.default_branch():
            base_ref = repo.get_merge_base(
                f"{repo.remote}/{base_ref}", f"{repo.remote}/{stacked_pr.head_ref()}"
            )
        if not are_ghstack_branches_in_sync(repo, stacked_pr.head_ref(), base_ref):
            raise RuntimeError(
                f"PR {stacked_pr.pr_num} is out of sync with the corresponding revision {rev} on "
                + f"branch {stacked_pr.get_ghstack_orig_ref()} that would be merged into {stacked_pr.default_branch()}.  "
                + "This usually happens because there is a non ghstack change in the PR.  "
                + f"Please sync them and try again (ex. make the changes on {orig_ref} and run ghstack)."
            )
    return entire_stack


def get_native_stack_prs(
    repo: GitRepo, pr: GitHubPR, stack: NativeStack | None
) -> list[tuple[GitHubPR, StackEntry, str]]:
    """The open PRs of `pr`'s GitHub-native `stack` that merging `pr` lands, bottom
    first, each with its stack entry and the commit its changes start from."""
    if stack is None:
        raise NativeStackError(f"PR #{pr.pr_num} is not in a stack")
    rc: list[tuple[GitHubPR, StackEntry, str]] = []
    for entry, lower in get_native_stack_landing_prs(
        repo, pr.org, pr.project, stack, pr.pr_num, pr.default_branch()
    ):
        num = entry.number
        stacked = pr if num == pr.pr_num else GitHubPR(pr.org, pr.project, num)
        if stacked.last_commit_sha() != entry.head_oid:
            raise NativeStackError(PR_UPDATED_ERROR.format(num))
        rc.append((stacked, entry, lower))
    return rc


def check_native_stack_mergeability(
    repo: GitRepo, pr: GitHubPR, stack: NativeStack
) -> None:
    """Build, without pushing them or touching the worktree, the commits that merging
    `pr` would land from its GitHub-native `stack`; raises NativeStackError when the
    stack cannot land."""
    native_prs = get_native_stack_prs(repo, pr, stack)
    base = repo.rev_parse(f"refs/remotes/{repo.remote}/{pr.default_branch()}")
    landing = [(entry, lower) for _, entry, lower in native_prs]
    commits = [(p.get_author(), p.get_title()) for p, _, _ in native_prs]
    build_native_stack_commits(repo, base, landing, commits)


def get_prs_to_merge(
    repo: GitRepo, pr: GitHubPR, native_stack: NativeStack | None = None
) -> list[GitHubPR]:
    """The open PRs that merging `pr` lands, bottom first."""
    if pr.is_ghstack_pr():
        return [p for p, _ in get_ghstack_prs(repo, pr)]  # raises error if out of sync
    if native_stack is not None:
        return [p for p, _, _ in get_native_stack_prs(repo, pr, native_stack)]
    return [pr]


class GitHubPR:
    def __init__(self, org: str, project: str, pr_num: int) -> None:
        if not isinstance(pr_num, int):
            raise AssertionError(
                f"pr_num must be an int, got {type(pr_num).__name__}: {pr_num}"
            )
        self.org = org
        self.project = project
        self.pr_num = pr_num
        self.info = gh_get_pr_info(org, project, pr_num)
        self.changed_files: list[str] | None = None
        self.labels: list[str] | None = None
        self.conclusions: JobNameToStateDict | None = None
        self.comments: list[GitHubComment] | None = None
        self._authors: list[tuple[str, str]] | None = None
        self._reviews: list[tuple[str, str]] | None = None
        self._stale_approvers: set[str] = set()
        self._approval_freshness_checked = False
        self.merge_base: str | None = None
        self.submodules: list[str] | None = None

    def is_closed(self) -> bool:
        return bool(self.info["closed"])

    def is_cross_repo(self) -> bool:
        return bool(self.info["isCrossRepository"])

    def base_ref(self) -> str:
        return cast(str, self.info["baseRefName"])

    def default_branch(self) -> str:
        return cast(str, self.info["baseRepository"]["defaultBranchRef"]["name"])

    def head_ref(self) -> str:
        return cast(str, self.info["headRefName"])

    def is_ghstack_pr(self) -> bool:
        return RE_GHSTACK_HEAD_REF.match(self.head_ref()) is not None

    def get_ghstack_orig_ref(self) -> str:
        if not self.is_ghstack_pr():
            raise AssertionError(
                f"get_ghstack_orig_ref called on non-ghstack PR #{self.pr_num}"
            )
        return re.sub(r"/head$", "/orig", self.head_ref())

    def is_base_repo_private(self) -> bool:
        return bool(self.info["baseRepository"]["isPrivate"])

    def get_changed_files_count(self) -> int:
        return int(self.info["changedFiles"])

    def last_commit(self) -> Any:
        return self.info["commits"]["nodes"][-1]["commit"]

    def last_commit_sha(self, default: str | None = None) -> str:
        # for commits, the oid is the sha

        if default is None:
            return str(self.last_commit()["oid"])

        return str(self.last_commit().get("oid", default))

    def get_merge_base(self) -> str:
        if self.merge_base:
            return self.merge_base

        last_commit_sha = self.last_commit_sha()
        # NB: We could use self.base_ref() here for regular PR, however, that doesn't
        # work for ghstack where the base is the custom branch, i.e. gh/USER/ID/base,
        # so let's just use main instead
        self.merge_base = gh_fetch_merge_base(
            self.org, self.project, last_commit_sha, self.default_branch()
        )

        # Fallback to baseRefOid if the API call fails, i.e. rate limit. Note that baseRefOid
        # points to the base ref associated with the PR or, in other words, the head of main
        # when the PR is created or rebased. This is not necessarily the merge base commit,
        # but it could serve as a fallback in most cases and it's readily available as part
        # of the PR info
        if not self.merge_base:
            self.merge_base = cast(str, self.info["baseRefOid"])

        return self.merge_base

    def get_changed_files(self) -> list[str]:
        if self.changed_files is None:
            info = self.info
            unique_changed_files = set()
            # Do not try to fetch more than 10K files
            for _ in range(100):
                unique_changed_files.update([x["path"] for x in info["files"]["nodes"]])
                if not info["files"]["pageInfo"]["hasNextPage"]:
                    break
                rc = gh_graphql(
                    GH_GET_PR_NEXT_FILES_QUERY,
                    name=self.project,
                    owner=self.org,
                    number=self.pr_num,
                    cursor=info["files"]["pageInfo"]["endCursor"],
                )
                info = rc["data"]["repository"]["pullRequest"]
            self.changed_files = list(unique_changed_files)

        if len(self.changed_files) != self.get_changed_files_count():
            raise RuntimeError("Changed file count mismatch")
        return self.changed_files

    def get_submodules(self) -> list[str]:
        if self.submodules is None:
            rc = gh_graphql(GH_GET_REPO_SUBMODULES, name=self.project, owner=self.org)
            info = rc["data"]["repository"]["submodules"]
            self.submodules = [s["path"] for s in info["nodes"]]
        return self.submodules

    def get_changed_submodules(self) -> list[str]:
        submodules = self.get_submodules()
        return [f for f in self.get_changed_files() if f in submodules]

    def is_docker_affecting(self) -> bool:
        """Whether this PR modifies files that change the CI docker image tag."""
        return is_docker_affecting_files(self.get_changed_files())

    def has_invalid_submodule_updates(self) -> bool:
        """Submodule updates in PR are invalid if submodule keyword
        is not mentioned in neither the title nor body/description
        nor in any of the labels.
        """
        return (
            len(self.get_changed_submodules()) > 0
            and "submodule" not in self.get_title().lower()
            and "submodule" not in self.get_body().lower()
            and all("submodule" not in label for label in self.get_labels())
        )

    def _get_reviews(self) -> list[tuple[str, str]]:
        if self._reviews is None:
            self._reviews = []
            info = self.info
            for _ in range(100):
                nodes = info["reviews"]["nodes"]
                self._reviews = [
                    (node["author"]["login"], node["state"]) for node in nodes
                ] + self._reviews
                if not info["reviews"]["pageInfo"]["hasPreviousPage"]:
                    break
                rc = gh_graphql(
                    GH_GET_PR_PREV_REVIEWS_QUERY,
                    name=self.project,
                    owner=self.org,
                    number=self.pr_num,
                    cursor=info["reviews"]["pageInfo"]["startCursor"],
                )
                info = rc["data"]["repository"]["pullRequest"]
        reviews = {
            author: state for author, state in self._reviews if state != "COMMENTED"
        }
        return list(reviews.items())

    def get_approved_by(self) -> list[str]:
        return [
            login
            for (login, state) in self._get_reviews()
            if state == "APPROVED" and login not in self._stale_approvers
        ]

    def get_changes_requested_by(self) -> list[str]:
        return [
            login
            for (login, state) in self._get_reviews()
            if state == "CHANGES_REQUESTED"
        ]

    def get_updated_at(self) -> str | None:
        """The PR's `updated_at` timestamp, or None if it could not be read.

        Read over REST rather than added to GH_GET_PR_INFO_QUERY because that query's
        text is the cache key for test_trymerge.py's recorded GraphQL fixtures, so
        adding a field to it invalidates every one of them.
        """
        try:
            info = gh_fetch_json_dict(
                f"{GITHUB_API_URL}/repos/{self.org}/{self.project}/pulls/{self.pr_num}"
            )
            updated_at = info.get("updated_at")
            return str(updated_at) if updated_at else None
        except Exception as e:
            print(f"Warning: failed to read updated_at for PR #{self.pr_num}: {e}")
            traceback.print_exc()
            return None

    def get_bot_reviewers(self) -> frozenset[str] | None:
        """Logins of this PR's reviewers that GitHub reports as Bot accounts, or None.

        GraphQL renders an App's login bare, so `_get_reviews` cannot tell a GitHub App
        apart from a human; only the REST reviews payload carries `user.type`. GitHub
        returns reviews oldest first, so every page has to be walked to see the recent
        ones; a PR with more than `REVIEW_PAGE_LIMIT` pages of reviews leaves the tail
        unclassified.

        None means GitHub could not be asked, which callers must not read as "this PR
        has no App reviewers": that would turn a transient GitHub failure into a
        permanent merge refusal.
        """
        bots = set()
        try:
            for page in range(1, REVIEW_PAGE_LIMIT + 1):
                reviews = gh_fetch_json_list(
                    f"{GITHUB_API_URL}/repos/{self.org}/{self.project}/pulls/{self.pr_num}/reviews",
                    params={"per_page": REVIEWS_PER_PAGE, "page": page},
                )
                for review in reviews:
                    user = review.get("user")
                    if not isinstance(user, dict):
                        continue
                    if str(user.get("type", "")).lower() == "bot" and user.get("login"):
                        bots.add(str(user["login"]))
                if len(reviews) < REVIEWS_PER_PAGE:
                    break
        except Exception as e:
            print(f"Warning: failed to read reviewer types for PR #{self.pr_num}: {e}")
            traceback.print_exc()
            return None
        return frozenset(bots)

    def get_commit_count(self) -> int:
        return int(self.info["commits_with_authors"]["totalCount"])

    def get_commit_sha_at_comment(self, comment_id: int) -> str | None:
        """
        Get the PR head commit SHA that was present when a specific comment was posted.
        This ensures we only merge the state of the PR at the time the merge command was issued,
        not any subsequent commits that may have been pushed after.

        Returns None if no head-changing events found before the comment or if the comment was not found.
        """
        head = None

        try:
            for event in iter_issue_timeline_until_comment(
                self.org, self.project, self.pr_num, comment_id
            ):
                etype = event.get("event")
                if etype == "committed":
                    sha = sha_from_committed_event(event)
                    if sha:
                        head = sha
                        print(f"Timeline: Found commit event for SHA {sha}")
                elif etype == "head_ref_force_pushed":
                    sha = sha_from_force_push_after(event)
                    if sha:
                        head = sha
                        print(f"Timeline: Found force push event for SHA {sha}")
                elif etype == "commented":
                    if event.get("id") == comment_id:
                        print(f"Timeline: Found final comment with sha {sha}")
                        return head
        except Exception as e:
            print(
                f"Warning: Failed to reconstruct timeline for comment {comment_id}: {e}"
            )
            return None

        print(f"Did not find comment with id {comment_id} in the PR timeline")
        return None

    def get_pr_creator_login(self) -> str:
        return cast(str, self.info["author"]["login"])

    def is_dependabot_pr(self) -> bool:
        # GraphQL reports the bot's login as `dependabot`, REST as `dependabot[bot]`
        return normalize_login(self.get_pr_creator_login()) == "dependabot"

    def _fetch_authors(self) -> list[tuple[str, str]]:
        if self._authors is not None:
            return self._authors
        authors: list[tuple[str, str]] = []

        def add_authors(info: dict[str, Any]) -> None:
            for node in info["commits_with_authors"]["nodes"]:
                for author_node in node["commit"]["authors"]["nodes"]:
                    user_node = author_node["user"]
                    author = f"{author_node['name']} <{author_node['email']}>"
                    if user_node is None:
                        # If author is not github user, user node will be null
                        authors.append(("", author))
                    else:
                        authors.append((cast(str, user_node["login"]), author))

        info = self.info
        for _ in range(100):
            add_authors(info)
            if not info["commits_with_authors"]["pageInfo"]["hasNextPage"]:
                break
            rc = gh_graphql(
                GH_GET_PR_NEXT_AUTHORS_QUERY,
                name=self.project,
                owner=self.org,
                number=self.pr_num,
                cursor=info["commits_with_authors"]["pageInfo"]["endCursor"],
            )
            info = rc["data"]["repository"]["pullRequest"]
        self._authors = authors
        return authors

    def get_committer_login(self, num: int = 0) -> str:
        return self._fetch_authors()[num][0]

    def get_committer_author(self, num: int = 0) -> str:
        return self._fetch_authors()[num][1]

    def get_labels(self) -> list[str]:
        if self.labels is not None:
            return self.labels
        labels = (
            [node["node"]["name"] for node in self.info["labels"]["edges"]]
            if "labels" in self.info
            else []
        )
        self.labels = labels
        return self.labels

    def get_checkrun_conclusions(self) -> JobNameToStateDict:
        """Returns dict of checkrun -> [conclusion, url]"""
        if self.conclusions is not None:
            return self.conclusions
        orig_last_commit = self.last_commit()

        def get_pr_next_check_runs(
            edges: list[dict[str, dict[str, Any]]], edge_idx: int, checkruns: Any
        ) -> Any:
            rc = gh_graphql(
                GH_GET_PR_NEXT_CHECK_RUNS,
                name=self.project,
                owner=self.org,
                number=self.pr_num,
                cs_cursor=edges[edge_idx - 1]["cursor"] if edge_idx > 0 else None,
                cr_cursor=checkruns["pageInfo"]["endCursor"],
            )
            last_commit = rc["data"]["repository"]["pullRequest"]["commits"]["nodes"][
                -1
            ]["commit"]
            checkruns = last_commit["checkSuites"]["nodes"][-1]["checkRuns"]
            return checkruns

        def get_pr_next_checksuites(checksuites: Any) -> Any:
            rc = gh_graphql(
                GH_GET_PR_NEXT_CHECKSUITES,
                name=self.project,
                owner=self.org,
                number=self.pr_num,
                cursor=checksuites["edges"][-1]["cursor"],
            )
            info = rc["data"]["repository"]["pullRequest"]
            last_commit = info["commits"]["nodes"][-1]["commit"]
            if last_commit["oid"] != orig_last_commit["oid"]:
                raise RuntimeError("Last commit changed on PR")
            return last_commit["checkSuites"]

        checksuites = orig_last_commit["checkSuites"]

        self.conclusions = add_workflow_conclusions(
            checksuites, get_pr_next_check_runs, get_pr_next_checksuites
        )

        # Append old style statuses(like ones populated by CircleCI or EasyCLA) to conclusions
        if orig_last_commit["status"] and orig_last_commit["status"]["contexts"]:
            for status in orig_last_commit["status"]["contexts"]:
                name = status["context"]
                self.conclusions[name] = JobCheckState(
                    name,
                    status["targetUrl"],
                    status["state"],
                    classification=None,
                    job_id=None,
                    title=None,
                    summary=None,
                )

        # Same issue for Claude Code: triggered by comment events, uses a
        # protected environment (bedrock), resulting in ACTION_REQUIRED
        # check suite conclusions that block merges
        self.conclusions.pop("Claude Code", None)

        return self.conclusions

    def get_authors(self) -> dict[str, str]:
        rc = {}
        for idx in range(len(self._fetch_authors())):
            rc[self.get_committer_login(idx)] = self.get_committer_author(idx)

        return rc

    def get_author(self) -> str:
        authors = self.get_authors()
        if len(authors) == 1:
            return next(iter(authors.values()))
        creator = self.get_pr_creator_login()
        # If PR creator is not among authors
        # Assume it was authored by first commit author
        if creator not in authors:
            return self.get_committer_author(0)
        return authors[creator]

    def get_title(self) -> str:
        return cast(str, self.info["title"])

    def get_body(self) -> str:
        return cast(str, self.info["body"])

    def get_merge_commit(self) -> str | None:
        mc = self.info["mergeCommit"]
        return mc["oid"] if mc is not None else None

    def get_pr_url(self) -> str:
        return f"https://github.com/{self.org}/{self.project}/pull/{self.pr_num}"

    @staticmethod
    def _comment_from_node(node: Any) -> GitHubComment:
        editor = node["editor"]
        return GitHubComment(
            body_text=node.get("bodyText"),
            created_at=node.get("createdAt", ""),
            author_login=node["author"]["login"],
            author_url=node["author"].get("url", None),
            author_association=node["authorAssociation"],
            editor_login=editor["login"] if editor else None,
            database_id=node["databaseId"],
            url=node["url"],
        )

    def get_comments(self) -> list[GitHubComment]:
        if self.comments is not None:
            return self.comments
        self.comments = []
        info = self.info["comments"]
        # Do not try to fetch more than 10K comments
        for _ in range(100):
            self.comments = [
                self._comment_from_node(node) for node in info["nodes"]
            ] + self.comments
            if not info["pageInfo"]["hasPreviousPage"]:
                break
            rc = gh_graphql(
                GH_GET_PR_PREV_COMMENTS,
                name=self.project,
                owner=self.org,
                number=self.pr_num,
                cursor=info["pageInfo"]["startCursor"],
            )
            info = rc["data"]["repository"]["pullRequest"]["comments"]
        return self.comments

    def get_last_comment(self) -> GitHubComment:
        return self._comment_from_node(self.info["comments"]["nodes"][-1])

    def get_comment_by_id(self, database_id: int) -> GitHubComment:
        if self.comments is None:
            # Fastpath - try searching in partial prefetched comments
            for node in self.info["comments"]["nodes"]:
                comment = self._comment_from_node(node)
                if comment.database_id == database_id:
                    return comment

        for comment in self.get_comments():
            if comment.database_id == database_id:
                return comment

        # The comment could have actually been a review left on the PR (the message written alongside the review).
        # (This is generally done to trigger the merge right when a comment is left)
        # Check those review comments to see if one of those was the comment in question.
        for node in self.info["reviews"]["nodes"]:
            # Review nodes select no bodyText or author url, so both stay None
            comment = self._comment_from_node(node)
            if comment.database_id == database_id:
                return comment

        raise RuntimeError(f"Comment with id {database_id} not found")

    def get_diff_revision(self) -> str | None:
        rc = RE_DIFF_REV.search(self.get_body())
        return rc.group(1) if rc is not None else None

    def has_internal_changes(self) -> bool:
        checkrun_name = INTERNAL_CHANGES_CHECKRUN_NAME
        if self.get_diff_revision() is None:
            return False
        checks = self.get_checkrun_conclusions()
        if checks is None or checkrun_name not in checks:
            return False
        return checks[checkrun_name].status != "SUCCESS"

    def has_no_connected_diff(self) -> bool:
        checkrun_name = INTERNAL_CHANGES_CHECKRUN_NAME
        checks = self.get_checkrun_conclusions()
        if checks is None or checkrun_name not in checks:
            return False
        return checks[checkrun_name].title == HAS_NO_CONNECTED_DIFF_TITLE

    def merge_ghstack_into(
        self,
        repo: GitRepo,
        skip_mandatory_checks: bool,
        comment_id: int | None = None,
        skip_all_rule_checks: bool = False,
        ghstack_prs: list[tuple[GitHubPR, str]] | None = None,
        ignore_current_checks: set[tuple[int, str]] | None = None,
    ) -> list[GitHubPR]:
        if not self.is_ghstack_pr():
            raise AssertionError(
                f"merge_ghstack_into called on non-ghstack PR #{self.pr_num}"
            )
        if ghstack_prs is None:
            ghstack_prs = get_ghstack_prs(
                repo, self, open_only=False
            )  # raises error if out of sync
        pr_dependencies = []
        for pr, rev in ghstack_prs:
            if pr.is_closed():
                pr_dependencies.append(pr)
                continue

            commit_msg = pr.gen_commit_message(
                filter_ghstack=True, ghstack_deps=pr_dependencies
            )
            if pr.pr_num != self.pr_num and not skip_all_rule_checks:
                check_stacked_pr_merge_rule(
                    pr,
                    repo,
                    skip_mandatory_checks=skip_mandatory_checks,
                    skip_internal_checks=can_skip_internal_checks(self, comment_id),
                    ignore_current_checks=ignore_current_checks,
                )
            repo.cherry_pick(rev)
            repo.amend_commit_message(commit_msg)
            pr_dependencies.append(pr)
        return [x for x, _ in ghstack_prs if not x.is_closed()]

    def merge_native_stack_into(
        self,
        repo: GitRepo,
        stack: NativeStack,
        native_prs: list[tuple[GitHubPR, StackEntry, str]],
        docker_pr: GitHubPR | None,
        dry_run: bool,
    ) -> list[GitHubPR]:
        """Commit `native_prs`, as get_native_stack_prs returned them for `stack`, one
        commit per PR, onto the default branch it fetched, push them and return their
        PRs."""
        default_branch = self.default_branch()
        commits = []
        for pr, entry, _ in native_prs:
            deps = [e.number for e in stack.entries if e.position < entry.position]
            message = pr.gen_commit_message(stack_deps=deps)
            commits.append((pr.get_author(), message))
        base = repo.rev_parse(f"refs/remotes/{repo.remote}/{default_branch}")
        landing = [(entry, lower) for _, entry, lower in native_prs]
        top = build_native_stack_commits(repo, base, landing, commits)
        repo._run_git("checkout", "-B", default_branch, top)
        # Log, but do not block on, a docker land race.
        if docker_pr is not None:
            warn_on_docker_merge_skew(repo, docker_pr)
        repo.push(default_branch, dry_run)
        return [pr for pr, _, _ in native_prs]

    def gen_commit_message(
        self,
        filter_ghstack: bool = False,
        ghstack_deps: list[GitHubPR] | None = None,
        stack_deps: list[int] | None = None,
    ) -> str:
        """Fetches title and body from PR description
        adds reviewed by, pull request resolved and optionally
        filters out ghstack info"""
        # Adding the url here makes it clickable within the Github UI
        approved_by_urls = ", ".join(
            prefix_with_github_url(login) for login in self.get_approved_by()
        )
        # Remove "cc: " line from the message body
        msg_body = re.sub(RE_PR_CC_LINE, "", self.get_body())
        if filter_ghstack:
            msg_body = re.sub(RE_GHSTACK_DESC, "", msg_body)
        msg = self.get_title() + f" (#{self.pr_num})\n\n"
        msg += msg_body

        msg += f"\n{PULL_REQUEST_RESOLVED}{self.get_pr_url()}\n"
        msg += f"Approved by: {approved_by_urls}\n"
        if ghstack_deps:
            msg += f"ghstack dependencies: {', '.join([f'#{pr.pr_num}' for pr in ghstack_deps])}\n"
        if stack_deps:
            msg += f"{stack_dependencies_line(stack_deps)}\n"

        # Mention PR co-authors, which should be at the end of the message
        # And separated from the body by two newlines
        first_coauthor = True
        for author_login, author_name in self.get_authors().items():
            if author_login != self.get_pr_creator_login():
                if first_coauthor:
                    msg, first_coauthor = (msg + "\n", False)
                msg += f"\nCo-authored-by: {author_name}"

        return msg

    def add_numbered_label(self, label_base: str, dry_run: bool) -> None:
        labels = self.get_labels() if self.labels is not None else []
        full_label = label_base
        count = 0
        numbered = re.compile(rf"{re.escape(label_base)}X\d+")
        for label in labels:
            # Count only this label's own repeats: a substring match let an
            # unrelated label such as "mergedog" turn "merged" into "mergedX1".
            if label == label_base or numbered.fullmatch(label):
                count += 1
                full_label = f"{label_base}X{count}"
        self.add_label(full_label, dry_run)

    def add_label(self, label: str, dry_run: bool) -> None:
        gh_add_labels(self.org, self.project, self.pr_num, [label], dry_run)

    def merge_into(
        self,
        repo: GitRepo,
        *,
        skip_mandatory_checks: bool = False,
        dry_run: bool = False,
        comment_id: int,
        ignore_current_checks: set[tuple[int, str]] | None = None,
        greenlight_wait: GreenlightWaitWindow | None = None,
        native_stack: NativeStack | None = None,
        classification_wait: ClassificationWaitWindow | None = None,
    ) -> None:
        skip_internal_checks = can_skip_internal_checks(self, comment_id)
        check_approval_freshness(self)
        # Raises exception if matching rule is not found
        (
            merge_rule,
            pending_checks,
            failed_checks,
            ignorable_checks,
        ) = find_matching_merge_rule(
            self,
            repo,
            skip_mandatory_checks=skip_mandatory_checks,
            skip_internal_checks=skip_internal_checks,
            ignore_current_checks=ignore_current_checks,
            classification_wait=classification_wait,
        )
        ghstack_prs: list[tuple[GitHubPR, str]] | None = None
        stack: NativeStack | None = None
        native_prs: list[tuple[GitHubPR, StackEntry, str]] = []
        prs_to_merge = [self]
        if self.is_ghstack_pr():
            ghstack_prs = get_ghstack_prs(repo, self, open_only=False)
            prs_to_merge = [pr for pr, _ in ghstack_prs if not pr.is_closed()]
        elif native_stack is not None:
            stack = get_native_stack(self.org, self.project, self.pr_num)
            native_prs = get_native_stack_prs(repo, self, stack)
            prs_to_merge = [pr for pr, _, _ in native_prs]
        # Before the greenlight check: whether a lower PR's human approvals suffice can
        # depend on its CI, so that question waits until the PR's own checks pass.
        for pr in prs_to_merge:
            if pr.pr_num != self.pr_num:
                check_stacked_pr_merge_rule(
                    pr,
                    repo,
                    skip_mandatory_checks=skip_mandatory_checks,
                    skip_internal_checks=skip_internal_checks,
                    ignore_current_checks=ignore_current_checks,
                    classification_wait=classification_wait,
                )

        check_greenlight_reviewed_head_sha(
            self,
            repo,
            prs_to_merge,
            wait_window=greenlight_wait,
            dry_run=dry_run,
            skip_mandatory_checks=skip_mandatory_checks,
            skip_internal_checks=skip_internal_checks,
            ignore_current_checks=ignore_current_checks,
        )

        # A stacked merge lands all open PRs below this one. Use the topmost
        # docker-affecting PR because its cumulative head has the final docker
        # tree for which images must have been built. Enforced even on force
        # merges.
        docker_pr = get_topmost_docker_pr(prs_to_merge)
        if docker_pr is not None:
            check_docker_builds_ready(docker_pr)

        merge_commit_sha: str | None = None
        # GitHub's merge endpoint does not support stacked PRs.
        if stack is not None:
            additional_merged_prs = self.merge_native_stack_into(
                repo, stack, native_prs, docker_pr, dry_run
            )
        # Dependabot commits are authored/signed by the bot; merge them through
        # GitHub's squash+merge API so that signature is preserved and dependabot
        # can track the merge, instead of re-authoring a squash commit locally.
        elif self.is_dependabot_pr():
            additional_merged_prs = []
            merge_commit_sha = self.merge_via_github_api(dry_run)
        else:
            additional_merged_prs = self.merge_changes_locally(
                repo,
                skip_mandatory_checks,
                comment_id,
                # Checked above, before the greenlight check.
                skip_all_rule_checks=True,
                ghstack_prs=ghstack_prs,
            )

            # Log, but do not block on, a docker land race.
            if docker_pr is not None:
                warn_on_docker_merge_skew(repo, docker_pr)

            repo.push(self.default_branch(), dry_run)
        # The merge landed: a failure after this point must not report it as failed
        with after_landing(dry_run):
            if merge_commit_sha is None:
                # The commits just pushed to trunk
                merge_commit_sha = repo.rev_parse(name=self.default_branch())

            if comment_id and self.pr_num:
                # Save the record for the s3 upload before any other follow-up
                # step, so that step failing can't lose it. The list of pending and
                # failed checks are at the time of the merge
                save_merge_record(
                    comment_id=comment_id,
                    pr_num=self.pr_num,
                    owner=self.org,
                    project=self.project,
                    author=self.get_author(),
                    pending_checks=pending_checks,
                    failed_checks=failed_checks,
                    ignore_current_checks=ignorable_checks.get(
                        "IGNORE_CURRENT_CHECK", []
                    ),
                    broken_trunk_checks=ignorable_checks.get("BROKEN_TRUNK", []),
                    flaky_checks=ignorable_checks.get("FLAKY", []),
                    unstable_checks=ignorable_checks.get("UNSTABLE", []),
                    ai_not_related_checks=ignorable_checks.get("AI_NOT_RELATED", []),
                    last_commit_sha=self.last_commit_sha(default=""),
                    merge_base_sha=self.get_merge_base(),
                    merge_commit_sha=merge_commit_sha,
                    is_failed=False,
                    skip_mandatory_checks=skip_mandatory_checks,
                    ignore_current=bool(ignore_current_checks),
                )
            else:
                print("Missing comment ID or PR number, couldn't upload to s3")

            if not dry_run:
                self.add_numbered_label(MERGE_COMPLETE_LABEL, dry_run)
                for pr in additional_merged_prs:
                    pr.add_numbered_label(MERGE_COMPLETE_LABEL, dry_run)

            # Usually Github will see that the commit has "resolves <pr_num>" in the
            # commit message and close the PR, but sometimes it doesn't, leading to
            # confusion.  When it doesn't, we close it manually.
            time.sleep(60)  # Give Github some time to close the PR
            manually_close_merged_pr(
                pr=self,
                additional_merged_prs=additional_merged_prs,
                merge_commit_sha=merge_commit_sha,
                comment_id=comment_id,
                dry_run=dry_run,
            )

    def merge_via_github_api(self, dry_run: bool = False) -> str:
        """Squash-and-merge this PR through GitHub's merge API, pinned to the
        commit that was reviewed, and return the resulting merge commit sha."""
        msg = self.gen_commit_message()
        title, _, body = msg.partition("\n\n")
        return gh_merge_pr(
            self.org,
            self.project,
            self.pr_num,
            merge_method="squash",
            commit_title=title,
            commit_message=body,
            sha=self.last_commit_sha(),
            dry_run=dry_run,
        )

    def merge_changes_locally(
        self,
        repo: GitRepo,
        skip_mandatory_checks: bool = False,
        comment_id: int | None = None,
        branch: str | None = None,
        skip_all_rule_checks: bool = False,
        ghstack_prs: list[tuple[GitHubPR, str]] | None = None,
        ignore_current_checks: set[tuple[int, str]] | None = None,
    ) -> list[GitHubPR]:
        """
        Commits the PR, or the open PRs of its ghstack stack up to and including it,
        onto `branch` (the default branch when None) in `repo`, without pushing them.

        First fetches `branch` from the remote, which needs network access, and
        force-resets the local `branch` to `<remote>/<branch>`, discarding any local
        commits on it, so commits an earlier attempt left in `repo` never land.

        :param skip_all_rule_checks: If true, skips the rule checks of a ghstack stack's
            lower PRs. merge_into passes it, having checked them before the greenlight
            check, and so does --check-mergeability, which only tests that the stack
            applies.
        """
        branch_to_merge_into = self.default_branch() if branch is None else branch
        remote_tip = f"refs/remotes/{repo.remote}/{branch_to_merge_into}"
        try:
            repo.fetch(f"+refs/heads/{branch_to_merge_into}", remote_tip)
        except RuntimeError as e:
            raise RuntimeError(
                f"Could not fetch {branch_to_merge_into} from {repo.remote}: {e}"
            ) from e
        repo._run_git("checkout", "-B", branch_to_merge_into, remote_tip)

        # It's okay to skip the commit SHA check for ghstack PRs since
        # authoring requires write access to the repo.
        if self.is_ghstack_pr():
            return self.merge_ghstack_into(
                repo,
                skip_mandatory_checks,
                comment_id=comment_id,
                skip_all_rule_checks=skip_all_rule_checks,
                ghstack_prs=ghstack_prs,
                ignore_current_checks=ignore_current_checks,
            )

        msg = self.gen_commit_message()
        pr_branch_name = f"__pull-request-{self.pr_num}__init__"

        # Determine which commit SHA to merge
        commit_to_merge = None
        if not comment_id:
            raise ValueError("Must provide --comment-id when merging regular PRs")

        # Get the commit SHA that was present when the comment was made
        commit_to_merge = self.get_commit_sha_at_comment(comment_id)
        if not commit_to_merge:
            raise RuntimeError(
                f"Could not find commit that was pushed before comment {comment_id}"
            )

        # Validate that this commit is the latest commit on the PR
        latest_commit = self.last_commit_sha()
        if commit_to_merge != latest_commit:
            raise RuntimeError(
                f"Commit {commit_to_merge} was HEAD when comment {comment_id} was posted "
                f"but now the latest commit on the PR is {latest_commit}. "
                f"Please re-issue the merge command to merge the latest commit."
            )

        print(f"Merging commit {commit_to_merge} locally")

        repo.fetch(commit_to_merge, pr_branch_name)
        repo._run_git("merge", "--squash", pr_branch_name)
        repo._run_git("commit", f'--author="{self.get_author()}"', "-m", msg)

        # Did the PR change since we started the merge?
        pulled_sha = repo.show_ref(pr_branch_name)
        latest_pr_status = GitHubPR(self.org, self.project, self.pr_num)
        if (
            pulled_sha != latest_pr_status.last_commit_sha()
            or pulled_sha != commit_to_merge
        ):
            raise RuntimeError(
                "PR has been updated since CI checks last passed. Please rerun the merge command."
            )
        return []


class MergeRuleFailedError(RuntimeError):
    def __init__(self, message: str, rule: MergeRule | None = None) -> None:
        super().__init__(message)
        self.rule = rule


class MandatoryChecksMissingError(MergeRuleFailedError):
    pass


class PostCommentError(Exception):
    pass


class LandedError(Exception):
    """A step after the merge or revert was pushed failed. The command's outcome
    stands, so its reply carries no failure tag; the cause is `__cause__`."""


@contextmanager
def after_landing(dry_run: bool) -> Iterator[None]:
    """Wrap the steps after a merge or revert was pushed: their failure raises
    LandedError. A dry run pushed nothing, so it re-raises the original."""
    try:
        yield
    except Exception as e:
        if dry_run:
            raise
        raise LandedError(str(e)) from e


@dataclass
class MergeRule:
    name: str
    patterns: list[str]
    approved_by: list[str]
    mandatory_checks_name: list[str] | None
    ignore_flaky_failures: bool = True


def gen_new_issue_link(
    org: str, project: str, labels: list[str], template: str = "bug-report.yml"
) -> str:
    labels_str = ",".join(labels)
    return (
        f"https://github.com/{org}/{project}/issues/new?"
        f"labels={urllib.parse.quote(labels_str)}&"
        f"template={urllib.parse.quote(template)}"
    )


def read_merge_rules(repo: GitRepo | None, org: str, project: str) -> list[MergeRule]:
    """Returns the list of all merge rules for the repo or project.

    NB: this function is used in Meta-internal workflows, see the comment
    at the top of this file for details.
    """
    repo_relative_rules_path = MERGE_RULE_PATH
    if repo is None:
        json_data = gh_fetch_url(
            f"https://api.github.com/repos/{org}/{project}/contents/{repo_relative_rules_path}",
            headers={"Accept": "application/vnd.github.v3+json"},
            reader=json.load,
        )
        content = base64.b64decode(json_data["content"])
        return [MergeRule(**x) for x in yaml.safe_load(content)]
    else:
        rules_path = Path(repo.repo_dir) / repo_relative_rules_path
        if not rules_path.exists():
            print(f"{rules_path} does not exist, returning empty rules")
            return []
        with open(rules_path) as fp:
            rc = yaml.safe_load(fp)
        return [MergeRule(**x) for x in rc]


def rule_approvers(rule: MergeRule) -> set[str]:
    """The logins one rule accepts, with its `org/team-slug` refs expanded to members."""
    approvers: set[str] = set()
    for approver in rule.approved_by:
        if "/" in approver:
            team_org, _, team_name = approver.partition("/")
            if "/" in team_name:
                # gh_get_team_members warns and returns [] for a team that does not
                # exist, and find_matching_merge_rule skips its approver check when a
                # rule resolves to no approvers: a mis-typed ref would match anything.
                raise ValueError(
                    f"approved_by team ref must be 'org/team-slug', got {approver!r}"
                )
            approvers.update(gh_get_team_members(team_org, team_name))
        else:
            approvers.add(approver)
    return approvers


def merge_authorized_logins(
    repo: GitRepo | None, org: str, project: str
) -> frozenset[str]:
    """Every login that authorizes a merge under some rule, lowercased, patterns ignored.

    This is deliberately coarser than `find_matching_merge_rule`, which is case-sensitive
    and only consults the rules whose file patterns cover a PR. It mirrors greenlight's
    `merge_authz.resolve_authorized_logins` (pytorch/test-infra, under
    `greenlight/src/greenlight/`), which is the set greenlight itself tests an approver
    against before deciding a human has already handled a PR. Answering that question
    with a different set would have the guard wait for a review that never comes.

    An unusable rules file yields the empty set rather than an error: the guard would
    otherwise invent a refusal out of a failure the real merge gate hits on the same
    pass, and would blame the wrong thing when it did.
    """
    try:
        rules = read_merge_rules(repo, org, project)
        # frozenset() forces the generator, so rule_approvers' GraphQL calls run here.
        return frozenset(
            normalize_login(login) for rule in rules for login in rule_approvers(rule)
        )
    except Exception as e:
        print(f"Warning: failed to resolve {MERGE_RULE_PATH} for {org}/{project}: {e}")
        traceback.print_exc()
        return frozenset()


def _find_non_matching_files(patterns: list[str], files: list[str]) -> list[str]:
    """Return files that do not match the given patterns.

    Patterns prefixed with '-' are exclusions: a file matches the rule if it
    matches at least one positive pattern AND does not match any negative one.
    """
    positive = [p for p in patterns if not p.startswith("-")]
    negative = [p[1:] for p in patterns if p.startswith("-")]
    patterns_re = patterns_to_regex(positive)
    exclude_re = patterns_to_regex(negative) if negative else None
    return [
        f
        for f in files
        if not patterns_re.match(f) or (exclude_re is not None and exclude_re.match(f))
    ]


def find_matching_merge_rule(
    pr: GitHubPR,
    repo: GitRepo | None = None,
    skip_mandatory_checks: bool = False,
    skip_internal_checks: bool = False,
    ignore_current_checks: set[tuple[int, str]] | None = None,
    approved_by_override: set[str] | None = None,
    classification_wait: ClassificationWaitWindow | None = None,
) -> tuple[
    MergeRule,
    list[tuple[str, str | None, int | None]],
    list[tuple[str, str | None, int | None]],
    dict[str, list[Any]],
]:
    """
    Returns merge rule matching to this pr together with the list of associated pending
    and failing jobs OR raises an exception.

    approved_by_override replaces the PR's real approver set, so a caller can ask what
    would happen if a given approval were absent. None keeps the PR's real approvers.

    classification_wait lets a failed job whose classification is still on the way
    count as pending rather than failed; see get_classifications.

    NB: this function is used in Meta-internal workflows, see the comment at the top of
    this file for details.
    """
    changed_files = pr.get_changed_files()
    approved_by = (
        set(pr.get_approved_by())
        if approved_by_override is None
        else set(approved_by_override)
    )

    issue_link = gen_new_issue_link(
        org=pr.org,
        project=pr.project,
        labels=["module: ci"],
    )
    reject_reason = f"No rule found to match PR. Please [report]{issue_link} this issue to DevX team."

    rules = read_merge_rules(repo, pr.org, pr.project)
    if not rules:
        reject_reason = f"Rejecting the merge as no rules are defined for the repository in {MERGE_RULE_PATH}"
        raise RuntimeError(reject_reason)

    checks = pr.get_checkrun_conclusions()
    checks = get_classifications(
        pr.pr_num,
        pr.project,
        checks,
        ignore_current_checks=ignore_current_checks,
        classification_wait=classification_wait,
    )

    # This keeps the list of all approvers that could stamp the change
    all_rule_approvers = {}

    # PRs can fail multiple merge rules, but it only needs to pass one rule to be approved.
    # If it fails all rules, we need to find the rule that it came closest to passing and report
    # that to the dev.
    #
    # reject_reason_score ranks rules by relevancy. The higher the score, the more relevant the
    # rule & rejection reason, and we only care about the most relevant rule/reason
    #
    # reject_reason_score intrepretation:
    # Score 0 to 10K - how many files rule matched
    # Score 10K - matched all files, but no overlapping approvers
    # Score 20K - matched all files and approvers, but mandatory checks are pending
    # Score 30k - Matched all files and approvers, but mandatory checks failed
    reject_reason_score = 0
    for rule in rules:
        rule_name = rule.name
        non_matching_files = _find_non_matching_files(rule.patterns, changed_files)
        if len(non_matching_files) > 0:
            num_matching_files = len(changed_files) - len(non_matching_files)
            if num_matching_files > reject_reason_score:
                reject_reason_score = num_matching_files
                reject_reason = "\n".join(
                    (
                        f"Not all files match rule `{rule_name}`.",
                        f"{num_matching_files} files matched, but there are still non-matching files:",
                        f"{','.join(non_matching_files[:5])}{', ...' if len(non_matching_files) > 5 else ''}",
                    )
                )
            continue

        # If rule needs approvers but PR has not been reviewed, skip it
        if len(rule.approved_by) > 0 and len(approved_by) == 0:
            if reject_reason_score < 10000:
                reject_reason_score = 10000
                reject_reason = f"PR #{pr.pr_num} has not been reviewed yet"
            continue

        # Does the PR have the required approvals for this rule?
        this_rule_approvers = rule_approvers(rule)
        approvers_intersection = approved_by.intersection(this_rule_approvers)
        # If rule requires approvers but they aren't the ones that reviewed PR
        if len(approvers_intersection) == 0 and len(this_rule_approvers) > 0:
            # Less than or equal is intentionally used here to gather all potential
            # approvers
            if reject_reason_score <= 10000:
                reject_reason_score = 10000

                all_rule_approvers[rule.name] = rule.approved_by
                # Prepare the reject reason
                all_rule_approvers_msg = [
                    f"- {name} ({', '.join(approved_by[:5])}{', ...' if len(approved_by) > 5 else ''})"
                    for name, approved_by in all_rule_approvers.items()
                ]

                reject_reason = "Approvers from one of the following sets are needed:\n"
                reject_reason += "\n".join(all_rule_approvers_msg)

            continue

        # Does the PR pass the checks required by this rule?
        mandatory_checks = (
            rule.mandatory_checks_name if rule.mandatory_checks_name is not None else []
        )
        required_checks = list(
            filter(
                lambda x: ("EasyCLA" in x)
                or ("Facebook CLA Check" in x)
                or not skip_mandatory_checks,
                mandatory_checks,
            )
        )
        pending_checks, failed_checks, _ = categorize_checks(
            checks,
            required_checks,
            ok_failed_checks_threshold=IGNORABLE_FAILED_CHECKS_THESHOLD
            if rule.ignore_flaky_failures
            else 0,
        )

        # categorize_checks assumes all tests are required if required_checks is empty.
        # this is a workaround as we want to keep that behavior for categorize_checks
        # generally.
        if not required_checks:
            pending_checks = []
            failed_checks = []

        hud_link = f"https://hud.pytorch.org/{pr.org}/{pr.project}/commit/{pr.last_commit_sha()}"
        if len(failed_checks) > 0:
            if reject_reason_score < 30000:
                reject_reason_score = 30000
                note = waited_note(failed_checks, classification_wait)
                reject_reason = "\n".join(
                    (
                        f"{len(failed_checks)} mandatory check(s) failed.  The first few are:",
                        *checks_to_markdown_bullets(failed_checks),
                        "",
                        *([note, ""] if note else []),
                        f"Dig deeper by [viewing the failures on hud]({hud_link})",
                    )
                )
            continue
        elif len(pending_checks) > 0:
            if reject_reason_score < 20000:
                reject_reason_score = 20000
                reject_reason = "\n".join(
                    (
                        f"{len(pending_checks)} mandatory check(s) are pending/not yet run.  The first few are:",
                        *checks_to_markdown_bullets(
                            with_waiting_reasons(pending_checks, checks)
                        ),
                        "",
                        f"Dig deeper by [viewing the pending checks on hud]({hud_link})",
                    )
                )
            continue

        if not skip_internal_checks and pr.has_internal_changes():
            raise RuntimeError(
                "This PR has internal changes and must be landed via Phabricator! Please try reimporting/rexporting the PR!"
            )

        # Categorize all checks when skip_mandatory_checks (force merge) is set. Do it here
        # where the list of checks is readily available. These records will be saved into
        # s3 merge records
        (
            pending_mandatory_checks,
            failed_mandatory_checks,
            ignorable_checks,
        ) = categorize_checks(
            checks,
            [],
            ok_failed_checks_threshold=IGNORABLE_FAILED_CHECKS_THESHOLD,
        )
        return (
            rule,
            pending_mandatory_checks,
            failed_mandatory_checks,
            ignorable_checks,
        )

    if reject_reason_score == 20000:
        raise MandatoryChecksMissingError(reject_reason, rule)
    raise MergeRuleFailedError(reject_reason, rule)


def check_stacked_pr_merge_rule(
    pr: GitHubPR,
    repo: GitRepo,
    *,
    skip_mandatory_checks: bool,
    skip_internal_checks: bool,
    ignore_current_checks: set[tuple[int, str]] | None,
    classification_wait: ClassificationWaitWindow | None = None,
) -> None:
    """find_matching_merge_rule for `pr`, which lands below the PR being merged, with
    any refusal naming `pr`. Unless `skip_mandatory_checks`, `pr` is then held to the
    checks merge() holds the merged PR to, not only the mandatory ones of its rule: a
    startup failure, or a failure Dr.CI does not excuse, refuses and a pending check
    waits."""
    try:
        check_approval_freshness(pr)
        _, pending, failing, _ = find_matching_merge_rule(
            pr,
            repo,
            skip_mandatory_checks=skip_mandatory_checks,
            skip_internal_checks=skip_internal_checks,
            ignore_current_checks=ignore_current_checks,
            classification_wait=classification_wait,
        )
    except MergeRuleFailedError as ex:
        raise type(ex)(
            f"Merge rule check failed for stacked PR #{pr.pr_num}:\n\n{ex}",
            ex.rule,
        ) from ex
    if skip_mandatory_checks:
        return
    startup_failures = filter_checks_with_lambda(
        pr.get_checkrun_conclusions(), lambda status: status == "STARTUP_FAILURE"
    )
    if startup_failures:
        raise RuntimeError(
            f"{len(startup_failures)} STARTUP failures reported on stacked PR #{pr.pr_num}, please check workflows syntax! "
            + ", ".join(f"[{x.name}]({x.url})" for x in startup_failures[:5])
        )
    if failing:
        raise RuntimeError(
            f"{len(failing)} jobs have failed on stacked PR #{pr.pr_num}, first few of them are: "
            + ", ".join(f"[{x[0]}]({x[1]})" for x in failing[:5])
        )
    if pending:
        raise MandatoryChecksMissingError(
            f"Still waiting for {len(pending)} jobs to finish on stacked PR #{pr.pr_num}, "
            + f"first few of them are: {', '.join(x[0] for x in pending[:5])}"
        )


# One merge command runs as one process, and its retry loop re-asks this question every
# five minutes with the same answer. The repeated call is not free: find_matching_merge_rule
# posts to Dr.CI, which rewrites the PR's Dr.CI comment as a side effect.
_AUTHORIZED_WITHOUT_GREENLIGHT: dict[tuple[Any, ...], bool] = {}


def is_authorized_without_greenlight(
    pr: GitHubPR,
    repo: GitRepo | None,
    *,
    skip_mandatory_checks: bool = False,
    skip_internal_checks: bool = False,
    ignore_current_checks: set[tuple[int, str]] | None = None,
) -> bool:
    """Whether some merge rule still matches once greenlight's approval is dropped.

    Asking "is greenlight the only approver" instead would be unsound: pytorch/pytorch
    is public, so any stranger can approve a PR, and that would switch the land-time
    greenlight check off without contributing anything to the merge's authorization.

    The caller passes the same gate arguments `merge_into` gives the real
    `find_matching_merge_rule`. Relaxing any of them here would let a rule that the real
    gate rejects answer this question, and the real gate would then fall through to the
    Greenlight rule -- leaving greenlight the sole authority with the guard switched off.
    The one argument not passed is `classification_wait`: without it a job still waiting
    on its classification counts as failed here, which can only make this check stricter.
    `merge_into` asks only after every PR it lands has passed its own rule check.

    An answer is cached per approver set and head commit. Both are re-read from GitHub on
    every retry, so an approval added mid-merge still takes effect; what the cache drops
    is the identical re-run, and with it a redundant Dr.CI comment rewrite.
    """
    approvers = pr.get_approved_by()
    key = (
        pr.org,
        pr.project,
        pr.pr_num,
        pr.last_commit_sha(default=""),
        frozenset(approvers),
        skip_mandatory_checks,
        skip_internal_checks,
        frozenset(ignore_current_checks or ()),
    )
    if key in _AUTHORIZED_WITHOUT_GREENLIGHT:
        return _AUTHORIZED_WITHOUT_GREENLIGHT[key]
    remaining = {login for login in approvers if not is_greenlight(login)}
    try:
        find_matching_merge_rule(
            pr,
            repo,
            skip_mandatory_checks=skip_mandatory_checks,
            skip_internal_checks=skip_internal_checks,
            ignore_current_checks=ignore_current_checks,
            approved_by_override=remaining,
        )
        authorized = True
    except MergeRuleFailedError as e:
        print(
            f"PR #{pr.pr_num} has no merge rule without greenlight's approval, so the "
            f"greenlight land-time check applies: {e}"
        )
        authorized = False
    except RuntimeError as e:
        # An unusable rule set or an internal-changes PR: the real gate would refuse the
        # merge outright, so this hypothetical proves nothing about greenlight's role.
        print(
            f"PR #{pr.pr_num} could not be evaluated without greenlight's approval, so "
            f"the greenlight land-time check applies: {e}"
        )
        traceback.print_exc()
        authorized = False
    _AUTHORIZED_WITHOUT_GREENLIGHT[key] = authorized
    return authorized


def check_greenlight_reviewed_head_sha(
    pr: GitHubPR,
    repo: GitRepo | None,
    prs_to_merge: list[GitHubPR],
    *,
    wait_window: GreenlightWaitWindow | None,
    dry_run: bool = False,
    skip_mandatory_checks: bool = False,
    skip_internal_checks: bool = False,
    ignore_current_checks: set[tuple[int, str]] | None = None,
) -> None:
    """Block a merge that only greenlight authorizes and that greenlight has not
    approved at the head commit being landed.

    Raises MandatoryChecksMissingError to wait, because merge()'s retry loop catches
    exactly that type and re-enters merge_into five minutes later. wait_window is what
    bounds that waiting across those re-entries; None means the caller cannot retry.

    The gate arguments are the ones `merge_into` gave the real `find_matching_merge_rule`,
    so that asking whether greenlight's approval is load-bearing asks it of the same gate.
    `classification_wait` is the exception, left out on purpose: see
    is_authorized_without_greenlight.

    The ghstack path lands a cherry-pick of each PR's head rather than the head itself,
    but get_ghstack_prs has already proven the two carry identical content, and the head
    is what greenlight records, so the head is what gets compared.

    A PR of a GitHub-native stack lands the changes between the tip of its base branch
    and its head. Only the head is compared, so a change to that base branch after
    greenlight's review is not caught here.
    """
    # One rules file governs the whole stack, so every PR asks the same question of it.
    authorized_logins = partial(merge_authorized_logins, repo, pr.org, pr.project)
    result = evaluate_greenlight_guard(
        f"{pr.org}/{pr.project}",
        [
            PRUnderMerge(
                pr_num=stacked.pr_num,
                head_sha=stacked.last_commit_sha(default=""),
                approved_by=stacked.get_approved_by(),
                changes_requested_by=stacked.get_changes_requested_by(),
                labels=stacked.get_labels(),
                get_updated_at=stacked.get_updated_at,
                get_bot_reviewers=stacked.get_bot_reviewers,
                get_merge_authorized_logins=authorized_logins,
                is_authorized_without_greenlight=partial(
                    is_authorized_without_greenlight,
                    stacked,
                    repo,
                    skip_mandatory_checks=skip_mandatory_checks,
                    skip_internal_checks=skip_internal_checks,
                    ignore_current_checks=ignore_current_checks,
                ),
            )
            for stacked in prs_to_merge
        ],
        wait_window=wait_window,
    )
    if result.comment:
        try:
            post_pr_comment(
                pr.org,
                pr.project,
                pr.pr_num,
                result.comment,
                status=None,
                dry_run=dry_run,
            )
        except Exception as e:
            # The comment is a courtesy; failing to post it must not end a merge that
            # the guard itself is willing to keep waiting on.
            print(
                f"Warning: failed to comment the greenlight wait on PR #{pr.pr_num}: {e}"
            )
            traceback.print_exc()
    if result.verdict is GuardVerdict.WAIT:
        raise MandatoryChecksMissingError(result.message)
    if result.verdict is GuardVerdict.DENY:
        raise MergeRuleFailedError(result.message)


def get_topmost_docker_pr(prs: list[GitHubPR]) -> GitHubPR | None:
    """Find the highest docker-affecting PR in a bottom-to-top stack."""
    return next((pr for pr in reversed(prs) if pr.is_docker_affecting()), None)


def _author_has_write_permissions(
    org: str, project: str, author: dict[str, Any] | None
) -> bool:
    login = (author or {}).get("login")
    if not login:
        return False
    # An App can share a user's login, so it never takes that user's permission.
    if author is not None and author.get("__typename") == "Bot":
        return normalize_login(login) in TRUSTED_WRITE_BOT_LOGINS
    quoted = urllib.parse.quote(login, safe="")
    try:
        info = gh_fetch_json_dict(
            f"{GITHUB_API_URL}/repos/{org}/{project}/collaborators/{quoted}/permission"
        )
    except HTTPError as err:
        if err.code == 404:
            return False
        raise
    return info.get("permission") in ("admin", "write")


def check_approval_freshness(pr: GitHubPR) -> None:
    """Drop the approvals pytorch/test-infra's stripApprovalBot would have dismissed.

    When the author of a PR lacks write access, that bot dismisses every approval once
    the PR is reopened or gets new commits. It runs on a webhook, so a merge command
    sent right after a push can race it, and a failed run leaves the approvals in place.
    Here such an approval counts only if it reviewed the current head and came after
    the PR was last reopened. GitHub moves an approval to the new head on a rebase
    that keeps the diff, so `merge -r` keeps it.
    """
    if pr._approval_freshness_checked:
        return
    approvers = pr.get_approved_by()
    if approvers:
        rc = gh_graphql(
            GH_GET_PR_APPROVAL_FRESHNESS_QUERY,
            owner=pr.org,
            name=pr.project,
            number=pr.pr_num,
        )
        info = ((rc.get("data") or {}).get("repository") or {}).get("pullRequest")
        if info is None:
            raise RuntimeError(f"Could not read the reviews of PR #{pr.pr_num}")
        if not _author_has_write_permissions(pr.org, pr.project, info.get("author")):
            head_sha = pr.last_commit_sha()
            if info.get("headRefOid") != head_sha:
                raise RuntimeError(
                    "New commits were pushed while merging. Please rerun the merge command."
                )
            # GitHub's DateTime is UTC ISO 8601 ("2026-01-02T03:04:05Z"): it orders as text.
            reopened = [n["createdAt"] for n in info["timelineItems"]["nodes"] if n]
            latest = {
                review["author"]["login"]: review
                for review in info["reviews"]["nodes"]
                if review and review.get("author")
            }
            for login in approvers:
                review = latest.get(login) or {}
                submitted = review.get("submittedAt")
                if (
                    review.get("state") != "APPROVED"
                    or (review.get("commit") or {}).get("oid") != head_sha
                    or not submitted
                    or (reopened and submitted <= reopened[-1])
                ):
                    pr._stale_approvers.add(login)
    pr._approval_freshness_checked = True
    if not pr._stale_approvers:
        return
    stale = ", ".join(sorted(pr._stale_approvers))
    if not pr.get_approved_by():
        raise MergeRuleFailedError(
            f"PR #{pr.pr_num} has no current approval: its author does not have write "
            f"access, and the approval of {stale} predates new commits or a reopen of "
            "the PR. Please ask for a review of the latest changes."
        )
    print(
        f"PR #{pr.pr_num}: ignoring approvals by {stale}: new commits or a reopen came after"
    )


def check_docker_builds_ready(pr: GitHubPR) -> None:
    """Block merge of a docker-affecting PR unless its docker images have been
    pre-built.

    PRs that change .ci/docker must run the docker-builds (ciflow/docker)
    workflow so the images are built and pushed to ECR before landing.  If they
    aren't, every trunk job that needs one of those images fails because it
    can't find the image (see the #190927 / #186302 land race).  This gate is
    enforced even for force merges, since -f is exactly what bypassed it before.
    """
    if not pr.is_docker_affecting():
        return

    docker_checks = get_docker_build_checks(pr.get_checkrun_conclusions())

    if not docker_checks:
        raise MergeRuleFailedError(
            f"This PR changes files under {DOCKER_CI_PATH}/, but the "
            f"`{DOCKER_BUILDS_WORKFLOW_NAME}` workflow has not run on it. The CI "
            "docker images must be pre-built and pushed to ECR before this lands, "
            "otherwise trunk jobs will not be able to find the image they need. "
            "Please add the `ciflow/docker` label to this PR, wait for the docker "
            "builds to finish, and then re-issue the merge command."
        )

    pending = sorted(name for name, c in docker_checks.items() if c.status is None)
    failed = sorted(
        name
        for name, c in docker_checks.items()
        if c.status is not None and not is_passing_status(c.status)
    )

    if pending:
        # Raise MandatoryChecksMissingError so that a normal (non-force) merge
        # keeps retrying until the docker builds finish, mirroring how other
        # mandatory checks are waited on.
        raise MandatoryChecksMissingError(
            f"This PR changes files under {DOCKER_CI_PATH}/, so the "
            f"`{DOCKER_BUILDS_WORKFLOW_NAME}` builds must finish before merging. "
            f"Still waiting for {len(pending)} docker build job(s), the first few "
            f"are: {', '.join(pending[:5])}"
        )

    if failed:
        raise MergeRuleFailedError(
            f"This PR changes files under {DOCKER_CI_PATH}/, so the "
            f"`{DOCKER_BUILDS_WORKFLOW_NAME}` builds must all pass before merging, "
            f"but {len(failed)} of them failed, the first few are: "
            f"{', '.join(failed[:5])}. The docker images could not be built, so "
            "trunk jobs would be unable to find them. Please fix the docker build "
            "and re-run `ciflow/docker` before merging."
        )


def warn_on_docker_merge_skew(repo: GitRepo, pr: GitHubPR) -> None:
    """Log when a docker-affecting PR raced with another docker change.

    The CI docker images are tagged by the git tree hash of .ci/docker, so a
    docker change landing on the base after this PR's images were built leaves
    the merge commit asking for an untested tree. This used to refuse the merge
    (#191508); it now only warns, since docker-builds.yml publishes the merged
    tree's images on push and jobs wait for them.

    Must be called after the merge commit has been created locally.
    """
    if not pr.is_docker_affecting():
        return

    # HEAD is the freshly created (squash/cherry-picked) merge commit.
    # A wholesale deletion of the directory intentionally fails this lookup.
    merge_commit_tree = repo.rev_parse(f"HEAD:{DOCKER_CI_PATH}")

    # Compare against the tree that CI actually built and tested on the PR head.
    pr_head_sha = pr.last_commit_sha()
    # The PR head commit may not be present locally (for example, for a fork
    # PR), so make sure we have the object before reading its tree.
    repo.fetch(pr_head_sha)
    pr_head_tree = repo.rev_parse(f"{pr_head_sha}:{DOCKER_CI_PATH}")

    if merge_commit_tree != pr_head_tree:
        print(
            f"WARNING: docker land race on PR #{pr.pr_num}: the {DOCKER_CI_PATH} "
            f"tree of the merge commit ({merge_commit_tree}) does not match the "
            f"tree that ciflow/docker built and tested on the PR head "
            f"({pr_head_tree}). Another docker-affecting change landed on the base "
            "branch after these images were built, so the first trunk jobs after "
            "this merge may wait for docker-builds to publish the merged tree's "
            "images, or rebuild them locally. Merging anyway."
        )


def checks_to_str(checks: list[tuple[str, str | None]]) -> str:
    return ", ".join(f"[{c[0]}]({c[1]})" if c[1] is not None else c[0] for c in checks)


def with_waiting_reasons(
    pending: list[tuple[str, str | None, int | None]], checks: JobNameToStateDict
) -> list[tuple[str, str | None, int | None]]:
    """`pending` for a message: a failed job waiting on its classification says so."""

    def label(name: str) -> str:
        check = checks.get(name)
        reason = (
            AWAITING_CLASSIFICATIONS.get(check.classification or "") if check else None
        )
        return f"{name} ({reason})" if reason else name

    return [(label(name), url, job_id) for name, url, job_id in pending]


def waited_note(
    failed: list[tuple[str, str | None, int | None]],
    classification_wait: ClassificationWaitWindow | None,
) -> str:
    """A sentence for a failure message when the merge waited on some of `failed`."""
    if classification_wait is None:
        return ""
    waited = sum(
        1 for _, _, job_id in failed if job_id in classification_wait.waited_on
    )
    if not waited:
        return ""
    return (
        "Blocking jobs that the merge waited on for a Dr.CI or AI CI Advisor "
        f"classification: {waited}."
    )


def checks_to_markdown_bullets(
    checks: list[tuple[str, str | None, int | None]],
) -> list[str]:
    return [
        f"- [{c[0]}]({c[1]})" if c[1] is not None else f"- {c[0]}" for c in checks[:5]
    ]


def post_starting_merge_comment(
    pr: GitHubPR,
    stacked_prs: list[GitHubPR],
    explainer: TryMergeExplainer,
    comment_id: int | None,
    dry_run: bool,
    ignore_current_checks_info: list[tuple[str, str | None, int | None]] | None = None,
) -> None:
    """Post the initial merge starting message on the PR. Also post a short
    message on the other PRs that merging it lands, `stacked_prs`."""
    post_pr_comment(
        pr.org,
        pr.project,
        pr.pr_num,
        explainer.get_merge_message(ignore_current_checks_info),
        status=MERGE_SUCCESS,
        comment_id=comment_id,
        dry_run=dry_run,
    )
    for additional_pr in stacked_prs:
        if additional_pr.pr_num != pr.pr_num:
            # Not a reply to a command on this PR: its merge outcome is reported
            # on the PR that was asked to merge
            post_pr_comment(
                additional_pr.org,
                additional_pr.project,
                additional_pr.pr_num,
                f"Starting merge as part of PR stack under #{pr.pr_num}",
                status=None,
                dry_run=dry_run,
            )


def manually_close_merged_pr(
    pr: GitHubPR,
    additional_merged_prs: list[GitHubPR],
    merge_commit_sha: str,
    comment_id: int | None,
    dry_run: bool,
) -> None:
    def _still_open(pr: GitHubPR) -> GitHubPR | None:
        pr = GitHubPR(pr.org, pr.project, pr.pr_num)  # Refresh the PR
        return None if pr.is_closed() else pr

    if (open_pr := _still_open(pr)) is not None:
        # The merge landed; this reply is its only report of that
        post_pr_comment(
            open_pr.org,
            open_pr.project,
            open_pr.pr_num,
            f"This PR (#{pr.pr_num}) was merged in {merge_commit_sha} but it is still open, likely due to a Github bug, "
            "so mergebot is closing it manually.  If you think this is a mistake, please feel free to reopen and contact Dev Infra.",
            status=MERGE_SUCCESS,
            comment_id=comment_id,
            dry_run=dry_run,
        )
        gh_close_pr(open_pr.org, open_pr.project, open_pr.pr_num, dry_run)
    for additional_pr in additional_merged_prs:
        # A native stack's list includes the PR asked to merge, handled above
        if additional_pr.pr_num == pr.pr_num:
            continue
        if (open_pr := _still_open(additional_pr)) is not None:
            # Not a reply to a command on this PR: its merge outcome is reported
            # on the PR that was asked to merge
            post_pr_comment(
                open_pr.org,
                open_pr.project,
                open_pr.pr_num,
                f"This PR (#{additional_pr.pr_num}) was merged as part of PR #{pr.pr_num} in the stack under {merge_commit_sha} "
                "but it is still open, likely due to a Github bug, so mergebot is closing it manually. "
                "If you think this is a mistake, please feel free to reopen and contact Dev Infra.",
                status=None,
                dry_run=dry_run,
            )
            gh_close_pr(open_pr.org, open_pr.project, open_pr.pr_num, dry_run)

    print(f"PR {pr.pr_num} and all additional PRs in the stack have been closed.")


@retries_decorator()
def save_merge_record(
    comment_id: int,
    pr_num: int,
    owner: str,
    project: str,
    author: str,
    pending_checks: list[tuple[str, str | None, int | None]],
    failed_checks: list[tuple[str, str | None, int | None]],
    ignore_current_checks: list[tuple[str, str | None, int | None]],
    broken_trunk_checks: list[tuple[str, str | None, int | None]],
    flaky_checks: list[tuple[str, str | None, int | None]],
    unstable_checks: list[tuple[str, str | None, int | None]],
    ai_not_related_checks: list[tuple[str, str | None, int | None]],
    last_commit_sha: str,
    merge_base_sha: str,
    merge_commit_sha: str = "",
    is_failed: bool = False,
    skip_mandatory_checks: bool = False,
    ignore_current: bool = False,
    error: str = "",
) -> None:
    """
    This saves the merge records as a json, which can later be uploaded to s3
    """

    # Prepare the record to be written into s3
    data = [
        {
            "comment_id": comment_id,
            "pr_num": pr_num,
            "owner": owner,
            "project": project,
            "author": author,
            "pending_checks": pending_checks,
            "failed_checks": failed_checks,
            "ignore_current_checks": ignore_current_checks,
            "broken_trunk_checks": broken_trunk_checks,
            "flaky_checks": flaky_checks,
            "unstable_checks": unstable_checks,
            # The gates this merge skipped on an AI CI Advisor verdict. Recorded
            # so a suppression can be reviewed after the fact -- without it, the
            # one classification a human did not make is the only one that
            # leaves no trace in the merge record.
            "ai_not_related_checks": ai_not_related_checks,
            "last_commit_sha": last_commit_sha,
            "merge_base_sha": merge_base_sha,
            "merge_commit_sha": merge_commit_sha,
            "is_failed": is_failed,
            "skip_mandatory_checks": skip_mandatory_checks,
            "ignore_current": ignore_current,
            "error": error,
            # This is a unique identifier for the record for deduping purposes
            # in Rockset.  Any unique string would work.  This will not be used
            # after we migrate off Rockset
            "_id": f"{project}-{pr_num}-{comment_id}-{os.environ.get('GITHUB_RUN_ID')}",
        }
    ]
    repo_root = Path(__file__).resolve().parent.parent.parent

    with open(repo_root / "merge_record.json", "w") as f:
        json.dump(data, f)


def get_drci_classifications(pr_num: int, project: str = "pytorch") -> Any:
    """
    Query HUD API to find similar failures to decide if they are flaky.

    Returns None when every attempt has failed, or after a single attempt that
    timed out, stalled on its error body or got HTTP 504. get_classifications
    reads None as "Dr.CI unavailable" and answers from the Dr.CI check run
    summary -- a fallback that drops AI_NOT_RELATED, so a failed call here
    un-clears every failure the AI CI Advisor cleared.
    """
    # NB: This doesn't work internally atm because this requires making an
    # external API call to HUD
    delays = (0, *DRCI_RETRY_DELAYS_SECONDS)
    retry: DrciRetry = "now"
    for attempt, delay in enumerate(delays):
        if retry == "stop":
            break
        if retry == "pause":
            time.sleep(delay)
        try:
            failures = gh_fetch_url(
                f"https://hud.pytorch.org/api/drci/drci?prNumber={pr_num}",
                data=f"repo={project}",
                headers={
                    "Authorization": os.getenv("DRCI_BOT_KEY", ""),
                    "Accept": "application/vnd.github.v3+json",
                    "x-hud-internal-bot": os.getenv("HUD_API_TOKEN", ""),
                },
                method="POST",
                reader=json.load,
                timeout=DRCI_TIMEOUT_SECONDS,
            )
            return failures.get(str(pr_num), {}) if failures else {}
        except HTTPError as err:
            # gh_fetch_url has already printed the status. Dr.CI answers 400 for
            # any exception it hits while recomputing and names it only in the
            # body.
            try:
                body, retry = _http_error_body(err), _drci_retry_kind(err)
            except TimeoutError as e:  # the body stalled after the headers
                body, retry = f"<body timed out: {e}>", "stop"
            print(
                f"Attempt {attempt + 1} of {len(delays)} to call Dr.CI failed, "
                f"response body: {body}"
            )
        except Exception as e:
            print(
                f"Attempt {attempt + 1} of {len(delays)} to call Dr.CI failed "
                f'with "{e}"'
            )
            retry = _drci_retry_kind(e)
    return None


def _drci_retry_kind(err: Exception) -> DrciRetry:
    """How to follow a failed Dr.CI call, guessed from the exception type:
    "pause" when waiting may clear it, "now" to retry at once, "stop" when
    another attempt would only wait out the endpoint's time limit again."""
    if isinstance(err, HTTPError):
        if err.code == 504:  # HUD ran out its maxDuration
            return "stop"
        return "pause" if err.code in (400, 408, 429) or err.code >= 500 else "now"
    if isinstance(err, TimeoutError):  # silent for DRCI_TIMEOUT_SECONDS
        return "stop"
    if isinstance(err, URLError):
        reason = err.reason
        if isinstance(reason, TimeoutError):
            # No errno: DRCI_TIMEOUT_SECONDS ran out while sending. An errno
            # (ETIMEDOUT): the kernel gave up while connecting or sending, which
            # a later attempt may get past; Dr.CI's recompute is safe to repeat.
            return "stop" if reason.errno is None else "pause"
        # urlopen wraps errors raised while connecting and sending. Refused
        # connections, no route (as on internal runners) and unknown hosts do
        # not clear by waiting; a temporary DNS failure or a connection broken
        # mid-send may.
        if isinstance(reason, socket.gaierror):
            return "pause" if reason.errno == socket.EAI_AGAIN else "now"
        broken = (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)
        return "pause" if isinstance(reason, broken) else "now"
    # Raised while waiting for or reading the response, e.g. RemoteDisconnected,
    # IncompleteRead, or JSONDecodeError on a cut-off body. Anything else is
    # most likely a bug, which waiting will not fix.
    transient = (
        http.client.HTTPException,
        OSError,
        json.JSONDecodeError,
        UnicodeDecodeError,
    )
    return "pause" if isinstance(err, transient) else "now"


def _http_error_body(err: HTTPError, limit: int = 500) -> str:
    try:
        return err.read(limit).decode("utf-8", errors="replace")
    except TimeoutError:
        raise
    except Exception as e:
        return f"<unreadable body: {e}>"


REMOVE_JOB_NAME_SUFFIX_REGEX = re.compile(r", [0-9]+, [0-9]+, .+\)$")


def remove_job_name_suffix(name: str, replacement: str = ")") -> str:
    return re.sub(REMOVE_JOB_NAME_SUFFIX_REGEX, replacement, name)


def is_broken_trunk(
    check: JobCheckState,
    drci_classifications: Any,
) -> bool:
    if not check or not drci_classifications:
        return False

    name = check.name
    job_id = check.job_id

    # Consult the list of broken trunk failures from Dr.CI
    return any(
        (name == broken_trunk["name"]) or (job_id and job_id == broken_trunk["id"])
        for broken_trunk in drci_classifications.get("BROKEN_TRUNK", [])
    )


def is_unstable(
    check: JobCheckState,
    drci_classifications: Any,
) -> bool:
    if not check or not drci_classifications:
        return False

    name = check.name
    job_id = check.job_id

    # The job name has the unstable keyword. This is the original way to mark a job
    # as unstable on HUD, Dr.CI, and trymerge
    if "unstable" in name:
        return True

    # Consult the list of unstable failures from Dr.CI
    return any(
        (name == unstable["name"] or (job_id and job_id == unstable["id"]))
        for unstable in drci_classifications.get("UNSTABLE", [])
    )


def is_flaky(
    check: JobCheckState,
    drci_classifications: Any,
) -> bool:
    if not check or not drci_classifications:
        return False

    name = check.name
    job_id = check.job_id

    # Consult the list of flaky failures from Dr.CI
    return any(
        (name == flaky["name"] or (job_id and job_id == flaky["id"]))
        for flaky in drci_classifications.get("FLAKY", [])
    )


def is_invalid_cancel(
    name: str,
    conclusion: str | None,
    drci_classifications: Any,
) -> bool:
    """
    After https://github.com/pytorch/test-infra/pull/4579, invalid cancelled
    signals have been removed from HUD and Dr.CI. The same needs to be done
    here for consistency
    """
    if (
        not name
        or not drci_classifications
        or not conclusion
        or conclusion.upper() != "CANCELLED"
    ):
        return False

    # If a job is cancelled and not listed as a failure or unclassified failure
    # by Dr.CI, it's an invalid signal and can be ignored. UNKNOWN covers jobs
    # whose workflow did not run on the merge base, so Dr.CI has no signal to
    # tell whether the failure is pre-existing -- those should still block merge.
    return all(
        name != failure["name"]
        for failure in drci_classifications.get("FAILED", [])
        + drci_classifications.get("UNKNOWN", [])
    )


def is_crcr_l3(check: JobCheckState, drci_classifications: Any) -> bool:
    """Return True if this check is a non-blocking CRCR L3 failure.

    Dr.CI is the classification authority. A check is L3 non-blocking when
    Dr.CI returns it under the ``CRCR_L3`` category. CRCR (cross-repo CI
    relay) L3 check runs are named ``crcr/<owner>/<repo>/<workflow>`` and will be
    classified as CRCR_L3 by Dr.CI when their downstream_repo_level is L3.
    """
    if not check or not drci_classifications:
        return False

    name = check.name
    job_id = check.job_id

    return any(
        name == crcr["name"] or (job_id and job_id == crcr["id"])
        for crcr in drci_classifications.get("CRCR_L3", [])
    )


def is_ai_not_related(check: JobCheckState, drci_classifications: Any) -> bool:
    """Return True if the AI CI Advisor cleared this failure.

    Dr.CI is the classification authority: it applies the verdict, confidence,
    run-freshness and job-outcome predicates, and returns whatever survives them
    under ``AI_NOT_RELATED``. It emits the category only when its own feature
    flag is on, so an absent category is the off state and everything keeps
    blocking.

    "Cleared" is broader than the category name suggests: Dr.CI puts a failure
    here when the advisor judged it not evidence against the PR, which covers a
    pre-existing unrelated failure, a CI infrastructure fault, and an unusable
    signal alike. The set lives in test-infra's ``SUPPRESSIBLE_VERDICTS``, and
    this side deliberately does not re-derive it -- one authority, not two.

    Unlike the sibling matchers this one requires the job id and never falls
    back to the name. Two checks can share a name, and the cost of a wrong match
    here is skipping a merge gate rather than mislabeling a comment line. Checks
    with no job id are external statuses (Lint, EasyCLA, ...) that the advisor
    never analyzes, so requiring the id costs no coverage.
    """
    if not check or not drci_classifications or not check.job_id:
        return False

    return any(
        check.job_id == suppressed["id"]
        for suppressed in drci_classifications.get("AI_NOT_RELATED", [])
    )


def is_ai_pending(check: JobCheckState, drci_classifications: Any) -> bool:
    """Return True if Dr.CI says the AI CI Advisor still owes this failure a verdict.

    Dr.CI lists such a job under ``AI_PENDING`` and keeps it in its blocking category
    too: the list only says an answer that may clear the job is coming. Matched on the
    job id only, for the reason given in is_ai_not_related.
    """
    if not check or not drci_classifications or not check.job_id:
        return False

    # A new category whose shape production has not confirmed yet: skip a malformed
    # entry rather than fail the merge on it, as is_unlisted_by_drci does.
    pending = drci_classifications.get("AI_PENDING")
    if not isinstance(pending, list):
        return False
    return any(
        isinstance(job, dict) and check.job_id == job.get("id") for job in pending
    )


def is_unlisted_by_drci(check: JobCheckState, drci_classifications: Any) -> bool:
    """Return True if this GitHub Actions job is in none of Dr.CI's categories.

    Dr.CI files every failed job it knows about under some category, but it reads jobs
    from a database that lags GitHub, so a job that failed moments ago may not be in
    its answer yet -- nor dispatched to the AI CI Advisor, which Dr.CI does while
    answering. Only meaningful for a live answer: the check-run summary is a snapshot.
    awaiting_classification checks first that the check is a GitHub Actions job's.
    """
    if not check or not drci_classifications or not check.job_id:
        return False

    # Unlike its siblings, which read known categories, this walks every key, so it
    # skips anything that is not a job list rather than fail the merge on it.
    return all(
        check.job_id != job.get("id")
        for jobs in drci_classifications.values()
        if isinstance(jobs, list)
        for job in jobs
        if isinstance(job, dict)
    )


@dataclass
class ClassificationWaitWindow:
    """How long one merge command has waited on each failed job's classification.

    Owned by merge() and carried across its retries, like GreenlightWaitWindow. Each
    job gets its own budget, opened the first time this merge saw it waiting, so a
    rerun -- a new job id -- opens a new one. Without a window, get_classifications
    never waits, which keeps every other caller as it was.
    """

    opened_at: dict[int, float] = field(default_factory=dict)
    # The AWAITING_CLASSIFICATIONS key each job last waited under.
    reasons: dict[int, str] = field(default_factory=dict)
    # Jobs the latest classification of their PR left waiting.
    waiting: set[int] = field(default_factory=set)
    # Jobs that were waiting when merge() went to sleep for a retry.
    waited_on: set[int] = field(default_factory=set)

    def within_budget(self, job_id: int, now: float) -> bool:
        """Record that the job is waiting. True while its budget lasts."""
        opened = self.opened_at.setdefault(job_id, now)
        return now - opened < CLASSIFICATION_WAIT_SECONDS

    def note_retry(self) -> None:
        """Called by merge() before it sleeps: every job waiting now was waited on."""
        self.waited_on.update(self.waiting)


def awaiting_classification(
    check: JobCheckState,
    live_classifications: Any,
    classification_wait: ClassificationWaitWindow,
) -> str | None:
    """The AWAITING_CLASSIFICATIONS key for a failed job whose classification is still
    on the way, or None.

    Only a plain FAILURE of a GitHub Actions job qualifies (see RE_GHA_JOB_URL): it is
    the only conclusion the AI CI Advisor can clear, and the case where Dr.CI's lag has
    been seen to fail a merge. A job Dr.CI has already put in a blocking category with
    no verdict coming is not waited on. Without a live answer, a job whose wait is
    already open keeps the reason it last waited under.
    """
    if check.status != "FAILURE" or not RE_GHA_JOB_URL.search(check.url or ""):
        return None
    if not live_classifications:
        return classification_wait.reasons.get(check.job_id)
    if is_unlisted_by_drci(check, live_classifications):
        return "DRCI_PENDING"
    if is_ai_pending(check, live_classifications):
        return "AI_PENDING"
    return None


def get_classifications(
    pr_num: int,
    project: str,
    checks: dict[str, JobCheckState],
    ignore_current_checks: set[tuple[int, str]] | None,
    classification_wait: ClassificationWaitWindow | None = None,
) -> dict[str, JobCheckState]:
    """Classify each failed check from Dr.CI's answer.

    With a ClassificationWaitWindow, a failed job whose classification is still on the
    way (awaiting_classification) is classified with its AWAITING_CLASSIFICATIONS key
    while the window allows, so categorize_checks counts it as pending and merge()
    retries instead of failing. Only a live Dr.CI answer can start a wait; without
    one (the call failed, or answered {}), a failed job whose wait is already open
    keeps waiting under its last reason until its budget runs out.
    """
    # Get the failure classification from Dr.CI, which is the source of truth
    # going forward. It's preferable to try calling Dr.CI API directly first
    # to get the latest results as well as update Dr.CI PR comment
    drci_classifications = get_drci_classifications(pr_num=pr_num, project=project)
    # Taken before the fallback below can replace it with the check-run summary. An
    # empty answer starts no wait: Dr.CI answers {} for a PR none of whose jobs it has
    # ingested, which is rare by the time a merge sees a failure, but also for every PR
    # of a repo it has no data for, where a wait would delay every failed merge.
    live_classifications = drci_classifications or None
    if classification_wait is not None:
        # This answer replaces the last one for these jobs; other PRs of a stack
        # share the window, so theirs stay. A live answer also retires their saved
        # reasons, so a job it settled does not wait again on a later failed call.
        job_ids = {c.job_id for c in checks.values() if c.job_id}
        classification_wait.waiting -= job_ids
        if live_classifications is not None:
            for job_id in job_ids:
                classification_wait.reasons.pop(job_id, None)

    def get_readable_drci_results(drci_classifications: Any) -> str:
        try:
            s = f"From Dr.CI API ({pr_num}):\n"
            for classification, jobs in drci_classifications.items():
                s += f"  {classification}: \n"
                for job in jobs:
                    s += f"    {job['id']} {job['name']}\n"
            return s
        except Exception:
            return f"From Dr.CI API: {json.dumps(drci_classifications)}"

    print(get_readable_drci_results(drci_classifications))

    # NB: if the latest results from Dr.CI is not available, i.e. when calling from
    # SandCastle, we fallback to any results we can find on Dr.CI check run summary
    if (
        not drci_classifications
        and DRCI_CHECKRUN_NAME in checks
        and checks[DRCI_CHECKRUN_NAME]
        and checks[DRCI_CHECKRUN_NAME].summary
    ):
        drci_summary = checks[DRCI_CHECKRUN_NAME].summary
        try:
            print(f"From Dr.CI checkrun summary: {drci_summary}")
            drci_classifications = json.loads(str(drci_summary))
            # `null`, a list or a bare scalar all decode without raising, and
            # every one of them was falsy before this function started reaching
            # into the result -- the matchers just read them as "no
            # classifications". Keep that degradation rather than letting .pop
            # raise past the JSONDecodeError handler and end the merge.
            if not isinstance(drci_classifications, dict):
                drci_classifications = {}
            # The summary is a snapshot, and Dr.CI skips rewriting it whenever
            # the comment body is unchanged, so it can lag the live answer. The
            # other categories only ever excuse a failure the classifier already
            # settled; an AI verdict can still be superseded by a later one, so
            # a stale copy of it must not be what clears a merge gate.
            drci_classifications.pop("AI_NOT_RELATED", None)
        except json.JSONDecodeError:
            warn("Invalid Dr.CI checkrun summary")
            drci_classifications = {}

    checks_with_classifications = checks.copy()
    for name, check in checks.items():
        if check.status == "SUCCESS" or check.status == "NEUTRAL":
            continue

        if is_unstable(check, drci_classifications):
            checks_with_classifications[name] = JobCheckState(
                check.name,
                check.url,
                check.status,
                "UNSTABLE",
                check.job_id,
                check.title,
                check.summary,
            )
            continue

        # NB: It's important to note that when it comes to ghstack and broken trunk classification,
        # Dr.CI uses the base of the whole stack
        if is_broken_trunk(check, drci_classifications):
            checks_with_classifications[name] = JobCheckState(
                check.name,
                check.url,
                check.status,
                "BROKEN_TRUNK",
                check.job_id,
                check.title,
                check.summary,
            )
            continue

        elif is_flaky(check, drci_classifications):
            checks_with_classifications[name] = JobCheckState(
                check.name,
                check.url,
                check.status,
                "FLAKY",
                check.job_id,
                check.title,
                check.summary,
            )
            continue

        elif is_invalid_cancel(name, check.status, drci_classifications):
            # NB: Create a new category here for invalid cancelled signals because
            # there are usually many of them when they happen. So, they shouldn't
            # be counted toward ignorable failures threshold
            checks_with_classifications[name] = JobCheckState(
                check.name,
                check.url,
                check.status,
                "INVALID_CANCEL",
                check.job_id,
                check.title,
                check.summary,
            )
            continue

        elif is_crcr_l3(check, drci_classifications):
            checks_with_classifications[name] = JobCheckState(
                check.name,
                check.url,
                check.status,
                "CRCR_L3",
                check.job_id,
                check.title,
                check.summary,
            )
            continue

        # `--ignore-current` is the author saying, explicitly, to ignore this
        # check. Claiming it for AI_NOT_RELATED instead would put an explicit
        # human decision under the classifier's cap: the IGNORE_CURRENT_CHECK
        # branch below counts against no budget, this one does, so a `merge -i`
        # over a PR with more cleared failures than the cap would be refused
        # where it succeeds today. Defer to the author.
        elif is_ai_not_related(check, drci_classifications) and not (
            ignore_current_checks and (pr_num, name) in ignore_current_checks
        ):
            checks_with_classifications[name] = JobCheckState(
                check.name,
                check.url,
                check.status,
                "AI_NOT_RELATED",
                check.job_id,
                check.title,
                check.summary,
            )
            continue

        if ignore_current_checks and (pr_num, name) in ignore_current_checks:
            checks_with_classifications[name] = JobCheckState(
                check.name,
                check.url,
                check.status,
                "IGNORE_CURRENT_CHECK",
                check.job_id,
                check.title,
                check.summary,
            )
            continue

        if classification_wait is None or not check.job_id:
            continue
        awaiting = awaiting_classification(
            check, live_classifications, classification_wait
        )
        if awaiting is not None and classification_wait.within_budget(
            check.job_id, time.time()
        ):
            classification_wait.reasons[check.job_id] = awaiting
            classification_wait.waiting.add(check.job_id)
            checks_with_classifications[name] = JobCheckState(
                check.name,
                check.url,
                check.status,
                awaiting,
                check.job_id,
                check.title,
                check.summary,
            )

    return checks_with_classifications


def filter_checks_with_lambda(
    checks: JobNameToStateDict, status_filter: Callable[[str | None], bool]
) -> list[JobCheckState]:
    return [check for check in checks.values() if status_filter(check.status)]


def get_pr_commit_sha(repo: GitRepo, pr: GitHubPR) -> str:
    commit_sha = pr.get_merge_commit()
    if commit_sha is not None:
        return commit_sha
    commits = repo.commits_resolving_gh_pr(pr.pr_num)
    if len(commits) == 0:
        raise PostCommentError("Can't find any commits resolving PR")
    return commits[0]


def validate_revert(
    repo: GitRepo, pr: GitHubPR, *, comment_id: int | None = None
) -> tuple[str, str]:
    comment = (
        pr.get_last_comment()
        if comment_id is None
        else pr.get_comment_by_id(comment_id)
    )
    if comment.editor_login is not None:
        raise PostCommentError(
            "Halting the revert as the revert comment has been edited."
        )
    author_association = comment.author_association
    author_login = comment.author_login
    allowed_reverters = ["COLLABORATOR", "MEMBER", "OWNER"]
    # For some reason, one can not be a member of private repo, only CONTRIBUTOR
    if pr.is_base_repo_private():
        allowed_reverters.append("CONTRIBUTOR")
    # Special case GitHub Apps that don't have a repo association
    # but should be able to issue revert commands
    allowed_apps = {
        "https://github.com/apps/pytorch-auto-revert",
        "https://github.com/apps/facebook-github-tools",
        "https://github.com/apps/meta-codesync",
    }
    if comment.author_url in allowed_apps:
        allowed_reverters.append("NONE")

    if author_association not in allowed_reverters:
        raise PostCommentError(
            f"Will not revert as @{author_login} is not one of "
            f"[{', '.join(allowed_reverters)}], but instead is {author_association}."
        )

    commit_sha = get_pr_commit_sha(repo, pr)
    return (author_login, commit_sha)


def get_ghstack_dependent_prs(
    repo: GitRepo, pr: GitHubPR, only_closed: bool = True
) -> list[tuple[str, GitHubPR]]:
    """
    Get the PRs in the stack that are above this PR (inclusive).
    Throws error if stack have branched or original branches are gone
    """
    if not pr.is_ghstack_pr():
        raise AssertionError(
            f"get_ghstack_dependent_prs called on non-ghstack PR #{pr.pr_num}"
        )
    orig_ref = f"{repo.remote}/{pr.get_ghstack_orig_ref()}"
    rev_list = repo.revlist(f"{pr.default_branch()}..{orig_ref}")
    if len(rev_list) == 0:
        raise RuntimeError(
            f"PR {pr.pr_num} does not have any revisions associated with it"
        )
    skip_len = len(rev_list) - 1
    for branch in repo.branches_containing_ref(orig_ref):
        candidate = repo.revlist(f"{pr.default_branch()}..{branch}")
        # Pick longest candidate
        if len(candidate) > len(rev_list):
            candidate, rev_list = rev_list, candidate
        # Validate that candidate always ends rev-list
        if rev_list[-len(candidate) :] != candidate:
            raise RuntimeError(
                f"Branch {branch} revlist {', '.join(candidate)} is not a subset of {', '.join(rev_list)}"
            )
    # Remove commits original PR depends on
    if skip_len > 0:
        rev_list = rev_list[:-skip_len]
    rc: list[tuple[str, GitHubPR]] = []
    for pr_, _sha in _revlist_to_prs(repo, pr, rev_list):
        if not pr_.is_closed():
            if not only_closed:
                rc.append(("", pr_))
            continue
        commit_sha = get_pr_commit_sha(repo, pr_)
        rc.append((commit_sha, pr_))
    return rc


def commit_reverts(
    repo: GitRepo,
    shas_and_prs: list[tuple[str, GitHubPR]],
    *,
    author_login: str,
    extra_msg: str,
) -> str:
    """Commit a revert of each commit of `shas_and_prs`, in order, on the default
    branch, and return the line that ends the message of the last one."""
    for commit_sha, pr in shas_and_prs:
        revert_msg = f"\nReverted {pr.get_pr_url()} on behalf of {prefix_with_github_url(author_login)}"
        revert_msg += extra_msg
        repo.checkout(pr.default_branch())
        repo.revert(commit_sha)
        msg = repo.commit_message("HEAD")
        msg = re.sub(RE_PULL_REQUEST_RESOLVED, "", msg)
        msg += revert_msg
        repo.amend_commit_message(msg)
    return revert_msg


def reopen_reverted_prs(
    original_pr: GitHubPR,
    shas_and_prs: list[tuple[str, GitHubPR]],
    revert_msg: str,
    *,
    comment_id: int | None,
    skip_internal_checks: bool,
    dry_run: bool,
) -> None:
    """Comment on, label and reopen the PRs of `shas_and_prs`, in order, once the
    reverts of their commits landed, and comment `revert_msg` on those commits."""
    for commit_sha, pr in shas_and_prs:
        revert_message = ""
        asked = pr.pr_num == original_pr.pr_num
        if asked:
            revert_message += (
                f"@{pr.get_pr_creator_login()} your PR has been successfully reverted."
            )
        else:
            revert_message += (
                f"@{pr.get_pr_creator_login()} your PR has been reverted as part of the stack under "
                f"#{original_pr.pr_num}.\n"
            )
        if (
            pr.has_internal_changes()
            and not pr.has_no_connected_diff()
            and not skip_internal_checks
        ):
            revert_message += "\n:warning: This PR might contain internal changes"
            revert_message += "\ncc: @pytorch/pytorch-dev-infra"
        if asked:
            post_pr_comment(
                pr.org,
                pr.project,
                pr.pr_num,
                revert_message,
                status=REVERT_SUCCESS,
                comment_id=comment_id,
                dry_run=dry_run,
            )
        else:
            # Not a reply to a command on this PR: its revert is reported on the
            # PR that was asked to revert
            post_pr_comment(
                pr.org,
                pr.project,
                pr.pr_num,
                revert_message,
                status=None,
                dry_run=dry_run,
            )

        pr.add_numbered_label("reverted", dry_run)
        pr.add_label("ci-no-td", dry_run)
        if not dry_run:
            gh_post_commit_comment(pr.org, pr.project, commit_sha, revert_msg)
            gh_update_pr_state(pr.org, pr.project, pr.pr_num)


def do_revert_prs(
    repo: GitRepo,
    original_pr: GitHubPR,
    shas_and_prs: list[tuple[str, GitHubPR]],
    *,
    author_login: str,
    extra_msg: str = "",
    comment_id: int | None,
    skip_internal_checks: bool = False,
    dry_run: bool = False,
) -> None:
    revert_msg = commit_reverts(
        repo, shas_and_prs, author_login=author_login, extra_msg=extra_msg
    )
    repo.push(shas_and_prs[0][1].default_branch(), dry_run)
    # The revert landed: a failure after this point must not report it as failed
    with after_landing(dry_run):
        reopen_reverted_prs(
            original_pr,
            shas_and_prs,
            revert_msg,
            comment_id=comment_id,
            skip_internal_checks=skip_internal_checks,
            dry_run=dry_run,
        )


def revert_with_dependents(
    repo: GitRepo,
    pr: GitHubPR,
    commit_sha: str,
    *,
    author_login: str,
    extra_msg: str,
    comment_id: int | None,
    skip_internal_checks: bool,
    dry_run: bool,
) -> None:
    """Revert `commit_sha`, which lands `pr`, or, if PRs stacked on `pr` landed on
    top of it (see find_stack_dependents), revert them and `pr`'s landing, top of the
    stack first, and reopen them bottom-up. Then refresh the branches of the reverted
    PRs (see refresh_reverted_branches)."""
    default_branch = pr.default_branch()
    shas_and_prs = [(commit_sha, pr)]
    try:
        landing, dependents = find_stack_dependents(
            repo, pr.org, pr.project, pr.pr_num, default_branch
        )
        if landing is not None and dependents:
            # validate_revert's lookup is a substring search, which also matches
            # quotes and longer PR numbers; revert the landing the dependents need
            shas_and_prs = [
                (sha, GitHubPR(pr.org, pr.project, num)) for sha, num in dependents
            ] + [(landing, pr)]
            prs_to_revert = " ".join(p.get_pr_url() for _, p in shas_and_prs)
            print(f"About to revert native stack of PRs: {prs_to_revert}")
    except Exception as e:
        raise RuntimeError(
            f"Could not look up the PRs stacked on #{pr.pr_num}, so nothing was reverted, please try again"
        ) from e
    revert_msg = commit_reverts(
        repo, shas_and_prs, author_login=author_login, extra_msg=extra_msg
    )
    repo.push(default_branch, dry_run)
    # The revert landed: a failure after this point must not report it as failed
    with after_landing(dry_run):
        reopen_reverted_prs(
            pr,
            shas_and_prs[::-1],
            revert_msg,
            comment_id=comment_id,
            skip_internal_checks=skip_internal_checks,
            dry_run=dry_run,
        )
        refresh_reverted_branches(
            repo, pr, [p.pr_num for _, p in shas_and_prs], dry_run
        )


def refresh_reverted_branches(
    repo: GitRepo, original_pr: GitHubPR, reverted: list[int], dry_run: bool
) -> None:
    """Once the PRs `reverted`, `original_pr` and those reverted with it, are
    reverted and reopened, merge the default branch into the branches of their
    stack up to the topmost one (see build_native_stack_rebase) if merging that PR
    would be refused, as when a rebase merged the trunk into a branch after its PR
    landed: each PR then shows only its own changes again, and its author is asked
    to pull the branch. The reverts already landed, so failures only get a comment."""
    if dry_run or original_pr.is_cross_repo():
        return
    org, project = original_pr.org, original_pr.project
    default_branch = original_pr.default_branch()
    stack = None
    try:
        stack = get_native_stack(org, project, original_pr.pr_num)
        if stack is None:
            return
        positions = {entry.number: entry.position for entry in stack.entries}
        stacked = [number for number in reverted if number in positions]
        if not stacked:
            return
        top = max(stacked, key=lambda number: positions[number])
        try:
            get_native_stack_landing_prs(repo, org, project, stack, top, default_branch)
            return
        except NativeStackError as e:
            print(f"Updating the branches of the reverted PRs: {e}")
        updates = build_native_stack_rebase(
            repo, org, project, stack, top, default_branch, default_branch
        )
        push_branches(repo, updates)
        for number, msg in branch_update_comments(
            stack, updates, default_branch, original_pr.pr_num, "reverted"
        ):
            post_pr_comment(org, project, number, msg, status=None)
    except Exception as e:
        print(f"Failed to update the branches of the reverted PRs: {e}")
        traceback.print_exc()
        # The revert of a PR that is not stacked must not get this comment, so a
        # failed read only gets it if the revert found PRs stacked on this one
        if stack is None and len(reverted) == 1:
            return
        try:
            # Reports a cleanup after a revert that landed, not the revert's outcome
            post_pr_comment(
                org,
                project,
                original_pr.pr_num,
                "The branches of the reverted PRs could not be updated, so they may "
                "not show only their own changes. To update them, comment "
                f"`@pytorchbot rebase -b {default_branch}` on the topmost reverted "
                f"PR. Error: {e}",
                status=None,
            )
        except Exception as comment_error:
            print(f"Failed to comment on PR #{original_pr.pr_num}: {comment_error}")
            traceback.print_exc()


def try_revert(
    repo: GitRepo,
    pr: GitHubPR,
    *,
    dry_run: bool = False,
    comment_id: int | None = None,
    reason: str | None = None,
) -> None:
    try:
        author_login, commit_sha = validate_revert(repo, pr, comment_id=comment_id)
    except PostCommentError as e:
        post_pr_comment(
            pr.org,
            pr.project,
            pr.pr_num,
            str(e),
            status=REVERT_FAILURE,
            comment_id=comment_id,
            dry_run=dry_run,
        )
        return

    extra_msg = f" due to {reason}" if reason is not None else ""
    extra_msg += (
        f" ([comment]({pr.get_comment_by_id(comment_id).url}))\n"
        if comment_id is not None
        else "\n"
    )
    if not pr.is_ghstack_pr():
        revert_with_dependents(
            repo,
            pr,
            commit_sha,
            author_login=author_login,
            extra_msg=extra_msg,
            comment_id=comment_id,
            skip_internal_checks=can_skip_internal_checks(pr, comment_id),
            dry_run=dry_run,
        )
        return
    shas_and_prs = [(commit_sha, pr)]
    try:
        shas_and_prs = get_ghstack_dependent_prs(repo, pr)
        prs_to_revert = " ".join([t[1].get_pr_url() for t in shas_and_prs])
        print(f"About to stack of PRs: {prs_to_revert}")
    except Exception as e:
        print(f"Failed to fetch dependent PRs: {str(e)}, fall over to single revert")

    if not shas_and_prs:
        raise RuntimeError(
            f"No revertable PRs found in ghstack for #{pr.pr_num}. "
            f"This typically means the PR is still open (not merged) or "
            f"its GitHub state is inconsistent. Only closed/merged PRs can be reverted."
        )

    do_revert_prs(
        repo,
        pr,
        shas_and_prs,
        author_login=author_login,
        extra_msg=extra_msg,
        comment_id=comment_id,
        dry_run=dry_run,
        skip_internal_checks=can_skip_internal_checks(pr, comment_id),
    )


def prefix_with_github_url(suffix_str: str) -> str:
    return f"https://github.com/{suffix_str}"


def check_for_sev(org: str, project: str, skip_mandatory_checks: bool) -> None:
    if skip_mandatory_checks:
        return
    response = cast(
        dict[str, Any],
        gh_fetch_json_list(
            "https://api.github.com/search/issues",  # @lint-ignore
            # Having two label: queries is an AND operation
            params={
                "q": f'repo:{org}/{project} is:open is:issue label:"ci: sev" label:"merge blocking"'
            },
        ),
    )
    if response["total_count"] != 0:
        raise RuntimeError(
            "Not merging any PRs at the moment because there is a "
            + "merge blocking https://github.com/pytorch/pytorch/labels/ci:%20sev issue open at: \n"
            + f"{response['items'][0]['html_url']}"
        )
    return


def has_label(labels: list[str], pattern: Pattern[str] = CIFLOW_LABEL) -> bool:
    return len(list(filter(pattern.match, labels))) > 0


def codesync_reports_no_connected_diff(check_runs: JobNameToStateDict) -> bool:
    """Whether Meta CodeSync has affirmatively cleared this commit for merging,
    i.e. it sees no internal Diff connected to the PR.  Deliberately demands an
    outright success: a missing, still-running, skipped or neutral check is not a
    clearance.  Stricter on purpose than GitHubPR.has_no_connected_diff, which looks
    at the title alone -- do not unify them, this one guards a merge.
    """
    check = check_runs.get(INTERNAL_CHANGES_CHECKRUN_NAME)
    return (
        check is not None
        and check.status == "SUCCESS"
        and check.title == HAS_NO_CONNECTED_DIFF_TITLE
    )


def categorize_checks(
    check_runs: JobNameToStateDict,
    required_checks: list[str],
    ok_failed_checks_threshold: int | None = None,
) -> tuple[
    list[tuple[str, str | None, int | None]],
    list[tuple[str, str | None, int | None]],
    dict[str, list[Any]],
]:
    """
    Categories all jobs into the list of pending and failing jobs. All known flaky
    failures and broken trunk are ignored by defaults when ok_failed_checks_threshold
    is not set (unlimited)
    """
    pending_checks: list[tuple[str, str | None, int | None]] = []
    failed_checks: list[tuple[str, str | None, int | None]] = []

    # failed_checks_categorization is used to keep track of all ignorable failures when saving the merge record on s3
    failed_checks_categorization: dict[str, list[Any]] = defaultdict(list)

    # If required_checks is not set or empty, consider all names are relevant
    relevant_checknames = [
        name
        for name in check_runs
        if not required_checks or any(x in name for x in required_checks)
    ]

    for checkname in required_checks:
        if all(checkname not in x for x in check_runs):
            pending_checks.append((checkname, None, None))

    for checkname in relevant_checknames:
        status = check_runs[checkname].status
        url = check_runs[checkname].url
        classification = check_runs[checkname].classification
        job_id = check_runs[checkname].job_id

        if (
            status is None
            and checkname == IMPORT_STATUS_CHECKRUN_NAME
            and codesync_reports_no_connected_diff(check_runs)
        ):
            # NB: Waiting on this one has no end unless somebody imports the commit by
            # hand -- see the comment on IMPORT_STATUS_CHECKRUN_NAME. Scoped to the case
            # where CodeSync itself says there is no internal Diff connected: a PR whose
            # Diff has yet to land internally keeps waiting, as before. A conclusive
            # failure is not ignored either, it falls through to the handling below.
            continue

        if status is None and classification != "UNSTABLE":
            # NB: No need to wait if the job classification is unstable as it would be
            # ignored anyway. This is useful to not need to wait for scarce resources
            # like ROCm, which is also frequently in unstable mode
            pending_checks.append((checkname, url, job_id))
        elif classification in AWAITING_CLASSIFICATIONS:
            # Failed, but its classification is still on the way and may clear it, so
            # it is waited on like a running job. get_classifications bounds the wait.
            pending_checks.append((checkname, url, job_id))
        elif classification == "INVALID_CANCEL":
            continue
        elif not is_passing_status(check_runs[checkname].status):
            target = (
                failed_checks_categorization[classification]
                if classification
                in (
                    "IGNORE_CURRENT_CHECK",
                    "BROKEN_TRUNK",
                    "FLAKY",
                    "UNSTABLE",
                    "CRCR_L3",
                    "AI_NOT_RELATED",
                )
                else failed_checks
            )
            target.append((checkname, url, job_id))

    # A correlated outage can make many independent jobs fail the same way, and
    # the advisor will clear each of them on its own merits. Cap how many gates
    # one merge may skip on that basis, so an outage cannot clear a whole PR at
    # once. Shares the numeric budget with the flaky/broken-trunk ignore list,
    # but reads the module constant rather than ok_failed_checks_threshold:
    # that parameter defaults to None, meaning unlimited, and merge rules may
    # tune it -- neither is a safe shape for a gate an unreviewed classifier
    # opens.
    ai_not_related = failed_checks_categorization["AI_NOT_RELATED"]
    if len(ai_not_related) > IGNORABLE_FAILED_CHECKS_THESHOLD:
        warn(
            f"The AI CI Advisor cleared {len(ai_not_related)} failed checks as "
            f"not evidence against this PR, more than the threshold of "
            f"{IGNORABLE_FAILED_CHECKS_THESHOLD}. That many at once usually "
            "means an outage rather than a coincidence, so they will block the "
            "merge: " + ", ".join([x[0] for x in ai_not_related])
        )
        failed_checks = failed_checks + ai_not_related

    flaky_or_broken_trunk = (
        failed_checks_categorization["BROKEN_TRUNK"]
        + failed_checks_categorization["FLAKY"]
    )

    if flaky_or_broken_trunk:
        warn(
            f"The following {len(flaky_or_broken_trunk)} checks failed but were likely due flakiness or broken trunk: "
            + ", ".join([x[0] for x in flaky_or_broken_trunk])
            + (
                f" but this is greater than the threshold of {ok_failed_checks_threshold} so merge will fail"
                if ok_failed_checks_threshold is not None
                and len(flaky_or_broken_trunk) > ok_failed_checks_threshold
                else ""
            )
        )

    if (
        ok_failed_checks_threshold is not None
        and len(flaky_or_broken_trunk) > ok_failed_checks_threshold
    ):
        failed_checks = failed_checks + flaky_or_broken_trunk

    # The list of failed_checks_categorization is returned so that it can be saved into the s3 merge record
    return (pending_checks, failed_checks, failed_checks_categorization)


def merge(
    pr: GitHubPR,
    repo: GitRepo,
    comment_id: int,
    dry_run: bool = False,
    skip_mandatory_checks: bool = False,
    timeout_minutes: int = 400,
    stale_pr_days: int = 3,
    ignore_current: bool = False,
    native_stack: NativeStack | None = None,
) -> None:
    initial_commit_sha = pr.last_commit_sha()
    pr_link = f"https://github.com/{pr.org}/{pr.project}/pull/{pr.pr_num}"
    print(f"Attempting merge of {initial_commit_sha} ({pr_link})")

    if MERGE_IN_PROGRESS_LABEL not in pr.get_labels():
        gh_add_labels(pr.org, pr.project, pr.pr_num, [MERGE_IN_PROGRESS_LABEL], dry_run)

    explainer = TryMergeExplainer(
        skip_mandatory_checks,
        pr.get_labels(),
        pr.pr_num,
        pr.org,
        pr.project,
        ignore_current,
    )

    ignore_current_checks_info = []
    ignore_current_checks: set[tuple[int, str]] = set()

    stacked_prs = get_prs_to_merge(repo, pr, native_stack)

    check_for_sev(pr.org, pr.project, skip_mandatory_checks)
    check_approval_freshness(pr)

    if skip_mandatory_checks:
        post_starting_merge_comment(pr, stacked_prs, explainer, comment_id, dry_run)
        # This return is outside the retry loop below, so there is no iteration for
        # the greenlight check to wait in: it has to decide now or refuse.
        return pr.merge_into(
            repo,
            dry_run=dry_run,
            skip_mandatory_checks=skip_mandatory_checks,
            comment_id=comment_id,
            greenlight_wait=None,
            native_stack=native_stack,
        )

    # Check for approvals
    find_matching_merge_rule(pr, repo, skip_mandatory_checks=True)

    ensure_mergeable_labels(pr, comment_id, dry_run)

    if ignore_current:
        for stacked in stacked_prs:
            checks = stacked.get_checkrun_conclusions()
            _, failing, _ = categorize_checks(
                checks,
                list(checks.keys()),
                ok_failed_checks_threshold=IGNORABLE_FAILED_CHECKS_THESHOLD,
            )
            ignore_current_checks |= {(stacked.pr_num, n) for n, _, _ in failing}
            tag = f" (#{stacked.pr_num})" if len(stacked_prs) > 1 else ""
            ignore_current_checks_info += [(f"{n}{tag}", u, j) for n, u, j in failing]

    post_starting_merge_comment(
        pr,
        stacked_prs,
        explainer,
        comment_id,
        dry_run,
        ignore_current_checks_info=ignore_current_checks_info,
    )

    start_time = time.time()
    last_exception = ""
    elapsed_time = 0.0
    # Owned out here so the greenlight wait budget spans every iteration below rather
    # than restarting each time merge_into is re-entered.
    greenlight_wait = GreenlightWaitWindow()
    # Likewise for the per-job wait on a classification still on the way.
    classification_wait = ClassificationWaitWindow()
    while elapsed_time < timeout_minutes * 60:
        check_for_sev(pr.org, pr.project, skip_mandatory_checks)
        current_time = time.time()
        elapsed_time = current_time - start_time
        print(
            f"Attempting merge of https://github.com/{pr.org}/{pr.project}/pull/{pr.pr_num} ({elapsed_time / 60} minutes elapsed)"
        )
        pr = GitHubPR(pr.org, pr.project, pr.pr_num)
        if initial_commit_sha != pr.last_commit_sha():
            raise RuntimeError(
                "New commits were pushed while merging. Please rerun the merge command."
            )
        check_approval_freshness(pr)
        try:
            required_checks = []
            failed_rule_message = None
            ignore_flaky_failures = True
            try:
                find_matching_merge_rule(
                    pr,
                    repo,
                    ignore_current_checks=ignore_current_checks,
                    classification_wait=classification_wait,
                )
            except MandatoryChecksMissingError as ex:
                if ex.rule is not None:
                    ignore_flaky_failures = ex.rule.ignore_flaky_failures
                    if ex.rule.mandatory_checks_name is not None:
                        required_checks = ex.rule.mandatory_checks_name
                failed_rule_message = ex

            checks = pr.get_checkrun_conclusions()
            checks = get_classifications(
                pr.pr_num,
                pr.project,
                checks,
                ignore_current_checks=ignore_current_checks,
                classification_wait=classification_wait,
            )
            pending, failing, _ = categorize_checks(
                checks,
                required_checks + [x for x in checks if x not in required_checks],
                ok_failed_checks_threshold=IGNORABLE_FAILED_CHECKS_THESHOLD
                if ignore_flaky_failures
                else 0,
            )
            # HACK until GitHub will be better about surfacing those
            startup_failures = filter_checks_with_lambda(
                checks, lambda status: status == "STARTUP_FAILURE"
            )
            if len(startup_failures) > 0:
                raise RuntimeError(
                    f"{len(startup_failures)} STARTUP failures reported, please check workflows syntax! "
                    + ", ".join(f"[{x.name}]({x.url})" for x in startup_failures[:5])
                )
            # END of HACK

            if len(failing) > 0:
                message = (
                    f"{len(failing)} jobs have failed, first few of them are: "
                    + ", ".join(f"[{x[0]}]({x[1]})" for x in failing[:5])
                )
                note = waited_note(failing, classification_wait)
                raise RuntimeError(f"{message}. {note}" if note else message)
            if len(pending) > 0:
                if failed_rule_message is not None:
                    raise failed_rule_message
                else:
                    raise MandatoryChecksMissingError(
                        f"Still waiting for {len(pending)} jobs to finish, "
                        + "first few of them are: "
                        + ", ".join(
                            x[0] for x in with_waiting_reasons(pending[:5], checks)
                        )
                    )

            return pr.merge_into(
                repo,
                dry_run=dry_run,
                skip_mandatory_checks=skip_mandatory_checks,
                comment_id=comment_id,
                ignore_current_checks=ignore_current_checks,
                greenlight_wait=greenlight_wait,
                native_stack=native_stack,
                classification_wait=classification_wait,
            )
        except MandatoryChecksMissingError as ex:
            last_exception = str(ex)
            print(
                f"Merge of https://github.com/{pr.org}/{pr.project}/pull/{pr.pr_num} failed due to: {ex}. Retrying in {MERGE_RETRY_INTERVAL_SECONDS // 60} min",
                flush=True,
            )
            classification_wait.note_retry()
            time.sleep(MERGE_RETRY_INTERVAL_SECONDS)
    # Finally report timeout back
    msg = f"Merged timed out after {timeout_minutes} minutes. Please contact the pytorch_dev_infra team."
    msg += f"The last exception was: {last_exception}"
    gh_add_labels(pr.org, pr.project, pr.pr_num, ["land-failed"], dry_run)
    raise RuntimeError(msg)


def format_failure_comment(e: Exception, title: str, run_url: str | None) -> str:
    """Render an exception as the PR comment mergebot posts on failure.

    Debugging detail (workflow link, failing rule, a failed GraphQL query) goes
    in a collapsed section, since it is not helpful to most devs.
    """
    details: list[str] = []
    if run_url is not None:
        details.append(f'Raised by <a href="{run_url}">workflow job</a>')
    if isinstance(e, MergeRuleFailedError) and e.rule:
        details.append(f"Failing merge rule: {e.rule.name}")
    if isinstance(e, GHGraphQLError):
        details.append(e.details_markdown())

    msg = f"## {title}\n**Reason**: {e}\n"
    if details:
        # Blank lines around each part so markdown renders inside <details>
        msg += "\n<details><summary>Details for Dev Infra team</summary>\n\n"
        msg += "\n\n".join(details)
        msg += "\n</details>\n"
    return msg


def main() -> None:
    args = parse_args()
    repo = GitRepo(get_git_repo_dir(), get_git_remote_name())
    org, project = repo.gh_owner_and_name()

    def handle_exception(e: Exception, title: str = "Merge failed") -> None:
        run_url = os.getenv("GH_RUN_URL")
        if isinstance(e, LandedError) and e.__cause__ is not None:
            command = "revert" if args.revert else "merge"
            title = f"The {command} landed, but a step after it failed"
            # Not the command's outcome: the merge or revert landed
            post_pr_comment(
                org,
                project,
                args.pr_num,
                format_failure_comment(e.__cause__, title, run_url),
                status=None,
                dry_run=args.dry_run,
            )
        else:
            post_pr_comment(
                org,
                project,
                args.pr_num,
                format_failure_comment(e, title, run_url),
                status=REVERT_FAILURE if args.revert else MERGE_FAILURE,
                comment_id=args.comment_id,
                dry_run=args.dry_run,
            )
        traceback.print_exc()

    try:
        pr = GitHubPR(org, project, args.pr_num)
    except Exception as e:
        if not args.check_mergeability:
            handle_exception(e, f"Failed to fetch PR #{args.pr_num} data")
        raise

    if args.revert:
        try:
            post_pr_comment(
                org,
                project,
                args.pr_num,
                get_revert_message(org, project, pr.pr_num),
                status=REVERT_SUCCESS,
                comment_id=args.comment_id,
                dry_run=args.dry_run,
            )
            try_revert(
                repo,
                pr,
                dry_run=args.dry_run,
                comment_id=args.comment_id,
                reason=args.reason,
            )
        except Exception as e:
            handle_exception(e, f"Reverting PR {args.pr_num} failed")
        return

    # A --check-mergeability run answers no command, so its refusals carry no tag
    if pr.is_closed():
        post_pr_comment(
            org,
            project,
            args.pr_num,
            f"Can't merge closed PR #{args.pr_num}",
            status=None if args.check_mergeability else MERGE_FAILURE,
            comment_id=args.comment_id,
            dry_run=args.dry_run,
        )
        return

    if pr.is_cross_repo() and pr.is_ghstack_pr():
        post_pr_comment(
            org,
            project,
            args.pr_num,
            "Cross-repo ghstack merges are not supported",
            status=None if args.check_mergeability else MERGE_FAILURE,
            comment_id=args.comment_id,
            dry_run=args.dry_run,
        )
        return
    native_stack: NativeStack | None = None
    if not pr.is_ghstack_pr() and pr.base_ref() != pr.default_branch():
        refusal = f"PR targets {pr.base_ref()} rather than {pr.default_branch()}, refusing merge request"
        # Forks need merge_changes_locally, since only it pins the head to the merge
        # comment, and it cannot land stacks
        if not pr.is_cross_repo():
            try:
                native_stack = get_native_stack(org, project, pr.pr_num)
            except Exception as e:
                print(f"Failed to read the stack of PR #{pr.pr_num}: {e}")
                traceback.print_exc()
                if args.check_mergeability:
                    raise
                refusal = f"Could not read the stack of PR #{pr.pr_num}, refusing merge request: {e}"
        if native_stack is None or native_stack.base_ref != pr.default_branch():
            if native_stack is not None:
                refusal = (
                    f"PR #{pr.pr_num} is in a stack based on {native_stack.base_ref} "
                    f"rather than {pr.default_branch()}, refusing merge request"
                )
            # A check run also covers PRs into other branches that never go through
            # the merge bot, so it must not comment on them
            if args.check_mergeability:
                print(f"Not checking mergeability: {refusal}")
                return
            post_pr_comment(
                org,
                project,
                args.pr_num,
                refusal,
                status=MERGE_FAILURE,
                comment_id=args.comment_id,
                dry_run=args.dry_run,
            )
            return

    if args.check_mergeability:
        if native_stack is not None:
            check_native_stack_mergeability(repo, pr, native_stack)
            return
        if pr.is_ghstack_pr():
            get_ghstack_prs(repo, pr)  # raises error if out of sync
        pr.merge_changes_locally(
            repo,
            skip_mandatory_checks=True,
            skip_all_rule_checks=True,
        )
        return

    if not args.force and pr.has_invalid_submodule_updates():
        message = (
            f"This PR updates submodules {', '.join(pr.get_changed_submodules())}\n"
        )
        message += '\nIf those updates are intentional, please add "submodule" keyword to PR title/description.'
        post_pr_comment(
            org,
            project,
            args.pr_num,
            message,
            status=MERGE_FAILURE,
            comment_id=args.comment_id,
            dry_run=args.dry_run,
        )
        return
    try:
        # Ensure comment id is set, else fail
        if not args.comment_id:
            raise ValueError(
                "Comment ID is required for merging PRs, please provide it using --comment-id"
            )

        merge(
            pr,
            repo,
            comment_id=args.comment_id,
            dry_run=args.dry_run,
            skip_mandatory_checks=args.force,
            ignore_current=args.ignore_current,
            native_stack=native_stack,
        )
    except Exception as e:
        handle_exception(e)

        if isinstance(e, LandedError):
            # The merge landed: keep the record merge_into saved, if it got that
            # far, rather than overwrite it with a failure
            print("Merge landed, not recording it as failed")
        elif args.comment_id and args.pr_num:
            # Finally, upload the record to s3, we don't have access to the
            # list of pending and failed checks here, but they are not really
            # needed at the moment
            save_merge_record(
                comment_id=args.comment_id,
                pr_num=args.pr_num,
                owner=org,
                project=project,
                author=pr.get_author(),
                pending_checks=[],
                failed_checks=[],
                ignore_current_checks=[],
                broken_trunk_checks=[],
                flaky_checks=[],
                unstable_checks=[],
                ai_not_related_checks=[],
                last_commit_sha=pr.last_commit_sha(default=""),
                merge_base_sha=pr.get_merge_base(),
                is_failed=True,
                skip_mandatory_checks=args.force,
                ignore_current=args.ignore_current,
                error=str(e),
            )
        else:
            print("Missing comment ID or PR number, couldn't upload to s3")
    finally:
        if not args.check_mergeability:
            gh_remove_label(
                org, project, args.pr_num, MERGE_IN_PROGRESS_LABEL, args.dry_run
            )


if __name__ == "__main__":
    main()
