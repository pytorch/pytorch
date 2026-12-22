"""GitHub Utilities"""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass
from http.client import HTTPException
from typing import Any, cast, TYPE_CHECKING
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


if TYPE_CHECKING:
    from collections.abc import Callable


GITHUB_API_URL = "https://api.github.com"
# Waits before retrying a request that failed on GitHub's side. These failures
# usually clear within seconds, and a token that is really revoked still fails
# quickly.
GH_RETRY_DELAYS_SECONDS = (5, 15)


@dataclass
class GitHubComment:
    body_text: str | None
    created_at: str
    author_login: str
    author_url: str | None
    author_association: str
    editor_login: str | None
    database_id: int
    url: str


def _is_transient(
    err: Exception, *, has_token: bool, retry_server_errors: bool
) -> bool:
    if isinstance(err, HTTPError) and err.code < 500:
        # GitHub now and then answers 401 to a valid token. It did not act on
        # the request, so any request can be sent again.
        return err.code == 401 and has_token
    # A 5xx or a dropped connection: GitHub may have acted on the request.
    return retry_server_errors


def gh_fetch_url_and_headers(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: dict[str, Any] | None | str = None,
    method: str | None = None,
    reader: Callable[[Any], Any] = lambda x: x.read(),
    timeout: float | None = None,
    retry_server_errors: bool | None = None,
) -> tuple[Any, Any]:
    """Fetch a URL, retrying GitHub API calls that fail on GitHub's side.

    After a 5xx or a dropped connection GitHub may already have done what was
    asked, so by default only a GET or DELETE is retried then. Pass
    `retry_server_errors=True` for another request that is safe to send twice.
    """
    if headers is None:
        headers = {}
    if retry_server_errors is None:
        retry_server_errors = data is None and method in (None, "GET", "DELETE")
    token = os.environ.get("GITHUB_TOKEN")
    retry_delays: list[float] = []
    if url.startswith(f"{GITHUB_API_URL}/"):
        retry_delays = list(GH_RETRY_DELAYS_SECONDS)
        if token is not None:
            headers["Authorization"] = f"token {token}"

    data_ = None
    if data is not None:
        data_ = data.encode() if isinstance(data, str) else json.dumps(data).encode()

    retried = False
    while True:
        try:
            request = Request(url, headers=headers, data=data_, method=method)
            # urlopen's own default applies when no timeout is given.
            kwargs = {} if timeout is None else {"timeout": timeout}
            with urlopen(request, **kwargs) as conn:
                return conn.headers, reader(conn)
        except (OSError, HTTPException) as err:  # HTTPError is an OSError
            if (
                retried
                and method == "DELETE"
                and isinstance(err, HTTPError)
                and err.code == 404
            ):
                # Already gone: an attempt that got a 5xx may have deleted it
                return err.headers, None
            if retry_delays and _is_transient(
                err,
                has_token=token is not None,
                retry_server_errors=retry_server_errors,
            ):
                delay = retry_delays.pop(0)
                print(f"Error fetching {url} {err}, retrying in {delay} seconds")
                time.sleep(delay)
                retried = True
                continue
            if (
                isinstance(err, HTTPError)
                and err.code == 403
                and all(
                    key in err.headers
                    for key in ["X-RateLimit-Limit", "X-RateLimit-Remaining"]
                )
                and int(err.headers["X-RateLimit-Remaining"]) == 0
            ):
                print(
                    f"""{url}
                    Rate limit exceeded:
                    Used: {err.headers["X-RateLimit-Used"]}
                    Limit: {err.headers["X-RateLimit-Limit"]}
                    Remaining: {err.headers["X-RateLimit-Remaining"]}
                    Resets at: {err.headers["x-RateLimit-Reset"]}"""
                )
            else:
                print(f"Error fetching {url} {err}")
            raise


def gh_fetch_url(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: dict[str, Any] | None | str = None,
    method: str | None = None,
    reader: Callable[[Any], Any] = json.load,
    timeout: float | None = None,
    retry_server_errors: bool | None = None,
) -> Any:
    return gh_fetch_url_and_headers(
        url,
        headers=headers,
        data=data,
        reader=reader,
        method=method,
        timeout=timeout,
        retry_server_errors=retry_server_errors,
    )[1]


def gh_fetch_json(
    url: str,
    params: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    method: str | None = None,
) -> list[dict[str, Any]]:
    headers = {"Accept": "application/vnd.github.v3+json"}
    if params is not None and len(params) > 0:
        url += "?" + "&".join(
            f"{name}={quote(str(val))}" for name, val in params.items()
        )
    return cast(
        list[dict[str, Any]],
        gh_fetch_url(url, headers=headers, data=data, reader=json.load, method=method),
    )


def _gh_fetch_json_any(
    url: str,
    params: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
) -> Any:
    headers = {"Accept": "application/vnd.github.v3+json"}
    if params is not None and len(params) > 0:
        url += "?" + "&".join(
            f"{name}={quote(str(val))}" for name, val in params.items()
        )
    return gh_fetch_url(url, headers=headers, data=data, reader=json.load)


def gh_fetch_json_list(
    url: str,
    params: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], _gh_fetch_json_any(url, params, data))


def gh_fetch_json_dict(
    url: str,
    params: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return cast(dict[str, Any], _gh_fetch_json_any(url, params, data))


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"... ({len(text) - limit} more chars truncated)"


class GHGraphQLError(RuntimeError):
    """GraphQL response contained errors; the raw response is kept so callers
    can tolerate partial failures (GraphQL still returns data for the paths
    that resolved)."""

    def __init__(
        self,
        message: str,
        response: dict[str, Any],
        query: str | None = None,
        variables: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.response = response
        self.query = query
        self.variables = variables
        if query is not None and hasattr(self, "add_note"):  # Python 3.11+
            # Shown in tracebacks but not in str(e), which stays short for comments
            self.add_note(self.details_markdown())

    def details_markdown(self) -> str:
        """The query, variables and raw errors, for a collapsed comment section.

        Each part is capped so the whole comment stays well under GitHub's
        65536-char limit.
        """
        parts: list[str] = []
        if self.variables is not None:
            variables = _truncate(json.dumps(self.variables, indent=2), 2000)
            parts.append(f"GraphQL variables:\n```json\n{variables}\n```")
        errors = _truncate(json.dumps(self.response.get("errors"), indent=2), 20000)
        parts.append(f"GraphQL errors:\n```json\n{errors}\n```")
        if self.query is not None:
            query = _truncate(self.query.strip(), 10000)
            parts.append(f"GraphQL query:\n```graphql\n{query}\n```")
        return "\n\n".join(parts)


def _has_transient_graphql_error(rc: dict[str, Any]) -> bool:
    """Whether GitHub gave up on the query, which it reports in a 200 response with
    no error type. Errors about the query itself or its permissions don't clear."""
    return any(
        isinstance(err, dict)
        and str(err.get("message")).startswith("Something went wrong while executing")
        for err in rc.get("errors") or []
    )


def gh_graphql(query: str, **kwargs: Any) -> dict[str, Any]:
    """Run a GraphQL query, not a mutation: a failed request is sent again."""
    retry_delays = list(GH_RETRY_DELAYS_SECONDS)
    while True:
        rc = gh_fetch_url(
            "https://api.github.com/graphql",  # @lint-ignore
            data={"query": query, "variables": kwargs},
            reader=json.load,
            retry_server_errors=True,
        )
        if not retry_delays or not _has_transient_graphql_error(rc):
            break
        delay = retry_delays.pop(0)
        print(
            f"GitHub GraphQL query failed: {rc['errors']}, retrying in {delay} seconds"
        )
        time.sleep(delay)
    if "errors" in rc:
        errors = rc["errors"]
        if not isinstance(errors, list):
            errors = [] if errors is None else [errors]
        messages = "; ".join(
            str(err.get("message", err)) if isinstance(err, dict) else str(err)
            for err in errors
        )
        # One line, so a newline in the message can't open a markdown block
        messages = _truncate(" ".join(messages.split()), 2000)
        err = GHGraphQLError(
            f"GitHub GraphQL query failed: {messages or '(no error message)'}",
            rc,
            query=query,
            variables=kwargs,
        )
        # Keep the full context in the job log; mergebot runs on Python 3.10,
        # where tracebacks don't show add_note()
        print(f"{err}\n{err.details_markdown()}")
        raise err
    return cast(dict[str, Any], rc)


def _gh_post_comment(
    url: str, comment: str, dry_run: bool = False
) -> list[dict[str, Any]]:
    if dry_run:
        print(comment)
        return []
    # Sending it again can post the comment more than once, which is better than
    # failing the merge or leaving its outcome unreported.
    return cast(
        list[dict[str, Any]],
        gh_fetch_url(
            url,
            headers={"Accept": "application/vnd.github.v3+json"},
            data={"body": comment},
            retry_server_errors=True,
        ),
    )


def gh_post_pr_comment(
    org: str, repo: str, pr_num: int, comment: str, dry_run: bool = False
) -> list[dict[str, Any]]:
    return _gh_post_comment(
        f"{GITHUB_API_URL}/repos/{org}/{repo}/issues/{pr_num}/comments",
        comment,
        dry_run,
    )


def gh_post_commit_comment(
    org: str, repo: str, sha: str, comment: str, dry_run: bool = False
) -> list[dict[str, Any]]:
    return _gh_post_comment(
        f"{GITHUB_API_URL}/repos/{org}/{repo}/commits/{sha}/comments",
        comment,
        dry_run,
    )


def gh_close_pr(org: str, repo: str, pr_num: int, dry_run: bool = False) -> None:
    url = f"{GITHUB_API_URL}/repos/{org}/{repo}/pulls/{pr_num}"
    if dry_run:
        print(f"Dry run closing PR {pr_num}")
    else:
        gh_fetch_url(
            url, method="PATCH", data={"state": "closed"}, retry_server_errors=True
        )


def gh_merge_pr(
    org: str,
    repo: str,
    pr_num: int,
    *,
    merge_method: str = "squash",
    commit_title: str | None = None,
    commit_message: str | None = None,
    sha: str | None = None,
    dry_run: bool = False,
) -> str:
    """Merge a PR via GitHub's merge API and return the resulting merge commit sha."""
    url = f"{GITHUB_API_URL}/repos/{org}/{repo}/pulls/{pr_num}/merge"
    data: dict[str, Any] = {"merge_method": merge_method}
    if commit_title is not None:
        data["commit_title"] = commit_title
    if commit_message is not None:
        data["commit_message"] = commit_message
    if sha is not None:
        data["sha"] = sha
    if dry_run:
        print(f"[dry_run] Merging PR {pr_num} via GitHub API with {data}")
        return ""
    headers = {"Accept": "application/vnd.github.v3+json"}
    # Not retried on a 5xx: if GitHub did merge the PR, a second attempt is refused
    # and would report a landed PR as failed.
    resp = gh_fetch_url(url, headers=headers, data=data, method="PUT", reader=json.load)
    return cast(str, resp["sha"])


def gh_delete_comment(org: str, repo: str, comment_id: int) -> None:
    url = f"{GITHUB_API_URL}/repos/{org}/{repo}/issues/comments/{comment_id}"
    gh_fetch_url(url, method="DELETE", reader=lambda x: x.read())


def gh_fetch_merge_base(org: str, repo: str, base: str, head: str) -> str:
    merge_base = ""
    # Get the merge base using the GitHub REST API. This is the same as using
    # git merge-base without the need to have git. The API doc can be found at
    # https://docs.github.com/en/rest/commits/commits?apiVersion=2022-11-28#compare-two-commits
    try:
        json_data = gh_fetch_url(
            f"{GITHUB_API_URL}/repos/{org}/{repo}/compare/{base}...{head}",
            headers={"Accept": "application/vnd.github.v3+json"},
            reader=json.load,
        )
        if json_data:
            merge_base = json_data.get("merge_base_commit", {}).get("sha", "")
        else:
            warnings.warn(
                f"Failed to get merge base for {base}...{head}: Empty response"
            )
    except Exception as error:
        warnings.warn(f"Failed to get merge base for {base}...{head}: {error}")

    return merge_base


def gh_update_pr_state(org: str, repo: str, pr_num: int, state: str = "open") -> None:
    url = f"{GITHUB_API_URL}/repos/{org}/{repo}/pulls/{pr_num}"
    try:
        gh_fetch_url(
            url, method="PATCH", data={"state": state}, retry_server_errors=True
        )
    except HTTPError as err:
        # When trying to open the pull request, error 422 means that the branch
        # has been deleted and the API couldn't re-open it
        if err.code == 422 and state == "open":
            warnings.warn(
                f"Failed to open {pr_num} because its head branch has been deleted: {err}"
            )
        else:
            raise


def gh_query_issues_by_labels(
    org: str, repo: str, labels: list[str], state: str = "open"
) -> list[dict[str, Any]]:
    url = f"{GITHUB_API_URL}/repos/{org}/{repo}/issues"
    return gh_fetch_json(
        url, method="GET", params={"labels": ",".join(labels), "state": state}
    )
