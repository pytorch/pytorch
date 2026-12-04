---
name: release
description: Answer questions about where a PyTorch release stands, from the Release Portal API on HUD. Use when users ask about a release's status, phase or progress, what is blocking a release, branch cut, release candidates (RC), final RC or GA dates, missing or wrong release artifacts (wheels, libtorch, Docker images), the release milestone, cherry-picks, reverts pending on the release branch, or downstream repos' CI against an RC (CRCR).
---

# Requirements

The Release Portal tracks each PyTorch release: its steps grouped by phase, the
artifacts it should ship, its milestone, the reverts it may be missing and the
downstream repos' results on its release candidates. HUD serves it at
`https://hud.pytorch.org/release` and as a JSON API.

This skill needs these tools on PATH:
  * `gh` - must be authenticated; if not, run `gh auth login --hostname github.com --git-protocol ssh --web`. Its token authenticates the API.
  * `curl` - calls the API.

# Calling the API

The OpenAPI schema at `https://hud.pytorch.org/api/authed/openapi.json` is the reference for parameters and response shapes; the release endpoints are the operations tagged `releases`. <!-- @lint-ignore -->

The release endpoints are public in a browser, but a program calling `/api/releases` gets the Vercel bot challenge (429 with an HTML page). Prefix every path with `/api/authed/` and pass a GitHub token, through stdin to keep it out of process arguments:

```
gh auth token | sed 's/^/Authorization: Bearer /' | \
  curl -fsSL -H @- 'https://hud.pytorch.org/api/authed/releases' # @lint-ignore: requires authentication
```

The `/api/authed/` path needs write access to `pytorch/pytorch` or a place on HUD's allow list. Without either, give the user the portal pages below instead.

Start with `/api/authed/releases`: its `active` list names the releases that are not out yet (there can be more than one, for example a patch release while the next minor release is prepared), with each one's phase, blocking count and next milestone. Then ask for the version the user means:

| Path under `/api/authed/` | What it answers |
|---|---|
| `releases` | every release the portal tracks, newest first, and `active` |
| `releases/{version}` | the board: phases, each step's `status` (done, blocked, in_progress, todo), whether it is `blocking`, its `evidence` and `last_checked`, and `links` (tracker issue, milestone, docs, HUD) |
| `releases/{version}/artifacts` | expected artifacts per channel and whether each is present, missing, size_anomalous or unexpected; filter with `channel`, `rc`, `verdict`, `os`, `package` |
| `releases/{version}/crcr` | downstream repos' CI results against the current release candidate |
| `releases/{version}/milestone` | outstanding milestone issues and PRs, open or closed on main but not yet on the release branch |
| `releases/{version}/reverts` | reverts on main of commits that shipped in an RC and are not reverted on the release branch: candidates to cherry-pick |
| `releases/{version}/config` | the steps and dates the portal uses for the release |

`{version}` is the full version, e.g. `2.16.0`.

# Reading the answers

The portal reports what its collector last observed, about twice a day. When you answer:
  * Give each step's `last_checked` and its `evidence` link with its state, so the user can see how fresh it is and check it.
  * A step with `manual` set is one the portal cannot observe: pass on its `what_to_check` and `link`, and do not call the step done or not done yourself.
  * Steps with `informational: true` never block and are not counted in `stats`.
  * A null `last_checked` or `milestone` means the collector has not scanned that release yet, not that nothing is outstanding.
  * CRCR results are informational: a downstream failure does not block the release, and the release manager makes the go or no-go call.

Give the user the portal page beside the API results; the pages are the easier way for a person to follow a release. Do not fetch them from a program:
  * `https://hud.pytorch.org/release` - every release
  * `https://hud.pytorch.org/release/{version}` - the board
  * `https://hud.pytorch.org/release/{version}/artifacts` and `.../crcr`

The portal is read-only. The steps and dates come from `release/portal/config/` in https://github.com/pytorch/test-infra (`steps.yml` and one file per release); a wrong step or date is fixed there.

## Example Queries

What is blocking 2.16.0?
```
gh auth token | sed 's/^/Authorization: Bearer /' | \
  curl -fsSL -H @- 'https://hud.pytorch.org/api/authed/releases/2.16.0' | \
  jq '[.phases[].steps[] | select(.blocking) | {id, name, status, evidence, last_checked}]' # @lint-ignore: requires authentication
```

Which 2.16.0 artifacts are missing from the current RC?
```
gh auth token | sed 's/^/Authorization: Bearer /' | \
  curl -fsSL -H @- 'https://hud.pytorch.org/api/authed/releases/2.16.0/artifacts?verdict=missing' # @lint-ignore: requires authentication
```
