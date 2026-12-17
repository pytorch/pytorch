# Auto PR Triage

Auto PR Triage runs on every non-draft pull request when it is opened,
reopened, marked ready for review, or pushed to, and when `bot-retriage` is
added. Intake decides whether a pull request takes no action, is marked as
missing an actionable issue, or is routed to reviewers; ownership analysis
combines deterministic codepath rules with LLM-suggested semantic owners;
planning turns both into one plan, which live mode applies. The code and its
docstrings describe how each stage works. This
file keeps only what the code cannot show: goals, accepted tradeoffs, the
reasons behind some rules, and operating notes.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false}}}%%
flowchart TD
    ready["Open, non-draft PR targeting main<br/>without “no automated triage”"] --> own("Ownership analysis<br/>OWNERSHIP.yaml codepath owners, semantic owners, bypass intake")
    own --> intake(Intake)
    intake -- "fails policy, not triaged before" --> missing["Missing actionable issue<br/>“triaged”, “bot-triaged”, “missing actionable issue”"]
    intake -- "fails policy, on a workflow rerun, already triaged,<br/>or with a too uncertain bypass claim" --> open["Kept open<br/>no labels"]
    intake -- "fails policy, LLM failed" --> incomplete["Incomplete<br/>“bot-triage-error”"]
    intake -- "passes policy" --> plan(Planning)
    plan -- "owner other than the author,<br/>an owner or handoff reviewer assigned" --> triaged["Triaged<br/>“triaged”, “bot-triaged”, reviewers requested or already assigned"]
    plan -- "owner other than the author,<br/>no owner or handoff reviewer assigned" --> open
    plan -- "no owner other than the author,<br/>handoff reviewer engaged" --> triaged
    plan -- "no owner other than the author,<br/>no handoff reviewer" --> open
    plan -- "LLM failed, a team owner has no reviewer, or<br/>reviewer state is unreadable with an owner" --> incomplete
    open --> manual(Manual triage) --> triaged
    incomplete --> manual
    classDef state fill:#f3f4f6,stroke:#6b7280,color:#000
    classDef aiproc fill:#dbeafe,stroke:#2563eb,color:#000
    classDef humanproc fill:#fef3c7,stroke:#d97706,color:#000
    class ready,missing,open,triaged,incomplete state
    class own,intake,plan aiproc
    class manual humanproc
```

Rectangles are states. Rounded boxes are processes: blue for automated ones
and orange for human ones. When several edges apply, Incomplete wins over the
other outcomes, and Kept open wins over Missing actionable issue.

- **Runs** when a PR is opened, reopened, marked ready for review, or pushed
  to, or when `bot-retriage` is added. Every run plans against what earlier
  runs and people did: codepath owners are requested on every outcome above,
  even when the PR fails policy; nobody ever requested on the PR is asked
  again; a triaged PR is never marked; and a marked PR that now passes policy
  loses the mark (with its `triaged` and `bot-triaged`, unless this run triages
  it).
- **Passes policy**: it closes a same-repository issue marked `actionable`, the
  author has triage+ permission, a triage+ maintainer took deliberate action on
  it, it says "Supported by @login" for a triage+ maintainer, it says "Part of
  #N" for an `actionable` issue, or a team's bypass intake criteria matched.
- **Owners** are `OWNERSHIP.yaml` codepath matches plus LLM-suggested semantic
  owners. A team owner ID is resolved through
  `.github/auto-pr-triage/team_members.json`. A roster member already covering
  the PR (a codepath owner this run requests, or a submitted, pending or
  previously requested reviewer) satisfies it; otherwise a member is picked at
  random, seeded by the PR.
- **Handoff reviewer**: see "An assigned owner other than the author is
  enough to triage" below.

## Goals and non-goals

The design aims to:

- apply a deterministic intake policy;
- preserve codepath ownership as the review baseline while adding semantic
  ownership;
- select configured reviewers while reusing review coverage that already
  exists;
- produce an exact, inspectable plan in the read-only job, whether or not live
  mode applies it; and
- run the same code in different repositories using their checked-in
  configuration.

It does not aim to:

- judge whether a pull request is correct, useful, or ready to merge;
- eliminate human triage when no owner is found or nobody can be assigned;
- provide a transactional view of GitHub state or automatically reconcile every
  change that occurs after analysis;
- guarantee perfect semantic assignments or a perfectly even reviewer load; or
- create required labels or ownership configuration automatically.

## Design principles

- **Separate intake from ownership.** Repository policy determines whether a
  pull request proceeds to routing; ownership analysis determines who should
  review it.
- **Keep ownership additive.** Semantic ownership supplements rather than
  replaces codepath ownership.
- **Plan once, then apply.** Analyze reads pull-request, ownership, and reviewer
  state once and plans the exact effects; apply only executes a validated plan.
- **Plan against what already happened.** Each push runs again, and a run only
  adds requests and labels, apart from removing the `missing actionable issue`
  mark once a PR meets policy. So a run never asks anyone who was ever requested
  on the PR (a removed request stays removed), and never marks a triaged PR as
  missing an actionable issue.
- **Leave uncertainty for people.** Missing information cannot mark a PR as
  missing an actionable issue, and incomplete routing is reported for human
  follow-up.
- **Keep writes out of shadow.** Shadow and live compute the same plan; shadow
  never runs a job that can write to GitHub.

## Accepted stale-result risk

Auto PR Triage intentionally does not close races by re-reading mutable GitHub
state. Intake, ownership analysis, and planning each read once, and apply
executes the plan without further reads, so separate calls can observe
different moments and later changes are ignored for that run.

This is a deliberate complexity and availability tradeoff, not a missing
security check. A run can make a stale but bounded mutation: request a
configured reviewer, or add one of the bot's own labels, such as marking a PR
as missing an actionable issue after it gained one. These effects are accepted
because maintainers can remove review requests and labels or rerun the
workflow, and the labels and artifacts make every action visible. Security
review should judge whether the mutation set stays bounded rather than expect
transactional consistency across jobs. Do not "fix" the staleness by adding
uncoordinated race-closing reads to apply.

## Security model

- `pull_request_target` runs only workflow and action code from the default
  branch, whatever the PR's base, and the PR head is fetched as data, never
  checked out or run.
- The LLM has no GitHub token and no file, shell, web, MCP, plugin, or subagent
  capability; its Bedrock session can only invoke the model.
- The write-capable job runs only in live mode and receives only the bounded
  `ActionPlan`. Rationale and diff evidence stay in the analyze job as log
  provenance and never choose reviewers, labels, or effects.
- User-controlled text never becomes a shell argument, label, or comment.
  Issue numbers and logins parsed from the PR body reach read-only API paths
  and the supporter request only after pattern validation.
- New reviewer requests come from trusted configuration, a verified supporter
  claim, or the actor who applied `actionable` to an admitting issue; the last
  two must have current triage-or-higher access.
- LLM output can keep a PR from being marked as missing an actionable issue,
  through a bypass match, but can never cause the mark. A prompt injection in the PR text can at worst keep a PR open and route it to
  a team that configured `bypass_intake_criteria`, bounded to that team's
  roster. Bypass claims need the same verified diff evidence as any owner, and
  only teams that opt in are exposed.
- Structural checks cannot prove the LLM's judgment correct: an LLM error or
  injection can omit a legitimate additional owner or suggest an unnecessary
  configured one. Live effects stay bounded to configured reviewers and the
  bot's labels; the only labels a plan can remove are the mark's own
  (`missing actionable issue`, with `triaged` and `bot-triaged`), and only from
  an admitted PR; no plan can close a PR or post a comment.

## Why some rules are the way they are

- **Linked issue timelines do not count as maintainer activity.** Maintainers
  label and comment on most issues during triage, so that activity would admit
  any PR that merely mentions a triaged issue. Only the PR's own timeline is
  read.
- **Label changes are not maintainer activity.** Labeling is how PRs are
  routed and how this workflow records its outcome, so a maintainer removing
  `bot-triage-error` to rerun, or applying `missing actionable issue`, would
  otherwise admit the PR it was deciding against.
- **Deployments are passive timeline events.** GitHub attributes a deployment
  to whoever triggered the workflow run, including this workflow's own
  environment-gated job, so it says nothing about deliberate maintainer action.
- **An assigned owner other than the author is enough to triage.** Once a
  codepath or semantic owner other than the author is found and an owner or
  handoff reviewer other than the author is assigned (requested by the run,
  or already pending or reviewing), the PR is triaged even if some concerns
  have no owner; the assigned reviewers pull in others for them, and the
  run's step summary lists them. This accepts that a path match can come from
  an incidental edit, leaving the main concern to a reviewer who has to
  redirect it. Owners alone are not enough: if no owner can be requested
  (each was requested before, perhaps removing themselves since, or lacks push
  access) and no other owner or handoff reviewer is assigned, the PR is kept
  open for a human, since a triaged PR is not looked at again.
  Unrelated review activity, such as a bot's review, does not count. When no
  owner other than the author is found, the PR is triaged only if a handoff
  reviewer other than the author is engaged: a verified supporter, a
  maintainer who labeled an `actionable` issue the PR closes or is "Part of",
  or a triage+ reviewer whom another triage+ maintainer, not the author,
  requested.
- **Every pull request is triaged; no label authorizes a run.** Opening,
  reopening, marking ready, or pushing to a pull request starts a run, so anyone
  who opens a pull request can start one. Each run makes at most one LLM call
  and its effects stay bounded. Removing a label does not cancel a run that has
  started.
- **Every push runs again.** Ownership follows the diff, so a push that touches
  new files can need new owners. Runs on one PR never overlap, and each plans
  against the labels and reviewers the previous one left, so repeating a run
  changes nothing.
- **Once a PR meets policy, the mark is removed.** The mark answers the PR as
  it was, and an author who links an actionable issue later gets reviewers like
  any admitted PR. The mark also added `triaged` and `bot-triaged`; unless the
  run triages the PR, those go too, so an admitted PR nobody was routed to
  doesn't look triaged and can be marked again if it stops meeting policy. A
  triaged PR is never marked later, and a failure on any run still adds
  `bot-triage-error`.

## Codepath owners come from OWNERSHIP.yaml

GitHub doesn't send its own CODEOWNERS review requests: `CODEOWNERS` is generated
from `OWNERSHIP.yaml` into `scripts/codeowners/CODEOWNERS`, outside the paths
GitHub reads. Planning requests codepath owners instead, on every run and
whether or not the PR is admitted, as GitHub's native requests did: everyone on
the path's last matching rule, except the author, owners without push access,
and anyone pending, who has reviewed, or who was ever requested on the PR. It
reads the rules from `OWNERSHIP.yaml` in the generated file's order
(`ordered_groups` in `generate_codeowners.py`), so both agree on which rule
matches a path last. Requests go to user logins only, not teams or emails, so
`OWNERSHIP.yaml` allows only user logins.

The same rules tell the LLM which changed files are already owned, and in
planning a team whose roster member is a requested codepath owner needs no
roster pick. The explanation reports each codepath owner's state: requested by
this run, already pending, reviewed, requested before, without push access, or
not requested because reviewer state couldn't be read.

Planning triages a PR with owners only once someone is assigned: an owner or
handoff reviewer requested by this run, already pending, or already reviewing.
An owner who was requested before (perhaps removing themselves since) or lacks
push access is not requested and does not count as assigned, so a PR whose
owners are all like that stays open for a human. Unreadable reviewer state
never triages a PR with owners: the plan is incomplete, or fails outright when
there are supporters or actionable labelers to filter.

## Operating notes

- **Prerequisites.** The default branch needs the workflow and composite action,
  `OWNERSHIP.yaml`, the two files in `.github/auto-pr-triage/`, and the
  `bot-retriage`, `actionable`, `triaged`, `bot-triaged`, `bot-triage-error`,
  and `missing actionable issue` labels. The workflow does not create labels.
  The analyze job reads through the triage GitHub App: install it on the
  repository and add `TRIAGE_APP_ID` and `TRIAGE_APP_PRIVATE_KEY` to the
  `bedrock` environment. If minting its token fails, the job falls back to
  `GITHUB_TOKEN`. The apply and record-error jobs write through the separate
  `pytorch-triage-apply` App, whose `TRIAGE_APPLY_APP_ID` and
  `TRIAGE_APPLY_APP_PRIVATE_KEY` live only in the main-only `triage-apply`
  environment, so the model-facing analyze job never holds a write-capable key.
  They also fall back to `GITHUB_TOKEN` if minting fails.
- **Shadow mode** makes no changes, so every run plans as if earlier runs hadn't
  happened. Labels such as `bot-shadow-close` and `bot-shadow-triaged` from
  earlier shadow runs mean nothing to planning.
- **Rerunning.** The next push runs Auto PR Triage again. To run it without a
  push, for example after the description gains an issue link, comment
  `@pytorchbot triage` or add (or remove and re-add) `bot-retriage`; every
  `bot-retriage` label event starts a new run. Rerunning all jobs of an earlier
  run also works, but rerunning only the apply job is rejected because its plan
  may be stale. A rerun of the same workflow run never marks a PR as missing an
  actionable issue: only its first attempt can, and a rerun leaves an unadmitted
  PR for a human. `bot-triage-error` stays until someone removes it; removing it
  isn't needed for the next run.
- **PRs left by the removed `routed_untriaged` decision** have no outcome
  label; their next push, or `bot-retriage`, applies the current rules.
- **Opting out.** A PR labeled `no automated triage` is left as is: a run that
  starts while the label is present is a no-op, including codepath owner
  requests, and the PR stays in the manual triage queue. Adding the label
  mid-run does not cancel that run. Once the label is removed, the next push
  runs Auto PR Triage again.
- **Failures in shadow mode** are visible only as a failed workflow run and its
  artifacts. In live mode the error-reporting job adds `bot-triage-error` on a
  best-effort basis.
