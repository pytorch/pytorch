# Reviewing agent sandbox manifests under `.github/agent-sandbox`

Each YAML file here is a manifest pinned under a pytorch/ci-infra delegation:
a workflow's model step runs in the OSDC agent sandbox
(`osdc/modules/agent-sandbox`) under it. The sandbox's harness and dispatcher
enforce what this repo's other AI workflows set in their own arguments. The
facts below are for the claude-code harness in pytorch/ci-infra's main; those
still in review there are marked TODO. This guide waives only the checks listed
under "Already enforced"; every other CI/CD and workflow-security check still
applies.

## Already enforced: don't ask for it

- **Settings and checkout config:** the harness always passes
  `--setting-sources user` ([claude_harness.py][harness]) and runs Claude
  from an empty `/workspace/run`, so nothing in the checkout at
  `/workspace/repo` (`CLAUDE.md`, `.claude/`, `.mcp.json`) is loaded
  ([sandbox.py][repo-dir]).
- **MCP config:** the harness adds its own `--mcp-config` with
  `--strict-mcp-config` when the manifest grants `mcp_services`. The
  dispatcher refuses the flags in [`DENIED_FLAGS`][denied], among them
  `--settings`, `--setting-sources`, `--mcp-config`, `--strict-mcp-config`
  and `--model`, in any `harness_args`, the manifest's or the caller's.
- **Credentials:** the task pod holds none: they live in the sandbox's
  proxies ([README][creds]), and task pods mount no service account token
  ([admission policy][admission]). Bedrock goes
  through the sandbox's signing proxy, and GitHub through its MCP gateway
  with a read-only GitHub App token, held to the grant's repositories (TODO:
  WIP in pytorch/ci-infra#1328). `Read` denies for `/proc` or `~/.aws` are not
  needed, and a symlink in the checkout to `/proc` or elsewhere has no secret
  to expose.
- **Which manifest runs:** the dispatcher reads it at the calling workflow's
  commit ([authorize.py][sha]). `issue_comment` and `schedule` runs use main's;
  `workflow_dispatch` runs use the branch's commit, which only a writer can
  choose, and a writer's dispatch from a branch is how a manifest change is
  tested; `pytorch-pinned` refuses a run on a `ciflow/*` tag (TODO: WIP in
  pytorch/ci-infra#1338). `push` runs use the pushed commit, and here
  pytorchbot pushes `ciflow/*` tags at PR-authored commits, so a `push` trigger
  runs untrusted manifest content; `pytorch-pinned` admits only `issue_comment`
  and `workflow_dispatch` (TODO: WIP in pytorch/ci-infra#1325). A delegation
  cannot admit `pull_request` ([`DELEGATION_TRIGGERS`][triggers]). Removing a
  main-only `environment:` from a job that moved to the sandbox is not a
  regression: it gated the Bedrock role, which the job no longer assumes, and
  the dispatcher authorizes the job's OIDC token by repository, trigger and
  workflow, not by environment.
- **Action inputs:** the pinned action's `manifest` names the pinned
  manifest; `repo` and `ref` choose the checkout and never change which
  manifest is read ([action.yml][action]).

## What deserves scrutiny

- Removing an entry from `--disallowedTools`, especially `Bash` or `Agent`.
- Widening `--allowedTools`, which pre-approves tools.
- Removing `--json-schema` or `--effort`, or raising limits such as
  `--max-turns`, `input_files` or `deadline_seconds`.
- New `mcp_services` repositories or toolsets.
- New callers or reach: `clients.repos`, `clients.workflows`,
  `clients.triggers` (above all `push`),
  `sandbox.repos` or `model.id`.
- Another `sandbox.harness`: the facts above are for claude-code.
- A workflow passing tools or limits in the action's `harness-args` instead
  of the manifest's `harness_args`.

[harness]: https://github.com/pytorch/ci-infra/blob/main/osdc/modules/agent-sandbox/agent/claude_harness.py
[repo-dir]: https://github.com/pytorch/ci-infra/blob/main/osdc/modules/agent-sandbox/agent/sandbox.py
[denied]: https://github.com/pytorch/ci-infra/blob/main/osdc/modules/agent-sandbox/dispatcher/harness.py
[creds]: https://github.com/pytorch/ci-infra/blob/main/osdc/modules/agent-sandbox/README.md
[admission]: https://github.com/pytorch/ci-infra/blob/main/osdc/modules/agent-sandbox/kubernetes/base/admissionpolicy.yaml
[sha]: https://github.com/pytorch/ci-infra/blob/main/osdc/modules/agent-sandbox/dispatcher/authorize.py
[triggers]: https://github.com/pytorch/ci-infra/blob/main/osdc/modules/agent-sandbox/dispatcher/manifest.py
[action]: https://github.com/pytorch/ci-infra/blob/main/osdc/modules/agent-sandbox/action/action.yml
