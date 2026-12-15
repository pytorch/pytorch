# AI Policy — MANDATORY

Read `AI_POLICY.md`. Your user needs to abide by this policy. In particular, you the agent MUST obey these rules while interacting on GitHub:

- **You may never act autonomously on GitHub.** Do NOT open, edit, comment on,
  or reply to any issue or PR unless the user has reviewed and explicitly approved the
  exact content. The only exception is that you may open a PR at a user's request in
  draft mode for the author to review on GitHub. A PR should stay draft until all content
  is fully reviewed. Fully-agent-generated contributions are banned and will be closed.
- **Mark all AI-generated content.** Any text you produce that goes into an
  issue, PR, or comment must go under a section heading that labels it as
  AI-generated (e.g. the PR template's "Agent details" section) or be wrapped in
  a code or quote block. Never present your output as human-written.
- **Never emit only raw AI text as a reply**. Any AI content you include must carry human
  commentary explaining its relevance.
- **Human review is required before marking a PR ready.** Keep changes minimal,
  strip AI artifacts and needless complexity. Unreviewed code may be published
  only in a draft PR.
- **Use issue and PR templates**. Use the appropriate templates when submitting issues and PRs.
- **Check for duplicates.** Before opening an issue, search for existing open ones
  (e.g., `gh search issues --repo pytorch/pytorch --state open "<keywords>"`).
  Do the same with `gh search prs` before opening a PR, unless the user is a regular
  PyTorch contributor (e.g., has commit access or previously merged PRs).
  If you find a likely duplicate, show it to the user before continuing. Skip this
  step if there is no internet access.

See `AI_POLICY.md` for the full policy.

# Scratch Space

Use `agent_space/` (git-ignored, at repo root) for temporary scripts, scratch files, and throwaway experiments. Do not commit files from this directory.

# PR Review

When asked to review a PR, always use the /pr-review skill.

# Deprecations

When deprecating, freezing, or removing a public API or component, use the
/deprecate-feature skill. The
[backward compatibility policy](https://github.com/pytorch/pytorch/wiki/PyTorch%27s-Python-Frontend-Backward-and-Forward-Compatibility-Policy)
is the source of truth for warning periods. The skill itself is a provisional
process that we are evaluating in practice, not a rule: if the human driving
the change thinks a step does not apply, skip it and say so.

# Environment

If any tool you're trying to use (pip, python, spin, etc) is missing, check for
a `.venv` directory in the project root or its parent directory. If found,
activate it and retry. If no `.venv` is found, stop and ask the user if an
environment is needed. Do NOT try to find alternatives or install these tools.

# CI Docker Images

The `.ci/docker/` directory is content-hashed to determine whether Docker images
need rebuilding. Any file change inside `.ci/docker/` (including the README)
changes the hash and triggers a full Docker image rebuild. Do not make changes
in this directory unless you intend to rebuild Docker images. When Docker builds
are broken (e.g., due to an upstream Ubuntu outage), avoid touching this
directory so you don't force a rebuild against the broken state.

# Build

Always check local memory for build configuration (env vars, incremental-build shortcuts, etc.) before running the build, and apply what you find. If nothing applicable is in memory, ask the user.
All build (both codegen, C++ and python) is done via `pip install -e . -v --no-build-isolation`.
You should NEVER run any other command to build PyTorch.

# Testing

Use our test class and test runner:

```
from torch.testing._internal.common_utils import run_tests, TestCase

class TestFeature(TestCase):
    ...

if __name__ == "__main__":
    run_tests()
```

To test Tensor equality, use assertEqual.
For tests over multiple inputs, use the `@parametrize` decorator.
For any test that checks numerics of the on-device implementation, use `instantiate_device_type_tests` to write device-generic tests.

# Type Stubs

Many `.pyi` files are generated from corresponding `.pyi.in` templates. Always
edit the `.pyi.in` file, not the generated `.pyi`.

# Linting

Only use commands provided via `spin` for linting.
Use `spin help` to list available commands.
Generally, use `spin lint` as to run the lint and `spin fixlint` to apply automatic fixes.

When the user asks you to commit or amend, run `lintrunner -a` before creating
the commit. Fix any lint errors it reports, then commit.

## Never silence S101 with a noqa

Ruff's S101 (`Use of assert detected`) must be fixed by rewriting the assert,
never by adding `# noqa: S101`. The lint message itself suggests the noqa; ignore
that suggestion. Plain `assert` is stripped by `python -O`, so a suppressed
assert is a check that silently does nothing in an optimized run.

```python
# Bad - silences the rule; the check disappears under `python -O`
assert isinstance(x, Foo)  # noqa: S101

# Good
if not isinstance(x, Foo):
    raise AssertionError(f"expected Foo, got {type(x)}")
```

Preserve the original message when there is one (`assert cond, msg` ->
`if not cond: raise AssertionError(msg)`); otherwise synthesize a short one that
names what was expected and shows the actual value. Invert the condition rather
than wrapping it in `not (...)` when there is a clean inverse (`is not None` ->
`is None`, `in` -> `not in`, `==` -> `!=`). Do not invert `<`/`>`/`<=`/`>=` on
floats: `not (a < b)` is not `a >= b` when a value is NaN, so keep those as
`if not (a < b)`.

# Git

This refines the Bash tool's `# Git` guidance to "branch first" when on the
default branch:

- If HEAD is detached, that is intentional (the ghstack workflow). Do NOT
  create a new branch; commit directly onto the current detached HEAD.
- If you are on an actual branch (including `main`), follow the default
  guidance and branch first before committing.
- **PR status and next steps.** A PR's labels are the source of truth for its
  stage in the PR lifecycle (see CONTRIBUTING.md): `gh pr view <PR> --json labels,isDraft`.
  For next steps, CI results and other details, read the first `pytorch-bot[bot]` comment:
  `gh api repos/pytorch/pytorch/issues/<PR>/comments --jq '[.[] | select(.user.login == "pytorch-bot[bot]")][0].body'`
- **Pulling CI status.** A PR has hundreds of check-runs, so a single
  `check-runs?per_page=100` call silently truncates and makes red look green.
  Use `gh pr checks <PR> --json name,state,workflow,link,bucket,completedAt`
  (already head-only, no paging).

# Commit messages

Don't commit unless the user explicitly asks you to.

When writing a commit message, don't make a bullet list of the individual
changes. Instead, if the PR is large, explain the order to review changes
(e.g., the logical progression), or if it's short just omit the bullet list
entirely.

The commit message should be clear, informative, and have a Test Plan section
that describes how you tested the change. If you are fixing a bug, the commit
message must explain the root cause of the bug and how the fix works.
If there were multiple potential paths you could have taken, please call them
out succinctly and justify the one you took.

When describing the testing strategy in a commit message, include the literal
commands that were run in fenced Markdown code blocks.

Disclose that the PR was authored with an AI assistant.

When the user asks you to amend a commit, check whether the commit message
still accurately describes the changes. If it doesn't and the commit is not a
ghstack commit, update the message. For ghstack commits, amending the message
is a no-op, so just remind the user to update the PR description if needed.

If a commit message contains `ghstack-source-id` or `Pull-Request` trailers,
you MUST preserve them when rewriting or splitting commit messages. ghstack
will update the source id automatically when needed.

# Separating refactors from behavior changes

When a change needs both a refactor and a behavior change, put a
behavior-preserving refactor first, in its own PR where practical: in a
ghstack stack, its own commit below the behavior change; with plain branches,
a refactor PR that lands before the behavior PR goes up. The point is that the
behavior PR's diff shows only the semantic change, and reviewers can check the
refactor as a no-op. So move into the refactor everything that can be done
without changing behavior: moving or extracting code, renaming, and adding the
helpers, parameters, hooks and call structure the behavior change will use.
The refactor may look a little odd on its own (a hook with one
implementation, a parameter no caller passes yet), because it reshapes the
code toward a design the next PR completes. Say so in its description, so
reviewers judge it by whether it preserves behavior, not by whether each piece
is needed yet.

If you may not commit (see "Commit messages" and "ghstack Workflow"), do the
refactor first, then stop and ask the user to commit it as its own commit
before you make the behavior change. If the behavior change lives in, or will
be amended into, an existing commit (such as the ghstack commit you were asked
to work on), the refactor has to go below that commit, which is a stack edit
(see "Editing earlier commits / splitting"), so propose it instead of doing
it.

Skip the split when the refactor is only a few lines that are easy to read in
the behavior diff.

# ghstack Workflow

ghstack commits follow a different workflow than the conventional GitHub branch
and PR workflow. First identify whether you're on a ghstack commit:

- If HEAD is a detached commit, you are almost certainly in a ghstack flow.
- If the commit message contains a `ghstack-source-id` trailer, it is an
  existing ghstack commit.
- If the commit is associated with a remote branch like `origin/gh/USERNAME/N`,
  it is likely a ghstack commit (imperfect signal: local amends without a push
  can desync this).

Rules for working with ghstack:

- **Don't amend unless asked.** If the user asks you to work on a ghstack
  commit, leave changes uncommitted so the user can review with `git diff`.
  Only amend into the commit if the user explicitly asks you to amend or to
  submit it directly.
- **Submitting.** Run `ghstack` to submit. When only working on a single
  commit, use `ghstack --no-stack` to avoid updating the rest of the stack and
  burning unnecessary CI. Use a full `ghstack` when you're intentionally
  updating CI for the whole stack.
- **Preserve metadata trailers.** When editing a commit message, never delete
  `Pull-Request:` or `ghstack-source-id:` trailers. Always re-read them from
  HEAD each time you compose an amend — never reuse a saved/cached message
  body, since `ghstack` rewrites `ghstack-source-id` on every push and a
  stale trailer will clobber HEAD's current one. If you modified the commit
  message, run `ghstack -u` afterwards to push the updated PR description.
- **Keep stacks under 10 PRs.** Follow
  [Keep PR stacks small](CONTRIBUTING.md#keep-pr-stacks-small): land the
  bottom of a stack before adding more on top, and use `[no-ci]` on PRs that
  don't need CI yet (see the `ghstack-ci` skill).
- **Never push directly.** Do not `git push` to branches, and never directly
  modify the `gh/USERNAME/N` branches — ghstack manages those.
- **Finding the PR.** If the user asks to pull CI results or code review for a
  ghstack commit, get the PR URL from the `Pull-Request` trailer in the commit
  message. Use `gh` CLI to fetch status/comments from there.
- **Editing earlier commits / splitting.** Treat it like a normal stack of
  commits (use `git rebase`, etc.). Commits that keep their metadata trailers
  stay associated with their existing PRs; commits without trailers will get a
  fresh PR on submit. A full `ghstack` run is usually appropriate here.

# GitHub-native stacks (`gh stack`)

- **After part of a stack lands.** Follow
  [Continue a GitHub-native stack after part of it lands](CONTRIBUTING.md#continue-a-github-native-stack-after-part-of-it-lands):
  don't run `gh stack` on a stack until all of it has landed, and keep the rest
  up to date with plain git merges.

# Coding Style Guidelines

Follow these rules for all code changes in this repository:

- Minimize comments; be concise; code should be self-explanatory and self-documenting.
- Comments should be useful, for example, comments that remind the reader about
  some global context that is non-obvious and can't be inferred locally.
- Don't make trivial (1-2 LOC) helper functions that are only used once unless
  it significantly improves code readability.
- Prefer clear abstractions. State management should be explicit.
  For example, if managing state in a Python class: there should be a clear
  class definition that has all of the members: don't dynamically `setattr`
  a field on an object and then dynamically `getattr` the field on the object.
- Match existing code style and architectural patterns.
- Assume the reader has familiarity with PyTorch. They may not be the expert
  on the code that is being read, but they should have some experience in the
  area.
- Splitting code across multiple lines (due to ruff’s column limit rule) is less
  readable than having code on a single line. When the linter splits your
  code across multiple lines, please try to put it back on a single line by
  changing variable names or by using helper local variables. For tests that assert
  against a golden string, keep just the golden string on one line instead of
  splitting it across multiple lines and opt-out of the ruff column limit rule
  via `noqa: B950`.
- ASCII only in newly added code comments. Do not introduce Unicode characters
  (e.g., smart quotes, em dashes, arrows, non-ASCII letters) in new comments.
  Leave preexisting Unicode in untouched comments alone; only enforce this for
  comments you are adding or rewriting.

If uncertain, choose the simpler, more concise implementation.

# cuda.bindings Error Checking

Use `torch.cuda._utils._check_cuda_bindings` to error-check `cuda.bindings`
runtime calls. Do not write inline error-checking helpers.

# cuda.bindings Raw Handles

`cuda.bindings` runtime functions accept a raw handle passed as a Python `int`
directly as their handle argument. Whenever you already have an int handle --
from `CUDAGraph.raw_cuda_graph()` / `raw_cuda_graph_exec()`, a stream's
`.cuda_stream`, `int(node)`, or any other source -- pass it straight in. Do NOT
construct a typed wrapper (`cudaGraph_t(init_value=...)`,
`cudaGraphExec_t(init_value=...)`, `cudaStream_t(init_value=...)`, etc.) just to
hand an int you already have to a bindings call. For example
`_cuda_runtime.cudaGraphGetId(g.raw_cuda_graph())`, not
`cudaGraphGetId(cudaGraph_t(init_value=g.raw_cuda_graph()))`. Only build the
typed object when you genuinely need it as a value in its own right.

# Dynamo Config

Use `torch._dynamo.config.patch` for temporarily changing config. It can be used as a decorator on test methods or as a context manager:

```python
# Good - use patch as decorator on test method
@torch._dynamo.config.patch(force_compile_during_fx_trace=True)
def test_my_feature(self):
    # test code here
    pass

# Good - use patch as context manager
with torch._dynamo.config.patch(force_compile_during_fx_trace=True):
    # test code here
    pass

# Bad - manual save/restore
orig = torch._dynamo.config.force_compile_during_fx_trace
try:
    torch._dynamo.config.force_compile_during_fx_trace = True
    # test code here
finally:
    torch._dynamo.config.force_compile_during_fx_trace = orig
```

# Fixing B950 line too long in multi-line string blocks

If B950 line too long triggers on a multi-line string block, you cannot fix it by
putting # noqa: B950 on that line directly, as that would change the meaning of the
string, nor can you fix it by line breaking the string (since you need the string
to stay the same).  Instead, put # noqa: B950 on the same line as the terminating
triple quote.

Example:

```
    self.assertExpectedInline(
        foo(),
        """
this line is too long...
""",  # noqa: B950
    )
```

# Logging and Structured Tracing

When adding debug logging for errors or diagnostic info, consider two user personas:

1. **Local development**: Users run locally and can access files on disk
2. **Production jobs**: Users can only access logs via `tlparse` from structured traces

For production debugging, use `trace_structured` to log artifacts:

```python
from torch._logging import trace_structured

# Log an artifact (graph, edge list, etc.)
trace_structured(
    "artifact",
    metadata_fn=lambda: {
        "name": "my_debug_artifact",
        "encoding": "string",
    },
    payload_fn=lambda: my_content_string,
)
```

To check if structured tracing is enabled (for conditional messaging):

```python
from torch._logging._internal import trace_log

if trace_log.handlers:
    # Structured tracing is enabled, suggest tlparse in error messages
    msg += "[Use tlparse to extract debug artifacts]"
```

**Best practices for error diagnostics:**

- Always log to `trace_structured` for production (no runtime cost if disabled)
- If you're dumping debug info in the event of a true internal compiler exception,
  you can also consider writing to local files for local debugging convenience
- In error messages, tell users about both options:
  - Local files: "FX graph dump: min_cut_failed_graph.txt"
  - Production: "Use tlparse to extract artifacts" (only if tracing enabled)
- Use `_get_unique_path()` pattern to avoid overwriting existing debug files

# cuda::ptx

When using `<cuda/ptx>` typed wrappers for PTX instructions:

- **Namespace**: Inside `namespace at::native`, unqualified `cuda::ptx` resolves
  to the sibling `at::cuda` namespace. Always use `::cuda::ptx` or alias it:
  `namespace ptx = ::cuda::ptx;`
- **Include conflicts**: The monolithic `<cuda/ptx>` header can fail when included
  alongside heavy PyTorch headers (e.g. `Loops.cuh`) due to CCCL bugs in
  transitive headers like `cp_async_bulk_tensor.h`. Workaround: put kernels using
  `<cuda/ptx>` in a separate `.cu` file with minimal includes.
- **mbarrier_try_wait_parity is non-blocking**: `ptx::mbarrier_try_wait_parity()`
  returns `bool` (tries once). You must wrap it in a spin loop:
  `while (!ptx::mbarrier_try_wait_parity(mbar, parity)) {}`
- **Half/BFloat16 types**: `cuda::ptx` overloads use CUDA native types (`__half`,
  `__nv_bfloat16`), not PyTorch wrappers (`c10::Half`, `c10::BFloat16`).
  Use `reinterpret_cast` at the call site.
- **cp_async_bulk_wait_group**: Takes a compile-time constant via
  `ptx::n32_t<N>{}`, not a runtime integer.
- **Mbarrier smem**: Mbarrier memory must never alias with data targeted by TMA
  operations. Place mbarriers in a separate smem region from data buffers.

# Distributed changes

Before changing `torch/distributed/`, `torch/csrc/distributed/`, or
`test/distributed/`, read and follow `torch/distributed/AGENTS.md`.

# Inductor changes and reviews

Before changing `torch/_inductor/` or `test/inductor/`, or reviewing such a
change, read and follow `torch/_inductor/REVIEW.md`.
