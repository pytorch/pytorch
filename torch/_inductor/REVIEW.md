# Reviewing changes under `torch/_inductor/`

This is the PT2 review guide. Apply it when reviewing a PR that touches
`torch/_inductor/`; authors should also use it as a self-review checklist
before submitting.

## Before you review

Come to your own conclusion about whether the issue is valid and how to solve
it, not just review the PR as it stands. With agents this can mean coding a
complete solution yourself, possibly before reading the PR. If you don't
understand the code you're reviewing, take time to learn it, or tag another
reviewer on the parts you don't understand.

PRs from the core team are usually already planned, so the review is mostly
about whether the code is correct. For external PRs, also decide whether the
change is worth accepting at all. Correct bug fixes are worth accepting. New
features may be, but external contributors won't keep a feature working:
anything we accept costs us effort to maintain. Be wary of features whose
maintenance will exceed their benefit.

## Design

- Are we fixing the symptom or the underlying issue? Are we fixing the problem
  structurally, or pattern matching one occurrence? Would slight changes to user
  code change behavior? A quick fix that unblocks an issue can be fine, but say
  that a larger fix is needed and file a follow-up issue or address it in a later
  PR. Especially with agents, bias towards the comprehensive fix.
- Are we solving the problem at the right level of IR? The torch.compile layers
  are PyTorch eager, FakeTensor, Dynamo, functionalization, AOTAutograd, ATen FX
  passes, Inductor IR, scheduler, codegen. Correctness fixes are usually right
  at the highest layer where they apply broadly. If the invariants are unclear or
  the right layer was ambiguous, say so in the PR. Does the change take a
  dependency on a component that wasn't tested before? If so, how is the new
  dependency verified?
- Does the change use idiomatic, existing functionality? Is there a simpler,
  more robust solution, or one that reuses more of the codebase? The bar for a
  new mechanism that replicates existing analysis is extremely high, and may
  include subsuming the existing mechanism.
- Are we adding extensive in-tree logic for one out-of-tree repository? Could a
  generic mechanism enable the same thing? Outside dependencies need active
  maintenance: what happens if the outside repository changes and we don't
  update?
- Does the PR change a public API? APIs are hard to change and deserve extra
  scrutiny when first landed. Does it keep backwards compatibility of the public
  Python API? BC-breaking Python API changes break user code with no static
  indication; if one is the last resort, it should follow a deprecation cycle.

## Correctness

- Could a later change that doesn't know this PR's subtleties introduce silent
  incorrectness? If the PR introduces a subtle analysis or invariant needed for
  correctness, it must be documented and tested so it composes with future
  changes, for example through runtime assertions, even if only in CI. Does the
  PR create an implicit API contract at a distance that can break without
  anything failing?
- How does the change compose with other features: dynamic shapes (backed and
  unbacked), cudagraphs, the FX graph cache, AOTInductor, training and inference,
  multiple backends, custom ops, tensor striding, activation checkpointing (and
  RNG), and distributed? This matters most for larger features, and some of these
  may already be handled.

## Testing and validation

- How is the change tested? If it's only enabled behind an off-by-default config
  or a feature most tests don't use, it may need more coverage or analysis of
  long-tail interactions; that is also a good reason to turn it on by default.
  Refactors may already be covered. If the PR fixes an earlier issue, does that
  issue reveal a systematic gap in testing? Prefer testing behavioral invariants
  over implementation details.
- Cherry-pick the PR locally (an agent can do this) and probe it for bugs. Is it
  correct for all use cases, for both performance and correctness? Fuzz test
  anything new.

## Code quality and simplicity

- Can every piece of the change be justified by the problem being solved? If
  not, remove it. Agents tend to duplicate invariant checks that are already
  guaranteed and add excessive error checking.
- If the PR adds complexity (more options, overloads, data structures), is it
  proportional to the benefit? Is there a simpler way? Reviewers guard code
  understandability: ask for simplicity even when it's more work now.
- Are we cutting corners to land something we aren't in a position to accept
  yet? The codebase may not be set up to support a feature without larger
  restructuring. Regexes, support that only works under very particular
  conditions, or a new band-aid for every test case tried are signs that a more
  fundamental change is needed.
- Don't let authors copy code; refactor into a method, and make sure the method
  is semantically meaningful. Don't accept a boolean option that means "do what
  it used to do if true, otherwise do what this patch needs".
- Be stricter about core data structures. Core IR should change rarely and only
  with good reason; adding a feature to a pass needs less scrutiny.
- Are there comments for non-obvious motivation, context that can't be inferred,
  or back-story? A long debugging session that ends in a one-line fix, a
  temporary hack, or a class whose reason for existing isn't obvious all deserve
  a comment. For longer explanations, write an out-of-line
  `Note [Blah blah blah]` and reference it with `See Note [Blah blah blah]`.

## Compile time and performance

If the PR changes a heuristic that could regress performance, it should come
with benchmarks. This may be unnecessary for PRs that strictly improve codegen,
fusion or IR.

- Is work that only needs to happen once kept out of hot paths and critical
  loops?
- When several checks gate eligibility, are they ordered by cost?
- Is there unnecessary O(N^2) logic, or unnecessary O(N) graph work?
- Does it add compile time on large graphs? Ask for numbers on a big model.
