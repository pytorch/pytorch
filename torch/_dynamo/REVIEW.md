# `torch/_dynamo/` review guide

Dynamo has to behave exactly like eager CPython, and a compiled graph is reused for as long as its guards pass.
Most Dynamo bugs are silent: a stale graph gives an old result, or a modeled object differs from the real one in a
way that only shows on a later call or under `try`/`except`. For each behavior the PR models or changes, go through
the questions below and name the scenario in the finding: what the user writes, what eager does, what compiled does.

## Guards must match what tracing assumed

- Any trace-time decision based on a value (an attribute or key being present or absent, a type, a length, a
  constant) needs a guard that enforces the same condition on later calls. Otherwise state added or changed after
  the first compile passes every guard and the cached graph is reused.
- A trace-time check that something is **absent** (no extra attributes, no extra dict keys, no populated slots or
  `__dict__` entries) needs a guard on that absence too (a `DICT_KEYS_MATCH` on the instance `__dict__`, a negative
  `HASATTR`). Ask: if the user adds the attribute or key after the first call, does the next call recompile?
- `EQUALS_MATCH` keeps a reference to the compile-time value, deep-copies only an exact outer `list`, `set` or
  `bytearray`, and short-circuits on identity. On a container holding mutable objects (a tuple of lists or of dicts)
  it is a by-reference guard that misses in-place mutation. Restrict it to immutable leaves or recurse.
- A function `VariableTracker` given a source has to be built with `VariableBuilder` /
  `UserFunctionVariable.create_with_source`, which installs `CLOSURE_MATCH` (for a plain function, a guard on its
  `__code__`, so two closures from one factory both pass it). A bare `UserFunctionVariable(fn, source=...)` installs
  no guard at all, so closure cells get sourced without any guard on the function.
- A cached or memoized source or guard needs a cache key that covers everything the guards depend on, including the
  receiver class whose MRO is walked. A source rooted in another object does not guard this one.
- A new direct `install_guard(src.make_guard(...))` has to skip constant-rooted sources (`is_constant_source`).
  `assume_constant_result` can return arbitrary objects under a `ConstantSource`, so the error is reachable from a
  public API. When values move from an unguarded path to a guarded one, check every source kind that can reach it,
  including constant and synthetic sources.
- Guard evaluation must not run user code that eager would not run. Sources through `__mro__` / `__dict__` must be
  resolved with static `type.__dict__[...]` lookups, not attribute access, or metaclass descriptors run at guard
  time. Type checks and guards on user objects (`isinstance`, `__class__`, `__eq__`, `EQUALS_MATCH`) can call user
  dunders; ask for an exact-type check (`TYPE_MATCH` compares `type(value)` by identity and runs no user code) or an
  identity-only representation when they would.
- The C++ guard accessors (`TypeDict`, `TypeMRO`) are not the only evaluation of a source: the Python side
  (`Source.get_value`, builder checks) evaluates the source's `name()` expression, so a source written as
  `X.__dict__` or `X.__mro__` runs metaclass descriptors there. Raw accessors alone do not make a source safe.
- `VariableTracker.build` on a user value runs `isinstance` checks that can call a user `__class__` property. Check
  every early-return or cached branch the PR adds or touches (for example a cached `__slotnames__` path) with the
  same rules as the main path.
- A `SourcelessBuilder` handler lets Dynamo constant-fold a value with no guard. Check every way the handler can be
  reached with a value read from mutable, user-reachable state (class dicts, borrowed owners): mutating it later must
  recompile.
- A sourceless handler is not safe just because the wrapped value is immutable (a C descriptor, a function). Ask
  whether the slot it was read from (a class `__dict__` entry, a module attribute) is mutable and reachable by user
  objects that existed before the call; if so, replacing the slot's value must recompile.

## Sources and reconstruction

- When a value gets a source where it had none, check every consumer. `VariableBuilder` may pick a different
  `VariableTracker` class for the sourced value than the `create_internal_*` path did (for example
  `FunctionWrapperVariable` for compiled or wrapped functions); check that each wrapper it is placed in (such as
  `UserMethodVariable` for classmethod binding) supports what it calls.
- For each descriptor kind (plain function, classmethod, staticmethod, property) and wrapper kind
  (`torch.compile`-decorated with `_torchdynamo_inline`, `lru_cache`, `functools.wraps`), check which tracker the
  newly sourced value gets and whether the constructor substitutes a different callable (an inline target, an
  unpatched `__init__`): the source then has to describe the callable actually traced, or the guard and the
  reconstruction refer to different objects.
  Check the combinations, not each list on its own: for example a `classmethod` wrapping a `torch.compile`d
  function, called on a receiver created during tracing, gets a `FunctionWrapperVariable` inside a
  `UserMethodVariable`.
- Once a closure cell has a source it is tracked as a pre-existing cell, so `nonlocal` / `STORE_DEREF` writes to it
  become supported and replayed; only cells Dynamo materialized without a source are immutable. A PR that gives
  closures a source newly enables cell writes, which need tests.
- A tracker made from a call result must not take the callee's source (`source=self.source`): reconstruction after a
  graph break or on return would load the factory function, not the returned object.
  This includes trackers returned by `TorchInGraphFunctionVariable` and other callable trackers (for example a
  context-manager object returned by a torch function).
- A sourced context-manager or wrapper tracker reloaded through its source must keep the object's saved state and
  identity, not rebuild it from its constructor. A sourced `torch.amp.autocast` instance (other than
  `_UnmanagedAutocast`, which is wrapped as a user-defined object) is built by `VariableBuilder` as an
  `AutocastModeVariable`, a `ContextWrappingVariable`, not as a `GenericContextWrappingVariable`: rules about sourced
  or reconstructed context managers apply to it.
- When a PR fixes how a source is derived at some call sites, check every other path in the same class that builds a
  callable's source from the instance source (dunder fallbacks such as `__getattr__`, descriptors, wrappers), not just
  the grep hits for the helper names.

## Modeling user objects

- Re-modeling a user class or object with a specialized tracker instead of `UserDefinedClassVariable` /
  `UserDefinedObjectVariable` loses generic behavior. Check that attribute reads, static and class method calls,
  `setattr`, direct dunder calls (`__enter__()` / `__exit__()` as well as `with`) and `isinstance` / `type()` still
  work under `fullgraph=True`, or limit the specialization to where it applies.
- Docs or comments that state a contract for user subclasses or wrappers have to match everything Dynamo skips or
  replaces (a base `__init__`, the subclass's own `__enter__` / `__exit__`), not only what it enforces.
- `isinstance(x, ConstDictVariable)` and direct reads of `.items` also match `UserDefinedDictVariable` (dict
  subclasses), skipping user overrides of `__getitem__`, `__iter__` and `keys`. Check the exact type, call the
  subclass's methods, or graph break.
- A handler that reimplements a CPython builtin has to make the same user-visible protocol calls, in the same order
  (buffer check, `iter`, `__len__` / `__length_hint__`, `__index__` per item), through the existing tracker helpers,
  or decline. Skipping one loses its side effects and exceptions.
- A `hasattr` or side-effect shortcut for attribute lookup has to follow the same precedence as the matching
  `tp_getattro` path: metaclass data descriptors, then pending stores, then the MRO.
- Before claiming that a type is or is not supported by a registry predicate (`is_opaque_constant_type` and
  similar), check the import-time registrations as well as the predicate's body: enums, for example, are registered
  as constant custom classes at import.
- An exception user code could catch in eager has to reach the traced program as an observed exception
  (`raise_observed_exception`, `raise_type_error(tx, ...)`), not as an internal Dynamo error. That neighboring code has
  the same flaw, or that eager also raises, does not make it fine: what matters is whether the user's `try`/`except`
  behaves the same. When a change turns an internal crash into a catchable exception, check every path that would now
  return a wrong result under `except`.

## Graph breaks, resume and extracted code

- A path that resumes after a graph break or extracts code to run eagerly has to rebuild the whole block stack:
  active context managers (grad mode, autocast) around the eager code, and enclosing `try` handlers so an exception
  still reaches them. Global state must not leak across the break.
- Since Python 3.12 comprehensions are inlined (PEP 709) and save and restore the outer binding of the loop variable;
  extracting or breaking inside one must keep that binding.
- When a fallback path cannot rebuild frame state faithfully (exception handlers, context managers, started
  generators, side effects), it should skip the frame rather than run with wrong semantics. A frame skip is not a
  per-call exit: a `SkipFrame` always, and `unimplemented(..., skip_frame=True)` unless it passes
  `apply_to_code=False`, marks the code object as skipped for every later call (and records it in caching packages).
  Judge a new skip as disabling compilation of that function from then on.
- When a change alters which graph-break strategy a trace takes (comprehension extraction instead of partial-graph
  resume, or the reverse), every rule above applies to the newly chosen path: check context managers, `try`
  handlers, saved bindings, generators and side effects there, not only that exception-table entries are cleared.
- When a fix is gated on a Python version, check whether the neighboring versions (especially the previous one)
  have the same bytecode behavior; an untested gate leaves the bug on the other versions.

## Side effects, finalizers and frame evaluation

- Checks that walk `side_effects.id_to_variable` or modified objects must first drop dead objects (unreachable
  `AttributeMutationNew`), as `prune_dead_object_new` does before codegen.
- Draining, closing or keeping references to traced generators across a graph break changes what `close()` runs and
  when `finally` / `__del__` run; compare both with eager.
  A generator with no `finally` is not effect-free: closing or dropping it also finalizes the objects its frame
  keeps alive (their `__del__` and weakref callbacks).
- In frame evaluation, nothing that can run arbitrary Python (decref-triggered finalizers, weakref callbacks,
  `__eq__`, cache invalidation) may run between a successful guard check and dispatch of the selected code. Hold
  references until after dispatch, or drop them before the guards run.

## Reporting and consolidating findings in this directory

The main agent applies this section when it consolidates findings and writes the review.

- A reviewer that finds an eager-vs-compiled difference (a wrong value, identity, exception or recompile), or a safety
  check (cycle detection, a mutation, aliasing or type check) that some path bypasses, reports it as a defect with its
  scenario, never as an FYI or a design note. When findings are consolidated it stays its own finding: it is not
  merged into a refactoring suggestion, and it is not dropped because it is rare, rated low, matches neighboring code,
  predates the PR on a path the PR now makes reachable, or is tracked in an issue or deferred by a maintainer. This
  does not override a finding settled in this PR's conversation (see "Re-reviews converge" in the pr-review skill). If
  its scenario was already reachable before the PR, keep it as non-blocking.
- A cache keyed without the receiver or class its guard depends on is a soundness finding with a failure scenario,
  not a caveat.
- A fact-check that refutes a claim about a group of cases (several branches, value kinds, context managers, call
  sites) checks each member, not one example; a claim that is wrong for some members is narrowed, not dropped. A
  confirmed inaccurate code comment stays as a nit with corrected wording.
- When a reviewer lists several untested or unfixed sites, every listed site goes into the final finding.
- If a reviewer assigned a question returns no report (an error, a rate limit), answer the question yourself or say
  in the review that it was not checked; a missing report is not a clean result.

## Tests

This guide requires tests: Dynamo bugs are mostly silent, so a missing test is a finding when the PR changes any of
the behavior above and no test would fail if that change were reverted. Give the tests reviewer this section. Ask
for:

- With every defect finding, in the same finding as the fix, a regression test that reproduces its scenario and
  compares with eager, including on error paths (a compiled `try`/`except` around the bad call) and for regressions
  against the merge base. Use `fullgraph=True` when the scenario has no graph break or frame skip; otherwise use
  `fullgraph=False` and assert the graph count (`CompileCounter.frame_count` counts compiled graphs) and, where frames
  matter, `torch._dynamo.utils.counters["frames"]`. Say which existing tests of the intended behavior should stay.
- For each guard-soundness gap and each "reject if present" check in the code, a test that changes that state after
  the first compile and asserts a recompile and the eager result.
- When a PR routes a new kind of value through an existing dispatch path, the combinations it newly reaches
  (receiver origin × descriptor kind × wrapper kind) each need at least one test, including wrapped callables
  (`torch.compile`-decorated, `lru_cache`, `functools.wraps`), not only plain functions.
- When the docs or comments promise support the code lacks, either the support with tests (`fullgraph`, several
  dynamic shapes, each container kind) or narrower docs.
- For bytecode or block-stack fixes, tests for the neighboring shapes (plain loops and comprehensions, nested and
  caller contexts, `try` blocks, rebinding), not only the reported repro.
- For guard or source changes: a test that mutates, rebinds or adds the guarded state after the first call and
  asserts a recompile (`CompileCounter`) and the eager result, not only a first-call check.
- For each newly reachable or widened path (a widened predicate, a new kind of receiver, a new lookup shortcut, a new
  tracing route): a test on the path the PR actually changes (`fullgraph=True` unless the path involves a graph break
  or frame skip), including the edge cases its sibling path already handles (descriptor kinds, nested contexts, `try`
  blocks, graph breaks inside the new construct, multiple dynamic shapes). A test that does not exercise the changed
  path does not count, and a test that claims to hit the sourceless path needs a freshly built object, since an
  already-tracked object is reused with its source. Reaching a class through `.__origin__` of a generic alias returns
  the class's existing sourced tracker when Dynamo already tracks it, so such a test is on the sourced path.
- Lifetime or cleanup tests have to go through the backend stack the change targets. `eager` and `CompileCounter`
  return `gm.forward` and skip the AOTAutograd wrappers, so also test with `aot_eager` (for example
  `CompileCounterWithBackend("aot_eager")`).
- Tests that start threads have to re-raise the thread's exception in the main thread; `join()` alone hides it.

Missing tests for the PR's main change or for a blocking defect the review raises are blocking; other test gaps,
including the test for a non-blocking defect, are non-blocking.
