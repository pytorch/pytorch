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
  `__dict__` entries) needs a guard on that absence too (`DICT_KEYS_MATCH` or `NOT_PRESENT_IN_GENERIC_DICT` on the
  instance `__dict__`). A `HASATTR` guard calls the real `hasattr()` when it is built and on every check, so a custom
  `__getattr__` / `__getattribute__` runs there too. A new `HASATTR` producer must not build the guard when only a
  user `__getattr__` resolved the name; `generic_hasattr_str` skips it and relies on the guards the traced
  `__getattr__` already installed. Ask: if the user adds the attribute or key after the first call, does the next
  call recompile?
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
- Guard evaluation must not run user code that eager would not run: decide membership from the static MRO and
  `__dict__`, never by calling `getattr` / `hasattr` on an object whose lookup can run user code. `TypeMROSource` /
  `TypeDictSource` read `__mro__` / `__dict__` with normal attribute access, so graph break for a custom metaclass
  `__getattribute__` / `__dict__` before building one, as `normalize_descriptor_source` does. Type checks and guards
  on user objects (`isinstance`, `__class__`, `__eq__`, `EQUALS_MATCH`) can call user dunders; ask for an exact-type
  check (`TYPE_MATCH` compares `type(value)` by identity and runs no user code) or an identity-only representation
  when they would.
- The C++ guard accessors (`TypeDictGuardAccessor`, `TypeMROGuardAccessor`) are not the only evaluation of a source:
  the Python side (`Source.get_value`, builder checks) evaluates the source's `_name_template` expression, so a source
  written as `X.__dict__` or `X.__mro__` runs metaclass descriptors there. Raw accessors alone do not make a source
  safe.
- `VariableTracker.build` on a user value runs `isinstance` checks that can call a user `__class__` property. Check
  every early-return or cached branch the PR adds or touches with the same rules as the main path.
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
  identity, not rebuild it from its constructor. For example, a sourced `torch.amp.autocast` instance (other than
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
- `isinstance(x, ConstDictVariable)` (and `ListVariable`, `SetVariable`, `FrozensetVariable`, `TupleVariable`,
  `DequeVariable`) and direct reads of `.items` also match the user-subclass trackers (`UserDefinedDictVariable` and
  its siblings), skipping user overrides of `__getitem__`, `__iter__` and `keys`. Check the exact type, call the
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
  per-call exit: it marks the code object as skipped for every later call (and records it in caching packages), so
  judge a new skip as disabling compilation of that function from then on. A `SkipFrame` skips the frame being
  converted. `unimplemented(..., skip_frame=True)` does too, unless it passes `apply_to_code=False`, but only when
  raised in that frame: raised inside an inlined call, `inline_call_` turns it into an ordinary graph break in the
  parent unless it also passes `preserve_skip_frame_after_inline=True`.
- When a change alters which graph-break strategy a trace takes (comprehension extraction instead of partial-graph
  resume, or the reverse), every rule above applies to the newly chosen path: check context managers, `try`
  handlers, saved bindings, generators and side effects there, not only that exception-table entries are cleared.
- When a fix is gated on a Python version, check whether the neighboring versions (especially the previous one)
  have the same bytecode behavior; an untested gate leaves the bug on the other versions.

## Side effects and finalizers

- Checks that walk `side_effects.id_to_variable` or modified objects must first drop dead objects (unreachable
  `AttributeMutationNew`), as `prune_dead_object_new` does before codegen.
- Draining, closing or keeping references to traced generators across a graph break changes what `close()` runs and
  when `finally` / `__del__` run; compare both with eager.
  A generator with no `finally` is not effect-free: closing or dropping it also finalizes the objects its frame
  keeps alive (their `__del__` and weakref callbacks).

## Reporting and consolidating findings in this directory

Apply this section when reporting a finding and when consolidating findings.

- An eager-vs-compiled difference (a wrong value, identity, exception or recompile) shown with a concrete scenario,
  including one reached through a bypassed safety check (cycle detection, a mutation, aliasing or type check), is
  reported as a defect with that scenario, never as an FYI or a design note. It is not dropped because it is rare,
  matches neighboring code, predates the PR on a path the PR now makes reachable, or is tracked in an issue or
  deferred by a maintainer, and it is merged with another finding only when both share the same fix. This does not
  override a finding settled in this PR's conversation (see "Re-reviews converge" in the pr-review skill). If its
  scenario was already reachable before the PR, keep it as non-blocking.
- A cache keyed without the receiver or class its guard depends on is a soundness finding when the reviewer can show
  a call where the cached result is wrongly reused; report that call.

## Tests

Dynamo bugs are mostly silent, so ask for a test when the PR changes any of the behavior above and no test would fail
if that change were reverted. A missing test for the behavior the PR's title and description say it changes, or for a
blocking defect the review raises, is blocking; other test gaps, including the test for a non-blocking defect, are
non-blocking. Ask for:

- With every defect finding, a regression test that reproduces its scenario and compares with eager, including on
  error paths (a compiled `try`/`except` around the bad call); for a regression the PR introduces, the test passes at
  the merge base and fails with the PR. Say which existing tests of the intended behavior should stay.
- A test that can fail: the compiled function has to run at least one tensor op, or Dynamo skips the frame ("No ops
  traced") and the comparison with eager passes trivially. Use `fullgraph=True` when the scenario has no graph break
  or frame skip; otherwise use `fullgraph=False` and assert `CompileCounter.frame_count`, which counts compiled graphs.
  `counters["frames"]["ok"]` also counts skipped frames, so it does not show that the frame compiled.
- For each guard or source change, guard-soundness gap and "reject if present" check: a test that mutates, rebinds or
  adds the guarded state after the first call and asserts a recompile and the eager result, not only a first-call
  check. Keep input shapes fixed, or check the recompile reason, so automatic dynamic shapes cannot cause the
  recompile.
- For each newly reachable or widened path (a widened predicate, a new kind of receiver, a new lookup shortcut, a new
  tracing route, a new kind of value through an existing dispatch path): a test on the path the PR actually changes,
  covering the combinations it newly reaches (receiver origin x descriptor kind x wrapper kind, including
  `torch.compile`-decorated, `lru_cache` and `functools.wraps` callables) and the edge cases its sibling path already
  handles (nested contexts, `try` blocks, graph breaks inside the new construct, multiple dynamic shapes). A test that
  does not exercise the changed path does not count. A test that claims to hit the sourceless path needs a freshly
  built object, since an already-tracked object is reused with its source; for example, reaching a class through
  `.__origin__` of a generic alias returns the class's existing sourced tracker.
- When the docs or comments promise support the code lacks, either the support with tests (`fullgraph`, several
  dynamic shapes, each container kind) or narrower docs.
- For bytecode or block-stack fixes, tests for the neighboring shapes (plain loops and comprehensions, nested and
  caller contexts, `try` blocks, rebinding), not only the reported repro.
- For lifetime or cleanup changes, tests through the backend stack the change targets: `eager` and `CompileCounter`
  return `gm.forward` and skip the AOTAutograd wrappers, so also ask for `aot_eager` (for example
  `CompileCounterWithBackend("aot_eager")`).
- For tests that start threads, re-raising the thread's exception in the main thread; `join()` alone hides it.
