# `torch.vm`: the names, their signatures, and what was run

Every name here is in `torch.vm.__all__` or `torch.vm.passes.__all__`, except three that are read from the
package by name: `torch.vm.hints`, a module (the table of moves as data), `torch.vm.library`, a package (what ships: the next section), and `torch.vm.SKILL`, the guide's text
(`python -m torch.vm.examples.inventory` prints the names your build has, and the stock schedule's numbers). **ran** = the example named
exercises it on the CPU (`python -m torch.vm.examples.NAME MODE`); **source** = read in the engine's documentation
and not run for this page (it needs a GPU, or it raises `NotImplementedError`).

## Running a function on the engine

| name | signature | notes | |
|---|---|---|---|
| `torch.vm` | `vm(fn=None, /, *, passes=None, verify=False) -> callable` | `passes=None` is `vm.DEFAULT_PASSES`. A decorator without `fn`. Compile once and keep the function: each call of `vm(...)` makes a program of its own that observes and plans again. The report and a pass list's switches are process-wide: one compiled function per process. `verify=True` compares each new version with the one below on the traced run and drops it if they differ; where the graph as traced writes to an input, draws or holds a merged call nothing is compared, and a row says so (the skill's section 6, rule 5) | ran (`two_programs`) |
| `vm.DEFAULT_PASSES` | `(Split(), PinCalls(), UseAten(), LiftGuard(), PureCalls(), Spans(), Regions(), BypassCold())` | a region runs the operators its traced run called, as its operator log recorded them (a composite operator is one): eager's results bit for bit. It merges across Python that only reads or only touches objects the call made and dropped (a dataclass, a sliced `ModuleList`, a `torch.no_grad()` that sets the mode the thread has); a write to an object that existed before is a cut | ran (`fast_vs_default default`) |
| `vm.FAST` | `(*DEFAULT_PASSES, passes.static_parameters, passes.Inductor({"triton.cudagraphs": True}))` | Inductor's numerics (close to eager's, not bit for bit); CUDA graphs that read the weights where they are; each result is handed out as a copy | ran on the CPU (`fast_vs_default fast`) |
| `vm.configure` | `configure(base=DEFAULT_PASSES, **changes) -> tuple` | a stock pass changed by its name: `regions={"at": N, "variants": N, "keys": N}`, `pure_calls={"pure": (f,)}`, `pure_calls=N` (rounds), `bypass_cold=False` (dropped) | ran (`pure_calls`, `variants_keys`) |
| `vm.kind` | `kind(p) -> "cfg" \| "block"` | from the first parameter's annotation (`vm.Cfg` / `fx.GraphModule`), else from the number of arguments | ran (`pass_helpers`) |

Order of a list: every cfg pass before the first block pass (`ValueError: cfg pass effects comes after block pass
Inductor: cfg passes change what a region is, so they come first`: `effects order`); `Autograd()` once, then
`Partition()`. The four optimizer passes (`Split`, `PinCalls`, `UseAten`, `LiftGuard`) go together or not at all; a
block pass needs `Regions()`.

## The library (`torch.vm.library`; imported when it is first asked for)

| name | signature | notes | |
|---|---|---|---|
| `library.catalog` | `catalog() -> list[dict]`; `page() -> str`; `full(name) -> str` | every entry of the library with `name`, `needs`, `knobs`, `regime`, `guard`, `example` and `group` (its need, a key of `library.NEEDS`); `python -m torch.vm library` prints `page()`, one screen, and `python -m torch.vm library NAME` prints `full(NAME)` | ran (`library_catalog page`) |
| `library.presets` | `as_written(...)`, `convolution_inference(...)`, `decode_step(...)`, `greedy_decode(...)` `-> tuple`; `suggest(fn_or_module) -> Suggestion`; `named(cuts=(), kernels=(), passes="") -> str \| None` | a preset returns the pass list to try first for a kind of workload; its keywords are the parameters of what it names (`lower`, `inductor`, `regions`, `pure_calls`, `bypass_cold`, and one per piece of the library). `suggest` reads a callable or a module and names a preset with its reason (`.preset`, `.reason`): a guess. `named` is the profile's lookup behind `a preset exists for this` | ran (`library_catalog as_written`, `library_catalog suggest`) |
| `library.kit` | `kit(name, directory=".") -> list[str]` | `python -m torch.vm kit NAME [--dir D]`: writes `NAME_kernel.py`, `NAME_pass.py`, `NAME_test.py`, `NAME_trial.py`, which run as generated; an existing file is never overwritten | ran (`kit`) |
| `library.numbers` | `numbers(device=None) -> dict` | `python -m torch.vm numbers [cpu \| cuda] [--json]`: this machine's constants, measured in a process of its own in under a minute; `rows`: `key`, `values`, `unit`, `low`, `high`, `runs`, `says` | ran (`library_catalog numbers`) |
| `library.host` | `huge_pages(minimum=2 MB) -> HugePages`; `after_calls(after=16, minimum=2 MB)` | a setting of the process, for either compiler's callable: asks the kernel to keep the heap and the private anonymous memory in transparent huge pages (the reads of a compiled function's entry); never raises, says what it did (`asked`, `collapsed`, `ranges`, `said`); `after_calls(N)()` behind every call does it once, behind the N-th; off unless called | ran (`library_catalog host`) |
| `library.device` | `compiled(source, name)`; `launch(made, blocks, threads, pointers, ints, floats, shared=0)`; `address(t)` | what a kernel of your own is made and launched with, as the library's kernels are: the kit's kernel uses them | source |

## Looking

| name | signature | notes | |
|---|---|---|---|
| `vm.regions` | `regions(fn) -> list[dict]` | `python -m torch.vm regions` | ran |
| `vm.explain` | `explain(fn, *, block=None, view="cfg") -> str` | per region: input types, versions with guards and hits, notes of the passes, cfg passes' notes; `view="fx"` adds each version's graph; `block=N` selects block N's regions | ran (`block_pass`, `cfg_pass across`) |
| `vm.kernel_times` | `kernel_times(fn, calls=None) -> dict[str, dict]` | `calls=N` asks that the next N runs of every region that has run are each made under PyTorch's profiler, as the run of the program's call that it is (behind the region's first runs under the profiler, which are not kept; a timed run that raises counts); `calls=0` takes back what is still asked for; without it, what the timed runs gave, by place: `runs`, `what` (`device time by kernel name` on a CUDA device, else `self CPU time by operator`), `us_per_run`, `launches_per_run`, `kernels` (`name`, `us_per_run`: the median of its timed runs, `share`, `launches_per_run`, `view`: an operator that only hands back a view of its input; the largest first), `graph_launches_per_run`, `empty_operator_us` (what an operator that does nothing read under the profiler in this process: the profiler's cost per operator), `asked`, `note`. A region that replays a CUDA graph replays it in a timed run too: its kernels are told apart inside the replay. The numbers are not a step's time | ran (`profile kernels`) |
| `vm.versions` | `versions(fn, block=None) -> list[VersionInfo]` | `VersionInfo(region, number, passes, guards, hits, misses_by_guard)` | ran (`guards`) |
| `torch.vm.hints` | `HINTS`, `hint(row)`, `annotate(rows)`, `table()` | the skill's table as data; `annotate` adds `hint` and `see` to rows | ran (`hinted`) |

## The engine's own passes (`torch.vm.passes`)

| name | parameters | what it does | |
|---|---|---|---|
| `Split`, `PinCalls`, `UseAten`, `LiftGuard` | none | the optimizer: blocks split at calls that are not pure, callees pinned by identity, aten operators called directly, checks moved to a version's entry | ran |
| `PureCalls` | `rounds, pure=()` | widens "only computes" through calls, one level deeper per round, in the calls just before `Regions` starts observing. `pure`: callables taken to only compute without looking (your promise) | ran (`pure_calls`, `schedule`) |
| `Effects` | none | lets a region hold the writes of its code to objects that outlive it (`obj.attr = v`, `d[k] = v`, `lst.append(v)`, the deletions): the trace records each and every run makes them again, in order, after its graph ran; a run that raises has made none. In no stock list: name it in FRONT, `(vm.passes.Effects(), *vm.FAST)` | ran (`effects effects`) |
| `Spans` | none | groups pure blocks across branches and loops into single-entry spans | ran |
| `Regions` | `variants, at, observe, keys` | records input types over `observe` calls before call `at`, traces from call `at`. Up to `keys` keys per place (which object, which int), `variants` regions per key; past a bound the code runs as written. The stock values: traced from call 24, types observed over the 4 calls before, 5 purity rounds, 16 variants per key and 128 keys (`inventory`) | ran (`variants_keys`, `schedule`) |
| `BypassCold` | `at` | from call `at` (35 in the stock list: `inventory`), code that has no regions runs on CPython; a plan made again for what a later trace found takes that back, and it is done again `at` calls later | ran |
| `Skip` | `Skip(*fns)` | these functions and everything they call run on CPython | ran (`skip_elide skip`) |
| `Elide` | none | opt-in: inlines calls to Python functions whose runs only did torch operators | ran (`skip_elide elide`) |
| `Autograd`, `Partition` | none; `fn=None` | block passes between them see the joint graph; after `Partition` the forward and the backward graph (`fn`: an AOT Autograd partitioner) | ran (`autograd_stages`, `training split_fast`) |
| `Inductor` | `Inductor(config=None, **options)` | a block pass: compiles the graph with Inductor; `config` patches `torch._inductor.config`. With CUDA graphs and as the LAST block pass it records and replays ONE CUDA graph itself for a block compiled with grad mode off on tensors of one CUDA device (`own_graphs` counts them); a block pass behind it, grad mode on, or `cudagraph_policy` / `graph_partition` in the config send the block to Inductor's own tree of CUDA graphs | ran on the CPU (`fast_vs_default inductor`); CUDA graphs: source |
| `InductorSegments` | `InductorSegments(config=None, *, at_least=2, whole=False, **options)` | `Inductor` for a graph that repeats a block: the graph is cut into consecutive pieces, each KIND of piece is compiled once and remembered for the process, and the region runs the pieces in the graph's order (`compiled`, `remembered`, `in_pieces`, `whole_graphs` count). The same entry checks, results, writes and version counters as under `Inductor`, and with CUDA graphs as the last block pass ONE recording over all pieces. No kernel is fused across a cut: the row of `vm.explain` has the pieces and the kernel calls (`whole=True` compiles the whole graph too and adds its count). Lowered whole, with the reason in that row: no repeat of `at_least` blocks, a draw, a call that is no operator, a float input, a graph that may need gradients, a tensor that is written behind every place a cut could be, any stage but the forward. `compile(gm)` gives the function of all of `gm`'s inputs, for a lowering that runs it itself (`vm.lower_to(gm, bind=...)`) | ran on the CPU (`segments`) |
| `static_parameters` | a block pass | marks the weights as static inputs for Inductor's CUDA graphs | ran on the CPU |
| `ThreadRng` | | raises `NotImplementedError` | source |

What a region compiled by `Inductor` does not keep of eager's (source): the view relation of a result to a tensor
the block made; autograd's "modified by an inplace operation" error for a write to a result before its backward;
the numbers drawn from the default generator (they are Inductor's); the version counter of an input written in
place; an exception that depends on the values an operator is handed (where nothing reads the operator's result
Inductor compiles no such operator and the block returns; where something does, the error is the compiled kernel's
own). Every result the program has in memory of its own is handed out as a copy, made on every call.

## Writing a block pass: `(gm: fx.GraphModule, input_types: list[vm.Type]) -> fx.GraphModule`

The graph's inputs come in this order: the region's arguments (tensors, then float arguments), then its weights
(`const_0`, `const_1`, ...). `gm.meta["vm_stage"]` is `"forward"`, `"joint"`, `"forward_graph"`, `"backward"` or
`"inference"`. The graph a pass is handed is rebuilt from the region's operator log, with composite operators taken
apart into the operators below them (`x @ w` is `aten.mm` in the graph `pass_helpers` prints). A pass that returns
anything but the graph it was given has taken the region's execution over; where every pass hands the graph back
as given, the region goes on running its operator log. A pass that raises is dropped for that region with a
warning and a note.

| name | signature | notes | |
|---|---|---|---|
| `vm.TensorType` | fields `cls, dtype, device, dims, requires_grad, strides, made_by`; `is_const`, `const`, `dim(d)`, `ndim`, `nbytes(at)` | `dims` are `vm.Interval(lo, hi, seen)`: the join of the sizes seen; the graph is for `seen`. A weight: `is_const`, and `const` is the tensor itself (to read it tells the engine the pass's output is for these weights only: `pass_shared const`) | ran (`pass_helpers`) |
| `vm.FloatType` | `value: float \| None` | a Python float the region takes as an input | ran (`pass_helpers`) |
| `vm.placeholder`, `vm.type_of`, `vm.materialize`, `vm.nbytes`, `vm.run_until` | `placeholder(gm, name_or_index)`, `type_of(gm, input_types, node)`, `materialize(type)`, `nbytes(type_or_node)`, `run_until(gm, node)` | a graph input; a node's type; random data of a type; bytes; a node's value in the traced run (only while the pass runs; it raises `ValueError` for a value a check may not compute again: rule 5 of the skill's section 6) | ran (`pass_helpers`) |
| `vm.match` | `match(gm, pattern, example_inputs=None) -> list[Match]` | `pattern`: a function of tensors written as the model writes it; float arguments with defaults are constants (`m["eps"]`). `Match.replace(op, args, *, atol=0.0, rtol=0.0)` | ran (`pass_helpers`) |
| `vm.segments`, `vm.replace_segment` | `segments(gm, split_at=()) -> list[Segment]`; `replace_segment(gm, seg, fn)` | `fn` must be a plain function | ran (`pass_helpers`) |
| `vm.lower_to` | `lower_to(gm, fn=None, *, bind=None) -> GraphModule` | a graph whose body is one call. `fn(*inputs)` gets every input and returns a TUPLE of the graph's results. `bind(constants)` gets the weights once and returns the callable of the OTHER inputs; it is called again before a call at which a weight's memory is elsewhere, not when a weight is written in place. A RUN AHEAD: that callable may also have `ahead(*inputs)`, which names one replay the engine was given (`torch._rust._region_ahead_recorded`: a `torch.cuda.CUDAGraph`, the one that takes it back and one to launch behind a launch that is kept) and what `kept` is handed, or says "no launch ahead: why", and `kept(handed)`; a region whose function checks only tensors then launches the replay ahead of the comparison of what its trace read and keeps it or takes it back (the docstring of `vm.lower_to`; `torch.vm.library.one_cuda_graph.one_cuda_graph(ahead=True)` is one, off by default, and its module says what stays its author's word: which rows a kernel writes, and that it does not stop the device on what it reads). `regions()[i]["ahead"]` and `vm.explain` count the launches kept, taken back and not made, by reason | ran (`lower_bind`) |
| `vm.swap` | `swap(ops, kernel, *, check=True, rtol=..., atol=...) -> block pass` | finds the run of operators `ops` (names without overload match every overload) and replaces it by `kernel(*values the run takes)`; on the region's first calls the replaced operators run too and a difference raises `vm.Mismatch`. A run that writes in place, draws random numbers or holds a normalization that trains is left alone | ran (`swap right | wrong`) |
| `vm.swap_checked`, `vm.Kernel` | `swap_checked(gm, kernels, *, rtol=None) -> list[Node \| None]`; `Kernel(nodes, target, args, rtol=None)` | puts each kernel in the place of its nodes where it gives what they gave on the traced run's values (within `vm.tolerance(dtype)`), leaves the nodes otherwise with a row in `vm.explain`. The check runs no operator again that writes memory the graph did not make, or draws; a kernel whose value depends on what such memory held before the graph's last write to it is left out | ran (`checked_swap checked | before_write`) |
| `vm.trial`, `vm.Trial`, `vm.TrialRefused` | `trial(fn, where, *, passes=(), kernels=None, entries=8, rounds=5, exact=None, rtol=None, atol=None, judge=None, copy=False, fresh=False) -> Trial`; `vm.no_worse(factor=2.0, reference="float64")` (a judge); `Trial.right`, `.rows`, `.refused`, `.held()`, `.keep()`, `.revert()`, `.drop()`, `str(trial)` | one region (`where`: a row of `vm.regions(fn)` whose state is `region`) lowered again with the block passes of `passes` IN THE PLACE of the function's own (a whole list is accepted: its cfg passes must be the function's), or with `kernels(gm) -> [vm.Kernel]` put in unchecked, while the program stays up. The call arms the region: it keeps the inputs of its next `entries` runs (alive, not copied) and a copy of every storage its operators may write; `copy=True` copies every input (for a program that writes its inputs in place between calls: an entry whose tensor was written since is not used). The first ask settles it: the candidate is compared with the region's recorded operators on those entries (bit for bit, or within `vm.tolerance(dtype)` where it records a tolerance or is a lowering; `exact=` says it; `rtol=` / `atol=` or `judge=` state another rule, `vm.no_worse()` for kernels of reduced precision; a NaN or an infinity where the operators give a finite number is wrong under every one of them) and timed in turn with what the region runs; the entries are released. `keep()` (only a right candidate) puts it in for the regions of the place that are alive then, `revert()` takes it out. `held()` is the bytes of the trial's copies (the kept inputs are alive too and not counted). Refused with the reason: a region that draws, holds a merged call or hands out results that require grad; a cfg pass that is not the function's. A region whose lowering is bound to memory it writes is tried in the program's own memory, which is put back behind every replay; calls of compiled functions on other threads wait while a trial settles (a judge, a pass or a kernel takes no lock such a thread may hold; an interrupt leaves no call waiting), and the report states the memory the settle took; a write that moves no version counter is found by a digest of the storage's bytes that depends on where each byte is; the candidate is lowered when the trial settles (the skill's section 4), and one the region was tried with before is not lowered again (`fresh=True` does) | ran (`trial right \| wrong \| unseen \| bound \| judge`) |
| `vm.check` | `check(compiled, reference, inputs, *, model=None, changes="all", calls=8, judge=None, rtol=None, atol=None, shapes=None, warm=None) -> Report`; `check.CHANGES`; `Report.ok`, `.rows`, `str(report)` | the compiled function beside the program as written (`reference`: the function given to `torch.vm`, or any callable), in the program's one state, which is put back between the two: `calls` calls with nothing changed, then under each of 23 changes made after warm-up (weights updated and replaced, hooks, modules swapped, other shapes, `train()`, grad mode, inference mode, autocast, a second compiled function, garbage collection, calls back to back). Per change `same`, `DIFFERS at call k: what` or `not applicable: why`, with region runs per call and how many calls ran as written. Judged as a trial is (`judge`, `rtol`, `atol`; bit for bit under a list that lowers nothing). A battery, not a proof; it leaves the program as it found it. Every change and rule: `python -m torch.vm check` | ran (`check sound \| stale_weight \| hook`) |
| `vm.note` | `note(gm, text)` | a row of your pass about this region in `vm.explain` | source |
| `vm.specialize_floats` | `specialize_floats(gm, inputs)` | float inputs replaced by their values, with a `vm.Value` guard each | source |
| joint-graph helpers | `forward_values_used_in_backward(gm)`, `last_forward_user`, `first_backward_user`, `replace_backward_uses`, `mark_recompute` | for passes between `Autograd` and `Partition` | source |
| `vm.load_passes` | `load_passes(path) -> dict` | passes written in Rust against the pass crate | source |

## Guards: `vm.guard(gm, node, *checks) -> Node`

| check | holds when | decided | |
|---|---|---|---|
| `Dtype`, `Device`, `Dim(d, sizes)`, `Stride`, `StrideOrder`, `Divisible`, `Contiguous`, `Exact`, `PlainTensor`, `TensorMeta`, `RequiresGrad` | a fact the region's own entry already pins | when the pass runs: it holds (merged, costs nothing) or the pass is dropped for this region | ran (`guards held | never`) |
| `Aligned(n)`, `Is(obj)`, `NotOverlapping(*nodes)`, `Value(v)`, `Ints(seq, values)` | varies between calls with the same metadata | on every call, in front of a NEW version, with the version below as the fallback; only on the graph's inputs | ran (`guards aligned | intermediate`) |
| `GradEnabled`, `NoTorchFunctionMode`, `NoForwardAD`, `NoSavedTensorHooks` | the thread's state | on every call | source |
| `Unwritten()` | a weight has not been written to since the guard was placed | with the region's reads; when it fails the region is traced again and the pass runs again; it holds once per tensor (`vm.CannotGuard` afterwards) and does not see a write through an address taken before it was placed | ran (`unwritten write | data | swap | bump | data_ptr | poke`) |

`vm.address(t)` is where a tensor's first element is, read without handing the memory out. `vm.keep_unwritten()`
is a context manager for a lowering's own CUDA-graph capture that reads none of the guarded tensors (source).

## Writing a cfg pass: `(cfg: vm.Cfg) -> None`

Called on each function's control-flow graph when the engine optimizes it. A pass that raises is dropped for that
function. Every edit is your promise about the program.

| name | notes | |
|---|---|---|
| `cfg.qualname`, `cfg.filename`, `cfg.path`, `cfg.fn` | `path == ()` for the graph every frame without one of its own runs | ran (`cfg_pass look`) |
| `cfg.blocks`, `cfg.block(id)`; `Block.id`, `.instrs`, `.succs`, `.preds`, `.lines`, `.term`, `.seen` | the ids are the pass's view; the report's `bbN` are numbered after the engine split the blocks | ran (`cfg_pass look`) |
| `cfg.calls(to=None)`, `cfg.opaque_calls()`, `cfg.why_opaque(call)` | the calls the runs made; those that end a region; why, in the engine's words | ran (`cfg_pass look`) |
| `cfg.writes()`, `cfg.take_write(write)`, `cfg.leave_write(write)` | the instructions that write to an object (a store, a deletion, a builtin that writes); take ONE into the region around it (as `Effects()` does for all), or leave one as a boundary whatever the list says. A store on an `nn.Module` needs the writes inside `Module.__setattr__` taken too | ran (`effects take_write`) |
| `cfg.merge_blocks(entry, exit=None)` | asks for the blocks from `entry` to `exit` as ONE region however few operators they run | ran (`cfg_pass blocks`) |
| `cfg.merge_across(call, trace=False)` | lets `call` sit in a region as one opaque node that runs the callee on every call (`trace=True`: its torch operators are recorded instead: only sound if it does nothing else). Limits: the helper takes tensors only; such a region cannot be lowered | ran (`cfg_pass across`, `merge_across_limits`) |
| `cfg.split(block)`, `cfg.skip(*fns)`, `cfg.spans()`, `cfg.loops()`, `cfg.branches()`, `cfg.effects(v)`, `cfg.type_of(v)` | keep a block out of any span; as `passes.Skip`; what the engine will trace as one region each | `spans`: ran; the rest source |

Declared and not implemented (each raises `NotImplementedError`): `vm.compile_now`, `vm.effect`, `passes.ThreadRng`,
`Cfg.edit / guard / remove / inline / specialize / simplify / slice / raw`, the `Loop` edits, `Merge.guard`
(`inventory` prints the first two).

## What the engine promises

For programs in scope, a call of a compiled function keeps: the results' values, dtypes, shapes and devices
(bit for bit under the default list, within the stated tolerance under a list that lowers), with their
`requires_grad`, `is_leaf` and whether `grad_fn` is None; the exceptions the program raises; writes to program
state that outlive the call, made once and in the program's order, among them the version counter of a tensor
that was there before the call, the thread's grad, inference and autocast modes after the call returns or
raises, and the generator's state after a call that draws; which object a mutable result is, and that a result
which is a view of an argument shares this call's argument's memory; that hooks on modules run; the gradients a
`backward()` through or behind a region leaves in `.grad` (bit for bit under the default list); that a call
keeps nothing alive that the block dropped.

**Not promised**: which object an immutable value is; the version counter, `_base` or `grad_fn` class of a
fresh result; when a temporary dies inside a call (it is dead when the call returns), and when and in which
order finalizers and weak-reference callbacks run inside it; how often special methods without side effects run
(`__eq__`, `__hash__`, `__getattr__`); what tracing tools see; state another thread changes during a call; a
kernel, an override or a hook registered for an operator after a region that holds it was made.

**Out of scope** (refused where the engine can tell, nothing promised otherwise): code built on a library's
own namespace or library objects a program replaces; namespaces with keys that are not strings; special methods
with side effects the block depends on; state changed behind the interpreter's own bookkeeping.

A list that lowers with Inductor falls short of the promises in three places its documentation names (above, under
`Inductor`): the numbers drawn from the default generator are Inductor's, the version counter of an input
written in place counts Inductor's writes, and an exception that depends on the values an operator is handed is
not raised where nothing reads the operator's result, and is the compiled kernel's own where something does.
