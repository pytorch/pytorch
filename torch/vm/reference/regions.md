# `torch.vm.regions(fn)`: every state and every reason a region ends

`torch.vm.regions(fn)` returns one dict per place. A place is a block of a function (`"QUALNAME:bbN lines A-B"`), a
span of blocks (`"QUALNAME:span bbN"`), a call (`"QUALNAME line N"`) or a whole function. The report is
process-wide: it covers every function the engine ran, the library's included, so filter by the names of the
model's own functions (`torch.vm.examples._look.report(fn, only=(...))`).

Column "seen": **ran** = the example named prints this text on this build (`python -m torch.vm.examples.NAME
MODE`); **once** = a script printed it once on this build and no example pins it; **source** = the text is in
the engine's documentation or source and was not produced here. A row that an entry of `torch.vm.hints.HINTS`
matches carries the "what to do" of the skill's table as `hint`, and the section that says more as `see`.

## The fields of a row

| field | what it tells you |
|---|---|
| `state` | `region`; `too small`; `refused` (the trace depends on something a region cannot hold or check); `not yet` (the traced call ran code no call before it ran: the place is traced again, a bounded number of times); `gave up` (the traced run raised, or left the span by a way no earlier run took); for a call `not movable`; for a function `on CPython` |
| `why` | the reason in full; None for a region |
| `ops`, `inputs`, `constants` | of the region: the operators its traced run called, as the operator log recorded them (a composite operator such as `linear` is one; a region runs exactly these unless a pass takes its execution over, and a block pass is handed a graph in which they are taken apart), its inputs, and the weights it reads off modules (`constants`) |
| `variants` | how many regions the place holds: one per state it was traced in (a size, an object, a value) |
| `runs` | calls that ran a region. `runs` 0 with `variants` growing: every call is traced, none is reused |
| `time` | of a region only: what its entries cost the host, from the executor's clock (always on), as sums to read twice and subtract. `runs`; `check_us`: of those runs, from the entry's first instruction to the call of the region's function; `call_us`: from there to the results handed out; `turned_away` and `turned_away_us`: the entries that were turned away and what they took (more than the row's `misses`: a region that was asked and passed over for another counts here too). `turned_away` counts entries, one per region that was asked, not calls: a call can count several times, a call that is counted may still have run in another region of the place, and a call for which no region was asked is not counted. Not in it: the search for the region to ask, the executor between regions, the device (`profile kernels`) |
| `ahead` | of a region whose lowering names a run ahead only (`vm.lower_to`; `one_cuda_graph(ahead=True)`): how many calls had their replay launched ahead of the comparison of what the trace read and `kept`, how many `taken back` (the comparison failed: what the replay wrote was put back on the device, and the call is a miss; `taken back: the lowering's kept raised ...`: the launch was kept, the lowering did not hand out its results, and the call ran as one not launched ahead), and how many were not launched ahead, by reason (`no launch ahead: ...`). No other Python thread runs between a launch and its verdict; a thread of the program that is inside a tensor operator at that moment can read the launch's bytes before they are put back. For such a region `check_us` of `time` ends where its function has made the comparison |
| `misses` | calls a region's checks turned down, by what did not match (last table) |
| `effects` | the writes to objects that outlive it which the region makes again on every run, in order (`"setattr 'cell_xy' of a CellHead"`); only with `vm.passes.Effects()` or `cfg.take_write` (`effects effects`) |
| `values` | float arguments the region is checked on by value (`"arg 1 (float) == 0.5"`); other floats are graph inputs |
| `reads` | how many reads of state outside its arguments the region checks at its entry (`entry_cost`) |
| `traces` | `(state, why)` of every trace made there, in order |
| `notes` | what the block passes said (a pass that raised, a guard that held, a kernel left out) |
| `hint`, `see` | only on a row an entry of `torch.vm.hints.HINTS` matches: what to do, and the skill's section (`hinted diagnose`) |

Three things the rows do not say (`rows literal | store | iadd`):

- A `not movable` row is a judgement made while the function was optimized, and rows are never taken back. A call
  can have a row and still be inside a region. Trust the regions' `lines` first.
- A write is a cut, not a reason against the callers: a block that stores is `refused` and runs as written, and
  the functions it calls are regions of their own (`rows store`: `body` and `tail` are regions, the block of
  `store` is not). So count region RUNS per call, not refused rows.
- Rows whose `why` says `never ran` are code no call reached.

## state `not movable` (a call or an instruction): what ends a region there

The `why` is a chain: `%N Call -> f (own): %M Call -> g: %K <instruction> <reason>`. Read it from the END.

| the end of `why` | what it means | what to do | seen |
|---|---|---|---|
| `called <built-in function print>` (any C callable) | C code the engine has no word about; it runs where the code calls it | `pure_calls={"pure": (f,)}` if it only computes; else nothing | ran (`diagnose`, `constructs print_between`) |
| `%N StoreAttr(k) writes` | a store on an object that existed before the call | `vm.passes.Effects()` in front; `cfg.take_write`; a forward that stores nothing | ran (`effects default`) |
| `entered torch.nn.modules.module.Module.__setattr__ indirectly: ... called <slot wrapper '__setattr__' of 'object' objects>` | a store on an `nn.Module` goes through `Module.__setattr__`; this is what is left when a pass took the `StoreAttr` and not the writes inside `__setattr__` | take the writes of `Module.__setattr__` too (`effects take_write`) | once |
| `Module._call_impl.<locals>.inner: %N StoreDeref { slot: k } writes` | a module with a forward hook is called: the hook plumbing stores | nothing: hooks run as written; the layers on either side are regions if they are large enough | ran (`constructs forward_hook`) |
| `ToBool ran aten::is_nonzero, which reads a tensor's value` | `if t.any():`, `bool(t)`: a branch on tensor data. The work in front of it is in a region that ends there | nothing for one read; read once per K steps in a loop | ran (`diagnose`, `constructs branch`) |
| `torch.nonzero stops a trace: the count or the sizes of its results follow the data of its operands, not only their keys` | a result whose size follows the data | fixed shapes and masks | ran (`reasons nonzero`) |
| `Bytecode { ... }: BEFORE_WITH stops a trace: it looks up and calls __enter__ or __exit__ of an object whose class is not one of the listed context managers` | a `with` over a manager the engine has no rule for: a class of the program or of a library, a function under `contextlib.contextmanager`, a subclass of a listed class, `torch.inference_mode`. The list: `contextlib.nullcontext`, `torch.no_grad`, `torch.enable_grad`, `torch.set_grad_enabled`, `torch.autocast`, each while its class has the `__enter__` and `__exit__` it had when the engine first looked | the plain forward, where the manager changes nothing for the tensor work | ran (`constructs with_own_manager`) |
| `entered torch.autograd.grad_mode.no_grad.__init__ indirectly: %N StoreAttr(k) writes`; `called <built-in function _set_grad_enabled>` | `with torch.no_grad():` (`@torch.no_grad()`, `torch.enable_grad()`, `torch.set_grad_enabled`) entered under the OTHER grad mode. Entered under the mode it sets, it ends no region (`constructs with_no_grad`, `decorator_no_grad`: 1 region run per call) | call the function under the mode its block sets; else nothing: a region on each side | ran (`constructs with_no_grad grad`, `rows with_block`) |
| `entered torch.amp.autocast_mode.autocast.__init__ indirectly: ... called <built-in function get_autocast_dtype>`; `... called <built-in function is_autocast_cache_enabled>` | `with torch.autocast(...)`: the manager's own code calls C functions the engine has no word about | the plain forward where the block's autocast state is the caller's | ran (`constructs with_autocast_off`) |
| `entered torch.nn.modules.container.ModuleList.__init__ indirectly: ... called <slot wrapper '__setattr__' ...>` | a sliced `ModuleList` that outlives the call (it is stored or handed back). A slice that is iterated and dropped (`for layer in self.layers[:n]`) ends no region: a store into an object the call makes and drops is none (`constructs sliced_modulelist`: 1 region run per call) | do not keep the slice | once |
| `called <method 'set' of '_contextvars.ContextVar' objects>` | a context variable is set (a decorator of a library's forward does it) | the plain forward | ran (`constructs contextvar_set`) |
| `called <method 'append' of 'list' objects>` | a container changed. It keeps that function's own blocks apart; the caller's region usually contains all of it | nothing if a caller holds the region | ran (`rewrites own_list before`) |
| `Binary(13) changes its left operand in place` | `items += [...]` on a container the frame did not make | as for `append` | ran (`rows iadd`) |
| `called a function behind functools.lru_cache, whose cache no region checks` | the cache is state no region checks | compute the value where it is used | ran (`rewrites lru_cache before`) |
| `called <built-in function id>: what it gives is which object its operand is, and the region is not found by that object` | `id()` / `hash()` of an object (C bookkeeping such as `inspect.signature`) | `pure_calls={"pure": (f,)}` for the function that calls it | ran (`pure_calls plain`) |
| `called <method 'apply' of 'torch._C._FunctionBase' objects>` | a custom `autograd.Function` | nothing: regions on either side | ran (`reasons autograd_function`) |
| `Bytecode { ... } runs a backward, which writes .grad and frees the graph it went through`; `entered torch.autograd.backward.<locals>.<genexpr> but has no clone`; `called <built-in function copy_context>` | `loss.backward()` | nothing: a cut (the skill's section on training) | ran (`reasons backward`) |
| `called <built-in function set_eval_frame>`; `ValueError: it is code of a compiler or of a function transform, which runs on CPython` | code of `torch.compile` or of `torch.func` (the optimizer's `zero_grad` and `step` are wrapped in it) | nothing | ran (`training written`) |
| `called <function body at 0x...>` | a function kept on CPython by `vm.passes.Skip(body)` | take `Skip` out | ran (`skip_elide skip`) |
| `IterNext has for an operand a tuple_iterator (an iterator this code did not make: taking its items advances it)`; `Yield isn't pure` | an iterator from outside, a generator | nothing | ran (`reasons backward`) |
| `called something unknown (never ran; ...)` | the call was never reached | ignore | source |

## state `refused`: the place was traced (or looked at) and can be no region

| `why` | what it means | what to do | seen |
|---|---|---|---|
| `it stores into something that outlives it (line N: %k StoreAttr(j)), so it runs as it is` | the block stores an attribute, a global, a cell, or an item of a container it did not build. Its own tensor operators run one by one | `Effects()` in front; `cfg.take_write`; a rewrite | ran (`diagnose`, `rows store`) |
| `the operator log of its run is no graph at operator N: reads-value (aten::item)` | `.item()`, `float(t)`, `int(t)`, `.tolist()` in the middle of the block: the whole block runs as written (functions it calls are still regions) | the work on each side in a function of its own | ran (`constructs item`, `item_split`) |
| `the operator log of its run is no graph at operator N: data-sized (aten::index)` | a mask index (also `masked_select`, `unique`, ...) inside the block | fixed shapes: `where`, masks | ran (`reasons mask_index`) |
| `the operator log of its run is no graph at operator N: data-sized (aten::geqrf)` (any operator) | before an operator is in a region the engine calls it once, in the form it was called (the overload and the kinds of its arguments), on stand-ins that have sizes and no memory. One that does not run there is held out of every region: its sizes or the number of its results follow memory its kernel reads (`tensor_split` by a tensor of indices), or it has no kernel for stand-ins (`geqrf`) | nothing: the block runs as written; the work around the operator in functions of their own | ran (`reasons stand_in`) |
| `it calls torch._C._set_grad_enabled at line N of set_grad_enabled.__init__ with another mode than the thread has: a region holds such a call only where it sets the grad mode to what the thread has` | a block that changes the grad mode sits inside the place | as for the grad mode above | ran (`constructs with_no_grad grad`) |
| `an output is a range` / `a _lru_cache_wrapper` / `a ContextVar` / `a Scope` / `a local function Optimizer.zero_grad` / `a Field` | the block would hand on an object a region cannot make again: an iterator, a bound method loaded for a later call, a context manager of a class the engine has no rule for, a field of a library's output class | keep that object out of the block that does the tensor work: a function of its own for the tensor work | ran (`reasons out_range`, `constructs contextvar_set`, `constructs with_own_manager`, `training written`); `a Field`: source |
| `it reads a tensor's .NAME (in F, line L)` | an attribute the program put on a tensor object, or a fact no check covers | read it outside the tensor work | ran (`reasons tensor_attr`) |
| `a torch function mode is on` | no region is traced or entered under a `TorchFunctionMode` | nothing | ran (`reasons function_mode`) |
| `it is found by which object (or value) an argument is, and that was another on every call: its regions never ran, so they were dropped and the place takes no new one` | three traces in a row were each for a key that never came again: an int that counts up, an object made per call | keep the counter in a tensor; make the argument stable | ran (`reasons changing_int`) |
| `most regions traced at its place never ran again (each call differs in what a region is traced for: a size, an object, a value), so those that never ran were dropped and the place takes no new one` | the place's regions were traced and not reused: a new input size on every call | pad the sizes to buckets | ran (`reasons changing_size`) |
| `its outputs share a container` | a list made and appended to in one straight-line block | nothing: the block runs as written and is right | ran (`append_list lost`) |
| `it runs line N of F, which no call before it ran, and which did more than compute when it was observed` | the traced call was the first to take a branch that has an effect | warm up in the states callers use | ran (`unseen_code branch`) |
| `it holds a call that a pass merged into it to be run as it is, and the call is handed a Box` | `cfg.merge_across` kept a call that takes an object | give the helper tensors only; or `take_write` | ran (`merge_across_limits object_arg`) |
| `its graph calls opaque('note'), which is no operator, and what a lowering makes has its tensors' own elements` | a region with a call kept by `cfg.merge_across` under a list that lowers | `take_write` / `Effects()` instead | ran (`merge_across_limits inductor`) |
| `it hands C code a torch._C._TensorMeta, whose state no check covers (in _make_grads, line L)` | inside `torch.autograd`'s own `backward` | nothing | ran (`reasons backward`) |
| `it makes a tensor that requires grad, which a region makes without (in F, line L)` | a block run under `torch.no_grad()` made a tensor that requires grad | compute on the weights' values (`w.detach()`) in such a block | once (a hand-written training step on `nn.Parameter`s) |
| `a frame that is not the body's ran under it (X.__del__ of M ... between two instructions)` / `(... when the trace let go of what it held)` | a finalizer or a weak reference's callback ran while the block was traced | `gc.collect()` before the first call; the place may be traced again | once (under a lowering) |
| `it raises into a handler taking values it made` | a `try` whose handler uses values of the block | the plain forward | source |
| `it changes a list it was given`, `... a tensor that is not strided`, `the traced run raised ErrorType` | a container changed inside the trace, sparse tensors, an operator that raised | nothing | source |

## state `too small`

| `why` | what it means | what to do | seen |
|---|---|---|---|
| `N ops, fewer than 4` | traced, and the trace had fewer than 4 operators | nothing if a caller's region holds the work; `cfg.merge_blocks` if it must be a region (`cfg_pass blocks`) | ran (`schedule one_round`) |
| `1 op, fewer than 2` | never traced: the block ran fewer than 2 operators | the same | ran (`schedule one_round`) |

A model whose every layer is `too small` with no region above them was looked at too early or with too few purity
rounds: the stock schedule (5 purity rounds, regions from call 24: `inventory`) makes one region of such a model where
one round makes none (`schedule one_round | five_rounds | stock`). Or a cut sits between the layers: a hook, a
`with` over a manager the engine has no rule for (above).

## state `on CPython`, `not yet`, `gave up`

| row | what it means | seen |
|---|---|---|
| `on CPython`, `where` `every function`: `N frames arrived while a tool was set through sys.settrace, sys.setprofile or sys.monitoring: CPython ran them, so that the tool was told of them` | a profiler, a debugger or a coverage tool was set: nothing you measured under it is the engine | ran (`profiler`) |
| `on CPython` for one function | no plan could be made for its code | source |
| `not yet` | the traced call ran code that no call before it ran; the next call is observed and the place traced again | source |
| `gave up`: `its run left the span by another way than its trace is for`; `the traced run raised ErrorType` | the traced call took a path no earlier call took, or the trace raised | source |

## `misses`: what a region's checks turned a call down for

| key | what changed | seen |
|---|---|---|
| `read: a namespace or a container` | a global, a module's attribute or an item the trace read is another object. On EVERY call (`runs` 0): the region reads something the program stores anew at each call | ran (`effects default`, `reasons global_read`) |
| `read: a class` | a class attribute or a method was changed | ran (`rewrite_stores probes`) |
| `read: a constant that was to stay unwritten` | a weight under `vm.Unwritten` was written to | ran (`unwritten write`) |
| `arg i (float)` | a float argument the region is checked on by value had another value | ran (`reasons float_compared`) |
| `Aligned(64)` (any check a pass asked for) | a guard of a pass's version failed: the version below ran | ran (`guards aligned`) |
| `read: the class, shape, dtype, device or requires_grad of a constant`, `thread state`, `arg i's structure`, `how its tensors share memory`, `read: where the data of a constant is` | a weight's metadata, the grad or autocast mode, a container's shape, the overlap of inputs; the last only of a run launched ahead (`ahead`): a weight's data was rebound between the entry's look at it and the launch, which was taken back | source |

A call for another input SIZE is no miss: the place gets another variant, up to 16 variants per key and 128 keys
in the stock list (`inventory`; `variants_keys layers | keys | sizes` shows both bounds on a short list). A loop written inside one frame gets one variant per
iteration of the call that is traced first, and a `while` loop two places; the same step called from a frame of its
own is one variant (`loop_frames for_in_frame | while_in_frame | own_frame`).
