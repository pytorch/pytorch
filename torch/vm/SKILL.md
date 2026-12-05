---
name: optimize-with-torch-vm
description: Raise a PyTorch model's measured throughput with torch.vm without shipping a wrong result. Use when asked to "optimize this model with torch.vm": to get a model, a decoding loop or a training step into one region (what the profile and torch.vm.regions say, a pass list, a rewrite), to find where the time inside a region is (the executor's clock, kernel times), to write a kernel, a loop driver or a specialisation for it, to try and prove a candidate on one region of the running program (torch.vm.trial), and to check and measure the result.
---

# Optimizing a model with torch.vm

`torch.vm(fn, passes=...)` runs `fn` on an executor for CPython bytecode. Where the Python of a block of a
function (or of a span of blocks) only computes, its tensor operators are recorded: such a place is a REGION, and
later calls enter it after its entry checks (the tensors' types, the state the code read) and make one call
instead of running the Python. The pass list decides what a region runs: under `vm.DEFAULT_PASSES` the operators
its traced run called (eager's results bit for bit), under `vm.FAST` what Inductor compiles of them, as CUDA
graphs that read the weights where they are.

**The work, in the order it pays.** First START FROM THE LIBRARY (below): what ships for your kind of workload.
1. GET ONE REGION per call (section 1). Minutes: the profile's second line names each move.
2. MEASURE where the time inside the region is (section 2): its entry against the step, each kernel in the step.
3. WRITE THE CANDIDATE (section 3): a kernel of your own, a loop driver, a specialisation.
4. TRY AND PROVE IT IN PLACE (section 4): `vm.trial`, on the one region, in the running program.
5. CHECK THE STATE, THEN MEASURE IT like for like (section 5). Then step 2 again.

Step 1 is soon done and gains the least: one region takes the Python between the operators away, and what is
left is the kernels, the loop around them and the entry. From there a gain is code you write for the region,
chosen by a measurement and kept on a proof: steps 2 to 5 are where the work is.

Where a statement comes from. "(`NAME MODE`)" is an example: `python -m torch.vm.examples.NAME MODE` prints what
the sentence says, on the CPU, and every figure in this text is one an example prints:
`python -m torch.vm.examples.check_claims` reruns all of them and compares with the record of this build. A
statement without an example is from the engine's documentation; nothing here was measured on a GPU, and what
a move is worth is yours to measure.
Pages: `python -m torch.vm api | regions | rewrites | library | profile | checks | check`.

**Start from the library.** `python -m torch.vm library` is ONE screen of what ships, by what you need: passes
that move a cut, lowerings, kernels with their regime, presets, a kit, the device's constants
(`library_catalog page`); `python -m torch.vm library NAME` has one entry's knobs, guard and example. A preset
is one call that returns the pass list to try first for a kind of workload, every parameter of what it names
a keyword: `torch.vm.library.presets.suggest(model)` names one for a callable or a module, or says none
(`library_catalog suggest`). Compile with it (`library_catalog convolution_inference`), THEN take the profile:
`NEXT:` names what the preset left, and ends in `a preset exists for this: ...` where the report shows the
signs of one. `python -m torch.vm numbers`: this machine's constants, measured in under a minute.

## 1. Get one region

Start the program once with `TORCH_VM_PROF=prof.md` in its environment (section 10) and read line 2 of `prof.md`:
`NEXT: the largest cost -> the move (the row's handle; the section here)`. While regions are missing the move is
one of three: a parameter of the pass list, a rewrite of the construct the row names, a library component written
again as plain Python. Make it and start the program again the same way; part 6 of the new report says what moved
(`profile default`, `profile move`). Repeat until ONE region run per call holds the step's operators (part 1), or
the step's time is the GPU's and not the host's. By hand, what the profile does:
- One compiled function per process: the report and a pass list's switches are process-wide (`two_programs`).
- `fn = torch.vm(f, passes=vm.FAST)`, kept, and called 40 times before you look or time: regions are traced from
  call 24 and code without regions is left to CPython from call 35 (`inventory`, `schedule stock`). A list that
  ends in a bare `vm.passes.Inductor()` compiles without CUDA graphs: the fast list adds them.
- `vm.regions(fn)`: a row per place with the engine's reason and its move as `hint` (section 9); filter by your
  functions' names and count region RUNS per call (`effects default` shows how). `vm.explain(fn, view="fx")`:
  versions, guards, notes, graphs. Under a profiler or a debugger every frame runs on CPython (`profiler`).

What the rows say, and the move:
- **A. A layer stores per-call values on itself**: `refused: it stores into something that outlives it (line N:
  ... StoreAttr ...)`, and a region with `runs` 0 and `misses {'read: a namespace or a container': n}`. Name the
  stores pass in FRONT: `passes=(vm.passes.Effects(), *vm.FAST)`; behind a block pass it raises
  (`effects order`). On the example model 2 region runs per call of 7 operators each become 1 run that holds 52,
  with the results and the stores equal to eager's on every call (`effects default`, `effects effects`).
- **B. Every operator is in a region, but a call runs several**: something between them still cuts. On this
  build: a `with` whose manager the engine has no rule for (a class of your program or of a library,
  `torch.inference_mode`), `torch.autocast`, a block that CHANGES the grad mode (`with torch.no_grad():` in a
  function called with gradients on), a context variable set and reset: 3 region runs where 1 is possible
  (`constructs with_own_manager`, `with_autocast_off`, `with_no_grad grad`, `contextvar_set`). The move is the
  plain forward (section 7); for the grad mode, call the function under the mode its block sets. NO cut any
  more, so nothing to rewrite: `with torch.no_grad():` and `@torch.no_grad()` in code that runs without
  gradients, a sliced `ModuleList` (`self.layers[:n]`), an object the call makes and drops: 1 run
  (`constructs with_no_grad`, `decorator_no_grad`, `sliced_modulelist`, `dataclass_dropped`).
- **C. Shapes or values follow the data** (a batch that shrinks, a cache that grows, a counter passed as a
  number): `variants` that keep growing, `most regions traced at its place never ran again`, `torch.nonzero stops
  a trace` (`reasons changing_size`, `reasons nonzero`). No pass list helps: rewrite the LOOP (sections 3 and 7).
- **D. One region already**: section 2.

**A library component that hides the step.** Time outside regions is out of reach of every pass, lowering and
kernel. When the rows that end regions are in one library class, no parameter and no declaration brings the
step in: under `torch.distributed.fsdp.fully_shard` NONE of a training step's operators is in a region, and the
rows are in `FSDPParamGroup` and `FSDPState` (`opaque fsdp_wrapped`: one rank, CPU). Such machinery (hooks and
state swapped on modules at every call; a fused or C++ implementation behind one call) is REWRITTEN AS PYTHON
THE EXECUTOR RUNS: the mechanism, not the model, behind the interface its users call, sized first and checked
against the original. `opaque fsdp_plain`: the forward and the loss are one region, and 60 steps' losses, the
weights after them and the gradient the optimizer is given are the wrapped model's, bit for bit (rewrites, R8).

## 2. Measure: where the time inside the region is

With one region per call the same report says where the time INSIDE it is. The executor keeps a clock at every
region entry, always on, and the report reads it over the measured calls:
- **The parts of a call.** Part 1 has the host's time inside regions (the clock), the host's time outside them
  and, on a synchronized step, the wait for the device behind the host's work. Line 2 names the largest of them
  by those numbers, or says that it cannot tell: where the regions' rows count runs that are not the step's,
  where timed runs fell among the measured calls, and where the time is outside regions, which the report does
  not have by line. Where it is the entry, line 2 is `NEXT: the entry of R1 costs the host ... of the step's ...
  (a run: checks ..., call ...)` (`profile kernels`), and its move goes by the larger of the two only where one
  is clearly larger ("about equal" otherwise). `checks` is what the executor asks before it calls (the
  arguments' tensors, the thread's state, what the trace read): it grows with the region's weights and reads
  (`entry_cost 4 | 64`: 8 and 128 weights). `call` is the region's function to the results handed out: launches,
  copies, writes made again. Where the wait is the largest part the step is the device's, the entry is not
  named, and timed runs say which kernel.
- **Each kernel IN THE STEP.** Started again with `TORCH_VM_PROF_KERNELS=3`, runs of each region are made under
  PyTorch's profiler, as the runs of the program's own calls that they are: the step's inputs, its cache state,
  a CUDA graph replayed as in any run. A region's first runs under the profiler are slow and are not kept; a
  kernel's time is the median of the runs behind them. Part 3 has each region's kernels with their launches and
  line 2 names the largest: `NEXT: kernel aten::mm in R1: 1 launch, ...` (`profile kernels`). On the CPU a time
  is an operator's own under the profiler and carries what the profiler costs per operator, so an operator is
  named only where the operators' sum fits inside the region's call (`3 timed runs; their sum ... fits the
  call's ...`), it is no view, and it reads well above what an operator that does nothing read in that process
  (part 7 has it); otherwise line 2 names the entry and says why no operator is named.
- **In the program**: a region's row of `vm.regions(fn)` has `time` (`runs`, `check_us`, `call_us`, `turned_away`,
  `turned_away_us`: sums, so read twice and subtract; `turned_away` counts entries, one per region that was asked, not
  calls), `vm.explain(fn)` says them per run, and `vm.kernel_times(fn, calls=3)` asks for timed runs that
  `vm.kernel_times(fn)` reads once they are made (`asked` of a row: how many are left; `calls=0` takes a request back).
- **The device waits for a region's entry**: `check_us` of a region whose run is one replay
  (`torch.vm.library.one_cuda_graph`) is time the device is idle at the start of every call. `one_cuda_graph(ahead=True)`
  (a keyword of `decode_step.passes` too; off by default) starts the replay ahead of the comparison of what the trace
  read and takes it back on the device where that fails; `ahead` of the region's row counts the launches kept, taken
  back and not made, each by its reason. Read the module first: which rows a kernel writes, and that it does not stop
  the device on what it reads, stay its author's word there.

Three rules, each learned by getting it wrong:
- **A kernel timed alone is not evidence**, for it or against it. What it saves alone, the kernels that read its
  result can lose (another layout, a cold cache). Rank by the time in the step; with your kernel in, time the
  region's kernels again. And a few timed runs do not order kernels of a few microseconds: run by run such a
  time moves by more than its own size (part 7 says how far).
- **A step's time is taken from a start without kernel timing.** Timed runs carry the profiler and wait for the
  device, and the measured calls begin behind them. On a device every host time of a process that timed kernels
  stays higher afterwards (on the CPU it does not): part 6 says when only one of two reports timed kernels
  (`profile kernels`), and on a device it then compares no time of the two.
- **What varies from call to call is yours to count**: how many rows of a batch still run at each step, which
  sizes occur. The report does not have it: count it on a few calls before you choose a specialisation.

## 3. Write the candidate

**A kernel of your own**, in the place of the operators the measurement named. It goes in through a block pass
(a function of the region's graph and its input types that returns the graph, named in the list behind
`*vm.DEFAULT_PASSES` and in front of the lowering): `vm.Kernel(nodes, your_function, args)` says which nodes the
kernel replaces, and `vm.swap_checked(gm, kernels)` puts it in only where it gives what those nodes gave on the
traced run (`checked_swap checked`); `vm.swap(ops, kernel)` finds a run of operators by name and compares on the
region's first calls (`swap right`). `python -m torch.vm kit NAME` writes one as four files that run as
generated (`kit`): the kernel (CUDA source, one operator, PyTorch's operators off CUDA), its pass with its
guard, its test, and its trial, which tries an edit in seconds. A check's limits: `python -m torch.vm checks`.

**A loop driver**, for a loop each of whose steps is a region run. The state of the loop lives on the device
(tokens, lengths, which rows still run, the step: tensors written in place, so that no Python number that changes
enters the region); ONE function makes K steps, so that a region run holds K of them (12, 3 and 1 region runs for
12 steps at K = 1, 4 and 12: `steps_per_region 1 | 4 | 12`); the exit ("does any row still run") is read once
every K steps, because each read waits for the device; and the K steps are called from a frame of their own,
since a loop written inside one frame gets a variant per iteration (`loop_frames`).

**A specialisation**: compute only what is used. Find WHAT varies before you choose (section 2, the third rule):
a variant for a case that does not occur is a build for nothing.
- When the rows of a batch finish at different steps, hand the kernel which rows still run (a mask), or their
  count, as an INPUT: one region then serves every count. A count that reaches the region as a Python number,
  or as a size, makes a region per count, each traced and, under a list that lowers, each built: 1 variant for
  a mask or a count in a tensor, 6 variants for 6 counts as a number (`rows_running mask | count | sliced`); a
  number that never repeats gets none (`reasons changing_int`).
- A shape that varies by the data (a batch that shrinks, a cache that grows, `nonzero`, a mask index) is a
  rewrite of the loop to fixed shapes with finished rows masked, not a pass: such places are refused or never
  reused (`reasons changing_size`, `reasons nonzero`, `reasons mask_index`).

Smaller candidates, as a rule: a graph pass in front of the lowering (`block_pass`: exact passes keep eager's
bits; once the forward is one CUDA graph the kernels are the floor, and Inductor's options move little), and a
lowering bound to the region's weights (`lower_bind`). The library's page lists both under "a lowering".

**When the BUILD of a region is in your way** (a list that lowers hands Inductor the whole graph: N layers
alike, K steps of a loop in one region, and again for every candidate of a trial): name
`vm.passes.InductorSegments(config)` in the place of `vm.passes.Inductor(config)`. It cuts the graph into
consecutive pieces and compiles each KIND of piece once per process: six layers alike are 8 pieces of 3 kinds,
equal to the whole lowering bit for bit, and a second stack of such layers compiles nothing (`segments`). The
price is fusion: no kernel is fused across a cut (the row of `vm.explain` counts the kernel calls): measure
the step. A graph without a repeat of blocks of 8 nodes or more (a piece is a call of its own, about 45
microseconds where no CUDA graph replays the pieces), or one that draws, is lowered whole, and the row says why.

## 4. Try and prove it in place

`vm.trial` puts a candidate into ONE region of the running program, compares it with the operators the region
RECORDED on calls the program itself makes, and times both forms in turn on those calls:

```python
row = next(r for r in vm.regions(fn) if r["state"] == "region" and "MyModel" in r["function"])
t = vm.trial(fn, row, passes=(my_pass,))    # or kernels=lambda gm: [vm.Kernel(...)]; arms the region
for batch in next_batches: fn(*batch)       # its next 8 runs are kept (entries=8, up to 64)
print(t)                                    # RIGHT or WRONG and where; both forms' time per run; what it held
t.keep()                                    # the region runs the candidate; t.revert() takes it out
```

What it gives is the PROOF on your program's own calls and both forms' time per run, in one report
(`trial right`). The candidate is lowered when the trial settles: that is the lowering's own seconds, without
the trace and the warm-up a build has in front of it; a candidate the region was tried with before, and a pass
handed a graph it was handed before, are not run again (`fresh=True` runs them: for code changed behind the
same objects). `passes` stand in the place of the region's block passes; no other region is built again, and
nothing the program can see is computed twice (the example's counter stays eager's).
- **RIGHT means** equal to the region's recorded operators on every kept entry (the results, where each is and
  how it is laid out, the tensors the region writes), bit for bit, or within the dtype's tolerance
  (`vm.tolerance(dtype)`) for a candidate that records a tolerance or is a lowering. WRONG names the entry, the
  result and the element (`trial wrong`), lists the largest difference of each tensor, and `keep()` refuses.
- **How right is judged is yours to state**: `rtol=` / `atol=`, or `judge=f(reference, candidate, entry)` for
  your task's own rule (the most likely tokens equal); it returns None or the sentence that says what is wrong.
  A kernel of reduced precision is far from the operators it replaces and no further from the truth:
  `judge=vm.no_worse(2.0)` holds its error against a float64 run of the region's operators to twice the present
  form's (`trial judge`). BY DESIGN that lets one element through that is off by less than twice the present
  form's LARGEST error in its tensor, which can flip an argmax: for a state you keep, make your own rule the
  judge and ask `vm.no_worse` from it. Under every tolerance and every judge a NaN or an infinity where the
  operators give a finite number (or another one than theirs) is WRONG.
- **Not proved**: an input the program did not make while the trial was armed (a kernel that is wrong only
  there is kept: `trial unseen`; arm it over the states that matter); gradients. An entry whose tensor the
  program wrote since is dropped: by its version counter, and by a digest of its bytes for a write that moves
  none (`x.data.copy_(...)`, `x.numpy()[:] = ...`).
- **A form BOUND to memory the region writes is tried in place** (`trial bound`): one recorded CUDA graph that
  reads the weights and a cache where they are and writes the cache, which is what a tuned decoding step ends
  on. Each replay runs in the program's own memory with the entry's state written in; the program's bytes and
  version counters are put back behind it. Calls of compiled functions on other threads WAIT while a trial
  settles (the report says how many and how long), so a judge, a pass or a kernel takes no lock such a thread
  may hold; an interrupt ends the settle with the door open and the memory put back. The settle needs device
  memory (the report's "while it settled" line: 4 GB for a 2.5 GB bfloat16 decode step under `vm.no_worse()`;
  `vm.no_worse(reference="float32")` and fewer `entries` need less). **Refused** (`vm.TrialRefused` says why): results that carry gradients
  (any forward with trainable weights outside `torch.no_grad()`), a region that draws, a call a cfg pass merged
  in; asked on a thread in another state than the region is entered under, the trial says so and stays armed.
- **A candidate writes nothing it is handed**: a write to a weight or an input in place has written the
  program's own tensor: the trial stops at that replay, does not time the candidate, and names every tensor it
  could not put back (it holds no copy of what it hands read only); the report's last line is a comparison. `t.held()` is the bytes of the trial's
  COPIES (the kept entries' inputs stay alive too and are not in that number). `t.keep()` covers the regions
  of the place alive then: once a weight is replaced or its dtype or `requires_grad` changes, the place is
  traced again and runs as built, and `vm.explain` lists that region.

## 5. Check the state, then measure it like for like

A trial proved one region on the calls the program made. Before a number counts, check the STATE you would ship:
`torch.vm.check(compiled, as_written, inputs)` runs both beside each other, as they are and under 23 changes made
after warm-up (weights, hooks, modules, shapes, `train()`, modes): per change `same`, `DIFFERS at call k: what`, or
how many calls ran as written, a cost (`check sound`, `check stale_weight`, `check hook`; `python -m torch.vm check`).
Then your task's own accuracy rule, on a fresh start. A row with a wrong output counts for nothing.
- **One process, like for like**: eager, any other compiler's best mode and your list on the same calls after
  the same warm-up (40 calls at least), with a warm Inductor cache; your number is the ratio inside that
  process. Take the median of several processes, with no profile, no kernel timing and no trial in them.
- **Synced and unsynced tell different things.** Synced (the caller waits for the GPU after every call) is the
  kernels plus your host time per call; unsynced (calls back to back, results kept by the caller) hides host
  time behind the GPU. A result handed out must stay the caller's: a buffer the next call writes again fails the
  unsynced comparison. On a GPU, synchronize before you read a clock.
- **Spread before a claim**: a difference inside the rounds' spread is not a gain; an untimed look says "one
  region or none", never a percentage. Pin to cores that share a cache. `timeline original | rewritten` times
  the example model by hand: 2 region runs per call before its stores are handled and 1 after.
- **Take the move out once**, alone, and measure again; write down what it measured and where you were blocked.

## 6. Soundness

1. **A region replays the tensor operators of ONE traced run.** A pass may assume each tensor input's class,
   dtype, device, sizes, strides and `requires_grad`, how the inputs share memory, and the grad and autocast
   modes: the entry checks them. It may NOT assume a weight's content: weights are read in place so that an
   update is followed. Keeping anything derived from a weight needs `vm.guard(gm, node, vm.Unwritten())`, which
   holds once per tensor and does not see a write through an address taken earlier (`unwritten poke`).
2. **`Effects()`, `cfg.take_write`, `cfg.merge_across` and `pure_calls={"pure": ...}` are your promises about the
   program**: a wrong one is a wrong result, because the engine then stops looking. Compare the stores too.
3. **Take a weight only through `input_types[i].const` or `bind`**: regions with the same graph (6 layers of
   one class) share what the list made, unless a pass read the weight that way (`pass_shared plain`, `const`).
4. **A kernel goes in through a check**, because a kernel that is nearly right passes every look:
   `vm.swap(ops, kernel)` runs the replaced operators too on the region's first calls and raises `vm.Mismatch`
   (`swap wrong`); `vm.swap_checked(gm, kernels)` compares once on the traced run's values and leaves a kernel
   out with a row in `vm.explain`; `vm.trial` compares on the program's next calls (section 4).
5. **A check must not run a write or a draw again.** The engine's checks run no operator a second time that
   writes memory the graph did not make, or that draws: a region that writes program state in place leaves it
   as eager does (`checked_swap checked`: the counter reads 12 after 12 calls). The price: a kernel whose value
   depends on what such memory held BEFORE the graph's last write to it is left out, with the reason in
   `vm.explain` (`checked_swap before_write`). A check you write yourself keeps the same rule.
6. **Keep the order of writes and draws, introduce no error** (a graph that raises, raises to the block's
   caller), **and launch nothing before the entry checks**: a replay started earlier advances the default CUDA
   generator for a call that is then turned away (`python -m torch.vm checks`).
7. **A pass that raises is dropped for that region only**, with a warning and a note: read the notes after
   every change (`guards intermediate`). Run your checks BEFORE a measurement counts (section 5).
8. **What the engine promises** for programs in scope (results, exceptions, writes to program state, the
   thread's modes, hooks, gradients), what it does not, and where a list that lowers falls short of it: the
   last section of `python -m torch.vm api`.

## 7. Rewrites: when you see X, use Y

A rewrite keeps the same model object, reads every weight and attribute when it RUNS, still makes every store the
original makes (or you have shown that no caller and no check can tell), calls the original where its assumptions
do not hold (a hook, another class), and is checked against the unmodified model in every state a caller can put
it in. Before and after code: `python -m torch.vm rewrites`.

| when you see | use | example |
|---|---|---|
| a model's forward through a library's wrappers: output dataclasses, a context manager the engine has no rule for, autocast, a context variable set by a decorator | plain forward: the same submodules in the same order from one function, the original where a hook or another class is in the way | `constructs with_own_manager`, `with_autocast_off`, `contextvar_set` show the cuts |
| a decoding loop whose batch shrinks and whose cache grows | static loop: a fixed batch with finished rows masked, a cache of fixed size, sizes padded to buckets, the state in tensors, K steps per read, each iteration from a frame of its own (section 3) | `loop_frames`, `steps_per_region`, `rows_running`, `reasons changing_int` |
| a layer that stores per-call values on itself | `Effects()`, or a forward that returns what it would have stored and stores it after the tensor work | `effects effects`, `rewrite_stores rewritten` |
| a decode step over a static cache: attention of one new position over a cache whose heads are repeated, a few rows times several weights of one input (query, key, value; gate, up) | the library's recipe, through the preset that names it: the plain forward of the step, and kernels that read the cache where it is and make a layer's products few launches; what they cost in error is measured and listed | `library_catalog decode_step`, `library_decode recipe` |
| `.item()` in the middle of straight-line tensor code | the work on each side in a function of its own: a refused block becomes 2 regions | `constructs item`, `item_split` |
| `functools.lru_cache` on a function of sizes | compute it where it is used | `rewrites lru_cache before`, `after` |
| a library component that works through hooks and state swapped on modules | its mechanism as explicit calls (section 1) | `opaque fsdp_plain` |

Do not rewrite what a region already holds (section 1, case B), nor `t[i] = v` on a tensor the call made, a
list built with `append` and handed out, a dataclass or a dict made and read, `enumerate`, `zip` (`constructs
subscript_store`, `list_handed_out`, `dataclass_dropped`).

## 8. A training step

`loss.backward()` is a cut: it writes `.grad` and frees the graph it went through. What was run (`training MODE`):
- As usually written, the block that computes the loss also loads `optimizer.zero_grad`, and is refused (`an
  output is a local function Optimizer.zero_grad`: `training written`). With the forward and the loss in a
  function of their own that function is one region, the optimizer's update another, and the weights after each
  of 60 steps are eager's bit for bit under the default list, as are gradients (`training split`, `training grads`).
- `(*vm.DEFAULT_PASSES, A, vm.passes.Autograd(), B, vm.passes.Partition(), C)`: A sees the forward graph, B the
  joint graph, C the forward and the backward graph (`autograd_stages`); with `vm.passes.Inductor()` as C both are
  compiled and the weights stay close to eager's, no longer bit for bit (`training split_fast`, CPU).
- ONE region for the whole step needs the backward as tensor work (the gradients written out by hand, the update
  in place): one region of 40 operators, bit for bit the same step under eager (`training manual`). It is a
  rewrite to prove against autograd, model by model. A region whose results carry gradients cannot be tried in
  place (section 4): compare gradients and the loss curve over hundreds of steps with eager's on a fresh start.

## 9. What the rows say

A row of `vm.regions(fn)` is a place: `state` (`region`, `too small`, `refused`, `not yet`, `gave up`, `not
movable` for a call, `on CPython`), `why`, and for a region `ops`, `constants` (weights), `variants`, `runs`,
`misses`, `time`, `effects`. Read a `why` from its END: the last instruction decides, the callers in front of it
are listed because of it. A write is a cut with regions on both sides: trust the regions' line ranges (`rows
store`). A row that an entry of the table (`torch.vm.hints.HINTS`) matches has its last column as `hint` and the
section as `see`, and `vm.explain(fn)` prints both (`hinted diagnose`). Every state: `python -m torch.vm regions`.

<!-- hints: begin (generated by python -m torch.vm.hints --write) -->
| what you see | what it means | what to do |
|---|---|---|
| many rows inside one library class (`FSDPParamGroup`, `FSDPState`): `... unsafe_setattr_param: ... writes`, `... a torch._C._distributed_c10d.ProcessGroup (not shown to be only read)` | an opaque component: machinery that works through hooks, callbacks and state it swaps on modules at every call. None of the step may be in a region | size it, then write the mechanism again as plain Python with explicit calls; a collective stays one opaque call (section 1, a library component; `opaque fsdp_wrapped`) |
| a region with `runs` 0, `variants` growing, `misses {'read: a namespace or a container': n}` | it reads something the program stores anew at every call (a grid a layer keeps on itself): each call is traced, none is reused | compute that value into a local (a rewrite), or let the region carry the store: `vm.passes.Effects()` in front of the list (section 1, case A; section 7; `effects default`) |
| `values ['arg 1 (float) == 0.5', ...]`, `misses {'arg 1 (float)': n}` | the code compared or converted a float argument: one region per value | nothing if the values are few; else keep the float out of the comparison (reference regions; `reasons float_compared`) |
| `refused: it calls torch._C._set_grad_enabled ... with another mode than the thread has: a region holds such a call only where it sets the grad mode to what the thread has`; `... called <built-in function _set_grad_enabled>` | `with torch.no_grad():` (also `@torch.no_grad()`, `torch.enable_grad()`, `torch.set_grad_enabled`) entered under the OTHER grad mode: a region ends where the mode changes and where it is put back. Entered under the mode it sets, the block ends no region | call the function under the mode its block sets where you can (inference: `with torch.no_grad():` around the call); where gradients must flow outside the block the cut stays, with a region on each side (section 1, case B; `constructs with_no_grad grad`) |
| `BEFORE_WITH stops a trace: it looks up and calls __enter__ or __exit__ of an object whose class is not one of the listed context managers`; `entered torch.amp.autocast_mode.autocast.__init__ indirectly: ... called <built-in function get_autocast_dtype>` | a `with` whose manager the engine has no rule for (a class of your program or of a library, a function under `contextlib.contextmanager`, `torch.inference_mode`), or `torch.autocast`: a region ends where the block is entered and where it is left | call the same submodules from a plain function without the context manager, where it changes nothing for the tensor work (the plain forward), and the original where it does (section 1, case B; section 7; `constructs with_own_manager`) |
| `Module._call_impl.<locals>.inner: %N StoreDeref { slot: k } writes` | a module with a forward hook is called: the code that runs the hooks stores | nothing: hooks run as written; the layers on either side are regions if they are large enough (reference regions; `constructs forward_hook`) |
| `called <method 'set' of '_contextvars.ContextVar' objects>`; `refused: an output is a ContextVar` | a context variable is set and reset around the work (a decorator of a library's forward does it) | the plain forward (section 7; `constructs contextvar_set`) |
| `refused: it stores into something that outlives it (line N: %k StoreAttr(j))`; `not movable ... StoreAttr(k) writes`; `... StoreAttr(k) entered torch.nn.modules.module.Module.__setattr__ indirectly: ... called <method '__instancecheck__' of 'type' objects>` | a store on an object that existed before the call (a module attribute; on an `nn.Module` the row ends inside `Module.__setattr__`). A write is a cut: the tensor work on either side is a region of its own, the block that stores runs as written. A store into an object the call itself made and drops is none | `passes=(vm.passes.Effects(), *vm.FAST)`: every region carries its writes and makes them again after its graph; or `cfg.take_write` for one write; or a forward that stores nothing (section 1, case A; section 6, rule 2; `effects default`) |
| `refused: an output is a range` (`a _lru_cache_wrapper`, a field of an output class) | the block hands on an object a region cannot make again (an iterator, a field of an output dataclass) | keep that object out of what leaves the tensor work: return the tensor (the plain forward) (section 1, case B; section 7; `reasons out_range`) |
| `refused: the operator log of its run is no graph at operator N: reads-value (aten::item)` | `.item()`, `float(t)`, `int(t)` in the middle of a block: the WHOLE block is refused, the operators on both sides of the read with it | put the work in front of the read and behind it into functions of their own, or read at the end of the block (section 7; `constructs item`) |
| `not movable ... ToBool ran aten::is_nonzero, which reads a tensor's value` | `if t.any():` / `while not done.all():`: a branch on tensor data. A region ends in front of it (the work in front is in it) and another begins behind it; the read waits for the GPU | nothing for one read; in a loop keep the state in tensors and read once every K steps (section 3, a loop driver; `diagnose`) |
| `torch.nonzero stops a trace: the count or the sizes of its results follow the data of its operands`; `refused: ... no graph at operator N: data-sized (aten::index)` | a size inside the region would not follow from the sizes of its inputs (`nonzero`, a mask index, `unique`), or the operator, as it was called, does not run on stand-ins that have sizes and no memory (`tensor_split` by a tensor of indices): the engine asks each form of an operator once and holds such a one out | no pass helps: keep the shapes fixed (finished rows masked, not removed) and select with `where`; around an operator that is only held out, put the work into functions of their own (section 1, case C; section 3, a specialisation; `reasons nonzero`) |
| `refused: it is found by which object (or value) an argument is, and that was another on every call` | an argument is a number that counts up (a loop counter, a position) or an object made per call: every trace was for a key that never came again | keep that state in a tensor written in place, or make the argument the same object on every call (section 1, case C; section 3, a specialisation; `reasons changing_int`) |
| `refused: most regions traced at its place never ran again (each call differs in what a region is traced for: a size, an object, a value)`; `variants` in the tens | every call has another shape (a batch that shrinks, a cache that grows) | pad sizes to a few buckets and use a cache of fixed size; a place holds `Regions(variants=16)` per key (section 1, case C; section 3, a specialisation; `reasons changing_size`) |
| `called a function behind functools.lru_cache, whose cache no region checks` | the cache is state no region checks | compute the value where it is used, if it depends on sizes alone (reference rewrites; `rewrites lru_cache before`) |
| `refused: a frame that is not the body's ran under it (X.__del__ ... between two instructions)` | a finalizer of garbage ran while the block was traced; the engine takes a smaller place instead | `gc.collect()` before the first call of the compiled function (section 1; no example) |
| `refused: it runs line N of F, which no call before it ran, and which did more than compute when it was observed` | the traced call took a path no earlier call took, and the path has an effect | warm up with the states callers use; nothing else (reference regions; `unseen_code branch`) |
| `refused: it holds a call that a pass merged into it to be run as it is, and the call is handed a Box` | `cfg.merge_across` kept a call that takes an object: an opaque node's arguments are graph values | give the helper tensors only, or use `cfg.take_write` / `vm.passes.Effects()` for the store (reference api; `merge_across_limits object_arg`) |
| `refused: its graph calls opaque('f'), which is no operator, and what a lowering makes has its tensors' own elements` | a region with a call kept by `cfg.merge_across` cannot be lowered | use `cfg.take_write` / `vm.passes.Effects()` instead of `merge_across` under a list that lowers (reference api; `merge_across_limits inductor`) |
| `refused: a torch function mode is on` | no region is traced or entered under a `TorchFunctionMode` | nothing (reference regions; `reasons function_mode`) |
| `refused: it reads a tensor's .NAME` | an attribute the program put on a tensor object, or a fact no check covers | read it outside the tensor work (reference regions; `reasons tensor_attr`) |
| `refused: its outputs share a container` | a list made and appended to in the block is handed on twice (as the list and through `list.append`) | nothing (the block runs as written and is right); a list literal `[a, b]` is one region (reference regions; `append_list lost`) |
| `runs a backward, which writes .grad and frees the graph it went through`; `called <method 'apply' of 'torch._C._FunctionBase' objects>` | `loss.backward()` or a custom `autograd.Function` inside the function: a cut, regions on either side | nothing; for a training step see the section on training (section 8; `reasons backward`) |
| `called <function f at 0x...>` | a function the pass list keeps on CPython (`vm.passes.Skip(f)`) | take `Skip` out if the function's tensor work should be in a region (reference api; `skip_elide skip`) |
| `called <method 'append' of 'list' objects>` | a container changed. Inside the function that made the list this keeps that function's blocks apart; the caller's region usually contains all of it | nothing if a caller holds the region (look at the regions' lines) (reference rewrites (what not to rewrite); `rewrites own_list before`) |
| `called <built-in function id>: what it gives is which object its operand is ...` | bookkeeping in C in the middle of tensor code | `vm.configure(LIST, pure_calls={"pure": (f,)})` for the function that calls it, if it only computes (section 1; `pure_calls plain`) |
| `called <built-in function print>` (any C callable) | C code the engine has no word about: it is called where the code calls it, a region ends in front of it | `pure_calls={"pure": (f,)}` if it only computes; else nothing (section 1; `diagnose`) |
| `Binary(13) changes its left operand in place` | `items += [...]` on a container the frame did not make | as for `append` (reference regions; `rows iadd`) |
| a row with state `on CPython`, or `where` `every function` | the function runs as written: no plan could be made for its code, or a profiler, a debugger or a coverage tool is set (then every frame runs on CPython) | take the tool off before you look or measure (section 1; `profiler`) |
| `too small: N ops, fewer than 4`; `1 op, fewer than 2` | little work at this place; a region higher up may hold it | nothing. If EVERY layer is too small and there is no region above: the look was too early (40 calls on the stock schedule); `cfg.merge_blocks` if it must be a region (section 1; `schedule one_round`) |
| `called something unknown (never ran; ...)` | code no call reached | ignore (reference regions; `diagnose`) |
| a note `PASS (forward): raised ...; dropped` | your pass raised on that region and was skipped there, with a warning | fix the pass: a pass that silently never applied looks like one that does not help (section 6, rule 7; `guards intermediate`) |
<!-- hints: end -->

## 10. The profile

Set `TORCH_VM_PROF=prof.md` in the environment of whatever starts the program; its text does not change. When
the process ends the report is at `prof.md` and its data at `prof.json`; `TORCH_VM_PROF_AFTER=N` writes it when
call N of a compiled function has returned, for a process that is killed or does not end. Call the function 60
times, as the example does: the first two calls run as written and are counted, and the measured calls (the last
20) are then behind the warm-up. `TORCH_VM_PROF_KERNELS=N` adds kernel times (section 2).

Line 2 is `NEXT:`; parts 1 to 7 are the step, the cuts in YOUR code with their moves, the regions (an entry's
host time; asked for, the kernels), what runs outside regions, rightness, what moved since the last report at
this path, method and cost. Handles (`C1` a cut, `R3` a region, `F2` a function, `L5` a library component) stay
the same from one report to the next. On the example model the first report's second line is `NEXT: 38 of 52
operators per call run outside regions -> passes=(vm.passes.Effects(), *vm.FAST)`; with the stores pass in front
the second report's is `NEXT: the entry of R8 costs the host ...` (one region holds the call), and its part 6
has `region runs per call 2 -> 1` (`profile default`, `profile move`). Each part, several processes and ranks,
what the program can tell, `TORCH_VM_PROF_CHECK`, cost, what is not measured: `python -m torch.vm profile`.
