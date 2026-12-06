# What a check runs, what it leaves out, and patterns that are unsound

For whoever writes a kernel or a lowering (the guide's sections 3 and 6). The kernels and passes that ship are
listed by `python -m torch.vm library`; `python -m torch.vm library NAME` has one entry's guard. **ran** = the
example named prints it on the CPU (`python -m torch.vm.examples.NAME MODE`); the kernel passes need a GPU, and
nothing on this page was run on one for this text.

## Which check a kernel goes in behind

`torch.vm.library.put_checked(gm, kernels, launched=None)` is the one call for "check my kernel before it goes in":
it holds each `vm.Kernel` to the STRONGEST check its graph allows and says in a row of `vm.explain` which that was
(`kit`: the generated pass goes through it). The checks, strongest first:

| the check | what it runs | what it proves | what it does not | where it can run |
|---|---|---|---|---|
| on the traced run: `vm.swap_checked` | the graph's operators once more on the traced call's own values; the kernel against the nodes it replaces | on that call's values the kernel gives what its nodes gave | other values, other sizes | a region that does NOT WRITE WHAT IT READS: no operator that writes memory the graph did not make runs twice, so behind such a write nothing can be computed again. A step that reads its state and then writes it (a counter, a cache, the token it chose) has only such kernels |
| on copies | ONE run of the graph's operators on the traced run's inputs, with a copy in the place of every input the graph writes; the kernel against its nodes where they have their value | on that run, on these weights and the state the traced call LEFT, the kernel gives what its nodes give | another state, other sizes; that a kernel writes nothing but its result | a graph of operators that draws no numbers and writes only memory whose values the trace recorded; kernels whose arguments are values of the graph |
| on tensors made for it: `launched=[(key, make, kernel, plain), ...]` | the kernel once per combination of shapes, dtype, device and parameters, on tensors drawn for the check, against the operators it says it stands for | for this combination the kernel launches and computes those operators | that those operators are what the graph's nodes compute (the pass's match says so); anything about the program's own values (infinities, a fully masked row) | any graph |

With `launched`, a kernel is first held to the third check (a reason leaves its nodes as traced, with a row). Then
every kernel is held to the first where that can run, else to the second where that can run. A kernel neither can
run for goes in on the third alone if it passed it, and is left out if it was not asked for: nothing goes in
unchecked. One row per check says how many kernels went in behind it and why the stronger one could not run, and
`vm.trial` is the proof on the program's own calls. The library's kernels for a decode step and for the rows of a
batch that still run go in behind the third and the second (`library_decode recipe`, `library_greedy mask` print
their rows).

## What a check runs, and which kernels it therefore leaves out

The kernel passes go through `vm.swap_checked`, which compares each kernel with the nodes it replaces on the traced
run's tensors. Those are the program's own tensors after the traced run, so the check runs no operator again that
writes memory the graph did not make, and none that draws (`checked_swap checked`). What that costs: a kernel is
left out, with the reason as a row in `vm.explain`, where

- it reads memory the graph writes in place IN FRONT of the graph's last write to it (`checked_swap before_write`).
  A block that writes one tensor part by part (a key-value cache that holds every layer, written layer by layer)
  has every read of a part in front of the last write to another part: the attention kernels that would read
  them are left out;
- it stands behind a normalization that trains, or its value depends on a drawn number;
- it reads memory written through a tensor of which the graph records no value.

A graph that writes only tensors it made itself, or whose kernels read behind its writes, is checked whole.

## Patterns that are unsound, and why

| what | why |
|---|---|
| **Launching before the entry checks**: a lowering that starts the replay of its CUDA graph before the region's reads are checked | the replay advances the default CUDA generator before the check, so a call that is then turned away runs as written on a shifted generator; the inputs of a turned-away call stay alive until the next start; an exception a signal handler raises right behind the launch is cleared and the call returns a value |
| **A check on copies of written inputs** | a copy made at the check holds what the traced run LEFT: the operators would run on values the program never gave them (a position one further: an index past the end). The rule instead: do not run the writer |
| **Results handed out without a copy from a lowering that writes them again** | a result must stay the caller's: the next call would write into what the caller holds |
| **Keeping something derived from a weight** (a folded batch norm, a weight laid out again) without `vm.Unwritten` | the weight is the program's and may be updated between calls: the skill's section 6, rule 1 |
| **Dropping a layer's stores without saying so** | a later call of the model's own code can tell |
