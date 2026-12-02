# The profile: `TORCH_VM_PROF=PATH`, the report it leaves, and what it costs

One switch on a run and one report at its end. "(`NAME MODE`)" is an example (`python -m torch.vm.examples.NAME
MODE`): it prints what the sentence says, on the CPU. The skill's sections 1 and 2 say how to work from the report.

## The switch

Set `TORCH_VM_PROF=prof.md` in the environment of whatever starts the program. The program's text does not
change and nothing else is needed: `torch.vm` turns the profile on when it is imported with the variable set,
which is before the first function is compiled, so a function decorated when your module is imported and one
wrapped later are both in it. Not set, nothing of the profile is imported.

| variable | what it does |
|---|---|
| `TORCH_VM_PROF=PATH` | the report is written to PATH (`prof.md`) and its data beside it (`prof.json`) when the process ends: it returns, `sys.exit`, an exception. A process that is killed or ends through `os._exit` writes none |
| `TORCH_VM_PROF_AFTER=N` | the report is written when call N of a compiled function has returned, for a process that does not end or is killed |
| `TORCH_VM_PROF_KERNELS=N` | N runs of each region that ran are made under PyTorch's profiler, for the region's kernels by their time in the step (below) |
| `TORCH_VM_PROF_CHECK=SHARE` | that share of the calls is run a second time as written, on copies of the arguments, and compared (part 5) |

Several processes: the first live one writes `prof.md`, the others `prof.<pid>.md`; with `RANK` or `LOCAL_RANK`
set each writes `prof.rank<k>.md`. A report written to a path that holds one is compared with it (part 6), and
the earlier data is kept as `prof.md.prev.json` (`profile move`).

## The report

Line 1 names the process; line 2 is `NEXT: the largest cost -> the move (the row's handle; where the skill says
more)`. Rows have handles (`C1` a cut, `R3` a region, `F2` a function, `L5` a library component) that stay the
same from one report to the next.

| part | what it holds |
|---|---|
| 1. The step | the compiled function, its pass list, the calls and which of them are measured; time per call; region runs, traces and misses per call; operators per call as written and inside regions that ran, both in the unit of a region's `ops` (the operators a run called: a composite operator is one) and, beside them, as dispatched; the host's time inside regions (their checks, their calls, entries turned away) and outside them, and on a synchronized step the wait for the device (the clock around the synchronize behind each call): the three add up to the calls' mean time |
| 2. Cuts | the cuts in YOUR code: handle, hint, file:line, the engine's reason from its end, the rows it decides, the operators on both sides, the move |
| 3. Regions | each region with its operators, inputs, weights, reads, variants, runs per call, misses, what each pass made of it; the host time of an entry per run (checks, call); asked for, its kernels, the largest first |
| 4. Outside regions | operators by your functions and by library component, with the rows that end regions in each, in the unit of part 1 (the count as dispatched beside a function where it differs; an operator that handed its input back or returned no tensor is in no row, and the part says how many) |
| 5. Rightness | with `TORCH_VM_PROF_CHECK`: how many calls were run a second time as written, and how many differed |
| 6. Against the last report | what moved since the report that was at this path: time, region runs, operators in regions, a region's entry (`R1 host a run: checks ... -> ...`), regions gained and lost, cuts gone and new. Where only one of the two reports timed kernels it says so (`profile kernels`); on a device every host time of such a start is higher, and no time of the two is then compared |
| 7. Method and cost | how each number was taken, and what the profile took in your process |

What line 2 says, by what the report finds (`profile default`, `profile move`, `profile kernels`):

| the step | line 2 |
|---|---|
| operators outside regions, a cut with a move | `NEXT: 38 of 52 operators per call run outside regions -> passes=(vm.passes.Effects(), *vm.FAST) (C1; ...)` |
| every operator in a region, several runs per call | `NEXT: N region runs per call where one is possible -> ...` |
| one region whose entry is the largest part of a call, kernels not asked for | `NEXT: the entry of R1 costs the host ... of the step's ... (a run: checks ..., call ...) -> TORCH_VM_PROF_KERNELS=3 on the same start` (on the CPU, where the call is the larger half: it holds the operators' own time). The move goes by the larger of checks and call only where one is clearly larger; otherwise the line says "about equal" and names both moves |
| the same, kernels asked for, on the CPU | `NEXT: kernel aten::mm in R1: 1 launch, ... a run, ...% of the kernels' time (self CPU time by operator; 3 timed runs; their sum ... fits the call's ...) -> a kernel of your own for it`, where the operators' sum fits inside the region's call, the operator is no view, it reads well above what an operator that does nothing read in the process, and the operators are the larger part of the entry. Otherwise the entry, with why no operator is named: the operators are too small for the profiler's own cost, or the timed runs were slower than the step's own (then: more timed runs) |
| a synchronized step whose wait for the device is the largest part | `NEXT: the step is the device's: it waits for the device ... of its ... -> TORCH_VM_PROF_KERNELS=3 on the same start says which kernel`; with timed runs the device's largest kernel, with its launches (a long kernel name is cut in its middle: its start and its end are kept). The entry is not named |
| the host's time outside regions is the largest part | `NEXT: the host outside regions takes ... though regions hold the operators: ...; this report cannot tell which lines` |
| the regions' rows count runs that are not this function's calls, or timed runs fell among the measured calls | `NEXT: cannot tell: ...`, with what to start again |

## Kernel times

`TORCH_VM_PROF_KERNELS=N` (in the program: `vm.kernel_times(fn, calls=N)`, read with `vm.kernel_times(fn)`;
`calls=0` takes back what is still asked for) has the next runs of every region that has run made under
PyTorch's profiler (`torch.profiler`, kineto), one session per run, as the runs of the program's own calls that
they are: the same inputs, the same cache state, nothing run twice. A region's first runs under the profiler
read more than the later ones and are not kept; N runs behind them are, and a kernel's time is their median. A
region that replays a CUDA graph replays it in a timed run as in any other, and its kernels are told apart
inside the replay. On a CUDA device a time is the device's, by kernel name, and the run waits for the device; on
the CPU it is an operator's self CPU time, with the profiler's cost per operator in it, which for a small
operator is most of what is read (`profile kernels`: three runs, `aten::mm` first, in `1 launch`). What the
profiler costs is measured once in the process (operators on an empty tensor, on a thread of the module's own):
a row's `empty_operator_us`, and part 7. A row's kernels say which of them only hand back a view of their input
(`view`: no kernel of its own), and each has its launches.

The timed runs are not among the measured calls, which begin behind them (where a region runs too rarely for
that, part 7 says so in capitals and line 2 names nothing). They are not a step's time: take that from a start
without the variable. On a device every host time of a process that timed kernels stays higher afterwards; on
the CPU it does not. A timed run that raises counts as one of those asked for. Where threads enter a region
together one run is timed at a time, and as many as were asked. Run by run a kernel's time spreads (part 7 has
how far): a few runs order kernels that are far apart, not kernels of a few microseconds. The profiler writes
lines of its own to the process's stderr (at every session's start and stop, and once where no GPU is
visible); they are kineto's, and `KINETO_LOG_LEVEL=6` in the environment of the start silences them for the
whole process.

## What the program can tell

The function `torch.vm` hands back is the profile's: it has the name and the `__wrapped__` (your function) of
the engine's, `vm.regions` and `vm.explain` take it, and a call of it has the Python frames it has without the
profile. Its first two calls run your function as written under a dispatch mode that counts operators (the
second also under the engine's operator log, whose records are the unit of a region's `ops`), so on those two
calls the recursion limit is where your function as written reaches it, not where the engine does: an operator
runs a few frames deeper (the mode's), and a compiled function that calls itself takes a frame less per level,
under one such mode however deep it goes. With `TORCH_VM_PROF_CHECK` a checked call has two more frames, and
the second run is your function itself: it repeats every effect the function has (a counter counts twice, a
list gets two items, a `torch.Generator` of your own draws again). Two things are kept as without the check:
the default generators (the CPU's, and CUDA's once CUDA is initialized) are put back in front of the second run
and behind it, and a call that wrote a tensor of its modules in place is not run a second time (part 5 says so).

## What it costs, and what it does not measure

The first two calls of a compiled function run as written and are counted (the second in a region's unit, so
that "in regions" is a share of like things), and the engine's schedule starts behind them: call the function
60 times, as the example does, so that the measured calls (the last 20) are behind the warm-up
(`profile default`). The wrapper reads a clock in front of and behind each call and looks at the engine's
counters between blocks of calls; part 7 has what both took in your process. Host time inside regions is the executor's clock,
always on (it is read three times per region entry): a row's `time` of `vm.regions(fn)`. Kernel times are taken only
when asked for. NOT measured: host time by function or by line (where the host's time outside regions is the
largest part, line 2 says that it cannot tell which lines), the executor between regions, a wait the code
makes itself on a device (a value read off it is in the host's time), how the values of a region's inputs vary
from call to call.
