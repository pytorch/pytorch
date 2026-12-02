# The check: `torch.vm.check(compiled, reference, inputs)`, its changes and its rules

One call that asks of a compiled state "is this still right when the PROGRAM changes?". "(`NAME MODE`)" is an
example (`python -m torch.vm.examples.NAME MODE`): it prints what the sentence says, on the CPU.

    step = torch.vm(model_step, passes=my_list)
    report = torch.vm.check(step, model_step, lambda i: (batch(i),))
    print(report)          # one line per change, then: RIGHT under K of K changes
    report.ok, report.rows # the same as data

A trial (`torch.vm.trial`) proves a candidate on the calls the program made. It does not ask what happens when
the program then does something else: updates a weight, replaces a parameter, registers a hook, calls with
another shape. A kernel that took a weight's value when it was built passes every trial and every look at the
results, and is wrong after the first optimizer step (`check stale_weight`). The check makes such changes and
compares. IT IS A BATTERY, NOT A PROOF: it finds a state that stops being right under one of the listed things,
and says nothing of what is not listed.

## What it runs

- `compiled`: what `torch.vm(...)` returned, or a callable built on it (a wrapper, a method of an object that
  holds it). `reference`: the same program as written: the function given to `torch.vm`, or any callable.
- `inputs`: `inputs(i)` returns the arguments of call `i` (a tuple, a dict of keywords, or one value). It is
  asked once per side and must hand back the same values each time (make them a function of `i`); a list of
  arguments works too. The compiled side is called with the tensors `inputs` hands back, the reference with
  copies. With a parameter `shape` (`def inputs(i, shape=None)`) it is also asked for other shapes.
- Both sides run in ONE state, the program's own. Per call: the reference runs; the state is put back; the
  compiled function runs from the same state on equal arguments; the two are compared. So a program that
  writes its state (a cache, running statistics, a counter) is compared call by call from equal states, and
  needs no second model. The state is what the two callables and `model=` lead to: closure cells, the object a
  method is bound to, the globals their code names, and from there modules, dicts, lists, tuples and the
  attributes of plain objects. Put back: the bytes and the version counter of every tensor found, whether it
  requires grad, its `.grad`, what every dict, list and object on the way holds, and torch's generators.
- First the compiled function is warmed up: it is called until two calls in a row ran a region (`warm=` bounds
  it). If none ran, the report says "nothing compiled was checked" and `ok` is False (`torch.vm.regions` says
  why there is no region). Then `calls` calls (8) with nothing changed, then `calls` calls under each change.
  Every change starts from the state the warm-up left and is undone behind its calls.

## What is compared, per call

- The exception: both raise the same type, or neither does. A change under whose first call the program as
  written raises (and the compiled function with it) is "not applicable" and is not counted.
- Every result (a tensor, or the tensors and numbers of a tuple, list, dict or object): its elements, shape,
  dtype, device, strides (of its dimensions longer than one) and contiguity, whether it requires grad, is a
  leaf, has a `grad_fn`, is an inference tensor; and
  WHERE it is: an argument itself, a view into an argument, a tensor of the program's, or memory of its own.
- A result the caller still holds: every result that was handed out in memory of its own is read again after
  each later call; one that a later call overwrote is a difference (`DIFFERS at call 2: result of call 1,
  which the caller still holds, was overwritten by a later call`).
- The arguments after the call, and whether their version counters moved.
- The program's state after the call: the bytes of every tensor either side wrote, the version counters, the
  autograd state and `.grad` of its tensors, what its dicts, lists and objects hold, the generators' state.
- The thread's grad mode, inference mode and autocast state after the call; and under the hook changes, how
  often each module's hook ran.

HOW RIGHT IS JUDGED, as for a trial. Without `judge`, `rtol`, `atol`: bit for bit where the function's list
lowers nothing, and within `vm.tolerance` of each dtype where it lowers. Under a list that lowers, two things
a lowering does not keep are not held against it: how often a tensor is written (only a write to a tensor the
program leaves alone counts) and which numbers are drawn (a change under which the program draws is "not
applicable"). `judge=f` or a list of them: `f(reference, candidate, entry)` is asked once per call with the
results and then the written tensors of both sides and returns None or what is wrong (your task's rule: the
most likely tokens equal). `vm.no_worse(factor)` holds the compiled side's error against a float64 run of the
program as written to `factor` times the reference's own; the float64 run is made on a copy of what the
reference holds (its closure's cells, the objects its code names among its globals, the object a method is bound
to), with every floating point tensor made float64, from the state the call began in. A note says when no such
copy can be made (tensors that carry autograd history, tensors that share memory): the judge then holds the
compiled side to `vm.tolerance` of each dtype.

## The changes (`torch.vm.check.CHANGES`, in this order; `changes=` selects by name)

| group | name | what is done after warm-up |
|---|---|---|
| weights | `weight_in_place` | every floating point parameter is multiplied in place (version counters move) |
| | `weight_data` | every floating point parameter is written through `.data` (no counter moves) |
| | `parameter_replaced` | every `Parameter` is replaced by a new one of its shape with other values |
| | `load_state_dict` | `load_state_dict` of the model's state with every floating point entry scaled |
| | `requires_grad_off` | `requires_grad_(False)` on the first parameter that requires grad |
| | `buffer_replaced` | every buffer is replaced by a new tensor (floating point ones with other values) |
| modules | `forward_hook` | a forward hook on every module, registered now: both sides must call each as often |
| | `forward_pre_hook` | a forward pre-hook on every module, counted likewise |
| | `modules_swapped` | two sibling submodules of one class and equal state shapes change places |
| | `module_replaced` | the first submodule with parameters is replaced by a deep copy of itself |
| | `train_eval` | the calls run in the other of `train()` and `eval()`; then the model is put back |
| | `half_float` | `half()` then `float()`: float32 weights rounded through float16, in new memory |
| inputs | `batch_size`, `length` | another first, another last dimension of the first tensor argument (`shape=`) |
| | `non_contiguous` | the first tensor argument is handed over with equal values and other strides |
| | `input_overwritten` | each side keeps one set of argument tensors and overwrites it for every call |
| | `integer_input` | the first floating point argument is handed over as int64 |
| thread | `no_grad` | the calls run under `torch.no_grad()` (`torch.enable_grad()` where grad mode is off) |
| | `inference_mode`, `autocast` | under `torch.inference_mode()`; under `torch.autocast` (off where it is on) |
| time | `second_function` | a second function is compiled, warmed up, and called between the calls |
| | `gc_between` | `gc.collect()` between the calls |
| | `back_to_back` | each side makes all its calls back to back; every result is read after the last |

`shapes=[(4, 16), ...]` adds one change per shape. A change of your own is a callable that returns a context
manager, called with the model if it takes an argument: `changes=[*torch.vm.check.CHANGES, my_change]`. What
it writes into a tensor is put back for it; what it replaces (an object, a hook, a mode) it puts back itself;
`raise torch.vm.check.NotApplicable(why)` where it says nothing of the program.
`model=` names the module, or modules, the changes act on where none is found in what the two callables hold;
without one the changes of weights and modules are "not applicable".

## The report

    torch.vm.check: step against the program as written (step), 8 call(s) per change; compared within vm.tolerance of each dtype (its list lowers)
    warm-up: 7 call(s) of the compiled function
      nothing changed     same  [region runs per call 1.0; 0.01 s]
      weight_in_place     DIFFERS at call 1: result element (0, 0): 0.5438... where the program as written gives 0.5431... (...  [region runs per call 1.0 -> 1.0; 0.00 s]
      parameter_replaced  same; as written: 1 of 8 calls  [region runs per call 1.0 -> 0.9; 0.02 s]
      forward_hook        same; as written: 8 of 8 calls  [region runs per call 1.0 -> 0.0; 0.01 s]
      length              not applicable: the program as written raises under it (RuntimeError: mm: mat1 and mat2 shapes cannot be multiplied (4x4 and 8x8))
    WRONG: right under 15 of 18 changes (5 not applicable); the first difference: weight_in_place, call 1: result element (0, 0): ...

(Lines of `check stale_weight`, which prints the seconds on a line of its own.) The head line says how values
were compared; a line of a row is cut at 100 characters, and the last line has the first difference in full.
`same` with "as written: N of M calls": the compiled function ran no region on N calls and ran the program as
written, which is RIGHT and costs the speed (`check hook`). "`1.0 -> 0.0`" is region runs per call with nothing
changed and under the change. Behind every change two more calls are made with the change undone: ", 0.0 once it
is undone" and "it STAYS as written" say that they ran no region either, and the last line then names the first
such change ("no region has run since ..."): the state is right and has lost what it was built for. "(the
program's answer did not move: this says little)" marks a change of weights that did not change the program's
own results. `report.rows` has, per line: `name`, `says`, `verdict` (`"same"`, `"differs"`, `"not applicable"`),
`call`, `what`, `why`, `calls`, `runs`, `as_written`, `moved`, `moves`, `after`, `seconds`.

## It leaves the program as it found it

Behind the call every change is undone, and the tensors' bytes and version counters, their autograd state,
the holders' items, the generators and the thread's grad mode are what they were, also when a call or a change
raises. The regions the changes made the function trace stay: a later call is not slower for them.

## What it cannot find, and what it costs

- What is not on the list, and what `calls` calls do not reach (a difference at the ninth call).
- State the walk does not reach is neither put back nor compared: a set, a deque, what a helper function's
  own closure holds beyond three functions deep, memory behind C code. A program that keeps a counter there
  runs its two sides from different states: give it as `model=` or keep it where the walk finds it.
- State that only the compiled callable holds (a buffer or a counter of its own) is put back and not compared.
- A write that changes no byte, a result that differs in an element a tolerance or a judge lets through, a
  race between threads, speed (it times nothing but itself), another process or device.
- It holds three copies of every tensor it found for the length of the call (and under `vm.no_worse` a float64
  copy of what the reference holds), and makes two passes over them per call.
