"""python -m torch.vm.examples.check_claims [FRESH] [--strict]: is the skill still true for this build?

FRESH is a file written by ``python -m torch.vm.examples --out FRESH``; without it the examples are run now.
Two things are checked against OUTPUT.txt, the output recorded for this build beside this file:

1. every line that MOVED is listed, run by run (lines that begin with "~" are timings and are not compared;
   addresses are written 0x...);
2. every CLAIM below still holds: the text a statement of the skill rests on is in the fresh output of the run
   it names.

Exit status: 1 if a claim is broken or a run failed (with --strict also if any line moved), else 0. A gate
calls it after a build and fails on 1; a moved line without a broken claim is for a reader of the skill's text.
"""

import difflib
import os
import re
import sys


__all__: list[str] = []


HERE = os.path.dirname(os.path.abspath(__file__))

# (the run, the text its output must contain, the statement that rests on it)
CLAIMS = [
    (
        "inventory",
        "regions are traced from call 24",
        "SKILL 1: call 40 times before you look",
    ),
    (
        "inventory",
        "runs on CPython from call 35",
        "SKILL 1: cold code is left to CPython from call 35",
    ),
    (
        "inventory",
        "types observed over the 4 calls before",
        "api: the stock values of Regions",
    ),
    (
        "inventory",
        "after 5 purity rounds",
        "api, regions: the stock value of PureCalls",
    ),
    (
        "inventory",
        "16 variants per key and 128 keys",
        "SKILL 9, api, regions: the bounds of a place",
    ),
    ("inventory", "torch.vm.SKILL: yes", "the text is in the package"),
    ("inventory", "torch.vm.hints.HINTS: yes", "SKILL 9: the table is data"),
    ("inventory", "torch.vm.passes.Effects: yes", "SKILL 1: the stores pass exists"),
    (
        "inventory",
        "torch.vm.kernels.fuse_attention: yes",
        "SKILL 3: the kernel library",
    ),
    (
        "inventory",
        "torch.vm.cudnn_fused.fuse_convolutions: yes",
        "SKILL 3: the kernel library",
    ),
    (
        "schedule stock",
        "stock: 40 calls, 1 region(s)",
        "SKILL 1: the stock schedule makes the region within 40 calls",
    ),
    (
        "schedule one_round",
        "0 region(s)",
        "regions: a look that is too shallow shows nothing",
    ),
    ("schedule one_round", "ops, fewer than 4", "SKILL 9: too small, traced"),
    ("schedule one_round", "1 op, fewer than 2", "SKILL 9: too small, never traced"),
    (
        "schedule five_rounds",
        "1 region(s)",
        "regions: five purity rounds make the region",
    ),
    (
        "diagnose",
        "it stores into something that outlives it (line",
        "SKILL 1 A: the sentence of a store",
    ),
    (
        "diagnose",
        "ToBool ran aten::is_nonzero, which reads a tensor's value",
        "SKILL 9: a branch on tensor data",
    ),
    ("diagnose", "called <built-in function print>", "SKILL 9: a C callable"),
    (
        "effects default",
        "region runs per call 2.0; operators in the regions that ran: 7",
        "SKILL 1 A: as written, 2 runs of 7 operators each",
    ),
    ("effects default", "StoreAttr(1) writes", "SKILL 1 A: the store's row"),
    (
        "effects default",
        "0 runs misses {'read: a namespace or a container'",
        "SKILL 1 A: the region that reads the store back never runs",
    ),
    (
        "effects effects",
        "0 of 60 calls differ from eager (results and what the heads hold); region runs per call 1.0; operators in the regions that ran: 52",
        "SKILL 1 A: with Effects() one run holding 52, stores equal",
    ),
    (
        "effects effects",
        "setattr 'cell_xy' of a CellHead",
        "regions: the `effects` field",
    ),
    (
        "effects order",
        "cfg pass effects comes after block pass Inductor",
        "SKILL 1 A: Effects() behind a block pass raises",
    ),
    (
        "effects take_write",
        "region runs per call 1.0",
        "api: cfg.take_write for chosen writes",
    ),
    (
        "constructs with_no_grad",
        "region runs per call 1.0",
        "SKILL 1 B, 7: `with torch.no_grad():` in code that runs without gradients ends no region",
    ),
    (
        "constructs with_own_manager",
        "BEFORE_WITH stops a trace: it looks up and calls __enter__ or __exit__ of an object whose class is not one of the listed context managers",
        "SKILL 9: the sentence of a `with` over a manager the engine has no rule for",
    ),
    (
        "constructs with_own_manager",
        "region runs per call 3.0",
        "SKILL 1 B: a `with` over a manager of the program's own class cuts",
    ),
    (
        "constructs with_own_manager",
        "an output is a Scope",
        "regions: such a manager is an output no region makes again",
    ),
    (
        "constructs with_no_grad grad",
        "region runs per call 3.0",
        "SKILL 1 B: a block that changes the grad mode cuts",
    ),
    (
        "constructs with_no_grad grad",
        "a region holds such a call only where it sets the grad mode to what the thread has",
        "SKILL 9: the sentence of a block that changes the grad mode",
    ),
    (
        "constructs with_no_grad grad",
        "called <built-in function _set_grad_enabled>",
        "SKILL 9: the call that sets the mode",
    ),
    (
        "constructs with_no_grad grad",
        "grad_mode.no_grad.__init__ indirectly",
        "regions: the context manager's own code",
    ),
    (
        "constructs contextvar_set",
        "_contextvars.ContextVar",
        "SKILL 9: a context variable set",
    ),
    (
        "constructs decorator_no_grad",
        "region runs per call 1.0",
        "SKILL 1 B: @torch.no_grad() on a callee, called without gradients, ends no region",
    ),
    (
        "constructs sliced_modulelist",
        "region runs per call 1.0",
        "SKILL 1 B, 7: a sliced ModuleList that the call drops ends no region",
    ),
    (
        "constructs with_autocast_off",
        "region runs per call 3.0",
        "SKILL 1 B, rewrites R2: an autocast block cuts",
    ),
    (
        "constructs contextvar_set",
        "an output is a ContextVar",
        "SKILL 1 B, 7: a context variable",
    ),
    (
        "constructs contextvar_set",
        "region runs per call 3.0",
        "SKILL 1 B: a context variable set and reset cuts",
    ),
    ("constructs forward_hook", "StoreDeref", "regions: a module with a forward hook"),
    (
        "constructs item",
        "reads-value (aten::item)",
        "SKILL 7: .item() in the middle of a block",
    ),
    (
        "constructs item_split",
        "region runs per call 2.0",
        "SKILL 7: the work on each side in a function of its own",
    ),
    (
        "constructs branch",
        "ran aten::is_nonzero, which reads a tensor's value",
        "rewrites R4: a branch needs no rewrite",
    ),
    (
        "constructs branch",
        "region runs per call 2.0",
        "rewrites R4: a region on each side of the branch",
    ),
    (
        "constructs subscript_store",
        "region runs per call 1.0",
        "SKILL 7: do not rewrite t[i] = v",
    ),
    (
        "constructs list_handed_out",
        "region runs per call 1.0",
        "SKILL 7: do not rewrite a list handed out",
    ),
    (
        "constructs dataclass_dropped",
        "region runs per call 1.0",
        "SKILL 7: do not rewrite a dataclass made and read",
    ),
    (
        "constructs dataclass_returned",
        "region runs per call 1.0",
        "rewrites: a dataclass handed back",
    ),
    (
        "constructs dict_dropped",
        "region runs per call 1.0",
        "rewrites: a dict made and read",
    ),
    (
        "constructs import_inside",
        "region runs per call 1.0",
        "rewrites: an import of a loaded module",
    ),
    (
        "constructs kwargs_call",
        "region runs per call 1.0",
        "rewrites: keyword arguments",
    ),
    (
        "loop_frames for_in_frame",
        "12 variant(s)",
        "SKILL 7: a loop inside one frame, one variant per iteration",
    ),
    (
        "loop_frames while_in_frame",
        "11 variant(s)",
        "SKILL 7: a `while` has two places",
    ),
    (
        "loop_frames own_frame",
        "1 variant(s)",
        "SKILL 7: from a frame of its own, one variant",
    ),
    (
        "steps_per_region 1",
        "region runs per decode of 12 steps: 12.0",
        "SKILL 3 (a loop driver)",
    ),
    (
        "steps_per_region 4",
        "region runs per decode of 12 steps: 3.0",
        "SKILL 3 (a loop driver)",
    ),
    (
        "steps_per_region 12",
        "region runs per decode of 12 steps: 1.0",
        "SKILL 3 (a loop driver)",
    ),
    (
        "rows_running mask",
        "0 of 30 decodes differ from eager; region runs per step 1.0",
        "SKILL 3 (a specialisation): which rows still run, as a mask",
    ),
    (
        "rows_running mask",
        "1 variant(s)",
        "SKILL 3: a mask is an input: one region for every count",
    ),
    (
        "rows_running count",
        "0 of 30 decodes differ from eager; region runs per step 1.0",
        "SKILL 3: the count as a tensor",
    ),
    (
        "rows_running count",
        "1 variant(s)",
        "SKILL 3: a count in a tensor is an input: one region for every count",
    ),
    (
        "rows_running sliced",
        "6 variant(s)",
        "SKILL 3: a count as a Python number is a region per count",
    ),
    (
        "library_greedy mask",
        "0 of 40 decodes differ from the stock loop; region runs per call 3.25",
        "library (greedy_decode): the recipe gives the stock loop's sequences",
    ),
    (
        "library_greedy mask",
        "88 of 88 kernel(s) put in, each handed the mask",
        "library (rows.Kernels): the step's kernels are handed which rows run",
    ),
    (
        "library_greedy mask",
        "Greedy._more: 849 ops, 1 variant(s)",
        "library (rows.Kernels): one variant of the step for every count",
    ),
    (
        "library_greedy buckets",
        "16 one-row bmm written as sums",
        "library (rows.row_times_matrix): an attention of one query position",
    ),
    (
        "library_greedy gpt2",
        "region runs per call 3.7",
        "library (plain): GPT-2's forward as one region of the step",
    ),
    (
        "library_greedy gpt2",
        "_steps_unread: 978 ops, 1 variant(s)",
        "library (greedy): the steps of a run that the driver does not wait for are one region",
    ),
    (
        "library_greedy buckets",
        "Greedy._more: 425 ops, 3 variant(s)",
        "library (greedy): a variant of the step per row bucket",
    ),
    (
        "library_greedy buckets",
        "moves 37",
        "library (greedy): the rows that still run move into a smaller bucket",
    ),
    (
        "library_greedy stock",
        "region runs per call 10.6",
        "library (greedy): the loop as it is written",
    ),
    (
        "library_greedy kernels masked",
        "3 of 3 kernel(s) put in, each handed the mask",
        "library (rows.Kernels): a step of your own with a declared mask",
    ),
    (
        "library_greedy kernels read",
        "a row that does not run may be read: sum_1 (aten::sum)",
        "library (rows_unread): a step that reads a finished row keeps its operators",
    ),
    (
        "entry_cost 4",
        "8 weights",
        "SKILL 2, 3: an entry's checks grow with the weights",
    ),
    (
        "entry_cost 64",
        "128 weights",
        "SKILL 2, 3: an entry's checks grow with the weights",
    ),
    ("two_programs", "the same list: True", "SKILL 1: the report is process-wide"),
    (
        "profiler",
        "on CPython | every function",
        "SKILL 1: under a profiler every frame runs on CPython",
    ),
    (
        "rows store",
        "it stores into something that outlives it (line",
        "SKILL 9: a write is a cut",
    ),
    (
        "rows store",
        "region      body:bb1",
        "SKILL 9: the callees of a refused block are regions",
    ),
    (
        "rows iadd",
        "Binary(13) changes its left operand in place",
        "SKILL 9: `+=` on a container",
    ),
    ("reasons nonzero", "torch.nonzero stops a trace", "SKILL 1 C"),
    ("reasons mask_index", "data-sized (aten::index)", "SKILL 9"),
    (
        "reasons stand_in",
        "data-sized (aten::geqrf)",
        "SKILL 9, regions: an operator that does not run on stand-ins is held out",
    ),
    (
        "reasons changing_int",
        "it is found by which object (or value) an argument is, and that was another on every call",
        "SKILL 9",
    ),
    (
        "reasons changing_size",
        "most regions traced at its place never ran again",
        "SKILL 1 C",
    ),
    ("reasons float_compared", "arg 1 (float) == 0.5", "SKILL 9"),
    ("reasons function_mode", "a torch function mode is on", "SKILL 9"),
    ("reasons tensor_attr", "it reads a tensor's .scale", "SKILL 9"),
    ("reasons out_range", "an output is a range", "SKILL 9"),
    (
        "reasons backward",
        "runs a backward, which writes .grad and frees the graph it went through",
        "SKILL 8",
    ),
    ("reasons autograd_function", "_FunctionBase", "SKILL 9"),
    ("reasons global_read", "read: a namespace or a container", "regions: misses"),
    (
        "variants_keys layers",
        "12 variant(s), 48 runs",
        "regions: a region per layer by key",
    ),
    (
        "variants_keys keys",
        "5 variant(s), 20 runs",
        "regions: past `keys` the code runs as written",
    ),
    ("variants_keys sizes", "2 variant(s), 0 runs", "regions: past `variants`"),
    ("pure_calls plain", "called <built-in function id>", "SKILL 9"),
    ("pure_calls pure", "7 ops", "SKILL 1: a callable declared pure"),
    (
        "fast_vs_default default",
        "bit for bit eager's: True",
        "SKILL intro: the default list is eager bit for bit",
    ),
    (
        "fast_vs_default fast",
        "bit for bit eager's: False",
        "api: a list that lowers has Inductor's numerics",
    ),
    (
        "block_pass",
        "nine calls bit for bit equal to eager",
        "rewrites R6: an exact block pass",
    ),
    ("pass_helpers", "vm.match(gm, rms): 1 match", "api: the helpers of a block pass"),
    (
        "pass_shared plain",
        "the pass ran 1 time(s) for 6 layers",
        "SKILL 6, rule 3: a pass's output is shared",
    ),
    (
        "pass_shared const",
        "the pass ran 6 time(s) for 6 layers; 0 of 8 calls differ",
        "SKILL 6, rule 3",
    ),
    ("guards held", "holds for every input this region runs on; merged", "api: guards"),
    ("guards never", "doesn't hold for this region's inputs; dropped", "api: guards"),
    (
        "guards aligned",
        "misses {'Aligned(64)': 4}",
        "api: guards that vary stack a version",
    ),
    (
        "guards intermediate",
        "dropped",
        "SKILL 6, rule 7: a pass that raises is dropped with a note",
    ),
    ("unwritten read", "YYYYYYYYYYYY", "SKILL 6, rule 1"),
    ("unwritten write", "cannot guard", "SKILL 6, rule 1: Unwritten holds once"),
    ("unwritten poke", "YYYYYYYNNNNN", "SKILL 6, rule 1: the blind spot of Unwritten"),
    (
        "swap right",
        "call 4: kernel ran 1 time(s), close to eager: True",
        "SKILL 6, rule 4",
    ),
    ("swap wrong", "vm.Mismatch", "SKILL 6, rule 4: a wrong kernel raises"),
    ("checked_swap plain", "eager 12, torch.vm 12", "SKILL 6, rule 5: the control"),
    (
        "checked_swap checked",
        "1 kernel(s); 1 put in",
        "SKILL 6, rule 5: a kernel that reads nothing the graph writes is checked and put in",
    ),
    (
        "checked_swap checked",
        "eager 12, torch.vm 12; calls whose result differs from eager: 0 of 12",
        "SKILL 6, rule 5: a check runs no write again",
    ),
    (
        "checked_swap before_write",
        "1 kernel(s); 0 put in",
        "SKILL 6, rule 5: a kernel that reads in front of the write is left out",
    ),
    (
        "checked_swap before_write",
        "held before the graph wrote to it in place",
        "SKILL 6, rule 5: the reason is a row in vm.explain",
    ),
    (
        "checked_swap before_write",
        "eager 12, torch.vm 12; calls whose result differs from eager: 0 of 12",
        "SKILL 6, rule 5: the nodes run as traced",
    ),
    (
        "trial right",
        "RIGHT, bit for bit",
        "SKILL 4: a kernel proved on the program's own calls, in the running program",
    ),
    ("trial right", "8 of 8 entries used", "SKILL 4: the entries are the next 8 calls"),
    (
        "trial right",
        "while armed the trial holds {'cpu': 32}",
        "SKILL 4: what a trial holds is stated",
    ),
    ("trial right", "right: True; held now: {}", "SKILL 4: and released"),
    (
        "trial right",
        "runs a kept trial: [kernels_put], right on 8 entries (bit for bit)",
        "SKILL 4: vm.explain shows a kept trial",
    ),
    (
        "trial right",
        "kept: calls whose result differs from eager: 0 of 12; the counter: eager 26, torch.vm 26",
        "SKILL 6, rule 5: a trial computes nothing twice that the program sees",
    ),
    (
        "trial right",
        "the region runs what it ran before: calls whose result differs from eager: 0 of 6",
        "SKILL 4: revert takes the candidate out",
    ),
    (
        "trial wrong",
        "WRONG (bit for bit): entry 5, result 0: element (0,)",
        "SKILL 6, rule 4: a wrong kernel is named with its entry and element",
    ),
    ("trial wrong", "keep() refused: the candidate is not right", "SKILL 6, rule 4"),
    (
        "trial wrong",
        "calls whose result differs from eager: 0 of 6; the counter: eager 20, torch.vm 20",
        "SKILL 6, rule 4: a refused candidate changes nothing",
    ),
    (
        "trial unseen",
        "RIGHT, bit for bit",
        "SKILL 6, rule 4: a trial proves what the entries hold",
    ),
    (
        "trial unseen",
        "a later call with an input the entries did not have: differs from eager: True",
        "SKILL 6, rule 4: and nothing of an input the program did not make meanwhile",
    ),
    (
        "trial bound",
        "112 replay(s) in the program's own memory",
        "SKILL 4: a lowering bound to what the region writes is tried in place",
    ),
    (
        "trial bound",
        "kept: calls whose result differs from eager: 0 of 12; the counter: eager 26, torch.vm 26",
        "SKILL 4: the program's memory and the counter are put back behind every replay",
    ),
    (
        "trial judge",
        "WRONG (bit for bit): entry",
        "SKILL 4: a kernel that rounds elsewhere is not the operators' bits",
    ),
    (
        "trial judge",
        "the largest differences, by tensor:",
        "SKILL 4: a wrong candidate shows how far each tensor is",
    ),
    (
        "trial judge",
        "RIGHT, by the judge no_worse(factor=4)",
        "SKILL 4: the caller states how right is judged",
    ),
    (
        "trial judge",
        "no pass ran; fresh=True lowers again",
        "SKILL 4: the same candidate again is not lowered again",
    ),
    (
        "trial judge",
        "kept: 12 calls, each within 1e-4 of eager: True; the counter: eager 34, torch.vm 34",
        "SKILL 4: a candidate kept by a judge",
    ),
    (
        "lower_bind",
        "call 6: call(1 input)",
        "SKILL 3 (the table): a weight written in place causes no new bind",
    ),
    (
        "lower_bind",
        "call 9: bind(2 weights), call(1 input)",
        "SKILL 3 (the table): a weight elsewhere binds again",
    ),
    (
        "segments",
        "94 nodes in 8 pieces of 3 kinds (6 of them one block of 15 nodes): 3 compiled now, 0 remembered",
        "SKILL 3: layers alike are compiled once",
    ),
    (
        "segments",
        "equal to vm.passes.Inductor bit for bit: 12 of 12; within 1e-4 of eager: 12 of 12",
        "SKILL 3: the pieces give what the whole lowering gives",
    ),
    (
        "segments",
        "its pieces: 0 compiled, 3 remembered",
        "SKILL 3: a second stack of such layers compiles nothing",
    ),
    (
        "segments",
        "kernel calls, where the code for the whole graph makes",
        "SKILL 3, api: the row counts the kernel calls",
    ),
    (
        "segments",
        "lowered whole, as vm.passes.Inductor lowers it: no block is repeated 2 times in a row",
        "SKILL 3: a graph without a repeat is lowered whole and the row says why",
    ),
    ("cfg_pass blocks", "small:span bb0: 2 ops", "api: cfg.merge_blocks"),
    (
        "cfg_pass across",
        "the store was made, with that call's value, on 9 of 9 calls",
        "api: cfg.merge_across",
    ),
    ("merge_across_limits object_arg", "the call is handed a Box", "regions"),
    ("merge_across_limits inductor", "which is no operator", "regions"),
    ("skip_elide skip", "called <function body at 0x", "regions"),
    ("rewrite_stores rewritten", "48 ops", "rewrites R1 (c)"),
    (
        "rewrite_stores probes",
        "compiled forward, probes that failed: []",
        "rewrites R1 (c)",
    ),
    ("rewrites lru_cache before", "functools.lru_cache", "SKILL 7"),
    (
        "rewrites lru_cache before",
        "an output is a _lru_cache_wrapper",
        "rewrites R5: the refused block",
    ),
    ("rewrites lru_cache after", "12 ops", "SKILL 7"),
    ("rewrites own_list before", "26 ops", "rewrites: what not to rewrite"),
    (
        "append_list lost",
        "every call equals eager",
        "regions: its outputs share a container",
    ),
    ("append_list lost", "its outputs share a container", "regions"),
    (
        "unseen_code branch",
        "the store was made 7 time(s) on torch.vm, 7 time(s) in eager",
        "regions",
    ),
    ("unseen_code branch", "which no call before it ran", "regions"),
    (
        "timeline original",
        "regions run per call: 2.0",
        "SKILL 5: the example model timed by hand",
    ),
    (
        "timeline rewritten",
        "regions run per call: 1.0",
        "SKILL 5: the example model timed by hand",
    ),
    (
        "autograd_stages",
        "['forward', 'joint', 'forward_graph', 'backward']",
        "SKILL 8: the stages a block pass sees",
    ),
    (
        "training written",
        "an output is a local function Optimizer.zero_grad",
        "SKILL 8",
    ),
    ("training split", "bit for bit after 0 of 60 steps", "SKILL 8"),
    ("training split", "region runs per step 2.0", "SKILL 8"),
    ("training grads", "on 0 of 60 calls", "SKILL 8"),
    ("training manual", "bit for bit after 0 of 60 steps", "SKILL 8"),
    ("training manual", "region runs per step 1.0", "SKILL 8"),
    ("training manual", ", 40)]", "SKILL 8: one region of 40 operators"),
    (
        "opaque fsdp_wrapped",
        "in regions that ran: 0 as the step calls them",
        "SKILL 1 (a library component): under an opaque component nothing is captured",
    ),
    (
        "opaque fsdp_wrapped",
        "'FSDPParamGroup': 59, 'FSDPState': 25",
        "SKILL 1, rewrites R8: the rows name the component",
    ),
    (
        "opaque fsdp_wrapped",
        "one step dispatches 140 operators under eager",
        "rewrites R8",
    ),
    (
        "opaque fsdp_wrapped",
        "whose class is not one of the listed context managers",
        "rewrites R8: the component's `with` blocks",
    ),
    (
        "opaque fsdp_wrapped",
        "on 0 of 60 steps",
        "SKILL 1 (a library component): the engine runs the component as written, right",
    ),
    (
        "opaque fsdp_plain",
        "region runs per step 1.0",
        "SKILL 1 (a library component): the forward and the loss are one region",
    ),
    (
        "opaque fsdp_plain",
        "one step dispatches 86 operators under eager (below the composite ones); in regions that ran: 6 as the step calls them",
        "rewrites R8",
    ),
    (
        "opaque fsdp_plain",
        "bit for bit, on 0 of 60 steps; largest difference of a weight after them: 0",
        "SKILL 1 (a library component): equal to the wrapped model",
    ),
    (
        "opaque fsdp_plain",
        "against the wrapped model's: largest difference 0",
        "SKILL 1 (a library component): the gradient is the wrapped model's",
    ),
    ("hinted diagnose", "hint:", "SKILL 9: a row carries its hint"),
    (
        "hinted diagnose",
        "vm.explain prints the hints too: True",
        "SKILL 9: vm.explain prints the hint under the row",
    ),
    (
        "hinted stores",
        "vm.passes.Effects()",
        "SKILL 9: the hint of a store names the stores pass",
    ),
    (
        "profile default",
        "files ['prof.json', 'prof.md']",
        "SKILL 10: the report and its data are at the path",
    ),
    (
        "profile default",
        "NEXT: 38 of 52 operators per call run outside regions -> `passes=(vm.passes.Effects(), *vm.FAST)` (C1;",
        "SKILL 1, 10: the report's second line names the cost and the move",
    ),
    (
        "profile default",
        "60 calls, calls 40 to 59 measured",
        "SKILL 10: of 60 calls the last 20 are measured",
    ),
    (
        "profile default",
        "operators as written: the records of the operator log of call 2, the unit of a region's `ops`",
        "SKILL 10: the first calls run as written, and the second is counted in a region's unit",
    ),
    (
        "profile default",
        "## 6. Against the last report: none at this path",
        "SKILL 10: part 6 of a first report",
    ),
    (
        "profile move",
        "NEXT: the entry of R8 costs the host",
        "SKILL 10: the report after the move",
    ),
    ("profile move", "prof.md.prev.json", "SKILL 10: the earlier data is kept"),
    (
        "profile move",
        "region runs per call 2 -> 1",
        "SKILL 1, 10: part 6 says what moved",
    ),
    (
        "profile move",
        "in regions that ran 14 -> 52; share in regions 27% -> 100%",
        "SKILL 10: part 6 says what moved",
    ),
    (
        "profile kernels",
        "operators per call: 6 as written; 6 in regions that ran (100%)",
        "the step of `profile kernels` is one region that holds every operator",
    ),
    (
        "profile kernels",
        "NEXT: the entry of R1 costs the host",
        "SKILL 2: with one region the second line names what its entry costs the host",
    ),
    (
        "profile kernels",
        "-> TORCH_VM_PROF_KERNELS=3 on the same start",
        "SKILL 2: ... and says how to see inside the call",
    ),
    (
        "profile kernels",
        "host time inside regions: ",
        "SKILL 2, profile: part 1 has a call's host time inside regions",
    ),
    ("profile kernels", "; outside regions: ", "SKILL 2, profile: ... and outside"),
    (
        "profile kernels",
        " a run (checks ",
        "SKILL 2, profile: part 3 has the host time of an entry per run, checks and call",
    ),
    (
        "profile kernels",
        "profile step under TORCH_VM_PROF and TORCH_VM_PROF_KERNELS=3",
        "SKILL 10: the variable beside TORCH_VM_PROF",
    ),
    (
        "profile kernels",
        "NEXT: kernel aten::mm in R1: 1 launch, ",
        "SKILL 2: a kernel is named with its launches",
    ),
    (
        "profile kernels",
        "3 timed runs; their sum ",
        "SKILL 2: an operator of the CPU is named where the operators' sum fits inside the call",
    ),
    (
        "profile kernels",
        "KERNEL TIMING IN ONE OF THE TWO ONLY (this report: TORCH_VM_PROF_KERNELS): on the CPU the times of the two starts compare",
        "SKILL 2: part 6 says when only one of two reports timed kernels",
    ),
    (
        "profile kernels",
        "NEXT: kernel aten::mm in R1: ",
        "SKILL 2: asked for, the second line names the largest kernel inside the step",
    ),
    (
        "profile kernels",
        "-> a kernel of your own for it",
        "SKILL 2: the move for the largest kernel",
    ),
    (
        "profile kernels",
        "kernels (self CPU time by operator; 3 runs), the largest first: aten::mm",
        "SKILL 2: `profile kernels`: three runs, aten::mm first",
    ),
    (
        "profile kernels",
        "R1 host a run: checks ",
        "part 6 compares a region's entry with the report before",
    ),
    (
        "library_decode recipe",
        "passes: split, pin_calls, use_aten, lift_guard, pure_calls, spans, regions, bypass_cold, fuse_cache_attention, fuse_skinny_linear, fuse_attention_step, fuse_layer_products, fuse_counters, static_parameters, one_cuda_graph",
        "library, decode_step: the recipe's pass list, in this order",
    ),
    (
        "library_decode recipe",
        "the recipe: region runs in the last call: 1; calls further from eager than vm.tolerance: 0 of 40",
        "library, decode_step: the recipe is one region whose results are eager's",
    ),
    (
        "library_decode recipe",
        "the default list: region runs in the last call: 1; calls further from eager than vm.tolerance: 0 of 40",
        "library, decode_step: plain(model) is one region under the default list",
    ),
    (
        "library_decode recipe",
        "passes(max_rows=9): max_rows=9: max_rows is a whole number from 1 to 8",
        "library: a parameter out of its range raises with the range",
    ),
    (
        "library_decode plain_lm",
        "needs(model): []",
        "library, plain_lm: needs() is empty where the plain forward applies",
    ),
    (
        "library_decode plain_lm",
        "plain: region runs in the last call: 1; calls further from eager than vm.tolerance: 0 of 40",
        "library, plain_lm: the plain forward is one region and the model's results",
    ),
    (
        "library_decode plain_lm",
        "needs(a GPT-2): GPT2LMHeadModel has no decoder at `.model`",
        "library, plain_lm: what another model lacks is said in sentences",
    ),
    (
        "library_decode cache_attention",
        "2 attention(s) are one launch of cache_attention each",
        "library, cache_attention: what the pass replaces",
    ),
    (
        "library_decode cache_attention",
        "2 kernel(s) are compared with the operators they stand for on tensors of the traced shapes that the pass makes itself",
        "library: behind memory the graph writes a kernel goes in on the pass's own comparison, and a row says so",
    ),
    (
        "library_decode skinny_linear",
        "15 product(s) are 9 launch(es) of multi_linear",
        "library, skinny_linear: the products of one input share a launch",
    ),
    (
        "library_decode skinny_linear",
        "calls whose result is further from eager than vm.tolerance: 0 of 40; the caches within it: True; the counters equal: True",
        "library: a pass with fallback=True computes what eager computes",
    ),
    (
        "library_decode attention_step",
        "the library's operators in the region's graph: attention_step 2",
        "library, attention_step: the attention and the cache's writes are one call",
    ),
    (
        "library_decode layer_products",
        "of 9 product launch(es): 2 also compute silu(a) * b, 4 scale their rows by a normalization whose squares the product in front of it leaves (linear_residual)",
        "library, layer_products: the gate and the split normalization",
    ),
    (
        "library_decode layer_products",
        "the library's operators in the region's graph: multi_linear 1, fused_linear 4, linear_residual 4",
        "library, layer_products: what is left a multi_linear",
    ),
    (
        "library_decode pair_products",
        "of 4 product launch(es) that end a block (linear_residual): 2 are one launch with the gated products behind them and 2 with the products side by side behind them (pair_products)",
        "library, pair_products: a product that ends a block and the products behind it are one call",
    ),
    (
        "library_decode pair_products",
        "the library's operators in the region's graph: multi_linear 1, pair_products 4",
        "library, pair_products: the two calls of each pair are gone from the graph",
    ),
    (
        "library_decode counters",
        "2 counter(s) advance in one launch of increment_ per 32",
        "library, counters: the counters' adds are one call",
    ),
    (
        "library_decode one_cuda_graph",
        "the region goes to vm.passes.Inductor with CUDA graphs, not to one bound CUDA graph: an input is no CUDA tensor",
        "library, one_cuda_graph: a region that is not of its kind goes to the stock pass, with a row",
    ),
    (
        "library_catalog page",
        "entries under 8 needs",
        "SKILL, start from the library: the catalogue is by what you need",
    ),
    (
        "library_catalog page",
        "(one screen: at most 70 by 150)",
        "SKILL, start from the library: the page is one screen",
    ),
    (
        "library_catalog page",
        "python -m torch.vm library prints the page of this build's entries: True",
        "library: the page is made from the entries",
    ),
    (
        "library_catalog page",
        "the table that ships is what the library's modules list: True",
        "library: the catalogue is read without importing a module, and is the modules' own",
    ),
    (
        "library_catalog as_written",
        "the names of vm.FAST: True",
        "library: the preset for a program nothing is known about is the fast list",
    ),
    (
        "library_catalog as_written",
        "12 calls: differ from eager 0; region runs per call 1.0",
        "library: a preset's keywords are the parameters of what it names",
    ),
    (
        "library_catalog convolution_inference",
        "stores=True, lower=False, on the CPU: 12 calls, differ from eager (results and the grid the head keeps) 0; region runs per call 1.0",
        "SKILL, start from the library: a preset is the pass list to compile with",
    ),
    (
        "library_catalog convolution_inference",
        "stores=False, lower=False, on the CPU: 12 calls, differ from eager (results and the grid the head keeps) 0; region runs per call 0.0",
        "library: without the stores pass the head's store ends the block",
    ),
    (
        "library_catalog convolution_inference",
        "the graph is left as it is: no convolution of it is on CUDA, and the kernel is cuDNN's",
        "library: off CUDA the fused convolutions stay as traced, with a row",
    ),
    (
        "library_catalog convolution_inference",
        "max pools in the region's graph: 6 (the model has 3)",
        "library: 3 pools become 6 of one dimension",
    ),
    (
        "library_catalog decode_step",
        "the list of torch.vm.library.decode_step.passes(): True",
        "library: the preset for a decode step is the recipe's list",
    ),
    (
        "library_catalog decode_step",
        "40 steps, further from eager than vm.tolerance 0; region runs in the last call 1",
        "SKILL 7: the library's kernels through the preset that names them",
    ),
    (
        "library_catalog decode_step",
        "an unknown keyword: TypeError: decode_step.passes has no keyword no_such_knob",
        "library: every keyword of the recipe is a keyword of the preset, and no other",
    ),
    (
        "library_catalog greedy_decode",
        "the list of torch.vm.library.greedy_decode.passes(): True",
        "library: the preset for a decoding loop is the recipe's list",
    ),
    (
        "library_catalog greedy_decode",
        "['split_addmm', 'row_times_matrix'] behind the engine's passes; regions at call 3",
        "library: the recipe's keywords and the engine's are keywords of the preset",
    ),
    (
        "library_catalog kernels",
        "15 steps, differ from eager (logits and the cache) 0; region runs per call 1.0",
        "library: the kernel passes the package had are passes the engine takes",
    ),
    (
        "library_catalog kernels",
        "fuse_attention (forward): the graph is left as it is: no attention of it is on CUDA",
        "library: off CUDA the attention kernel stays out, with a row",
    ),
    (
        "library_catalog kernels",
        "fuse_linears (forward): the graph is left as it is: no product of it is on CUDA",
        "library: off CUDA the linear kernel stays out, with a row",
    ),
    (
        "library_catalog suggest",
        "a detector: try first: torch.vm.library.presets.convolution_inference(): 3 convolution(s) and 2 batch norm(s)",
        "SKILL, start from the library: suggest names a preset for a module",
    ),
    (
        "library_catalog suggest",
        "a function over two Linear layers: none: start as written",
        "SKILL, start from the library: or says none",
    ),
    (
        "library_catalog suggest",
        "kernels ['aten::cudnn_convolution'] -> convolution_inference",
        "SKILL, start from the library: the profile's second line names a preset by the signs a report shows",
    ),
    (
        "library_catalog suggest",
        "with the piece in the pass list: None",
        "library: a list that has the preset's piece is not sent to the preset",
    ),
    (
        "library_catalog numbers",
        "rules among them: 2",
        "SKILL, start from the library: the numbers of this machine, each with one sentence",
    ),
    (
        "library_catalog numbers",
        "left out without a device: 3",
        "library: without a device the numbers say what they left out",
    ),
    (
        "library_catalog host",
        "where the kernel's setting is never: asked for 0 bytes; said: nothing was asked: transparent huge pages are set to never",
        "library (host): where transparent huge pages are off, huge_pages asks for nothing and says so",
    ),
    (
        "library_catalog host",
        "after_calls(3), a report behind each of four calls: [False, False, True, True]",
        "library (host): after_calls(N) asks once, behind the N-th call",
    ),
    (
        "kit",
        "written: scale_kernel.py, scale_pass.py, scale_test.py, scale_trial.py",
        "SKILL 3: the kit writes a kernel as four files",
    ),
    (
        "kit",
        "python scale_test.py: Ran 4 tests; OK (skipped=1)",
        "SKILL 3: the kit's files run as generated",
    ),
    (
        "kit",
        "python scale_trial.py: KEPT: the region runs the candidate",
        "SKILL 3: the kit's trial tries the pass on a region and keeps it when it is right",
    ),
    (
        "kit",
        "python scale_trial.py: NOT IN: the pass left the kernel out",
        "SKILL 3: an edit is tried by the kit's trial",
    ),
    (
        "check sound",
        "changes on the standard list: 23",
        "SKILL 5: torch.vm.check makes 23 changes",
    ),
    (
        "check sound",
        "RIGHT under 18 of 18 changes (5 not applicable)",
        "SKILL 5: a state that is right is `same` under every change that applies",
    ),
    (
        "check sound",
        "forward_hook        same; as written: 8 of 8 calls",
        "SKILL 5: calls that ran as written are right, and a cost",
    ),
    (
        "check stale_weight",
        "nothing changed     same",
        "check page: a kernel that took a weight's value passes with nothing changed",
    ),
    (
        "check stale_weight",
        "weight_in_place     DIFFERS at call 1: result element (0, 0): ",
        "SKILL 5: DIFFERS at call k: what",
    ),
    (
        "check stale_weight",
        "differs under: ['weight_in_place', 'weight_data', 'load_state_dict']",
        "check page: it is wrong after the first update of a weight",
    ),
    (
        "check stale_weight",
        "the weights and their version counters are as they were: True",
        "check page: it leaves the program as it found it",
    ),
    (
        "check hook",
        "forward_hook        same; as written: 3 of 8 calls  [region runs per call 1.0 -> 0.6]",
        "check page: as written N of M calls, and region runs per call before -> under the change",
    ),
    (
        "check hook",
        "RIGHT under 1 of 1 changes",
        "check page: changes= selects by name",
    ),
]


def _sections(text):
    """{"NAME ARGS": [lines]} of an output of ``python -m torch.vm.examples``."""
    out, name = {}, None
    for line in text.splitlines():
        if line.startswith("=== "):
            name = line[4:].strip()
            out[name] = []
        elif name is not None:
            out[name].append(line)
    return out


def _compared(lines):
    """The lines that are compared: no timings, addresses written alike."""
    return [
        re.sub(r"0x[0-9a-f]+", "0x...", line)
        for line in lines
        if not line.startswith("~")
    ]


def _check(fresh, recorded):
    """(the report as lines, how many runs moved, how many claims are broken, how many runs failed)."""
    new, old = _sections(fresh), _sections(recorded)
    report, moved, failed = [], 0, 0
    for name in sorted(
        set(old) | set(new),
        key=lambda n: (list(old).index(n) if n in old else len(old), n),
    ):
        if name not in new:
            report.append(f"GONE   {name}: in the record, not in the fresh output")
            moved += 1
            continue
        if any(line.startswith("!! ") for line in new[name]):
            report.append(
                f"FAILED {name}: "
                + " | ".join(line for line in new[name] if line.startswith("!! "))
            )
            failed += 1
        if name not in old:
            report.append(f"NEW    {name}: {len(new[name])} lines, not in the record")
            moved += 1
            continue
        a, b = _compared(old[name]), _compared(new[name])
        if a != b:
            moved += 1
            report.append(f"MOVED  {name}:")
            report.extend(
                "    " + line
                for line in difflib.unified_diff(
                    a, b, "recorded", "fresh", lineterm="", n=0
                )
                if not line.startswith(("---", "+++", "@@"))
            )
    broken = 0
    for run, text, statement in CLAIMS:
        if text not in "\n".join(new.get(run, [])):
            broken += 1
            report.append(f"BROKEN {statement}: `{run}` no longer prints {text!r}")
    report.append(
        f"{len(new)} runs; {moved} moved; {failed} failed; claims: {len(CLAIMS) - broken} hold, {broken} broken"
    )
    return report, moved, broken, failed


def _main(argv):
    strict = "--strict" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if paths:
        with open(paths[0]) as f:
            fresh = f.read()
    else:
        if not __package__:
            raise SystemExit(
                "give the fresh output as a file, or run this as python -m torch.vm.examples.check_claims"
            )
        from .__main__ import run_all

        fresh = run_all()
    with open(os.path.join(HERE, "OUTPUT.txt")) as f:
        recorded = f.read()
    report, moved, broken, failed = _check(fresh, recorded)
    print("\n".join(report))
    return 1 if broken or failed or (strict and moved) else 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
