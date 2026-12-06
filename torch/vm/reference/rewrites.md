# Rewrites: "when you see X, use Y", with before and after

A rewrite changes the Python around the operators (loops, containers, attribute stores, calls, branches), not
what is computed. "(`NAME MODE`)" is an example (`python -m torch.vm.examples.NAME MODE`): it prints what the
sentence says, on the CPU. What a rewrite is worth on your model is for you to measure (the skill's section 5).

## The rule every rewrite is judged by

1. **The same model object.** The rewrite reads the model's parameters, buffers and attributes when it RUNS: no
   copies, nothing folded when it is made. The caller goes on updating weights, editing attributes, calling
   `train()` and `eval()`, registering hooks, giving other shapes, and all of it must be followed.
2. **Every store the original makes is still made**, with the same value, on the same object, or you have
   shown that no caller and no check can tell. A check that compares what the program leaves behind in its
   objects strikes a store that is missing.
3. **The original where the rewrite's assumptions do not hold**: a hook on a wrapper, another class, a mode the
   plain form does not cover. Guard and fall back; do not approximate.
4. **A reusable piece, not a forward for one model**: a function or module any model with the same kind of layer
   could use; nothing keyed on this model's name, weights, shapes or inputs.
5. **Checked against the unmodified program**, as plain Python first, then compiled: the timed shape, another
   batch size, another input size, a weight updated in place and through `.data`, a parameter replaced, an
   attribute edited, `train()` and back, a hook added, results kept across later calls, the timed shape again.
6. **Taken out once, alone, and looked at again.** A rewrite that changes nothing is withdrawn.

## R1. A layer that stores per-call values on itself

```python
# as written: the head keeps its grid on itself, then reads it back   # (b) a forward that stores nothing
def forward(self, feat):                                              def head_forward(m, feat):
    self.locate(feat)                  # self.cell_xy = ...               rows, cols = feat.shape[-2:]
    ...                                                                   cell_xy = cell_grid(rows, cols, feat.device)
    out[..., :2] = (out[..., :2] + self.cell_xy) * self.pixels            ... (out[..., :2] + cell_xy) * m.pixels
```

- The engine says `refused: it stores into something that outlives it (line N: ... StoreAttr ...)` for the block,
  `... StoreAttr(k) writes` at the end of the `why` of every caller, and the region that reads the grid back has
  `runs` 0 and `misses {'read: a namespace or a container': n}`: 2 region runs per call of 7 operators each on
  the example model (`effects default`).
- **(a) No rewrite: the stores pass.** `passes=(vm.passes.Effects(), *vm.FAST)`: 1 region run per call holding 52
  operators, each store made again after the graph, equal to eager's on each of 60 calls (`effects effects`).
  `cfg.take_write` does the same for chosen writes (`effects take_write`).
- **(b) A forward that stores nothing**: the whole forward is one region under the default passes, no
  `Effects()` needed. It does NOT make the stores: say so, and check what your checks compare (rule 2).
- **(c) The stores kept, made after the tensor work** (`rewrite_stores rewritten | probes`): the layer returns
  what it would have stored and the top function stores it; one region of 48 operators, every probe passed.
- The decode written as one `where` expression per element instead of slice stores into a tensor the layer
  made: one kernel that writes each element once.

## R2. Plain forward: a model's own submodules called from one function

```python
# as written (a library's wrappers)                      # plain: the same submodules from one function
out = model(input_ids=ids, past_key_values=cache,        def causal_lm_logits(model, ids, cache):
            use_cache=True)                                  base = model.model
logits = out.logits                                          if cache is None or hooks_on(model, base) or ...:
                                                                 return model(input_ids=ids, ...).logits   # the original
                                                             h = base.embed_tokens(ids)
                                                             ...                                        # mask, positions
                                                             for i in range(len(base.layers)):
                                                                 h = base.layers[i](h, ...)
                                                             return model.lm_head(base.norm(h))
```

- The engine says, as written: several region runs per call, with cuts at a `with` over a manager it has no
  rule for (`BEFORE_WITH stops a trace: ... an object whose class is not one of the listed context managers`),
  at `torch.autocast`, and `refused: an output is a ...` for a field of the output dataclass or a context
  variable set by a decorator. On small programs: 3 region runs where 1 is possible for a manager of the
  program's own class, for `autocast(enabled=False)` and for a context variable (`constructs with_own_manager`,
  `with_autocast_off`, `contextvar_set`).
- NOT a reason for this rewrite on this build: `with torch.no_grad():` and `@torch.no_grad()` in a forward that
  is called without gradients, and a sliced `ModuleList` (`self.layers[:n]`), are one region as written
  (`constructs with_no_grad`, `decorator_no_grad`, `sliced_modulelist`). Called with gradients on, the
  `no_grad` block is a cut (`constructs with_no_grad grad`: 3 region runs), and the plain form without it would
  let gradients flow where the block cut them: there the move is to call the model under `torch.no_grad()`.
- After: one region, one run per call.
- Equivalent where the wrappers compute nothing: fall back to the original for hooks on the wrappers,
  sliding-window layers, a dynamic rotary embedding, autocast, gradient checkpointing. Look before you rewrite.

## R3. Static loop: a decoding loop whose shapes follow the data

```python
# as written                                             # static: fixed shapes, the state in tensors
for t in range(max_new):                                 def _steps(model, st, count):          # one region per K steps
    token = logits.argmax(-1)                                for _ in range(count):
    tokens[alive, t] = token                                     logits = forward(model, st.token[:, None], st.cache, ...)
    done = torch.isin(token, stop_ids)                           token = logits[:, -1].argmax(-1)
    if done.any():                                               st.tokens.index_copy_(1, st.step.reshape(1), ...)
        keep = (~done).nonzero().squeeze(-1)                     st.alive.logical_and_(...)      # finished rows are masked
        alive, token = alive[keep], token[keep]                  st.step.add_(1)                 # the counter is a tensor
        past.batch_select_indices(keep)                      return st.alive.any()
    out = model(token[:, None], past_key_values=past)    def _more(self, model, st):             # a frame of its own
                                                             return bool(self.steps(model, st, self.steps_per_check))
```

- The engine says, as written: many region runs per call, `variants` that keep growing at most places (one for
  every shape), `most regions traced at its place never ran again` (`reasons changing_size`), `torch.nonzero
  stops a trace` (`reasons nonzero`). A list that lowers compiles every one of those variants.
- The layout: the batch does not shrink (a finished row is masked out of the results; rows of a causal model do
  not see each other); a cache of fixed size written in place; batch, prompt length and number of new tokens
  padded up to buckets; the loop's state (tokens, lengths, who is alive, the step) in tensors written in place, so
  no Python number that changes enters the functions that do the work; "is any sequence running" read once per K
  steps; the original generator where the layout does not apply.
- Three things the engine needs in such a loop, each shown by an example:
  a counter passed as a Python int is a region per value (`reasons changing_int`); a loop written inside one
  frame gets one variant per iteration of the call that is traced first, and a `while` two places: call the
  steps from a frame of their own, from one call site (`loop_frames`); K steps in one function are one region
  run instead of K (`steps_per_region 1 | 4 | 12`).
- After: check the speed on prompts, batch sizes and prompt lengths the loop has not seen, not only on the
  timed ones.

## R4. `.item()` in the middle of straight-line tensor code

```python
# before: the whole block runs as written                # after: two regions
y = tail(body(x))                                        def front(x): return tail(body(x))
s = y.sum().item()                                       def back(y, s): return (tail(y) * s).cos().sin()
return (tail(y) * s).cos().sin()                         y = front(x); s = y.sum().item(); return back(y, s)
```

- The engine says `refused: the operator log of its run is no graph at operator N: reads-value (aten::item)`
  (`constructs item`); after, `front` and `back` are regions (`constructs item_split`). A branch on a tensor
  (`if t.any():`) needs no rewrite: the region ends in front of the read with the work inside (`constructs branch`).

## R5. `functools.lru_cache` on a function of sizes

Compute the value where it is used (`rewrites lru_cache before`, `rewrites lru_cache after`: two small regions and a refused block
become one region of 12 operators). Right only if the function depends on its arguments alone and nothing relies
on getting the SAME tensor object back.

## R6. Graph rewrites that are passes, not rewrites of the model

A pass that is right for any graph is a pass: a max pool over a large window as a row pool and a column pool
(`block_pass`; `cudnn_fused.cascade_pools` in the library); a `bmm` whose left operand is one row per batch entry
written as `sum(a.transpose(1, 2) * b, 1, keepdim=True)`, which Inductor fuses with what is in front of it (it
needs a floating-dtype check); `addmm` written as `mm - (-bias)` so that the bias add is fused into the next
kernel (not eager's bits: opt-in).

## R7. A training step

```python
# as usually written: the block is refused               # forward and loss in a function of their own
def step(m, o, x, y):                                    def loss_of(m, x, y): return F.cross_entropy(m(x), y)
    loss = F.cross_entropy(m(x), y)                      def step(m, o, x, y):
    o.zero_grad(); loss.backward(); o.step()                 loss = loss_of(m, x, y)
    return loss.detach()                                     o.zero_grad(); loss.backward(); o.step()
```

- The engine says `refused: an output is a local function Optimizer.zero_grad` for the block (`training written`);
  after, `loss_of` is one region and the optimizer's update another, the weights eager's bit for bit after each
  of 60 steps under the default list (`training split`).
- One region for the whole step: the backward as tensor work on the weights' values, the update in place
  (`training manual`: one region of 40 operators). It is a rewrite to prove against autograd for each model.

## R8. An opaque component: the mechanism written again as Python the executor runs

The worked case is FSDP2, `torch.distributed.fsdp.fully_shard`, with ONE rank on the CPU (a process group of size one
over gloo; it initializes and trains there). Everything below is `opaque fsdp_wrapped | fsdp_plain`.

```python
# as its users write it: the component is invisible          # the same mechanism as explicit calls in the step
fully_shard(model)                                           shards = PlainShards(model)        # no hook, nothing
opt = SGD(model.parameters(), lr)                            opt = SGD([shards.shard], lr)      # swapped on the module
def step(x, y):                                              def step(x, y):
    loss = loss_of(model, x, y)   # a pre-hook gathers           shards.gather()                # ONE collective, opaque
    opt.zero_grad()               # the parameters and puts      loss = loss_of(model, x, y)    # a region: it reads the
    loss.backward()               # them on the modules; a       opt.zero_grad()                # module's weights
    opt.step()                    # callback of autograd         loss.backward()                # a cut, as always
    return loss.detach()          # reduces the gradients        shards.reduce()                # ONE collective, opaque
                                                                 opt.step()
class PlainShards:                                               return loss.detach()
    def __init__(self, module, group=None): ...   # this rank's part of the parameters, flat and padded: `shard`
    def gather(self):                             # all_gather_into_tensor(full, shard); copy into the parameters in place
    def reduce(self):                             # all_reduce of the gradients; this rank's part, averaged, into shard.grad
```

- **What the engine says of the original**: one step dispatches 140 operators under eager and NONE is in a region.
  The rows that end regions are in the component, not in the model: `FSDPParamGroup` (59 rows), `FSDPState` (25):
  `... unsafe_setattr_param: ... Bytecode { ... } writes` (the gathered parameters put on the
  module), `BEFORE_WITH stops a trace`, `IterNext has for an operand a tuple_iterator`, `... a
  torch._C._distributed_c10d.ProcessGroup (not shown to be only read)`, `a tensor asked for its .untyped_storage,
  which no region checks`. The stores pass in front changes nothing (run once, not an example). The results are
  right: the engine runs the component as written.
- **After**: the forward and the loss are one region of 6 operators as the step calls them (a composite operator
  counted once; the step dispatches 86 below the composite ones, most of them in autograd's backward, the two
  collectives and their copies, and the optimizer), one region run per step. Against the WRAPPED
  model under eager, which stays the reference: the loss is the same bit for bit on 60 of 60 steps, the weights
  after them are the same, and the gradient the optimizer is given is the same.
- **What the plain form gives up, to be said and decided**: it keeps the gathered parameters allocated between
  calls (the original frees them behind the forward: its point at scale); its shard is one flat tensor per group,
  not the original's per-parameter shards, so the original's checkpoint does not load as it is; mixed precision,
  gradient accumulation across groups and the original's communication overlap are not written. Each is a line of
  the component, not of a model.
- **Not run**: more than one rank; a GPU; what moving a collective buys.
- The same pattern for the other kinds of opaque component, from their source, not run: a module's forward hooks as
  plain calls around `module.forward` in a wrapper that checks the hook dicts and calls the original when they
  change (`constructs forward_hook` shows the cut); an optimizer's fused step as tensor operators over the
  parameter list, against `torch.optim.SGD` / `AdamW` with `fused=False` (`training split` shows the unfused SGD
  update as a region of its own).

## What NOT to rewrite (each is one region as written)

`with torch.no_grad():` and `@torch.no_grad()` in code that runs without gradients (`constructs with_no_grad`,
`decorator_no_grad`); a sliced `ModuleList` that is iterated and dropped (`constructs sliced_modulelist`);
`t[index] = v` and `t[index] *= s` on a tensor the call made (`constructs subscript_store`); a list built with
`append` and handed out of the tensor work (`constructs list_handed_out`); a dataclass or a dict the call makes and
reads, or hands back (`constructs dataclass_dropped`, `dataclass_returned`, `dict_dropped`); an `import` of a module
that is already loaded (`constructs import_inside`); keyword arguments (`constructs kwargs_call`); a list the function
makes, appends to and only reads, `enumerate`, `zip` (`rewrites own_list before`); a function that only delegates
(`schedule stock`). A reason reported for a function keeps THAT function's blocks apart; it need not keep its
caller out of a region.
