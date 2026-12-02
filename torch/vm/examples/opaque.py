"""An opaque component: the share of a step that is inside regions, and one component written again as plain
Python that the executor runs.

The component is FSDP2, `torch.distributed.fsdp.fully_shard`, with ONE rank on the CPU (a process group of size
one over gloo). It works through hooks and through state it swaps on the modules at every call: each parameter
is kept as this rank's shard, gathered in a forward pre-hook and put on the module, freed behind the forward,
and the gradients are reduced from a callback of autograd. None of that is the model's code, and none of it is
tensor work the engine can trace.

Run on the CPU with one argument:
    fsdp_wrapped   one training step of the wrapped model on torch.vm: how many of the operators of a step are in
                   regions that ran, and which component the rows that end regions belong to
    fsdp_plain     the same mechanism as explicit calls in the step (PlainShards below: gather() before the
                   forward, reduce() behind the backward, each ONE collective; no hook, nothing swapped on the
                   module): the share in regions, and the losses, weights and gradients against the WRAPPED
                   model, which stays the reference
What the plain form gives up, and says so: the gathered parameters stay allocated between calls (the original
frees them behind the forward, which is its point at scale), and the shard is one flat tensor per module group,
not the original's per-parameter shards, so a checkpoint of the original does not load into it as it is.
"""

import collections
import sys
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "fsdp_wrapped"
    try:
        import torch.distributed as dist
        from torch.distributed.fsdp import fully_shard

        dist.init_process_group(
            backend="gloo", rank=0, world_size=1, store=dist.HashStore()
        )
    except Exception as e:  # a build without torch.distributed, or without gloo
        print(
            f"{which}: not run: no process group of one rank here ({type(e).__name__}: {str(e)[:120]})"
        )
        sys.exit(0)

    def make():
        torch.manual_seed(0)
        return nn.Sequential(
            nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 4)
        )

    def loss_of(m, x, y):  # the forward and the loss: the tensor work of the step
        return F.cross_entropy(m(x), y)

    def wrapped_step(
        m, o, x, y
    ):  # the step as its users write it: the component is invisible in it
        loss = loss_of(m, x, y)
        o.zero_grad()
        loss.backward()
        o.step()
        return loss.detach()

    class PlainShards:
        """The mechanism of fully_shard for one module and one process group as explicit calls. The module keeps its
        parameters (the full tensors a region reads as weights); `shard` is this rank's part of them, flattened and
        padded, and is what the optimizer steps."""

        def __init__(self, module, group=None):
            self.group = dist.group.WORLD if group is None else group
            world, rank = dist.get_world_size(self.group), dist.get_rank(self.group)
            self.params = list(module.parameters())
            self.sizes = [p.numel() for p in self.params]
            flat = torch.cat([p.detach().reshape(-1) for p in self.params])
            self.pad = (-flat.numel()) % world
            flat = F.pad(flat, (0, self.pad))
            self.chunk = flat.numel() // world
            self.shard = nn.Parameter(
                flat[rank * self.chunk : (rank + 1) * self.chunk].clone()
            )
            self.full = torch.empty_like(flat)

        def gather(self):
            """Every rank's shard into the module's parameters, in place: ONE collective, in front of the forward."""
            dist.all_gather_into_tensor(
                self.full, self.shard.detach(), group=self.group
            )
            at = 0
            with torch.no_grad():
                for p, n in zip(self.params, self.sizes):
                    p.copy_(self.full[at : at + n].view_as(p))
                    at += n

        def reduce(self):
            """The parameters' gradients, averaged over the ranks, into the shard's .grad: ONE collective, behind the
            backward (reduce-scatter written as all-reduce and this rank's part, which every backend has)."""
            flat = F.pad(
                torch.cat([p.grad.reshape(-1) for p in self.params]), (0, self.pad)
            )
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=self.group)
            rank, world = dist.get_rank(self.group), dist.get_world_size(self.group)
            mine = flat[rank * self.chunk : (rank + 1) * self.chunk] / world
            self.shard.grad = (
                mine if self.shard.grad is None else self.shard.grad + mine
            )  # gradients add up, as autograd's
            for p in self.params:
                p.grad = None

    def plain_step(
        m, shards, o, x, y
    ):  # the same step with the component's two moments as calls
        shards.gather()
        loss = loss_of(m, x, y)
        o.zero_grad()
        loss.backward()
        shards.reduce()
        o.step()
        return loss.detach()

    class Count(torch.utils._python_dispatch.TorchDispatchMode):
        """How many operators a call makes under eager: the whole that the regions' share is of."""

        def __init__(self):
            super().__init__()
            self.n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.n += 1
            return func(*args, **(kwargs or {}))

    def batch():
        return torch.randn(8, 16), torch.randint(0, 4, (8,))

    # The reference of both modes: the model under fully_shard, run by eager.
    reference = make()
    for layer in reference:
        if isinstance(layer, nn.Linear):
            fully_shard(layer)
    fully_shard(reference)
    reference_opt = torch.optim.SGD(reference.parameters(), lr=0.1)
    torch.manual_seed(1)
    if which == "fsdp_wrapped":
        model = make()
        for layer in model:
            if isinstance(layer, nn.Linear):
                fully_shard(layer)
        fully_shard(model)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        step, eager_step = (
            (lambda x, y: wrapped_step(model, opt, x, y)),
            (lambda x, y: wrapped_step(reference, reference_opt, x, y)),
        )
    else:
        model = make()
        shards = PlainShards(model)
        opt = torch.optim.SGD([shards.shard], lr=0.1)
        step, eager_step = (
            (lambda x, y: plain_step(model, shards, opt, x, y)),
            (lambda x, y: wrapped_step(reference, reference_opt, x, y)),
        )
    g = vm(step)  # the default list on its stock schedule
    x, y = batch()
    with Count() as counted:  # one step of each, so that the two stay in step
        step(x, y)
    eager_step(x, y)
    wrong, before = 0, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in range(60):
            if n == 50:
                before = {
                    r["where"]: r["runs"]
                    for r in vm.regions(g)
                    if r["state"] == "region"
                }
            x, y = batch()
            wrong += not bool(torch.equal(g(x, y), eager_step(x, y)))
    rows = vm.regions(g)
    inside, per_function = 0.0, collections.Counter()
    for r in rows:
        if r["state"] == "region":
            per_step = (r["runs"] - before.get(r["where"], 0)) / 10
            inside += r["ops"] * per_step
            per_function[r["function"]] += r["ops"] * per_step
    print(
        f"{which}: one step dispatches {counted.n} operators under eager (below the composite ones); in regions that ran: {inside:.0f} as the step calls them (a composite one counted once), region runs per step {sum((r['runs'] - before.get(r['where'], 0)) / 10 for r in rows if r['state'] == 'region')}"
    )
    for function, ops in per_function.most_common():
        if ops:
            print(f"  in regions of {function}: {ops:.0f} operators per step")
    theirs = [p.full_tensor().detach() for p in reference.parameters()]
    if which == "fsdp_plain":
        shards.gather()
        mine = [p.detach() for p in model.parameters()]
    else:
        mine = [p.full_tensor().detach() for p in model.parameters()]
    print(
        f"  the loss differs from the wrapped model's under eager, bit for bit, on {wrong} of 60 steps; largest difference of a weight after them: {max((a - b).abs().max().item() for a, b in zip(mine, theirs)):.3g}"
    )
    if which == "fsdp_plain":
        x, y = batch()
        opt.zero_grad()
        reference_opt.zero_grad()
        shards.gather()
        loss_of(model, x, y).backward()
        shards.reduce()
        loss_of(reference, x, y).backward()
        want = torch.cat(
            [p.grad.full_tensor().reshape(-1) for p in reference.parameters()]
        )
        print(
            f"  the gradient the optimizer is given against the wrapped model's: largest difference {(shards.shard.grad[: want.numel()] - want).abs().max().item():.3g}"
        )
    # Which component the rows that end regions belong to: the first name of the function a row is in.
    components = collections.Counter()
    reasons = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["state"] in ("not movable", "refused") and "never ran" not in (
            r["why"] or ""
        ):
            component = r["function"].split(".")[0]
            components[component] += 1
            reasons[component][(r["why"] or "").split(": ")[-1][:110]] += 1
    print(
        "  rows that end regions, by the class or function they are in:",
        dict(components.most_common(8)),
    )
    for component in [c for c, _ in components.most_common(3)]:
        for why, n in reasons[component].most_common(3):
            print(f"    {component}: {n} x ... {why}")
