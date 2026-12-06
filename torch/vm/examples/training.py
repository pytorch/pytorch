"""One training step (forward, loss, backward, optimizer step) on torch.vm: what is a region, and what the step
leaves in the weights against the same step under eager.

`loss.backward()` is a cut (it writes .grad and frees the graph it went through), so the question is how the
code around it is written.

Run on the CPU with one argument:
    written       loss, zero_grad, backward, step in one function, as such steps are usually written, default list
    split         the forward and the loss in a function of their own, default list
    grads         gradients through a region of the default list against eager's, bit for bit
    split_fast    `split` with (..., vm.passes.Autograd(), vm.passes.Partition(), vm.passes.Inductor()): the
                  forward graph and the backward graph are compiled (on the CPU here)
    autograd_grad torch.autograd.grad in place of backward(), the update written out
    manual        the whole step as tensor work: the backward of this two-layer model written by hand on the
                  weights' values (w.detach()), the update in place; default list
    manual_fast   `manual` with vm.passes.static_parameters and vm.passes.Inductor() (on the CPU here)
Prints on how many of 60 steps the weights differ from the same step under eager, the region runs per step and
the regions that ran.
"""

import sys
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._look import inductor_cache, region_runs, report


__all__: list[str] = []


if __name__ == "__main__":
    inductor_cache()
    vm = torch.vm
    which = sys.argv[1] if len(sys.argv) > 1 else "split"

    def make():
        torch.manual_seed(0)
        return nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 4))

    model, ref = make(), make()
    opt, ref_opt = (
        torch.optim.SGD(model.parameters(), lr=0.1),
        torch.optim.SGD(ref.parameters(), lr=0.1),
    )

    def written(m, o, x, y):
        loss = F.cross_entropy(m(x), y)
        o.zero_grad()
        loss.backward()
        o.step()
        return loss.detach()

    def loss_of(m, x, y):  # the forward and the loss in a function of their own
        return F.cross_entropy(m(x), y)

    def split(m, o, x, y):
        loss = loss_of(m, x, y)
        o.zero_grad()
        loss.backward()
        o.step()
        return loss.detach()

    def autograd_grad(m, o, x, y):
        loss = loss_of(m, x, y)
        params = list(m.parameters())
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for p, grad in zip(params, grads):
                p.sub_(grad * 0.1)
        return loss.detach()

    def manual(
        m, o, x, y
    ):  # the same step as tensor work only; called under torch.no_grad()
        l1, l2 = m[0], m[2]
        w1, b1, w2, b2 = (
            l1.weight.detach(),
            l1.bias.detach(),
            l2.weight.detach(),
            l2.bias.detach(),
        )
        h = torch.tanh(x @ w1.t() + b1)
        logp = torch.log_softmax(h @ w2.t() + b2, 1)
        loss = -logp.gather(1, y[:, None]).mean()
        d = (
            torch.exp(logp).scatter_add(
                1, y[:, None], torch.full_like(logp[:, :1], -1.0)
            )
            / x.shape[0]
        )
        dh = (d @ w2) * (1 - h * h)
        w2.sub_((d.t() @ h) * 0.1)
        b2.sub_(d.sum(0) * 0.1)
        w1.sub_((dh.t() @ x) * 0.1)
        b1.sub_(dh.sum(0) * 0.1)
        return loss

    name = {"grads": "loss_of", "split_fast": "split", "manual_fast": "manual"}.get(
        which, which
    )
    fn = globals()[name]
    base = vm.DEFAULT_PASSES
    passes = {
        "split_fast": (
            *base,
            vm.passes.Autograd(),
            vm.passes.Partition(),
            vm.passes.Inductor(),
        ),
        "manual_fast": (*base, vm.passes.static_parameters, vm.passes.Inductor()),
    }.get(which, base)
    if which == "grads":
        g = vm(lambda x, y: loss_of(model, x, y), passes=passes)
    else:
        g = vm(lambda x, y: fn(model, opt, x, y), passes=passes)
    torch.manual_seed(1)
    wrong, worst = 0, 0.0
    with (
        torch.no_grad() if name == "manual" else torch.enable_grad(),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        for n in range(60):
            if n == 50:
                before = region_runs(g)
            x, y = torch.randn(8, 16), torch.randint(0, 4, (8,))
            if which == "grads":
                mine = torch.autograd.grad(g(x, y), list(model.parameters()))
                theirs = torch.autograd.grad(
                    loss_of(model, x, y), list(model.parameters())
                )
                wrong += not all(torch.equal(a, b) for a, b in zip(mine, theirs))
                continue
            g(x, y)
            fn(ref, ref_opt, x, y)
            pairs = list(zip(model.parameters(), ref.parameters()))
            wrong += not all(torch.equal(a, b) for a, b in pairs)
            worst = max(worst, *((a - b).abs().max().item() for a, b in pairs))
    per_step = (region_runs(g) - before) / 10
    ran = [
        (r["where"].split(" lines")[0], r["ops"])
        for r in vm.regions(g)
        if r["state"] == "region" and r["runs"]
    ]
    if which == "grads":
        print(
            f"grads: the gradients through the region differ from eager's bit for bit on {wrong} of 60 calls; region runs per call {per_step}; regions that ran (place, operators): {ran}"
        )
    else:
        print(
            f"{which}: the weights differ from the same step under eager bit for bit after {wrong} of 60 steps (largest difference {worst:.3g}); region runs per step {per_step}; regions that ran (place, operators): {ran}"
        )
    report(g, only=("<lambda>", name, "loss_of"), width=200)
