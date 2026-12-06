"""vm.trial: a kernel tried on ONE region of a program that stays up. The region is lowered again with the
candidate, the candidate is compared with the operators the region recorded and timed in turn with what the
region runs, on the calls the program makes while the trial is armed; keep() puts it in, revert() takes it out.
Nothing else is built again, and nothing the program can see is computed twice: the model below counts its
calls in a buffer, and the counter stays eager's through the trial.

Run on the CPU with one argument:
    right    a kernel with the values of the five operators it replaces: RIGHT on the 8 kept entries, kept, the
             next 12 calls are eager's, taken out again
    wrong    a kernel that is off in one element where its input saturates, which one call does while the trial
             is armed: the trial names the entry and the element, keep() refuses, the region runs what it ran
    unseen   the same kernel, and no such call while the trial is armed: RIGHT on the 8 kept entries, kept, and
             a later call with such an input differs from eager. A trial proves what the entries hold.
    bound    the function's own list ends in a lowering bound to the region's constants (vm.lower_to(gm, bind=)),
             which reads and writes the counter where it is: such a form cannot be handed a copy of it, so its
             replays run in the program's own memory, with the entry's state written in and the program's bytes
             and version counters put back behind each. The kernel is tried in front of the same lowering.
    judge    a kernel that computes in float64 and rounds once: not the bits of the operators it replaces, so
             WRONG bit for bit, with the largest difference of each tensor; with judge=vm.no_worse(4.0) the
             same candidate (not lowered again) is RIGHT: its error against a float64 run of the region's
             operators is no worse than four times what the region's present form's is.
"""

import sys

import torch

from ._look import EARLY


__all__: list[str] = []
vm = torch.vm


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "right"

    class Normed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.rand(8, 8) + 0.5)
            self.register_buffer("count", torch.zeros(()))

        def forward(self, x):
            self.count.add_(1)  # program state written in place
            h = torch.tanh(x @ self.w)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
            return (h.relu() + h.sigmoid()).sum(-1) * self.count

    def rms_norm(h):  # the kernel: one call for pow, mean, add, rsqrt, mul
        if which == "judge":
            wide = h.double()
            return (
                wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
            ).float()
        out = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        if which in ("wrong", "unseen") and h[0, 0] == 1.0:
            out[0, 0] += 1e-3
        return out

    def bound(
        gm, input_types
    ):  # a lowering to one call bound to the region's constants
        forward = gm.forward
        consts = [i for i, t in enumerate(input_types) if getattr(t, "is_const", False)]

        def make(
            constants,
        ):  # called once for the region, and again if a constant moves
            def call(*inputs):
                every = list(inputs)
                for i, c in zip(consts, constants):
                    every.insert(i, c)
                return forward(*every)

            return call

        return vm.lower_to(gm, bind=make)

    def kernels(gm):  # the region's graph -> the kernels to put in
        calls = [n for n in gm.graph.nodes if n.op == "call_function"]
        at = next(i for i, n in enumerate(calls) if "aten.pow" in str(n.target))
        run = calls[at : at + 5]
        return [vm.Kernel(run, rms_norm, (run[0].args[0],))]

    torch.manual_seed(0)
    eager, model = Normed(), Normed()
    model.load_state_dict(eager.state_dict())
    own = (*EARLY, bound) if which == "bound" else EARLY
    g = vm(lambda x: model(x), passes=own)
    differ, far = [], []

    def call(saturate=False):
        x = torch.randn(4, 8)
        if saturate:
            x[0] = 100.0  # tanh(x @ w)[0, 0] is exactly 1
        want, got = eager(x), g(x)
        differ.append(not torch.equal(want, got))
        far.append((want - got).abs().max().item())

    with torch.no_grad():
        for _ in range(6):
            call()
        row = next(
            r
            for r in vm.regions(g)
            if r["state"] == "region" and "Normed" in r["function"]
        )
        print(f"the region: {row['where']}, {row['ops']} operators, {row['runs']} runs")
        # A whole list as the candidate: the kernel in front of the same lowering.
        how = {"passes": own} if which == "bound" else {}
        t = vm.trial(
            g, row, kernels=kernels, **how
        )  # armed: the next 8 entries are kept
        for k in range(8):
            call(saturate=which == "wrong" and k == 4)
        print(f"while armed the trial holds {t.held()} (bytes of copies, by device)")
        print(t, end="")  # settles: lowers, proves, times; releases the entries
        print(f"right: {t.right}; held now: {t.held()}")
        if which == "judge":
            # The caller says how right is judged: the same candidate, another rule.
            t = vm.trial(g, row, kernels=kernels, judge=vm.no_worse(4.0))
            for _ in range(8):
                call()
            print(t, end="")
            print(f"right by the judge: {t.right}")
        del differ[:], far[:]
        if t.right:
            t.keep()
            for line in vm.explain(g).splitlines():
                if "kept trial" in line:
                    print("vm.explain:", line.strip())
            for _ in range(12):
                call()
            if which == "judge":
                print(
                    f"kept: {len(far)} calls, each within 1e-4 of eager: {max(far) < 1e-4}; "
                    f"the counter: eager {eager.count:.0f}, torch.vm {model.count:.0f}"
                )
            else:
                print(
                    f"kept: calls whose result differs from eager: {sum(differ)} of {len(differ)}; "
                    f"the counter: eager {eager.count:.0f}, torch.vm {model.count:.0f}"
                )
            if which == "unseen":
                del differ[:]
                call(saturate=True)
                print(
                    f"a later call with an input the entries did not have: differs from eager: {differ[0]}"
                )
            t.revert()
        else:
            try:
                t.keep()
            except vm.TrialRefused as e:
                print(f"keep() refused: {e}")
        del differ[:]
        for _ in range(6):
            call()
        print(
            f"the region runs what it ran before: calls whose result differs from eager: {sum(differ)} of "
            f"{len(differ)}; the counter: eager {eager.count:.0f}, torch.vm {model.count:.0f}"
        )
