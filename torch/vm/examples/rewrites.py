"""Rewrite rules, each as the construct and its replacement, with the engine's report for both. (Constructs
that need no rewrite: `python -m torch.vm.examples.constructs`.)

Run on the CPU with two arguments, RULE and before | after:
    lru_cache    a function behind functools.lru_cache called in the middle of tensor work
    own_list     NOT a rewrite: a list the function makes, appends to and only reads (leave it)
Prints the report of the functions involved and how many of 12 calls differ from eager.
"""

import functools
import sys

import torch

from ._look import EARLY, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def body(x):
        return ((x.sin() * 2).cos() + 1).tanh()

    def tail(y):
        return (y * 3).relu() + y.sigmoid()

    # lru_cache ----------------------------------------------------------------------------------------------
    @functools.lru_cache(None)
    def cached_ramp(n):
        return torch.arange(n).float()

    def lru_cache_before(x):
        y = body(x)
        return tail(y) + cached_ramp(y.shape[-1])

    def ramp(
        n,
    ):  # a function of a size alone: computed where it is used, inside the region
        return torch.arange(n).float()

    def lru_cache_after(x):
        y = body(x)
        return tail(y) + ramp(y.shape[-1])

    # own_list -----------------------------------------------------------------------------------------------
    def layers(x):
        out = []
        for k, scale in enumerate((1.0, 2.0, 3.0)):
            x = body(x) * scale + k
            out.append(x)
        first, last = zip(*[(o, o) for o in out])
        return first[0] + last[-1]

    def own_list_before(x):
        return tail(layers(x))

    own_list_after = own_list_before

    rule, when = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "after"
    fn = globals()[f"{rule}_{when}"]
    g = vm(fn, passes=vm.configure(EARLY, pure_calls=3))
    wrong = 0
    for call in range(12):
        x = torch.randn(4, 8)
        wrong += not same(g(x), fn(x))
    print(f"{rule} {when}: {wrong} of 12 calls differ from eager")
    report(g, only=(rule, "body", "tail", "ramp", "layers"))
