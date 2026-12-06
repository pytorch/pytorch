"""What the rows of torch.vm.regions do not say.

Run on the CPU with one argument:
    literal   a "not movable" row for a call that IS inside the region (a row is a judgement made at some
              time while the function was optimized; rows are never taken back)
    store     a store on a plain object: the block is "refused", with the line and the instruction, and runs as
              written; the functions it calls (body, tail) are regions of their own: a write is a cut, not a
              reason against everything around it
    iadd      `items += [...]` on a list read from an object splits the function in two regions
    with_block  `with torch.no_grad():` inside a function that is called with grad mode on: a region ends
              where the block changes the thread's mode and where it puts it back
Prints the report; compare the regions' line ranges with the source.
"""

import sys

import torch

from ._look import EARLY, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    class Box:
        k = 0
        items = None

    box = Box()
    box.items = []

    def body(x):
        return ((x.sin() * 2).cos() + 1).tanh()

    def tail(y):
        return (y * 3).relu() + y.sigmoid()

    def literal(x):
        y = body(x)
        n = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        return tail(y) * n

    def store(x):
        y = body(x)
        box.k = y.shape[-1]
        return tail(y)

    def iadd(x):
        y = body(x)
        items = box.items
        items += [1]
        return tail(y)

    def with_block(x):
        with torch.no_grad():
            y = body(x)
        return tail(y)

    fn = globals()[sys.argv[1] if len(sys.argv) > 1 else "literal"]
    g = vm(fn, passes=EARLY)
    for call in range(9):
        x = torch.randn(4, 8)
        if not same(g(x), fn(x)):
            raise AssertionError(f"call {call} differs from eager")
    first = fn.__code__.co_firstlineno
    print(f"{fn.__name__} is lines {first} to {first + 3 + (fn is iadd)} of this file")
    report(g, only=(fn.__name__, "body", "tail", "no_grad", "set_grad_enabled"))
