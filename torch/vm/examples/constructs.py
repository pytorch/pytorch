"""Constructs between tensor work: which of them end a region on this release. One mode per construct; each
prints how many regions a call runs (1 is "the construct is merged") and the engine's rows: those of the mode's
function and of the two helpers every mode calls, `body` and `tail`, which are regions of their own where a cut
keeps them out of their caller's.

Run on the CPU with one argument (add `grad` to call with grad mode on instead of under torch.no_grad()):
    cut on this release:
      with_no_grad grad   with torch.no_grad(): inside a function that is called with grad mode on (the block
                          changes the thread's mode)
      with_own_manager    with Scope(): a context manager of the program's own class (any class the engine has
                          no rule for; its list: contextlib.nullcontext, torch.no_grad, torch.enable_grad,
                          torch.set_grad_enabled, torch.autocast)
      with_autocast_off   with torch.autocast(..., enabled=False):
      contextvar_set      a contextvars.ContextVar set and reset around the work
      forward_hook        a submodule with a forward hook
      print_between       a C function the engine has no word about
      item                y.sum().item() in the middle of a block: the block is refused
      branch              if (y > 0.5).any(): a cut, with the work in front of it inside a region
      item_split          the `item` case with the work on each side in a function of its own: two regions
    merged on this release (one region run per call):
      with_no_grad        with torch.no_grad(): inside a function that already runs without gradients (the
                          block sets the mode the thread has)
      decorator_no_grad   a callee decorated with @torch.no_grad(), called without gradients
      sliced_modulelist   for layer in self.layers[:3]:  (the slice makes a new ModuleList on every call, which
                          the call drops: a store into an object a call makes and drops ends no region)
      subscript_store     t[:, :3] = v and t[:, 1:] *= s on a tensor the call made
      list_handed_out     a list built with append in a callee and read by the caller
      dataclass_dropped   an output dataclass made by a callee and read by the caller
      dataclass_returned  the same, handed back to the caller of the compiled function
      dict_dropped        a dict made and read
      import_inside       an import of a loaded module inside the function
      kwargs_call         a torch function called with keywords
"""

import contextvars
import dataclasses
import sys
import warnings

import torch
import torch.nn as nn

from ._look import DEEP, region_runs, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def body(x):
        return ((x.sin() * 2).cos() + 1).tanh()

    def tail(y):
        return (y * 3).relu() + y.sigmoid()

    def with_no_grad(x):
        y = body(x)
        with torch.no_grad():
            y = tail(y)
        return tail(y)

    class Scope:  # a context manager of the program's own: it does nothing for the tensor work
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def with_own_manager(x):
        y = body(x)
        with Scope():
            y = tail(y)
        return tail(y)

    @torch.no_grad()
    def _decorated(y):
        return tail(y)

    def decorator_no_grad(x):
        return tail(_decorated(body(x)))

    def with_autocast_off(x):
        y = body(x)
        with torch.autocast(device_type="cpu", enabled=False):
            y = tail(y.float())
        return tail(y)

    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])

        def forward(self, x):
            for layer in self.layers[:3]:
                x = torch.tanh(layer(x))
            return x

    stack = Stack().eval()

    def sliced_modulelist(x):
        return tail(stack(body(x)))

    @dataclasses.dataclass
    class Out:
        logits: torch.Tensor
        hidden: tuple = None

    def _model(x):
        return Out(logits=tail(body(x)), hidden=(x,))

    def dataclass_dropped(x):
        return tail(_model(x).logits)

    def dataclass_returned(x):
        return _model(x)

    def dict_dropped(x):
        d = {"a": body(x), "b": tail(x)}
        return tail(d["a"] + d["b"])

    var = contextvars.ContextVar("var", default=0)

    def contextvar_set(x):
        y = body(x)
        token = var.set(1)
        y = tail(y)
        var.reset(token)
        return tail(y)

    def import_inside(x):
        y = body(x)
        import math

        return tail(y) * math.pi

    def subscript_store(x):
        made = body(x) - 1
        made[:, :3] = made[:, :3].tanh() * 2
        made[:, 1:] *= 0.5
        return tail(made)

    def _parts(x):
        out = []
        for k in range(3):
            x = body(x) + k
            out.append(x)
        return out

    def list_handed_out(x):
        kept = _parts(x)
        return kept[0] + kept[-1]

    def branch(x):
        y = tail(body(x))
        if (y > 0.5).any():
            y = y * 2
        return tail(y).exp().cos()

    def item(x):
        y = tail(body(x))
        s = y.sum().item()
        return (tail(y) * s).cos().sin()

    def _front(x):
        return tail(body(x))

    def _back(y, s):
        return (tail(y) * s).cos().sin()

    def item_split(x):
        y = _front(x)
        s = y.sum().item()
        return _back(y, s)

    class Hooked(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(8, 8), nn.Linear(8, 8)

        def forward(self, x):
            return torch.tanh(self.b(torch.relu(self.a(x))))

    hooked = Hooked().eval()
    hooked.a.register_forward_hook(lambda module, args, result: None)

    def forward_hook(x):
        return tail(hooked(body(x)))

    def print_between(x):
        y = body(x)
        print(end="")
        return tail(y)

    def kwargs_call(x):
        return tail(torch.nn.functional.layer_norm(body(x), (8,), eps=1e-5))

    which = sys.argv[1] if len(sys.argv) > 1 else "with_no_grad"
    grad = "grad" in sys.argv[2:]
    fn = globals()[which]
    g = vm(fn, passes=DEEP)
    wrong = 0
    with torch.enable_grad() if grad else torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in range(24):
            if n == 16:
                before = region_runs(g)
            x = torch.randn(4, 8)
            got, want = g(x), fn(x)
            wrong += not (
                same(got.logits, want.logits)
                if which == "dataclass_returned"
                else same(got, want)
            )
    print(
        f"{which}{' (grad mode on)' if grad else ''}: {wrong} of 24 calls differ from eager; region runs per call {(region_runs(g) - before) / 8}"
    )
    report(
        g,
        only=(
            which,
            "body",
            "tail",
            "_decorated",
            "_model",
            "_parts",
            "_front",
            "_back",
            "Stack.",
            "Hooked.",
        ),
        width=260,
    )
