"""The kit: a kernel of your own as four small files that work as they stand.

    python -m torch.vm kit NAME [--dir D]

  ``NAME_kernel.py``  the kernel, in the form the kernels of ``torch.vm.kernels``
                      have: CUDA source compiled at its first launch, one
                      operator that launches it, PyTorch's operators as the
                      fallback off CUDA. As generated: ``y = a * x + b``.
  ``NAME_pass.py``    the block pass: finds the nodes, states its guard, puts
                      the kernel in through ``torch.vm.library.put_checked``
                      (launched once on a tensor made for it, then compared
                      with its nodes on the traced run, or on a run on
                      copies where the graph writes what the kernel reads).
  ``NAME_test.py``    the pass on a hand-built graph through the fallback,
                      on a step that writes what it reads, the refusing
                      side, and an accelerator case.
  ``NAME_trial.py``   builds a function, arms ``vm.trial`` with the pass,
                      prints the report and keeps the candidate when it is
                      right (``--judge``: by ``vm.no_worse``).

Interface: ``write(name, directory) -> [paths]``; ``FILES`` the four
templates by file name (``NAME`` stands for the kernel's name).
Guarantees: an existing file is never overwritten (``FileExistsError``,
nothing written); the name is a Python identifier in lower case.
"""

import os
import re
from typing import Any


CATALOG: list[dict[str, Any]] = [
    {
        "name": "torch.vm.library.kit",
        "needs": "a kernel nobody wrote yet: a kernel, its pass, test and trial: 4 files",
        "knobs": {
            "name": "the kernel's name: NAME_kernel.py and the operator vmkit::NAME",
            "directory": ("where the four files go", "."),
        },
        "regime": "python -m torch.vm kit NAME: green on the CPU as generated",
        "guard": "the generated pass refuses under gradients, puts the kernel in through put_checked, and says both in vm.explain; NAME_trial.py tries an edit in seconds; no file is overwritten",
        "example": "kit",
    },
    {
        "name": "torch.vm.library.put_checked",
        "needs": "a kernel nobody wrote yet: ONE check of a kernel before it goes in",
        "knobs": {
            "launched": (
                "per kernel (key, make, kernel, plain): launched once on tensors made for it; None: the traced run alone decides",
                None,
            ),
        },
        "regime": "on the traced run, else on copies, else on made tensors",
        "guard": "what each check proves and does not: python -m torch.vm checks. A kernel that differs is left out with a row; one that only the launch on made tensors could check goes in on that alone, and a row says so (torch.vm.trial is then the proof); without `launched` nothing goes in unchecked",
        "example": "kit",
    },
]

_KERNEL = '''"""NAME: a kernel of your own, in the form torch.vm's own kernels have.

One operator, ``vmkit::NAME``: ONE launch of a CUDA kernel where its tensor
is float32 on CUDA, PyTorch's operators everywhere else (the fallback: what
a test and a trial on the CPU run). As generated it is ``y = a * x + b``.

To make it yours, edit THE EXPRESSION in its two places, which must agree:
``SOURCE`` (the device) and ``reference`` (the fallback, and what the test
holds the device's kernel to). Then: ``python NAME_test.py`` and
``python NAME_trial.py``.

Two rules a kernel keeps. It keeps the compiled kernel per device and
nothing of a tensor: every tensor is handed in at every call and read
where it is, so a write to it is followed without a guard. And it writes
EVERY element of its result: what it does not compute (rows of a batch that
no longer run, padding) holds zero, never what the memory held before (a
NaN left there reaches the rows that run, through a later call's mask).
"""

import torch
from torch.vm.library import device


SOURCE = r"""
extern "C" __global__ void NAME(const float* x, float* y, int n, float a, float b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + b;  // THE EXPRESSION, on the device
}
"""
THREADS = 256
# The compiled kernel, per device.
_made = {}


def reference(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    """What the kernel computes, by PyTorch's operators."""
    return x * a + b  # THE EXPRESSION, as the fallback


def unfit(x: torch.Tensor) -> str | None:
    """Why the device's kernel is not for ``x`` (the fallback computes it), or None."""
    if not x.is_cuda:
        return "it is not on CUDA"
    if x.dtype != torch.float32:
        return f"it is {x.dtype}, and the kernel is written for float32"
    return None


@torch.library.custom_op("vmkit::NAME", mutates_args=())
def NAME(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    """``a * x + b`` in a tensor of its own."""
    if unfit(x) is not None or x.numel() == 0:
        return reference(x, a, b)
    x = x.contiguous()
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    index = x.device.index
    with torch.cuda.device(index):
        made = _made.get(index)
        if made is None:
            made = _made[index] = device.compiled(SOURCE, "NAME")
        n = x.numel()
        blocks = (n + THREADS - 1) // THREADS
        # The kernel's parameters: its pointers, then its ints, then its floats.
        pointers = [device.address(x), device.address(y)]
        device.launch(made, blocks, THREADS, pointers, [n], [a, b])
    return y


@NAME.register_fake
def _(x, a, b):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)
'''

_PASS = '''"""The block pass that puts NAME in the place of ``x * a + b``.

    from NAME_pass import NAME_pass
    fn = torch.vm(f, passes=(*vm.DEFAULT_PASSES, NAME_pass))   # in front of a lowering, if the list has one

What it matches: ``aten.add(aten.mul(x, a), b)`` with ``a`` and ``b`` Python
numbers, the product read by that add only.
Its guard: with gradients enabled the graph is left as it is (the kernel
has no derivative). Each kernel goes in through
``torch.vm.library.put_checked``, behind the strongest check its graph
allows: it is launched once on a tensor made for it, of the traced shape,
dtype and device, and held to ``reference``; then it is compared with its
nodes on the traced run's own values where those can be computed a second
time (a region that does not write what the kernel reads), else on one run
of the graph on copies of what it writes (a step that reads its state and
then writes it). A row of ``torch.vm.explain`` says which check it was, and
what stays as traced has one too.
"""

import torch
import torch.fx
from NAME_kernel import NAME, reference
from torch.vm import library


vm = torch.vm


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def find(gm: torch.fx.GraphModule) -> list:
    """The kernels the graph has a place for: a ``vm.Kernel`` per match,
    with the nodes it stands for and the arguments it is called with."""
    aten = torch.ops.aten
    found = []
    for add in gm.graph.nodes:
        if add.op != "call_function" or add.target is not aten.add.Tensor:
            continue
        if len(add.args) != 2 or add.kwargs or not _number(add.args[1]):
            continue
        mul = add.args[0]
        if not isinstance(mul, torch.fx.Node) or mul.target is not aten.mul.Tensor:
            continue
        if len(mul.args) != 2 or mul.kwargs or len(mul.users) != 1:
            continue
        x, a = mul.args
        if isinstance(x, torch.fx.Node) and _number(a):
            args = (x, float(a), float(add.args[1]))
            found.append(vm.Kernel([mul, add], NAME._opoverload, args))
    return found


def launch(kernel):
    """What ``put_checked`` launches the kernel on before it goes in: the
    name of the combination, what makes its arguments (a tensor of the
    traced shape, dtype and device, drawn for the check), the kernel, and
    the operators it stands for. None where the graph records no value for
    the input: the traced run's values alone decide then."""
    x, a, b = kernel.args
    like = x.meta.get("val")
    if not isinstance(like, torch.Tensor) or not all(type(n) is int for n in like.shape):
        return None
    shape, dtype, device = tuple(like.shape), like.dtype, like.device

    def make(generator):
        drawn = torch.randn(shape, generator=generator, dtype=torch.float32)
        return drawn.to(device=device, dtype=dtype), a, b

    return ("NAME", shape, dtype, str(device), a, b), make, NAME, reference


def NAME_pass(gm: torch.fx.GraphModule, input_types: list) -> torch.fx.GraphModule:
    """Puts ``NAME`` in the place of each ``x * a + b`` of the graph."""
    kernels = find(gm)
    if not kernels:
        return gm
    if gm.meta.get("vm_stage", "forward") != "forward" or torch.is_grad_enabled():
        vm.note(gm, "the graph is left as it is: gradients are enabled, and NAME has no derivative")
        return gm
    library.put_checked(gm, kernels, [launch(k) for k in kernels])
    return gm
'''

_TEST = '''"""Tests of NAME: python NAME_test.py

The pass on a hand-built graph through the fallback (the CPU), on a step
that reads its state and then writes it, the refusing side (gradients; a
kernel that is wrong), and the device's kernel against the fallback where
there is a CUDA device.
"""

import unittest
from unittest import mock

import NAME_kernel
import torch
import torch.fx
from NAME_kernel import NAME, reference
from NAME_pass import NAME_pass


vm = torch.vm
aten = torch.ops.aten


def graph(x: torch.Tensor) -> torch.fx.GraphModule:
    """``relu(x * 2.0 + 1.0)`` as a region's graph, with the traced run's
    input as the engine hands it to a pass."""
    g = torch.fx.Graph()
    node = g.placeholder("x")
    node.meta["val"] = x
    mul = g.call_function(aten.mul.Tensor, (node, 2.0))
    add = g.call_function(aten.add.Tensor, (mul, 1.0))
    g.output(g.call_function(aten.relu.default, (add,)))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    gm.meta["vm_example_inputs"] = [x]
    return gm


def targets(gm: torch.fx.GraphModule) -> list:
    return [n.target for n in gm.graph.nodes if n.op == "call_function"]


class TestNAME(unittest.TestCase):
    def passed(self, x):
        gm = graph(x)
        with torch.no_grad():
            return NAME_pass(gm, [])

    def test_the_pass_puts_the_kernel_in(self):
        x = torch.randn(4, 8)
        gm = self.passed(x)
        self.assertEqual(targets(gm), [NAME._opoverload, aten.relu.default])
        self.assertTrue(torch.equal(gm(x), torch.relu(x * 2.0 + 1.0)))
        # Another dtype goes through the fallback too.
        wide = torch.randn(4, 8, dtype=torch.float64)
        self.assertTrue(torch.equal(self.passed(wide)(wide), torch.relu(wide * 2.0 + 1.0)))

    def test_a_step_that_writes_what_it_reads(self):
        # The graph reads its state and then advances it in place: the traced
        # run's values cannot be computed a second time (the state is the one
        # the run left), so the kernel is compared on a run on copies.
        state = torch.randn(4, 8)
        g = torch.fx.Graph()
        node = g.placeholder("state")
        node.meta["val"] = state
        mul = g.call_function(aten.mul.Tensor, (node, 2.0))
        add = g.call_function(aten.add.Tensor, (mul, 1.0))
        g.call_function(aten.add_.Tensor, (node, 1.0))
        g.output(add)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        gm.meta["vm_example_inputs"] = [state]
        before = state.clone()
        with torch.no_grad():
            NAME_pass(gm, [])
        self.assertEqual(targets(gm), [NAME._opoverload, aten.add_.Tensor])
        self.assertIn("on one run of the graph on copies of the tensors it writes", gm.meta["vm_notes"][0])
        # The check wrote nothing of the program's.
        self.assertTrue(torch.equal(state, before))
        with torch.no_grad():
            self.assertTrue(torch.equal(gm(state), before * 2.0 + 1.0))
        self.assertTrue(torch.equal(state, before + 1.0))

    def test_it_refuses_and_says_why(self):
        x = torch.randn(4, 8)
        gm = graph(x)
        with torch.enable_grad():
            NAME_pass(gm, [])
        self.assertEqual(targets(gm)[:2], [aten.mul.Tensor, aten.add.Tensor])
        self.assertIn("gradients are enabled", gm.meta["vm_notes"][0])
        # A kernel that does not give what its nodes gave is left out by the check
        # (on a shape of its own: a check's verdict is kept per shape and process).
        x = torch.randn(3, 5)
        with mock.patch.object(NAME_kernel, "reference", lambda x, a, b: x * a - b):
            gm = self.passed(x)
        self.assertEqual(targets(gm)[:2], [aten.mul.Tensor, aten.add.Tensor])
        self.assertIn("is not put in the place of", gm.meta["vm_notes"][0])
        self.assertTrue(torch.equal(gm(x), torch.relu(x * 2.0 + 1.0)))

    @unittest.skipUnless(torch.cuda.is_available(), "the device's kernel needs a CUDA device")
    def test_on_an_accelerator(self):
        x = torch.randn(3, 1000, device="cuda")
        have, want = NAME(x, 2.0, 1.0), reference(x, 2.0, 1.0)
        self.assertEqual((have.shape, have.dtype, have.device), (want.shape, want.dtype, want.device))
        bound = vm.tolerance(x.dtype) * want.abs().max().item()
        self.assertLessEqual((have - want).abs().max().item(), bound)
        # A view that is not contiguous, and the pass on the device.
        skipped = x[:, ::2]
        self.assertLessEqual((NAME(skipped, 2.0, 1.0) - reference(skipped, 2.0, 1.0)).abs().max().item(), bound)
        # Every element of the result is written: none holds what the memory held.
        torch.full((3, 1000), float("nan"), device="cuda")
        self.assertFalse(NAME(x, 2.0, 1.0).isnan().any().item())
        gm = self.passed(x)
        self.assertEqual(targets(gm), [NAME._opoverload, aten.relu.default])
        self.assertLessEqual((gm(x) - torch.relu(x * 2.0 + 1.0)).abs().max().item(), bound)


if __name__ == "__main__":
    unittest.main()
'''

_TRIAL = '''"""Tries NAME on a region of a running function: python NAME_trial.py [--judge] [--device cuda]

Builds the function, calls it until its region runs, arms ``vm.trial`` with
the pass, makes the calls the trial keeps, prints the report (RIGHT or
WRONG and where; both forms' time per run) and keeps the candidate when it
is right. ``--judge``: right is judged by ``vm.no_worse()`` (the error
against a float64 run of the region's operators), for a kernel that rounds
elsewhere than the operators it replaces. Edit the kernel, run this again.
"""

import sys

import torch
from NAME_pass import NAME_pass


vm = torch.vm
# Regions after a few calls instead of at call 24 (the stock schedule: vm.DEFAULT_PASSES and 40 calls).
PASSES = vm.configure(vm.DEFAULT_PASSES, regions={"at": 8, "observe": 2})
WARM = 12


def build(device: str):
    """YOURS: the function to optimize, and what makes one call's inputs."""
    weight = torch.randn(8, 8, device=device)

    def step(x):
        h = torch.tanh(x @ weight)
        return (h * 2.0 + 1.0).relu().sum(-1)

    return step, lambda: (torch.randn(4, 8, device=device),)


def main(argv: list) -> int:
    device = argv[argv.index("--device") + 1] if "--device" in argv else "cpu"
    step, inputs = build(device)
    fn = vm(step, passes=PASSES)
    with torch.no_grad():
        for _ in range(WARM):
            fn(*inputs())
        rows = [r for r in vm.regions(fn) if r["state"] == "region" and r["runs"]]
        if not rows:
            print("no region ran: read vm.explain(fn), and the guide's section 1")
            return 1
        row = max(rows, key=lambda r: r["ops"])
        print(f"the region: {row['where']}, {row['ops']} operators")
        judge = vm.no_worse() if "--judge" in argv else None
        trial = vm.trial(fn, row, passes=(NAME_pass,), judge=judge)
        for _ in range(8):
            fn(*inputs())
        report = str(trial)
        print(report, end="")
        if not trial.right:
            print("NOT KEPT: the region runs what it ran")
            return 1
        left = ("is not put in the place of", "the graph is left as it is", "(forward): raised")
        if any(words in report for words in left):
            print("NOT IN: the pass left the kernel out (its line `pass:` above says why); nothing is kept")
            return 1
        trial.keep()
        for _ in range(4):
            fn(*inputs())
        print("KEPT: the region runs the candidate (trial.revert() takes it out)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''

FILES = {
    "NAME_kernel.py": _KERNEL,
    "NAME_pass.py": _PASS,
    "NAME_test.py": _TEST,
    "NAME_trial.py": _TRIAL,
}


def write(name: str, directory: str = ".") -> list[str]:
    """Writes the four files for a kernel called ``name`` into ``directory``
    (made if it is not there) and returns their paths."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in ("torch", "vm", "device"):
        raise ValueError(
            f"a kernel's name is a Python identifier in lower case that is no module of its files, not {name!r}"
        )
    paths = [os.path.join(directory, f.replace("NAME", name)) for f in FILES]
    there = [p for p in paths if os.path.lexists(p)]
    if there:
        raise FileExistsError(f"not written, these exist: {', '.join(there)}")
    os.makedirs(directory, exist_ok=True)
    for path, text in zip(paths, FILES.values()):
        with open(path, "w") as f:
            f.write(text.replace("NAME", name))
    return paths


def main(argv: list[str]) -> int:
    """``python -m torch.vm kit NAME [--dir D]``."""
    directory = "."
    if "--dir" in argv:
        at = argv.index("--dir")
        directory, argv = argv[at + 1], argv[:at] + argv[at + 2 :]
    if len(argv) != 1:
        print("usage: python -m torch.vm kit NAME [--dir D]")
        return 2
    try:
        paths = write(argv[0], directory)
    except (ValueError, FileExistsError) as e:
        print(e)
        return 2
    name = argv[0]
    for path in paths:
        print(path)
    where = os.path.join(directory, name)
    print(
        f"they run as they stand: python {where}_test.py; python {where}_trial.py [--judge] [--device cuda]"
    )
    print(
        f"then edit THE EXPRESSION in {name}_kernel.py (SOURCE and reference) and the match in {name}_pass.py"
    )
    return 0
