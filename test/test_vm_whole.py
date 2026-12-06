# Owner(s): ["module: dynamo"]

"""Tests of torch.vm.whole: the build-time checker made of the engine's own
judgments (torch/vm/_whole.py).

Every figure the report prints and every kind of entry has a program here
in which the right answer is known from the program's text and from the
engine's documented rules (a region needs four operators; a call of C code
ends a region; a store on an object that outlives the call makes its block
run as written; a read of a tensor's value in the middle refuses the
block). A line that is reported is the line an author changes: the tests
of the rewrites apply the catalogue's rewrite and see the entry go away.
"""

import collections
import concurrent.futures
import functools
import json
import linecache
import os
import sys
import threading
import time
import types
import unittest
import unittest.mock

import torch
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


vm = torch.vm
HAS_VM = getattr(torch, "_rust", None) is not None and sys.version_info[:2] == (3, 12)


def _counting():
    """A second instrument: a block pass that takes each region's execution
    over with a callable that counts its own calls. Returns (the count, the
    pass list with it)."""
    count = [0]

    def counting(gm: torch.fx.GraphModule, input_types: list):
        def run(*inputs):
            count[0] += 1
            return gm(*inputs)

        return vm.lower_to(gm, run)

    return count, (*vm.DEFAULT_PASSES, counting)


@functools.cache
def _module_entry_corrected() -> bool:
    """Whether a Module INSTANCE on the VM runs its regions on every call
    behind the traced one, by what the engine does (the counting lowering
    in call 41). On an engine without that correction they run on calls 26
    to 35 only, and the tests below say what the checker reports then."""
    count, passes = _counting()
    compiled = vm(_Net(), passes=passes)
    for _ in range(40):
        compiled(_x())
    before = count[0]
    compiled(_x())
    return count[0] > before


def _marks() -> dict[str, list[int]]:
    """The lines of this file by the mark they end in (``# @mark``), read
    once, when the file is imported: the lines the code objects have."""
    found: dict[str, list[int]] = {}
    with open(__file__) as f:
        for n, text in enumerate(f, 1):
            _, at, mark = text.rstrip().rpartition("# @")
            if at and mark.isidentifier():
                found.setdefault(mark, []).append(n)
    return found


_MARKS = _marks()


def _line(mark: str) -> int:
    """The line of this file that ends in ``# @mark``."""
    found = _MARKS.get(mark, [])
    if len(found) != 1:
        raise AssertionError(f"{len(found)} lines end in '# @{mark}'")
    return found[0]


def _x() -> torch.Tensor:
    return torch.arange(8.0).reshape(2, 4) - 3.0


def _fresh(fn, name=None):
    """A function of a COPY of ``fn``'s code (the same lines): new to the
    engine, which remembers a function by its code object, whatever
    program of ``fn`` this process made before. Under another ``name``
    the engine has no row of a call for it either (those are by name)."""
    name = name or fn.__name__
    code = fn.__code__.replace(co_name=name, co_qualname=name)
    return types.FunctionType(code, fn.__globals__, name, fn.__defaults__)


class _Box:
    last = None


_BOX = _Box()
_LIN = torch.nn.Linear(4, 4)
_HOOKED = torch.nn.Linear(4, 4)
_HOOKED.register_forward_hook(lambda module, args, out: out * -1.0 + 6.0)  # @hook_work
_UNHOOKED = torch.nn.Linear(4, 4)
_UNHOOKED.load_state_dict(_HOOKED.state_dict())


# ---- calls that come whole (the number: their operators, counted by hand)
def whole_straight(x):
    return torch.relu(x * 2.0 + 1.0).sum()  # mul add relu sum


def whole_module(x):
    y = torch.relu(_LIN(x))  # linear relu
    return (y * 2.0 + 1.0).sum()  # mul add sum


def whole_keywords(x, *, scale=2.0, shift=1.0):
    return torch.relu(x * scale + shift).sum()  # mul add relu sum


def whole_list(x):
    parts = []
    for k in (1.0, 2.0, 3.0):
        parts.append(x * k)  # mul, three times
    y = torch.stack(parts).sum(0)  # stack sum
    return torch.relu(y * 2.0 - 1.0).sum()  # mul sub relu sum


def whole_slice(x):
    y = x[:, 1:3] * 2.0 + 1.0  # slice mul add
    return torch.relu(y).sum()  # relu sum


WHOLE = {
    "straight": (whole_straight, {}, 4),
    "module": (whole_module, {}, 5),
    "keywords": (whole_keywords, {"scale": 3.0}, 4),
    "list": (whole_list, {}, 9),
    "slice": (whole_slice, {}, 5),
}


# ---- calls that do not, each with its rewrite
def cut_print(x):
    y = torch.relu(x * 2.0 + 1.0).exp()  # mul add relu exp: a region
    print(end="")  # @cut_print
    return torch.relu(y * 3.0 - 1.0).sum()  # mul sub relu sum: a region


def cut_print_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0).exp()
    out = torch.relu(y * 3.0 - 1.0).sum()
    print(end="")
    return out


def cut_store(x):
    y = torch.relu(x * 2.0 + 1.0)  # mul add relu
    _BOX.last = y  # @cut_store
    z = torch.relu(y * 3.0 - 1.0)  # mul sub relu
    return z.sum()  # sum


def cut_store_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0)
    z = torch.relu(y * 3.0 - 1.0)
    return z.sum(), y  # the caller keeps it: out, box.last = f(x)


def cut_item(x):
    y = torch.relu(x * 2.0 + 1.0)  # mul add relu
    s = y.sum().item()  # @cut_item
    z = torch.relu(y * s - 1.0)  # mul sub relu
    return z.sum()  # sum


def cut_item_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0)
    s = y.sum()
    z = torch.relu(y * s - 1.0)
    return z.sum()


def cut_branch(x):
    y = torch.relu(x * 2.0 + 1.0)  # mul add relu
    if y.sum() > 0:  # @cut_branch
        z = y * 3.0 - 1.0  # @cut_branch_taken
    else:
        z = y * 0.5 + 2.0
    return torch.relu(z).sum()  # @cut_branch_last


def cut_branch_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0)
    z = torch.where(y.sum() > 0, y * 3.0 - 1.0, y * 0.5 + 2.0)
    return torch.relu(z).sum()


def cut_hook(x):
    y = _HOOKED(x)  # @cut_hook
    y = torch.relu(y - 1.0)  # sub relu
    y = y * 2.0 + 0.5  # mul add
    return y.sum()  # sum


def cut_hook_rewritten(x):
    y = _UNHOOKED(x) * -1.0 + 6.0  # the hook's work, in the function
    y = torch.relu(y - 1.0)
    y = y * 2.0 + 0.5
    return y.sum()


def cut_no_grad(x):
    y = torch.relu(x * 2.0 + 1.0)  # mul add relu
    with torch.no_grad():  # @cut_no_grad
        w = y * 3.0 - 1.0  # mul sub
    z = torch.relu(y + w)  # @cut_no_grad_behind
    return z.sum()  # @cut_no_grad_last


def cut_no_grad_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0)
    w = (y * 3.0 - 1.0).detach()
    z = torch.relu(y + w)
    return z.sum()


def cut_index(x, i):
    row = x[i]  # @cut_index
    y = row * 2.0 + 1.0  # mul add
    return torch.relu(y).sum()  # relu sum


def cut_index_rewritten(x, i):
    row = x.select(0, i)
    y = row * 2.0 + 1.0
    return y.relu().sum()


def cut_try(x):
    y = torch.relu(x * 2.0 + 1.0)
    try:  # @cut_try
        z = y * 3.0 - 1.0
    except RuntimeError:
        z = y
    return torch.relu(z).sum()  # @cut_try_behind


def cut_try_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0)
    z = y * 3.0 - 1.0  # (the `try` is around the caller's call)
    return torch.relu(z).sum()


_KS = (1.0, 2.0, 3.0)


def cut_generator(x):
    y = torch.relu(x * 2.0 + 1.0)
    parts = (y * k for k in _KS)  # @cut_generator
    return torch.stack(list(parts)).sum()


def cut_generator_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0)
    parts = [y * k for k in _KS]
    return torch.stack(parts).sum()


_DEQUE = collections.deque([2.0, 3.0])


def cut_deque(x):
    y = torch.relu(x * 2.0 + 1.0)
    z = y * _DEQUE[0] - _DEQUE[1]  # @cut_deque
    return torch.relu(z).sum()


def cut_deque_rewritten(x):
    a, b = _DEQUE[0], _DEQUE[1]
    y = torch.relu(x * 2.0 + 1.0)
    z = y * a - b
    return torch.relu(z).sum()


def cut_dict(x, d):
    y = torch.relu(x * 2.0 + 1.0)  # @cut_dict_front
    d["last"] = y  # @cut_dict
    z = torch.relu(y * 3.0 - 1.0)
    return z.sum()


def cut_dict_rewritten(x, d):
    y = torch.relu(x * 2.0 + 1.0)
    z = torch.relu(y * 3.0 - 1.0)
    return z.sum(), y


_LOG: list = []


def cut_append(x):
    y = torch.relu(x * 2.0 + 1.0)  # @cut_append_front
    _LOG.append(1)  # @cut_append
    z = torch.relu(y * 3.0 - 1.0)
    return z.sum()


def cut_append_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0)
    z = torch.relu(y * 3.0 - 1.0)
    out = z.sum()
    _LOG.append(1)
    return out


def cut_nonzero(x):
    y = torch.relu(x * 2.0 - 3.0)  # @cut_nonzero_front
    index = torch.nonzero(y)  # @cut_nonzero
    return (y * 2.0).sum() + index.shape[0]  # @cut_nonzero_last


def cut_nonzero_rewritten(x):
    y = torch.relu(x * 2.0 - 3.0)
    count = (y != 0).sum()
    return (y * 2.0).sum() + count


def cut_backward(x):
    y = torch.relu(x @ _LIN.weight * 2.0 + 1.0)
    loss = (y * 3.0 - 1.0).sum()
    loss.backward()  # @cut_backward
    return loss


def cut_backward_rewritten(x):
    y = torch.relu(x @ _LIN.weight * 2.0 + 1.0)
    return (y * 3.0 - 1.0).sum()  # (the caller calls backward())


@functools.lru_cache(maxsize=8)
def _scale(n):
    return float(n) * 0.5


def cut_cache(x):
    y = torch.relu(x * 2.0 + 1.0)
    z = torch.relu(y * _scale(x.shape[0]) - 1.0)  # @cut_cache
    return z.sum()


def cut_cache_rewritten(x):
    k = float(x.shape[0]) * 0.5
    y = torch.relu(x * 2.0 + 1.0)
    z = torch.relu(y * k - 1.0)
    return z.sum()


def small(x):
    return x * 2.0 + 1.0  # @small


def no_operator(x):
    return x


class _Printing(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(4, 4)
        self.b = torch.nn.Linear(4, 4)

    def forward(self, x):
        y = torch.relu(self.a(x))  # linear relu
        y = y * 2.0 + 1.0  # mul add: a region of four
        print(end="")  # @around_print
        z = torch.relu(self.b(y))  # linear relu
        return (z * 2.0 + 1.0).sum()  # mul add sum: a region of five


_PRINTING = _Printing()


def around(x):
    w = x + 1.0  # @around_first
    r = _PRINTING.forward(w)
    return r - 1.0  # @around_last


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(4, 4)
        self.b = torch.nn.Linear(4, 4)

    def forward(self, x):
        y = torch.relu(self.a(x))  # linear relu
        y = y * 2.0 + 1.0  # mul add
        z = torch.relu(self.b(y))  # linear relu
        return (z * 2.0 + 1.0).sum()  # mul add sum


class _Grid(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.grid = None

    def forward(self, x):
        self.grid = torch.arange(4.0) * 0.5  # @grid_store
        y = torch.relu(self.lin(x) + self.grid)  # linear add relu
        y = y * 2.0 + 1.0  # mul add
        return (y - self.grid).sum()  # sub sum


class _GridRewritten(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, x):
        grid = torch.arange(4.0) * 0.5  # a local: nothing is stored
        y = torch.relu(self.lin(x) + grid)
        y = y * 2.0 + 1.0
        return (y - grid).sum()


_GRID, _GRID_REWRITTEN = _Grid(), _GridRewritten()
_GRID_REWRITTEN.lin.load_state_dict(_GRID.lin.state_dict())


class _Quiet(_Printing):
    def forward(self, x):
        y = torch.relu(self.a(x))
        y = y * 2.0 + 1.0
        z = torch.relu(self.b(y))
        return (z * 2.0 + 1.0).sum()


_QUIET = _Quiet()
_QUIET.load_state_dict(_PRINTING.state_dict())


def around_rewritten(x):
    w = x + 1.0
    r = _QUIET.forward(w)
    return r - 1.0


def _closures():
    """Functions that read a variable of this one (a closure cell)."""
    lin, k = _LIN, 3.0

    def behind_one(x):
        w = x + 1.0  # @cell_one
        r = lin(w)  # linear: the first read of the cell
        return torch.relu(r * 2.0).sum()  # mul relu sum

    def behind_one_rewritten(x, lin=lin):
        w = x + 1.0
        r = lin(w)
        return torch.relu(r * 2.0).sum()

    def between_two(x):
        y = torch.relu(x * 2.0 + 1.0).exp()  # mul add relu exp: a region
        y = y * k  # @cell_two
        return torch.relu(y * 3.0 - 1.0).sum()  # with the mul above: five

    def between_two_rewritten(x):
        scale = k  # read in front of the first operator
        y = torch.relu(x * 2.0 + 1.0).exp()
        y = y * scale
        return torch.relu(y * 3.0 - 1.0).sum()

    def in_a_loop(x):
        y = x
        for _ in range(2):  # @cell_loop_for
            y = torch.relu(lin(y) * 2.0 + 1.0).exp()  # @cell_loop
        return y.sum()  # @cell_loop_last

    def in_a_loop_rewritten(x, lin=lin):
        y = x
        for _ in range(2):
            y = torch.relu(lin(y) * 2.0 + 1.0).exp()
        return y.sum()

    return (
        behind_one,
        behind_one_rewritten,
        between_two,
        between_two_rewritten,
        in_a_loop,
        in_a_loop_rewritten,
    )


(
    CELL_ONE,
    CELL_ONE_REWRITTEN,
    CELL_TWO,
    CELL_TWO_REWRITTEN,
    CELL_LOOP,
    CELL_LOOP_REWRITTEN,
) = _closures()


def cut_grid(x):
    return _GRID.forward(x)


def cut_grid_rewritten(x):
    return _GRID_REWRITTEN.forward(x)


# ---- cuts by a value read, a branch, a loop, a history, a thread, a tool
def cut_item_last(x):
    y = torch.relu(x * 2.0 + 1.0)  # mul add relu
    s = y.sum()  # sum
    z = torch.relu(y * s - 1.0)  # mul sub relu
    out = z.sum()  # sum
    return out, s.item()  # @cut_item_last


def cut_float(x):
    y = torch.relu(x * 2.0 + 1.0).exp()  # mul add relu exp
    s = float(y.sum())  # @cut_float
    return torch.relu(y * s - 1.0).sum()  # mul sub relu sum


def cut_float_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0).exp()
    s = y.sum()
    return torch.relu(y * s - 1.0).sum(), s  # the caller reads float(s)


def cut_flag(x, flag=True):
    y = x * 2.0 + 1.0  # @cut_flag_front
    if flag:  # @cut_flag
        y = torch.relu(y).exp()  # @cut_flag_taken
    return (y * 3.0).sum()  # @cut_flag_behind


def cut_flag_rewritten(x):
    # One function per side, and the caller decides: this is the side taken.
    y = x * 2.0 + 1.0
    y = torch.relu(y).exp()
    return (y * 3.0).sum()


def cut_flag_between(x, flag=False):
    y = torch.relu(x * 2.0 + 1.0).exp()  # mul add relu exp: a region
    if flag:  # @cut_flag_between
        y = y + 0.0  # @cut_flag_between_taken
    return torch.relu(y * 3.0 - 1.0).sum()  # mul sub relu sum: a region


def cut_try_plain(x):
    try:  # @cut_try_plain
        y = torch.relu(x * 2.0 + 1.0)  # @cut_try_plain_inside
    except ValueError:
        y = x
    return (y * 3.0 - 1.0).sum()  # @cut_try_plain_behind


def cut_try_plain_rewritten(x):
    y = torch.relu(x * 2.0 + 1.0)  # (the `try` is around the caller's call)
    return (y * 3.0 - 1.0).sum()


def cut_loop_print(x):
    y = x
    for _ in range(3):
        y = torch.relu(y * 2.0 + 1.0).exp().tanh()  # five a turn: a region
        print(end="")  # @cut_loop_print
    return y.sum()  # @cut_loop_print_last


def whole_loop(x):
    y = x
    for _ in range(3):
        y = torch.relu(y * 2.0 + 1.0).exp().tanh()
    return y.sum()


def small_loop(x):
    y = x
    for k in (1.0, 2.0):
        y = y * k  # @small_loop
    return y.sum()  # @small_loop_last


def cut_grow(x, hist):
    hist.append(x)  # @cut_grow_append
    h = torch.stack(hist)  # @cut_grow_stack
    return torch.relu(h * 2.0 + 1.0).mean(0).sum()  # @cut_grow


def cut_grow_sliced(x, hist):
    hist.append(x)
    h = torch.stack(hist[-2:])  # (the list still grows)
    return torch.relu(h * 2.0 + 1.0).mean(0).sum()


def cut_grow_rewritten(x, hist):
    hist.append(x)
    del hist[:-2]  # the history keeps one length
    h = torch.stack(hist)
    return torch.relu(h * 2.0 + 1.0).mean(0).sum()


def whole_print_first(x):
    print(end="")  # @whole_print_first
    return torch.relu(x * 2.0 + 1.0).sum()


def cut_thread(x):
    out = []

    def work():
        out.append(torch.relu(x * 2.0 + 1.0).exp().sum())  # @thread_work

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    y = torch.relu(x * 3.0 - 1.0).exp()  # mul sub relu exp
    return (y * 2.0).sum()  # mul sum: six on the calling thread


_POOL = concurrent.futures.ThreadPoolExecutor(2)
_POOL_ONE = concurrent.futures.ThreadPoolExecutor(1)


def _piece(x):
    return torch.relu(x * 2.0 + 1.0).exp().sum()  # @pool_work


def cut_pool(x):
    list(_POOL.map(_piece, (x, x + 0.0)))  # add; ten on the pool
    y = torch.relu(x * 3.0 - 1.0).exp()  # mul sub relu exp
    return (y * 2.0).sum()  # mul sum


def whole_beside_a_thread(x):
    _POOL_ONE.submit(time.sleep, 0).result()  # library code alone, there
    y = torch.relu(x * 3.0 - 1.0).exp()
    return (y * 2.0).sum()


_CELLS = [0]


def _cell(source, function="step"):
    """A function ``step`` made of ``source`` as a notebook cell makes one:
    the same name and lines as the cell before it, and the source known
    to linecache. (Another ``function`` of the source: one the engine has
    no row of a call for, which are by name and line.)"""
    _CELLS[0] += 1
    name = f"<test_vm_whole cell {_CELLS[0]}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    namespace = {"torch": torch}
    exec(compile(source, name, "exec"), namespace)
    return namespace[function]


def _places(report):
    """The entries as (kind, line, operators), in the listing's order."""
    return [(e.kind, e.line, e.operators) for e in report.entries]


@unittest.skipUnless(HAS_VM, "needs the torch._rust extension")
class TestVmWholeFigures(TestCase):
    """Every figure of the report on a program whose answer is known."""

    hw_classification = HardwareClassification.GENERIC

    def figures(self, report):
        return (
            report.whole,
            report.operators,
            report.in_regions,
            report.regions,
            report.interpreter_entries,
        )

    def agrees(self, report):
        # The same call by the engine's own counters.
        self.assertTrue(report.agrees, msg=str(report.engine))
        self.assertEqual(report.engine["runs"], report.regions)
        self.assertEqual(report.engine["clock_runs"], report.regions)
        self.assertEqual(report.engine["ops"], report.in_regions)
        self.assertTrue(report.settled)

    @parametrize("name", sorted(WHOLE))
    def test_a_call_that_comes_whole(self, name):
        fn, kwargs, operators = WHOLE[name]
        report = vm.whole(fn, _x(), **kwargs)
        self.assertEqual(self.figures(report), (True, operators, operators, 1, 0))
        self.assertEqual(report.coverage, 1.0)
        self.assertEqual(report.entries, [])
        self.assertEqual(report.kinds(), {})
        self.assertEqual(report.calls, 41)
        self.agrees(report)
        head = str(report).splitlines()[0]
        self.assertEqual(
            head,
            f"torch.vm.whole: {fn.__qualname__} comes whole: {operators} of {operators} operators in regions "
            "(100.0%), 1 region, 0 entries to the interpreter",
        )

    def test_a_c_call_between_two_regions(self):
        report = vm.whole(cut_print, _x())
        # Both sides are regions of four: every operator is in a region,
        # and the call is still two region runs with the interpreter
        # between them.
        self.assertEqual(self.figures(report), (False, 8, 8, 2, 1))
        self.assertEqual(report.coverage, 1.0)
        self.assertEqual(_places(report), [("c-call", _line("cut_print"), 0)])
        self.agrees(report)

    def test_too_few_operators_for_a_region(self):
        report = vm.whole(small, _x())
        self.assertEqual(self.figures(report), (False, 2, 0, 0, 1))
        self.assertEqual(report.coverage, 0.0)
        self.assertEqual(_places(report), [("too-small", _line("small"), 2)])
        self.assertEqual(report.entries[0].names, ["aten::mul", "aten::add"])
        self.assertEqual(report.entries[0].judgment, "too small: 2 ops, fewer than 4")
        self.agrees(report)

    def test_a_call_without_an_operator(self):
        report = vm.whole(no_operator, _x())
        self.assertEqual(self.figures(report), (False, 0, 0, 0, 0))
        self.assertIsNone(report.coverage)
        self.assertEqual(report.entries, [])
        self.assertIn("the call ran no operator", report.notes[0])
        self.assertIn("no operator, 0 regions", str(report))
        self.agrees(report)

    def test_operators_in_front_of_between_and_behind_two_regions(self):
        report = vm.whole(around, _x())
        # x + 1 | region of four | print | region of five | r - 1
        self.assertEqual(self.figures(report), (False, 11, 9, 2, 3))
        self.assertEqual(report.coverage, 9 / 11)
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("around_first"), 1),
                ("too-small", _line("around_last"), 1),
                ("c-call", _line("around_print"), 0),
            ],
        )
        self.assertEqual(
            [name for name, place in report.timeline if place is None],
            ["aten::add", "aten::sub"],
        )
        self.agrees(report)

    def test_a_store_runs_its_block_as_written(self):
        report = vm.whole(cut_store, _x())
        self.assertEqual(self.figures(report), (False, 7, 0, 0, 1))
        # One entry, at the store: the line an author changes, with every
        # operator of the block.
        self.assertEqual(_places(report), [("store", _line("cut_store"), 7)])
        self.assertEqual(report.entries[0].source, "_BOX.last = y  # @cut_store")
        self.assertIn("it stores into something that outlives it", str(report))
        self.agrees(report)

    def test_a_value_read_in_the_middle(self):
        report = vm.whole(cut_item, _x())
        # (aten::item is an operator of the call: nine.)
        self.assertEqual(self.figures(report), (False, 9, 0, 0, 1))
        self.assertEqual(_places(report), [("item", _line("cut_item"), 9)])
        self.agrees(report)

    def test_a_branch_on_a_tensor(self):
        report = vm.whole(cut_branch, _x())
        # mul add relu sum gt: a region; is_nonzero, the branch taken (two
        # operators) and the last line (two) run as written.
        self.assertEqual(self.figures(report), (False, 10, 5, 1, 1))
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("cut_branch_taken"), 2),
                ("too-small", _line("cut_branch_last"), 2),
                ("branch", _line("cut_branch"), 1),
            ],
        )
        self.assertEqual(report.entries[2].names, ["aten::is_nonzero"])
        self.agrees(report)

    def test_a_forward_hook(self):
        report = vm.whole(cut_hook, _x())
        # linear, and the hook's mul add, run as written; five in a region.
        self.assertEqual(self.figures(report), (False, 8, 5, 1, 1))
        self.assertEqual(
            _places(report),
            [
                ("forward-hook", _line("hook_work"), 2),
                ("forward-hook", _line("cut_hook"), 1),
            ],
        )
        self.agrees(report)

    def test_a_grad_mode_changed_inside(self):
        # (A copy of the code: the first program of it in this process,
        # whichever test ran before.)
        fn, x = _fresh(cut_no_grad), _x().requires_grad_(True)
        report = vm.whole(fn, x)
        # The block of the `with` is refused, with the three operators in
        # front and the two inside; what is behind is too small alone.
        self.assertEqual(self.figures(report), (False, 8, 0, 0, 1))
        line = _line("cut_no_grad")
        first = [
            ("grad-mode", line, 5),
            ("too-small", _line("cut_no_grad_behind"), 2),
            ("too-small", _line("cut_no_grad_last"), 1),
        ]
        self.assertEqual(_places(report), first)
        self.assertIn("it calls torch._C._set_grad_enabled", report.entries[0].judgment)
        self.agrees(report)
        # A SECOND LOOK AT THE SAME FUNCTION. The engine remembers a
        # function by its code object: its next program starts from the
        # plan the first one ended with (the blocks cut at the `with`),
        # and has no row for the refusal that led there. The listing is of
        # the program that was measured: the same figures, every block too
        # small, and the calls of the `with` as rows of their own.
        for _ in range(2):
            again = vm.whole(fn, x)
            self.assertEqual(self.figures(again), (False, 8, 0, 0, 1))
            later = [
                ("too-small", line - 1, 3),
                ("too-small", line + 1, 2),
                ("too-small", _line("cut_no_grad_behind"), 2),
                ("too-small", _line("cut_no_grad_last"), 1),
                *[("grad-mode", line, 0)] * 3,
            ]
            self.assertEqual(_places(again), later, msg=str(again))
            self.agrees(again)
        # (Another copy of the code is new to the engine again.)
        self.assertEqual(_places(vm.whole(_fresh(cut_no_grad), x)), first)

    def test_a_handler_in_the_tensor_work(self):
        report = vm.whole(cut_try, _x())
        # The block with the `try` is refused, with the three operators
        # in front of it and the two inside: one entry, at the `try` (the
        # engine's reason names no line: the checker reads it off the
        # code's exception table). What is behind is too small alone.
        self.assertEqual(self.figures(report), (False, 7, 0, 0, 1))
        self.assertEqual(
            _places(report),
            [
                ("handler", _line("cut_try"), 5),
                ("too-small", _line("cut_try_behind"), 2),
            ],
        )
        self.assertEqual(report.entries[0].source, "try:  # @cut_try")
        self.agrees(report)

    def test_a_store_into_a_dict_it_was_given(self):
        report = vm.whole(cut_dict, _x(), {})
        # Unlike the store into an attribute, this one splits the code:
        # three operators in front (too small), four behind (a region).
        self.assertEqual(self.figures(report), (False, 7, 4, 1, 1))
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("cut_dict_front"), 3),
                ("store", _line("cut_dict"), 0),
            ],
        )
        self.agrees(report)
        after = vm.whole(cut_dict_rewritten, _x(), {})
        self.assertTrue(after.whole, msg=str(after))

    def test_a_generator_and_an_object_between_the_operators(self):
        report = vm.whole(cut_generator, _x())
        self.assertEqual(self.figures(report), (False, 8, 0, 0, 1))
        kinds = {"too-small", "changing-key", "foreign-iterator", "generator"}
        self.assertEqual(set(report.kinds()), kinds, msg=str(report))
        rows = [
            e for e in report.entries if e.kind in ("generator", "foreign-iterator")
        ]
        self.assertEqual({e.line for e in rows}, {_line("cut_generator")})
        self.agrees(report)
        report = vm.whole(cut_deque, _x())
        self.assertEqual(self.figures(report), (False, 7, 0, 0, 1))
        kinds = {"too-small", "object-out", "operand-not-read-only"}
        self.assertEqual(set(report.kinds()), kinds, msg=str(report))
        rows = [e for e in report.entries if e.kind == "operand-not-read-only"]
        self.assertEqual({e.line for e in rows}, {_line("cut_deque")})
        self.agrees(report)

    def test_an_append_and_a_result_whose_size_follows_the_data(self):
        report = vm.whole(cut_append, _x())
        # Three operators in front of the append (too small), four behind.
        self.assertEqual(self.figures(report), (False, 7, 4, 1, 1))
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("cut_append_front"), 3),
                ("append", _line("cut_append"), 0),
            ],
        )
        self.agrees(report)
        report = vm.whole(cut_nonzero, _x())
        # nonzero itself runs as written, between three operators and
        # three, each too small alone.
        self.assertEqual(self.figures(report), (False, 7, 0, 0, 1))
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("cut_nonzero_front"), 3),
                ("too-small", _line("cut_nonzero_last"), 3),
                ("data-size", _line("cut_nonzero"), 1),
            ],
        )
        self.assertEqual(report.entries[2].names, ["aten::nonzero"])
        self.agrees(report)

    def test_a_call_into_library_code_that_runs_as_written(self):
        report = vm.whole(cut_backward, _x())
        # The forward and the loss are a region of seven; backward() runs
        # as written. Every entry is at the author's line: the rows the
        # engine has for instructions inside torch.autograd are none.
        self.assertEqual(self.figures(report)[2:], (7, 1, 1))
        self.assertGreater(report.operators, 7)
        places = {(os.path.basename(e.file), e.line) for e in report.entries}
        self.assertEqual(places, {("test_vm_whole.py", _line("cut_backward"))})
        self.assertIn("backward", report.kinds())
        self.assertFalse(any(e.library for e in report.entries))
        self.agrees(report)

    def test_a_cell_read_behind_an_operator_ends_a_block_without_a_row(self):
        # The first read of a closure
        # cell ends the engine's block, and no row says so. One operator
        # in front of it is "too small" with nothing beside it.
        report = vm.whole(CELL_ONE, _x())
        self.assertEqual(self.figures(report), (False, 5, 4, 1, 1))
        self.assertEqual(_places(report), [("too-small", _line("cell_one"), 1)])
        self.agrees(report)

    def test_two_regions_that_meet_without_a_row(self):
        # The same with a region on each side: every operator is in a
        # region, the call is two runs, and the engine has no row at all.
        report = vm.whole(CELL_TWO, _x())
        self.assertEqual(self.figures(report), (False, 9, 9, 2, 1))
        self.assertEqual(_places(report), [("between-regions", _line("cell_two"), 0)])
        self.assertEqual(report.entries[0].seams, 1)
        self.assertIn("no row of torch.vm.regions says what ends", str(report))
        self.assertIn("[1 time between two region runs]", str(report))
        self.agrees(report)

    def test_an_operator_outside_its_region(self):
        report = vm.whole(cut_index, _x(), 1)
        # x[i] on an argument runs in front of the region whose lines
        # hold it, and the engine has no row for it.
        self.assertEqual(self.figures(report), (False, 5, 4, 1, 1))
        self.assertEqual(
            _places(report), [("outside-its-region", _line("cut_index"), 1)]
        )
        self.assertEqual(report.entries[0].names, ["aten::select"])
        self.agrees(report)

    def test_a_module_object_on_the_vm(self):
        net = _Net()
        report = vm.whole(net, _x())
        if _module_entry_corrected():
            self.assertEqual(self.figures(report), (True, 9, 9, 1, 0))
            self.assertEqual(report.entries, [], msg=str(report))
            self.agrees(report)
            return
        # PINS WHAT AN ENGINE WITHOUT THAT CORRECTION DOES: a
        # module OBJECT on the VM runs its regions on calls 26 to 35 and
        # never again, and torch.vm.regions keeps saying "region". The
        # checker reports the region that is lost, on this engine.
        self.assertEqual(self.figures(report), (False, 9, 0, 0, 1))
        kinds = {"module-object": len(report.entries)}
        self.assertEqual(report.kinds(), kinds, msg=str(report))
        self.assertEqual(sum(e.operators for e in report.entries), 9)
        for e in report.entries:
            # (The rows are those of this look's program alone: its ten
            # runs are its calls 26 to 35.)
            self.assertTrue(
                e.judgment.startswith("region: 1 variant(s), 10 runs, misses {};"),
                msg=e.judgment,
            )
            self.assertIn("it was not asked in this call", e.judgment)
            self.assertIn("it ran 10 times in the calls in front", e.judgment)
            self.assertIn("hand torch.vm a function, not a module object", e.rewrite)
        self.agrees(report)
        # The same through the module's bound __call__ and a partial of it.
        for handed in (net.__call__, functools.partial(net)):
            report = vm.whole(handed, _x())
            self.assertEqual(set(report.kinds()), {"module-object"}, msg=str(report))

    def test_an_item_behind_the_last_operator(self):
        # The block of an `.item()` is
        # refused wherever the read stands in it, also behind the last
        # operator, and the catalogue does not send an author there.
        report = vm.whole(cut_item_last, _x())
        self.assertEqual(self.figures(report), (False, 9, 0, 0, 1))
        self.assertEqual(_places(report), [("item", _line("cut_item_last"), 9)])
        self.assertNotIn(
            "behind the last operator or in the caller", report.entries[0].rewrite
        )
        self.assertIn("in the caller", report.entries[0].rewrite)
        self.assertIn(
            "wherever it stands, also behind the last operator",
            report.entries[0].rewrite,
        )
        self.agrees(report)

    def test_a_number_read_with_float(self):
        report = vm.whole(cut_float, _x())
        # mul add relu exp sum | item, as written | mul sub relu sum
        self.assertEqual(self.figures(report), (False, 10, 9, 2, 1))
        self.assertEqual(_places(report), [("value-read", _line("cut_float"), 1)])
        self.assertEqual(report.entries[0].names, ["aten::item"])
        self.assertNotIn("no rewrite catalogued", report.entries[0].rewrite)
        self.agrees(report)

    def test_a_python_branch_that_ends_the_blocks(self):
        # An `if` on a Python value ends the engine's block and
        # has no row. The entry at the `if` is read off the source; the
        # too-small entries beside it name it.
        report = vm.whole(cut_flag, _x(), True)
        self.assertEqual(self.figures(report), (False, 6, 0, 0, 1))
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("cut_flag_front"), 2),
                ("too-small", _line("cut_flag_taken"), 2),
                ("too-small", _line("cut_flag_behind"), 2),
                ("python-branch", _line("cut_flag"), 0),
            ],
        )
        branch = report.entries[3]
        self.assertEqual((branch.bounds, branch.seams), (6, 0))
        self.assertEqual(branch.source, "if flag:  # @cut_flag")
        self.assertIn("read off the source", branch.judgment)
        self.assertIn("(behind, front, inside)", branch.judgment)
        listed = "[next to 6 operators as written in blocks that are too small]"
        self.assertIn(listed, str(report))
        self.assertIn("an `if`", report.entries[0].rewrite)
        self.agrees(report)
        # The side that is not taken: the blocks in front and behind.
        report = vm.whole(cut_flag, _x(), False)
        self.assertEqual(self.figures(report), (False, 4, 0, 0, 1))
        self.assertEqual(
            [(e.kind, e.line, e.bounds) for e in report.entries],
            [
                ("too-small", _line("cut_flag_front"), 0),
                ("too-small", _line("cut_flag_behind"), 0),
                ("python-branch", _line("cut_flag"), 4),
            ],
        )

    def test_a_python_branch_between_two_regions(self):
        report = vm.whole(cut_flag_between, _x())
        self.assertEqual(self.figures(report), (False, 8, 8, 2, 1))
        self.assertEqual(
            _places(report), [("python-branch", _line("cut_flag_between"), 0)]
        )
        self.assertEqual((report.entries[0].seams, report.entries[0].bounds), (1, 0))
        self.assertIn(
            "the `if` of this line stands between two region runs", str(report)
        )
        self.assertIn("[1 time between two region runs]", str(report))
        self.agrees(report)
        report = vm.whole(cut_flag_between, _x(), True)
        self.assertEqual(self.figures(report), (False, 9, 8, 2, 1))
        self.assertEqual(
            [(e.kind, e.line, e.operators, e.bounds) for e in report.entries],
            [
                ("too-small", _line("cut_flag_between_taken"), 1, 0),
                ("python-branch", _line("cut_flag_between"), 0, 1),
            ],
        )

    def test_a_try_that_ends_the_blocks(self):
        report = vm.whole(cut_try_plain, _x())
        self.assertEqual(self.figures(report), (False, 6, 0, 0, 1))
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("cut_try_plain_inside"), 3),
                ("too-small", _line("cut_try_plain_behind"), 3),
                ("python-try", _line("cut_try_plain"), 0),
            ],
        )
        self.assertEqual(report.entries[2].bounds, 6)
        self.assertEqual(report.entries[2].source, "try:  # @cut_try_plain")
        self.agrees(report)

    def test_a_match_is_read_off_the_source(self):
        # A `match` on a Python value is an `if` by another
        # word. On the engine: no row, the entry is the checker's.
        step = _cell(
            "def matches(x, mode='a'):\n"
            "    y = torch.relu(x * 2.0 + 1.0).exp()\n"
            "    match mode:\n"
            "        case 'a':\n"
            "            z = y * 3.0 - 1.0\n"
            "        case _:\n"
            "            z = y * 0.5 + 2.0\n"
            "    return torch.relu(z).sum().tanh()\n",
            "matches",
        )
        report = vm.whole(step, _x())
        self.assertEqual(self.figures(report), (False, 9, 4, 1, 1), msg=str(report))
        self.assertEqual(
            _places(report),
            [("too-small", 8, 3), ("too-small", 5, 2), ("python-branch", 3, 0)],
        )
        self.assertIn(
            "the `match` of this line ends a block", report.entries[2].judgment
        )
        self.assertEqual(report.entries[2].source, "match mode:")
        self.agrees(report)

    def test_what_else_the_interpreter_decides_at(self):
        # A conditional expression, `and` / `or` and an
        # `assert` end a block of the engine's as an `if` does, with no
        # row; the checker does not measure that they are the cause. The
        # entry they leave behind names the line, read off the source.
        head = "def decides(x, flag=True):\n    y = torch.relu(x * 2.0 + 1.0).exp()\n"
        tail = "    return torch.relu(y * k - 1.0).sum().tanh()\n"
        programs = (
            ("    k = 3.0 if flag else 0.5\n", "a conditional expression"),
            ("    k = flag and 3.0 or 0.5\n", "`and` / `or`"),
            ("    assert flag\n    k = 3.0\n", "an `assert`"),
        )
        for middle, word in programs:
            report = vm.whole(_cell(head + middle + tail, "decides"), _x())
            figures = self.figures(report)
            self.assertEqual(figures, (False, 9, 9, 2, 1), msg=str(report))
            (entry,) = report.entries
            self.assertEqual(entry.kind, "between-regions")
            hint = f"(the checker, off the source: line 3 has {word}, where the interpreter decides"
            self.assertIn(hint, entry.judgment)
            self.assertIn("it may be what ends the block", entry.judgment)
            self.assertIn("a conditional expression, `and` / `or`", entry.rewrite)
            self.agrees(report)
        # ... also where the block in front of it is too small for a region.
        small = "def decides(x, flag=True):\n    y = x * 2.0 + 1.0\n"
        report = vm.whole(_cell(small + programs[0][0] + tail, "decides"), _x())
        self.assertEqual(self.figures(report), (False, 7, 5, 1, 1), msg=str(report))
        (entry,) = report.entries
        self.assertEqual((entry.kind, entry.line), ("too-small", 2))
        self.assertIn("line 3 has a conditional expression", entry.judgment)
        self.assertIn("a conditional expression, `and` / `or`", entry.rewrite)
        # A `with`: the interpreter leaves it where its
        # body ends, and the operators behind it are a block of their own.
        held = (
            "import contextlib\n"
            "def decides(x):\n"
            "    y = torch.relu(x * 2.0 + 1.0).exp()\n"
            "    with contextlib.nullcontext():\n"
            "        z = y * 3.0 - 1.0\n"
            "    return torch.relu(z).sum().tanh()\n"
        )
        report = vm.whole(_cell(held, "decides"), _x())
        self.assertEqual(self.figures(report), (False, 9, 6, 1, 1), msg=str(report))
        (entry,) = report.entries
        self.assertEqual((entry.kind, entry.line), ("too-small", 6))
        self.assertIn("line 5 has the end of a `with`", entry.judgment)
        # None where the source has none: the judgment is the row's alone.
        report = vm.whole(small_loop, _x())
        for entry in report.entries:
            self.assertNotIn("off the source: line", entry.judgment, msg=str(report))

    def test_a_loop_whose_turns_are_region_runs(self):
        # Three turns of five operators and a print. One place
        # runs three times; the print's row is the entry, and there is no
        # entry "between two regions" beside it.
        report = vm.whole(cut_loop_print, _x())
        self.assertEqual(self.figures(report), (False, 16, 15, 3, 3))
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("cut_loop_print_last"), 1),
                ("c-call", _line("cut_loop_print"), 0),
            ],
        )
        self.assertEqual(list(report.engine["ran"].values()), [3])
        self.assertEqual(len({place for _, place in report.timeline if place}), 1)
        self.agrees(report)
        report = vm.whole(whole_loop, _x())
        self.assertEqual(self.figures(report), (True, 16, 16, 1, 0))
        # Fewer operators than a region needs in all: the loop is not
        # what keeps them out of one, and no entry says it is.
        report = vm.whole(small_loop, _x())
        self.assertEqual(self.figures(report), (False, 3, 0, 0, 1))
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("small_loop"), 2),
                ("too-small", _line("small_loop_last"), 1),
            ],
        )

    def test_a_cell_read_in_every_turn_of_a_loop(self):
        report = vm.whole(CELL_LOOP, _x())
        self.assertEqual(self.figures(report), (False, 11, 10, 2, 2))
        self.assertEqual(
            _places(report),
            [
                ("too-small", _line("cell_loop_last"), 1),
                ("between-regions", _line("cell_loop"), 0),
            ],
        )
        seam = report.entries[1]
        self.assertEqual(seam.seams, 1)
        loop = f"in the body of the `for` loop of line {_line('cell_loop_for')}"
        self.assertIn(loop, seam.judgment)
        self.agrees(report)

    def test_a_place_that_holds_as_many_regions_as_it_may(self):
        # A history that grows on every call. The place is a
        # region with sixteen variants, none of them for this call.
        report = vm.whole(cut_grow, _x(), [])
        self.assertEqual(self.figures(report), (False, 6, 0, 0, 1))
        self.assertEqual(
            _places(report),
            [
                ("variants-used-up", _line("cut_grow"), 5),
                ("variants-used-up", _line("cut_grow_stack"), 1),
                ("append", _line("cut_grow_append"), 0),
            ],
        )
        self.assertTrue(
            report.entries[0].judgment.startswith("region: 16 variant(s), 0 runs"),
            msg=report.entries[0].judgment,
        )
        self.assertIn("Regions.variants == 16", report.entries[0].judgment)
        self.agrees(report)

    def test_the_rows_are_those_of_the_program_that_was_measured(self):
        # A function made again under the same name and lines
        # (a notebook cell). The places of the report are those of this
        # look's program: a region of the cell before it is no entry.
        first = (
            "def step(x):\n    y = torch.relu(x * 2.0 + 1.0).exp()\n    y = y * 1.0\n"
        )
        first += "    return torch.relu(y * 3.0 - 1.0).sum()\n"
        report = vm.whole(_cell(first), _x())
        self.assertEqual(self.figures(report), (True, 9, 9, 1, 0))
        second = first.replace("y = y * 1.0", "s = y.sum().item()")
        report = vm.whole(_cell(second), _x())
        # mul add relu exp sum item, refused; mul sub relu sum: a region.
        self.assertEqual(report.operators, 10)
        self.assertEqual(report.kinds().get("item"), 1, msg=str(report))
        item = next(e for e in report.entries if e.kind == "item")
        self.assertEqual((item.line, item.source), (3, "s = y.sum().item()"))
        gone = {
            "region-not-entered",
            "region-lost",
            "module-object",
            "variants-used-up",
        }
        self.assertFalse(gone & set(report.kinds()), msg=str(report))
        self.agrees(report)

    def test_a_region_whose_checks_turn_the_call_down(self):
        report = vm.whole(cut_grid, _x())
        self.assertEqual(self.figures(report), (False, 9, 0, 0, 1))
        kinds = report.kinds()
        self.assertEqual(set(kinds), {"store", "region-missed"}, msg=str(report))
        store = [e for e in report.entries if e.kind == "store"]
        self.assertEqual(
            [(e.line, e.operators) for e in store], [(_line("grid_store"), 2)]
        )
        missed = [e for e in report.entries if e.kind == "region-missed"]
        self.assertEqual(sum(e.operators for e in missed), 7)
        for e in missed:
            self.assertIn("its checks turned this call down", e.judgment)
            self.assertIn("read: a namespace or a container", e.judgment)
        self.agrees(report)


REWRITES = {
    # kind: (before, after, the arguments behind x, the operators after)
    "c-call": (cut_print, cut_print_rewritten, (), 8),
    "store": (cut_store, cut_store_rewritten, (), 7),
    "item": (cut_item, cut_item_rewritten, (), 8),
    "branch": (cut_branch, cut_branch_rewritten, (), 12),
    "forward-hook": (cut_hook, cut_hook_rewritten, (), 8),
    "grad-mode": (cut_no_grad, cut_no_grad_rewritten, (), 9),
    "outside-its-region": (cut_index, cut_index_rewritten, (1,), 5),
    "region-missed": (cut_grid, cut_grid_rewritten, (), 9),
    "between-regions": (CELL_TWO, CELL_TWO_REWRITTEN, (), 9),
    "handler": (cut_try, cut_try_rewritten, (), 7),
    "generator": (cut_generator, cut_generator_rewritten, (), 8),
    "foreign-iterator": (cut_generator, cut_generator_rewritten, (), 8),
    "changing-key": (cut_generator, cut_generator_rewritten, (), 8),
    "operand-not-read-only": (cut_deque, cut_deque_rewritten, (), 7),
    "object-out": (cut_deque, cut_deque_rewritten, (), 7),
    "append": (cut_append, cut_append_rewritten, (), 7),
    "data-size": (cut_nonzero, cut_nonzero_rewritten, (), 8),
    "backward": (cut_backward, cut_backward_rewritten, (), 7),
    "lru-cache": (cut_cache, cut_cache_rewritten, (), 7),
    "value-read": (cut_float, cut_float_rewritten, (), 9),
    "python-branch": (cut_flag, cut_flag_rewritten, (), 6),
    "python-try": (cut_try_plain, cut_try_plain_rewritten, (), 6),
}


@unittest.skipUnless(HAS_VM, "needs the torch._rust extension")
class TestVmWholeRewrites(TestCase):
    """The catalogue's rewrite, applied: the entry is there before and gone
    after, and the function still computes what it computed."""

    hw_classification = HardwareClassification.GENERIC

    @parametrize("kind", sorted(REWRITES))
    def test_the_rewrite_takes_the_entry_away(self, kind):
        from torch.vm import _whole_rewrites

        before, after, rest, operators = REWRITES[kind]
        x = _x().requires_grad_(kind == "grad-mode")
        found = vm.whole(before, x, *rest)
        self.assertFalse(found.whole)
        self.assertIn(kind, found.kinds())
        mine = [e for e in found.entries if e.kind == kind]
        for e in mine:
            self.assertEqual(e.rewrite, _whole_rewrites.REWRITES[kind])
        # (A chain into library code has rows there too: one is the author's.)
        own = [e for e in mine if os.path.basename(e.file) == "test_vm_whole.py"]
        self.assertTrue(own, msg=str(found))
        report = vm.whole(after, x, *rest)
        self.assertTrue(report.whole, msg=str(report))
        self.assertEqual(report.entries, [])
        self.assertEqual((report.operators, report.in_regions), (operators, operators))
        want, got = before(x, *rest), after(x, *rest)
        got = got[0] if isinstance(got, tuple) else got
        self.assertEqual(want, got)

    def test_too_small_goes_with_the_cut_beside_it(self):
        # The rewrite of "too-small" is the rewrite of its neighbour: with
        # the print of the module behind its tensor work, x + 1 and r - 1
        # are in the one region.
        self.assertIn("too-small", vm.whole(around, _x()).kinds())
        report = vm.whole(around_rewritten, _x())
        self.assertTrue(report.whole, msg=str(report))
        self.assertEqual(report.operators, 11)
        self.assertEqual(around(_x()), around_rewritten(_x()))

    def test_too_small_in_front_of_a_cell(self):
        # ... or, with no entry beside it, of the cell that is read behind
        # it: bound as a default, the function comes whole.
        found = vm.whole(CELL_ONE, _x())
        self.assertEqual(found.kinds(), {"too-small": 1}, msg=str(found))
        report = vm.whole(CELL_ONE_REWRITTEN, _x())
        self.assertTrue(report.whole, msg=str(report))
        self.assertEqual(report.operators, 5)
        self.assertEqual(CELL_ONE(_x()), CELL_ONE_REWRITTEN(_x()))

    def test_a_module_object_through_a_function(self):
        # The rewrite of "module-object": a function, not the module.
        net = _Net()
        if not _module_entry_corrected():
            self.assertIn("module-object", vm.whole(net, _x()).kinds())

        def step(x):
            return net(x)

        report = vm.whole(step, _x())
        self.assertTrue(report.whole, msg=str(report))
        self.assertEqual(report.operators, 9)

    def test_a_cell_in_a_loop_bound_as_a_default(self):
        found = vm.whole(CELL_LOOP, _x())
        self.assertIn("between-regions", found.kinds())
        report = vm.whole(CELL_LOOP_REWRITTEN, _x())
        self.assertTrue(report.whole, msg=str(report))
        self.assertEqual(report.operators, 11)
        self.assertEqual(CELL_LOOP(_x()), CELL_LOOP_REWRITTEN(_x()))

    def test_a_history_trimmed_to_one_length(self):
        from torch.vm import _whole_rewrites

        # The rewrite of "variants-used-up". A slice of the list that
        # still grows does not do, as the catalogue says.
        found = vm.whole(cut_grow, _x(), [])
        self.assertIn("variants-used-up", found.kinds())
        rewrite = _whole_rewrites.REWRITES["variants-used-up"]
        self.assertEqual(found.entries[0].rewrite, rewrite)
        self.assertIn("a slice of a list that still grows does not do", rewrite)
        sliced = vm.whole(cut_grow_sliced, _x(), [])
        self.assertIn("variants-used-up", sliced.kinds(), msg=str(sliced))
        report = vm.whole(cut_grow_rewritten, _x(), [])
        self.assertTrue(report.whole, msg=str(report))
        self.assertEqual((report.operators, report.in_regions), (6, 6))
        a, b = [_x()], [_x()]
        self.assertEqual(cut_grow(_x(), a), cut_grow_rewritten(_x(), b))


@unittest.skipUnless(HAS_VM, "needs the torch._rust extension")
class TestVmWholeCall(TestCase):
    """The call itself: the listing, strict, what it takes and leaves."""

    hw_classification = HardwareClassification.GENERIC

    def test_the_listing(self):
        # (Under a name of its own: the engine has no row for it yet,
        # whichever test looked at cut_print before.)
        report = vm.whole(_fresh(cut_print, "cut_print_listed"), _x())
        from torch.vm import _whole_rewrites

        lines = str(report).splitlines()
        self.assertEqual(
            lines[0],
            "torch.vm.whole: cut_print_listed: 1 error: 8 of 8 operators in regions (100.0%), 2 regions, "
            "1 entry to the interpreter",
        )
        self.assertEqual(
            lines[1],
            f'  test_vm_whole.py:{_line("cut_print")}  print(end="")  # @cut_print'
            "  [the engine's row: not measured in this call]",
        )
        self.assertTrue(lines[2].startswith("      not movable: %"), msg=lines[2])
        self.assertTrue(lines[2].endswith("called <built-in function print>"))
        self.assertEqual(lines[3], "      -> " + _whole_rewrites.REWRITES["c-call"])
        self.assertEqual(len(lines), 4)
        self.assertEqual(repr(report), str(report))

    def test_strict_raises_the_listing(self):
        with self.assertRaises(vm.NotWhole) as caught:
            vm.whole(cut_store, _x(), strict=True)
        report = caught.exception.report
        self.assertEqual(str(caught.exception), str(report))
        self.assertEqual(_places(report), [("store", _line("cut_store"), 7)])
        self.assertIsInstance(caught.exception, RuntimeError)
        self.assertTrue(vm.whole(whole_straight, _x(), strict=True).whole)
        with self.assertRaises(vm.NotWhole):
            vm.whole(no_operator, _x(), strict=True)

    def test_a_function_from_torch_vm_is_not_called(self):
        # The checker makes a program of its own of the function it was
        # made of: the one it is handed is as it was.
        compiled = vm(whole_straight)
        for _ in range(7):
            compiled(_x())
        report = vm.whole(compiled, _x())
        self.assertTrue(report.whole)
        self.assertEqual((report.calls, report.programs), (41, 1))
        self.assertEqual(report.name, "whole_straight")
        self.assertEqual(compiled.__vm_program__.calls, 7)
        # ... and every report of one says whose figures these are.
        said = "whole_straight was handed in as a function from torch.vm: it was not called"
        self.assertEqual(len(report.notes), 1)
        self.assertIn(said, report.notes[0])
        self.assertIn("under its pass list, and say nothing of what", report.notes[0])
        self.assertIn(f"note: {said}", str(report))
        report = vm.whole(compiled, _x(), passes=vm.DEFAULT_PASSES)
        self.assertIn("under the pass list given", report.notes[0])
        self.assertEqual(vm.whole(whole_straight, _x()).notes, [])

    def test_a_function_from_torch_vm_that_has_learned(self):
        # The function handed in has every variant its place
        # may have (20 shapes, one call each) and runs no region on the
        # call that is looked at; the checker's own program of the same
        # function runs one. The report is of the checker's program and
        # must not say "comes whole" of the object handed in.
        count, passes = _counting()
        learned = _fresh(whole_straight, "learned")
        compiled = vm(learned, passes=passes)
        for _ in range(24):
            compiled(torch.ones(2, 4))
        for k in range(20):
            compiled(torch.ones(3 + k, 4))
        x = torch.ones(40, 4)
        compiled(x)
        self.assertEqual(count[0], 0)
        calls = compiled.__vm_program__.calls
        report = vm.whole(compiled, x)
        self.assertEqual(count[0], 16)
        self.assertEqual(compiled.__vm_program__.calls, calls)
        self.assertTrue(report.measured)
        self.assertFalse(report.whole)
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (False, 4, 4, 1, 0), msg=str(report))
        text = str(report)
        head = "learned: NOT SEEN WHOLE: the function handed in may have LEARNED another thing than the program measured"
        self.assertIn(head, text)
        self.assertIn("region: 16 variant(s), 0 runs", report.unseen[0])
        self.assertIn("every variant the place may have is taken", report.unseen[0])
        self.assertIn("On a program of the checker's own: 4 of 4 operators", text)
        self.assertIn("learned was handed in as a function from torch.vm", text)
        with self.assertRaises(vm.NotWhole):
            vm.whole(compiled, x, strict=True)
        # Thirty calls later the engine has closed the place: its row says so.
        for _ in range(30):
            compiled(x)
        self.assertEqual(count[0], 32)
        report = vm.whole(compiled, x)
        self.assertFalse(report.whole)
        self.assertIn("refused: most regions traced at its place", report.unseen[0])
        # The function as written is looked at for what its code comes
        # to: nothing was handed in that has learned.
        report = vm.whole(learned, x, strict=True)
        self.assertTrue(report.whole)
        self.assertEqual(report.unseen, [])
        # One that ran its region in its own calls: the note, and whole.
        steady = vm(_fresh(whole_straight, "steady"))
        for _ in range(40):
            steady(_x())
        report = vm.whole(steady, _x(), strict=True)
        self.assertTrue(report.whole)
        self.assertEqual(len(report.notes), 1)

    def test_regions_is_what_a_lowering_of_its_own_counts(self):
        # A second instrument: with a lowering in the pass
        # list the figures are those of the program. What the lowering
        # runs is not counted (compiled code logs no operator, a graph
        # module others, and the engine copies what it returns).
        count, passes = _counting()
        module = 1 if _module_entry_corrected() else 0
        programs = (
            (cut_print, (False, 8, 8, 2, 1)),
            (whole_straight, (True, 4, 4, 1, 0)),
            (whole_module, (True, 5, 5, 1, 0)),
            (_Net(), (True, 9, 9, 1, 0) if module else (False, 9, 0, 0, 1)),
        )
        for fn, figures in programs:
            before = count[0]
            report = vm.whole(fn, _x(), passes=passes)
            self.assertEqual(TestVmWholeFigures.figures(self, report), figures)
            regions = figures[3]
            # The lowering ran in calls 26 to 41 of the checker's program
            # (of a module object without the correction: in 26 to 35).
            ran = 16 * regions if regions else 10 * (not module)
            self.assertEqual(count[0] - before, ran, msg=str(report))
            self.assertEqual(report.lowered, regions > 0)
            self.assertTrue(report.agrees, msg=str(report))
            self.assertEqual(report.engine["runs"], regions)
            if regions:
                self.assertIn("the pass list lowers regions", " ".join(report.notes))
                self.assertNotIn("unplaced", report.kinds())
        report = vm.whole(whole_straight, _x(), passes=passes)
        self.assertEqual(
            [name for name, _ in report.timeline],
            ["aten::mul", "aten::add", "aten::relu", "aten::sum"],
        )

    def test_a_lowering_that_logs_no_operator(self):
        # What compiled code does: the region's function runs and the
        # operator log sees nothing of it.
        rust = torch._rust

        def silent(gm: torch.fx.GraphModule, input_types: list):
            return vm.lower_to(gm, lambda *inputs: rust._oplog_paused(gm, *inputs))

        passes = (*vm.DEFAULT_PASSES, silent)
        report = vm.whole(whole_straight, _x(), passes=passes)
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (True, 4, 4, 1, 0), msg=str(report))
        self.assertTrue(report.lowered and report.agrees)
        with self.assertRaises(vm.NotWhole):
            vm.whole(cut_print, _x(), passes=passes, strict=True)
        self.assertTrue(
            vm.whole(whole_straight, _x(), passes=passes, strict=True).whole
        )

    def test_the_pass_list(self):
        # `passes` is the pass list of the checker's program; a function
        # from torch.vm is looked at under its own unless one is given.
        count, passes = _counting()
        compiled = vm(whole_straight, passes=passes)
        report = vm.whole(compiled, _x())
        self.assertEqual(count[0], 16)
        self.assertTrue(report.whole and report.lowered)
        report = vm.whole(compiled, _x(), passes=vm.DEFAULT_PASSES)
        self.assertEqual(count[0], 16)
        self.assertTrue(report.whole)
        self.assertFalse(report.lowered)
        # No pass makes a region: nothing is in one.
        report = vm.whole(whole_straight, _x(), passes=())
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (False, 4, 0, 0, 1), msg=str(report))
        self.assertEqual(report.kinds(), {"no-regions-pass": 1})
        self.assertIn("the pass list has no vm.Regions pass", report.notes[0])
        self.assertIn(
            "the pass list has no vm.Regions pass", report.entries[0].judgment
        )
        self.assertTrue(report.agrees)

    def test_a_region_run_under_a_region_run(self):
        # A call that a pass merged into a region, whose callee is a
        # function from torch.vm with a region of its own: its run is
        # part of the outer run, and no run of its own.
        def straight(x):
            return torch.relu(x * 2.0 + 1.0).sum(0)

        inner = vm(straight)
        for _ in range(40):
            inner(_x())

        def nested(x, inner=inner):
            y = torch.relu(x * 2.0 + 1.0).exp()
            z = inner(y)
            return torch.relu(z * 3.0 - 1.0).sum()

        def merge(cfg: vm.Cfg) -> None:
            for call in cfg.calls():
                if call.callee is inner:
                    cfg.merge_across(call)

        report = vm.whole(nested, _x(), passes=(*vm.DEFAULT_PASSES, merge))
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (True, 12, 12, 1, 0), msg=str(report))
        self.assertTrue(report.agrees, msg=str(report))
        self.assertEqual(report.engine["runs"], 2)
        self.assertIn(
            "1 region run ran under another region's run", " ".join(report.notes)
        )
        self.assertEqual(len({place for _, place in report.timeline}), 1)

    def test_operators_is_the_operator_log_of_the_call_as_written(self):
        rust = torch._rust
        for fn in (whole_straight, cut_print, cut_branch, around, cut_item):
            _, log = rust._oplog(fn, _x())
            self.assertEqual(vm.whole(fn, _x()).operators, len(log["ops"]))

    def test_it_leaves_nothing_behind(self):
        import torch._rust_inductor as ri

        x = _x()
        want = cut_branch(x)
        tools = [sys.monitoring.get_tool(k) for k in range(6)]
        run, hand_out = vm._Program.run, ri.results.hand_out
        report = vm.whole(cut_branch, x)
        self.assertEqual(cut_branch(x), want)
        self.assertEqual([sys.monitoring.get_tool(k) for k in range(6)], tools)
        # The door of every program and the engine's way out of a region
        # are the objects they were (the checker replaces both for a look).
        self.assertIs(vm._Program.run, run)
        self.assertIs(ri.results.hand_out, hand_out)
        self.assertEqual(hand_out.__name__, "hand_out")
        # ... also when the measured call raises.
        turn = []

        def raises(x):
            turn.append(1)
            if len(turn) == 42:
                raise ZeroDivisionError
            return torch.relu(x * 2.0 + 1.0).sum()

        with self.assertRaises(ZeroDivisionError):
            vm.whole(raises, x)
        self.assertIs(vm._Program.run, run)
        self.assertIs(ri.results.hand_out, hand_out)
        self.assertTrue(all(t.timed is None for t in ri.traces))
        self.assertFalse(
            any("a window is already open" in (t.why or "") for t in ri.traces)
        )
        json.dumps(report.data())
        self.assertEqual(report.data()["entries"][0]["kind"], "too-small")

    def test_a_function_that_calls_a_function_from_torch_vm(self):
        from torch.vm import _whole

        # The measured call runs under the checker's window of the
        # operator log, where a trace that ANY program begins is refused
        # for good. So a function from torch.vm of the caller's own is
        # entered by NO call of the checker's: where a call meets one it
        # runs as written, and from then on a program of the checker's
        # own stands in for it on the VM.
        inner = vm(whole_straight)

        def outer(x):
            return inner(x) * 3.0 - 1.0

        frames = _whole._tool_frames(torch._rust)
        report = vm.whole(outer, _x())
        self.assertEqual(report.operators, 6)
        self.assertTrue(report.agrees)
        # The first forty calls met it and ran it as written; then the
        # checker began again.
        self.assertEqual((report.programs, report.calls), (2, 40 + 41))
        self.assertEqual(inner.__vm_program__.calls, 0)
        self.assertNotIn("run", vars(inner.__vm_program__))
        self.assertEqual(vm._Program.run.__qualname__, "_Program.run")
        note = " ".join(report.notes)
        own = "the checker's calls met 1 function from torch.vm of the caller's own (whole_straight) and entered none"
        self.assertIn(own, note)
        self.assertIn("the look cost them no call and no trace", note)
        self.assertTrue(report.entries)
        for e in report.entries:
            self.assertEqual(os.path.basename(e.file), "test_vm_whole.py", msg=str(e))
        # No frame of a program ran under the checker's line tool: the
        # engine's row "every function" is as it was.
        self.assertEqual(_whole._tool_frames(torch._rust), frames)
        self.assertNotIn("line tool", note)
        later = vm.whole(whole_slice, _x())
        self.assertTrue(later.whole)
        self.assertEqual(later.leftover, [])
        self.assertEqual(later.notes, [])

    def test_a_look_costs_an_inner_function_from_torch_vm_no_region(self):
        # One call further in: the function that is looked at
        # CALLS a function from torch.vm of the caller's own, and the
        # measured call is one that inner program would trace in. Its
        # region runs call by call are those of one never looked at.
        def after(look):
            count, passes = _counting()

            def straight(x):
                return torch.relu(x * 2.0 + 1.0).sum(0)

            inner = vm(straight, passes=passes)

            def outer(x, inner=inner):
                return torch.relu(inner(x) * 3.0 - 1.0).sum()

            for _ in range(24):
                inner(_x())
            if look:
                # One program that met `inner`, one whose measured call
                # the engine traced in (its 25th, and the stand-in's),
                # and the one that is measured.
                report = vm.whole(outer, _x(), calls=24)
                self.assertEqual(
                    (report.operators, report.in_regions), (8, 8), msg=str(report)
                )
                self.assertEqual(report.programs, 3)
                self.assertTrue(report.agrees)
                # (The stand-in has `inner`'s pass list: its one run, in
                # the measured call.)
                self.assertEqual(count[0], 1)
            self.assertEqual(inner.__vm_program__.calls, 24)
            runs = []
            for _ in range(40):
                before = count[0]
                inner(_x())
                runs.append(count[0] - before)
            rows = [
                r for r in vm.regions(inner) if "a window is already open" in str(r)
            ]
            self.assertEqual(rows, [])
            return runs

        runs = after(True)
        self.assertEqual(runs, [0] + [1] * 39)
        self.assertEqual(runs, after(False))

    def test_an_inner_function_first_entered_in_the_measured_call(self):
        # A function from torch.vm with 24 calls of its own
        # (its next call is the one it traces in), which the function
        # that is looked at enters in its 42nd call alone: the measured
        # one. No program of the caller's runs under the checker's window:
        # it ran as written there, that call was no measurement, and the
        # look began again. Its region runs call by call are those of one
        # never looked at.
        count, passes = _counting()

        def straight(x):
            return torch.relu(x * 2.0 + 1.0).sum(0)

        inner = vm(straight, passes=passes)
        for _ in range(24):
            inner(_x())
        turn = []

        def outer(x, inner=inner, turn=turn):
            turn.append(1)
            if len(turn) == 42:
                return inner(x).sum()
            return torch.relu(x * 3.0 - 1.0).exp().sum()

        report = vm.whole(outer, _x())
        self.assertEqual(inner.__vm_program__.calls, 24)
        self.assertEqual(count[0], 0)
        self.assertNotIn("run", vars(inner.__vm_program__))
        self.assertEqual((report.programs, report.calls), (2, 41 + 41))
        self.assertEqual(len(turn), report.calls + report.programs)
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (True, 5, 5, 1, 0), msg=str(report))
        note = " ".join(report.notes)
        self.assertIn("the checker's calls met 1 function from torch.vm", note)
        self.assertIn(".<locals>.straight) and entered none", note)
        runs = []
        for _ in range(40):
            before = count[0]
            inner(_x())
            runs.append(count[0] - before)
        self.assertEqual(runs, [0] + [1] * 39)
        rows = [r for r in vm.regions(inner) if "a window is already open" in str(r)]
        self.assertEqual(rows, [])

    def test_a_function_from_torch_vm_that_is_another_in_every_call(self):
        # The checker makes a program of its own for each function from
        # torch.vm that its calls meet, and begins again. A call that
        # makes another one every time is not measured.
        def anew(x):
            inner = vm(whole_straight)
            return inner(x) * 3.0 - 1.0

        report = vm.whole(anew, _x(), calls=6)
        self.assertFalse(report.measured or report.whole)
        # Six calls that met six, and three rounds that met one more.
        self.assertEqual((report.programs, report.calls), (4, 6 + 3))
        text = str(report)
        head = "anew: NOT MEASURED: the checker's calls met a function from torch.vm that they had not met before, in 4 rounds in a row (the last: whole_straight;"
        self.assertIn(head, text)
        self.assertNotIn("operators in regions", text)
        with self.assertRaises(vm.NotWhole):
            vm.whole(anew, _x(), calls=6, strict=True)
        self.assertEqual(vm._Program.run.__qualname__, "_Program.run")
        # Six that take turns are met in the first round, all of them.
        made = [vm(whole_straight) for _ in range(6)]
        turn = []

        def cycling(x, made=made, turn=turn):
            turn.append(1)
            inner = made[len(turn) % 6]
            return inner(x) * 3.0 - 1.0

        report = vm.whole(cycling, _x())
        self.assertTrue(report.measured)
        self.assertEqual((report.programs, report.calls), (2, 40 + 41))
        self.assertEqual(report.operators, 6)
        self.assertIn("met 6 functions from torch.vm", " ".join(report.notes))
        for inner in made:
            self.assertEqual(inner.__vm_program__.calls, 0)
            self.assertNotIn("run", vars(inner.__vm_program__))

    def test_one_look_at_a_time(self):
        import torch._rust_inductor as ri
        from torch.vm import _whole

        # A look replaces the door of every program
        # (`vm._Program.run`) for its own thread; two at once left the
        # checker's recorder there for good, and a function that neither
        # looked at ran no region any more. The second look waits for the
        # first: it is begun on another thread from inside the first
        # look's first call, and calls nothing until that look is done.
        count, passes = _counting()
        bystander = vm(_fresh(whole_straight, "bystander"), passes=passes)
        for _ in range(30):
            bystander(_x())
        self.assertEqual(count[0], 5)
        inner = vm(_fresh(whole_straight, "entered"))
        run, hand_out = vm._Program.run, ri.results.hand_out
        seen, reports, calls = [], {}, []

        def other(x, inner=inner):
            calls.append(threading.get_ident())
            return inner(x) * 2.0 + 1.0

        def second():
            reports["other"] = vm.whole(other, _x())

        thread = threading.Thread(target=second)

        def slow(x, inner=inner):
            if not seen:
                thread.start()
                thread.join(0.5)
                seen.append((thread.is_alive(), len(calls), _whole._LOOKING[:]))
            return inner(x) * 3.0 - 1.0

        reports["slow"] = vm.whole(slow, _x())
        thread.join(120)
        self.assertEqual(seen, [(True, 0, [threading.get_ident()])])
        self.assertEqual(set(calls), {thread.ident})
        self.assertEqual(len(calls), 82)
        for report in reports.values():
            self.assertEqual((report.programs, report.calls), (2, 81))
            self.assertEqual((report.operators, report.in_regions), (6, 4))
            self.assertEqual(report.unseen, [])
        # Afterwards: the door is the class's own, nothing is held, and
        # the bystander runs its region in every call.
        self.assertIs(vm._Program.run, run)
        self.assertEqual(vm._Program.run.__qualname__, "_Program.run")
        self.assertIs(ri.results.hand_out, hand_out)
        self.assertEqual(_whole._LOOKING, [])
        self.assertFalse(_whole._LOOK.locked())
        self.assertEqual(inner.__vm_program__.calls, 0)
        self.assertNotIn("run", vars(inner.__vm_program__))
        runs = []
        for _ in range(10):
            before = count[0]
            bystander(_x())
            runs.append(count[0] - before)
        self.assertEqual(runs, [1] * 10)
        self.assertFalse(
            any("a window is already open" in (t.why or "") for t in ri.traces)
        )

    def test_a_look_inside_a_look(self):
        from torch.vm import _whole

        # A function that calls the checker: the look it is called in
        # holds the lock, and a second on its thread would wait for ever.
        def nests(x):
            vm.whole(whole_straight, _x())
            return x * 2.0

        run = vm._Program.run
        with self.assertRaisesRegex(RuntimeError, "a look inside a look"):
            vm.whole(nests, _x())
        self.assertIs(vm._Program.run, run)
        self.assertEqual(_whole._LOOKING, [])
        self.assertFalse(_whole._LOOK.locked())
        self.assertTrue(vm.whole(whole_straight, _x()).whole)

    def test_the_checkers_programs_verify_as_the_function_handed_in(self):
        # `verify` of a function from torch.vm is that of the
        # checker's program of it, and of the program that stands in for
        # one its calls meet (both are made with `vm.vm`).
        def straight(x):
            return torch.relu(x * 2.0 + 1.0).sum(0)

        inner = vm.vm(straight, verify=True)

        def outer(x, inner=inner):
            return torch.relu(inner(x) * 3.0 - 1.0).sum()

        handed = vm.vm(outer, verify=True)
        with unittest.mock.patch.object(vm, "vm", wraps=vm.vm) as made:
            report = vm.whole(handed, _x())
        self.assertEqual(report.programs, 2)
        want = [(outer, True), (straight, True), (outer, True)]
        got = [(c.args[0], c.kwargs.get("verify")) for c in made.call_args_list]
        self.assertEqual(got, want)
        self.assertTrue(all("passes" in c.kwargs for c in made.call_args_list))
        with unittest.mock.patch.object(vm, "vm", wraps=vm.vm) as made:
            vm.whole(outer, _x())
        got = [(c.args[0], c.kwargs.get("verify")) for c in made.call_args_list]
        self.assertEqual(got, [(outer, False), (straight, True), (outer, False)])

    def test_the_measured_call_on_the_call_the_engine_traces_in(self):
        import torch._rust_inductor as ri

        # On the real engine. With calls=24 the measured call
        # is call 25 of the program: the one the engine traces in, and its
        # trace finds the window of the operator log taken. That program
        # is thrown away, and another is measured one call further on.
        report = vm.whole(whole_straight, _x(), calls=24)
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (True, 4, 4, 1, 0), msg=str(report))
        self.assertEqual((report.programs, report.calls), (2, 25 + 26))
        self.assertTrue(report.agrees and report.settled)
        self.assertIn("the engine began a trace in the measured call", report.notes[0])
        self.assertIn("in call 25 of program 1", report.notes[0])
        self.assertIn(
            "this is the measured call of program 2, its call 26", report.notes[0]
        )
        self.assertIn("BypassCold.at == 35", report.notes[1])
        self.assertFalse(
            any("a window is already open" in (t.why or "") for t in ri.traces)
        )
        for calls in (23, 25):
            report = vm.whole(whole_straight, _x(), calls=calls)
            self.assertEqual(report.programs, 1)
        self.assertTrue(vm.whole(cut_print, _x(), calls=24).agrees)

    def test_a_look_costs_a_function_from_torch_vm_no_region(self):
        # A function from torch.vm called 24 times, and a look
        # whose measured call is the next one. It keeps its regions: its
        # region runs call by call are those of a twin never looked at.
        def after(fn, look):
            count, passes = _counting()
            compiled = vm(fn, passes=passes)
            for _ in range(24):
                compiled(_x())
            if look:
                report = vm.whole(compiled, _x(), calls=0)
                self.assertIn("before-schedule", report.kinds(), msg=str(report))
                self.assertEqual((report.in_regions, report.calls), (0, 1))
                self.assertIn("was handed in as a function", report.notes[0])
                self.assertIn("in front of the schedule", report.notes[1])
                self.assertEqual(compiled.__vm_program__.calls, 24)
            runs = []
            for _ in range(40):
                before = count[0]
                compiled(_x())
                runs.append(count[0] - before)
            rows = [
                r for r in vm.regions(compiled) if "a window is already open" in str(r)
            ]
            self.assertEqual(rows, [])
            return runs

        for fn, regions in ((whole_straight, 1), (cut_print, 2), (whole_module, 1)):
            runs = after(fn, True)
            self.assertEqual(runs, [0] + [regions] * 39)
            self.assertEqual(runs, after(fn, False))

    def test_a_shape_that_comes_first_in_the_measured_call(self):
        # At the default `calls`: the function's state hands its
        # region another shape for the first time on its 42nd call, the
        # measured one. The engine traces there; the checker measures
        # another program, and says so.
        box, seen = [_x()], []

        def grows(x):
            seen.append(1)
            if len(seen) == 42:
                box.append(x)
            h = torch.stack(box)
            return torch.relu(h * 2.0 + 1.0).mean(0).sum()

        report = vm.whole(grows, _x())
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (True, 6, 6, 1, 0), msg=str(report))
        self.assertEqual((report.programs, report.calls), (2, 41 + 42))
        self.assertEqual(len(seen), 42 + 43)
        self.assertIn("in call 41 of program 1", report.notes[0])
        self.assertTrue(report.agrees)

    def test_a_function_the_engine_traces_in_every_call(self):
        # Where every program of the checker's is traced in its measured
        # call (calls 25 to 40 of this function each trace another
        # variant), the error says what happened, and the next look is
        # as if there had been none.
        with self.assertRaises(RuntimeError) as caught:
            vm.whole(cut_grid, _x(), calls=25)
        text = str(caught.exception)
        self.assertNotIsInstance(caught.exception, vm.NotWhole)
        self.assertIn(
            "the engine began a trace in the measured call of each of 3 programs the checker made of cut_grid",
            text,
        )
        self.assertIn("in call 26 of program 1", text)
        self.assertIn("in call 34 of program 3", text)
        self.assertIn(
            "`calls=25` puts the measured call where the schedule still traces", text
        )
        self.assertNotIn("the checker is called from outside", text)
        report = vm.whole(cut_grid, _x())
        self.assertEqual(TestVmWholeFigures.figures(self, report), (False, 9, 0, 0, 1))
        self.assertEqual(set(report.kinds()), {"store", "region-missed"})
        self.assertTrue(report.agrees)

    def test_in_front_of_the_schedule(self):
        report = vm.whole(whole_straight, _x(), calls=0)
        self.assertEqual(TestVmWholeFigures.figures(self, report), (False, 4, 0, 0, 1))
        self.assertEqual(report.kinds(), {"before-schedule": 1})
        self.assertIn("the measured call is call 1 of its program", report.notes[0])
        self.assertIn("Regions.at == 24", report.entries[0].judgment)
        self.assertIn("`calls=40`", report.entries[0].rewrite)
        self.assertEqual((report.calls, report.programs), (1, 1))

    def test_operators_on_a_thread_the_call_starts(self):
        # The operator log is the calling thread's. A call
        # that ran Python on another thread is never whole, and the
        # listing says of what its figures are.
        report = vm.whole(cut_thread, _x())
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (False, 6, 6, 1, 0), msg=str(report))
        self.assertEqual(report.entries, [])
        self.assertEqual(len(report.unseen), 1)
        self.assertIn("Python code ran on 1 other thread", report.unseen[0])
        self.assertIn("1 of them started in that time", report.unseen[0])
        where = f"cut_thread.<locals>.work at test_vm_whole.py:{_line('thread_work')}"
        self.assertIn(where, report.unseen[0])
        head = str(report).splitlines()[0]
        self.assertTrue(
            head.startswith(
                "torch.vm.whole: cut_thread: NOT SEEN WHOLE: Python code ran on"
            ),
            msg=head,
        )
        self.assertTrue(
            head.endswith(
                "On the calling thread alone: 6 of 6 operators in regions (100.0%), 1 region, "
                "0 entries to the interpreter"
            ),
            msg=head,
        )
        self.assertNotIn("comes whole", str(report))
        self.assertEqual(report.data()["unseen"], report.unseen)
        with self.assertRaises(vm.NotWhole) as caught:
            vm.whole(cut_thread, _x(), strict=True)
        self.assertEqual(len(caught.exception.report.unseen), 1)

    def test_work_handed_to_a_pool(self):
        # The pool's threads were there before: they ran the program's
        # own code, so the call's work went there.
        report = vm.whole(cut_pool, _x())
        self.assertFalse(report.whole)
        self.assertEqual(
            (report.operators, report.in_regions, report.regions), (7, 6, 1)
        )
        self.assertEqual(len(report.unseen), 1)
        where = f"_piece at test_vm_whole.py:{_line('pool_work')}"
        self.assertIn(where, report.unseen[0])
        self.assertIn("NOT SEEN WHOLE", str(report).splitlines()[0])
        # A thread that was there before and ran library code alone is a
        # note: the call can still be whole.
        report = vm.whole(whole_beside_a_thread, _x())
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (True, 6, 6, 1, 0), msg=str(report))
        self.assertEqual(report.unseen, [])
        self.assertEqual(len(report.notes), 1)
        self.assertIn("library code ran on 1 other thread", report.notes[0])
        self.assertIn("0 of them started in that time", report.notes[0])

    def test_under_a_tracer_or_a_mode_nothing_is_measured(self):
        from torch.overrides import TorchFunctionMode
        from torch.utils._python_dispatch import TorchDispatchMode

        # Under a trace function, a profile function, a tool
        # of sys.monitoring or a mode no call has a region, whatever the
        # program is. The checker makes no call and prints no figure.
        calls, x = [], _x()

        class Through(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        def counted(x, calls=calls):
            calls.append(1)
            return torch.relu(x * 2.0 + 1.0).sum()

        def look(reason):
            report = vm.whole(counted, x)
            self.assertFalse(report.measured)
            self.assertFalse(report.whole)
            self.assertEqual((report.calls, report.programs, len(calls)), (0, 0, 0))
            self.assertIn(reason, report.unseen[0])
            text = str(report)
            self.assertTrue(
                text.startswith("torch.vm.whole: TestVmWholeCall."), msg=text
            )
            self.assertIn("counted: NOT MEASURED: ", text)
            self.assertNotIn("operators in regions", text)
            self.assertEqual(len(text.splitlines()), 1)
            self.assertFalse(report.data()["measured"])
            with self.assertRaises(vm.NotWhole) as caught:
                vm.whole(counted, x, strict=True)
            self.assertFalse(caught.exception.report.measured)

        trace, profile = sys.gettrace(), sys.getprofile()
        try:
            sys.settrace(lambda frame, event, arg: None)
            look("a trace function is set on this thread")
        finally:
            sys.settrace(trace)
        try:
            sys.setprofile(lambda frame, event, arg: None)
            look("a profile function is set on this thread")
        finally:
            sys.setprofile(profile)
        monitoring = sys.monitoring
        tool = next(k for k in (3, 2, 1) if monitoring.get_tool(k) is None)
        monitoring.use_tool_id(tool, "a test's tool")
        try:
            monitoring.set_events(tool, monitoring.events.PY_START)
            look('the tool "a test\'s tool" of sys.monitoring has events set')
        finally:
            monitoring.set_events(tool, 0)
            monitoring.free_tool_id(tool)
        with Through():
            look("a torch function mode is on")
        with TorchDispatchMode():
            look("a dispatch mode is on")
        with torch.autograd.profiler.profile():
            look("a profiler or another callback on operators is on")
        report = vm.whole(counted, x)
        self.assertTrue(report.whole and report.measured, msg=str(report))
        self.assertEqual(len(calls), 42)
        # (With more than one program the function runs once as written
        # for each: `report.calls` + `report.programs` times in all.)
        del calls[:]
        report = vm.whole(counted, x, calls=24)
        self.assertEqual((report.programs, report.calls), (2, 25 + 26))
        self.assertEqual(len(calls), 51 + 2)

    def test_a_full_table_of_rows_is_said(self):
        # The engine keeps 4096 rows of instructions that end a region,
        # for the process (exec/rows.rs): a listing made behind that may
        # lack a row, and says so.
        rust, real = torch._rust, torch._rust._cfg_impure
        report = vm.whole(cut_print, _x())
        self.assertFalse(any("table" in note for note in report.notes))
        full = [
            ("nobody@0", 1, "%1 Call { argc: 0, kw_names: None } called nothing")
        ] * 4096
        with unittest.mock.patch.object(rust, "_cfg_impure", lambda: real() + full):
            report = vm.whole(cut_print, _x())
        self.assertEqual(TestVmWholeFigures.figures(self, report), (False, 8, 8, 2, 1))
        note = "the engine's table of the instructions that end a region is full (4096 rows"
        self.assertIn(note, " ".join(report.notes))
        self.assertIn("Look in a new process", str(report))

    def test_rows_in_front_of_the_first_operator_are_no_error(self):
        report = vm.whole(whole_print_first, _x())
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (True, 4, 4, 1, 0), msg=str(report))
        self.assertEqual(report.entries, [])
        self.assertEqual(
            [(e.kind, e.line) for e in report.leftover],
            [("c-call", _line("whole_print_first"))],
        )
        lines = str(report).splitlines()
        self.assertTrue(
            lines[1].startswith("  no error: 1 row of the engine's"), msg=lines[1]
        )
        self.assertIn('print(end="")  # @whole_print_first', lines[2])
        self.assertEqual(report.data()["leftover"][0]["kind"], "c-call")

    def test_a_row_the_engine_had_before_the_look(self):
        # The engine's rows of calls are by qualname and line, with no file
        # and no code: a function made again under the same name and lines
        # (a notebook cell run twice) meets the rows of the one before, as
        # long as that one is there. The listing says which rows the engine
        # had before the look began: whose they are cannot be told.
        head = "def step(x):\n    y = torch.relu(x * 2.0 + 1.0) * 3.0\n"
        tail = "    return (y - 1.0).relu().sum() * 2.0\n"
        printed = _cell(head + '    print(end="")\n' + tail)
        first = vm.whole(printed, _x())
        self.assertEqual(_places(first), [("c-call", 3, 0)], msg=str(first))
        self.assertFalse(first.entries[0].earlier)
        self.assertIn("  [the engine's row: not measured in this call]", str(first))
        self.assertNotIn("before this look", str(first))
        rewritten = _cell(head + "    y = y * 1.0\n" + tail)
        report = vm.whole(rewritten, _x())
        figures = TestVmWholeFigures.figures(self, report)
        self.assertEqual(figures, (True, 9, 9, 1, 0), msg=str(report))
        stale = [(e.kind, e.line, e.source, e.earlier) for e in report.leftover]
        self.assertEqual(stale, [("c-call", 3, "y = y * 1.0", True)])
        self.assertIn(
            "[the engine's row, which it had before this look for a function of this name: it may be of an "
            "earlier program or of another function; not measured in this call]",
            str(report),
        )
        self.assertTrue(report.data()["leftover"][0]["earlier"])
        # (A second look at the first function: the row is its own, and the
        # engine had it before this look too.)
        again = vm.whole(printed, _x())
        self.assertEqual(_places(again), [("c-call", 3, 0)], msg=str(again))
        self.assertTrue(again.entries[0].earlier)

    def test_what_the_function_raises_is_the_callers(self):
        def raises(x):
            raise ValueError("mine")

        with self.assertRaisesRegex(ValueError, "mine"):
            vm.whole(raises, _x())


# The engine's words (read off torch.vm.regions) and the catalogue's kind.
JUDGMENTS = {
    "c_call": ("c-call", "not movable", "%22 Call { argc: 2, kw_names: Some(5) } called <built-in function print>"),
    "store_block": ("store", "refused", "it stores into something that outlives it (line 30: %14 StoreAttr(3)), so it runs as it is"),
    "store_call": ("store", "not movable", "%15 Bytecode { opcode: 60, arg: 0 } writes"),
    "item": ("item", "refused", "the operator log of its run is no graph at operator 4: reads-value (aten::item)"),
    "branch": ("branch", "not movable", "%19 ToBool ran aten::is_nonzero, which reads a tensor's value"),
    "too_small": ("too-small", "too small", "2 ops, fewer than 4"),
    "forward_hook": ("forward-hook", "not movable", "%67 Call { argc: 0, kw_names: None } -> Module._call_impl.<locals>.inner: %162 StoreDeref { slot: 15 } writes"),
    "grad_mode": ("grad-mode", "refused", "it calls torch._C._set_grad_enabled at line 188 of set_grad_enabled.__init__ with another mode than the thread has: a region holds such a call only where it sets the grad mode to what the thread has, and the call is no part of a region of this code from now on"),
    "handler": ("handler", "refused", "the plan of its code could not take the region: NotImplementedError: it raises into a handler taking values it made"),
    "foreign_iterator": ("foreign-iterator", "not movable", "%7 IterNext has for an operand a tuple_iterator (an iterator this code did not make: taking its items advances it)"),
    "operand_not_read_only": ("operand-not-read-only", "not movable", "%9 Binary(0) has for an operand a collections.deque (not shown to be only read)"),
    "changes_argument": ("changes-argument", "refused", "it changes a dict it was given"),
    "generator": ("generator", "not movable", "%16 Yield isn't pure"),
    "object_out": ("object-out", "refused", "an output is a generator"),
    "data_size": ("data-size", "not movable", "%15 Call { argc: 1, kw_names: None }: torch.nonzero stops a trace: the count or the sizes of its results follow the data of its operands"),
}  # fmt: skip


class TestVmWholeBookkeeping(TestCase):
    """What needs no engine: the count of the interpreter's entries, the
    catalogue, and the entries of a call given by hand."""

    hw_classification = HardwareClassification.GENERIC

    def entries(self, events):
        from torch.vm import _whole

        return _whole._entries_to_interpreter(events)

    def test_entries_to_the_interpreter(self):
        op, run = (lambda name, k=None: ("op", name, k)), ("run", "f:bb1 lines 1-2")
        self.assertEqual(self.entries([]), 0)
        self.assertEqual(self.entries([run, op("a", 0), op("b", 0)]), 0)
        self.assertEqual(self.entries([op("a"), op("b")]), 1)
        self.assertEqual(self.entries([op("a"), run, op("b", 0)]), 1)
        self.assertEqual(self.entries([run, op("a", 0), op("b")]), 1)
        self.assertEqual(self.entries([op("a"), run, op("b", 0), op("c")]), 2)
        # Two runs with nothing logged between them: something ended the first.
        self.assertEqual(self.entries([run, op("a", 0), run, op("b", 1)]), 1)
        self.assertEqual(self.entries([run, op("a", 0), op("b"), run, op("c", 1)]), 1)
        self.assertEqual(
            self.entries([op("a"), run, op("b", 0), run, op("c", 1), op("d")]), 3
        )
        self.assertEqual(self.entries([run, run, run]), 2)

    def test_the_catalogue(self):
        from torch.vm import _whole_rewrites as catalogue, hints

        known = {h.key for h in hints.HINTS} | {key for key, _ in catalogue.MORE}
        own = {
            "region-not-entered",
            "region-missed",
            "variants-used-up",
            "module-object",
            "region-lost",
            "outside-its-region",
            "between-regions",
            "python-branch",
            "python-try",
            "before-schedule",
            "no-regions-pass",
            "unreported",
            "unplaced",
        }
        self.assertEqual(set(catalogue.OWN), own)
        self.assertEqual(set(catalogue.REWRITES) - known, own)
        self.assertFalse(own & known)
        # Where the checker cannot say what to write, it says so.
        nothing = (
            "region-lost",
            "region-not-entered",
            "before-schedule",
            "no-regions-pass",
            "unplaced",
        )
        for key in nothing:
            self.assertTrue(catalogue.rewrite(key).startswith(catalogue.NONE), msg=key)
        # (The words that sent an author behind the last operator.)
        self.assertNotIn(
            "behind the last operator or in the caller", catalogue.rewrite("item")
        )
        self.assertEqual(catalogue.rewrite("no-such-kind"), "no rewrite catalogued")
        for text in catalogue.REWRITES.values():
            self.assertTrue(text.isascii() and "\n" not in text)
        row = {"state": "refused", "why": "a reason nobody has listed"}
        self.assertEqual(catalogue.kind(row), "uncatalogued")
        self.assertEqual(catalogue.rewrite("uncatalogued"), "no rewrite catalogued")

    @parametrize("name", sorted(JUDGMENTS))
    def test_the_kind_of_a_judgment(self, name):
        from torch.vm import _whole_rewrites as catalogue

        kind, state, why = JUDGMENTS[name]
        self.assertEqual(catalogue.kind({"state": state, "why": why}), kind)
        self.assertNotEqual(catalogue.rewrite(kind), "no rewrite catalogued")

    def report(self, written, events, runs, rows, ran=None, fn=small, **more):
        """The report of a call given by hand: the call as written, the
        measured call in order, the engine's rows."""
        from torch.vm import _whole

        measured = {
            "events": events,
            "runs": runs,
            "engine_runs": len(runs),
            "engine_clock_runs": len(runs),
            "engine_ops": sum(1 for e in events if e[0] == "op" and e[2] is not None),
            "turned_away": {},
            "misses": {},
            "ran": ran or {},
            "traced": [],
            **more,
        }
        report = _whole.Whole("by hand")
        _whole._report(report, fn, written, measured, rows)
        return report

    def test_a_region_that_was_not_asked(self):
        # A line whose place is a region that did not run in the measured
        # call and counted no miss, by what its row has. This is what the
        # checker says of a region that is lost behind call 35, whatever
        # the engine does about the module entry.
        code, line = small.__code__, _line("small")
        written = (["aten::mul", "aten::add"], [[(code, line)], [(code, line)]])
        events = [("op", "aten::mul", None), ("op", "aten::add", None)]
        row = {
            "where": f"small:bb1 lines {line}-{line}",
            "function": "small",
            "kind": "block",
            "lines": (line, line),
            "state": "region",
        }
        asked = "it was not asked in this call: no run, no miss, no entry turned away"
        cases = (
            # (the row's variants and runs, what the call knows) -> kind
            (
                (1, 10),
                {"variants": 16, "module": True},
                "module-object",
                "it ran 10 times in",
            ),
            (
                (1, 10),
                {"variants": 16, "module": False},
                "region-lost",
                "it ran 10 times in",
            ),
            (
                (1, 1),
                {"variants": 16},
                "region-lost",
                "it ran 1 time in the calls in front",
            ),
            ((16, 0), {"variants": 16}, "variants-used-up", "Regions.variants == 16"),
            (
                (16, 3),
                {"variants": 16, "module": True},
                "variants-used-up",
                "none of them is",
            ),
            (
                (2, 0),
                {"variants": 16},
                "region-not-entered",
                "none of its regions has run",
            ),
            (
                (2, 0),
                {},
                "region-not-entered",
                "none of its regions has run in any call",
            ),
        )
        for (variants, runs), known, kind, words in cases:
            given = {**row, "variants": variants, "runs": runs}
            report = self.report(written, events, [], [given], **known)
            self.assertEqual(_places(report), [(kind, line, 2)], msg=str(known))
            judgment = report.entries[0].judgment
            self.assertTrue(
                judgment.startswith(
                    f"region: {variants} variant(s), {runs} runs, misses {{}}; {asked}"
                ),
                msg=judgment,
            )
            self.assertIn(words, judgment)
            self.assertFalse(report.whole)
        # A miss, or a run, is another kind (and not this one).
        report = self.report(
            written,
            events,
            [],
            [{**row, "variants": 1, "runs": 10}],
            ran={row["where"]: 1},
        )
        self.assertEqual(_places(report), [("outside-its-region", line, 2)])

    def test_a_line_in_front_of_the_schedule(self):
        code, line = small.__code__, _line("small")
        written = (["aten::mul"], [[(code, line)]])
        early = "the measured call is call 1 of its program, in front of the schedule"
        report = self.report(written, [("op", "aten::mul", None)], [], [], early=early)
        self.assertEqual(_places(report), [("before-schedule", line, 1)])
        self.assertIn(early, report.entries[0].judgment)

    def test_threads_of_the_call_as_written(self):
        # (code, line, started in the call, the first line of the
        # program's own code) by thread, as `_as_written` returns them.
        code, line = small.__code__, _line("small")
        library = threading.Thread.run.__code__
        names, sites = ["aten::mul"] * 4, [[(code, line)]] * 4
        where = "small:bb1 lines 1-1"
        events = [("run", where)] + [("op", "aten::mul", 0)] * 4

        def report(others):
            return self.report((names, sites, None, others), events, [where], [])

        whole = report({})
        self.assertTrue(whole.whole)
        self.assertEqual((whole.unseen, whole.notes), ([], []))
        started = report({1: [library, 9, True, None]})
        self.assertFalse(started.whole)
        self.assertEqual(
            (started.operators, started.in_regions, started.regions), (4, 4, 1)
        )
        self.assertIn("Python code ran on 1 other thread", started.unseen[0])
        self.assertIn(
            "(1 of them started in that time; seen there: Thread.run at threading.py:9)",
            started.unseen[0],
        )
        self.assertIn("NOT SEEN WHOLE", str(started))
        own = report(
            {1: [library, 9, False, (code, line)], 2: [library, 9, True, None]}
        )
        self.assertFalse(own.whole)
        self.assertIn("Python code ran on 2 other threads", own.unseen[0])
        self.assertIn(
            f"(1 of them started in that time; seen there: small at test_vm_whole.py:{line})",
            own.unseen[0],
        )
        self.assertEqual(own.notes, [])
        beside = report({1: [library, 9, False, None]})
        self.assertTrue(beside.whole)
        self.assertEqual(beside.unseen, [])
        self.assertIn("library code ran on 1 other thread", beside.notes[0])
        both = report({1: [library, 9, False, None], 2: [library, 9, True, None]})
        self.assertFalse(both.whole)
        self.assertEqual((len(both.unseen), len(both.notes)), (1, 1))

    def test_a_report_that_was_not_measured(self):
        from torch.vm import _whole

        report = _whole.Whole("by hand")
        report.measured = False
        report.unseen.append("a trace function is set on this thread")
        self.assertEqual(
            str(report),
            "torch.vm.whole: by hand: NOT MEASURED: a trace function is set on this thread\n",
        )
        self.assertFalse(report.whole)
        self.assertEqual(report.data()["calls"], 0)

    def test_the_statements_of_a_function(self):
        from torch.vm import _whole

        source = _whole._Source()
        found = source.statements(cut_flag.__code__)
        head = _line("cut_flag")
        self.assertEqual(
            [
                (s.kind, s.word, s.line, s.last, s.arms, s.behind, s.ahead)
                for s in found
            ],
            [
                (
                    "python-branch",
                    "`if`",
                    head,
                    head + 1,
                    (head + 1,),
                    head + 2,
                    head - 1,
                )
            ],
        )
        branch = found[0]
        # A block of the engine's by its lines and the lines of the
        # operators the call ran in it: next to the statement, or not.
        self.assertEqual(branch.zone(head - 2, head - 1, [head - 1]), "front")
        self.assertEqual(branch.zone(head - 2, head, [head - 1]), "front")
        self.assertIsNone(branch.zone(head - 2, head - 2, [head - 2]))
        self.assertEqual(branch.zone(head + 1, head + 1, [head + 1]), "inside")
        self.assertEqual(branch.zone(head + 2, head + 2, [head + 2]), "behind")
        self.assertIsNone(branch.zone(head + 3, head + 3, [head + 3]))
        # A `try` has an arm for its body and one for each handler; a
        # loop is read for the way round it, and is no kind of entry.
        found = source.statements(cut_try_plain.__code__)
        head = _line("cut_try_plain")
        self.assertEqual(
            [(s.kind, s.line, s.last, s.arms, s.behind, s.ahead) for s in found],
            [("python-try", head, head + 3, (head + 1, head + 3), head + 4, None)],
        )
        code = cut_loop_print.__code__
        loop = source.loop(code, _line("cut_loop_print") - 1, _line("cut_loop_print"))
        self.assertEqual((loop.kind, loop.word), ("loop", "`for` loop"))
        self.assertEqual(loop.line, _line("cut_loop_print") - 2)
        self.assertIsNone(source.loop(code, loop.line - 1, loop.line + 1))
        self.assertIsNone(source.between(code, loop.line, loop.last))
        # A statement of a function defined inside is none of the outer's,
        # and code whose source is not found has none.
        self.assertEqual(source.statements(_closures.__code__), [])
        self.assertEqual(
            [s.kind for s in source.statements(CELL_LOOP.__code__)], ["loop"]
        )
        made = compile("def f(x):\n    if x:\n        return 1\n", "<nowhere>", "exec")
        self.assertEqual(source.statements(made.co_consts[0]), [])

    def test_a_statement_between_the_blocks_by_hand(self):
        # The entry at an `if` that ends the blocks beside it, and none
        # where a row of the engine's says what ends a region there.
        code = cut_flag.__code__
        front, head, behind = (
            _line(m) for m in ("cut_flag_front", "cut_flag", "cut_flag_behind")
        )
        names = ["aten::mul", "aten::add", "aten::mul", "aten::sum"]
        sites = [[(code, front)]] * 2 + [[(code, behind)]] * 2
        events = [("op", name, None) for name in names]

        def block(a, b, ops):
            return {
                "where": f"cut_flag:bb{a} lines {a}-{b}",
                "function": "cut_flag",
                "kind": "block",
                "lines": (a, b),
                "state": "too small",
                "why": f"{ops} ops, fewer than 4",
            }

        rows = [block(front - 1, front, 2), block(behind, behind, 2)]
        lines = {(code, front), (code, head), (code, behind)}
        report = self.report((names, sites, lines, {}), events, [], rows, fn=cut_flag)
        self.assertEqual(
            [(e.kind, e.line, e.operators, e.bounds) for e in report.entries],
            [
                ("too-small", front, 2, 0),
                ("too-small", behind, 2, 0),
                ("python-branch", head, 0, 4),
            ],
        )
        # Fewer operators than a region needs on both sides together.
        report = self.report(
            (names, sites, lines, {}), events, [], rows, fn=cut_flag, min_ops=5
        )
        self.assertEqual(set(report.kinds()), {"too-small"})
        # A call the engine left where it is, at the line of the `if`.
        call = {
            "where": f"cut_flag line {head}",
            "function": "cut_flag",
            "kind": "call",
            "lines": (head, head),
            "state": "not movable",
            "why": JUDGMENTS["c_call"][2],
        }
        report = self.report(
            (names, sites, lines, {}), events, [], [*rows, call], fn=cut_flag
        )
        self.assertEqual(report.kinds(), {"too-small": 2, "c-call": 1})

    def test_the_line_of_a_handler(self):
        from torch.vm import _whole

        code, line = cut_try.__code__, _line("cut_try")
        row = {
            "function": "cut_try",
            "kind": "block",
            "lines": (line - 1, line + 1),
            "state": "refused",
            "why": JUDGMENTS["handler"][2],
        }
        # The `try:` of the protected lines the block meets ...
        self.assertEqual(_whole._handler(row, code), (code, line))
        # ... for a block refused for a handler, and for no other,
        self.assertIsNone(_whole._handler({**row, "why": "an output is a deque"}, code))
        self.assertIsNone(_whole._handler({**row, "kind": "call"}, code))
        # and none where no handler protects a line of the block.
        self.assertIsNone(_whole._handler({**row, "lines": (line - 1, line - 1)}, code))
        code = whole_straight.__code__
        lines = (code.co_firstlineno, code.co_firstlineno + 1)
        self.assertIsNone(_whole._handler({**row, "lines": lines}, code))

    def test_a_line_no_row_covers_is_unreported(self):
        code, line = small.__code__, _line("small")
        written = (["aten::mul", "aten::add"], [[(code, line)], [(code, line)]])
        events = [("op", "aten::mul", None), ("op", "aten::add", None)]
        report = self.report(written, events, [], [])
        self.assertEqual(_places(report), [("unreported", line, 2)])
        self.assertEqual(report.entries[0].where, None)
        self.assertIn("no row of torch.vm.regions covers this line", str(report))
        self.assertIn("no rewrite catalogued", report.entries[0].rewrite)
        self.assertEqual(
            (report.operators, report.in_regions, report.regions), (2, 0, 0)
        )

    def test_an_operator_the_call_as_written_did_not_make_has_no_line(self):
        code, line = small.__code__, _line("small")
        written = (["aten::mul"], [[(code, line)]])
        events = [("op", "aten::mul", None), ("op", "aten::exp", None)]
        report = self.report(written, events, [], [])
        self.assertEqual(_places(report), [("unreported", line, 1), ("unplaced", 0, 1)])
        self.assertEqual(report.entries[1].names, ["aten::exp"])
        self.assertIn(
            "1 of the 2 operators that ran as written have no line", report.notes[0]
        )

    def test_a_judgment_without_a_catalogue_entry_says_so(self):
        code, line = small.__code__, _line("small")
        written = (["aten::mul"], [[(code, line)]])
        rows = [
            {
                "where": f"small:bb1 lines {line}-{line}",
                "function": "small",
                "kind": "block",
                "lines": (line, line),
                "state": "refused",
                "why": "a reason nobody has listed",
            }
        ]
        report = self.report(written, [("op", "aten::mul", None)], [], rows)
        self.assertEqual(_places(report), [("uncatalogued", line, 1)])
        self.assertEqual(report.entries[0].rewrite, "no rewrite catalogued")
        self.assertEqual(
            report.entries[0].judgment, "refused: a reason nobody has listed"
        )
        self.assertIn("-> no rewrite catalogued", str(report))

    def test_counters_that_say_another_thing_are_shown(self):
        code, line = small.__code__, _line("small")
        written = (["aten::mul"], [[(code, line)]])
        events = [("run", "small:bb1 lines 1-1"), ("op", "aten::mul", 0)]
        from torch.vm import _whole

        measured = {
            "events": events,
            "runs": ["small:bb1 lines 1-1"],
            "engine_runs": 2,
            "engine_clock_runs": 2,
            "engine_ops": 1,
            "turned_away": {},
            "misses": {},
            "ran": {},
            "traced": [],
        }
        report = _whole.Whole("by hand")
        _whole._report(report, small, written, measured, [])
        self.assertTrue(report.whole)
        self.assertFalse(report.agrees)
        self.assertIn("THE ENGINE'S COUNTERS SAY ANOTHER THING", str(report))
        self.assertIn("1 region runs were marked; Trace.runs moved by 2", str(report))


instantiate_parametrized_tests(TestVmWholeFigures)
instantiate_parametrized_tests(TestVmWholeRewrites)
instantiate_parametrized_tests(TestVmWholeBookkeeping)


if __name__ == "__main__":
    run_tests()
