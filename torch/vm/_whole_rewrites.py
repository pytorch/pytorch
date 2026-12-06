"""The catalogue of torch.vm.whole: kind of judgment -> what an author
writes instead.

A KIND is the name of a judgment of the engine's: the key of the entry of
``torch.vm.hints.HINTS`` that matches the row (the package's own table of
what a row means), or, for a judgment no hint matches, the key of an entry
of ``MORE`` below; a row neither matches is ``"uncatalogued"``. The kinds
of ``OWN`` are the checker's, for what it measured or read off the source
and no row says (torch/vm/_whole.py).

``REWRITES`` maps a kind to the rewrite: what the AUTHOR of the line
changes so that the entry goes away. (A hint's own "what to do" is often a
parameter of the pass list or "nothing": its question is how to make the
engine faster on the code as it is. Here the code changes.) A kind without
an entry says ``NONE``.

The first catalogue is from a survey of 215 small programs that change
something between two calls:
every kind that survey met has a rewrite, and test/test_vm_whole.py
applies those marked TESTED to a program and sees the entry go away. The
others are ARGUED from the engine's documentation, not tried. A rewrite
says where the value or the call goes INSTEAD; "behind the last operator"
is said only where a test moved it there and the call came whole.
"""

import re
from typing import Any


NONE = "no rewrite catalogued"

# Judgments no entry of torch.vm.hints.HINTS matches: (kind, a pattern
# searched in "STATE: WHY").
MORE: tuple[tuple[str, str], ...] = (
    ("handler", r"it raises into a handler taking values it made"),
    ("foreign-iterator", r"an iterator this code did not make"),
    ("operand-not-read-only", r"not shown to be only read"),
    ("changes-argument", r"it changes a \w+ it was given"),
    ("generator", r"Yield isn't pure"),
    ("tensor-attribute", r"a tensor asked for its \.\w+, which no region checks"),
    ("unknown-code", r"its code is unknown"),
    # (`float(t)`, `int(t)`: the call that reads the value is the row.
    # A branch on a tensor has a hint of its own: `branch`.)
    ("value-read", r"ran aten::\w+, which reads a tensor's value"),
)

# The checker's own kinds.
OWN: tuple[str, ...] = (
    "region-missed",
    "region-not-entered",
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
)

REWRITES: dict[str, str] = {
    # TESTED (test_vm_whole.py applies it).
    "too-small": "nothing at this line: fewer operators than a region needs (4; 2 beside a call) stand alone "
    "here because something next to them ends a region or a block: an entry of this listing at a "
    "line next to them (a call, a store, an `if`, a `try`, two regions that meet); rewrite that entry and these "
    "join its region. Where no entry stands next to them the line that ends the block is NOT "
    "KNOWN: the engine has no row for it and the checker read no statement off the source there. "
    "It may be an expression at which the interpreter decides, on this line or the one in front (a "
    "conditional expression, `and` / `or`, an `assert`, a `with`): the judgment names the line where the "
    "source has one; compute the value in front of the first operator. "
    "A function whose whole tensor work is this small has no region at the defaults",
    # TESTED.
    "forward-hook": "register no hook on a module of the step: do the hook's work in the function, on the "
    "module's result (`y = hook_work(lin(x))`), and keep hooks for code that runs as written",
    # TESTED. (A store behind the last operator in the same straight-line
    # code does NOT do: the block that stores runs as written, whole.)
    "store": "return the value and let the caller keep it (`out, box.last = step(x)`): a function that "
    "stores into an object that outlives the call runs the block of that store as written, "
    "with every operator in it",
    # TESTED.
    "c-call": "move the call out of the tensor work: in front of the first operator or behind the last "
    "(return the value and print, log or count it in the caller)",
    # TESTED (in the caller). Behind the last operator it does NOT do:
    # the block of an `.item()` there runs as written, every operator.
    "item": "keep the value a tensor: use the tensor itself as the operand (`y * t`, `torch.where`), return "
    "it, and read `.item()` in the caller, on what the function returns. Inside the function the "
    "read keeps its whole block out of a region wherever it stands, also behind the last operator",
    # TESTED (in the caller).
    "value-read": "return the tensor and read the number in the caller (`float(t)`, `int(t)` on what the "
    "function returns); where the operators need the value, use the tensor itself as the operand. "
    "Inside the function the read is an operator that runs as written wherever it stands, and a "
    "region ends in front of it",
    # TESTED.
    "branch": "compute both sides and select with `torch.where(condition, a, b)`, or end the function "
    "at the branch and let the caller decide",
    # TESTED.
    "outside-its-region": "index the argument with an operator the region holds: `x.select(0, i)` or a slice "
    "(`x[i : i + 1]`) in the place of `x[i]` on a tensor the function is given",
    # The checker's own: a region that was not asked in the measured
    # call, by what the checker measured of its place.
    # TESTED.
    "module-object": "hand torch.vm a function, not a module object: `def step(x): return model(x)` (or "
    "`model.forward`), so that the frames of `Module.__call__` are called from code that has "
    "a region and are not left to CPython",
    # ARGUED (no program met it that is no module object).
    "region-lost": NONE
    + ": the region ran in earlier calls with the same arguments and is not reached any more, and no row "
    "says why; report it with the program (the one cause known is a module object handed to torch.vm)",
    # TESTED (a history the function trims to a fixed length). A slice
    # of a list that still grows (`torch.stack(hist[-2:])`) does NOT do
    # (measured: the same entry).
    "variants-used-up": "give the place inputs that come again: it was traced for as many different inputs as "
    "it holds regions (another size or length on every call: a history that grows), and none "
    "came back. Keep what it reads one size: trim the history to a fixed length in front of the "
    "first operator (`del hist[:-k]`; a slice of a list that still grows does not do), pad to "
    "one size, or hand the growing part in as one tensor the caller makes",
    # ARGUED.
    "region-not-entered": NONE
    + ": the place has regions, none was for this call and none ever ran: each was traced for another "
    "input than the calls that followed brought (see `variants-used-up`); look with the "
    "arguments the function runs on",
    # TESTED.
    "grad-mode": "enter the mode outside the function (`with torch.no_grad():` around its call), or take the "
    "block out of the mode and `.detach()` its result where only the value is wanted",
    # ARGUED.
    "with": "call the same code from a plain function without the context manager where it changes nothing "
    "for the tensor work, and enter the manager around the call of the whole function",
    # TESTED.
    "handler": "take the `try` out of the tensor work: test what would raise in front of the first operator "
    "(a shape, a key), or put the `try` around the call of the whole function",
    # TESTED (a deque read between the operators).
    "object-out": "keep an object that is no tensor, number, tuple, list or dict out of the tensor work: read "
    "what the operators need from it into locals in front of the first operator, and build a list "
    "in the place of a generator, an iterator, a range or a view of a dict",
    # TESTED.
    "generator": "build the values in a list this function makes (`[x * k for k in ks]`), not in a generator "
    "expression or a generator function",
    # TESTED (a generator expression). A loop over `tuple(module.parameters())`
    # made in front of the first operator stays out of regions (measured:
    # its blocks are too small each); the literal tuple comes whole.
    "foreign-iterator": "name the items in the function: a list comprehension in the place of a generator "
    "expression, a literal tuple in the place of an iterator made elsewhere (`for p in (lin.weight, "
    "lin.bias):`, not `for p in lin.parameters():`)",
    # TESTED.
    "operand-not-read-only": "read what the tensor work needs from the object into locals (or a tuple) in front of "
    "the first operator; keep such an object (a deque, an object of a C class) out of the "
    "operators' operands",
    # TESTED (a generator made anew at every call).
    "changing-key": "hand the tensor work no object that is made anew at every call (a generator, a lambda, a "
    "fresh object): make it once outside the function, or build a list of tensors inside it",
    # ARGUED.
    "changes-argument": "return the new value and let the caller put it into the container, or build a new "
    "container and return it: a container the function is given is not changed in the "
    "middle of the tensor work",
    # TESTED (an append to a list that outlives the call; a list the
    # function makes itself is held by the region).
    "append": "append to a list this function made itself, or move the append to a list that outlives the "
    "call in front of the first operator or behind the last",
    # TESTED.
    "data-size": "keep the shapes fixed: `torch.where(mask, a, b)` and masked reductions (`(y != 0).sum()`) "
    "in the place of `nonzero`, a mask index or `unique`",
    # TESTED.
    "backward": "put the forward and the loss into a function of their own and call `backward()` and the "
    "optimizer from the caller",
    # TESTED.
    "lru-cache": "compute the value where it is used, in front of the first operator (if it depends on "
    "sizes alone), and drop the cache",
    # ARGUED.
    "context-variable": "set the context variable around the call of the whole function, not inside it",
    # ARGUED.
    "tensor-attribute": "read the attribute (`.is_leaf`, `.requires_grad`) in front of the first operator or in "
    "the caller, and hand the tensor work the answer",
    # ARGUED.
    "unknown-code": "call a function written in Python, or move the call in front of the first operator or "
    "behind the last",
    # The checker's own.
    "region-missed": "make the call the one its region was traced for: the judgment names what did not match "
    "(a value stored anew at every call is computed into a local; an argument object is "
    "the same object on every call)",
    # TESTED (the closure variable).
    "between-regions": "the engine has no row for this, and no `if` or `try` of the source stands there. "
    "One measured cause: the first read of a variable of an enclosing function (a closure cell) "
    "behind an operator, also in every turn of a loop: read it into a local in front of the first "
    "operator (`f = lin`) or bind it as a default (`def step(x, lin=lin)`). Another: an expression at "
    "which the interpreter decides between the two (a conditional expression, `and` / `or`, an `assert`, "
    "a `with`: the judgment names the line where the source has one): compute its value in front of the "
    "first operator, or take the statement out of the tensor work",
    # The checker's own, read off the source (torch/vm/_whole.py
    # `_Source`): a statement at which the interpreter decides.
    # TESTED (one function per side).
    "python-branch": "decide outside the tensor work: in the caller, with one function per side (`step_a(x)` / "
    "`step_b(x)`), or in front of the first operator where the sides differ in no operator; "
    "where the condition can be a tensor, compute both sides and select with `torch.where`",
    # TESTED.
    "python-try": "take the `try` out of the tensor work: put it around the call of the whole function, or "
    "test what would raise in front of the first operator",
    "before-schedule": NONE
    + ": the call was measured in front of the program's schedule; look behind it (`calls=40`, the default)",
    "no-regions-pass": NONE
    + ": the pass list the checker was given has no vm.Regions pass; look under the pass list the function "
    "runs on (the default without `passes=`)",
    "unreported": NONE
    + ": no row of torch.vm.regions covers this line; report it with the program",
    "unplaced": NONE
    + ": the line is not known: the measured call made these operators and the call as written did not, in "
    "this order (the function does another thing from call to call, or an operator is another under "
    "the checker's dispatch mode, as `tolist` is)",
}


def kind(row: dict[str, Any]) -> str:
    """The kind of a row of ``torch.vm.regions``."""
    from torch.vm import hints

    found = hints.hint(row)
    if found is not None:
        return found.key
    text = hints.row_text(row)
    for key, pattern in MORE:
        if re.search(pattern, text):
            return key
    return "uncatalogued"


def rewrite(key: str) -> str:
    """What an author writes instead, for a kind; ``NONE`` without an
    entry."""
    return REWRITES.get(key, NONE)
