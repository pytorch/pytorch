"""The floats of a log trace, by where each came from.

While a traced body runs under ``TORCH_RUST_TRACE=log`` the executor keeps a
table (exec/floats.rs) of the exact floats the body was handed as arguments
and of what its own arithmetic made of them, and says which of them the body
used in any other way (``touched``). ``Floats`` is what the tracer makes of
that table behind the body:

  ``shown(log)``     which floats of the operator log's records are an
                     entry's, as {(record, argument position): entry};
  ``settle()``       which entries the graph takes as inputs, and which
                     arguments are therefore checked by TYPE at a region's
                     entry and no longer by value;
  ``at_entry(...)``  the inputs' values for a later call, or None: a miss.

THE RULE. An argument is checked by type only where every use the body made
of it is arithmetic of the table or a parameter of an operator that the log
shows. An entry that is touched keeps the value check of every argument it
was computed from. An operator's float is an entry's only where the
instruction that handed it over made ONE record, of the operator its callee
is the binding of (or that the binary operator is), the float stands in the
same parameter bit for bit, the operator has a kernel of its own and no
scalar decides a size of its result (``_scalars_decide_no_size``).
Everything else: the entry is touched.

AT A REGION'S ENTRY the arithmetic is done again on Python floats with the
functions of ``operator`` and the C functions of ``math`` that the table
hands over (taken once, at the end of the trace, never by a name of the
``math`` module at an entry: a program may bind another function there): the
operations the body's own instructions ran, in their order, so the results
have the bits the body would compute. All of them that an argument read by
type enters are done, also one whose result nothing takes. An entry whose function the table
could not take is touched and has the trace's value on every call the
region takes. An operation that raises, a result that is no float, a NaN
where the trace had a number (or a number where it had a NaN) is a miss: the
call runs as written and raises or computes what it does.
"""

from __future__ import annotations

import operator
import types
from typing import Any

import torch._rust_inductor as _t

from . import build as _build


# BINARY_OP opargs (in place: + 13) -> the function of ``operator``.
_ARITHMETIC = {
    0: operator.add,
    2: operator.floordiv,
    5: operator.mul,
    6: operator.mod,
    8: operator.pow,
    10: operator.sub,
    11: operator.truediv,
}
# A binary operator between a tensor (left) and a float: the operator its
# record must be of. With the float on the left only + and * (the reflected
# method is the same operator with the tensor first).
_BINARY = {
    0: "add",
    5: "mul",
    10: "sub",
    11: "div",
    13: "add_",
    18: "mul_",
    23: "sub_",
    24: "div_",
}
_REFLECTED = {0: "add", 5: "mul"}
_DUNDER = {
    "__add__": "add",
    "__radd__": "add",
    "__mul__": "mul",
    "__rmul__": "mul",
    "__sub__": "sub",
    "__truediv__": "div",
    "__iadd__": "add_",
    "__imul__": "mul_",
    "__isub__": "sub_",
    "__itruediv__": "div_",
}


def _plain(v) -> Any:
    """A record's value as the Python value an fx node would hold (a tensor:
    None)."""
    if v[0] == "list":
        return [_plain(m) for m in v[1]]
    if v[0] in ("tensor", "none", "undefined"):
        return None
    return v[1]


def _operands(row) -> list[tuple[str, Any]]:
    return [x for x in row[3:] if isinstance(x, tuple)]


class Floats:
    def __init__(self, table) -> None:
        self.rows, self.handed = table
        self.touched = {k for k, row in enumerate(self.rows) if row[0]}
        # Per entry: the argument entries it is computed from (an entry's
        # operands stand before it in the table).
        self.leaves: list[frozenset[int]] = []
        for k, row in enumerate(self.rows):
            if row[2] == "arg":
                self.leaves.append(frozenset([k]))
            else:
                self.leaves.append(
                    frozenset().union(
                        *(self.leaves[x[1]] for x in _operands(row) if x[0] == "entry")
                    )
                )
        # (record, argument position) -> entry, then -> input (settle).
        self.found: dict[tuple[int, int], int] = {}
        self.at: dict[tuple[int, int], int] = {}
        # The entries the graph takes, in the order of its placeholders; the
        # arguments (entries) the region's entry reads by type; the entries
        # the inputs are computed from, in the table's order.
        self.inputs: list[int] = []
        self.read: list[int] = []
        self.order: list[int] = []

    def _parameters(self, log, h) -> list[tuple[int, int, int]] | None:
        first, count, oparg, name, offset, floats, keywords, positional = h
        if count != 1:
            return None
        record = log["ops"][first]
        if "call" in record["flags"]:
            return None
        try:
            target = _build._target(record["name"], record["overload"])
        except _build._Stop:
            return None
        schema = target._schema
        space, _, op = schema.name.partition("::")
        if space != "aten" or _t._decomposes(target):
            return None
        names = [a.name for a in schema.arguments]
        if len(names) != len(record["args"]):
            return None
        places = []
        for where, k in floats:
            if oparg is not None:
                want = (_BINARY if where == 1 else _REFLECTED).get(oparg)
                position = 1
            elif where < positional:
                want = name.rpartition(".")[2]
                want = _DUNDER.get(want, want)
                position = where + offset
            else:
                want = name.rpartition(".")[2]
                keyword = keywords[where - positional]
                if keyword not in names:
                    return None
                position = names.index(keyword)
            if want != op or position >= len(names):
                return None
            v = record["args"][position]
            if v[0] not in ("float", "number") or type(v[1]) is not float:
                return None
            if float.hex(v[1]) != float.hex(self.rows[k][1]):
                return None
            places.append((first, position, k))
        args = [_plain(v) for v in record["args"]]
        node = types.SimpleNamespace(target=target, args=args, kwargs={})
        if not _t._scalars_decide_no_size(node, args, {}):
            return None
        return places

    def shown(self, log) -> None:
        """Fills ``found``; touches the entries of an instruction whose
        record does not show them."""
        for h in self.handed:
            places = self._parameters(log, h)
            if places is None:
                self.touched.update(k for _, k in h[5])
                continue
            for first, position, k in places:
                if self.found.setdefault((first, position), k) != k:
                    self.touched.update((k, self.found[(first, position)]))

    def settle(self) -> None:
        """From ``found`` and ``touched``: ``inputs``, ``at``, ``read``,
        ``order``."""
        by_value: set[int] = set()
        for k in self.touched:
            by_value |= self.leaves[k]
        free = sorted({k for k in self.found.values() if self.leaves[k] - by_value})
        self.inputs = free
        self.at = {key: free.index(k) for key, k in self.found.items() if k in free}
        read: set[int] = set()
        for k in free:
            read |= self.leaves[k] - by_value
        # In the order `_inputs` appends the float arguments: by argument.
        self.read = sorted(read, key=lambda k: self.rows[k][3])
        # Everything an argument read by type enters, whether or not the
        # graph takes a result: what raises in the body raises at the entry
        # (a miss), and the body raises at its own line.
        need: set[int] = set()
        todo = [k for k in range(len(self.rows)) if self.leaves[k] & read]
        while todo:
            k = todo.pop()
            if k not in need:
                need.add(k)
                todo.extend(x[1] for x in _operands(self.rows[k]) if x[0] == "entry")
        self.order = sorted(need)

    def lost(self, inputs: list[int]) -> None:
        """The graph's passes did not keep these inputs where the log has
        them: their entries are known by value."""
        self.touched.update(self.inputs[j] for j in inputs)
        self.settle()

    def arguments(self) -> list[int]:
        """The arguments (positions) the entry reads by type."""
        return [self.rows[k][3] for k in self.read]

    def values(self) -> list[float]:
        """The inputs' values in the traced call."""
        return [self.rows[k][1] for k in self.inputs]

    def at_entry(self, given: list[float]) -> list[float] | None:
        """The graph's float inputs for a call whose float arguments read by
        type are ``given``, or None: a miss."""
        known = dict(zip(self.read, given))
        try:
            for k in self.order:
                row = self.rows[k]
                if k in known:
                    made = known[k]
                elif row[2] == "arg":
                    # An argument the region checks by value: the trace's.
                    made = row[1]
                else:
                    xs = [
                        known[x[1]] if x[0] == "entry" else x[1] for x in _operands(row)
                    ]
                    if row[2] == "neg":
                        made = -xs[0]
                    elif row[2] == "binary":
                        made = _ARITHMETIC[row[3]](*xs)
                    elif row[3] is not None:
                        made = row[3](*xs)
                    else:
                        # No function was taken: touched, so every argument
                        # it is computed from has the trace's value.
                        made = row[1]
                if type(made) is not float or (made != made) != (row[1] != row[1]):
                    return None
                known[k] = made
        except (ArithmeticError, ValueError):
            return None
        return [known[k] for k in self.inputs]
