"""The shadow meter of ``TORCH_RUST_TRACE=both``: beside today's trace of a
place (make_fx over the body's run), the operator log of the same run is
built into a second graph (build.py) and the two are compared. A
measurement: nothing here decides anything about the place, and an error of
the meter is a row of its report, never an error of the trace.

One row per trace that ran its body: to ``TORCH_RUST_TRACE_REPORT`` (a path;
one JSON object per line, appended) or, without that variable, to ``ROWS``.
  place        the traced place's name
  fx           "traced", "refused: <why>" (today's trace refused the place
               behind its body) or "gave up: <why>" (it left its body by an
               exception: the log ends there, and has no outputs)
  b            "built", or the reason of build.py (build.REASONS), or "no log"
  at, detail   where and what it refused
  cls          how the built graph, normalized, compares with today's:
               "equal"; "float-input" (equal once the floats that are
               inputs of today's graph are taken at the traced call's
               values: the built graph has them as constants); else the
               class build.difference names, of the two graphs with the
               floats taken so; "not compared" where one side has no graph
  first        the first difference, in words
  ops_top, ops_norm, ops_fx   records of the log, calls of the normalized
               graph, calls of today's graph
  floats       the values of today's float inputs that the graph uses
  writes_inputs, draws, python, below   what build.py notes, as counts

The built graph is NOT run: running it would write the program's tensors a
second time. What the reads lead to (``led``) is taken to be the tensors
today's graph has as constants.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
import torch.fx
from torch.fx.node import map_arg


ROWS: list[dict[str, Any]] = []
_FOLDED = ("_operator", "math", "builtins")


def on() -> bool:
    return torch._rust._trace_mode() == "both"


def _calls(gm: torch.fx.GraphModule) -> int:
    return sum(1 for n in gm.graph.nodes if n.op == "call_function")


def _baked(gm: torch.fx.GraphModule, n_tensors: int, values) -> torch.fx.GraphModule:
    """Today's graph with its float inputs at the values of the traced call,
    and the Python arithmetic on them done."""
    graph = torch.fx.Graph()
    env: dict[torch.fx.Node, Any] = {}
    seen = 0
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            seen += 1
            if seen > n_tensors:
                env[n] = values[seen - n_tensors - 1]
                continue
        elif (
            n.op == "call_function" and getattr(n.target, "__module__", None) in _FOLDED
        ):
            nodes: list[torch.fx.Node] = []
            args = map_arg(n.args, lambda a: env[a])
            kwargs = map_arg(n.kwargs, lambda a: env[a])
            map_arg((args, kwargs), nodes.append)
            if not nodes:
                env[n] = n.target(*args, **kwargs)
                continue
        env[n] = graph.node_copy(n, lambda a: env[a])
    return torch.fx.GraphModule(gm, graph)


def _row(gm, example, n_tensors: int, result: dict[str, Any]) -> dict[str, Any]:
    from . import build, logtrace

    log = torch._rust._region_oplog()
    if log is None:
        return {"b": "no log", "cls": "not compared"}
    # The records are left without their tensors: nothing the meter makes
    # keeps a tensor of the traced run alive behind this function.
    logtrace._live(log, ())
    row: dict[str, Any] = {"ops_top": len(log["ops"]), "cls": "not compared"}
    outs = result.get("tensors") if gm is not None else None
    led = []
    if gm is not None:
        row["ops_fx"] = _calls(gm)
        attrs = [
            getattr(gm, n.target, None) for n in gm.graph.find_nodes(op="get_attr")
        ]
        led = [t for t in attrs if isinstance(t, torch.Tensor)]
    inputs = list(example[:n_tensors])
    built = build.build(log, inputs, outs or [], led, python_allowed=True)
    if isinstance(built, build.Refused):
        row.update(b=built.reason, at=built.at, detail=built.detail[:200])
        return row
    row.update(
        b="built",
        writes_inputs=len(built.writes_inputs),
        draws=len(built.draws),
        python=len(built.python),
        below=built.below,
    )
    if outs is None:
        return row
    norm = build.normalize(built)
    row["ops_norm"] = _calls(norm)
    floats = list(gm.graph.find_nodes(op="placeholder"))[n_tensors:]
    used = [k for k, p in enumerate(floats) if p.users]
    row["floats"] = [example[n_tensors + k] for k in used]
    found = build.difference(norm, _baked(gm, n_tensors, example[n_tensors:]))
    if found is None:
        row["cls"] = "float-input" if used else "equal"
    else:
        row.update(cls=found[0], first=found[1][:300])
    return row


def _report(name: str, fx: str, row: dict[str, Any]) -> None:
    row = {"place": name, "fx": fx, **row}
    path = os.environ.get("TORCH_RUST_TRACE_REPORT")
    if not path:
        ROWS.append(row)
        return
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(row, default=repr) + "\n").encode())
    finally:
        os.close(fd)


def meter(name: str, gm, example, n_tensors: int, result: dict[str, Any]) -> None:
    """Behind a trace that ran its body to the end: ``gm`` is today's graph
    before anything is taken out of it, ``example`` its inputs (tensors,
    then floats), ``result`` what the trace noted (its outputs' tensors, a
    refusal)."""
    fx = f"refused: {result['refused']}" if "refused" in result else "traced"
    try:
        row = _row(gm, example, n_tensors, result)
    except Exception as e:
        row = {
            "b": "meter error",
            "cls": "not compared",
            "detail": f"{type(e).__name__}: {e}"[:300],
        }
    _report(name, fx, row)


def gave_up(name: str, example, n_tensors: int, why: BaseException) -> None:
    """Behind a trace whose body was left by an exception."""
    try:
        row = _row(None, example, n_tensors, {})
    except Exception as e:
        row = {
            "b": "meter error",
            "cls": "not compared",
            "detail": f"{type(e).__name__}: {e}"[:300],
        }
    _report(name, f"gave up: {type(why).__name__}: {why}"[:300], row)
