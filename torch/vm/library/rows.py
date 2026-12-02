"""Kernels for the rows of a batch that still run, with the block pass that
puts them in.

A decoding loop that keeps a finished sequence in its row computes rows
nobody reads: of the row-steps of a batch of 16 sequences that end at their
own steps, most are of finished rows. A loop says which rows run with a
bool tensor it keeps up to date, and declares it:

    from torch.vm.library import rows
    rows.declare(state.alive, unread=(state.token, *cache_tensors))
    passes = (*vm.DEFAULT_PASSES, rows.Kernels(), vm.passes.split_addmm, ...)

``declare(mask, unread=...)`` names the mask (True: the row runs) and the
tensors of the program whose other rows it never reads again. ``Kernels``
is the block pass: in a graph that has a declared mask among its constant
inputs it puts

- ``rows_linear.linear`` in the place of each ``addmm(bias, x, w)`` and
  ``mm(x, w)`` of an ``x`` with one row per element of the mask and a
  weight that is an input of the graph; where nothing but the tanh form
  of GELU reads the product (through views that keep its elements, back
  to the product's own shape), the kernel applies it too (``gelu``): one
  launch less per such product; ``fours``, ``crowded`` and ``loads_first``
  are handed on to it (how its kernel reads; no result changes);
- ``rows_vocab.linear_argmax`` in the place of ``argmax(mm(x, t(w)), -1)``
  (through views that keep the scores): the next token without the scores
  being stored;
- ``rows_attention.attention`` in the place of an attention with one query
  position per row and head, in the form ``scaled_dot_product_attention``
  has as its own operators (both operands scaled, the mask added to the
  scores, a softmax, the product with the values); ``early`` is handed on
  to it (when its kernel asks for what it reads; no result changes);

each handed the mask, so one region serves every count of running rows.
What the pass checks before it puts anything in:

- the mask's form: a bool tensor of one dimension and at most ``max_rows``
  (16) elements, a constant of the region (the same tensor at every call),
  declared; no gradients; else the graph is left as it is;
- that no row which does not run is read (``rows_unread.reads``): nothing
  the graph hands out or writes outside the declared tensors depends on
  such a row; else the graph is left as it is, with the node named;
- each kernel against the operators it stands for, with every row
  computed: the graph is run once on copies of the tensors it writes (a
  loop's step reads its state in front of its own writes, which
  ``vm.swap_checked`` does not run again), and a kernel whose result is
  further from the node's than ``vm.tolerance`` of the dtype (a token: not
  the same) is not put in.

Each of these has a row in ``torch.vm.explain``. ``row_times_matrix`` is a
pass for the same step: a batched product of one-row matrices as a sum.
"""

import weakref
from typing import Any

import torch
import torch.fx
from torch.vm._examples import Examples, raw
from torch.vm._graph import _written_by, Kernel, note, put
from torch.vm.library import _rows, rows_attention, rows_linear, rows_unread, rows_vocab


__all__ = ["Kernels", "declare", "declared", "row_times_matrix"]


CATALOG = [
    {
        "name": "torch.vm.library.rows.Kernels",
        "needs": "a step whose kernels compute only the rows of the batch that still run, as ONE region variant for every count",
        "knobs": {
            "linear": "put rows_linear.linear in the place of the products (True)",
            "gelu": "a product that only the tanh form of GELU reads takes the GELU into its kernel (True)",
            "vocab": "put rows_vocab.linear_argmax in the place of the vocabulary's product and its argmax (True)",
            "attention": "put rows_attention.attention in the place of the attentions of one query position (True)",
            "max_rows": "a mask of more rows leaves the graph as it is, 1 to 16 (16)",
            "min_columns": "a product of fewer columns stays, 1 to 65536 (256)",
            "fours": "the product's kernel has four columns a thread where the weight's rows are 16-byte aligned (True; False: the kernel as it was before)",
            "crowded": "from how many running rows on the four-column kernel requests a group's rows of x before the first product, 1 to 16; 0: never (0)",
            "loads_first": "the four-column kernel requests its weights before it reads which rows run (False)",
            "early": "the attention's kernel requests a thread's first key row and first values in front of its first barrier (True)",
        },
        "regime": "DistilGPT2 on one H100, 16 prompts, early exit, 4 steps a run: 10,230 new tokens/s with one bucket of 16 rows and the kernels for the products and the vocabulary against 8,789 with row buckets (16, 8, 1) and the library's kernels; with the attention's kernel too 10,116 against 9,675 without it; ONE variant of the step region, built in 60 to 67 s against 117 s; a step's kernels 368 us against 535 us; in the greedy recipe (8 steps a run, three forms in one process, rounds in turn) 12,977 new tokens/s with fours against 12,568 without, and 12,808 with fours and loads_first; with early too 13,112 against 13,005 without it (two forms in one process, rounds in turn)",
        "guard": "leaves the graph as it is, with a row in vm.explain, where no declared mask is a constant input, the mask has more than max_rows rows, gradients are enabled, a row that does not run may be read (rows_unread), or a kernel differs from its operators on a run on copies",
        "example": "library_greedy kernels masked",
    },
    {
        "name": "torch.vm.library.rows.row_times_matrix",
        "needs": "an attention with one query position over a cache: two batched products of one-row matrices, each a library call that nothing is fused with",
        "knobs": {},
        "regime": "a step of DistilGPT2 at 16 rows: the two sums of a layer's attention are 5.7 and 3.5 us as kernels of the compiler behind it (48 one-row bmm of a 4-step region written as sums); the bmm form was not measured beside it here",
        "guard": "a bmm whose shapes the graph does not show, with more than one row per batch entry, or with more than 4096 terms per result (the module's MAX_TERMS) stays as it is",
        "example": "library_greedy buckets",
    },
]

MAX_TERMS = 4096
_MASKS: dict[int, Any] = {}


def declare(mask: torch.Tensor, unread: tuple[torch.Tensor, ...] = ()) -> None:
    """Says that ``mask`` (bool, [rows]) holds which rows of a batch run,
    and that the program reads a row of the tensors ``unread`` (rows first)
    only while its element of ``mask`` is True, or after writing it."""
    if (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or mask.dim() != 1
    ):
        raise ValueError("a mask of running rows is a bool tensor of one dimension")
    for t in unread:
        if (
            not isinstance(t, torch.Tensor)
            or t.dim() < 1
            or t.shape[0] != mask.shape[0]
        ):
            raise ValueError(
                f"a tensor named unread has one row per element of the mask ({mask.shape[0]})"
            )
    key = id(mask)
    held = [weakref.ref(t) for t in unread]
    _MASKS[key] = (weakref.ref(mask, lambda _: _MASKS.pop(key, None)), held)


def declared(t: Any) -> list[torch.Tensor] | None:
    """The tensors declared unread with the mask ``t``; None where ``t`` is
    no declared mask."""
    found = _MASKS.get(id(t))
    if found is None or found[0]() is not t:
        return None
    return [u for u in (r() for r in found[1]) if u is not None]


def _shape(node: Any) -> tuple[int, ...] | None:
    known = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    if isinstance(known, torch.Tensor) and all(type(s) is int for s in known.shape):
        return tuple(known.shape)
    return None


def row_times_matrix(
    gm: torch.fx.GraphModule, input_types: list[Any]
) -> torch.fx.GraphModule:
    """Writes each ``aten.bmm(a, b)`` whose left operand is one row per
    batch entry (``a``: [n, 1, k], ``b``: [n, k, m]) as the sum it is,
    ``sum(a.transpose(1, 2) * b, 1, keepdim=True)``. A batched product of
    many one-row matrices is a library call per product that nothing is
    fused with; as a sum it is one kernel of a compiler behind this pass
    (``vm.passes.Inductor``), into which it fuses what is in front of it
    (the scaling of the query and of the keys of an attention, the
    normalization of a softmax). An attention over a key-value cache with
    one query position is two such products. The sums are the same
    products added in another order (the last bits may differ). A product
    whose shapes the graph does not show, with more than one row, or with
    more than ``MAX_TERMS`` terms per result stays as it is."""
    aten = torch.ops.aten
    written = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target is not aten.bmm.default:
            continue
        if len(node.args) != 2 or node.kwargs:
            continue
        a, b = node.args
        sa, sb = _shape(a), _shape(b)
        if sa is None or sb is None or len(sa) != 3 or len(sb) != 3:
            continue
        if sa[1] != 1 or sa[2] != sb[1] or sa[0] != sb[0] or sa[2] > MAX_TERMS:
            continue
        with gm.graph.inserting_before(node):
            column = gm.graph.call_function(aten.transpose.int, (a, 1, 2))
            terms = gm.graph.call_function(aten.mul.Tensor, (column, b))
            total = gm.graph.call_function(aten.sum.dim_IntList, (terms, [1], True))
        if "val" in node.meta:
            total.meta["val"] = node.meta["val"]
        node.replace_all_uses_with(total)
        gm.graph.erase_node(node)
        written += 1
    if written:
        gm.recompile()
        note(gm, f"row_times_matrix: {written} one-row bmm written as sums")
    return gm


def _weight(node: Any, placeholders: set[torch.fx.Node]) -> bool:
    """Whether ``node`` is an input of the graph that no node writes."""
    if node not in placeholders:
        return False
    return not any(node in _written_by(u) for u in node.users)


_GELU_INNER = 0.7978845608028654  # sqrt(2 / pi), as the kernel has it


def _only_user(node: Any) -> Any:
    users = list(node.users)
    return users[0] if len(users) == 1 else None


def _with_constant(node: Any, target: Any, constant: float) -> Any:
    """The operand of ``node = target(operand, constant)`` (either order),
    else None."""
    if not _calls(node, target) or len(node.args) != 2 or node.kwargs:
        return None
    a, b = node.args
    if isinstance(a, torch.fx.Node) and type(b) is float and b == constant:
        return a
    if isinstance(b, torch.fx.Node) and type(a) is float and a == constant:
        return b
    return None


def _gelu_behind(product: Any) -> list[Any] | None:
    """The nodes behind ``product`` when nothing but the tanh form of GELU
    reads it, ``0.5 * y * (1 + tanh(sqrt(2 / pi) * (y + 0.044715 * y ** 3)))``
    as its own operators, through views that keep every element, up to the
    node that has the product's shape again (its value is what the kernel
    with ``gelu`` gives); else None."""
    aten = torch.ops.aten
    views = (aten.view.default, aten.reshape.default, aten._unsafe_view.default)
    shape = _shape(product)
    if shape is None:
        return None
    nodes, at = [], product
    while True:
        nxt = _only_user(at)
        if not _calls(nxt, *views) or nxt.args[0] is not at:
            break
        known = _shape_of(nxt)
        if known is None or known.numel() != at.meta["val"].numel():
            return None
        nodes.append(nxt)
        at = nxt
    users = list(at.users)
    if len(users) != 3:
        return None
    half = next(
        (u for u in users if _with_constant(u, aten.mul.Tensor, 0.5) is at), None
    )
    cube = next(
        (
            u
            for u in users
            if _calls(u, aten.pow.Tensor_Scalar)
            and not u.kwargs
            and len(u.args) == 2
            and u.args[0] is at
            and type(u.args[1]) in (int, float)
            and u.args[1] == 3
        ),
        None,
    )
    inner = next(
        (
            u
            for u in users
            if _calls(u, aten.add.Tensor)
            and not u.kwargs
            and len(u.args) == 2
            and at in u.args
        ),
        None,
    )
    if half is None or cube is None or inner is None or len({half, cube, inner}) != 3:
        return None
    scaled = _only_user(cube)
    if _with_constant(scaled, aten.mul.Tensor, 0.044715) is not cube:
        return None
    if _only_user(scaled) is not inner or set(inner.args) != {at, scaled}:
        return None
    arg = _only_user(inner)
    if _with_constant(arg, aten.mul.Tensor, _GELU_INNER) is not inner:
        return None
    tanh = _only_user(arg)
    if not _calls(tanh, aten.tanh.default) or tanh.kwargs or tanh.args != (arg,):
        return None
    one = _only_user(tanh)
    if _with_constant(one, aten.add.Tensor, 1.0) is not tanh:
        return None
    out = _only_user(one)
    if not _calls(out, aten.mul.Tensor) or out.kwargs or len(out.args) != 2:
        return None
    if _only_user(half) is not out or set(out.args) != {half, one}:
        return None
    nodes += [half, cube, scaled, inner, arg, tanh, one, out]
    at = out
    while _shape(at) != shape:
        nxt = _only_user(at)
        if not _calls(nxt, *views) or nxt.args[0] is not at:
            return None
        known = _shape_of(nxt)
        if known is None or known.numel() != at.meta["val"].numel():
            return None
        nodes.append(nxt)
        at = nxt
    return nodes


def _products(gm, rows_count, placeholders, mask, min_columns, gelu=False, how=()):
    """The kernels for the products of ``gm`` (see the module), and why
    each of the others stays."""
    aten = torch.ops.aten
    found, left = [], {}
    for n in gm.graph.nodes:
        if n.op != "call_function" or n.kwargs:
            continue
        if n.target is aten.addmm.default and len(n.args) == 3:
            bias, x, w = n.args
        elif n.target is aten.mm.default and len(n.args) == 2:
            bias, (x, w) = None, n.args
        else:
            continue
        known = [_shape_of(a) for a in (x, w, *([] if bias is None else [bias]))]
        if any(k is None for k in known) or known[0].shape[0] != rows_count:
            continue
        if not _weight(w, placeholders) or (
            bias is not None and bias not in placeholders
        ):
            continue
        why = rows_linear.covers(*known, *([None] if bias is None else []))
        if why is None and known[1].shape[1] < min_columns:
            why = f"fewer than {min_columns} columns"
        if why is None:
            behind = _gelu_behind(n) if gelu else None
            order = {m: i for i, m in enumerate(gm.graph.nodes)}
            if behind is None:
                nodes, args = [n], (x, w, bias, False, mask, *how)
            else:
                nodes = [n, *sorted(behind, key=order.__getitem__)]
                args = (x, w, bias, True, mask, *how)
            found.append(Kernel(nodes, rows_linear.linear._opoverload, args))
        else:
            left.setdefault(why, []).append(n.name)
    return found, left


def _choices(gm, rows_count, placeholders, mask):
    """The kernels for ``argmax(mm(x, t(w)), -1)`` through views."""
    aten = torch.ops.aten
    views = (
        aten.view.default,
        aten.reshape.default,
        aten._unsafe_view.default,
        aten.select.int,
        aten.squeeze.dim,
    )
    turns = (aten.t.default, aten.transpose.int, aten.permute.default)
    found, left = [], {}
    for n in gm.graph.nodes:
        if n.op != "call_function" or n.target is not aten.argmax.default:
            continue
        scores = _shape_of(n.args[0])
        if len(n.args) != 2 or n.kwargs or scores is None or scores.dim() != 2:
            continue
        if n.args[1] not in (-1, 1) or scores.shape[0] != rows_count:
            continue
        chain, at = [n], n.args[0]
        while _calls(at, *views) and len(at.users) == 1:
            known = _shape_of(at.args[0])
            # A view between the product and the argmax keeps every score.
            if known is None or known.numel() != scores.numel():
                break
            chain.append(at)
            at = at.args[0]
        if not _calls(at, aten.mm.default) or len(at.users) != 1 or at.kwargs:
            continue
        x, turned = at.args
        if not _calls(turned, *turns) or not _weight(turned.args[0], placeholders):
            continue
        w = turned.args[0]
        known_x, known_w, known_t = _shape_of(x), _shape_of(w), _shape_of(turned)
        if known_x is None or known_w is None or known_t is None:
            continue
        if known_w.dim() != 2 or tuple(known_t.shape) != tuple(known_w.shape[::-1]):
            continue
        why = rows_vocab.covers(known_x, known_w)
        if why is not None:
            left.setdefault(why, []).append(n.name)
            continue
        nodes = [at, *reversed(chain)]
        if len(turned.users) == 1:
            nodes.insert(0, turned)
        found.append(Kernel(nodes, rows_vocab.linear_argmax._opoverload, (x, w, mask)))
    return found, left


def _one_user(node: Any, *targets: Any) -> bool:
    return _calls(node, *targets) and len(node.users) == 1 and not node.kwargs


def _batched(node: Any, shape: tuple[int, ...]) -> Any:
    """The node behind ``view(expand(x, shape), [rows * heads, ...])``, the
    form a product of 4-D tensors has in a region's graph, where ``x`` has
    ``shape``; else None."""
    aten = torch.ops.aten
    if not _one_user(node, aten.view.default, aten.reshape.default):
        return None
    inner = node.args[0]
    known = _shape_of(node)
    if known is None or tuple(known.shape) != (shape[0] * shape[1], *shape[2:]):
        return None
    if not _one_user(inner, aten.expand.default):
        return None
    source = inner.args[0]
    found = _shape_of(source)
    if (
        found is None
        or tuple(found.shape) != shape
        or list(inner.args[1]) != list(shape)
    ):
        return None
    return source


def _attentions(gm, rows_count, mask, early=False):
    """The kernels for the attentions of ``gm`` with one query position per
    row and head, in the form ``scaled_dot_product_attention`` has as its
    own operators: ``softmax(bmm(q * f, k^T * f) + where(allowed, 0, -inf))``
    times the values, through the expands and views of batched products."""
    aten = torch.ops.aten
    softmaxes = (aten._safe_softmax.default, aten.softmax.int, aten._softmax.default)
    views = (aten._unsafe_view.default, aten.view.default, aten.reshape.default)
    found, left = [], {}
    for last in gm.graph.nodes:
        if not _calls(last, *views) or not _one_user(last.args[0], aten.bmm.default):
            continue
        out = _shape_of(last)
        if (
            out is None
            or out.dim() != 4
            or out.shape[0] != rows_count
            or out.shape[2] != 1
        ):
            continue
        rows, heads, _, d = out.shape
        second = last.args[0]
        weights_view, values_view = second.args
        slots = _shape_of(values_view)
        if slots is None or slots.dim() != 3:
            continue
        slots = slots.shape[1]
        values = _batched(values_view, (rows, heads, slots, d))
        weights = _batched(weights_view, (rows, heads, 1, slots))
        if values is None or not _one_user(weights, *softmaxes):
            continue
        if len(weights.args) < 2 or weights.args[1] not in (-1, 3):
            continue
        if len(weights.args) > 2 and weights.args[2] not in (None, False):
            continue
        total = weights.args[0]
        if not _one_user(total, aten.add.Tensor) or len(total.args) != 2:
            continue
        scores, added = total.args
        if not _calls(scores, *views):
            scores, added = added, scores
        if not _one_user(scores, *views) or not _one_user(
            scores.args[0], aten.bmm.default
        ):
            continue
        if not _calls(added, aten.where.self, aten.where.Scalar):
            continue
        if len(added.args) != 3 or added.kwargs:
            continue
        allowed, zero, low = added.args
        constants = []
        for constant in (zero, low):
            if _calls(constant, aten.scalar_tensor.default) and constant.args:
                constants.append(constant.args[0])
            else:
                constants.append(
                    constant if not isinstance(constant, torch.fx.Node) else None
                )
        if constants != [0.0, float("-inf")]:
            continue
        first = scores.args[0]
        query_view, keys_view = first.args
        scaled_query = _batched(query_view, (rows, heads, 1, d))
        scaled_keys = _batched(keys_view, (rows, heads, d, slots))
        if not _one_user(scaled_query, aten.mul.Scalar, aten.mul.Tensor):
            continue
        if not _one_user(scaled_keys, aten.mul.Scalar, aten.mul.Tensor):
            continue
        query, factor = scaled_query.args
        turned, other = scaled_keys.args
        if type(factor) is not float or type(other) is not float or factor != other:
            continue
        if not _one_user(turned, aten.transpose.int) or sorted(
            a % 4 for a in turned.args[1:]
        ) != [2, 3]:
            continue
        keys = turned.args[0]
        known = [_shape_of(n) for n in (query, keys, values, allowed)]
        if any(k is None for k in known):
            continue
        why = rows_attention.covers(*known)
        if why is not None:
            left.setdefault(why, []).append(last.name)
            continue
        nodes = [
            scaled_query,
            turned,
            scaled_keys,
            query_view.args[0],
            query_view,
            keys_view.args[0],
            keys_view,
            first,
            scores,
            total,
            weights,
            weights_view.args[0],
            weights_view,
            values_view.args[0],
            values_view,
            second,
            last,
        ]
        if len(added.users) == 1:
            nodes.insert(0, added)
        order = {n: i for i, n in enumerate(gm.graph.nodes)}
        nodes.sort(key=order.__getitem__)
        safe = weights.target is aten._safe_softmax.default
        args = (query, keys, values, allowed, factor * factor, safe, mask, early)
        found.append(Kernel(nodes, rows_attention.attention._opoverload, args))
    return found, left


def _calls(node: Any, *targets: Any) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target in targets
    )


def _shape_of(node: Any) -> torch.Tensor | None:
    """What the graph knows of a node's tensor, where its sizes are ints."""
    known = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    if isinstance(known, torch.Tensor) and all(type(s) is int for s in known.shape):
        return known
    return None


class Kernels:
    """The block pass that puts the kernels for the rows that run into a
    graph with a declared mask among its constant inputs (see the
    module)."""

    def __init__(
        self,
        *,
        linear: bool = True,
        vocab: bool = True,
        attention: bool = True,
        max_rows: int = _rows.MAX_ROWS,
        min_columns: int = 256,
        gelu: bool = True,
        fours: bool = True,
        crowded: int = 0,
        loads_first: bool = False,
        early: bool = True,
    ) -> None:
        if type(max_rows) is not int or not 1 <= max_rows <= _rows.MAX_ROWS:
            raise ValueError(
                f"max_rows is a whole number from 1 to {_rows.MAX_ROWS}; got {max_rows!r}"
            )
        if type(min_columns) is not int or not 1 <= min_columns <= 65536:
            raise ValueError(
                f"min_columns is a whole number from 1 to 65536; got {min_columns!r}"
            )
        if type(crowded) is not int or not 0 <= crowded <= _rows.MAX_ROWS:
            raise ValueError(
                f"crowded is a whole number from 0 to {_rows.MAX_ROWS}; got {crowded!r}"
            )
        self.fours, self.crowded = bool(fours), crowded
        self.loads_first, self.early = bool(loads_first), bool(early)
        self.linear, self.vocab = bool(linear), bool(vocab)
        self.attention = bool(attention)
        self.gelu = bool(gelu)
        self.max_rows, self.min_columns = max_rows, min_columns

    def __repr__(self) -> str:
        return f"rows.Kernels(linear={self.linear}, vocab={self.vocab}, attention={self.attention}, max_rows={self.max_rows}, min_columns={self.min_columns})"

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        inputs = raw(gm)
        placeholders = list(gm.graph.find_nodes(op="placeholder"))
        masks = [
            (p, t) for p, t in zip(placeholders, inputs) if declared(t) is not None
        ]
        if not masks:
            return gm
        aten = torch.ops.aten
        takes = (aten.addmm.default, aten.mm.default, aten.argmax.default)
        if not any(_calls(n, *takes, aten.bmm.default) for n in gm.graph.nodes):
            # No product, choice or attention: nothing here to speak of (a
            # loop's bookkeeping reads and writes the mask too).
            return gm
        examples = gm.meta.get("vm_example_inputs")
        if isinstance(examples, Examples):
            # Which tensor is the mask, and what the kernels give on these
            # weights: what this returns is for these tensors.
            examples.weights_read()
        why = None
        mask, tensor = masks[0]
        if len(masks) > 1:
            why = "two declared masks are inputs of it"
        elif mask.name not in set(gm.meta.get("vm_const_inputs", ())):
            why = "the declared mask is no constant of the region: another tensor may come in its place"
        elif tensor.shape[0] > self.max_rows:
            why = f"the mask has {tensor.shape[0]} rows, more than max_rows={self.max_rows}"
        elif gm.meta.get("vm_stage", "forward") != "forward" or torch.is_grad_enabled():
            why = "gradients are enabled, and the kernels have no derivative"
        if why is not None:
            note(gm, f"rows.Kernels: the graph is left as it is: {why}")
            return gm
        held = set(placeholders)
        kernels: list[Kernel] = []
        left: dict[str, list[str]] = {}
        if self.vocab:
            found, more = _choices(gm, tensor.shape[0], held, mask)
            kernels += found
            left.update(more)
        if self.attention:
            found, more = _attentions(gm, tensor.shape[0], mask, self.early)
            kernels += found
            left.update(more)
        if self.linear:
            taken = {n for k in kernels for n in k.nodes}
            found, more = _products(
                gm,
                tensor.shape[0],
                held,
                mask,
                self.min_columns,
                self.gelu,
                (self.fours, self.crowded, self.loads_first),
            )
            kernels += [k for k in found if k.nodes[0] not in taken]
            for reason, names in more.items():
                left.setdefault(reason, []).extend(names)
        for reason, names in left.items():
            shown = ", ".join(names[:5]) + (" ..." if len(names) > 5 else "")
            note(
                gm,
                f"rows.Kernels: {len(names)} node(s) stay as traced ({reason}): {shown}",
            )
        if not kernels:
            return gm
        unread = [
            p
            for p, t in zip(placeholders, inputs)
            if any(t is u for u in declared(tensor))
        ]
        reads = rows_unread.reads(
            gm, inputs, mask, unread, [k.nodes[-1] for k in kernels]
        )
        if reads is not None:
            note(
                gm,
                f"rows.Kernels: the graph is left as it is: a row that does not run may be read: {reads}",
            )
            return gm
        made = put(gm, kernels, _rows.checked_on_copies(gm, kernels), 0.0)
        count = sum(1 for m in made if m is not None)
        note(
            gm,
            f"rows.Kernels: {count} of {len(kernels)} kernel(s) put in, each handed the mask {mask.name} of {tensor.shape[0]} rows",
        )
        return gm
