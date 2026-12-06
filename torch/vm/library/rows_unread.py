"""Whether a graph reads a row that does not run: the check behind the
kernels that leave such rows out.

A kernel of ``torch.vm.library.rows`` computes the rows a mask names and
leaves zero in the others of its result, where the operators it stands for
had their own values. That is sound for a graph
where nothing the program sees depends on such a row: every value computed
from one stays in its row until the mask takes it out (``where(mask, value,
other)``, ``mask.logical_and_(value)``) or it is written into a tensor the
program declared unread (``rows.declare(mask, unread=...)``).

``reads(gm, inputs, mask, unread, sources)`` walks the graph once. A value
is "of rows" where it may hold rows that are not the operators': the declared tensors, the
results of the kernels (``sources``), and what an operator of a known kind
makes of such a value row by row (pointwise operators with the rows
aligned, views and reductions that keep the rows in front, products whose
other operand holds no such row, an embedding of its indices, a write along
another dimension). Any other operator on such a value, a result of the
graph that is one, a write of one into memory of the program's that is not
declared, another write to the mask than ``logical_and_``, and an input
that shares memory with the mask or a declared tensor each give a sentence
that names the node: the pass then leaves the graph as it is.

THE RULE FOR A KERNEL THAT LEAVES ROWS OUT: such a row of its result holds
ZERO, never what was in memory and never a NaN. This check follows values
inside one graph; it does not see that a row which stops running writes
its leftover values into a cache (declared unread), and that the same row,
running again in a later call, reads the slots it has not written yet
through an additive mask: ``score + -inf`` is ``-inf`` for a finite score
and NaN for a NaN, and a weight of 0 times a value that is not finite is
NaN. A finite leftover is what the loop's layout rests on anyway (stale
slots behind the mask); a value that is not finite reaches the rows that
run. (Found with the first kernels: 43 of 256 sequences right with what was
in memory, 256 of 256 with zeros.)

A value of rows carries how many of its leading indices a row has (a view
``[rows, heads, ...] -> [rows * heads, ...]`` keeps the rows in front). The
mask counts where it is read from the program's own tensor (the
placeholder, a view of it, the result of ``logical_and_`` on it): a mask
only loses rows inside a graph, so a row that runs when a value is read
ran when the value was made.
"""

import operator
from typing import Any

import torch
import torch.fx
from torch.vm._graph import _memory, _written_by


__all__ = ["reads"]


def _val(node: Any) -> torch.Tensor | None:
    found = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return found if isinstance(found, torch.Tensor) else None


def _name(node: torch.fx.Node) -> str:
    target = node.target
    schema = getattr(target, "_schema", None)
    return (
        schema.name if schema is not None else getattr(target, "__name__", str(target))
    )


_POINTWISE = {
    "add", "sub", "mul", "div", "neg", "pow", "tanh", "exp", "sqrt", "rsqrt",
    "sigmoid", "relu", "gelu", "silu", "erf", "abs", "eq", "ne", "lt", "le", "gt",
    "ge", "logical_not", "logical_and", "logical_or", "where", "masked_fill",
    "clone", "_to_copy", "to", "contiguous", "alias", "add_", "sub_", "mul_", "div_",
    "logical_not_", "copy_", "masked_fill_", "clamp", "isnan", "nan_to_num",
}  # fmt: skip
_KEEP_FRONT = {
    "expand",
    "slice",
    "select",
    "split",
    "split_with_sizes",
    "narrow",
    "chunk",
    "unbind",
}
_ALONG = {
    "softmax", "_softmax", "_safe_softmax", "log_softmax", "_log_softmax", "sum", "any", "all",
    "argmax", "argmin", "amax", "amin", "max", "min", "mean", "cumsum",
    "index_select", "gather", "index_copy", "index_copy_", "cat",
}  # fmt: skip
_ATTENTIONS = {
    "scaled_dot_product_attention",
    "_scaled_dot_product_flash_attention_for_cpu",
    "_scaled_dot_product_efficient_attention",
}


class _Walk:
    def __init__(self, gm, inputs, mask, unread, sources):
        self.rows = (
            _val(mask).shape[0] if _val(mask) is not None else len(mask.meta["val"])
        )
        self.mask = {mask}
        self.of_rows: dict[torch.fx.Node, int] = dict.fromkeys(unread, 1)
        self.sources = set(sources)
        self.memory, self.unknown = _memory(gm, inputs)
        held = [n for n in gm.graph.nodes if n.op in ("placeholder", "get_attr")]
        self.theirs = {self.memory[n] for n in held}
        self.declared = {self.memory[n] for n in unread}
        self.mask_memory = self.memory[mask]
        self.shared = next(
            (
                n.name
                for n in held
                if n is not mask
                and n not in self.of_rows
                and self.memory[n] in (self.declared | {self.mask_memory})
            ),
            None,
        )

    def front(self, n: torch.fx.Node, dims: Any) -> bool:
        """Whether none of ``dims`` (of the first argument's tensor) is its
        first dimension."""
        known = _val(n.args[0])
        if known is None:
            return False
        dims = [dims] if isinstance(dims, int) else list(dims or [])
        return bool(dims) and all(
            type(d) is int and d % max(known.dim(), 1) != 0 for d in dims
        )

    def aligned(self, n: torch.fx.Node, args: list[Any]) -> int | str:
        """The rows of a result made row by row from ``args``: those of rows
        have the result's number of dimensions (no broadcast in front) and
        one row size."""
        out = _val(n)
        sizes = set()
        for a in args:
            if a in self.of_rows:
                known = _val(a)
                if out is None or known is None or known.dim() != out.dim():
                    return "a value of rows is broadcast in front"
                sizes.add(self.of_rows[a])
        if len(sizes) != 1:
            return "values with rows of two sizes meet"
        return sizes.pop()

    def rule(self, n: torch.fx.Node) -> int | str:
        """The rows of ``n``'s result (0: none), or why it cannot be told."""
        if n.target is operator.getitem:
            return self.of_rows[n.args[0]]
        schema = getattr(n.target, "_schema", None)
        if schema is None or not schema.name.startswith("aten::"):
            return "an operator of no known kind takes a value of rows"
        name = schema.name[6:]
        tensors = list(n.all_input_nodes)
        first = n.args[0] if n.args else None
        if name == "where" and first in self.mask and len(n.args) == 3:
            value, other = n.args[1], n.args[2]
            known, cond = _val(n), _val(first)
            if other in self.of_rows or known is None or cond is None:
                return "the mask chooses a value of rows for the rows that do not run"
            if cond.dim() != known.dim() or self.of_rows.get(value, 1) != 1:
                return "the mask is not aligned with the rows it chooses"
            return 0
        if name == "logical_and_" and first in self.mask:
            other = _val(n.args[1])
            if other is None or other.dim() > 1:
                return "the mask is not aligned with the rows it is written from"
            self.mask.add(n)
            return 0
        if name in _POINTWISE:
            return self.aligned(n, tensors)
        if name in ("view", "reshape", "_unsafe_view", "flatten"):
            out = _val(n)
            if out is None or out.dim() == 0 or out.shape[0] % self.rows:
                return "a view does not keep the rows in front"
            return out.shape[0] // self.rows
        if name == "unsqueeze":
            # The dimension is one of the result's.
            known = _val(n)
            at = n.args[1] if len(n.args) > 1 else None
            if known is None or type(at) is not int or at % known.dim() == 0:
                return "a view moves the rows"
            return self.of_rows[first]
        if name == "squeeze":
            return (
                self.of_rows[first]
                if self.front(n, n.args[1:2])
                else "a view moves the rows"
            )
        if name == "transpose":
            return (
                self.of_rows[first]
                if self.front(n, n.args[1:3])
                else "a view moves the rows"
            )
        if name == "permute":
            dims = n.args[1]
            return (
                self.of_rows[first]
                if dims and dims[0] == 0
                else "a view moves the rows"
            )
        if name == "expand":
            out, known = _val(n), _val(first)
            same = out is not None and known is not None and out.dim() == known.dim()
            if same and out.shape[0] == known.shape[0]:
                return self.of_rows[first]
            return "a view does not keep the rows in front"
        if name in _KEEP_FRONT:
            dim = n.args[2] if name in ("split", "split_with_sizes") else n.args[1]
            if name == "unbind" and len(n.args) < 2:
                return "a value of rows is taken apart by rows"
            return (
                self.of_rows[first]
                if self.front(n, dim)
                else "a value of rows is cut by rows"
            )
        if name == "native_layer_norm" or name == "layer_norm":
            known = _val(first)
            if known is None or len(n.args[1]) >= known.dim():
                return "a normalization takes the rows together"
            return self.of_rows[first]
        if name in _ATTENTIONS:
            return self.aligned_any(n, tensors)
        if name in _ALONG:
            if name == "cat":
                dim = n.args[1] if len(n.args) > 1 else n.kwargs.get("dim", 0)
                known = _val(n)
                if known is None or type(dim) is not int or dim % known.dim() == 0:
                    return "values of rows are joined by rows"
                return self.aligned_any(n, tensors)
            if len(n.args) < 2 or not self.front(n, n.args[1]):
                return "an operator takes the rows of a value together"
            if name in ("index_select", "index_copy", "index_copy_", "gather"):
                index = n.args[2]
                if name != "gather" and index in self.of_rows:
                    return "a value of rows is used as an index"
                return self.aligned_any(
                    n, [t for t in tensors if t is not index or name == "gather"]
                )
            return self.of_rows[first]
        if name in ("mm", "addmm", "linear", "matmul", "bmm"):
            x, w = (n.args[1], n.args[2]) if name == "addmm" else (n.args[0], n.args[1])
            others = [a for a in tensors if a is not x and a is not w]
            if any(a in self.of_rows for a in others):
                return "a product adds a value of rows it does not multiply"
            known_x, known_w = _val(x), _val(w)
            if known_x is None or known_w is None:
                return "a product of tensors the graph does not know"
            if name in ("matmul", "bmm") and known_x.dim() == known_w.dim() >= 3:
                return self.aligned_any(n, [x, w])
            if w in self.of_rows or known_w.dim() != 2:
                return "a product has a value of rows for its matrix"
            return self.of_rows[x]
        if name == "embedding":
            weight, index = n.args[0], n.args[1]
            if weight in self.of_rows:
                return "an embedding's table is a value of rows"
            return self.of_rows[index]
        if name == "index":
            # table[index]: a row of the result per row of the one index.
            table, indices = n.args[0], n.args[1]
            if table in self.of_rows or len(indices) != 1:
                return "a value of rows is indexed, or indexes with others"
            return self.of_rows[indices[0]]
        return "an operator of no known kind takes a value of rows"

    def aligned_any(self, n: torch.fx.Node, args: list[Any]) -> int | str:
        """Like ``aligned``, where the result has other dimensions than its
        operands: those of rows have one number of dimensions and one row
        size, and every operand has the rows in front."""
        dims = {_val(a).dim() if _val(a) is not None else -1 for a in args}
        sizes = {self.of_rows[a] for a in args if a in self.of_rows}
        if len(dims) != 1 or -1 in dims or len(sizes) != 1:
            return "operands with rows of two forms meet"
        size = sizes.pop()
        for a in args:
            if a not in self.of_rows and _val(a).shape[0] not in (1, self.rows * size):
                return "an operand without the rows in front meets a value of rows"
        return size

    def walk(self, gm: torch.fx.GraphModule) -> str | None:
        if self.shared is not None:
            return f"the input {self.shared} shares memory with the mask or a tensor declared unread"
        for n in gm.graph.nodes:
            if n.op in ("placeholder", "get_attr"):
                continue
            takes = [a for a in n.all_input_nodes if a in self.of_rows]
            if n.op == "output":
                if takes:
                    return f"the graph hands out {takes[0].name}, which may hold a row that does not run"
                continue
            if n.op != "call_function":
                if takes:
                    return f"{n.name} is no operator and takes {takes[0].name}, which may hold a row that does not run"
                continue
            for a in n.all_input_nodes:
                if a in self.mask and self.memory[n] is self.mask_memory:
                    self.mask.add(n)  # a view of the mask
            wrote = _written_by(n)
            for w in wrote:
                if self.memory[w] is self.mask_memory:
                    schema = getattr(n.target, "_schema", None)
                    if (
                        schema is None
                        or schema.name != "aten::logical_and_"
                        or w is not n.args[0]
                    ):
                        return f"{n.name} writes to the mask other than by logical_and_"
            rows: int | str = 0
            if takes:
                rows = self.rule(n)
            if n in self.sources and not isinstance(rows, str):
                known = _val(n)
                if known is None or known.dim() == 0 or known.shape[0] != self.rows:
                    return f"{n.name}, which a kernel would stand for, has no row per element of the mask"
                rows = 1
            if isinstance(rows, str):
                return f"{n.name} ({_name(n)}): {rows}"
            if rows:
                for w in wrote:
                    key = self.memory[w]
                    if w in self.unknown or (
                        key in self.theirs and key not in self.declared
                    ):
                        return f"{n.name} writes a value that may hold a row that does not run into {w.name}, which is not declared unread"
                self.of_rows[n] = rows
        return None


def reads(
    gm: torch.fx.GraphModule,
    inputs: list[Any],
    mask: torch.fx.Node,
    unread: list[torch.fx.Node],
    sources: list[torch.fx.Node],
) -> str | None:
    """Why ``gm`` may read a row that does not run once the nodes
    ``sources`` hold zero in such rows (see the module), or None: it does
    not."""
    return _Walk(gm, inputs, mask, unread, sources).walk(gm)
