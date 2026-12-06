"""A lowering for ``torch.vm``: Inductor compiles a region's graph, and ONE
CUDA graph bound to the region's constants runs it.

``one_cuda_graph(config)`` is a block pass, the last of a list. It compiles
the graph with Inductor (without Inductor's own CUDA graphs) and returns it
lowered with ``vm.lower_to(gm, bind=...)``: the VM hands the region's
constants (its weights and the other tensors it reads from state, a cache
it writes among them) over once, and again when one of them is somewhere
else, so the callable of the remaining inputs is: copy them to fixed
tensors, replay one CUDA graph that reads and writes the constants where
they are, hand back the graph's results (a region copies what it hands
on). Inputs that come back at the same addresses (a caller that hands a
few tensors in turn) get a recording of their own that reads them where
they are, without the copy: after ``sightings`` calls at one place, for up
to ``places`` places. The first call after a bind runs the compiled code
as it is (which also loads its kernels), the second records the graph.

    from torch.vm.library import one_cuda_graph
    passes = (*vm.DEFAULT_PASSES, vm.passes.static_parameters, one_cuda_graph.one_cuda_graph())

``vm.passes.static_parameters`` in front makes the parameters static
inputs of what Inductor compiles.

What it assumes, and checks on the graph it is handed: a forward graph
whose inputs are dense real CUDA tensors on one device, every value on
that device with a fixed shape, no gradients, every write to an input a
write to a constant of the region, no result that is (a view of) an input,
and at least one constant. A region that is not of that kind goes to the
stock pass (``vm.passes.Inductor`` with CUDA graphs) with a row in
``torch.vm.explain`` that says which of these it is not. At run time a call
whose inputs are not shaped as the recorded ones, and every call after a
recording failed, runs the compiled code without the graph.

THE RUN AHEAD: ``one_cuda_graph(ahead=True)``. A region's entry compares
what its trace read before its function runs, and the device waits for
that. With ``ahead=True`` a call whose run is one replay starts the replay
behind the function's argument checks, where the data of every constant
is still where the recording reads it; the comparison is made meanwhile,
and the run is kept if it holds and taken back on the device if it does
not, where the call goes the way a miss goes (exec/region.rs, THE RUN
AHEAD). For that, every recording begins with one launch that saves what
the run is about to write of the region's constants (each one a graph's
operator writes: whole, up to ``_SAVED`` bytes together, or the row at a
position where the operator's author says so in ``ROWS``), and a second
recorded graph puts it back. The take-back is proved at each call that
records: whole copies of the written constants, then ONE launch on the
tensors as they are (the run that call makes), a look at which of the
saved ranges it changed, and the take-back, the three in one call of the
engine's with no Python code between them, then the bytes compared. A
recording is launched ahead only if that launch was seen to change bytes
of every range the save names and every byte was put back: one whose
write landed on equal bytes at the call that records is never launched
ahead ("the proof did not see the write of ..."). A call that is not
launched ahead (no recording yet, the call that records, a graph that
draws numbers or indexes by a tensor's content, a replay hook, a failed
proof, ...) runs in the order without the keyword, and
``torch.vm.explain`` and ``torch.vm.regions`` (``ahead``) count it by its
reason, "no launch ahead: ...", beside the launches kept and taken back.
Nothing on that path raises into the call or skips its run. No other
Python thread runs between a launch and its verdict; a thread of the
program that is inside a tensor operator at that moment can read the
launch's bytes before they are put back.

What stays the author's word under ``ahead=True``. Which rows a kernel
writes: the proof sees the bytes one launch changes at the call that
records, so a write whose place depends on the data passes it, and a
later take-back leaves that write in place. And
that a kernel of an operator that is not ATen's does not stop the device
on what it reads: a run that is taken back is one the program did not
make, on tensors as its other code left them. Of ATen's operators, a graph
with one that indexes by a tensor's content (``_INDEXED``) or checks on
the device the values it reads (``_CHECKED``) is not launched ahead. An
``aten::embedding`` is compiled with its index clamped into the table,
and the graph hands out, as one result more, a copy of the index made
where the embedding reads it: what the embedding read, whatever the graph
writes in front of the read or behind it and whatever memory the index
shares with a tensor it writes. One launch more (an ``index_select`` of
as many rows, of that copy) stops the device at an index out of range as
the code without the keyword does: behind a launch that is kept, and
behind the run of a call that is not launched ahead; never behind one
that is taken back.
"""

import contextlib
import math
import operator
import weakref
from typing import Any

import torch
import torch.fx
from torch.vm._examples import raw
from torch.vm._graph import _draws, below_autocast, copy_graph_module, lower_to, note
from torch.vm.library import _shared
from torch.vm.library._shared import between, yes_or_no


# THE RUN AHEAD: the row an operator writes of an argument it mutates, by its author's word, as
# {operator: {argument: (dim, the argument that holds the position)}}: the one row along ``dim`` at the int64 index
# the position holds when the run begins, and nothing where that is out of range. An operator named here counts a
# launch that is not its kernel's as NAME_plain in ``_shared.launches``: a recording made while that count moves is
# not launched ahead (the operators it stands for may check the index on the device).
ROWS: dict[str, dict[str, tuple[int, str]]] = {}
# ATen's operators that read or write a tensor at an index (or as far as a count) another tensor holds, which they
# check on the device; and those that check there the values they read (_CHECKED).
_INDEXED = frozenset(
    f"aten::{name}"
    for name in [
        "index",
        "index_select",
        "gather",
        "take",
        "take_along_dim",
        "index_put",
        "index_put_",
        "_index_put_impl_",
        "index_copy",
        "index_copy_",
        "index_add",
        "index_add_",
        "index_fill",
        "index_fill_",
        "index_reduce",
        "index_reduce_",
        "scatter",
        "scatter_",
        "scatter_add",
        "scatter_add_",
        "scatter_reduce",
        "scatter_reduce_",
        "put",
        "put_",
        "embedding_bag",
        "_embedding_bag",
        "embedding_renorm_",
        "nll_loss",
        "nll_loss_forward",
        "nll_loss2d",
        "nll_loss2d_forward",
        "nll_loss_nd",
        "cross_entropy_loss",
        "one_hot",
        "bincount",
        "_unsafe_index",
        "_unsafe_index_put",
        "_unsafe_masked_index",
        "_unsafe_masked_index_put_accumulate",
        "multi_margin_loss",
        "multilabel_margin_loss",
        "max_unpool2d",
        "max_unpool3d",
        "segment_reduce",
        "_embedding_bag_forward_only",
        "masked_scatter",
        "masked_scatter_",
        "ctc_loss",
        "_ctc_loss",
        "embedding_dense_backward",
        "embedding_sparse_backward",
        "_embedding_bag_backward",
        "_embedding_bag_dense_backward",
        "_embedding_bag_sparse_backward",
        "_embedding_bag_per_sample_weights_backward",
        "index_select_backward",
        "gather_backward",
        "nll_loss_backward",
        "nll_loss2d_backward",
        "multi_margin_loss_backward",
        "multilabel_margin_loss_backward",
        "max_pool2d_with_indices_backward",
        "max_pool3d_with_indices_backward",
        "adaptive_max_pool2d_backward",
        "adaptive_max_pool3d_backward",
        "fractional_max_pool2d_backward",
        "fractional_max_pool3d_backward",
        "_cudnn_ctc_loss",
        "miopen_ctc_loss",
        "_ctc_loss_backward",
        "multilabel_margin_loss_forward",
        "_gather_sparse_backward",
        "_segment_reduce_backward",
        "masked_scatter_backward",
        "embedding_backward",
        "value_selecting_reduction_backward",
        "_compute_linear_combination",
    ]
)
_CHECKED = frozenset(
    f"aten::{name}"
    for name in ["binary_cross_entropy", "binary_cross_entropy_backward", "multinomial"]
)
# The bytes a recording may save in front of every run.
_SAVED = 4 << 20
# One launch that saves (restore 0) or puts back (restore 1) what ``table`` names, or notes which of it is other than
# it was saved (restore 2, for the proof): eight numbers a row and a row a block along x: the address of a tensor's
# first element, the address of its position (0: none, the tensor is taken whole), its size along the position's
# dimension, how many strips it has (the product of the sizes in front of that dimension) and the bytes of a
# strip's row, where its bytes are in ``saved``, the unit they are moved in (8 bytes, or 1 where a row is not whole
# words), and the address of the word that is set where restore 2 finds a difference. A position is read where it
# is when it saves, held into its range, and kept in ``at`` for the other two.
_ROWS_CHUNK = 4096
_ROWS_SOURCE = r"""
extern "C" __global__ void rows(const long long* table, unsigned char* saved, long long* at, int restore) {
    const long long* e = table + 8 * blockIdx.x;
    const long long size = e[2], inner = e[4], unit = e[6];
    long long units = e[3] * inner / unit, pos = 0;
    if (e[1]) {
        if (restore) {
            pos = at[blockIdx.x];
        } else {
            pos = *(const long long*)e[1];
            pos = pos < 0 ? 0 : pos >= size ? size - 1 : pos;
            if (blockIdx.y == 0 && threadIdx.x == 0) at[blockIdx.x] = pos;
        }
    }
    if (units > (long long)(blockIdx.y + 1) * CHUNK) units = (long long)(blockIdx.y + 1) * CHUNK;
    for (long long u = (long long)blockIdx.y * CHUNK + threadIdx.x; u < units; u += blockDim.x) {
        const long long byte = u * unit, strip = byte / inner;
        unsigned char* here = (unsigned char*)e[0] + (strip * size + pos) * inner + (byte - strip * inner);
        unsigned char* kept = saved + e[5] + byte;
        if (restore == 2) {
            if (unit == 8 ? *(const long long*)here != *(const long long*)kept : *here != *kept) *(long long*)e[7] = 1;
        } else if (unit == 8) {
            if (restore) *(long long*)here = *(const long long*)kept; else *(long long*)kept = *(const long long*)here;
        } else {
            if (restore) *here = *kept; else *kept = *here;
        }
    }
}
""".replace("CHUNK", str(_ROWS_CHUNK))
_rows_kernels: dict[str, Any] = {}


def _origin(node):
    """The node whose memory ``node`` may be in: itself, or what it is (or may be) a view of."""
    seen = set()
    while node not in seen:
        seen.add(node)
        if node.op != "call_function":
            return node
        if node.target is operator.getitem and isinstance(node.args[0], torch.fx.Node):
            # One of the results of an operator that has several: where that operator has its results.
            node = node.args[0]
            continue
        schema = getattr(node.target, "_schema", None)
        if schema is None:
            return None
        name = schema.name
        aliases = any(r.alias_info is not None for r in schema.returns) or name in (
            "aten::_unsafe_view",
            "aten::alias",
        )
        if not aliases:
            return node
        first = node.args[0] if node.args else None
        if not isinstance(first, torch.fx.Node):
            return None
        node = first
    return None


def _takes(gm, inputs, const_names):
    """Whether one recorded CUDA graph over fixed copies of the inputs that are no constants does what the
    compiled graph does (see the top of this file), else why not."""
    if gm.meta.get("vm_stage", "forward") != "forward":
        return "not a forward graph"
    placeholders = list(gm.graph.find_nodes(op="placeholder"))
    device = None
    for x in inputs:
        if not isinstance(x, torch.Tensor) or not x.is_cuda:
            return "an input is no CUDA tensor"
        if device is None:
            device = x.device
        if x.device != device or x.is_sparse or x.is_quantized or x.is_complex():
            return "inputs on several devices, or not dense real tensors"
    if device is None:
        return "no inputs"
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        return "may need gradients"
    free = {p for p in placeholders if p.name not in const_names}
    for node in gm.graph.nodes:
        val = node.meta.get("val")
        vals = val if isinstance(val, (tuple, list)) else (val,)
        for v in vals:
            if isinstance(v, torch.Tensor):
                if v.device != device:
                    return "a value on another device"
                if not all(type(s) is int for s in v.shape):
                    return "a shape that is not fixed"
            elif v is not None and not isinstance(v, (int, float, bool)):
                return "a value that is no tensor"
        if node.op == "call_function":
            schema = getattr(node.target, "_schema", None)
            if schema is None:
                if node.target.__module__ != "_operator":
                    return f"a call of {node.target} (no operator)"
                continue
            if schema.is_mutable:
                # Every argument the schema says is written (a list of tensors: each of them).
                for i, a in enumerate(schema.arguments):
                    if a.alias_info is None or not a.alias_info.is_write:
                        continue
                    given = (
                        node.args[i] if i < len(node.args) else node.kwargs.get(a.name)
                    )
                    for one in given if isinstance(given, (tuple, list)) else (given,):
                        origin = (
                            _origin(one) if isinstance(one, torch.fx.Node) else None
                        )
                        if origin is None or origin in free:
                            return "it writes to an input that is no constant"
        elif node.op == "output":
            results = node.args[0]
            for r in results if isinstance(results, (tuple, list)) else (results,):
                if isinstance(r, torch.fx.Node):
                    origin = _origin(r)
                    if origin is None or origin.op == "placeholder":
                        return "a result is (a view of) an input"
                elif r is not None:
                    return "a result that is no tensor"
        elif node.op != "placeholder":
            return f"a {node.op} node"
    return None


def _saves(gm, const_names):
    """THE RUN AHEAD: what a recording of ``gm`` saves in front of its run, as [(constant, dim, position)] by place
    among the constants (dim None: the whole tensor; else its row along ``dim`` at the position another constant
    holds), or why no run of it is launched ahead (a str)."""
    place: dict[Any, int] = {}
    for p in gm.graph.find_nodes(op="placeholder"):
        if p.name in const_names:
            place[p] = len(place)
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    saves: dict[int, Any] = {}
    for node in gm.graph.nodes:
        schema = (
            getattr(node.target, "_schema", None)
            if node.op == "call_function"
            else None
        )
        if schema is None:
            continue
        if _draws(node):
            return f"{schema.name} draws numbers"
        if schema.name in _INDEXED:
            return f"{schema.name} indexes by the content of a tensor"
        if schema.name in _CHECKED:
            return f"{schema.name} checks on the device the values it reads"
        given = {
            a.name: node.args[i] if i < len(node.args) else node.kwargs.get(a.name)
            for i, a in enumerate(schema.arguments)
        }
        for a in schema.arguments:
            if a.alias_info is None or not a.alias_info.is_write:
                continue
            rows = ROWS.get(schema.name, {}).get(a.name)
            at = given.get(rows[1]) if rows is not None else None
            for one in (
                given[a.name]
                if isinstance(given[a.name], (tuple, list))
                else (given[a.name],)
            ):
                # (_takes: what is written is a constant, or a tensor the graph made.)
                k = place.get(_origin(one))
                if k is None:
                    continue
                how = None
                if isinstance(at, torch.fx.Node) and at in place and one in place:
                    v, early = (
                        at.meta.get("val"),
                        [u for u in at.users if order[u] < order[node]],
                    )
                    # The position as the first launch of a recording finds it is the one the operator reads.
                    if (
                        v is not None
                        and v.dtype == torch.int64
                        and v.numel() == 1
                        and not _shared.written_by(at, early)
                        and 0 <= rows[0] < one.meta["val"].dim()
                    ):
                        how = (rows[0], place[at])
                if saves.setdefault(k, how) != how:
                    saves[k] = None
    consts, total = list(place), 0
    for k, how in saves.items():
        v = consts[k].meta["val"]
        if v.numel():
            total += (
                v.numel() * v.dtype.itemsize // (1 if how is None else v.shape[how[0]])
            )
    if total > _SAVED:
        return f"{total} bytes to save in front of every run (more than {_SAVED})"
    return [(k, *(saves[k] or (None, None))) for k in sorted(saves)]


class _Bound:
    """The callable of a region's inputs that are no constants, for one binding of the constants."""

    def __init__(self, compiled, constants, at, total, sightings, places):
        self.compiled = compiled
        self.constants = list(constants)
        self.at = at
        self.rest = [i for i in range(total) if i not in set(at)]
        self.total = total
        self.sightings, self.places = sightings, places
        self.state = 0  # 0: not run yet; 1: ran once; 2: recorded; -1: no graph
        self.graph = None
        self.fixed = []
        self.results = None
        self.written = []
        # Recordings that read the inputs where they are, by where the inputs are (see _in_place).
        self.in_place = {} if places else None
        self.seen = {}

    def _arguments(self, inputs):
        args = [None] * self.total
        for i, c in zip(self.at, self.constants):
            args[i] = c
        for i, x in zip(self.rest, inputs):
            args[i] = x
        return args

    def _record(self, inputs):
        versions = [c._version for c in self.constants]
        self.fixed = [x.clone() for x in inputs]
        graph = torch.cuda.CUDAGraph()
        # (recording: a kernel that counts in memory of its own hands it to the graph, _shared.recording.)
        with _shared.recording(graph), torch.cuda.graph(graph):
            self.results = self.compiled(*self._arguments(self.fixed))
        self.graph = graph
        # The constants the graph writes: every replay is a write, as the compiled code's is.
        self.written = [c for c, v in zip(self.constants, versions) if c._version != v]

    def _in_place(self, key, inputs):
        """A recording that reads the inputs where they are now, for the calls whose inputs are there again (a
        caller that hands the same tensors in turn): no copy in front of the replay. It reads whatever is at
        those addresses when it is replayed, which is the call's inputs: the key is their addresses, and their
        shapes, strides and dtypes are the region's. None where it cannot be recorded."""
        try:
            graph = torch.cuda.CUDAGraph()
            with _shared.recording(graph), torch.cuda.graph(graph):
                results = self.compiled(*self._arguments(inputs))
        except Exception:
            torch.cuda.synchronize()
            self.in_place = None
            return None
        self.in_place[key] = made = (graph, results)
        return made

    def __call__(self, *inputs):
        if self.state == 2:
            fixed = self.fixed
            for f, x in zip(fixed, inputs):
                if (
                    x.shape != f.shape
                    or x.dtype != f.dtype
                    or x.device != f.device
                    or x.stride() != f.stride()
                ):
                    return self.compiled(*self._arguments(inputs))
            recorded = self.in_place
            if recorded is not None:
                key = tuple([x.data_ptr() for x in inputs])
                hit = recorded.get(key)
                if hit is None:
                    # Inputs that came back to one place a few times get a recording of their own, a few places.
                    seen = self.seen
                    count = seen.get(key, 0) + 1
                    if count >= self.sightings and len(recorded) < self.places:
                        seen.pop(key, None)
                        hit = self._in_place(key, inputs)
                    else:
                        if len(seen) >= 64:
                            seen.clear()
                        seen[key] = count
                if hit is not None:
                    hit[0].replay()
                    if self.written:
                        torch.autograd.graph.increment_version(self.written)
                    return hit[1]
            for f, x in zip(fixed, inputs):
                f.copy_(x)
            self.graph.replay()
            if self.written:
                torch.autograd.graph.increment_version(self.written)
            return self.results
        if self.state == 1:
            try:
                self._record(inputs)
                self.state = 2
            except Exception:
                self.state, self.graph, self.results = -1, None, None
                torch.cuda.synchronize()
            else:
                return self(*inputs)
        elif self.state == 0:
            self.state = 1
        return self.compiled(*self._arguments(inputs))


class _Ahead(_Bound):
    """A binding whose runs the region may launch ahead of its entry's comparison (the module, THE RUN AHEAD):
    ``ahead`` and ``kept`` are what ``vm.lower_to`` asks of such a lowering. ``saves``: see _saves."""

    def __init__(
        self, compiled, constants, at, total, sightings, places, saves, indexed
    ):
        super().__init__(compiled, constants, at, total, sightings, places)
        self.saves = saves
        device = self.constants[0].device
        self.device = device.index
        # A tensor as long as the table of each embedding of the graph (_stop); the copies of the indexes they
        # read (the last results of the compiled code, OneCudaGraph.__call__) of the run of the compiled code this
        # call made (None: it made none), and those of each recording, by its results.
        self.tables = [
            torch.empty(rows, dtype=torch.uint8, device=device) for rows in indexed
        ]
        self.last: Any = None
        self.read: dict[int, Any] = {}
        # Why no run of this binding is launched ahead (None: nothing so far), the launch that saves (restore 0),
        # puts back (1) or notes (2) (None: nothing is written), the graph that takes a run back, the engine's
        # recording of the one that notes, with its words and the constant of each, what each recording's proof
        # said (None: it held), and what the engine launches for each that holds.
        self.why = None if type(saves) is list else f"no launch ahead: {saves}"
        self.rows: Any = None
        self.undo: Any = None
        self.look: Any = None
        self.proved: dict[Any, str | None] = {}
        self.recorded: dict[Any, Any] = {}
        me, run = weakref.ref(self), self.compiled

        def first(*args):
            # The first launch of every recording. (`me`: a binding that is let go of is freed at once, as a _Bound
            # is, and not by a collection that runs its finalizers inside some later trace.)
            self = me()
            if self.rows is not None and torch.cuda.is_current_stream_capturing():
                try:
                    self.rows(0)
                except Exception as e:
                    self.rows, self.why = (
                        None,
                        f"no launch ahead: the save was not recorded ({type(e).__name__})",
                    )
            out = run(*args)
            n = len(out) - len(self.tables)
            self.last = out[n:]
            return out[:n]

        self.compiled = first

    def _record(self, inputs):
        if self.why is None:
            try:
                if torch._C._cuda_getDevice() != self.device:
                    raise ValueError(
                        "recorded while the thread's current device is another"
                    )
                table, named, offset, blocks = [], [], 0, 1
                for k, dim, at in self.saves:
                    c, p = self.constants[k], None
                    if c.numel() == 0:
                        continue
                    if not c.is_contiguous():
                        raise ValueError("a written tensor that is not contiguous")
                    size, inner, position = 1, c.numel() * c.element_size(), 0
                    if dim is not None:
                        p = self.constants[at]
                        if p.dtype != torch.int64 or p.numel() != 1:
                            raise ValueError("a position that is not one int64 index")
                        size, inner, position = (
                            c.shape[dim],
                            inner // math.prod(c.shape[: dim + 1]),
                            p.data_ptr(),
                        )
                    address, nbytes = c.data_ptr(), c.numel() * c.element_size() // size
                    # What the save names is the tensor's own bytes, all of them and no other.
                    for t, first, count in (
                        (c, address, nbytes * size),
                        (p, position, 8),
                    ):
                        store = t.untyped_storage() if t is not None else None
                        if store is not None and (
                            first
                            != store.data_ptr() + t.storage_offset() * t.element_size()
                            or count != t.numel() * t.element_size()
                            or first + count > store.data_ptr() + store.nbytes()
                        ):
                            raise ValueError("a range that is not its tensor's")
                    unit = 8 if inner % 8 == 0 and address % 8 == 0 else 1
                    table.append(
                        (address, position, size, nbytes // inner, inner, offset, unit)
                    )
                    named.append(k)
                    blocks = max(blocks, -(-nbytes // unit // _ROWS_CHUNK))
                    offset += -(-nbytes // 8) * 8
                if table:
                    kernel = _rows_kernels.get("k")
                    if kernel is None:
                        kernel = _rows_kernels["k"] = torch.cuda._compile_kernel(
                            _ROWS_SOURCE, "rows"
                        )
                    device = self.constants[0].device
                    noted = torch.zeros(len(table), dtype=torch.int64, device=device)
                    # (Not a copy torch waits for: a recording call is to synchronize no more than without the keyword.)
                    table = torch.tensor(
                        [
                            (*row, noted.data_ptr() + 8 * i)
                            for i, row in enumerate(table)
                        ],
                        dtype=torch.int64,
                    ).to(device, non_blocking=True)
                    saved = torch.empty(offset, dtype=torch.uint8, device=device)
                    held = torch.zeros(len(table), dtype=torch.int64, device=device)
                    grid = (len(table), blocks, 1)

                    def rows(restore):
                        kernel(
                            grid=grid,
                            block=(256, 1, 1),
                            args=[table, saved, held, restore],
                        )

                    undo, look = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                    with torch.cuda.graph(undo):
                        rows(1)
                    with torch.cuda.graph(look):
                        rows(2)
                    self.look = (
                        torch._rust._region_ahead_recorded(
                            look, None, None, self.device
                        ),
                        noted,
                        named,
                    )
                    self.rows, self.undo = rows, undo
            except Exception as e:
                self.why = (
                    f"no launch ahead: the save was not built ({type(e).__name__}: {e})"
                )
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize()
        plain = self._plain()
        super()._record(inputs)
        self.read[id(self.results)] = self.last
        self.proved[self.graph] = self._proof(self.graph, plain, self.last)

    def _in_place(self, key, inputs):
        plain = self._plain()
        made = super()._in_place(key, inputs)
        if made is None:
            self.last = None
        else:
            self.read[id(made[1])] = self.last
            self.proved[made[0]] = self._proof(made[0], plain, self.last)
        return made

    def _stop(self, read):
        # What an embedding does with an index that is not in its table, which the code compiled for this binding
        # does not do (the module): the device's stop, on the copies of what the embeddings of one run read.
        for table, index in zip(self.tables, read):
            torch.index_select(table, 0, index.reshape(-1))

    def __call__(self, *inputs):
        # A call that is not launched ahead. A run that draws random numbers is more than a launch.
        generator = (
            torch.cuda.default_generators[self.device] if self.why is None else None
        )
        state = generator.get_state() if generator is not None else None
        self.last = None
        out = super().__call__(*inputs)
        if (
            state is not None
            and self.why is None
            and not torch.equal(generator.get_state(), state)
        ):
            self.why = "no launch ahead: the run draws random numbers"
        if self.tables:
            # (A replay: the copies are its recording's.)
            self._stop(self.read[id(out)] if self.last is None else self.last)
        return out

    def _plain(self):
        # How often the operators of ROWS ran what is not their kernel (see ROWS).
        return [
            _shared.launches.get(f"{name.partition('::')[2]}_plain", 0) for name in ROWS
        ]

    def _proof(self, graph, plain, read):
        """Whether ONE launch of the recording ``graph`` on the tensors as they are (the run the call that records
        makes) is seen to change the bytes of every range the save names and is taken back exactly: None, or why
        no run of it is launched ahead. The launch, the look and the take-back are one call of the engine's, with
        no Python code between them, and what they left is read without a synchronization of torch's. Nothing is
        written into a tensor of the program's but by that launch and its take-back; a proof that fails puts its
        copies back. ``read``: the recording's copies of the indexes its embeddings read."""
        if self.why is not None:
            return self.why
        graphs = torch.cuda.graphs
        if graphs._global_replay_start_hooks or graphs._global_replay_end_hooks:
            return (
                "no launch ahead: a replay hook was registered at the call that records"
            )
        if plain != self._plain():
            return "no launch ahead: an operator that names its rows ran the operators it stands for while it was recorded"
        named = [self.constants[k] for k, _, _ in self.saves]
        if any(all(w is not c for c in named) for w in self.written):
            return "no launch ahead: the recording writes a constant that no operator of the graph names"
        if (
            graph._tracker is not None
            or graph._replay_start_hooks
            or graph._replay_end_hooks
            or graph._retained.sync_before_fire
            or not graph._has_graph_exec
        ):
            return "no launch ahead: the recording's replay is more than a launch"
        # (`.data`: a copy put back moves no version counter of the program's.)
        written = [c.data for c in named]
        before, why = None, None
        try:
            stop = None
            if self.tables:
                stop = torch.cuda.CUDAGraph()
                with torch.cuda.graph(stop):
                    self._stop(read)
            recorded = torch._rust._region_ahead_recorded(
                graph, self.undo, stop, self.device
            )
            if self.look is not None:
                look, noted, of = self.look
                before = [c.clone() for c in written]
                noted.zero_()
                torch._rust._region_ahead_proof(recorded, look)
                left = [
                    (c.reshape(-1).view(torch.uint8) != b.reshape(-1).view(torch.uint8))
                    .any()
                    .reshape(1)
                    for c, b in zip(written, before)
                ]
                seen = torch._rust._cuda_peek(
                    torch.cat([noted != 0, *left]).to(torch.uint8)
                )
                if any(seen[len(of) :]):
                    why = "no launch ahead: one launch, taken back, left a written tensor other than it was"
                elif not all(seen[: len(of)]):
                    why = f"no launch ahead: the proof did not see the write of constant {of[seen.index(0)]} change bytes"
            if why is None:
                self.recorded[graph] = recorded
        except Exception as e:
            why = f"no launch ahead: the proof raised {type(e).__name__}"
        if why is not None and before is not None and "did not see" not in why:
            with contextlib.suppress(Exception):
                for c, b in zip(written, before):
                    c.copy_(b)
        return why

    def ahead(self, *inputs):
        """For the region, behind its argument checks and in front of the comparison of what its trace read
        (``vm.lower_to``, "A run ahead"): the engine's recording of the replay a call with these inputs comes to
        (with the replay that takes it back, and the one that stops the device at an index out of its table, behind
        a launch that is kept), and what ``kept`` is to be handed; or why this call is not launched ahead (a str).
        What a raw launch of the recording would not do as ``__call__`` does it (a call that records or runs the
        compiled code, a replay with a hook, a run that draws random numbers) is not launched ahead."""
        if self.why is not None or self.state != 2:
            return self.why or "no launch ahead: no recording yet"
        fixed = self.fixed
        for f, x in zip(fixed, inputs):
            if (
                x.shape != f.shape
                or x.dtype != f.dtype
                or x.device != f.device
                or x.stride() != f.stride()
            ):
                return (
                    "no launch ahead: inputs that are not shaped as the recorded ones"
                )
        graphs = torch.cuda.graphs
        if graphs._global_replay_start_hooks or graphs._global_replay_end_hooks:
            return "no launch ahead: a replay hook is registered"
        if torch._C._cuda_getDevice() != self.device:
            return "no launch ahead: the thread's current device is another than the recording's"
        key, graph = None, self.graph
        recorded = self.in_place
        if recorded is not None:
            key = tuple([x.data_ptr() for x in inputs])
            hit = recorded.get(key)
            if hit is not None:
                graph = hit[0]
            elif (
                self.seen.get(key, 0) + 1 >= self.sightings
                and len(recorded) < self.places
            ):
                return (
                    "no launch ahead: the call that records the inputs where they are"
                )
        why = self.proved.get(graph, "no launch ahead: a recording without a proof")
        if why is not None:
            return why
        if (
            graph._tracker is not None
            or graph._replay_start_hooks
            or graph._replay_end_hooks
            or graph._retained.sync_before_fire
            or not graph._has_graph_exec
        ):
            return "no launch ahead: the recording's replay is more than a launch"
        if graph is self.graph:
            for f, x in zip(fixed, inputs):
                f.copy_(x)
        return self.recorded[graph], key

    def kept(self, key):
        """The replay ``ahead`` named is launched and kept: what ``__call__`` does behind its replay, and the
        results."""
        if self.written:
            torch.autograd.graph.increment_version(self.written)
        hit = (
            self.in_place.get(key)
            if key is not None and self.in_place is not None
            else None
        )
        if hit is not None:
            return hit[1]
        if key is not None:
            seen = self.seen
            if len(seen) >= 64:
                seen.clear()
            seen[key] = seen.get(key, 0) + 1
        return self.results


class OneCudaGraph:
    """The block pass ``one_cuda_graph`` returns."""

    name = "one_cuda_graph"

    def __init__(
        self,
        config: Any = None,
        sightings: int = 3,
        places: int = 8,
        ahead: bool = False,
    ) -> None:
        if config is not None and not isinstance(config, dict):
            raise ValueError(
                f"config={config!r}: config is a dict of torch._inductor.config patches, or None"
            )
        self.config = dict(config or {})
        self.sightings = between("sightings", sightings, 1, 1000)
        self.places = between("places", places, 0, 64)
        self.ahead = yes_or_no("ahead", ahead)
        self.stock = torch.vm.passes.Inductor(
            {**self.config, "triton.cudagraphs": True}
        )
        # How many regions this pass lowered to one bound CUDA graph, and how many it gave to the stock pass.
        self.bound, self.given = 0, 0

    def step_begin(self) -> None:
        self.stock.step_begin()

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        from torch._inductor.compile_fx import compile_fx

        inputs = raw(gm)
        names = [p.name for p in gm.graph.find_nodes(op="placeholder")]
        const_names = set(gm.meta.get("vm_const_inputs", ()))
        why = _takes(gm, inputs, const_names)
        if why is None and not any(n in const_names for n in names):
            why = "no constants"
        if why is not None:
            self.given += 1
            note(
                gm,
                f"the region goes to vm.passes.Inductor with CUDA graphs, not to one bound CUDA graph: {why}",
            )
            return self.stock(gm, input_types)
        patches = {**self.config, "triton.cudagraphs": False}
        saves, lowered, indexed = (
            _saves(gm, const_names) if self.ahead else None,
            gm,
            [],
        )
        embeddings = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is torch.ops.aten.embedding.default
        ]
        if type(saves) is list and embeddings:
            results = next(iter(gm.graph.find_nodes(op="output"))).args[0]
            if not isinstance(results, (tuple, list)) or any(
                n.args[0].meta["val"].shape[0] == 0 for n in embeddings
            ):
                saves = "aten::embedding of a table with no rows, or in a graph whose results are no sequence"
        if type(saves) is list:
            # A run that is taken back is one the program did not make: an index its other code handed over is not
            # to stop the device there. A run that is kept, or not launched ahead, stops it behind the run, on a
            # copy of the index the graph makes where the embedding reads it (see the module, and _Ahead._stop).
            lowered = copy_graph_module(gm)
            lowered.meta.update(gm.meta)
            (output,) = lowered.graph.find_nodes(op="output")
            copies = []
            for node in list(lowered.graph.nodes):
                if (
                    node.op == "call_function"
                    and node.target is torch.ops.aten.embedding.default
                ):
                    index, last = node.args[1], node.args[0].meta["val"].shape[0] - 1
                    indexed.append(last + 1)
                    with lowered.graph.inserting_before(node):
                        copies.append(
                            lowered.graph.call_function(
                                torch.ops.aten.clone.default, (index,)
                            )
                        )
                        inside = lowered.graph.call_function(
                            torch.ops.aten.clamp.default, (index, 0, last)
                        )
                    copies[-1].meta, inside.meta = dict(index.meta), dict(index.meta)
                    node.replace_input_with(index, inside)
            if copies:
                output.args = (
                    (*output.args[0], *copies)
                    if isinstance(output.args[0], tuple)
                    else [*output.args[0], *copies],
                )
            lowered.recompile()
        compiled = compile_fx(below_autocast(lowered), inputs, config_patches=patches)
        if not callable(compiled):
            raise TypeError(
                f"compile_fx gave a {type(compiled).__name__}, not a callable"
            )
        at = [i for i, n in enumerate(names) if n in const_names]
        total = len(names)
        sightings, places = self.sightings, self.places

        def bind(constants: Any) -> _Bound:
            if saves is None:
                return _Bound(compiled, constants, at, total, sightings, places)
            return _Ahead(
                compiled, constants, at, total, sightings, places, saves, indexed
            )

        self.bound += 1
        note(
            gm,
            f"one CUDA graph bound to {len(at)} constant(s) of the region runs what Inductor compiled; the other {total - len(at)} input(s) are copied in, or read where they are once they came back to one place {sightings} time(s), for up to {places} place(s) (sightings={sightings}, places={places})",
        )
        if type(saves) is list:
            note(
                gm,
                f"its replays are launched ahead of the entry's comparison and taken back where that fails: each recording first saves what the run writes of {len(saves)} constant(s), {sum(dim is not None for _, dim, _ in saves)} of them by the row their operator names (ahead=True)",
            )
        elif saves is not None:
            note(gm, f"no launch ahead: {saves} (ahead=True)")
        return lower_to(gm, bind=bind)

    def __repr__(self) -> str:
        ahead = ", ahead=True" if self.ahead else ""
        return f"one_cuda_graph({self.config!r}, sightings={self.sightings}, places={self.places}{ahead})"


def one_cuda_graph(
    config: Any = None, sightings: int = 3, places: int = 8, ahead: bool = False
) -> OneCudaGraph:
    """The block pass that lowers a region to Inductor's code run by one
    CUDA graph bound to the region's constants (see the module).
    ``config`` patches ``torch._inductor.config`` while it compiles.
    ``ahead=True``: a replay is launched ahead of the entry's comparison of
    what the region's trace read, and taken back on the device where that
    fails (the module, THE RUN AHEAD). No other Python thread runs between
    the launch and its verdict; a thread of the program that is inside a
    tensor operator at that moment can read the launch's bytes before they
    are put back. Which rows a kernel writes stays its author's word: the
    proof of the take-back sees the bytes one launch changes at the call
    that records, so a write whose place depends on the data passes it,
    and a later take-back leaves that write in place."""
    return OneCudaGraph(config, sightings, places, ahead)


CATALOG = _shared.catalog(
    [
        {
            "name": "torch.vm.library.one_cuda_graph.one_cuda_graph",
            "needs": "a lowering: one recorded graph bound to the weights and to what the region writes",
            "knobs": {
                "config": "patches of torch._inductor.config while the graph is compiled (default None)",
                "sightings": "calls with the inputs at one place before that place gets a recording that reads them where they are, 1 to 1000 (default 3)",
                "places": "how many places get such a recording, 0 to 64; 0: the inputs are always copied in (default 8)",
                "ahead": "True: a replay is launched ahead of the entry's comparison of what the trace read, and taken back on the device where that fails; which rows a kernel writes, and that it does not stop the device on what it reads, stay its author's word (default False)",
            },
            "regime": "a region that reads its weights and writes a cache among its constants, called with inputs that come back at a few addresses; measured on an H100 in the decode_step recipe (28 layers, hidden size 1024, bfloat16, 8 sequences, 128 slots; the step 995 us): a replay costs the host about 14 us; with places=0 (the input copied in on every call) 1,173 us a step",
            "guard": "takes a region only if it is a forward graph of dense CUDA tensors on one device with fixed shapes, without gradients, whose writes to inputs are writes to its constants and whose results are no views of inputs; every other region goes to vm.passes.Inductor with CUDA graphs, with a row; measured by torch.vm.trial of this pass alone on a 28-layer model in bfloat16 (8 entries, against a float64 run): largest error at most 1.1 x the operators' on the logits and 1.5 x on a new cache row, median 0.7 (Inductor's code alone, no kernel of this package)",
            "example": "library_decode one_cuda_graph",
        }
    ]
)
