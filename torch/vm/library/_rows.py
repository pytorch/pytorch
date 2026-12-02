"""What the kernels for the rows that run share: how a kernel reads the
mask, what a row that does not run holds (zero) where PyTorch's own
operators compute in a kernel's place, and the switch a check turns to have
every row computed."""

import contextlib
from typing import Any

import torch
import torch.fx
from torch.vm import _cudnn
from torch.vm._examples import raw
from torch.vm._graph import _differs, _draws, _memory, _written_by, Kernel, tolerance


MAX_ROWS = 16
# The rows that run as bits, in a kernel's source. MASKED: 0 all M rows; 1
# the mask's bytes one by one; 2 the mask is 16 bytes that can be read as
# two words (a byte that is not 0 is made 1; the product then moves bit 0
# of every byte into the top byte).
RUNNING_BITS = r"""
#define ANY_BIT(w) ((((w) | ((w) >> 4)) | (((w) | ((w) >> 4)) >> 2) | ((((w) | ((w) >> 4)) | (((w) | ((w) >> 4)) >> 2)) >> 1)) & 0x0101010101010101ull)
#define RUNNING_BITS(bits, M, mask, MASKED) \
    unsigned bits = (M) >= 32 ? 0xffffffffu : (1u << (M)) - 1u; \
    if ((MASKED) == 2) { \
        const unsigned long long lo0_ = ((const unsigned long long*)(mask))[0], hi0_ = ((const unsigned long long*)(mask))[1]; \
        const unsigned long long lo_ = ANY_BIT(lo0_), hi_ = ANY_BIT(hi0_); \
        bits &= (unsigned)((lo_ * 0x0102040810204080ull) >> 56) | ((unsigned)((hi_ * 0x0102040810204080ull) >> 56) << 8); \
    } else if ((MASKED) == 1) { \
        unsigned set_ = 0u; \
        for (int m_ = 0; m_ < (M); m_++) set_ |= ((mask)[m_] ? 1u : 0u) << m_; \
        bits &= set_; \
    }
"""
_made: dict[Any, Any] = {}
_every_row = False


def kernel(device: torch.device, source: str, name: str, define: str = "") -> Any:
    """The kernel ``name`` of ``source`` (with the names of ``define``,
    "A 1;B 2", defined) for ``device``, compiled at its first use."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, name, define)
    made = _made.get(key)
    if made is None:
        head = "".join(f"#define {d}\n" for d in define.split(";") if d)
        with torch.cuda.device(index):
            made = _made[key] = _cudnn.compiled(head + source, name)
    return made


def plain(t: torch.Tensor) -> bool:
    """Whether ``t`` is as the kernels read a tensor: its memory in the
    order of its shape, no conjugate or negative bit."""
    return t.is_contiguous() and not t.is_conj() and not t.is_neg()


@contextlib.contextmanager
def every_row():
    """While a pass checks a kernel against the operators it stands for,
    the kernel computes every row: the operators did."""
    global _every_row
    before, _every_row = _every_row, True
    try:
        yield
    finally:
        _every_row = before


def mask_of(running: Any, rows: int, device: torch.device) -> torch.Tensor | None:
    """``running`` as the kernels read it (a byte per row, 0: the row does
    not run); None where it is not given or not of that form, or while a
    check has every row computed."""
    if _every_row or not isinstance(running, torch.Tensor):
        return None
    if running.dtype != torch.bool or running.dim() != 1 or running.shape[0] != rows:
        return None
    return running if running.device == device and plain(running) else None


def masked(running: torch.Tensor | None) -> int:
    """How a kernel reads ``running`` (as ``mask_of`` returned it): 0 no
    mask; 2 sixteen bytes that can be read as two words; 1 byte by byte."""
    if running is None:
        return 0
    room = running.untyped_storage().nbytes() - running.storage_offset()
    words = running.shape[0] == 16 and running.data_ptr() % 8 == 0 and room >= 16
    return 2 if words else 1


def left_out(out: torch.Tensor, running: Any) -> torch.Tensor:
    """What PyTorch's own operators computed in a kernel's place, with zero
    in the rows that do not run, as a kernel leaves them (a finite value,
    and an index that stays an index)."""
    running = mask_of(running, out.shape[0], out.device)
    if running is None:
        return out
    rows = running.view(-1, *([1] * (out.dim() - 1)))
    return torch.where(rows, out, torch.zeros_like(out))


def checked_on_copies(
    gm: torch.fx.GraphModule, kernels: list[Kernel]
) -> list[str | None]:
    """Per kernel, why it does not give what its nodes give (None: it
    does): the ``why`` of ``vm.put``, for a graph that ``vm.swap_checked``
    cannot check because it reads its state in front of its own writes (the
    step of a loop: the token it reads is the one it writes last).

    What it does: ONE run of the graph's operators on the traced run's
    inputs, with a copy in the place of every input the graph writes, so
    the program's tensors are not written a second time and every node
    reads what the nodes in front of it wrote. Where the last node of a
    kernel has its value, ``target(*args)`` is called on the values its
    ``args`` have then, with every row computed (``every_row``), and
    compared with the node's value within ``vm.tolerance`` of its dtype
    (whole numbers: equal).

    What it proves: on that one run, on these weights and this state (the
    one the traced call left), the kernel computes what its nodes compute,
    for every row. What it does not prove: anything about another state or
    other sizes; that leaving a row out is sound (``rows_unread.reads``);
    that the kernel writes nothing but its result (a kernel here must
    not); a kernel one of whose values is used outside its nodes, a graph
    that draws numbers, holds a node that is no operator, writes memory of
    which no value is recorded or memory two inputs share, is not run and
    every kernel gets the reason."""
    inputs = raw(gm)
    memory, unknown = _memory(gm, inputs)
    placeholders = list(gm.graph.find_nodes(op="placeholder"))
    written = set()
    for n in gm.graph.nodes:
        if n.op in ("placeholder", "output"):
            continue
        if n.op != "call_function" or _draws(n):
            return [
                f"{n.name} draws numbers, or is no operator: the graph is not run a second time"
            ] * len(kernels)
        for a in _written_by(n):
            if a in unknown:
                return [f"{n.name} writes memory of which no value is recorded"] * len(
                    kernels
                )
            written.add(memory[a])
    if any(memory[n] in written for n in gm.graph.nodes if n.op == "get_attr"):
        return ["the graph writes a tensor it holds itself"] * len(kernels)
    copies, seen = [], set()
    for p, t in zip(placeholders, inputs):
        if isinstance(t, torch.Tensor) and memory[p] in written:
            if memory[p] in seen:
                return [
                    f"the graph writes memory that {p.name} shares with another input"
                ] * len(kernels)
            seen.add(memory[p])
            t = t.clone()
        copies.append(t)
    why: list[str | None] = [None] * len(kernels)
    needs: dict[torch.fx.Node, set[int]] = {}
    last: dict[torch.fx.Node, list[int]] = {}
    for i, k in enumerate(kernels):
        inside = set(k.nodes)
        if any(u not in inside for n in k.nodes[:-1] for u in n.users):
            why[i] = "a value inside the run it replaces is used elsewhere"
            continue
        for a in [*(a for a in k.args if isinstance(a, torch.fx.Node)), k.nodes[-1]]:
            needs.setdefault(a, set()).add(i)
        last.setdefault(k.nodes[-1], []).append(i)
    held: dict[torch.fx.Node, Any] = {}

    def checked(i: int) -> str | None:
        k = kernels[i]
        want = held[k.nodes[-1]]
        try:
            have = k.target(
                *(held[a] if isinstance(a, torch.fx.Node) else a for a in k.args)
            )
        except Exception as e:
            return f"it raised {type(e).__name__}: {e}"
        r = tolerance(want.dtype)
        top = want.detach().abs().max().item() if want.numel() and r else 0.0
        how = _differs(want, have, r, r * top)
        return None if how is None else f"its result {how}"

    class Run(torch.fx.Interpreter):
        def run_node(self, n: torch.fx.Node) -> Any:
            v = super().run_node(n)
            if n in needs:
                held[n] = v
            for i in last.get(n, ()):
                why[i] = checked(i)
                for a in list(needs):
                    needs[a].discard(i)
                    if not needs[a]:
                        held.pop(a, None)
                        del needs[a]
            return v

    from torch._rust_inductor import autocast_on

    with torch.no_grad(), torch._C._ExcludeDispatchKeyGuard(autocast_on()):
        with every_row():
            Run(gm).run(*copies)
    return why
