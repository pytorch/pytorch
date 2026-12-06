"""Plan fusion of independent select_scatter writes on scheduler IR."""

from dataclasses import dataclass
from itertools import chain, pairwise
from math import prod

import sympy

import torch
from torch.utils._ordered_set import OrderedSet

from . import ir
from .dependencies import MemoryDep, StarDep
from .scheduler import FusedSchedulerNode, SchedulerNode
from .virtualized import ops, V


@dataclass(frozen=True)
class Read:
    name: str
    index: sympy.Expr


@dataclass(frozen=True)
class Expression:
    target: str
    args: tuple
    kwargs: dict


def expression_reads(value):
    if isinstance(value, Read):
        yield value
    elif isinstance(value, Expression):
        for arg in value.args:
            yield from expression_reads(arg)
    elif isinstance(value, tuple):
        for arg in value[1:]:
            yield from expression_reads(arg)


def evaluate(value, substitutions):
    if isinstance(value, Read):
        return ops.load(value.name, value.index.xreplace(substitutions))
    if isinstance(value, Expression):
        return getattr(ops, value.target)(
            *(evaluate(arg, substitutions) for arg in value.args), **value.kwargs
        )
    if isinstance(value, tuple) and value and isinstance(value[0], str):
        return getattr(ops, value[0])(
            *(evaluate(arg, substitutions) for arg in value[1:])
        )
    if isinstance(value, sympy.Expr):
        return value.xreplace(substitutions)
    return value


@dataclass
class RowScatterPlan:
    size: tuple
    coords: tuple
    strides: tuple
    order: tuple  # fastest output dimension first
    axis: int
    write: sympy.Expr
    output: str
    base: Read
    updates: dict[sympy.Expr, Read | Expression]
    members: list[SchedulerNode]
    comparison_limit: int
    preserve_input_storage: bool
    copy_base: bool

    def make_node(self, scheduler):
        return RowScatterGroup(scheduler, self)

    def resolved_dependencies(self, consumer):
        names = OrderedSet(
            [
                output.get_name()
                for member in self.members
                for output in member.get_outputs()
            ]
        )
        return tuple(
            dep
            for dep in consumer.unmet_dependencies
            if isinstance(dep, StarDep) and dep.name in names
        )

    def memory_score(self, count_bytes=True):
        size = [V.graph.sizevars.optimization_hint(s) for s in self.size]
        slice_size = prod(size[: self.axis] + size[self.axis + 1 :])
        score = 2 * slice_size * (len(self.updates) - 1)
        return score * V.graph.get_dtype(self.output).itemsize if count_bytes else score


class RowScatterGroup(FusedSchedulerNode):
    def __init__(self, scheduler, plan):
        super().__init__(scheduler, plan.members)
        self.plan = plan

    def debug_str_extra(self):
        return f"    select_scatter axis={self.plan.axis}, updates={list(self.plan.updates)}, dest={self.plan.write}"


def loop_store(node, coords):
    """Use logical loop coordinates before scheduler loop permutation/coalescing."""
    buf = node.node
    _, body, (variables, _) = buf.get_default_sizes_body()
    live = [v for v, n in zip(coords, buf.data.ranges) if n != 1]
    if len(coords) != len(buf.data.ranges) or len(live) != len(variables):
        return None
    rename = dict(zip(variables, live))
    values = {}
    writes = 0
    for op in body.root_block.graph.nodes:
        if op.op == "placeholder":
            continue
        if op.op == "call_module" and op.target == "get_index":
            values[op] = sympy.sympify(body.indexing_exprs[op.args[0]]).xreplace(rename)
        elif op.op == "call_method":
            args = tuple(values.get(a, a) for a in op.args[1:])
            if op.target == "load":
                match args:
                    case (str() as name, index):
                        values[op] = Read(name, sympy.sympify(index))
                    case _:
                        return None
            elif op.target == "value_expr":
                # Benchmark codegen lowers index_expr to value_expr in place.
                values[op] = ("index_expr", *args)
            elif op.target in {"index_expr", "constant", "eq", "where", "store"}:
                values[op] = (op.target, *args)
            elif op.target in {
                "indirect_indexing",
                "reduction",
                "scan",
                "sort",
                "bucketize",
                "rand",
                "randn",
                "randint64",
                "load_seed",
                "store_reduction",
            }:
                return None
            else:
                values[op] = Expression(op.target, args, dict(op.kwargs))
            writes += op.target == "store"
        elif op.op == "output" and writes == 1:
            return values.get(op.args[0])
        else:
            return None
    return None


def disjoint_layout(size, stride):
    """Hints choose a proof order; only symbolic inequalities establish injectivity."""
    sv = V.graph.sizevars
    order = sorted(range(len(size)), key=lambda i: sv.optimization_hint(stride[i]))
    span = sympy.S.One
    for i in order:
        if sv.statically_known_equals(size[i], 1):
            continue
        if not sv.statically_known_geq(stride[i], span):
            return None
        span += (size[i] - 1) * stride[i]
    return tuple(order)


def collect_selects(expr, coords, axis, updates):
    limit = 2**63
    before = len(updates)
    while not isinstance(expr, Read):
        match expr:
            case (
                "where",
                ("eq", ("index_expr", coord, dtype), (kind, idx, other_dtype)),
                (Read() | Expression()) as src,
                tail,
            ):
                if (
                    dtype != other_dtype
                    or dtype not in (torch.int32, torch.int64)
                    or kind not in ("constant", "index_expr")
                    or coord not in coords
                ):
                    return None
                current = coords.index(coord)
                idx = sympy.sympify(idx)
                if (
                    (axis is not None and current != axis)
                    or idx.free_symbols.intersection(coords)
                    or idx in updates
                ):
                    return None
                if dtype == torch.int32:
                    limit = 2**31
                axis = current
                updates[idx] = src
                expr = tail
            case _:
                return None
    if len(updates) == before:
        return None
    return axis, expr, limit


def independent_reads(scheduler, group, reads):
    touched = OrderedSet(n.node.get_name() for n in group)
    for node in group:
        for output in node.get_outputs():
            touched.update(output.get_mutations())
    seen = OrderedSet()
    for read in chain.from_iterable(expression_reads(value) for value in reads):
        pending = [read.name]
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            if name in touched:
                return False
            seen.add(name)
            real = scheduler.mutation_real_name.get(name)
            if real is not None:
                pending.append(real)
            if name in scheduler.name_to_buf:
                pending.extend(scheduler.name_to_buf[name].get_aliases())
    return True


def storage_policy(origins, read, size, layout, coords):
    """Return (legal, retain runtime base). FakeTensor may erase input offsets."""
    sv = V.graph.sizevars
    scatter = torch.ops.aten.select_scatter.default
    parents = [
        o.args[0] for o in origins if o.target == scatter and o.args[0] not in origins
    ]
    if len(parents) != 1 or not isinstance(parents[0], torch.fx.Node):
        return False, False
    parent = parents[0]
    base = parent.meta.get("val")
    if (
        not isinstance(base, torch.Tensor)
        or base.layout != torch.strided
        or base.is_nested
    ):
        return False, False
    sizes = tuple(map(sympy.sympify, base.shape))
    strides = tuple(map(sympy.sympify, base.stride()))
    if any(
        sv.statically_known_equals(s, 0) and sv.statically_known_gt(n, 1)
        for n, s in zip(sizes, strides)
    ):
        # clone_preserve_strides uses clone() for known internal overlap.
        return True, False
    if disjoint_layout(sizes, strides) is None:
        return False, False
    if parent.op == "placeholder" and parent.name == read.name:
        # The kernel receives a pointer to the first logical element. Padding
        # and storage outside this graph input can change on a cached call.
        identical_mapping = (
            sv.statically_known_list_equals(size, sizes)
            and sv.statically_known_list_equals(layout.stride, strides)
            and sv.statically_known_equals(layout.offset, 0)
            and sv.statically_known_equals(read.index, layout.make_indexer()(coords))
        )
        return identical_mapping, identical_mapping
    if read.name in V.graph.graph_inputs:
        # A view reconstructed inside the graph may have different backing
        # semantics from its raw input. Do not guess the owning storage.
        return False, False
    try:
        offset = sympy.sympify(base.storage_offset())
        nbytes = sympy.sympify(base.untyped_storage().nbytes())
    except RuntimeError:
        return False, False
    return (
        sv.statically_known_equals(offset, 0)
        and sv.statically_known_equals(nbytes, prod(size) * base.element_size())
    ), False


def match_plan(nodes):
    """Prove that consecutive functional or reinplaced updates can share a destination."""
    if not nodes:
        return None
    members = []
    for node in nodes:
        if type(node) is not SchedulerNode or not isinstance(
            node.node, ir.ComputedBuffer
        ):
            return None
        if node.get_outputs()[0].get_mutations():
            break
        members.append(node)
    copy_base = bool(members)
    if not copy_base:
        mutations = list(nodes[0].get_outputs()[0].get_mutations())
        if len(mutations) != 1:
            return None
        target = nodes[0].scheduler.name_to_buf.get(mutations[0])
        if target is None:
            return None
        owner = target.defining_op
        if type(owner) is not SchedulerNode:
            return None
        members = [owner]
    first = members[0]
    if type(first) is not SchedulerNode or not isinstance(
        first.node, ir.ComputedBuffer
    ):
        return None
    buf = first.node
    device = first.get_device()
    if (
        device is None
        or device.type != "cuda"
        or not isinstance(buf.data, ir.Pointwise)
        or not buf.origins
        or not any(
            n.target == torch.ops.aten.select_scatter.default for n in buf.origins
        )
    ):
        return None
    if not isinstance(buf.layout, ir.FixedLayout):
        return None
    sv = V.graph.sizevars
    size = tuple(buf.get_size())
    coords = tuple(
        sympy.Symbol(f"coord{i}", integer=True, nonnegative=True)
        for i in range(len(size))
    )
    if not size:
        return None
    updates = {}
    previous = base = axis = None
    comparison_limit = 2**63
    previous_write = None
    order = None
    output_layout = buf.layout
    for member in members:
        out = member.node
        if (
            type(member) is not SchedulerNode
            or not isinstance(out, ir.ComputedBuffer)
            or not isinstance(out.data, ir.Pointwise)
            or not isinstance(out.layout, ir.FixedLayout)
            or member.get_device() != first.get_device()
            or out.get_dtype() != buf.get_dtype()
            or not sv.statically_known_list_equals(out.data.ranges, size)
            or not sv.statically_known_list_equals(out.get_size(), size)
        ):
            return None
        order = disjoint_layout(size, out.get_stride())
        if order is None:
            return None
        match loop_store(member, coords):
            case ("store", name, write, expr, None) if name == out.get_name():
                pass
            case _:
                return None
        collected = collect_selects(expr, coords, axis, updates)
        if collected is None:
            return None
        axis, read, limit = collected
        comparison_limit = min(comparison_limit, limit)
        if previous is None:
            base = read
        elif (
            read.name != previous.get_name()
            or [u.node for u in previous.users] != [member]
            or not sv.statically_known_equals(read.index, previous_write)
        ):
            return None
        previous_write = write
        previous = member.get_outputs()[0]
        output_layout = out.layout
    if (
        previous is None
        or previous_write is None
        or axis is None
        or base is None
        or order is None
    ):
        return None
    dest = previous.get_name()
    if not sv.statically_known_equals(
        previous_write, output_layout.make_indexer()(coords)
    ):
        return None
    write = previous_write
    others = [i for i in range(len(size)) if i != axis]
    end = len(members) if copy_base else 0
    if not copy_base:
        updates.clear()
        previous = None
    while end < len(nodes):
        node = nodes[end]
        if type(node) is not SchedulerNode or list(
            node.get_outputs()[0].get_mutations()
        ) != [dest]:
            break
        if (
            not isinstance(node.node, ir.ComputedBuffer)
            or not isinstance(node.node.data, ir.Pointwise)
            or (previous is not None and [u.node for u in previous.users] != [node])
            or node.get_device() != first.get_device()
            or not sv.statically_known_list_equals(
                node.node.data.ranges, [size[i] for i in others]
            )
        ):
            return None
        match loop_store(node, [coords[i] for i in others]):
            case ("store", name, address, (Read() | Expression()) as source, None) if (
                name == node.node.get_name()
            ):
                pass
            case _:
                return None
        # Preserve external producer edges. Only the prior-version edge can
        # become internal to this set of disjoint writes.
        if previous is None:
            ordering = [
                dep for dep in node.unmet_dependencies if isinstance(dep, StarDep)
            ]
            if len(ordering) != 1:
                return None
            prior = ordering[0]
        else:
            prior = StarDep(previous.get_name())
            if (
                prior not in node.unmet_dependencies
                and previous.defining_op_name() not in node.ancestors
            ):
                return None
        if any(
            dep != prior
            and not (
                isinstance(dep, MemoryDep)
                and dep.name in {r.name for r in expression_reads(source)}
            )
            for dep in node.unmet_dependencies
        ):
            return None
        # Solve for the slice, then prove the entire physical write map agrees.
        stride = output_layout.stride[axis]
        if not sv.statically_known_gt(stride, 0):
            return None
        idx = sympy.cancel((address - write.xreplace({coords[axis]: 0})) / stride)
        if (
            idx.is_integer is not True
            or idx.free_symbols.intersection(coords)
            or idx in updates
        ):
            return None
        if not sv.statically_known_equals(address, write.xreplace({coords[axis]: idx})):
            return None
        updates[idx] = source
        previous = node.get_outputs()[0]
        end += 1
    if len(updates) < 2:
        return None
    # No reads may observe an intermediate or a view of the destination.
    if end != len(nodes):
        return None
    group = list(nodes)
    if not independent_reads(
        first.scheduler, group, chain([base] if copy_base else [], updates.values())
    ):
        return None
    preserve = False
    if copy_base:
        legal, preserve = storage_policy(buf.origins, base, size, output_layout, coords)
        if not legal:
            return None
    ordered = sorted(updates, key=sv.optimization_hint)
    plan = RowScatterPlan(
        size,
        coords,
        tuple(output_layout.stride),
        order,
        axis,
        write,
        dest,
        base,
        {index: updates[index] for index in ordered},
        group,
        comparison_limit,
        preserve,
        copy_base,
    )
    return plan


def profitable(plan):
    """Estimate benefit independently of the proofs used for code generation."""
    hint = V.graph.sizevars.optimization_hint
    element_bytes = V.graph.get_dtype(plan.output).itemsize
    size = [hint(s) for s in plan.size]
    slices = len(plan.updates)
    slice_bytes = prod(size[: plan.axis] + size[plan.axis + 1 :]) * element_bytes
    # A functional chain along the fastest output axis already reads short
    # contiguous runs. On A800 its default kernel tied region routing. The
    # mutation chain still pays for one launch per update.
    if plan.order[0] == plan.axis and not any(
        n.get_outputs()[0].get_mutations() for n in plan.members
    ):
        return False
    mutating = any(n.get_outputs()[0].get_mutations() for n in plan.members)
    return (
        (2 if mutating else 8) <= slices <= 32
        and prod(size) * element_bytes >= 128 * 1024**2
        and slices * slice_bytes >= (32 if mutating else 256) * 1024
    )


def prove_partition(plan):
    # A hint proposes an order; only a proof or a runtime guard permits its
    # use. A different order or a collision must retrace or take the old path.
    indices = list(plan.updates)
    extent = plan.size[plan.axis]
    requirements = [
        sympy.Le(extent, plan.comparison_limit),
        sympy.Gt(prod(plan.size), 0),
        sympy.Ge(indices[0], 0),
        sympy.Lt(indices[-1], extent),
        *(sympy.Lt(a, b) for a, b in pairwise(indices)),
    ]
    return V.graph.sizevars.guard_or_false(sympy.And(*requirements))


def fusion_plan(node1, node2):
    nodes = [*node1.get_nodes(), *node2.get_nodes()]
    if not any(
        output.get_mutations() for node in nodes for output in node.get_outputs()
    ):
        return None
    plan = match_plan(nodes)
    if plan is not None and profitable(plan) and prove_partition(plan):
        return plan
    return None
