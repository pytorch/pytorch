"""Emit proven output regions through ordinary Triton pointwise subkernels."""

from math import prod

import sympy

from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from .. import config, ir
from ..row_scatter_scheduling import evaluate
from ..scheduler import SchedulerNode
from ..utils import IndentedBuffer
from ..virtualized import V
from .common import ArgName, KernelArgs, SizeArg, TensorArg
from .triton import texpr
from .triton_combo_kernel import ComboKernel
from .triton_utils import config_of


def output_regions(plan):
    axis = plan.axis
    # Partition the output along the selected dimension. Each region uses the
    # actual base/update load map and actual output store map, including offsets.
    regions = []

    def add_region(start, stop, read):
        extents = list(plan.size)
        extents[axis] = stop - start
        count = sympy.expand(prod(extents))
        if not V.graph.sizevars.statically_known_equals(count, 0):
            regions.append((start, extents, count, read))

    cursor = sympy.S.Zero
    for row, read in plan.updates.items():
        if plan.copy_base:
            add_region(cursor, row, plan.base)
        add_region(row, row + 1, read)
        cursor = row + 1
    if plan.copy_base:
        add_region(cursor, plan.size[axis], plan.base)

    return regions


def emit_backing_copy(plan, output, tile, carrier_bytes, words, body, fmt):
    """Cover bytes outside the output view with the same grid, disjointly."""
    sv = V.graph.sizevars
    span = sympy.S.One
    dense = True
    dimensions = []
    for dim in plan.order:
        if sv.statically_known_equals(plan.size[dim], 1):
            continue
        stride = plan.strides[dim]
        dense &= sv.statically_known_equals(stride, span)
        span *= plan.size[dim]
        dimensions.append((stride, plan.size[dim]))
    body.writeline("if backing_count > 0:")
    with body.indent():
        body.writeline("block = tl.program_id(0).to(tl.int64)")
        count = f"(backing_count - ({fmt(span)}))" if dense else "backing_count"
        body.writeline(f"while block * {tile} < {count}:")
        with body.indent():
            body.writeline(f"slot = block * {tile} + tl.arange(0, {tile})")
            body.writeline(f"hidden = slot < {count}")
            if dense:
                body.writeline(
                    f"physical = tl.where(slot < backing_offset, slot, slot + ({fmt(span)}))"
                )
            else:
                body.writeline("physical = slot")
                body.writeline("remainder = tl.maximum(physical - backing_offset, 0)")
                body.writeline("inside = physical >= backing_offset")
                for stride, extent in reversed(dimensions):
                    body.writeline(
                        f"inside &= (remainder // ({fmt(stride)})) < ({fmt(extent)})"
                    )
                    body.writeline(f"remainder %= ({fmt(stride)})")
                body.writeline("hidden &= ~(inside & (remainder == 0))")
            body.writeline(
                f"raw_dst = {output}.to(tl.pointer_type(tl.uint{carrier_bytes * 8}))"
            )
            body.writeline(
                f"raw_src = backing.to(tl.pointer_type(tl.uint{carrier_bytes * 8}))"
            )
            for word in range(words):
                body.writeline(
                    f"index = (physical - backing_offset) * {words} + {word}"
                )
                body.writeline("v = tl.load(raw_src + index, hidden, other=0)")
                body.writeline("tl.store(raw_dst + index, v, hidden)")
            body.writeline("block += tl.num_programs(0)")


class RowScatterArgs(KernelArgs):
    def __init__(self, plan):
        super().__init__()
        self.plan = plan

    def python_argdefs(self):
        names, calls, signature, types = super().python_argdefs()
        if self.plan.preserve_input_storage:
            dtype = V.graph.get_dtype(self.plan.base.name)
            output = self.plan.output
            names.extend(
                [
                    ArgName("backing"),
                    ArgName("backing_count"),
                    ArgName("backing_offset"),
                ]
            )
            calls.extend(
                [
                    f"{self.plan.base.name}_orig",
                    f"{output}_storage_count",
                    f"{output}_storage_offset",
                ]
            )
            signature.extend(
                [
                    TensorArg("backing", self.plan.base.name, dtype),
                    SizeArg("backing_count", sympy.S.Zero),
                    SizeArg("backing_offset", sympy.S.Zero),
                ]
            )
            types.extend([dtype, int, int])
        return names, calls, signature, types


class RowScatterKernel(ComboKernel):
    def __init__(self, backend, plan):
        super().__init__(
            triton_kernel_cls=backend.kernel_type,
            enable_autotune=False,
            mixed_sizes=True,
        )
        self.plan = plan
        self.args = RowScatterArgs(plan)

    def customize_triton_meta(self, triton_meta, signature):
        if not self.plan.preserve_input_storage:
            return
        # Storage offsets and sizes can change on replay without shape guards.
        triton_meta["signature"].update(backing_count="i64", backing_offset="i64")
        exclusions = tuple(
            index
            for index, arg in enumerate(signature)
            if arg.name in ("backing", "backing_count", "backing_offset")
            or isinstance(arg, TensorArg)
            and arg.buffer == self.plan.output
        )
        triton_meta["configs"] = [
            config_of(
                signature,
                divisible_by_16_exclusions=exclusions,
                equal_to_1_exclusions=exclusions,
                pointer_range_override=(),
                skip_cpp_wrapper_input_tensor_alignment=True,
            )
        ]

    def codegen_additional_body(self):
        tail = IndentedBuffer()
        tail.writeline("# row-scatter: one source per tile")
        if self.plan.preserve_input_storage:

            def fmt(expr):
                expr = sympy.sympify(expr)
                substitutions = {
                    s: sympy.Symbol(self.args.size(s))
                    for s in sorted(expr.free_symbols, key=str)
                }
                with V.set_kernel_handler(self):
                    return texpr(expr.xreplace(substitutions))

            dtype = V.graph.get_dtype(self.plan.output)
            carrier_bytes = min(dtype.itemsize, 8)
            emit_backing_copy(
                self.plan,
                self.args.output(self.plan.output),
                1024,
                carrier_bytes,
                dtype.itemsize // carrier_bytes,
                tail,
                fmt,
            )
        return tail


def region_nodes(backend, plan):
    nodes = []
    output = V.graph.get_buffer(plan.output)
    if not isinstance(output, ir.Buffer):
        raise AssertionError("expected a tensor destination")
    output_layout = output.get_layout()
    regions = sorted(
        output_regions(plan),
        key=lambda region: V.graph.sizevars.optimization_hint(region[2]),
        reverse=True,
    )
    for start, extents, count, source in regions:

        def coordinates(index, extents=extents, start=start):
            result = [sympy.S.Zero] * len(extents)
            step = sympy.S.One
            for position, dim in enumerate(plan.order):
                result[dim] = (
                    FloorDiv(index[0], step)
                    if position == len(plan.order) - 1
                    else ModularIndexing(index[0], step, extents[dim])
                )
                step *= extents[dim]
            result[plan.axis] += start
            return result

        def inner_fn(index, source=source, coordinates=coordinates):
            return evaluate(source, dict(zip(plan.coords, coordinates(index))))

        data = ir.Scatter(
            device=plan.members[0].get_device(),
            dtype=V.graph.get_dtype(plan.output),
            inner_fn=inner_fn,
            ranges=[count],
            output_indexer=coordinates,
        )
        buffer = ir.ComputedBuffer(name=plan.output, layout=output_layout, data=data)
        buffer.origins = plan.members[0].node.origins
        nodes.append(SchedulerNode(backend.scheduler, buffer))
    return nodes


def build_kernel(backend, plan):
    kernel = RowScatterKernel(backend, plan)
    # The destination must stay fresh, and regions share its allocation.
    with config.patch(inplace_buffers=False):
        for node in region_nodes(backend, plan):
            features = backend._kernel_features_from_nodes([node])
            tiling = backend.select_tiling(
                features.node_schedule, features.numel, features.reduction_numel
            )
            subkernel = ComboKernel.create_triton_kernel(
                tiling, features, False, backend.kernel_type
            )
            backend.codegen_node_schedule_with_kernel(
                features.indexing_node_schedule, kernel.create_sub_kernel(subkernel)
            )
    return kernel


def codegen(backend, plan):
    scheduler = backend.scheduler
    if plan.preserve_input_storage:
        scheduler.row_scatter_storage_inputs.add(plan.base.name)
    kernel = build_kernel(backend, plan)
    source = kernel.codegen_kernel()
    with V.set_kernel_handler(kernel):
        for member in plan.members:
            if (
                member.node.get_name() == plan.output
                or member.get_outputs()[0].get_mutations()
            ):
                member.mark_run()
            else:
                V.graph.removed_buffers.add(member.node.get_name())
    if plan.preserve_input_storage:
        wrapper = V.graph.wrapper_code
        wrapper.add_import_once(
            "from torch._inductor.runtime.runtime_utils import prepare_row_scatter_storage"
        )
        output = plan.output
        wrapper.writeline(
            f"{output}, {output}_storage_count, {output}_storage_offset = prepare_row_scatter_storage({output}, {plan.base.name}_orig)"
        )
    name = backend.define_kernel(source, plan.members, kernel)
    backend.codegen_comment(plan.members, name)
    kernel.call_kernel(name)
    backend.free_buffers_in_scheduler()
