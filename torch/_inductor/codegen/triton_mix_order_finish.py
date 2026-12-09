"""Second stage of a mix-order reduction, as Inductor-generated Triton kernels.

A mix-order reduction kernel leaves one row of fp32 partials per split for each
reduced output, in a workspace laid out as [num_partials, nsplit, rnumel]. Each
output is the column reduction of its partials. One fixed-config kernel reduces
up to four outputs of the same reduction type, accumulating in fp32 and casting
on the store. With few columns and many splits, a first launch reduces row
chunks into an fp32 scratch so that enough programs run, and a second launch
finishes from those chunk rows.
"""

from __future__ import annotations

import dataclasses
from typing import Any, cast, TYPE_CHECKING

import sympy

import torch

from ..runtime.hints import DeviceProperties, TritonMeta
from ..runtime.runtime_utils import ceildiv, next_power_of_2
from ..utils import IndentedBuffer, Placeholder, triton_version_uses_attrs_dict
from ..virtualized import V
from .common import (
    ArgName,
    ConstexprArg,
    KernelArgType,
    SizeArg,
    TensorArg,
    WorkspaceArg,
    WorkspaceZeroMode,
)
from .triton_utils import (
    config_of,
    equal_1_arg_indices,
    signature_to_meta,
    triton_meta_device_props,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


MAX_OUTPUTS = 4
_XBLOCK = 8
_NUM_WARPS = 8


@dataclasses.dataclass
class MixOrderFinishLaunch:
    """
    One finish kernel launch. ``src_code`` defines a kernel named
    ``Placeholder.KERNEL_NAME``; ``call_args`` and ``arg_types`` follow its
    parameters. ``alloc`` is allocated before the launch and ``free`` released
    after it.
    """

    src_code: str
    call_args: list[str | sympy.Expr]
    arg_types: list[Any]
    triton_meta: TritonMeta
    inductor_meta: dict[str, Any]
    alloc: WorkspaceArg | None = None
    free: WorkspaceArg | None = None


def mix_order_finish_launches(
    ws: WorkspaceArg,
    groups: Sequence[tuple[str, Sequence[tuple[int, str]]]],
    nsplit: sympy.Expr,
    rnumel: sympy.Expr,
    hint: Callable[[sympy.Expr], int],
    with_imports: bool = True,
) -> list[MixOrderFinishLaunch]:
    """
    Launches that reduce the partials in ``ws`` into their outputs. ``groups``
    holds ``(reduction_type, [(partial index, output buffer name), ...])``;
    ``hint`` picks the launch shape, which doesn't affect the result.
    """
    num_sms = DeviceProperties.create(ws.device).multi_processor_count
    xprograms = ceildiv(hint(rnumel), _XBLOCK)
    nsplit_hint = hint(nsplit)
    # Few columns and many splits leave most SMs idle: reduce row chunks first.
    chunks = 1
    if 0 < xprograms < num_sms and nsplit_hint > 2048:
        chunks = min(ceildiv(2 * num_sms, xprograms), ceildiv(nsplit_hint, 512))
    # With a wave of column programs, a smaller row block keeps registers low
    # enough for several blocks per SM; with few columns, cover the rows in
    # fewer, wider iterations.
    max_rblock = 256 if xprograms >= num_sms else 1024

    def launch(
        src: WorkspaceArg,
        src_indices: list[int],
        outs: list[TensorArg] | WorkspaceArg,
        rows: sympy.Expr,
        row_chunks: int,
        reduction_type: str,
    ) -> MixOrderFinishLaunch:
        rows_per_program = ceildiv(hint(rows), row_chunks)
        rblock = min(next_power_of_2(max(rows_per_program, 1)), max_rblock)
        return _make_launch(
            src,
            src_indices,
            outs,
            rows,
            rnumel,
            row_chunks,
            reduction_type,
            {
                "XBLOCK": _XBLOCK,
                "YBLOCK": 1,
                "R0_BLOCK": rblock,
                "num_warps": _NUM_WARPS,
                "num_stages": 3,
            },
            with_imports,
        )

    launches = []
    for reduction_type, outputs in groups:
        if reduction_type not in ("sum", "prod"):
            raise AssertionError(f"unsupported mix-order reduction {reduction_type}")
        for start in range(0, len(outputs), MAX_OUTPUTS):
            group = list(outputs[start : start + MAX_OUTPUTS])
            indices = [idx for idx, _ in group]
            outs = [
                TensorArg(f"out_ptr{j}", name, V.graph.get_dtype(name))
                for j, (_, name) in enumerate(group)
            ]
            if chunks == 1:
                launches.append(launch(ws, indices, outs, nsplit, 1, reduction_type))
                continue
            scratch = WorkspaceArg(
                count=len(group) * chunks * rnumel,
                zero_mode=WorkspaceZeroMode.UNINITIALIZED,
                device=ws.device,
                outer_name=WorkspaceArg.unique_name(),
                dtype=torch.float32,
            )
            first = launch(ws, indices, scratch, nsplit, chunks, reduction_type)
            first.alloc = scratch
            second = launch(
                scratch,
                list(range(len(group))),
                outs,
                sympy.Integer(chunks),
                1,
                reduction_type,
            )
            second.free = scratch
            launches.append(first)
            launches.append(second)
    return launches


def _make_launch(
    src: WorkspaceArg,
    src_indices: list[int],
    outs: list[TensorArg] | WorkspaceArg,
    rows: sympy.Expr,
    rnumel: sympy.Expr,
    row_chunks: int,
    reduction_type: str,
    cfg: dict[str, int],
    with_imports: bool,
) -> MixOrderFinishLaunch:
    from .triton import TritonKernel

    to_scratch = isinstance(outs, WorkspaceArg)
    out_args: list[KernelArgType] = (
        [dataclasses.replace(outs, inner_name="out_ptr0")]
        if isinstance(outs, WorkspaceArg)
        else list(outs)
    )
    signature: list[KernelArgType] = [
        dataclasses.replace(src, inner_name="in_ptr0"),
        *out_args,
        SizeArg("r0_numel", rows),
        SizeArg("xnumel", rnumel),
        SizeArg("ynumel", sympy.Integer(row_chunks)),
    ]
    argdefs = [
        ArgName(arg.inner_name if isinstance(arg, WorkspaceArg) else arg.name)
        for arg in signature
    ]
    call_args: list[str | sympy.Expr] = []
    arg_types: list[Any] = []
    for arg in signature:
        if isinstance(arg, WorkspaceArg):
            call_args.append(arg.outer_name)
            arg_types.append(arg.dtype)
        elif isinstance(arg, TensorArg):
            call_args.append(arg.buffer)
            arg_types.append(arg.dtype)
        elif isinstance(arg, SizeArg):
            call_args.append(arg.expr)
            arg_types.append(type(arg.expr))
    for name in ("XBLOCK", "YBLOCK", "R0_BLOCK"):
        if triton_version_uses_attrs_dict():
            signature.append(ConstexprArg(name))
        argdefs.append(ArgName(name, is_constexpr=True))

    device = src.device
    triton_meta = cast(
        TritonMeta,
        {
            "signature": signature_to_meta(
                signature, size_dtype="tl.int32", argdefs=argdefs
            ),
            "device": triton_meta_device_props(device),
            "constants": {argdefs[i].name: 1 for i in equal_1_arg_indices(signature)},
            "configs": [config_of(signature)],
            **TritonKernel.triton_meta_common(),
            # The kernel has no grid-dependency wait, so it must not start
            # before the kernel that writes its partials finishes.
            "launch_pdl": False,
        },
    )
    inductor_meta: dict[str, Any] = {
        "grid_type": "Grid2D",
        "kernel_name": str(Placeholder.DESCRIPTIVE_NAME),
        "mutated_arg_names": [],
        "optimize_mem": V.graph.is_inference or V.graph.is_backward,
        "no_x_dim": False,
        "num_load": len(src_indices),
        "num_reduction": len(src_indices),
        **TritonKernel.inductor_meta_common(),
    }

    code = IndentedBuffer()
    if with_imports:
        code.splice(TritonKernel.gen_common_triton_imports())
        if driver_setup := TritonKernel.gen_driver_setup(device.type):
            code.splice(driver_setup)
    code.splice(
        f"""
        @triton_heuristics.fixed_config(
            config={cfg!r},
            filename=__file__,
            triton_meta={triton_meta!r},
            inductor_meta={inductor_meta!r},
        )
        @triton.jit
        """
    )
    code.writeline(
        f"def {Placeholder.KERNEL_NAME}({', '.join(a.full_name() for a in argdefs)}):"
    )
    is_prod = reduction_type == "prod"
    init = "1.0" if is_prod else "0.0"
    with code.indent():
        code.splice(
            """
            xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[None, :]
            xmask = xindex < xnumel
            # Grid axis 1 splits the rows into ynumel chunks, one output row each.
            yindex = tl.program_id(1)
            rows = (r0_numel + ynumel - 1) // ynumel
            r0_start = yindex * rows
            r0_end = tl.minimum(r0_start + rows, r0_numel)
            r0_base = tl.arange(0, R0_BLOCK)[:, None]
            """
        )
        for j, idx in enumerate(src_indices):
            code.writeline(f"acc{j} = tl.full([R0_BLOCK, XBLOCK], {init}, tl.float32)")
            # Partial idx starts idx * r0_numel rows into the source.
            offset = (
                f" + tl.full([], {idx}, tl.int64) * r0_numel * xnumel" if idx else ""
            )
            code.writeline(f"in_base{j} = in_ptr0{offset}")
        # Load all outputs' partials in the same row loop so their loads overlap,
        # and share the row/column offsets between them.
        code.writeline("for r0_offset in range(r0_start, r0_end, R0_BLOCK):")
        with code.indent():
            code.writeline("r0_index = r0_offset + r0_base")
            code.writeline("r0_mask = (r0_index < r0_end) & xmask")
            code.writeline("index = r0_index.to(tl.int64) * xnumel + xindex")
            for j in range(len(src_indices)):
                code.writeline(
                    f"tmp{j} = tl.load(in_base{j} + index, r0_mask, other={init})"
                )
                code.writeline(f"acc{j} = acc{j} {'*' if is_prod else '+'} tmp{j}")
        for j in range(len(src_indices)):
            reduced = (
                f"triton_helpers.prod(acc{j}, 0)" if is_prod else f"tl.sum(acc{j}, 0)"
            )
            if to_scratch:
                out_row = f"{j} * ynumel + yindex" if j else "yindex"
                ptr = f"out_ptr0 + (({out_row}).to(tl.int64) * xnumel + xindex)"
            else:
                ptr = f"out_ptr{j} + xindex"
            code.writeline(f"tl.store({ptr}, {reduced}[None, :], xmask)")
    return MixOrderFinishLaunch(
        code.getvalue(), call_args, arg_types, triton_meta, inductor_meta
    )
