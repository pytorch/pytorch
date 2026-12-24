"""Triton code generation for row-chained kernels.

See Note [Row-chained kernels] in torch/_inductor/row_chain.py.
"""

from __future__ import annotations

from typing import Any, cast, TYPE_CHECKING

import sympy

from .. import config
from ..row_chain import member_kernel_inputs
from ..runtime.hints import TritonMeta
from ..runtime.runtime_utils import next_power_of_2
from ..scheduler import NopKernelSchedulerNode
from ..utils import Placeholder, triton_version_uses_attrs_dict
from ..virtualized import V
from .common import ArgName, ConstexprArg, IndentedBuffer, SizeArg
from .triton import reduction_order_module_default, TritonKernel
from .triton_combo_kernel import ComboKernel
from .triton_utils import (
    config_of,
    equal_1_arg_indices,
    signature_to_meta,
    triton_meta_device_props,
)


if TYPE_CHECKING:
    from ..row_chain import RowChainPlan, RowChainSchedulerNode
    from .simd import SIMDScheduling
    from .simd_kernel_features import SIMDKernelFeatures


class RowChainKernel(ComboKernel):
    """One kernel that runs the member kernels of a row chain in order.

    Every program owns XBLOCK rows. Member i's body is the body of its own
    kernel, with XBLOCK replaced by XBLOCK_i = XBLOCK * m_i and the program id
    shared, so it covers exactly the program's rows.
    """

    def __init__(
        self, triton_kernel_cls: type[TritonKernel], plan: RowChainPlan
    ) -> None:
        super().__init__(triton_kernel_cls, enable_autotune=True)
        self.plan = plan

    def create_member_kernel(
        self,
        tiling: dict[str, sympy.Expr],
        features: SIMDKernelFeatures,
        tiling_scores: dict[str, sympy.Expr] | None,
    ) -> TritonKernel:
        kwargs: dict[str, Any] = dict(
            pid_cache={"tl.program_id(0)": "pid_offset"},
            # Each member covers its rows with its own XBLOCK_i, so keep masks.
            optimize_mask=False,
            is_combo_kernel=True,
            override_persistent_reduction=features.is_reduction(),
            override_cooperative_reduction=False,
            override_tensor_descriptor=False,
            override_host_side_tma=False,
            tiling_scores=tiling_scores,
        )
        self.triton_kernel_cls.apply_feature_required_overrides(features, kwargs)
        return self.create_sub_kernel(
            self.triton_kernel_cls(tiling, features=features, **kwargs)
        )

    def codegen_kernel(self, name: str | None = None) -> str:
        """Return the Triton source of the row-chained kernel.

        The module holds the members' shared helper functions and one
        ``@triton.jit`` kernel whose program covers XBLOCK rows: the signature
        (members' buffers plus ``xnumel``/``r0_numel``), the persistent row
        heuristics, and the members' bodies in chain order, separated by the
        planned ``tl.debug_barrier()`` calls.

        Args:
            name: Kernel name; the kernel-name placeholder when None.
        """
        code = IndentedBuffer()
        code.splice(self.triton_kernel_cls.gen_common_triton_imports())
        if any(sub.inside_reduction for sub in self.sub_kernels):
            reduction_order_module_default(code)
        for helper in self.helper_functions:
            code.writeline("")
            code.splice(helper)

        # 1. Signature: the members' buffers, then the grid size (rows) and the
        #    row width, which only the launcher and autotuner read.
        argdefs, _, signature, _ = self.args.python_argdefs()
        for arg_name, value in (
            ("xnumel", self.plan.rows),
            ("r0_numel", self.plan.row_width),
        ):
            signature.append(SizeArg(arg_name, sympy.Integer(value)))
            argdefs.append(ArgName(arg_name))
        if triton_version_uses_attrs_dict():
            signature.append(ConstexprArg("XBLOCK"))
        argdefs.append(ArgName("XBLOCK", is_constexpr=True))
        size_dtype = (
            "tl.int32"
            if all(sub.index_dtype == "tl.int32" for sub in self.sub_kernels)
            else "tl.int64"
        )
        triton_meta: TritonMeta = cast(
            TritonMeta,
            {
                "signature": signature_to_meta(
                    signature, size_dtype=size_dtype, argdefs=argdefs
                ),
                "device": triton_meta_device_props(
                    V.graph.get_current_device_or_throw()
                ),
                "constants": {},
                **TritonKernel.triton_meta_common(),
            },
        )
        # Triton specializes integer args equal to 1 (see TritonKernel.codegen_kernel).
        for arg_num in equal_1_arg_indices(signature):
            triton_meta["constants"][signature[arg_num].name] = 1  # type: ignore[index,union-attr]
        triton_meta["configs"] = [
            config_of(
                signature,
                pointer_range_override=(
                    ()
                    if any(k.pointer_range_override() == () for k in self.sub_kernels)
                    else None
                ),
                skip_cpp_wrapper_input_tensor_alignment=True,
            )
        ]
        sub_metas = [sub.inductor_meta_per_kernel() for sub in self.sub_kernels]
        inductor_meta: dict[str, Any] = {
            "grid_type": "Grid1D",
            "rank": 1,
            "kernel_name": str(Placeholder.DESCRIPTIVE_NAME),
            "mutated_arg_names": self.get_mutated_args_sub_kernels(),
            "optimize_mem": V.graph.is_inference or V.graph.is_backward,
            "no_x_dim": False,
            "num_load": sum(m["num_load"] for m in sub_metas),
            "num_store": sum(m["num_store"] for m in sub_metas),
            "num_reduction": sum(m["num_reduction"] for m in sub_metas),
            **self.triton_kernel_cls.inductor_meta_common(),
        }
        if any(m.get("asserts_need_real_inputs") for m in sub_metas):
            inductor_meta["asserts_need_real_inputs"] = True
        self.triton_meta = triton_meta
        self.inductor_meta = inductor_meta

        # 2. Heuristics: the chain is a persistent row kernel whose row is the
        #    widest member row; every member reduces or maps along that row. It
        #    is an inner reduction only if some member reduces.
        size_hints = {
            "x": next_power_of_2(self.plan.rows),
            "r0_": self.plan.row_width,
        }
        reduction_hint = (
            "INNER"
            if any(sub.features.is_reduction() for sub in self.sub_kernels)
            else "DEFAULT"
        )
        code.splice(
            f"""
                @triton_heuristics.persistent_reduction(
                    size_hints={size_hints!r},
                    reduction_hint=ReductionHint.{reduction_hint},
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r}
                )
                @triton.jit
            """
        )
        kernel_name = name or str(Placeholder.KERNEL_NAME)
        code.writeline(
            f"def {kernel_name}({', '.join(a.full_name() for a in argdefs)}):"
        )
        # 3. Body: the members in order, each over XBLOCK_i = XBLOCK * m_i of its
        #    own x elements, with a CTA barrier where planned.
        with code.indent():
            code.writeline("pid_offset = tl.program_id(0)")
            for num, (sub_kernel, multiplicity, barrier) in enumerate(
                zip(self.sub_kernels, self.plan.multiplicities, self.plan.barriers)
            ):
                if barrier:
                    code.writeline("tl.debug_barrier()")
                setup = IndentedBuffer()
                sub_setup = self.codegen_static_numels_sub_kernel(
                    setup, sub_kernel, num
                )
                setup.writeline(f"XBLOCK_{num}: tl.constexpr = XBLOCK * {multiplicity}")
                sub_kernel.codegen_prologue(sub_kernel.body)
                sub_kernel.codegen_body()
                sub_kernel._filter_pdl(sub_kernel.body)
                code.splice(setup)
                for old, new in sub_kernel.args.aliases():
                    code.writeline(f"{old} = {new}")
                code.splice(sub_kernel._named_constant_defs)
                code.splice(
                    self.uniquify_block_sizes(
                        sub_kernel.body,
                        num,
                        ["XBLOCK", "RBLOCK", *sub_setup.uniquify_block_sizes],
                    )
                )
        return code.getvalue()

    def call_kernel(self, name: str, node: Any = None) -> None:
        _, call_args, _, arg_types = self.args.python_argdefs()
        for value in (self.plan.rows, self.plan.row_width):
            call_args.append(sympy.Integer(value))
            arg_types.append(sympy.Integer)
        V.graph.wrapper_code.generate_kernel_call(
            name,
            call_args,
            triton=True,
            arg_types=arg_types,
            triton_meta=self.triton_meta,
            inductor_meta=self.inductor_meta,
        )


def codegen_row_chain(scheduling: SIMDScheduling, node: RowChainSchedulerNode) -> None:
    """Generate and launch the kernel of a row chain node."""
    plan = node.plan
    kernel = RowChainKernel(scheduling.kernel_type, plan)
    members = iter(plan.members)
    # See Note [Row-chained kernels]: no in-place buffer reuse inside a chain.
    with config.patch(inplace_buffers=False):
        for chain_node in node.chain_nodes:
            if isinstance(chain_node, NopKernelSchedulerNode):
                chain_node.mark_run()
                continue
            member = next(members)
            if member.node is not chain_node:
                raise AssertionError("row chain members out of order")
            if any(
                sn.get_name() in node.scheduler.removed_ops
                for sn in chain_node.get_nodes()
            ):
                raise AssertionError(f"row chain member {chain_node} lost ops")
            node_schedule, features, tiling, tiling_scores = member_kernel_inputs(
                scheduling,
                chain_node,
                sympy.Integer(member.numel),
                sympy.Integer(member.rnumel),
            )
            sub_kernel = kernel.create_member_kernel(tiling, features, tiling_scores)
            scheduling.process_kernel(sub_kernel, node_schedule)

    src_code = kernel.codegen_kernel()
    kernel_name = scheduling.define_kernel(src_code, node.snodes, kernel)
    scheduling.codegen_comment(node.snodes, kernel_name)
    with V.graph.wrapper_code.kernel_profile_scope(kernel_name, node.snodes):
        kernel.call_kernel(kernel_name)
    scheduling.free_buffers_in_scheduler()
