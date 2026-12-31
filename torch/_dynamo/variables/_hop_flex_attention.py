"""Dynamo's variables for flex_attention, its backward and flex_gemm."""

from collections.abc import Sequence
from typing import Any, cast, TYPE_CHECKING

import torch
from torch._higher_order_ops.flex_gemm import FLEX_GEMM_OP_ALIASES
from torch.fx.graph_module import GraphModule
from torch.fx.proxy import Proxy
from torch.utils import _pytree as pytree

from .. import graph_break_hints
from ..exc import unimplemented, Unsupported
from ..guards import strip_local_scope
from ..source import DictGetItemSource
from ..utils import proxy_args_kwargs, set_example_value, specialize_symnode
from .base import VariableTracker
from .constant import ConstantVariable
from .dicts import ConstDictVariable
from .higher_order_ops import (
    _call_function_with_auto_output_flattening,
    _check_supported_callable_arg,
    discard_graph_changes,
    make_attr,
    speculate_subgraph,
    TorchHigherOrderOperatorVariable,
    WrapHigherOrderVariable,
)
from .lists import ListVariable
from .nn_module import UnspecializedNNModuleVariable
from .tuples import TupleVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class FlexAttentionHigherOrderVariable(TorchHigherOrderOperatorVariable):
    _HOP_NAME = "torch.ops.higher_order.flex_attention"

    @staticmethod
    def normalize_to_args(
        args: list[VariableTracker], kwargs: dict[str, VariableTracker]
    ) -> list[VariableTracker]:
        # input signature is (query, key, value, score_mod, block_mask, *other_buffers),
        # block_mask is a tuple, and we don't want to flatten it.
        # only flatten kwargs into lists
        flat_kwargs = pytree.tree_flatten(kwargs)[0]

        # Combine the flattened lists
        all_args = args + flat_kwargs
        return all_args

    def create_wrapped_node(
        self,
        tx: "InstructionTranslatorBase",
        query: VariableTracker,
        fn: VariableTracker,
        fn_name: str,
    ) -> tuple[Proxy, tuple[Proxy, ...]]:
        from .._trace_wrapped_higher_order_op import TransformGetItemToIndex

        def create_scalar() -> VariableTracker:
            return query.call_method(
                tx,
                "new_empty",
                [
                    VariableTracker.build(tx, []),
                ],
                {
                    "dtype": VariableTracker.build(tx, torch.int32),
                },
            )

        with discard_graph_changes(tx):
            bhmn = [create_scalar() for _ in range(4)]
            if fn_name == "score_mod":
                scores_require_grad: bool = query.requires_grad  # type: ignore[attr-defined]
                score = query.call_method(
                    tx,
                    "new_empty",
                    [
                        VariableTracker.build(tx, []),
                    ],
                    {"requires_grad": VariableTracker.build(tx, scores_require_grad)},
                )
                new_args = [score, *bhmn]
            else:
                if fn_name != "mask_fn":
                    raise AssertionError("Illegal function name: " + fn_name)
                new_args = [*bhmn]

        with TransformGetItemToIndex():
            (
                (_body_output, _body_spec),
                body_graph,
                body_lifted_freevars,
            ) = speculate_subgraph(
                tx,
                fn,
                new_args,
                {},  # expect only args no kwargs for now
                description=f"{self._HOP_NAME}: {fn_name}",
                source_target=self.value,
                set_subgraph_inputs="flatten_manual",
                supports_aliasing=(fn_name == "score_mod"),
                supports_input_input_aliasing=(fn_name == "mask_fn"),
            )

        body_name = tx.output.install_subgraph(
            fn_name,
            torch.fx.GraphModule(tx.output.nn_modules, body_graph),
        )

        body_node = make_attr(tx, body_name)

        # It is possible that the score-mod function captures some free variables that are not
        # passed in as arguments. In this case, we need to lift them, which is handled by speculate_subgraph.
        # We then need to create proxies for this + the inputs.

        lifted_args = tuple(arg for arg in body_lifted_freevars)

        proxy_args = (body_node, lifted_args)

        return proxy_args

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        kwargs = dict(kwargs)
        out_dtype = kwargs.pop("out_dtype", ConstantVariable.create(None))
        (
            query,
            key,
            value,
            score_mod,
            block_mask,
            scale,
            kernel_options,
        ) = self.normalize_to_args(list(args), kwargs)

        score_mod_node, score_mod_lifted_args = self.create_wrapped_node(
            tx, query, score_mod, "score_mod"
        )
        mask_fn = block_mask.items[-1]  # type: ignore[attr-defined]
        if mask_fn.is_python_constant() and mask_fn.as_python_constant() is None:
            mask_fn = VariableTracker.build(
                tx,
                torch.nn.attention.flex_attention.noop_mask,
                source=mask_fn.source,
            )
        mask_fn_node, mask_fn_lifted_args = self.create_wrapped_node(
            tx, query, mask_fn, "mask_fn"
        )

        proxied_args = [
            query,
            key,
            value,
            TupleVariable(block_mask.items[:-1], source=block_mask.source),  # type: ignore[attr-defined]
            scale,
            kernel_options,
        ]

        # Store the invocation as a call
        # Norm_kwargs contains the score_function and we don't want to proxy this because
        # Proxying user defined functions is not supported.
        inp_args, inp_kwargs = proxy_args_kwargs(proxied_args, {"out_dtype": out_dtype})

        # Compose the ordered HOO args:
        # - inp_args: [query, key, value, block_mask, scale, kernel_options]
        # - subgraph node: [score_mod, mask_fn_node]
        # - lifted args from tracing subgraph: [score_mod_other_buffers, mask_fn_other_buffers]
        _, _, _, inp_arg_block_mask, inp_arg_scale, inp_arg_kernel_options = inp_args
        block_mask = tuple(inp_arg_block_mask + (mask_fn_node,))
        with torch.fx.experimental.proxy_tensor.set_original_aten_op(self.value):
            proxy = wrap_fx_proxy(
                tx=tx,
                proxy=tx.output.create_proxy(
                    "call_function",
                    self.value,
                    args=inp_args[:3]
                    + (
                        score_mod_node,
                        block_mask,
                        inp_arg_scale,
                        inp_arg_kernel_options,
                        score_mod_lifted_args,
                        mask_fn_lifted_args,
                    ),
                    kwargs=inp_kwargs,
                ),
                example_value=None,
            )
        return proxy


class FlexAttentionBackwardHighOrderVariable(TorchHigherOrderOperatorVariable):
    _HOP_NAME = "torch.ops.higher_order.flex_attention_backward"

    @staticmethod
    def _uses_pretraced_graphs(
        fw_graph: VariableTracker, joint_graph: VariableTracker
    ) -> bool:
        return not joint_graph.is_constant_none() or isinstance(
            fw_graph, UnspecializedNNModuleVariable
        )

    def proxy_submod(
        self, tx: "InstructionTranslatorBase", arg: UnspecializedNNModuleVariable
    ) -> Proxy:
        if not arg.source:  # type: ignore[attr-defined]
            raise AssertionError("arg.source must be set")
        if not isinstance(arg.source.base, DictGetItemSource):  # type: ignore[attr-defined]
            raise AssertionError("arg.source.base must be a DictGetItemSource")
        submod_name = tx.output.install_subgraph(arg.source.base.index, arg.value)  # type: ignore[arg-type]
        p_submod = make_attr(tx, submod_name)
        set_example_value(p_submod.node, arg.value)
        return p_submod

    def to_proxy(self, tx: "InstructionTranslatorBase", arg: VariableTracker) -> Any:
        if isinstance(arg, UnspecializedNNModuleVariable):
            return self.proxy_submod(tx, arg)
        elif isinstance(arg, (ListVariable, TupleVariable)):
            return arg.python_type()(
                self.to_proxy(tx, nested_arg) for nested_arg in arg.items
            )
        else:
            return arg.as_proxy()

    def create_wrapped_node(
        self,
        tx: "InstructionTranslatorBase",
        query: VariableTracker,
        fn: VariableTracker,
        fn_name: str,
        other_buffers: list[VariableTracker],
    ) -> tuple[Proxy, tuple[Proxy, ...], torch.fx.GraphModule]:
        from .._trace_wrapped_higher_order_op import TransformGetItemToIndex

        def create_scalar() -> VariableTracker:
            return query.call_method(
                tx,
                "new_empty",
                [VariableTracker.build(tx, [])],
                {"dtype": VariableTracker.build(tx, torch.int32)},
            )

        with discard_graph_changes(tx):
            bhmn = [create_scalar() for _ in range(4)]
            if fn_name == "score_mod":
                scores_require_grad: bool = query.requires_grad  # type: ignore[attr-defined]
                score = query.call_method(
                    tx,
                    "new_empty",
                    [VariableTracker.build(tx, [])],
                    {"requires_grad": VariableTracker.build(tx, scores_require_grad)},
                )
                new_args = [score, *bhmn, *other_buffers]
            else:
                if fn_name != "mask_fn":
                    raise AssertionError("Illegal function name: " + fn_name)
                new_args = [*bhmn, *other_buffers]

        with TransformGetItemToIndex():
            (
                (_body_output, _body_spec),
                body_graph,
                body_lifted_freevars,
            ) = speculate_subgraph(
                tx,
                fn,
                new_args,
                {},
                description=f"{self._HOP_NAME}: {fn_name}",
                source_target=self.value,
                set_subgraph_inputs="flatten_manual",
                supports_aliasing=(fn_name == "score_mod"),
                supports_input_input_aliasing=(fn_name == "mask_fn"),
            )

        gm = torch.fx.GraphModule(tx.output.nn_modules, body_graph)
        body_name = tx.output.install_subgraph(fn_name, gm)
        return make_attr(tx, body_name), tuple(body_lifted_freevars), gm

    @staticmethod
    def _buffer_example_value(buffer: VariableTracker) -> Any:
        proxy = buffer.as_proxy()
        if isinstance(proxy, Proxy):
            return proxy.node.meta["example_value"]
        return proxy

    def _derive_joint_graph(
        self,
        tx: "InstructionTranslatorBase",
        query: VariableTracker,
        fw_graph_gm: torch.fx.GraphModule,
        score_mod_other_buffers: TupleVariable,
        fw_graph_lifted_args: tuple[Proxy, ...],
    ) -> Proxy:
        from torch._higher_order_ops.flex_attention import create_fw_bw_graph

        query_example = query.as_proxy().node.meta["example_value"]
        example_vals = (
            query_example.new_zeros((), requires_grad=True),
            query_example.new_zeros((), dtype=torch.int),
            query_example.new_zeros((), dtype=torch.int),
            query_example.new_zeros((), dtype=torch.int),
            query_example.new_zeros((), dtype=torch.int),
        )
        all_buffer_examples = tuple(
            self._buffer_example_value(buf) for buf in score_mod_other_buffers.items
        ) + tuple(buf.node.meta["example_value"] for buf in fw_graph_lifted_args)

        _, joint_gm = create_fw_bw_graph(fw_graph_gm, example_vals, all_buffer_examples)
        joint_gm = cast(GraphModule, joint_gm)

        submod_name = tx.output.install_subgraph("joint_graph", joint_gm)
        p_submod = make_attr(tx, submod_name)
        set_example_value(p_submod.node, joint_gm)
        return p_submod

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if len(args) != 14:
            return self._call_function_fallback(tx, args, kwargs)
        grad_dtype = kwargs.get("grad_dtype", ConstantVariable.create(None))

        (
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            grad_logsumexp,
            fw_graph,
            joint_graph,
            block_mask,
            scale,
            kernel_options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        ) = args

        if (
            not isinstance(block_mask, TupleVariable)
            or not isinstance(score_mod_other_buffers, TupleVariable)
            or not isinstance(mask_mod_other_buffers, TupleVariable)
            or len(block_mask.items) < 1
        ):
            return self._call_function_fallback(tx, args, kwargs)

        if self._uses_pretraced_graphs(fw_graph, joint_graph):
            return self._call_function_fallback(tx, args, kwargs)

        fw_graph_node, fw_graph_lifted_args, fw_graph_gm = self.create_wrapped_node(
            tx, query, fw_graph, "score_mod", score_mod_other_buffers.items
        )

        joint_graph_node = self._derive_joint_graph(
            tx,
            query,
            fw_graph_gm,
            score_mod_other_buffers,
            fw_graph_lifted_args,
        )

        mask_fn = block_mask.items[-1]
        if mask_fn.is_python_constant() and mask_fn.as_python_constant() is None:
            mask_fn = VariableTracker.build(
                tx,
                torch.nn.attention.flex_attention.noop_mask,
                source=mask_fn.source,
            )
        mask_fn_node, mask_fn_lifted_args, _ = self.create_wrapped_node(
            tx, query, mask_fn, "mask_fn", mask_mod_other_buffers.items
        )

        proxied_args = [
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            grad_logsumexp,
            TupleVariable(block_mask.items[:-1], source=block_mask.source),
            scale,
            kernel_options,
        ]
        inp_args, inp_kwargs = proxy_args_kwargs(
            proxied_args, {"grad_dtype": grad_dtype}
        )
        proxied_score_mod_other_buffers = tuple(
            self.to_proxy(tx, arg) for arg in score_mod_other_buffers.items
        )
        proxied_mask_mod_other_buffers = tuple(
            self.to_proxy(tx, arg) for arg in mask_mod_other_buffers.items
        )

        (
            inp_q,
            inp_k,
            inp_v,
            inp_out,
            inp_lse,
            inp_grad_out,
            inp_grad_lse,
            inp_block_mask,
            inp_scale,
            inp_kernel_options,
        ) = inp_args

        block_mask_proxy = tuple(inp_block_mask + (mask_fn_node,))

        with torch.fx.experimental.proxy_tensor.set_original_aten_op(self.value):
            return wrap_fx_proxy(
                tx=tx,
                proxy=tx.output.create_proxy(
                    "call_function",
                    self.value,
                    args=(
                        inp_q,
                        inp_k,
                        inp_v,
                        inp_out,
                        inp_lse,
                        inp_grad_out,
                        inp_grad_lse,
                        fw_graph_node,
                        joint_graph_node,
                        block_mask_proxy,
                        inp_scale,
                        inp_kernel_options,
                        proxied_score_mod_other_buffers + fw_graph_lifted_args,
                        proxied_mask_mod_other_buffers + mask_fn_lifted_args,
                    ),
                    kwargs=inp_kwargs,
                ),
                example_value=None,
            )

    def _call_function_fallback(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        p_args, p_kwargs = None, None
        try:
            p_args = tuple(self.to_proxy(tx, arg) for arg in args)
            p_kwargs = {key: self.to_proxy(tx, arg) for key, arg in kwargs.items()}
        except (NotImplementedError, Unsupported) as err:
            joint_graph = args[8] if len(args) > 8 else kwargs.get("joint_graph")
            # Users can't act on this warning when compiled autograd makes the call
            if (
                joint_graph is not None
                and not joint_graph.is_constant_none()
                and not torch._dynamo.compiled_autograd.in_compiled_autograd_region
            ):
                torch._dynamo.utils.warn_once(
                    "torch.compile graph-breaks on flex_attention_backward with a precomputed joint_graph "
                    "and runs it eagerly with an unfused implementation that materializes the full scores "
                    "matrix. Pass None positionally for joint_graph, with all 14 positional arguments "
                    "(including the trailing buffer tuples), so torch.compile can derive the joint graph "
                    "(and, with the inductor backend, generate a fused kernel)."
                )
            unimplemented(
                gb_type="failed to handle argument for FlexAttentionBackward HOP",
                context=f"args: {args}, kwargs: {kwargs}",
                explanation="Missing Dynamo support for FlexAttentionBackward HOP argument.",
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
                from_exc=err,
            )
        return wrap_fx_proxy(
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_function",
                self.value,
                args=p_args,
                kwargs=p_kwargs,
            ),
            example_value=None,
        )


def _guard_flex_gemm_constant(vt: VariableTracker) -> Any:
    """Specialize static metadata and guard nested option key sets."""
    vt = vt.realize()
    if isinstance(vt, ConstDictVariable):
        name = strip_local_scope(vt.source.name) if vt.source else "dict"
        option_role = (
            "a nested option mapping"
            if isinstance(vt.source, DictGetItemSource)
            else "the FlexGEMM kernel_options mapping"
        )
        vt.install_dict_keys_match_guard(
            recompile_hint=(
                f"`{name}` ({option_role}) became static "
                "kernel-option metadata while tracing, including option names in "
                "nested dictionaries. A newly added option name would otherwise "
                "be omitted from the specialization. Keep the same option keys, "
                "including nested option keys."
            )
        )
        return {
            key.vt.as_python_constant(): _guard_flex_gemm_constant(value)
            for key, value in vt.items.items()
        }
    return specialize_symnode(vt).as_python_constant()


class FlexGemmHigherOrderVariable(WrapHigherOrderVariable):
    _HOP_NAME = "torch.ops.higher_order.flex_gemm"
    _ALLOW_FALLBACK_TO_EAGER = False
    supports_input_mutation = True
    supports_aliasing = True

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: Sequence[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if kwargs:
            unimplemented(
                gb_type="flex_gemm: unexpected kwargs",
                context=f"args: {args}, kwargs: {kwargs}",
                explanation="flex_gemm internal HOP expects positional args only.",
                hints=[*graph_break_hints.USER_ERROR],
            )

        if (
            len(args) != 5
            or not isinstance(args[2], (ListVariable, TupleVariable))
            or not isinstance(args[3], ConstDictVariable)
            or not isinstance(args[4], ConstDictVariable)
        ):
            unimplemented(
                gb_type="flex_gemm: improper args/kwargs",
                context=f"args: {args}, kwargs: {kwargs}",
                explanation=(
                    "flex_gemm expects 5 positional arguments: "
                    "gemm_op, body_fn, args, kwargs, kernel_options. args is "
                    "expected to be list/tuple and kwargs/kernel_options are "
                    "expected to be dicts."
                ),
                hints=[*graph_break_hints.USER_ERROR],
            )

        _check_supported_callable_arg(tx, args[1], "body_fn")
        operands = args[2].unpack_var_sequence(tx)
        # Numeric options can be symbolic under dynamic=True, but are static
        # HOP metadata. Guard key sets too so newly added options recompile.
        fn_kwargs = _guard_flex_gemm_constant(args[3])
        kernel_options = _guard_flex_gemm_constant(args[4])
        if self._HOP_NAME is None:
            raise AssertionError("_HOP_NAME must be set")
        (
            p_args,
            _,
            example_value,
            body_r,
            _,
            _,
            body_graph_output_vts,
            _,
        ) = self.create_wrapped_node(
            tx,
            args[1],
            operands,
            {},
            self._HOP_NAME,
            subgraph_name="flex_gemm_body",
        )

        body_node = p_args[0]
        gemm_op = args[0].as_python_constant()
        p_args = (
            FLEX_GEMM_OP_ALIASES.get(gemm_op, gemm_op),
            body_node,
            tuple(p_args[1:]),
            fn_kwargs,
            kernel_options,
        )

        return cast(
            VariableTracker,
            _call_function_with_auto_output_flattening(
                tx,
                self.value,
                p_args,
                {},
                example_value,
                body_r,
                body_graph_output_vts,
            ),
        )
