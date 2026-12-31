"""
Rewrites calls to torch.distributed collectives into their traceable
counterparts in torch.distributed._functional_collectives.
"""

import inspect
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import torch
from torch._guards import Source

from .. import config, graph_break_hints, variables
from .._fuse_batch_p2p_waits import _fuse_batch_p2p_waits
from ..exc import unimplemented
from ..source import AttrSource
from .base import VariableTracker
from .functions import UserFunctionVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


def _traceable_collective_remaps() -> dict[Any, Any]:
    # We can't rely on importing from distributed, since it's not always built
    if torch.distributed.is_available():
        from torch.distributed._functional_collectives import (
            traceable_collective_remaps,
        )

        return traceable_collective_remaps
    return {}


def _traceable_collectives_source(
    tx: "InstructionTranslatorBase", fn: Callable[..., Any]
) -> AttrSource:
    if not torch.distributed.is_available():
        raise AssertionError("Illegal invocation.")
    if fn not in _traceable_collective_remaps().values():
        raise AssertionError(f"{fn} is not a traceable collective remap")

    inner_name = fn.__name__
    path_source = tx.import_source("torch.distributed._functional_collectives")
    return AttrSource(path_source, inner_name)


class CollectiveFunctionRewriteVariable(UserFunctionVariable):
    """
    Some of the torch.distributed.* collective APIs are possible to rewrite to 'traceable' collectives.

    This class provides both a way to check if a function is remappable, and perform the remapping.

    In the case that a function is 'remappable' but only for some combinations of call-time arguments,
    we check the args at `call_function` time and fall back to graph-breaking if needed.  This is no worse
    than status-quo as we currently graph-break on all distributed.* collectives.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        replacement_var: UserFunctionVariable,
        **kwargs: Any,
    ) -> None:
        super().__init__(fn, **kwargs)  # type: ignore[arg-type]
        if not isinstance(replacement_var, UserFunctionVariable):
            raise AssertionError(
                f"replacement_var must be a UserFunctionVariable, got {type(replacement_var)}"
            )
        self.replacement_var = replacement_var

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase",
        old_fn: Callable[..., Any],
        source: Source,
        **options: Any,
    ) -> "CollectiveFunctionRewriteVariable":
        from .builder import VariableBuilder

        new_fn, new_source = CollectiveFunctionRewriteVariable.rewrite(tx, old_fn)
        return CollectiveFunctionRewriteVariable(
            old_fn,
            replacement_var=VariableBuilder.create_internal_user_function(
                new_fn, source=new_source, **options
            ),
            source=source,
            **options,
        )

    @staticmethod
    def can_rewrite(variable: Any) -> bool:
        return (
            inspect.isfunction(variable) and variable in _traceable_collective_remaps()
        )

    @staticmethod
    def rewrite(
        tx: "InstructionTranslatorBase", fn: Callable[..., Any]
    ) -> tuple[Any, AttrSource]:
        new_fn = _traceable_collective_remaps()[fn]
        return new_fn, _traceable_collectives_source(tx, new_fn)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # call_function must check any unsupported arguments and graph-break.
        # It's safe to assume args/kwargs from orig_fn map 1:1 to args/kwargs of remapped_fn,
        # since that's the contract for putting a mapping in `traceable_collective_remaps`
        import torch.distributed as dist
        from torch.distributed._functional_collectives import (
            _ASYNC_OP_REMAP_ERROR,
            REDUCE_OP_TO_STR,
        )

        # Merge args into kwargs so positional and keyword args
        # can be processed the same way.
        signature = inspect.signature(self.fn)
        kwargs = dict(signature.bind(*args, **kwargs).arguments)
        args = []

        if "async_op" in kwargs and kwargs["async_op"].as_python_constant():
            unimplemented(
                gb_type="async_op=True for distributed collectives",
                context=f"{self.fn}, {args=}, {kwargs=}",
                explanation=_ASYNC_OP_REMAP_ERROR,
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        if self.fn == dist.batch_isend_irecv:
            if not config.enable_p2p_compilation:
                unimplemented(
                    gb_type="P2P compilation disabled for batch_isend_irecv",
                    context=f"{self.fn}",
                    explanation="P2P compilation is disabled.",
                    hints=[
                        "Set TORCHDYNAMO_ENABLE_P2P_COMPILATION=1 to enable.",
                    ],
                )

            return self._call_batch_isend_irecv(tx, kwargs)

        if self.fn in (dist.isend, dist.irecv):
            if not config.enable_p2p_compilation:
                unimplemented(
                    gb_type="P2P compilation disabled for isend/irecv",
                    context=f"{self.fn}",
                    explanation="P2P compilation is disabled.",
                    hints=[
                        "Set TORCHDYNAMO_ENABLE_P2P_COMPILATION=1 to enable.",
                    ],
                )

            return self.replacement_var.call_function(tx, args, kwargs)

        if self.fn in (
            dist.all_reduce,
            dist.reduce_scatter,
            dist.reduce_scatter_single,
            dist.reduce_scatter_tensor,
            # pyrefly: ignore [deprecated]
            dist._reduce_scatter_base,
        ):
            reduce_op_var = kwargs.get("op")
            reduce_op = (
                reduce_op_var.value  # type: ignore[attr-defined]
                if reduce_op_var is not None
                else signature.parameters["op"].default
            )
            if reduce_op not in REDUCE_OP_TO_STR:
                raise ValueError(f"Unsupported all_reduce op: {reduce_op}")
            kwargs["op"] = VariableTracker.build(tx, REDUCE_OP_TO_STR[reduce_op])
        return self.replacement_var.call_function(tx, args, kwargs)

    def _call_batch_isend_irecv(
        self,
        tx: "InstructionTranslatorBase",
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Calls batch_p2p_ops with the fields of each P2POp as one list each.
        import torch.distributed as dist

        p2p_ops = kwargs["p2p_op_list"]
        if not isinstance(p2p_ops, variables.ListVariable):
            raise torch._dynamo.exc.InternalTorchDynamoError("`P2POp` used incorrectly")

        ops: list[VariableTracker] = list()
        peers = list()
        tags = list()
        tensors = list()
        group_var: VariableTracker | None = None

        for item in p2p_ops.items:
            if item.python_type() is not dist.P2POp:
                raise torch._dynamo.exc.InternalTorchDynamoError(
                    "`P2POp` used incorrectly"
                )

            op_var = item.tp_getattro_impl(tx, "op")
            if op_var.is_python_constant():
                op = op_var.as_python_constant()
                if op not in (dist.isend, dist.irecv):
                    raise torch._dynamo.exc.InternalTorchDynamoError(
                        f"unexpected P2POp op {op}"
                    )
                op_var = variables.ConstantVariable.create(op.__name__)
            elif hasattr(op_var, "get_name"):
                op_var = variables.ConstantVariable.create(op_var.get_name())
            else:
                raise torch._dynamo.exc.InternalTorchDynamoError(
                    f"unexpected P2POp op variable {op_var}"
                )

            ops.append(op_var)
            tensors.append(item.tp_getattro_impl(tx, "tensor"))
            # batch_p2p_ops expects a group-local rank, which is what
            # P2POp.group_peer provides.
            peers.append(item.tp_getattro_impl(tx, "group_peer"))
            tags.append(item.tp_getattro_impl(tx, "tag"))
            if group_var is None:
                group_var = item.tp_getattro_impl(tx, "group")

        if group_var is None:
            raise AssertionError("group_var must be set from P2POp items")
        new_args: list[VariableTracker] = []
        new_kwargs: dict[str, VariableTracker] = {
            "op_list": variables.ListVariable(ops),
            "peer_list": variables.ListVariable(peers),
            "tag_list": variables.ListVariable(tags),
            "tensors": variables.ListVariable(tensors),
            "group_name": group_var,
        }
        result = self.replacement_var.call_function(tx, new_args, new_kwargs)
        if _fuse_batch_p2p_waits not in tx.output.register_finalizer_fns:
            tx.output.add_graph_finalizer(_fuse_batch_p2p_waits)
        return result
