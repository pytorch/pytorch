"""
Metadata of the FX nodes that Dynamo creates: which user code, module and function
a node comes from. Each SubgraphTracer owns a NodeMetadataRecorder, which annotates
every node the tracer creates and holds the state that this needs.
"""

from __future__ import annotations

import linecache
import sys
import traceback
from typing import Any, TYPE_CHECKING

import torch
import torch._logging
from torch import fx
from torch.fx.experimental.symbolic_shapes import uninteresting_files

from ._source_range_format import get_instruction_source_311
from .code_context import code_context
from .exc import unimplemented
from .utils import LazyString


if TYPE_CHECKING:
    from types import CodeType

    from torch.fx.node import Target

    from .symbolic_convert import InstructionTranslatorBase

trace_call_log = torch._logging.getArtifactLogger(__name__, "trace_call")


class NodeMetadataRecorder:
    def __init__(
        self,
        graph: fx.Graph,
        parent: NodeMetadataRecorder | None,
        source_target: Target | None,
    ) -> None:
        self.parent = parent
        self.source_target = source_target
        self.prev_inst = None
        self.stack_trace_cache: dict[tuple[tuple[object, ...], ...], str] = {}

        self._cur_code: CodeType | None = None
        self._orig_gm_meta: list[Any] | None = None
        self._orig_gm_lineno_map: dict[int, int | None] | None = None
        self._orig_gm_firstlineno: int | None = None
        # Each SubgraphTracer is associated with a source target, which indicates
        # which operator this subgraph is attached to. We compute a source_fn_stack
        # based on the source target. For the root tracer, it's set to [].
        # This is useful for debugging and transforming the exported graph.
        if self.parent is None:
            self.source_fn_stack: list[Any] = []
        elif source_target is None:
            self.source_fn_stack = self.parent.source_fn_stack[:]
        else:
            self.source_fn_stack = self.parent.source_fn_stack + [
                (graph._target_to_str(source_target), source_target)
            ]

    def record(
        self, tx: InstructionTranslatorBase, node: fx.Node, kind: str, target: Any
    ) -> None:
        if kind in ("call_function", "call_method", "call_module"):
            self._log_trace_call(tx, node)
        self._find_original_meta(tx)
        self._record_module_and_function(tx, node, kind, target)
        self.copy_original_meta(tx, node)
        if "stack_trace" not in node.meta:
            node.stack_trace = self._format_stack_trace(tx)

    # log detailed location of line of code
    def _log_trace_call(self, tx: InstructionTranslatorBase, node: fx.Node) -> None:
        cur_inst = tx.current_instruction
        if (
            cur_inst is not self.prev_inst
            and cur_inst.positions is not None
            and cur_inst.positions.lineno is not None
        ):
            tx_code = tx.f_code
            get_header = tx.get_line_of_code_header

            def get_trace_call_log_str() -> str:
                header = get_header(lineno=cur_inst.positions.lineno)
                line = get_instruction_source_311(tx_code, cur_inst).rstrip()
                return f"TRACE FX call {node.name} from {header}\n{line}"

            trace_call_log.debug("%s", LazyString(get_trace_call_log_str))
            self.prev_inst = cur_inst

    # update reference to original meta if we're tracing a new code object
    def _find_original_meta(self, tx: InstructionTranslatorBase) -> None:
        if tx.f_code is not self._cur_code:
            orig_graphmodule_maybe = code_context.get_context(tx.f_code).get(
                "orig_graphmodule", lambda: None
            )()
            if isinstance(orig_graphmodule_maybe, torch.fx.GraphModule):
                self._orig_gm_meta = [
                    nd.meta for nd in orig_graphmodule_maybe.graph.nodes
                ]
                self._orig_gm_lineno_map = orig_graphmodule_maybe._lineno_map
                self._orig_gm_firstlineno = (
                    orig_graphmodule_maybe.forward.__code__.co_firstlineno
                )
            else:
                self._orig_gm_meta = None
                self._orig_gm_lineno_map = None
                self._orig_gm_firstlineno = None
            self._cur_code = tx.f_code

    def _record_module_and_function(
        self, tx: InstructionTranslatorBase, node: fx.Node, kind: str, target: Any
    ) -> None:
        nn_module_stack = tx.nn_module_stack
        if nn_module_stack:
            node.meta["nn_module_stack"] = nn_module_stack.copy()

        if kind in {"call_function", "call_method"}:
            stack = (node.name, target)
            if nn_module_stack:
                # Current codebase assumes that the nn_module_stack has the
                # builtin modules in the stack.
                current_nn_module = list(node.meta["nn_module_stack"].values())[-1][1]
                if current_nn_module.__module__.startswith(
                    ("torch.nn.modules", "torch.ao.")
                ) and not current_nn_module.__module__.startswith(
                    "torch.nn.modules.container"
                ):
                    stack = (node.name, current_nn_module)

            node.meta["source_fn_stack"] = self.source_fn_stack + [stack]
        elif kind == "call_module":
            if self.parent is not None:
                unimplemented(
                    gb_type="Invoking an nn.Module inside a higher order operator",
                    context=f"Higher order op name: {self.source_target}",
                    explanation="This is not supported.",
                    hints=[],
                )
            # For modules we store the class
            node.meta["source_fn_stack"] = self.source_fn_stack + [
                (
                    node.name,
                    next(
                        ty
                        for k, (_, ty) in node.meta["nn_module_stack"].items()
                        if k.split("@")[0] == target
                    ),
                )
            ]

    # preserve original meta if it is available
    def copy_original_meta(self, tx: InstructionTranslatorBase, node: fx.Node) -> None:
        if (
            self._orig_gm_meta
            and self._orig_gm_lineno_map
            and self._orig_gm_firstlineno
        ):
            lineno = tx.current_instruction.starts_line
            node_idx = None
            if lineno is not None:
                node_idx = self._orig_gm_lineno_map.get(
                    lineno - self._orig_gm_firstlineno, None
                )
            if node_idx is not None:
                meta = self._orig_gm_meta[node_idx]
                for field in fx.proxy._COPY_META_FIELDS:
                    if field in meta:
                        node.meta[field] = meta[field]
                if "stack_trace" in meta:
                    node.meta["stack_trace"] = meta["stack_trace"]

    def _format_stack_trace(self, tx: InstructionTranslatorBase | None) -> str:
        frame_summaries: list[traceback.FrameSummary] = []
        while tx:
            # Avoid frame summaries from inside the torch/nn/modules. This ensures that we keep the stack trace of
            # the user code.
            if not tx.is_co_filename_from_nn_modules():
                frame_summaries.append(tx.frame_summary())
            tx = getattr(tx, "parent", None)

        skipped_files = uninteresting_files()
        filtered_frame_summaries = [
            frame for frame in frame_summaries if frame.filename not in skipped_files
        ]

        # Reverse the frame_summaries, such that the innermost frame is at the last
        filtered_frame_summaries.reverse()

        frame_keys = []
        for frame in filtered_frame_summaries:
            end_lineno = getattr(frame, "end_lineno", None)
            start_lineno = frame.lineno
            if start_lineno is None:
                source_lines = ()
            else:
                # Traceback formats multiline source spans starting in Python 3.13.
                last_source_line = (
                    end_lineno
                    if sys.version_info >= (3, 13) and end_lineno is not None
                    else start_lineno
                )
                source_lines = tuple(
                    linecache.getline(frame.filename, lineno)
                    for lineno in range(start_lineno, last_source_line + 1)
                )
            frame_keys.append(
                (
                    frame.filename,
                    frame.lineno,
                    frame.name,
                    end_lineno,
                    getattr(frame, "colno", None),
                    getattr(frame, "end_colno", None),
                    source_lines,
                )
            )
        cache_key = tuple(frame_keys)
        stack_trace = self.stack_trace_cache.get(cache_key)
        if stack_trace is None:
            # official from_list stub doesn't have new-style type
            msgs = traceback.StackSummary.from_list(filtered_frame_summaries).format()
            stack_trace = "".join(msgs)
            self.stack_trace_cache[cache_key] = stack_trace
        return stack_trace
