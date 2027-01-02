"""
Bytecode that resumes a frame after a graph break: building the resume functions of the frame
stack, calling them, and restoring the block stack around the unsupported instruction. The
functions that take the translator as `self` are bound as methods of InstructionTranslatorBase.
"""

from __future__ import annotations

import logging
import sys
import weakref
from typing import cast, TYPE_CHECKING

import torch
from torch.utils.weak import WeakIdKeyDictionary

from . import config
from .bytecode_analysis import livevars_analysis
from .bytecode_transformation import (
    create_binary_slice,
    create_call_function,
    create_call_function_ex,
    create_copy,
    create_dup_top,
    create_instruction,
    create_jump_absolute,
    create_rot_n,
    create_swap,
    Instruction,
    is_jump_absolute,
    unique_id_unbound_in,
)
from .code_context import code_context
from .codegen import PyCodegen
from .output_graph import GraphCompileReason
from .resume_execution import ContinueExecutionCache
from .source import GlobalWeakRefSource, is_from_optimizer_source
from .utils import counters
from .variables.base import VariableTracker
from .variables.ctx_manager import ContextWrappingVariable
from .variables.lazy import LazyVariableTracker
from .variables.misc import UnknownVariable
from .variables.tensor import TensorVariable
from .variables.torch_function import TorchFunctionModeVariable


if TYPE_CHECKING:
    import types

    from .output_graph import StackLocalsMetadata
    from .symbolic_convert import InstructionTranslatorBase

log = logging.getLogger(__name__)


def _reconstruct_block_stack(
    tx: InstructionTranslatorBase, cg: PyCodegen, cleanup: list[Instruction]
) -> None:
    """Generates bytecode to restore the block stack for running the unsupported instruction
    in the compiled bytecode."""
    # Reconstruct the context variable CLASS in the block stack
    all_txes: list[InstructionTranslatorBase] = []
    cur_tx: InstructionTranslatorBase | None = tx
    while cur_tx is not None:
        all_txes.append(cur_tx)
        cur_tx = cur_tx.parent
    for tx in reversed(all_txes):
        for b in tx.block_stack:
            # Don't exit any modes we have entered --
            # output bytecode will push/pop the tf mode stack,
            # so we only need a try/except to pop on exception.
            if isinstance(b.with_context, TorchFunctionModeVariable):
                cg.extend_output(
                    b.resume_fn().try_except_torch_function_mode(
                        cg.code_options, cleanup
                    )
                )
                continue
            if b.with_context is None:
                raise AssertionError("expected b.with_context is not None to be true")
            if not isinstance(b.with_context, (ContextWrappingVariable)):
                raise AssertionError(
                    "expected isinstance(b.with_context, (ContextWrappingVariable)) to be true"
                )
            b.with_context.reconstruct_type(cg)
            cg.extend_output(b.resume_fn().try_finally(cg.code_options, cleanup))


def step_graph_break(
    self: InstructionTranslatorBase, continue_inst: Instruction
) -> None:
    # generate code from checkpoint
    if self.output.output_instructions:
        raise AssertionError("expected not self.output.output_instructions to be true")
    if self.current_speculation is None:
        raise AssertionError("expected self.current_speculation is not None to be true")
    # NOTE: adding an assert here since it seems like the only place
    # where we call step_graph_break right now is when the stack is empty,
    # so let's enforce that for now.
    if self.stack:
        raise AssertionError("expected not self.stack to be true")
    # NOTE: if we support non-empty self.stack in the future, the `stack_pops` argument
    # below should be set to the stack length to ensure that the stack is codegen'd
    # for the rest of the function.
    log.debug("step triggered compile")
    all_stack_locals_metadata = self.output.compile_subgraph(
        self,
        reason=GraphCompileReason("step_unsupported", [self.frame_summary()]),
    )
    # current frame state
    # cells,
    # [
    #   frame N locals,
    #   frame N-1 stack + locals,
    #   ...,
    #   frame 1 stack + locals,
    # ],
    if self.parent:
        from .eval_frame import skip_code

        # nested graph break
        if not config.nested_graph_breaks:
            raise AssertionError("expected config.nested_graph_breaks to be true")
        cg = PyCodegen(self.output.root_tx)

        # codegen cells and frame values only for frame N
        cg.extend_output(
            [
                *create_copy(2),
                cg.create_load_const(0),
                cg.create_binary_subscr(),
                create_instruction("BUILD_LIST", arg=1),
                *create_copy(2),
                cg.create_load_const(0),
                cg.create_binary_subscr(),
                create_instruction("BUILD_LIST", arg=1),
            ]
        )
        # No need to fix stack, since stack is assumed to be empty here.
        # Do NOT handle_inactive_ctx because we will be skipping this resume code.
        leaf_resume_code, leaf_resume_name = self.create_resume(
            0, continue_inst, all_stack_locals_metadata[0], [], cg, True, False
        )
        skip_code(leaf_resume_code)

        cleanup: list[Instruction] = []
        _reconstruct_block_stack(self.parent, cg, cleanup)

        # current frame state
        # cells,
        # [
        #   frame N locals,
        #   frame N-1 stack + locals,
        #   ...,
        #   frame 1 stack + locals,
        # ], [frame N cells], [frame N locals],
        self.codegen_call_resume([leaf_resume_code], [leaf_resume_name], cg)

        cg.extend_output(cleanup)

        # current frame state
        # cells,
        # [
        #   frame N locals,
        #   frame N-1 stack + locals,
        #   ...,
        #   frame 1 stack + locals,
        # ], leaf_resume result

        # pop frame N cells and locals
        cg.extend_output(
            [
                *create_copy(2),
                cg.create_load_const(0),
                create_instruction("DELETE_SUBSCR"),
                *create_copy(3),
                cg.create_load_const(0),
                create_instruction("DELETE_SUBSCR"),
            ]
        )

        # current frame state
        # cells, frame_values, leaf_resume result
        # extract frame N-1 stack
        num_stack = all_stack_locals_metadata[1].num_stack
        cg.extend_output(
            [
                *create_copy(2),
                cg.create_load_const(0),
                cg.create_binary_subscr(),
                *create_binary_slice(0, num_stack),
            ]
        )

        # current frame state
        # cells, frame_values, leaf_resume result, frame N-1 stack
        # add the leaf_resume result to frame N-1 stack
        cg.extend_output(
            [
                *create_swap(2),
                *cg.create_list_append(),
            ]
        )
        self.parent.push(UnknownVariable())
        all_stack_locals_metadata[1].num_stack += 1

        # current frame state
        # cells, frame_values, frame N-1 stack + leaf_resume result
        # remove frame N-1 stack from frame_values
        if num_stack > 0:
            cg.extend_output(
                # frame_values[0] = frame_values[0][num_stack:]
                [
                    *create_copy(2),
                    cg.create_load_const(0),
                    cg.create_binary_subscr(),
                    *create_binary_slice(num_stack, None),
                    *create_copy(3),
                    cg.create_load_const(0),
                    create_instruction("STORE_SUBSCR"),
                ]
            )

        # current frame state
        # cells, frame_values, frame N-1 stack + leaf_resume result
        # unpack the stack (need to unpack twice since UNPACK_SEQUENCE unpacks in reverse order)
        cg.extend_output(
            [
                create_instruction("UNPACK_SEQUENCE", arg=num_stack + 1),
                create_instruction("BUILD_LIST", arg=num_stack + 1),
                create_instruction("UNPACK_SEQUENCE", arg=num_stack + 1),
            ]
        )

        # call the remaining resume functions
        # current frame state
        # [frame N-1 cells, ..., frame 1 cells],
        # [
        #   frame N-1 locals,
        #   frame N-2 stack + locals,
        #   ...,
        #   frame 1 stack + locals,
        # ], *(frame N-1 stack), leaf_resume result
        self.output.add_output_instructions(
            cg.get_instructions()
            + self.parent.create_call_resume_at(
                self.parent.next_instruction, all_stack_locals_metadata[1:]
            )
        )
    else:
        # NOTE: if WithExitFunctionVariable is reconstructed here, then the generated bytecode will be wrong.
        # However, we don't expect this to happen since WithExitFunctionVariable can only be present on the stack,
        # which must be empty in step graph breaks.
        # If we do decide to support step graph breaks with WithExitFunctionVariable in the future, we should
        # either call a skipped resume function as in the nested step graph break case, or reconstruct the
        # proper context manager object from the class (like what we used to do historically in variables/ctx_manager.py).

        # pop cells
        self.output.add_output_instructions(
            [
                *create_swap(2),
                create_instruction("POP_TOP"),
            ]
        )
        # load locals from frame values
        cg = PyCodegen(self.output.root_tx)
        self.output.add_output_instructions(
            [
                cg.create_load_const(-1),
                cg.create_binary_subscr(),
            ]
        )
        for local, idx in all_stack_locals_metadata[-1].locals_names.items():
            self.output.add_output_instructions(
                [
                    create_dup_top(),
                    cg.create_load_const(idx),
                    cg.create_binary_subscr(),
                    cg.create_store(local),
                ]
            )
        self.output.add_output_instructions(
            [
                create_instruction("POP_TOP"),
                create_jump_absolute(continue_inst),
                *self.instructions,
            ]
        )


def create_resume(
    self: InstructionTranslatorBase,
    idx: int,
    resume_inst: Instruction,
    meta: StackLocalsMetadata,
    resume_codes: list[types.CodeType],
    cg: PyCodegen,
    is_leaf: bool,
    handle_inactive_ctx: bool,
) -> tuple[types.CodeType, str]:
    """
    Creates the resume function for the frame corresponding to `self`.

    Expects the TOS to be:
        [frame N cells, ..., frame 1 cells],
        [
            frame N stack + locals,
            ...,
            frame 1 stack + locals
        ]

    Some additional codegen may happen to prepare the frame stack + locals values for the generated resume function:
    - inactive context variables in the stack and locals will be replaced by their types
    - if the frame is a leaf frame, prune dead locals

    Regardless of codegen, the stack will be left in the same state as before.

    Args:
        - idx: depth of this frame: 0 corresponds to the leaf frame (frame N), N-1 to the root frame (frame 1).
        - resume_inst: the instruction that this frame should resume at
        - meta: metadata for this frame returned from OutputGraph.compile_subgraph
        - resume_codes: nested resume code objects generated from previous create_resume calls.
        - cg: codegen object to output to
        - is_leaf: True if `self` corresponds to the leaf frame.
        - handle_inactive_ctx: If True, handles inactive context variables as described above. This is necessary
            iff the resume function is traced
    """
    # Handle inactive context variables.
    # The resume function assumes that context variables are the class, NOT the object.
    # e.g. torch.set_grad_enabled(True) will be reconstructed as torch.set_grad_enabled
    # NOTE: if the unsupported instruction modifies the inactive context variable, it may
    # result in silent incorrectness!
    if handle_inactive_ctx:
        for (j, _), j_orig in zip(meta.stack_ctx_args, meta.stack_ctx_idxes_orig):
            # Replace the stack var with the context class
            ctx = cast(ContextWrappingVariable, self.stack[j_orig])
            # frames[idx][j] = reconstructed_ctx
            cg.append_output(create_dup_top())
            ctx.reconstruct_type(cg)
            cg.extend_output(
                [
                    *create_swap(2),
                    cg.create_load_const(idx),
                    cg.create_binary_subscr(),
                    cg.create_load_const(j),
                    create_instruction("STORE_SUBSCR"),
                ]
            )

        for name, _ in meta.locals_ctx_args:
            # Replace the local with the context class
            ctx = cast(ContextWrappingVariable, self.symbolic_locals[name])
            # frames[idx][meta.num_stack +meta.locals_names[name]] = reconstructed_ctx
            cg.append_output(create_dup_top())
            ctx.reconstruct_type(cg)
            cg.extend_output(
                [
                    *create_swap(2),
                    cg.create_load_const(idx),
                    cg.create_binary_subscr(),
                    cg.create_load_const(meta.num_stack + meta.locals_names[name]),
                    create_instruction("STORE_SUBSCR"),
                ]
            )

    # If the resume instruction is a jump absolute, then resume
    # at the target instead. This handles the case where we
    # graph break again in a nested function before jump-resuming
    # this frame.
    if is_jump_absolute(resume_inst):
        if not resume_inst.target:
            raise AssertionError("expected resume_inst.target to be true")
        resume_inst = resume_inst.target

    # The name is skipped forward here rather than inside
    # install_global_unsafe, which cannot hand a substitute back to callers
    # that use the name they passed for more than the install: this one bakes
    # it into the resume function itself and records it on the package.
    resume_prefix = f"__resume_at_{resume_inst.offset}"
    resume_name = unique_id_unbound_in(resume_prefix, self.output.global_scope)

    # More locals may have been pruned in the current/leaf frame
    # after the unsupported instruction (e.g. branch).
    # There should not be any pruning in the other frames since
    # the current instruction there should be a CALL.
    if is_leaf:
        reads = livevars_analysis(self.instructions, resume_inst)
        # inspect.signature() renames ".N" to "implicitN" for comprehension
        # iterator variables. Build a mapping to emit the bytecode name
        # (.0) in argnames so the resume function's co_varnames matches
        # the bytecode instructions.
        implicit_to_bytecode: dict[str, str] = {}
        for name in self.f_code.co_varnames:
            if name.startswith("."):
                implicit_to_bytecode[name.replace(".", "implicit")] = name
        all_argnames = tuple(
            implicit_to_bytecode.get(k, k)
            for k in self.symbolic_locals
            if implicit_to_bytecode.get(k, k) in reads
            and k not in self.cell_and_freevars()
        )
        argnames_null_set = {
            implicit_to_bytecode.get(k, k) for k in meta.locals_null_keys
        }
        argnames = tuple(k for k in all_argnames if k not in argnames_null_set)
        argnames_null = tuple(k for k in all_argnames if k in argnames_null_set)

        # codegen filter for current frame's locals
        # current stack state: frames
        cg.extend_output(
            [
                create_dup_top(),
                cg.create_load_const(idx),
                cg.create_binary_subscr(),
                create_dup_top(),
            ]
        )
        bytecode_to_implicit = {v: k for k, v in implicit_to_bytecode.items()}
        for arg in argnames:
            # current stack state: frames, frames[i], *(prev locals), frames[i]
            locals_key = bytecode_to_implicit.get(arg, arg)
            cg.extend_output(
                [
                    create_dup_top(),
                    cg.create_load_const(
                        meta.num_stack + meta.locals_names[locals_key]
                    ),
                    cg.create_binary_subscr(),
                    *create_swap(2),
                ],
            )
        # current stack state: frames, frames[i], *(frame i live locals), frames[i]
        cg.extend_output(
            [
                create_instruction("POP_TOP"),
                create_instruction("BUILD_LIST", arg=len(argnames)),
                *create_swap(2),
                # frames, frames i live locals, frames[i]
                *create_binary_slice(meta.num_stack, None, True),
                # frames[i][num_stack:] = frame i live locals
            ]
        )
        # current stack state: frames
    else:
        argnames = tuple(meta.locals_names.keys())
        argnames_null = tuple(meta.locals_null_keys)

    if sys.version_info < (3, 12):
        if len(argnames_null) != 0:
            raise AssertionError("variables should not be NULL in < 3.12")

    # compile_subgraph did not codegen any NULLs,
    # so we should not count NullVariables
    stack_len = len(self.stack) - len(meta.stack_null_idxes)

    if self.current_instruction.offset is None:
        raise AssertionError(
            "expected self.current_instruction.offset is not None to be true"
        )
    new_code: types.CodeType = ContinueExecutionCache.lookup(
        self.f_code,
        self.lineno,
        self.current_instruction.offset,
        resume_inst.offset,
        # pyre: ignore[missing-attribute]
        tuple(b.target.offset for b in self.block_stack),
        stack_len,
        argnames,
        argnames_null,
        tuple(b.resume_fn() for b in self.block_stack),
        handle_inactive_ctx,
        tuple(meta.stack_ctx_args),
        tuple(meta.locals_ctx_args),
        tuple(meta.stack_null_idxes),
        tuple(resume_codes),
        not self.current_instruction_push,
    )

    # Add original GraphModule context to the resume function to handle
    # the case of a graph break while tracing a GraphModule
    orig_graphmodule_maybe = code_context.get_context(self.f_code).get(
        "orig_graphmodule", lambda: None
    )()
    if orig_graphmodule_maybe is not None:
        code_context.get_context(new_code)["orig_graphmodule"] = weakref.ref(
            orig_graphmodule_maybe
        )

    if self.output.optimizer_tensors:
        inherited = code_context.get_context(self.f_code).get("optimizer_tensors")
        carried = inherited.copy() if inherited is not None else WeakIdKeyDictionary()

        def record_optimizer_tensor(var: VariableTracker) -> None:
            source = var.source
            if source is None or not (
                is_from_optimizer_source(source)
                or isinstance(source, GlobalWeakRefSource)
            ):
                return
            if isinstance(var, LazyVariableTracker) and not var.is_realized():
                value = var.peek_value()
                if not isinstance(value, torch.Tensor):
                    # An unrealized optimizer container can hold marked tensors.
                    carried.update(self.output.optimizer_tensors)
                    return
            elif isinstance(var, TensorVariable) and var.proxy.node.op == "get_attr":
                target = var.proxy.node.target
                value = (
                    self.output.nn_modules.get(target)
                    if isinstance(target, str)
                    else None
                )
            else:
                return
            if (
                isinstance(value, torch.Tensor)
                and value in self.output.optimizer_tensors
            ):
                carried[value] = None

        # The resume code reconstructs these live values. An ordinary input
        # that happens to alias an optimizer tensor does not carry ownership.
        VariableTracker.visit(
            record_optimizer_tensor,
            (
                self.stack,
                self.post_prune_cell_and_freevars,
                [
                    self.symbolic_locals.get(
                        bytecode_to_implicit.get(name, name) if is_leaf else name
                    )
                    for name in argnames
                ],
            ),
            side_effects=self.output.side_effects,
        )
        if carried:
            ctx = code_context.get_context(new_code)
            if "optimizer_tensors" in ctx:
                ctx["optimizer_tensors"].update(carried)
            else:
                ctx["optimizer_tensors"] = carried

    # add resume function to the global scope
    self.output.install_resume_function_global(resume_name, new_code, self.f_globals)
    if self.package is not None:
        # The global scope the name was just installed in is the root frame's.
        scope_module = self.output.root_tx.f_globals["__name__"]
        self.package.add_resume_function(
            new_code, self.f_globals["__name__"], resume_name, scope_module
        )

    counters["resumes"][new_code.co_name] += 1

    return new_code, resume_name


def codegen_call_resume(
    resume_codes: list[types.CodeType], resume_names: list[str], cg: PyCodegen
) -> None:
    """
    Calls the provided resume functions.

    Expects the TOS to be in the state:
        [frame N cells, ..., frame 1 cells],
        [
            frame N stack + locals,
            frame N-1 stack + locals,
            ...,
            frame 1 stack + locals
        ]

    Pops the cells and frame values, leaving the result of calling the resume functions on TOS.

    Args:
        - resume_codes: list of resume function code objects to call
        - resume_names: list of the corresponding names of the resume functions
        - cg: PyCodegen object to output instructions to
    """
    # NOTE: We will load cells as we load resume functions

    # load resume functions except the root's
    cg.extend_output(create_copy(2))
    for i, (name, code) in enumerate(zip(resume_names, resume_codes)):
        if i == len(resume_names) - 1:
            break
        # stack: cells, frames, *(resume 1, ...), cells
        if code.co_freevars:
            cg.extend_output(
                [
                    create_dup_top(),
                    cg.create_load_const(i),
                    cg.create_binary_subscr(),
                ]
            )
            # Call the factory function (stored under resume_name) to
            # create the resume function with correct globals and closure.
            cg.extend_output(
                [
                    cg.create_load_global(name, add=True),
                    *create_swap(2),
                    *create_call_function(1, push_null=True),
                ]
            )
        else:
            cg.extend_output(cg.load_function_name(name, False, 0))
        cg.extend_output(create_swap(2))
    cg.extend_output(
        [
            create_instruction("POP_TOP"),
            create_instruction("BUILD_LIST", arg=len(resume_codes) - 1),
        ]
    )

    # stack: cells, frames, [resume 1, ..., resume N - 1]
    # load root resume function
    cg.extend_output(create_swap(3))
    if resume_codes[-1].co_freevars:
        cg.extend_output(
            [
                cg.create_load_const(-1),
                cg.create_binary_subscr(),
            ]
        )
        # Call the factory function to create the resume function with
        # correct globals and closure.
        cg.extend_output(
            [
                cg.create_load_global(resume_names[-1], add=True),
                *create_swap(2),
                *create_call_function(1, push_null=True),
            ]
        )
        cg.extend_output(
            [
                *create_rot_n(3),
            ]
        )
    else:
        cg.extend_output(
            [
                create_instruction("POP_TOP"),
                *cg.load_function_name(resume_names[-1], False),
                *create_rot_n(3),
            ]
        )

    # resume 1, [resume N, ..., resume 2], frames

    # load top level-frame; final stack state should be:
    # first resume function (+ NULL),
    # [
    #     [resume N, ..., resume 2],
    #     [
    #         frame N stack + locals,
    #         ...,
    #         frame 2 stack + locals,
    #     ], *(frame 1 stack + locals)
    # ]
    cg.extend_output(
        [
            create_dup_top(),
            create_dup_top(),
            # frames, frames, frames
            cg.create_load_const(-1),
            cg.create_binary_subscr(),
            # frames, frames, frames[-1]
            *create_swap(2),
            # frames, frames[-1], frames
            cg.create_load_const(-1),
            create_instruction("DELETE_SUBSCR"),
        ]
    )

    # TOS: resume 1, remaining resumes, frames (popped), frame 1 stack + locals
    cg.extend_output(
        [
            *create_rot_n(3),
            create_instruction("BUILD_LIST", arg=2),
            *create_swap(2),
            # [resumes, frames (popped)], frame 1 stack + locals
            create_instruction("LIST_EXTEND", arg=1),
        ]
    )

    # TOS: resume 1, [remaining resumes, frames, *(frame 1 stack + locals)]
    cg.extend_output(create_call_function_ex(False, True))


def codegen_return_with_pops(inst: Instruction, num_stack: int) -> list[Instruction]:
    """
    Debug CPython expects the stack to be empty after the return.
    Calling compile_subgraph will push cells and frame values to TOS.
    This function will pop those 2 values from the stack before actually returning.

    Expects the stack to be:
        cells, frame values, current frame stack (0 or 1 values)

    Pops cells and frame values, leaving the current frame stack as TOS.
    A return instruction is included.
    """
    insts = []
    # NOTE: Debug CPython expects the stack to be empty after the return.
    # Expect the current stack to be in the state
    # cells, frame values, current frame stack (0 or 1 values)
    if not (num_stack <= 1):
        raise AssertionError("expected num_stack <= 1 to be true")
    if num_stack == 1:
        insts.extend(create_swap(3))
    return_inst = (
        create_instruction("RETURN_VALUE")
        if inst.opname == "RETURN_VALUE"
        else create_instruction("RETURN_CONST", argval=inst.argval)
    )
    insts.extend(
        [create_instruction("POP_TOP"), create_instruction("POP_TOP"), return_inst]
    )
    return insts
