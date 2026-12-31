"""
The speculation log, which lets Dynamo restart the tracing of a frame and stop at the
instruction where a graph break happened in the previous attempt.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from . import exc


if TYPE_CHECKING:
    from torch._guards import Guard

    from .bytecode_transformation import Instruction
    from .output_graph import GraphCompileReason
    from .source import Source
    from .symbolic_convert import InstructionTranslatorBase


@dataclasses.dataclass(slots=True)
class SpeculationEntry:
    filename: str
    lineno: int
    instruction_pointer: int
    inst: Instruction  # for debugging only
    _failed: bool = False
    # TX error_on_graph_break setting at the time of failure
    error_on_graph_break: bool | None = None
    reason: GraphCompileReason | None = None
    reconstruction_guards: frozenset[Guard] = frozenset()

    def fail_and_restart_analysis(self, tx: InstructionTranslatorBase) -> None:
        """
        Start tracing of the current frame over again, and don't take this branch.
        """
        self._failed = True
        self.error_on_graph_break = tx.error_on_graph_break
        self.reconstruction_guards = tx.output.reconstruction_guards
        if self.reason is not None:
            restart_reason = self.reason.reason
        else:
            restart_reason = "Unknown fail_and_restart_analysis"
        raise exc.SpeculationRestartAnalysis(restart_reason=restart_reason)

    def failed(self, tx: InstructionTranslatorBase) -> bool:
        if self._failed:
            if self.error_on_graph_break is None:
                raise AssertionError(
                    "expected self.error_on_graph_break is not None to be true"
                )
            tx.error_on_graph_break = self.error_on_graph_break
            if self.reconstruction_guards:
                tx.output.reconstruction_guards |= self.reconstruction_guards
            return True
        return False


@dataclasses.dataclass
class SpeculationLog:
    """
    SpeculationLog replaces the prior copy_graphstate/restore_graphstate
    checkpointing.  Rather than saving/restoring state, we restart the
    dynamo conversion process over from the beginning -- but when we
    hit the start of the speculation that failed, we instead generate
    a graph break.
    """

    entries: list[SpeculationEntry] = dataclasses.field(default_factory=list)
    index: int = 0
    # If True, graph break at autograd.grad instead of tracing it.
    # Set when we detect that autograd.grad consumed grad_fns that are returned.
    graph_break_on_autograd_grad: bool = False
    # Names of output tensors whose grad_fns were consumed by autograd.grad.
    autograd_grad_leaked_tensors: list[str] = dataclasses.field(default_factory=list)
    # If True, graph break at requires_grad_() on source-less intermediates
    # instead of tracing it. Set when we detect that such an intermediate
    # leaks as a graph output with requires_grad=True.
    graph_break_on_requires_grad_: bool = False
    # An empty dict indicates recovery from a bytecode reconstruction failure.
    reconstruction_inputs: dict[Source, exc.InputRealizationFailure] | None = None

    def restart(self) -> None:
        self.index = 0

    def clear(self) -> None:
        self.entries.clear()
        self.index = 0
        self.reconstruction_inputs = None

    def next(
        self, filename: str, lineno: int, instruction_pointer: int, inst: Instruction
    ) -> SpeculationEntry:
        """
        Lookup or create a SpeculationEntry() that is shared across
        RestartAnalysis calls.  Args are used only for debug checks.
        """
        if len(self.entries) == self.index:
            entry = SpeculationEntry(filename, lineno, instruction_pointer, inst)
            self.entries.append(entry)
            # Preserve the equality check for str subclasses used as filenames.
            if type(filename) is str:
                self.index += 1
                return entry
        entry = self.entries[self.index]
        if not (
            entry.instruction_pointer == instruction_pointer
            and entry.filename == filename
            and entry.lineno == lineno
        ):
            prev_entry_msg = ""
            if self.index != 0:
                prev_entry = self.entries[self.index - 1]
                prev_entry_msg = (
                    f"Previous instruction: {prev_entry.filename}:{prev_entry.lineno}"
                    f"({prev_entry.inst.opname} @ {prev_entry.instruction_pointer})\n"
                )
            raise SpeculationLogDivergence(
                f"""
SpeculationLog diverged at index {self.index} (log had {len(self.entries)} entries):
- Expected: {entry.filename}:{entry.lineno} ({entry.inst.opname} at ip={entry.instruction_pointer})
- Actual: {filename}:{lineno} ({inst.opname} at ip={instruction_pointer})
{prev_entry_msg}
There are two usual reasons why this may have occurred:
- When Dynamo analysis restarted, the second run took a different path than
  the first.  If this occurred, the previous instruction is the critical instruction that
  behaved differently.
- Speculation entries are only added under certain conditions (as seen in
  step()), e.g., there must exist operators in the graph; those conditions may
  have changed on restart.

If this divergence was intentional, clear the speculation log before restarting (do NOT
do this for graph breaks, you will infinite loop).

Otherwise, please submit a bug report, ideally including the contents of TORCH_LOGS=+dynamo
"""
            )
        self.index += 1
        return entry


class SpeculationLogDivergence(AssertionError):
    pass
