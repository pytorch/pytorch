"""
This module provides utilities for generating Python bytecode in PyTorch's Dynamo system.
It includes functionality for:
- Constructing bytecode sequences for Python operations
- Managing stack operations and variable tracking
- Handling graph outputs and their conversions
- Supporting different Python versions (3.11+, 3.12+, 3.13+)
- Converting high-level operations to low-level bytecode instructions
- Managing constant loading and attribute access
- Supporting function creation and closure handling
"""

import collections
import dataclasses
import re
import sys
import types
from collections import Counter, deque
from collections.abc import Callable, Iterable
from typing import Any, TYPE_CHECKING, Union

import torch.nn
from torch._guards import ReconstructionStatus
from torch._library.opaque_object import is_opaque_constant_type
from torch.utils._ordered_set import OrderedSet

from . import config, graph_break_hints, utils
from .bytecode_transformation import (
    add_push_null,
    add_push_null_call_function_ex,
    bytecode_from_template,
    create_binary_subscr,
    create_call_function,
    create_call_method,
    create_dup_top,
    create_instruction,
    create_load_const,
    create_load_method,
    create_rot_n,
    Instruction,
)
from .exc import unimplemented
from .source import AttrSource, ChainedSource, DictGetItemSource, Source
from .utils import is_safe_constant
from .variables.base import ValueMutationExisting, VariableTracker
from .variables.functions import (
    ContextlibContextManagerLocalGeneratorObjectVariable,
    LocalGeneratorObjectVariable,
)
from .variables.lazy import ComputedLazyConstantVariable, LazyConstantVariable
from .variables.misc import DelayGraphBreakVariable, GetAttrVariable
from .variables.nn_module import NNModuleVariable
from .variables.script_object import CustomClassObjectVariable
from .variables.tensor import (
    NumpyNdarrayVariable,
    SymNodeVariable,
    TensorVariable,
    UnspecializedPythonVariable,
)
from .variables.torch_function import TensorWithTFOverrideVariable


if TYPE_CHECKING:
    from torch._dynamo.variables.builder import GraphArg

    from .side_effects import SideEffects
    from .symbolic_convert import InstructionTranslatorBase


# Templates for the runtime-gated pregraph profiler marker (see
# PyCodegen.make_call_generated_code). Emitted via bytecode_from_template so the
# `if` compiles to the correct per-Python-version jump opcodes. The values
# (profiler flag, marker fns) are pre-loaded into the mapped locals by the caller.
def _pregraph_marker_enter_template(is_profiler_enabled, utils_module):
    # `cm` is remapped to the caller's shared cm var and read by the exit
    # template, so it is not "unused" despite what a local static check sees.
    # The marker fn is looked up on utils_module INSIDE the branch so its attr
    # load only runs when a profiler is active.
    cm = None
    if is_profiler_enabled:
        cm = utils_module.record_pregraph_bytecode_enter()  # noqa: F841


def _pregraph_marker_exit_template(cm, utils_module):
    if cm is not None:
        utils_module.record_pregraph_bytecode_exit(cm)


def _contains_unrealized_lazy_constant(
    value: VariableTracker, side_effects: "SideEffects"
) -> bool:
    found = False

    def check(vt: VariableTracker) -> None:
        nonlocal found
        if (
            isinstance(vt, (LazyConstantVariable, ComputedLazyConstantVariable))
            and not vt.is_realized()
        ):
            found = True

    VariableTracker.visit(check, value, side_effects=side_effects)
    return found


@dataclasses.dataclass
class GraphOutputEntry:
    index: int
    variable: VariableTracker


class PyCodegen:
    """
    Helper class uses for constructing Python bytecode
    """

    def __init__(
        self,
        tx: "InstructionTranslatorBase",
        root: torch.nn.Module | None = None,
        graph_output_var: str | None = None,
        tempvars: dict[VariableTracker | Source, Any] | None = None,
        overridden_sources: dict[Source, Source] | None = None,
        *,
        reconstruction_graph_outputs: bool = False,
        eager_resume_args: VariableTracker | None = None,
    ) -> None:
        self.root = root
        self.top_of_stack: VariableTracker | Source | None = None
        self.uses: Counter[VariableTracker | Source] = collections.Counter()
        self.graph_outputs: dict[int, GraphOutputEntry] = {}
        self._output: list[Instruction] = []
        # This determines which VariableTracker/Source should be stored as
        # locals, and maps the VariableTracker/Source to the local variable
        # name. Note that it could map to None initially, in which case we'll
        # overwrite it to map to real temporary names via `add_cache`.
        self.tempvars: dict[VariableTracker | Source, Any] = tempvars or {}
        self.tx = tx
        self.graph_output_var = graph_output_var
        self.reconstruction_graph_outputs = reconstruction_graph_outputs
        self.eager_resume_args = eager_resume_args
        self.code_options = self.tx.output.code_options
        self.cell_and_freevars = self.tx.cell_and_freevars
        self.new_var = self.tx.output.new_var
        self.value_from_source: bool = True
        # This serves as a way for codegen to use a different source; we need
        # this because sometimes we can't easily modify the original source
        # without affecting other components, e.g., guards.
        self.overridden_sources: dict[Source, Source] = overridden_sources or {}
        self.pycodes = []

    def add_pycode(self, pycode: str, *args):
        if not config.generate_pycode:
            return
        for a in args:
            if isinstance(a, VariableTracker):
                a.realize()
        self.pycodes.append(pycode.format(*[a.reconstruct_pycode(self) for a in args]))

    def restore_stack(
        self,
        stack_values: list[Any],
        *,
        value_from_source: bool = True,
    ) -> None:
        prev = self.value_from_source
        self.value_from_source &= value_from_source
        try:
            for value in stack_values:
                self(value)
            # `restore_stack` is called once per codegen pass (e.g. pass1 for
            # use tracking, pass2 for actual emission). Reset the stack counter
            # so each pass produces the same `__stackN` names.
            self.tx.reset_pycode_varname_counter("stack")
            for v in stack_values:
                self.add_pycode(f"{self.tx.new_pycode_varname('stack')} = {{}}", v)
        finally:
            self.value_from_source = prev

    def can_reconstruct(
        self,
        value: VariableTracker | Source,
        *,
        allow_cache: bool = True,
        visiting: set[int] | None = None,
    ) -> ReconstructionStatus:
        """Conservatively classify reconstruction without realizing or emitting code."""
        if visiting is None:
            visiting = set()
        value_id = id(value)
        if value_id in visiting:
            return ReconstructionStatus.UNKNOWN
        visiting.add(value_id)
        try:
            if allow_cache and self.top_of_stack is value:
                return ReconstructionStatus.PROVEN
            if isinstance(value, Source):
                if self.overridden_sources:
                    value = self.overridden_sources.get(value, value)
                if allow_cache and self.tempvars.get(value) is not None:
                    return ReconstructionStatus.PROVEN
                return value.can_reconstruct(self, visiting=visiting)

            if allow_cache and self.tempvars.get(value) is not None:
                return ReconstructionStatus.PROVEN
            if type.__instancecheck__(LocalGeneratorObjectVariable, value.unwrap()):
                return ReconstructionStatus.UNKNOWN

            if (
                allow_cache
                and value.source is not None
                and not self._needs_reconstruction_after_mutation(value)
                and (
                    self.value_from_source
                    or isinstance(value.mutation_type, ValueMutationExisting)
                )
            ):
                return self.can_reconstruct(value.source, visiting=visiting)
            return value.can_reconstruct(self, visiting=visiting)
        finally:
            visiting.remove(value_id)

    def can_reconstruct_values(
        self, values: Iterable[VariableTracker], *, visiting: set[int]
    ) -> ReconstructionStatus:
        result = ReconstructionStatus.PROVEN
        for value in values:
            status = self.can_reconstruct(value, visiting=visiting)
            if status is ReconstructionStatus.IMPOSSIBLE:
                return ReconstructionStatus.IMPOSSIBLE
            if status is ReconstructionStatus.UNKNOWN:
                result = ReconstructionStatus.UNKNOWN
        return result

    def graph_output_vars(self) -> list[VariableTracker]:
        return [x.variable for x in self.graph_outputs.values()]

    def _mutated_view_output(self, value: VariableTracker) -> TensorVariable | None:
        if (
            self.tx.output.mutated_view_outputs
            and value.is_realized()
            and isinstance(value, TensorVariable)
        ):
            return value.mutated_view_output(self.tx)
        return None

    def _needs_reconstruction_after_mutation(self, value: VariableTracker) -> bool:
        output = self.tx.output
        # A saved shape or complex view belongs to the time of the read.
        source = value.source
        while output.input_view_snapshot_ids and isinstance(source, ChainedSource):
            attr = source
            source = source.base
            if not isinstance(attr, AttrSource) or attr.member not in (
                "shape",
                "real",
                "imag",
            ):
                continue
            tensor = output.input_source_to_var.get(source)
            if not isinstance(tensor, TensorVariable):
                continue
            fake = tensor.proxy.node.meta.get("example_value")
            if id(fake) in output.input_view_snapshot_ids:
                # AOT replays complex views with view_as_real, which rejects conjugates.
                if attr.member == "shape" or (fake.is_complex() and not fake.is_conj()):
                    return True
        if not output.mutated_view_outputs:
            return False
        if (
            type(value) is DelayGraphBreakVariable
            and type(value.callable_var) is GetAttrVariable
        ):
            value = value.callable_var.obj
        return self._mutated_view_output(value) is not None

    def call_reconstruct(
        self, value: Union[VariableTracker, Source, "GraphArg"]
    ) -> None:
        res = value.reconstruct(self)
        if res is not None:
            raise AssertionError(f"reconstruct!=None {value}")

    def add_push_null(
        self, gen_fn: Callable[[], None], call_function_ex: bool = False
    ) -> None:
        """
        `gen_fn` generates instructions via PyCodegen methods
        that push a single callable to the stack.

        `add_push_null` pushes a NULL to the stack before or after the
        instructions generated by `gen_fn`, depending on Python version.

        Will attempt to use the NULL push bit for instructions
        with such bits (LOAD_GLOBAL 3.11+, LOAD_ATTR 3.12+, LOAD_SUPER_ATTR).
        """
        old_len = len(self._output)
        if sys.version_info < (3, 13):
            # gen_fn may DUP_TOP instead if TOS is not cleared.
            # Will cause problems since NULL will be pushed right
            # before the generated instructions in <= 3.12
            self.clear_tos()
        gen_fn()
        # inplace modify self._output
        added_insts = self._output[old_len:]
        del self._output[old_len:]
        if call_function_ex:
            self._output.extend(add_push_null_call_function_ex(added_insts))
        else:
            self._output.extend(add_push_null(added_insts))
        if sys.version_info >= (3, 13):
            # NULL will be at top of stack
            self.clear_tos()

    def __call__(
        self, value: VariableTracker | Source | None, allow_cache: bool = True
    ) -> None:
        """
        Generate code such that top-of-stack (TOS) is set to value.

        `allow_cache` controls the behavior in the following manner. `value` can
        either be a VariableTracker or a Source.

        If `value` is a `Source`, `allow_cache` must be True (invariant asserted
        below). If the source was reconstructed earlier, we will reuse the
        generated code by loading from top of stack or tempvars.

        If `value` is a `VariableTracker`, we have the following cases:

        1) `allow_cache=True`
            a) If the value.source is not None, we will emit the code based on
            `value.source` to handle aliasing.
            b) If value.source is None (example reconstructing a local list
            returned by the compiled function), we will reconstruct the variable
            tracker (w/o any source) to emit bytecode that generates a new
            python object.

            In both cases of value.source being None or not, if the value was
            reconstructed earlier, we will reuse the generated code by loading from
            top of stack or tempvars.

        2) `allow_cache=False` - This is a special case (allow_cache defaults to
        True).
            a) If the value.source is not None, we reconstruct the variable
            tracker and emit a new python object. You might wonder what about
            aliasing? The place where we use this config also has the followup
            code where the original python object is assigned to this new python
            value to handle aliasing (check side_effects.py and search for
            allow_cache=False).

            b) If value.source is None, this is not allowed

        Notable effects:
        1. `self.top_of_stack` will be set to `value`, if we don't codegen
           `value` based on source.
        2. `self.uses[value]` will increment, unless (a). we codegen via
            `top_of_stack` or cached `tempvars`, or (b). `value` has special VT
            types like `NNModuleVariable`, etc.
        """
        if value is None:
            raise AssertionError("value must not be None")
        if isinstance(value, Source):
            # If the source needs to be overridden, use the new one.
            source = self.overridden_sources.get(value, value)
            if allow_cache is not True:
                raise AssertionError("allow_cache must be True for Source")
            if self.top_of_stack is value:
                self._output.append(create_dup_top())
                return

            if self.tempvars.get(source) is not None:
                self._output.append(self.create_load(self.tempvars[source]))
                self.top_of_stack = source
                return

            self.uses[source] += 1
            try:
                self.call_reconstruct(source)
            except NotImplementedError:
                unimplemented(
                    gb_type="Reconstruction failure: source.reconstruct not implemented",
                    context=str(source),
                    explanation=f"Dynamo has no bytecode reconstruction implemented for {type(source)} variable {source}.",
                    hints=[*graph_break_hints.DYNAMO_BUG],
                )
            if source in self.tempvars:
                self._output.append(create_dup_top())
                self.add_cache(source)
            self.top_of_stack = source

            return

        if not isinstance(value, VariableTracker):
            raise AssertionError(f"expected VariableTracker, got {type(value)}")
        output = self._output
        graph_outputs = self.graph_outputs

        if allow_cache:
            if self.top_of_stack is value:
                output.append(create_dup_top())
                return

            if self.tempvars.get(value) is not None:
                output.append(self.create_load(self.tempvars[value]))
                self.top_of_stack = value
                return

        if value.is_realized() and isinstance(
            value, ContextlibContextManagerLocalGeneratorObjectVariable
        ):
            unimplemented(
                gb_type="reconstructing @contextmanager object",
                context=f"object: {value}",
                explanation="Returning a @contextmanager object from a compiled function is not supported.",
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        # Dynamo normally prefers codegen from source to account for aliasing.
        if (
            value.source is not None
            and allow_cache
            and not self._needs_reconstruction_after_mutation(value)
            and not (
                value.is_realized() and isinstance(value, LocalGeneratorObjectVariable)
            )
        ):
            # There's a corner case for export: for instance, if the computation
            # graph is just identity on an input tensor, Dynamo would just emit
            # a `LOAD_FAST` from the input source, rather than generating an
            # identity FX graph.
            #
            # However, export wants to maximize graph capture; in the case
            # above, export _wants to_ obtain an identity FX graph (despite it
            # appears unnecessarily expensive for `torch.compile`), so we have
            # the following option to override Dynamo's preference for codegen
            # from source. Moreover, this option applies recursively, for cases
            # like input tensor being returned in a new dictionary.
            #
            # And why the `ValueMutationExisting` check? Not sure, so leaving it
            # to keep the old behavior, as when `value_from_source` was
            # introduced. TODO sort out the invariants among side effect,
            # codegen and export.
            if (
                isinstance(value.mutation_type, ValueMutationExisting)
                or self.value_from_source
                # Unrealized lazy constants have no graph value for export to capture
                or (isinstance(value, LazyConstantVariable) and not value.is_realized())
            ):
                return self(value.source)

        if isinstance(value, ComputedLazyConstantVariable) and (
            not value.is_realized()
            or (
                self.graph_output_var is None
                and isinstance(value.realize(), SymNodeVariable)
            )
        ):
            # The common case is an unrealized ComputedLazyConstant which we want to recompute from its operands.
            # However there's a special case where a cycle can form and a (realized) ComputedLazyConstant becomes both a
            # graph output and an indirect graph input.  There's probably a more general fix, but for now we handle it
            # by detecting when no graph outputs are available and the value is symbolic (which is needed for the cycle
            # to form)
            self.uses[value] += 1
            self.call_reconstruct(value)
            if allow_cache and value in self.tempvars:
                self._output.append(create_dup_top())
                self.add_cache(value)
        elif (
            # is_python_constant() would realize (and value-guard) lazy constants
            # that can be reloaded or recomputed instead
            value is not self.eager_resume_args
            and not _contains_unrealized_lazy_constant(
                value, self.tx.output.side_effects
            )
            and value.is_python_constant()
            and is_safe_constant(value.as_python_constant())
        ):
            output.append(self.create_load_const(value.as_python_constant()))
        elif isinstance(value, TensorWithTFOverrideVariable):
            graph_outputs_key = self.add_graph_output(value)

            self.add_push_null(
                lambda: self.load_import_from(utils.__name__, "to_subclass")
            )
            self.load_graph_output(graph_outputs[graph_outputs_key].index)
            output.append(
                self.create_load_global(
                    value.global_mangled_class_name(self.tx),  # type: ignore[arg-type]
                    add=True,
                )
            )
            output.extend(create_call_function(2, False))
        elif (
            isinstance(value, SymNodeVariable)
            and value.python_type() is float
            and not self.tx.export
        ):
            # This is a little unusual; force the output convention to be a
            # Tensor here.  Don't do this for export because this is
            # apparently load bearing for export tests (but I am a bit
            # doubtful it actually works in the real world)
            # NB: It works to add_graph_output on a computed expression
            # as_tensor here, because we memoize as_tensor calls on
            # SymNodeVariable!
            graph_outputs_key = self.add_graph_output(
                value.as_tensor(self.tx, torch.float64)
            )

            def gen_fn() -> None:
                self.load_graph_output(graph_outputs[graph_outputs_key].index)
                output.append(self.create_load_attr("item"))

            self.add_push_null(gen_fn)
            output.extend(create_call_function(0, False))
        elif isinstance(
            value,
            (
                TensorVariable,
                SymNodeVariable,
                UnspecializedPythonVariable,
                NumpyNdarrayVariable,
                CustomClassObjectVariable,
            ),
        ):
            graph_outputs_key = self.add_graph_output(value)

            if isinstance(value, NumpyNdarrayVariable):
                self.add_push_null(
                    lambda: self.load_import_from(utils.__name__, "to_numpy_helper")
                )
                self.load_graph_output(graph_outputs[graph_outputs_key].index)
                output.extend(create_call_function(1, False))
            elif isinstance(value, UnspecializedPythonVariable) and value.need_unwrap:

                def gen_fn() -> None:
                    self.load_graph_output(graph_outputs[graph_outputs_key].index)
                    output.append(self.create_load_attr("item"))

                self.add_push_null(gen_fn)
                output.extend(create_call_function(0, False))
            elif isinstance(value, CustomClassObjectVariable):
                try:
                    py_value = value.as_python_constant()
                except NotImplementedError:
                    py_value = None

                if is_opaque_constant_type(type(py_value)):
                    self.add_push_null(
                        lambda: self.load_import_from(
                            "torch._library.fake_class_registry",
                            "maybe_unwrap_fake_script_object",
                        )
                    )
                    self.load_graph_output(graph_outputs[graph_outputs_key].index)
                    output.extend(create_call_function(1, False))
                else:
                    self.load_graph_output(graph_outputs[graph_outputs_key].index)
            else:
                self.load_graph_output(graph_outputs[graph_outputs_key].index)
        elif isinstance(value, NNModuleVariable):
            parts = value.module_key.split(".")
            if parts[0] in self.code_options["co_varnames"]:
                output.append(self.create_load(parts[0]))
                parts = parts[1:]
            else:
                if self.root is None:
                    raise AssertionError("self.root must not be None")
                output.append(self.create_load_const_unchecked(self.root))
            for part in parts:
                output.append(self.create_load_attr(part))
        else:
            self.uses[value] += 1
            try:
                self.call_reconstruct(value)
            except NotImplementedError as e:
                unimplemented(
                    gb_type="Reconstruction failure",
                    context=str(value),
                    explanation=f"Dynamo has no bytecode reconstruction implemented for sourceless variable {value}.",
                    hints=[
                        "If Dynamo is attempting to trace a return statement and your code is attempting to return a variable "
                        "that Dynamo cannot reconstruct, then remove it from the return statement.",
                        *graph_break_hints.CAUSED_BY_EARLIER_GRAPH_BREAK,
                        "Report an issue to PyTorch if you need reconstrtuction support. Note that objects that don't have "
                        "reconstruction rules may be fundamentally unreconstructable.",
                    ],
                    from_exc=e,
                )
            if allow_cache and value in self.tempvars:
                self._output.append(create_dup_top())
                self.add_cache(value)

        self.top_of_stack = value

    def add_graph_output(self, value: VariableTracker) -> int:
        view = self._mutated_view_output(value)
        if view is not None:
            value = view
        graph_outputs_key = id(value.as_proxy())
        if graph_outputs_key not in self.graph_outputs:
            self.graph_outputs[graph_outputs_key] = GraphOutputEntry(
                len(self.graph_outputs), value
            )
        return graph_outputs_key

    def load_graph_output(self, index: int) -> None:
        output = self._output
        if self.graph_output_var is None:
            raise AssertionError("graph_output_var must not be None")
        output.append(self.create_load(self.graph_output_var))
        output.append(self.create_load_const(index))
        output.append(self.create_binary_subscr())

    def add_cache(self, value: VariableTracker | Source) -> None:
        var = self.new_var()
        self.tempvars[value] = var
        self._output.append(self.create_store(var))

    def foreach(self, items: Iterable[VariableTracker | Source]) -> None:
        for i in items:
            self(i)

    def create_binary_subscr(self) -> Instruction:
        return create_binary_subscr()

    def setup_globally_cached(self, name: str, value: Any) -> list[Instruction]:
        """Store value in a new global"""
        name = re.sub(r"[^a-zA-Z0-9_]+", "_", name)
        f_globals = self.tx.f_globals
        if name in f_globals:
            if id(f_globals[name]) != id(value):
                raise AssertionError(
                    f"f_globals[{name!r}] already exists with a different identity"
                )
        else:
            f_globals[name] = value
        return [self.create_load_global(name, add=True)]

    def clear_tos(self) -> None:
        self.top_of_stack = None

    def append_output(self, inst: Instruction) -> None:
        if not isinstance(inst, Instruction):
            raise AssertionError(f"expected Instruction, got {type(inst)}")
        self._output.append(inst)
        self.clear_tos()

    def extend_output(self, insts: list[Instruction]) -> None:
        if not all(isinstance(x, Instruction) for x in insts):
            raise AssertionError("all elements of insts must be Instruction instances")
        self._output.extend(insts)
        self.clear_tos()

    def get_instructions(self) -> list[Instruction]:
        return self._output

    def get_pycode(self) -> list[str] | None:
        if not config.generate_pycode:
            return None
        return self.pycodes

    def create_load(self, name: str) -> Instruction:
        if name not in self.code_options["co_varnames"]:
            raise AssertionError(f"{name} missing")
        return create_instruction("LOAD_FAST", argval=name)

    def create_load_closure(self, name: str) -> Instruction:
        if name not in self.cell_and_freevars():
            raise AssertionError(f"{name!r} not in cell_and_freevars")
        inst_name = "LOAD_FAST" if sys.version_info >= (3, 13) else "LOAD_CLOSURE"
        return create_instruction(inst_name, argval=name)

    def create_load_deref(self, name: str) -> Instruction:
        if name not in self.cell_and_freevars():
            raise AssertionError(f"{name!r} not in cell_and_freevars")
        return create_instruction("LOAD_DEREF", argval=name)

    def create_store(self, name: str) -> Instruction:
        if name not in self.code_options["co_varnames"]:
            raise AssertionError(f"{name} missing")
        return create_instruction("STORE_FAST", argval=name)

    def create_store_deref(self, name: str) -> Instruction:
        if name not in self.cell_and_freevars():
            raise AssertionError(f"{name!r} not in cell_and_freevars")
        return create_instruction("STORE_DEREF", argval=name)

    def create_load_global(self, name: str, add: bool = False) -> Instruction:
        if add:
            self.tx.output.update_co_names(name)
        if name not in self.code_options["co_names"]:
            raise AssertionError(f"{name} not in co_names")
        return create_instruction("LOAD_GLOBAL", argval=name)

    def create_load_const(self, value: Any) -> Instruction:
        return create_load_const(value)

    def create_load_const_unchecked(self, value: Any) -> Instruction:
        return create_load_const(value, checked=False)

    def load_method(self, name: str) -> None:
        self.tx.output.update_co_names(name)
        self.append_output(create_load_method(name))

    def call_method(self, nargs: int) -> None:
        self.extend_output(create_call_method(nargs))

    def create_list_append(self) -> list[Instruction]:
        # Append TOS to the list at TOS-1, leaving the list on the stack
        # (same stack effect as LIST_APPEND with arg=1).
        #
        # The bare LIST_APPEND opcode does not lock the list and so requires
        # the target be uniquely owned (refcnt == 1) on free-threaded builds.
        # Dynamo can't enforce this, so instead use LIST_EXTEND, which does
        # lock
        return [
            create_instruction("BUILD_LIST", arg=1),
            create_instruction("LIST_EXTEND", arg=1),
        ]

    def create_load_attr(self, name: str) -> Instruction:
        if name not in self.code_options["co_names"]:
            self.code_options["co_names"] += (name,)
        return create_instruction("LOAD_ATTR", argval=name)

    def load_attr(self, name: str) -> None:
        self.append_output(self.create_load_attr(name))

    def create_load_attrs(self, names: str) -> list[Instruction]:
        return [self.create_load_attr(name) for name in names.split(".")]

    def create_store_attr(self, name: str) -> Instruction:
        if name not in self.code_options["co_names"]:
            self.code_options["co_names"] += (name,)
        return create_instruction("STORE_ATTR", argval=name)

    def store_attr(self, name: str) -> None:
        self.append_output(self.create_store_attr(name))

    def load_function_name(
        self, fn_name: str, push_null: bool, num_on_stack: int = 0
    ) -> list[Instruction]:
        """Load the global fn_name on the stack num_on_stack down"""
        output = []
        if push_null:
            output.extend(add_push_null(self.create_load_global(fn_name, add=True)))
            if num_on_stack > 0:
                output.extend(
                    [
                        *self.rot_n(num_on_stack + 2),
                        *self.rot_n(num_on_stack + 2),
                    ]
                )
        else:
            output.extend(
                [
                    self.create_load_global(fn_name, add=True),
                    *self.rot_n(num_on_stack + 1),
                ]
            )
        return output

    def rot_n(self, n: int) -> list[Instruction]:
        return create_rot_n(n)

    def pop_null(self) -> list[Instruction]:
        # POP_TOP doesn't work for null, so we pop nulls by pushing in a
        # nop function, calling it (which consumes the null), and popping the result.
        return [
            self.create_load_const_unchecked(lambda: None),
            # 3.13 swapped NULL and callable
            *(
                (create_instruction("SWAP", arg=2),)
                if sys.version_info >= (3, 13)
                else ()
            ),
            *create_call_function(0, False),
            create_instruction("POP_TOP"),
        ]

    def pop_top(self) -> None:
        self.append_output(create_instruction("POP_TOP"))

    def call_function(self, nargs: int, push_null: bool) -> None:
        self.extend_output(create_call_function(nargs, push_null=push_null))

    def dup_top(self) -> None:
        self.append_output(create_dup_top())

    def store(self, varname: str) -> None:
        self.append_output(self.create_store(varname))

    def load_deref(self, varname: str) -> None:
        self.append_output(self.create_load_deref(varname))

    def make_function_with_closure(
        self,
        fn_name: str,
        code: types.CodeType,
    ) -> None:
        """Creates a closure with code object `code`.

        Expects the TOS to be the tuple of cells to use for this closure.
        TOS will be popped to create the closure.
        Args:
            - fn_name: name of the function
            - code: code object of the function
                (does not include the tuple of cells on the TOS)
        """
        output = self._output

        output.append(self.create_load_const(code))
        if sys.version_info >= (3, 13):
            output.extend(
                [
                    create_instruction("MAKE_FUNCTION"),
                    create_instruction("SET_FUNCTION_ATTRIBUTE", arg=0x08),
                ]
            )
        else:
            output.append(create_instruction("MAKE_FUNCTION", arg=0x08))

        self.clear_tos()

    def create_load_python_module(self, mod: types.ModuleType) -> Instruction:
        """
        Generate a LOAD_GLOBAL instruction to fetch a given python module.
        """
        output = self.tx.output
        global_scope = output.global_scope
        name = re.sub(r"^.*[.]", "", mod.__name__)
        if global_scope.get(name, None) is mod:
            return self.create_load_global(name, add=True)
        # An import alias, which a saved package binds again when it is loaded.
        alias = self.tx.import_source(mod.__name__, mod).global_name
        return self.create_load_global(alias, add=True)

    def mark_source_temp(self, source: Source) -> None:
        """
        Mark a source as a temp variable, so that it can be reused.
        """
        if source not in self.tempvars:
            self.tempvars[source] = None

    def make_call_generated_code(self, fn_name: str) -> None:
        """Call the generated code function stored in fn_name"""
        self.extend_output(self.load_function_name(fn_name, True))

        graphargs = self.tx.output.graphargs

        def extract_nested_sources(source: Source) -> list[Source]:
            nested_sources: list[Source] = []
            if isinstance(source, ChainedSource):
                nested_sources.append(source.base)
            if isinstance(source, DictGetItemSource) and isinstance(
                source.index, Source
            ):
                nested_sources.append(source.index)
            return nested_sources

        def collect_temp_sources(sources: deque[Source], codegen: PyCodegen) -> None:
            seen_sources: OrderedSet[Source] = OrderedSet()
            while sources:
                current_source = sources.popleft()
                if current_source in seen_sources:
                    # This source is used at least twice, so it can be reused
                    codegen.mark_source_temp(current_source)
                    # Don't trace source further. This prevents us from marking too
                    # many nodes as temp sources.
                    continue
                seen_sources.add(current_source)
                sources.extend(extract_nested_sources(current_source))

        # Collect all the sources that are used more than once, so that we can
        # generate tmp variables in the generated pre-graph bytecode. This
        # essentially implements CSE.
        collect_temp_sources(
            deque([arg.source for arg in graphargs if arg.source is not None]), self
        )

        cm_var = None
        marker_module_var = None
        if config.record_runtime_overhead:
            # Runtime profiler gate for the "Pregraph bytecode" marker: emit it
            # into the compiled bytecode but only call it when a profiler is
            # actually attached, so a non-profiled call pays ~nothing. The `if` is
            # emitted via bytecode_from_template so its jump opcodes are correct
            # on every supported Python version.
            #   cm = None
            #   if torch.autograd.profiler._is_profiler_enabled:
            #       cm = record_pregraph_bytecode_enter()
            #   <reconstruct graph args>
            #   if cm is not None:
            #       record_pregraph_bytecode_exit(cm)
            cm_var = self.new_var()
            marker_module_var = self.new_var()
            enter_map = {
                "is_profiler_enabled": self.new_var(),
                "utils_module": marker_module_var,
                "cm": cm_var,
            }
            # Pre-load the template's locals: the profiler flag and the
            # torch._dynamo.utils module (the marker fns are looked up on it
            # inside the gated branch, so their attr loads only run when
            # profiling). Reconstruct inline (not via load_import_from, whose CSE
            # temp would get an unconditional DELETE_FAST from clear_tempvars()).
            self(
                AttrSource(
                    self.tx.import_source("torch.autograd.profiler"),
                    "_is_profiler_enabled",
                )
            )
            self.extend_output(
                [
                    create_instruction(
                        "STORE_FAST", argval=enter_map["is_profiler_enabled"]
                    )
                ]
            )
            self(self.tx.import_source(utils.__name__))
            self.extend_output(
                [create_instruction("STORE_FAST", argval=marker_module_var)]
            )
            self.extend_output(
                bytecode_from_template(
                    _pregraph_marker_enter_template, varname_map=enter_map
                )
            )
            # noreturn leaves the template's implicit `return None` on the stack.
            self.pop_top()

        arg_varnames = []
        for i, arg in enumerate(graphargs):
            arg_varname = self.tx.new_pycode_varname("arg")
            arg_varnames.append(arg_varname)
            if arg.pass_arg_as_tensor:
                self.add_push_null(
                    lambda: self.extend_output(
                        [
                            self.create_load_python_module(torch),
                            self.create_load_attr("_as_tensor_fullprec"),
                        ]
                    )
                )
                self.call_reconstruct(arg)
                self.extend_output(create_call_function(1, False))
                self.add_pycode(f"{arg_varname} = torch._as_tensor_fullprec({{}})", arg)
            else:
                self.call_reconstruct(arg)
                self.add_pycode(f"{arg_varname} = {{}}", arg)

        if config.record_runtime_overhead:
            # Record the pregraph bytecode end, matched to the gated start above:
            #   if cm is not None: record_pregraph_bytecode_exit(cm)
            # Reuses cm and the utils module the enter block already loaded.
            if cm_var is None or marker_module_var is None:
                raise AssertionError("enter block must set cm_var / marker_module_var")
            exit_map = {"cm": cm_var, "utils_module": marker_module_var}
            self.extend_output(
                bytecode_from_template(
                    _pregraph_marker_exit_template, varname_map=exit_map
                )
            )
            # noreturn leaves the template's implicit `return None` on the stack.
            self.pop_top()

        self.extend_output(create_call_function(len(graphargs), False))
        self.add_pycode(
            f"__graph_out = {fn_name}({', '.join(arg_varnames)})",
        )

    def create_import_name(self, module_name: str) -> Instruction:
        return create_instruction("IMPORT_NAME", argval=module_name)

    def load_import_from(self, module_name: str, object_name: str) -> None:
        source = AttrSource(self.tx.import_source(module_name), object_name)
        # Note: This approach is somewhat aggressive because typically, a source is marked
        # as a tempvar only when it is used more than once. In this case, we're marking it
        # as a tempvar without performing that analysis. However, this is a simple solution,
        # and in many cases, load imports are reused multiple times.
        self.mark_source_temp(source)
        self(source)

    def create_call_function_kw(
        self, nargs: int, kw_names: Iterable[str], push_null: bool
    ) -> list[Instruction]:
        if sys.version_info >= (3, 13):
            output = create_call_function(nargs, push_null)
            if output[-1].opname != "CALL":
                raise AssertionError(
                    f"expected last instruction to be CALL, got {output[-1].opname}"
                )
            output.insert(-1, self.create_load_const(kw_names))
            output[-1] = create_instruction("CALL_KW", arg=nargs)
            return output
        output = create_call_function(nargs, push_null)
        if sys.version_info >= (3, 12):
            idx = -1
            expected_inst = "CALL"
        else:
            idx = -2
            expected_inst = "PRECALL"
        if output[idx].opname != expected_inst:
            raise AssertionError(
                f"expected instruction at index {idx} to be {expected_inst}, "
                f"got {output[idx].opname}"
            )
        kw_names_inst = create_instruction("KW_NAMES", argval=kw_names)
        output.insert(idx, kw_names_inst)
        return output

    def create_delete(self, value: object) -> Instruction:
        return create_instruction("DELETE_FAST", argval=value)
