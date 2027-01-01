"""
This module implements variable tracking for PyTorch optimizers during Dynamo tracing.

The OptimizerVariable class provides specialized handling for optimizer instances by:
- Optimizing the tracing of expensive optimizer initialization
- Managing optimizer state and parameter group tracking
- Handling tensor sources and guards for optimizer state tensors
- Supporting CUDA graph execution through static tensor address management
- Providing special handling for parameter gradients and optimizer state tensors

Key features include:
- Efficient initialization tracing via _init_group optimization
- Automatic marking of optimizer state tensors as static for CUDA graphs
- Proper source tracking for parameter groups, gradients, and state tensors
- Guard installation for optimizer state structure
- Support for both CPU and GPU tensor handling
- Cleanup of static tensor references via finalizers

The module integrates with Dynamo's broader tracing system while providing
optimizer-specific optimizations and safety guarantees.
"""

import logging
import weakref
from collections.abc import Iterable
from typing import Any, cast, NoReturn, TYPE_CHECKING

import torch
from torch._dynamo.variables.tensor import TensorVariable
from torch._guards import Source
from torch._logging import getArtifactLogger
from torch.utils._pytree import tree_map_only

from ..guards import GuardBuilder, install_guard
from ..source import (
    AttrSource,
    ConstDictKeySource,
    DictGetItemSource,
    GetItemSource,
    GlobalWeakRefSource,
    GradSource,
    is_constant_source,
)
from ..utils import GLOBAL_KEY_PREFIX, unpack_iterable
from .base import GetSet, Method, readonly_setter, VariableTracker
from .constant import ConstantVariable
from .dicts import ConstDictVariable
from .hashable import HashableTracker
from .lists import ListVariable
from .user_defined import UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.side_effects import SideEffects
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class ArgMappingException(Exception):
    pass


class GuardInstallException(Exception):
    pass


perf_hint_log = getArtifactLogger(__name__, "perf_hints")


def _is_static_for_cudagraphs(x: torch.Tensor) -> bool:
    from torch._inductor.cudagraph_trees import get_manager

    if x.is_cuda or x.is_xpu:
        manager = get_manager(x.device.index, False)
        is_static_address = torch._dynamo.utils.get_static_address_type(x) is not None
        if manager:
            if manager.current_node is None:
                raise AssertionError("CUDA graph manager has no current node")
            return (
                is_static_address
                or manager.current_node._is_cuda_graph_recorded_tensor(x)
            )
        else:
            return is_static_address
    else:
        return True


class OptimizerVariable(UserDefinedObjectVariable):
    _nonvar_fields = {
        "grad_to_source",
        "tensor_to_source",
        "static_tensor_names",
        *UserDefinedObjectVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: torch.optim.Optimizer,
        grad_to_source: dict[Any, GradSource] | None = None,
        static_tensor_names: set[str] | None = None,
        tensor_to_source: dict[torch.Tensor, Source] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value, **kwargs)
        # pyrefly: ignore [bad-override]
        self.value: torch.optim.Optimizer = value
        self.grad_to_source = grad_to_source or {}
        self.tensor_to_source = tensor_to_source or {}
        self.static_tensor_names = static_tensor_names or set()
        self._has_called_init_group = False

    def _init_group(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        """This is an optimization to avoid tracing the very slow initialization of the optimizer"""
        if not hasattr(self.value, "_init_group"):
            return None
        try:
            py_args, py_kwargs = self.get_python_args(*args, **kwargs)
            self.graph_break_if_pending_mutation(tx, (*py_args, *py_kwargs.values()))
            self.move_step_if_cpu()
            # Eager _init_group is not traced; it reads the live dict to
            # place state["step"]. Temporarily set capturable=True so GPU
            # steps land on device, then restore so the flag does not leak
            # into eager (see OptimizerCapturableVariable for the trace path).
            saved_capturables: list[tuple[dict[str, Any], bool]] = []
            for group in self.value.param_groups:
                if not self._safe_to_set_capturable(group):
                    continue
                saved_capturables.append((group, group["capturable"]))
                group["capturable"] = True
            try:
                ret_val = self.value._init_group(*py_args, **py_kwargs)
            finally:
                for group, orig in saved_capturables:
                    group["capturable"] = orig
            self.map_sources_and_install_guards(tx)
            if not self._has_called_init_group:
                # Guard once, after all groups and any later state reads.
                tx.output.deferred_side_effect_guards.append(
                    self._guard_against_mutation_aliases
                )
                self._has_called_init_group = True
            self.update_list_args(tx, args, kwargs, py_args, py_kwargs)
            # stash a weak_ptr to optimizer to invalidate code
            # if the optimizer object dies
            mangled_name = f"__optimizer_{id(self.value)}"
            tx.store_global_weakref_by_id(mangled_name, self.value)
            self.create_finalizer(tx)

            # This is currently safe only because the only actual `ret_val`s returned
            # by the `_init_group` of existing optimizers are properties that are invariant
            # to the input tensors (e.g. dtype, layout). Changing these would trigger a
            # recompilation and hence never result in the wrong specialization of `ret_val`.
            return ConstantVariable.create(ret_val)
        except (ArgMappingException, GuardInstallException):
            # Decline so UDOV inlines _init_group if we can't map args or
            # install guards correctly.
            return None

    # LOAD_ATTR of _init_group is bound to CallMethodVariable in UDOV so the
    # call reaches this handler. A GetSet is not needed (and would hide the
    # method from the type dict). Stock optimizers wrap _init_group with
    # compiler.disable; inlining that wrapper graph-breaks.
    tp_methods = {"_init_group": Method(_init_group)}

    # param_groups only runs setup side effects (static addresses, capturable
    # guards) and declines, falling through to the generic protocol.
    def _get_param_groups(self, tx: "InstructionTranslatorBase") -> None:
        from ..decorators import mark_static_address

        for group in self.value.param_groups:
            for p in group["params"]:
                mark_static_address(p, guard=True)

        self._set_capturable(tx)
        return None

    tp_getset = {
        "param_groups": GetSet(_get_param_groups, readonly_setter),
    }

    def _guard_against_mutation_aliases(self, side_effects: "SideEffects") -> None:
        from .base import ValueMutationExisting

        # A write through one input may be observed via another on a cache
        # hit. A dict write (e.g. SGD momentum) cannot alias a parameter list.
        containers = [
            var
            for var in side_effects.id_to_variable.values()
            if isinstance(var.mutation_type, ValueMutationExisting)
            and isinstance(var, (ListVariable, ConstDictVariable))
        ]
        written = {
            var.python_type() for var in containers if side_effects.is_modified(var)
        }
        hint = (
            "Dynamo guards container identity because a write could affect optimizer "
            "state or parameter groups. Reuse the same containers across calls when possible."
        )
        for var in containers:
            if (
                var.source is not None
                and var.python_type() in written
                and not is_constant_source(var.source)
            ):
                install_guard(
                    var.source.make_guard(GuardBuilder.ID_MATCH), recompile_hint=hint
                )

        # Eager initialization can add state entries without creating trackers.
        if self.source is not None and any(issubclass(t, dict) for t in written):
            state = AttrSource(self.source, "state")
            if is_constant_source(state):
                return
            install_guard(state.make_guard(GuardBuilder.ID_MATCH), recompile_hint=hint)
            for i in range(len(self.value.state)):
                entry = DictGetItemSource(state, ConstDictKeySource(state, i))
                install_guard(
                    entry.make_guard(GuardBuilder.ID_MATCH), recompile_hint=hint
                )

    def graph_break_if_pending_mutation(
        self, tx: "InstructionTranslatorBase", args: tuple[Any, ...]
    ) -> None:
        from ..exc import unimplemented

        side_effects = tx.output.side_effects

        def modified(obj: object) -> bool:
            return obj in side_effects and side_effects.is_modified(side_effects[obj])

        groups = self.value.param_groups
        state = self.value.state

        # Check all groups before allocating any state. On later calls, don't
        # mistake another group's momentum update for a write to this group.
        state_groups = groups
        if self._has_called_init_group:
            state_groups = [
                arg for arg in args if isinstance(arg, dict) and "params" in arg
            ] or groups

        def graph_break(reason: str, hint: str) -> NoReturn:
            unimplemented(
                gb_type="optimizer: cannot safely initialize parameter groups or state",
                context=f"optimizer: {type(self.value).__name__}",
                explanation=f"Dynamo initializes optimizer state before traced operations run. Initialization can read stale parameter groups, state, or tensor options, or invalidate an earlier read of optimizer state. {reason}",
                hints=[f"Separate the conflicting operation from step(). {hint}"],
            )

        if modified(groups) or any(
            modified(group) or modified(group["params"]) for group in groups
        ):
            graph_break(
                "The optimizer would see the parameter groups before your changes take effect.",
                "Move parameter group changes outside the compiled function and any step closure.",
            )
        if modified(state):
            graph_break(
                "The optimizer would see the state dictionary before your changes take effect.",
                "Update optimizer.state outside the compiled function and any step closure.",
            )

        checked_options: set[int] = set()
        for group in state_groups:
            needs_init = False
            for p in group["params"]:
                entry = state.get(p)
                if entry is not None and modified(entry):
                    graph_break(
                        "The optimizer would read a parameter's state before your changes take effect.",
                        "Update optimizer.state outside the compiled function and any step closure.",
                    )
                if p.grad is not None and not entry:
                    if (entry is not None and entry in side_effects) or (
                        not self._has_called_init_group and state in side_effects
                    ):
                        graph_break(
                            "Initialization could change optimizer state that the compiled code already read.",
                            "Inspect optimizer.state outside the compiled function, before or after step() as appropriate.",
                        )
                    needs_init = True

            if needs_init:
                # Before the first group, arbitrary user code can rebind storage
                # or write through an incomplete schema. Later groups routinely
                # share a tensor learning rate read by the preceding update.
                for key, value in group.items():
                    if (
                        not isinstance(value, torch.Tensor)
                        or id(value) in checked_options
                    ):
                        continue
                    checked_options.add(id(value))
                    if tx.output.has_unsafe_tensor_use(
                        value, allow_reads=self._has_called_init_group
                    ):
                        option = (
                            f"tensor option '{key}'"
                            if type(key) is str
                            else "a tensor option"
                        )
                        if self._has_called_init_group:
                            graph_break(
                                f"Dynamo cannot rule out a write to {option} between parameter groups.",
                                "Move updates outside the compiled function. If groups can be updated independently, give each its own tensor.",
                            )
                        graph_break(
                            f"An earlier operation used {option} or an alias. Before the first group initializes, even a read requires a graph break.",
                            "Move operations on this tensor outside the compiled function, or move reads after step() if you don't need the earlier value.",
                        )

        # If there are pending mutations on a parameter (due to using closure)
        # then we need to graph break to allow the python version of the parameter
        # to update, so that running _init_group will initialize the states with
        # the correct values
        for g in groups:
            for p in g["params"]:
                variable = side_effects.id_to_variable.get(id(p), None)
                if variable and side_effects.has_pending_mutation(variable):
                    unimplemented(
                        gb_type="optimizer: pending mutation on parameter",
                        context=f"variable: {variable}, parameter: {p}",
                        explanation="Pending mutations on a parameter (e.g. due to using closure) require a graph break.",
                        hints=[],
                    )

    def _safe_to_set_capturable(self, group: dict[str, Any]) -> bool:
        # Live-dict flip is only for eager _init_group: GPU params need step on
        # device. CPU must keep capturable=False so step matches eager.
        from torch.optim.optimizer import _get_capturable_supported_devices

        capturable_devices = _get_capturable_supported_devices()
        all_uninitialized = True
        all_gpu = True
        for p in group.get("params", []):
            all_gpu &= p.device.type in capturable_devices
            all_uninitialized &= p not in self.value.state
        return "capturable" in group and all_uninitialized and all_gpu

    def _set_capturable(self, tx: "InstructionTranslatorBase") -> None:
        from . import LazyVariableTracker

        # Rewrite the VT only. Do not mutate the live param_groups dict; that
        # leak is what issue 182706 is about. Tracing must see capturable=True
        # for every group (including CPU) so adam()/radam() take the tensor
        # path instead of .item(). Reconstruction uses orig_value.
        source = self.source and AttrSource(self.source, "param_groups")
        param_groups_vt = LazyVariableTracker.realize_all(
            VariableTracker.build(tx, self.value.param_groups, source)
        )
        for param_group_vt in param_groups_vt.items:
            key = HashableTracker(ConstantVariable.create("capturable"))
            orig_vt = param_group_vt.items.get(key)
            if orig_vt is None or isinstance(orig_vt, OptimizerCapturableVariable):
                continue
            param_group_vt.items[key] = OptimizerCapturableVariable.create(
                orig_vt.as_python_constant()
            )

    def get_python_args(
        self, *args: Any, **kwargs: Any
    ) -> tuple[list[Any], dict[str, Any]]:
        """Get python values equivalent to the variable tracker args"""

        def map_arg(arg: Any) -> Any:
            if isinstance(arg, VariableTracker) and arg.is_python_constant():
                return arg.as_python_constant()
            elif isinstance(arg, ListVariable) and not arg.items:
                # pyrefly: ignore [implicit-any]
                return []
            elif (
                isinstance(arg, ConstDictVariable)
                and isinstance(arg.source, GetItemSource)
                and isinstance(arg.source.base, AttrSource)
                and arg.source.base.member == "param_groups"
            ):
                return self.value.param_groups[cast(int, arg.source.index)]

            raise ArgMappingException

        new_args = [map_arg(arg) for arg in args]
        new_kwargs = {k: map_arg(v) for k, v in kwargs.items()}

        return new_args, new_kwargs

    # If users load an old state dictionary,
    # it's possible that step could be on the cpu
    # if this is the case, move it to the GPU
    # corresponding to the parameter
    # in most cases this is a no-op because the state is empty
    def move_step_if_cpu(self) -> None:
        for p, state in self.value.state.items():
            if "step" in state and state["step"].is_cpu:
                state["step"] = state["step"].to(p.device)

    def map_sources_and_install_guards(self, tx: "InstructionTranslatorBase") -> None:
        from ..decorators import mark_static_address
        from .lazy import LazyVariableTracker

        self.grad_to_source = {}
        self.tensor_to_source = {}

        def mark_static(x: Any) -> None:
            mark_static_address(x, guard=True)

        tree_map_only(torch.Tensor, mark_static, self.value.state)

        # Recursively realize the variable trackers for optim.state and
        # optim.param_groups, which recursively install the necessary guards.
        params_groups_source = self.source and AttrSource(self.source, "param_groups")
        param_groups_vt = LazyVariableTracker.realize_all(
            VariableTracker.build(tx, self.value.param_groups, params_groups_source)
        )

        state_source = self.source and AttrSource(self.source, "state")
        if state_source is None:
            raise AssertionError("state_source must not be None")
        # Realize the state dict when initialization looks complete: we just
        # initialized the only group, or every parameter with a gradient has
        # nonempty state. Otherwise, a later _init_group may still add entries,
        # so guard the dict's type and leave realization to a later group or
        # the first traced read if state stays empty.
        if len(self.value.param_groups) == 1 or all(
            p.grad is None or self.value.state.get(p)
            for group in self.value.param_groups
            for p in group["params"]
        ):
            VariableTracker.build(tx, self.value.state, state_source).realize()
        elif not is_constant_source(state_source):
            install_guard(state_source.make_guard(GuardBuilder.TYPE_MATCH))
        tx.output.guard_on_key_order.add(state_source)

        # Populate self.grad_to_source and self.tensor_to_source so that we can
        # manually update_list_args
        for group, group_vt in zip(self.value.param_groups, param_groups_vt.items):
            # we assume here that all params within a param group
            # are initialized similarly
            if len(group["params"]) > 0:
                for param in group["params"]:
                    if param.grad is not None:
                        key_index = None
                        for i, k in enumerate(self.value.state.keys()):
                            if k is param:
                                key_index = i
                                break
                        if key_index:
                            if not self.value.state[param]:
                                break
                            LazyVariableTracker.realize_all(
                                VariableTracker.build(
                                    tx,
                                    self.value.state[param],
                                    DictGetItemSource(
                                        state_source,
                                        ConstDictKeySource(state_source, key_index),
                                    ),
                                )
                            )
                            break

            params_vt = group_vt.getitem_const(tx, ConstantVariable.create("params"))
            all_static = True
            non_static_grads = []
            for p, p_vt in zip(group["params"], unpack_iterable(tx, params_vt)):
                param_source = p_vt.source
                if param_source is None:
                    raise AssertionError(f"param {p} does not have a source")
                self.tensor_to_source[p] = param_source
                grad_source = GradSource(
                    param_source,
                    "grad",
                )

                if p.grad is not None:
                    self.grad_to_source[p.grad] = grad_source
                    if not _is_static_for_cudagraphs(p.grad):
                        all_static = False
                        non_static_grads.append(grad_source)
                else:
                    install_guard(grad_source.make_guard(GuardBuilder.CONSTANT_MATCH))

            # Note: to avoid spam logs only warn if perf hint artifact is enabled
            # (NB: artifacts are only enabled at the debug or warning level)
            if not all_static and perf_hint_log.isEnabledFor(logging.DEBUG):
                non_static_grad_names = [src.name for src in non_static_grads]
                perf_hint_log.warning(
                    (
                        "Grad tensors %s will be copied during cudagraphs execution."
                        "If using cudagraphs and the grad tensor addresses will be the same across runs,"
                        " use torch._dynamo.decorators.mark_static_address to elide this copy.",
                    ),
                    non_static_grad_names,
                )

        # We have to again iterate over the state dict to collect the
        # tensor_to_source dict. This is used for the finalizer.
        for idx, value in enumerate(self.value.state.values()):
            p_state_source = DictGetItemSource(
                state_source, ConstDictKeySource(state_source, idx)
            )
            tx.output.guard_on_key_order.add(p_state_source)
            if not value and not is_constant_source(p_state_source):
                # The guard captures the final length, not necessarily zero:
                # a later _init_group may populate this entry.
                install_guard(p_state_source.make_guard(GuardBuilder.SEQUENCE_LENGTH))
            for inner_idx, v in enumerate(value.values()):
                if (
                    isinstance(v, torch.Tensor)
                    and v not in self.grad_to_source
                    and v not in self.tensor_to_source
                ):
                    self.tensor_to_source[v] = DictGetItemSource(
                        p_state_source, ConstDictKeySource(p_state_source, inner_idx)
                    )

    def wrap_tensor(
        self, tx: "InstructionTranslatorBase", tensor_value: torch.Tensor
    ) -> TensorVariable:
        """Wrap state tensor in a TensorVariable"""
        from ..decorators import mark_static_address

        # If we have a source for a tensor already use it,
        # if we have not seen a tensor before, stash and use a
        # global weak ref source, since it must be an optimizer tensor
        # that we have missed

        if tensor_value in self.tensor_to_source:
            # mark these tensors as static for cudagraphs
            mark_static_address(tensor_value, guard=True)
            source = self.tensor_to_source[tensor_value]
            self.static_tensor_names.add(tx.output.module_key_name(source.name))
        elif tensor_value in self.grad_to_source:
            source = self.grad_to_source[tensor_value]
        else:
            # mark these tensors as static for cudagraphs
            mark_static_address(tensor_value, guard=True)

            global_name = tx.store_global_weakref_by_id(GLOBAL_KEY_PREFIX, tensor_value)
            source = GlobalWeakRefSource(global_name)
            self.static_tensor_names.add(tx.output.module_key_name(source.name))

        return VariableTracker.build(tx, tensor_value, source)

    def update_list_args(
        self,
        tx: "InstructionTranslatorBase",
        args: Iterable[VariableTracker],
        kwargs: Any,
        py_args: Iterable[Any],
        py_kwargs: Any,
    ) -> None:
        """Update the args and kwargs to the traced optimizer call"""
        for arg, py_arg in zip(args, py_args):
            if isinstance(arg, ListVariable):
                if not isinstance(py_arg, list):
                    raise AssertionError(
                        "py_arg should be a list in optimizer variable"
                    )
                for i, val in enumerate(py_arg):
                    tx.output.side_effects.mutation(arg)
                    if isinstance(val, torch.Tensor):
                        arg.items.append(self.wrap_tensor(tx, val))
                    else:
                        source = arg.source and GetItemSource(arg.source, i)
                        arg.items.append(VariableTracker.build(tx, val, source))

    def create_finalizer(self, tx: "InstructionTranslatorBase") -> None:
        names_to_delete = self.static_tensor_names
        value = self.value
        tc = tx.output.tracing_context

        def init_finalizer(gm: torch.fx.GraphModule) -> None:
            def clear_static_tensor_refs() -> None:
                for name in names_to_delete:
                    gm._buffers.pop(name, None)
                    gm._parameters.pop(name, None)
                    if tc.params_flat:
                        tc.params_flat.clear()
                    if tc.params_flat_unwrap_subclasses:
                        tc.params_flat_unwrap_subclasses.clear()

            weakref.finalize(value, clear_static_tensor_refs)

        tx.output.add_graph_finalizer(init_finalizer)


class OptimizerCapturableVariable(VariableTracker):
    """Trace-time capturable=True that reconstructs as the user's original value.

    Optimizer step() branches on capturable. Tracing must take the True (tensor)
    path even on CPU, or .item() graph-breaks. If this VT implemented
    as_python_constant() as True, dict reconstruction would write True back into
    the live param group. Omitting it forces reconstruct(), which emits orig_value.
    """

    _nonvar_fields = {"orig_value", *VariableTracker._nonvar_fields}

    @classmethod
    def create(cls, orig_value: bool) -> "OptimizerCapturableVariable":
        return cls(value=True, orig_value=orig_value)

    def __init__(self, value: bool, orig_value: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value
        self.orig_value = orig_value

    def python_type(self) -> type:
        return bool

    def nb_bool_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return ConstantVariable.create(self.value)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(ConstantVariable.create(self.orig_value))
