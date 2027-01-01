"""
Handler for the properties of process groups, which are constants in the graph.
"""

from typing import Any, TYPE_CHECKING

from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker
from .distributed import DistributedVariable
from .lists import ListVariable
from .script_object import CustomClassObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


if DistributedVariable.is_available():
    from torch.distributed.distributed_c10d import (
        _get_group_size_by_name,
        _get_group_tag,
        _rank_not_in_group,
        _resolve_group_name_by_ranks_and_tag,
        get_process_group_ranks,
        get_rank,
        get_world_size,
    )

    @register(
        _get_group_size_by_name,
        _get_group_tag,
        _rank_not_in_group,
        get_process_group_ranks,
        _resolve_group_name_by_ranks_and_tag,
        get_rank,
        get_world_size,
    )
    def handle_constant_processgroup_functions(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        # We desugar it at trace-time into ranks by directly calling util
        # bake the result into the trace
        if len(args) == 0 and len(kwargs) == 0:
            # get_rank() or get_world_size() with no args (uses default group)
            pass
        elif len(args) == 1 and len(kwargs) == 0:
            # group or group name
            if not (
                args[0].is_python_constant()
                or (
                    isinstance(args[0], CustomClassObjectVariable)
                    and args[  # pyrefly: ignore[missing-attribute]
                        0
                    ].value.script_class_name  # pyrefly: ignore[missing-attribute]
                    == "torch.distributed.distributed_c10d.ProcessGroup"
                )
            ):
                raise AssertionError(
                    f"Expected group arg to be a python constant or ProcessGroup, got {args[0]}"
                )
        elif len(args) == 2 and len(kwargs) == 0:
            # ranks + tag
            if not isinstance(args[0], ListVariable):
                raise AssertionError(
                    f"Expected first arg to be a ListVariable (ranks), got {type(args[0])}"
                )
            if not args[1].is_python_constant():
                raise AssertionError(
                    "Expected second arg (tag) to be a python constant"
                )
        elif len(args) == 0 and len(kwargs) > 0:
            # All keyword arguments (e.g., get_world_size(group=...))
            pass
        else:
            raise AssertionError(
                f"Invalid group value ({args}, {kwargs}) for constant pg "
                f"function {self.value}"
            )

        def get_arg_value(arg: VariableTracker) -> Any:
            # CustomClassObjectVariable for ProcessGroup doesn't support
            # as_python_constant(), so extract real_obj directly
            if isinstance(arg, CustomClassObjectVariable):
                return arg.value.real_obj  # pyrefly: ignore[missing-attribute]
            return arg.as_python_constant()

        args_as_value = [get_arg_value(arg) for arg in args]
        kwargs_as_value = {k: get_arg_value(v) for k, v in kwargs.items()}
        invocation_result = self.value(*args_as_value, **kwargs_as_value)

        # Note - while we *could* cook up sources around invocations, like a FunctionSource
        # the space of invoking functions in the middle of the guard chain is very iffy. As such,
        # guard propagation via options is the best we can do.
        return VariableTracker.build(tx, invocation_result)
