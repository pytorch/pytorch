"""
The cheap check ConvertFrameAssert (and eval_frame's _FailOnRecompileCallback)
runs before compiling a frame: has_tensor_in_frame returns True when the frame's
code was explicitly optimized, when it reads a global torch (or, with
config.trace_numpy, numpy) module, or when a local holds a tensor, nn.Module or
ndarray, looking through lists, tuples, dicts and namedtuples. Frames with none
of these are skipped without being traced.
"""

from __future__ import annotations

import weakref
from types import ModuleType
from typing import TYPE_CHECKING

import torch

from . import config
from ._torch_patcher import TorchPatcher
from .eval_frame import always_optimize_code_objects
from .trace_rules import is_numpy
from .utils import is_namedtuple, istype


if TYPE_CHECKING:
    from .types import DynamoFrameType


np: ModuleType | None
try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@TorchPatcher.suppress_torch_distributed_warnings
def has_tensor_in_frame(frame: DynamoFrameType) -> bool:
    """Check if the frame has torch.* related bits"""
    # Check if the function was decorated using torch._dynamo.optimize
    if frame.f_code in always_optimize_code_objects:
        return True

    # Check if there is global import of torch.*
    for co_name in frame.f_code.co_names:
        if co_name in frame.f_globals:
            obj = frame.f_globals[co_name]
            if isinstance(obj, ModuleType) and (
                obj.__name__.startswith("torch.") or obj is torch
            ):
                return True
            # ... or a global import of numpy.*
            if np and config.trace_numpy and (obj is np or is_numpy(obj)):
                return True

    seen_ids: dict[int, bool] = {}

    def has_tensor(obj: object) -> bool:
        """Recursively check if the obj has a tensor"""
        obj_id = id(obj)
        if obj_id in seen_ids:
            return seen_ids[obj_id]
        seen_ids[obj_id] = False

        # Weak proxies forward __class__ to the live tensor or module.
        if issubclass(type(obj), weakref.ProxyTypes):
            try:
                return isinstance(obj, (torch.Tensor, torch.nn.Module))
            except ReferenceError:
                return False
        if torch._has_frozendict and issubclass(type(obj), torch._frozendict):
            # Probing an arbitrary member with isinstance can run its __class__ hook.
            return type(obj) is torch._frozendict and any(
                issubclass(type(v), torch.Tensor)
                or (type(v) is torch._frozendict and has_tensor(v))
                for v in obj.values()
            )
        # Checking a callback frame must not invoke the receiver's __class__
        # property just to decide whether that frame should be compiled.
        if issubclass(type(obj), (torch.Tensor, torch.nn.Module)) or (
            istype(obj, type) and issubclass(obj, torch.nn.Module)
        ):
            seen_ids[obj_id] = True
            return seen_ids[obj_id]
        elif (
            config.trace_numpy
            and np
            and (istype(obj, np.ndarray) or issubclass(type(obj), np.generic))
        ):
            seen_ids[obj_id] = True
            return seen_ids[obj_id]
        elif istype(obj, (list, tuple)):
            seen_ids[obj_id] = any(has_tensor(v) for v in obj)
            return seen_ids[obj_id]
        elif istype(obj, dict):
            # Some packages like pytest can be updated during runtime. So, make a
            # copy of values to avoid issues like "RuntimeError: dictionary
            # changed size during iteration"
            values = list(obj.values())
            seen_ids[obj_id] = any(has_tensor(v) for v in values)
            return seen_ids[obj_id]
        elif istype(obj, (str, int, float, type(None), bool)):
            seen_ids[obj_id] = False
            return seen_ids[obj_id]
        elif is_namedtuple(obj) and hasattr(obj, "_fields"):
            seen_ids[obj_id] = any(has_tensor(getattr(obj, v)) for v in obj._fields)
            return seen_ids[obj_id]
        else:
            # if config.debug:
            #     print(
            #         f"Assuming that object of type {type(obj)} does not have a tensor"
            #     )
            return False

    # Check if the passed arguments are of type Tensor
    for value in frame.f_locals.values():
        if has_tensor(value):
            return True

    return False
