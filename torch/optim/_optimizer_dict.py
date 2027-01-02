"""Implementation of OptimizerDict, which drives several optimizers as one."""

import inspect
from collections.abc import Callable, ItemsView, Iterator, KeysView, Mapping, ValuesView
from types import MappingProxyType
from typing import Any, overload

import torch
from torch import Tensor

from .lbfgs import LBFGS
from .optimizer import Optimizer, StateDict


__all__ = ["OptimizerDict"]


class OptimizerDict(Optimizer):
    r"""Holds several named optimizers and drives them as a single optimizer.

    It behaves like separate optimizers over disjoint sets of parameters:
    :meth:`step` steps each of them, in order, and :meth:`state_dict` maps each name
    to the state dict of that optimizer. ``OptimizerDict`` can be indexed like a
    regular Python dictionary to reach an individual optimizer.

    :attr:`param_groups` is the concatenation of the param groups of all the
    optimizers, so an LR scheduler built on the ``OptimizerDict`` adjusts all of them.
    :class:`~torch.optim.lr_scheduler.CyclicLR` and
    :class:`~torch.optim.lr_scheduler.OneCycleLR` need ``cycle_momentum=False``.

    Args:
        optimizers (Mapping[str, Optimizer]): the optimizers, by name. The names
            ``"state"`` and ``"param_groups"`` are not allowed. A parameter
            can belong to only one of them. This is checked here, but not when a param
            group is added to one of the optimizers later. Optimizers that need a
            closure, such as :class:`LBFGS`, are not supported because :meth:`step`
            steps each optimizer without one.

    Example::

        >>> model = torch.nn.Linear(8, 4)
        >>> opt = torch.optim.OptimizerDict(
        ...     {
        ...         "muon": torch.optim.Muon([model.weight]),
        ...         "adamw": torch.optim.AdamW([model.bias]),
        ...     }
        ... )
        >>> model(torch.randn(2, 8)).sum().backward()
        >>> opt.step()
        >>> opt.zero_grad()
        >>> opt["adamw"].param_groups[0]["lr"] = 1e-4

    .. note::
        Step hooks registered on the ``OptimizerDict`` run once per :meth:`step`.
        Global hooks, such as those from
        :func:`torch.optim.optimizer.register_optimizer_step_pre_hook`, run for the
        ``OptimizerDict`` and also for each of its optimizers.

    .. note::
        :class:`torch.amp.GradScaler` treats the ``OptimizerDict`` as one optimizer:
        if any gradient has infs or NaNs, none of the optimizers step. Its
        ``unscale_`` must also get the ``OptimizerDict``. After ``unscale_`` of one of
        the optimizers, ``scaler.step(opt)`` silently unscales its gradients again.

    .. note::
        Code that reads ``"state"`` and ``"param_groups"`` from the state dict of an
        optimizer, that adds keys to it, or that assigns the ``state`` of the optimizer,
        needs the individual optimizers. For example, pass ``list(opt.values())`` to the
        functions in :mod:`torch.distributed.checkpoint.state_dict`. The same applies to
        :meth:`torch.distributed.fsdp.FullyShardedDataParallel.optim_state_dict` and
        :class:`torch.distributed.optim.PostLocalSGDOptimizer`.
    """

    def __init__(self, optimizers: Mapping[str, Optimizer]) -> None:
        torch._C._log_api_usage_once("python.optimizer.OptimizerDict")
        self._optimizers = dict(optimizers)
        if len(self._optimizers) == 0:
            raise ValueError("OptimizerDict got an empty mapping of optimizers")

        seen: set[Tensor] = set()
        for name, optimizer in self.items():
            if not isinstance(name, str):
                raise TypeError(f"optimizer name {name!r} is not a string")
            if name in ("state", "param_groups"):
                # state_dict() would look like the one of a single optimizer
                raise ValueError(
                    f"an optimizer in OptimizerDict can't be named {name!r}"
                )
            if not isinstance(optimizer, Optimizer):
                raise TypeError(
                    f"{name!r} is a {type(optimizer).__name__}, not an Optimizer"
                )
            if isinstance(optimizer, LBFGS):
                raise ValueError(
                    "OptimizerDict does not support LBFGS because it reevaluates the "
                    "closure"
                )
            params = {p for group in optimizer.param_groups for p in group["params"]}
            if not seen.isdisjoint(params):
                raise ValueError(
                    f"some parameters of {name!r} also appear in another optimizer"
                )
            seen |= params

        # Optimizer.__init__ would create a separate state and param_groups. Both are
        # computed from the optimizers here, so only set up the hooks.
        super().__setstate__({"defaults": {}})

    def __getstate__(self) -> dict[str, Any]:
        return {"defaults": self.defaults, "_optimizers": self._optimizers}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self._optimizers})"

    def __getitem__(self, name: str) -> Optimizer:
        return self._optimizers[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._optimizers)

    def __len__(self) -> int:
        return len(self._optimizers)

    def keys(self) -> KeysView[str]:
        r"""Return the names of the optimizers."""
        return self._optimizers.keys()

    def values(self) -> ValuesView[Optimizer]:
        r"""Return the optimizers."""
        return self._optimizers.values()

    def items(self) -> ItemsView[str, Optimizer]:
        r"""Return the name/optimizer pairs."""
        return self._optimizers.items()

    @property
    def param_groups(self) -> list[dict[str, Any]]:  # type: ignore[override]
        r"""The param groups of all the optimizers, in order.

        The list is new on each access: edit the groups in it, not the list itself.
        """
        return [group for opt in self.values() for group in opt.param_groups]

    @property
    def state(self) -> Mapping[Tensor, Any]:  # type: ignore[override]
        r"""The state of all the optimizers, merged into a read-only mapping.

        The mapping is a snapshot, but it shares the state of each parameter with the
        optimizers. A parameter without state raises a :class:`KeyError`.
        """
        return MappingProxyType(
            {p: state for opt in self.values() for p, state in opt.state.items()}
        )

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        r"""Not supported. Call it on one of the optimizers instead."""
        raise RuntimeError(
            "OptimizerDict cannot tell which optimizer the param group is for. Add it "
            f"to one of them instead, e.g. opt[{next(iter(self))!r}].add_param_group(...)"
        )

    @torch._disable_dynamo
    def zero_grad(self, set_to_none: bool = True) -> None:
        r"""Call :meth:`~torch.optim.Optimizer.zero_grad` of each optimizer."""
        with torch.autograd.profiler.record_function(self._zero_grad_profile_name):
            for optimizer in self.values():
                optimizer.zero_grad(set_to_none=set_to_none)

    @property
    def _step_supports_amp_scaling(self) -> bool:
        # GradScaler reads this. An optimizer whose step() takes a grad_scaler expects
        # that instead of the attributes set in _step_with_amp_scaling, so its gradients
        # have to be unscaled before the step.
        return all(
            getattr(opt, "_step_supports_amp_scaling", False)
            and "grad_scaler" not in inspect.signature(opt.step).parameters
            for opt in self.values()
        )

    # Dynamo misses attributes that are set on an optimizer right before its step
    @torch._disable_dynamo
    def _step_with_amp_scaling(self, optimizer: Optimizer) -> None:
        r"""Step an optimizer with the attributes that GradScaler set on ``self``."""
        scaling = {}
        if (grad_scale := getattr(self, "grad_scale", None)) is not None:
            scaling["grad_scale"] = grad_scale * getattr(optimizer, "grad_scale", 1)
        if (found_inf := getattr(self, "found_inf", None)) is not None:
            # GradScaler sums it over the devices, but fused kernels only check for 1
            scaling["found_inf"] = torch.as_tensor(found_inf).clamp(max=1)

        attributes = vars(optimizer)
        previous = {name: attributes[name] for name in scaling if name in attributes}
        attributes.update(scaling)
        try:
            optimizer.step()
        finally:
            for name in scaling:
                attributes.pop(name, None)
            attributes.update(previous)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        r"""Step each optimizer, in order.

        Args:
            closure (Callable, optional): A closure that reevaluates the model and
                returns the loss. It is called once, before the first optimizer steps.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for optimizer in self.values():
            if hasattr(self, "grad_scale") or hasattr(self, "found_inf"):
                self._step_with_amp_scaling(optimizer)
            else:
                optimizer.step()
        return loss

    @torch._disable_dynamo
    def state_dict(self) -> StateDict:
        r"""Return the state of the optimizers as a :class:`dict`.

        It maps the name of each optimizer to its
        :meth:`~torch.optim.Optimizer.state_dict`.
        """
        for pre_hook in self._optimizer_state_dict_pre_hooks.values():
            pre_hook(self)

        state_dict: StateDict = {name: opt.state_dict() for name, opt in self.items()}

        for post_hook in self._optimizer_state_dict_post_hooks.values():
            hook_result = post_hook(self, state_dict)
            if hook_result is not None:
                state_dict = hook_result
        return state_dict

    @torch._disable_dynamo
    def load_state_dict(self, state_dict: StateDict) -> None:
        r"""Load the state of the optimizers.

        Args:
            state_dict (dict): state of the optimizers. Should be an object returned
                from a call to :meth:`state_dict`, with the same optimizer names.
        """
        # shallow copy, to be consistent with Optimizer.load_state_dict
        state_dict = state_dict.copy()

        for pre_hook in self._optimizer_load_state_dict_pre_hooks.values():
            hook_result = pre_hook(self, state_dict)
            if hook_result is not None:
                state_dict = hook_result

        missing = [name for name in self if name not in state_dict]
        unexpected = [name for name in state_dict if name not in self._optimizers]
        if missing or unexpected:
            raise ValueError(
                "loaded state dict doesn't match the optimizers in OptimizerDict: "
                f"missing keys {missing}, unexpected keys {unexpected}"
            )

        for name, optimizer in self.items():
            optimizer.load_state_dict(state_dict[name])

        for post_hook in self._optimizer_load_state_dict_post_hooks.values():
            post_hook(self)
