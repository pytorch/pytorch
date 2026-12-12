"""
NaN checking for compiled autograd under anomaly mode. Eager anomaly mode
checks for NaNs after each autograd node; compiled autograd checks once, after
the whole compiled backward: NaNChecker records which graph outputs (or, with
accumulate_grad, which params' .grad) to look at when the graph is built, then
raises if any of them holds a NaN after it runs. With accumulate_grad it also
refuses to run when a param's existing .grad already holds a NaN. TURN_OFF_MSG
is the advice compiled autograd appends to errors about unsupported autograd
calls.
"""

from __future__ import annotations

import operator

import torch
from torch._dynamo.external_utils import call_accumulate_grad


TURN_OFF_MSG = """You can turn off compiled autograd by either:
1. Moving the unsupported autograd call outside of the torch.compile'd region.
2. Wrapping the unsupported autograd call in the torch._dynamo.compiled_autograd._disable() context manager.
3. Setting torch._dynamo.config.compiled_autograd=False for the torch.compile call containing the unsupported autograd call.
4. Setting torch._dynamo.config.compiled_autograd=False at the start of the program."""


# Note: [Anomaly Mode Semantics in Compiled Autograd]
# In the eager autograd engine, anomaly mode is able to detect NaNs
# after each node. This is useful, because the executed code with
# and without anomaly mode are the same. So assuming determinism,
# a NaN in regular mode should also happen in anomaly mode.
#
# With torch.compile, following eager semantics would require inserting
# runtime asserts to check for NaNs, which could prevent some fusions.
# This results in different code being run with and without anomaly mode.
# So different semantics are needed, this implementation below will check
# for NaNs at the end of the autograd call, instead of after each node
class NaNChecker:
    def __init__(self, accumulate_grad: bool) -> None:
        self.accumulate_grad = accumulate_grad
        self.params_indices: list[int] = []
        self.params_to_check: dict[str, torch.Tensor] = {}
        self.output_names: list[str] = []

    def prep_with_graph(self, graph: torch.fx.Graph) -> None:
        inputs_node = next(iter(graph.nodes))
        acc_grad_nodes = graph.find_nodes(
            op="call_function", target=call_accumulate_grad
        )
        output_nodes = graph.find_nodes(op="output")[0].args[0]
        if self.accumulate_grad != bool(acc_grad_nodes):
            raise AssertionError(
                f"accumulate_grad mismatch: expected {self.accumulate_grad}, "
                f"got {bool(acc_grad_nodes)} acc_grad_nodes"
            )
        if self.accumulate_grad != (not output_nodes):
            raise AssertionError(
                f"accumulate_grad mismatch with output_nodes: expected {self.accumulate_grad}, "
                f"got {not output_nodes}"
            )

        for node in acc_grad_nodes:
            param_node = node.args[0]
            # AccumulateGrad always saves a reference to the param
            # so Compiled Autograd will always lift the param and
            # this should always be true
            if param_node.target is not operator.getitem:
                raise AssertionError(
                    f"Expected param_node target to be operator.getitem, got {param_node.target}"
                )
            if param_node.args[0] is not inputs_node:  # type: ignore[possibly-undefined]
                raise AssertionError("Expected param_node.args[0] to be inputs_node")
            if not isinstance(param_node.args[1], int):
                raise AssertionError(
                    f"Expected param_node.args[1] to be int, got {type(param_node.args[1])}"
                )
            self.params_indices.append(param_node.args[1])

        self.output_names = [node.name for node in output_nodes]

    def prep_with_inputs(self, inputs: tuple[torch.Tensor, ...]) -> None:
        if not self.accumulate_grad:
            # Using .grad, nothing to prep
            return

        # Using .backward, we must check existing grads on params if any
        for idx in self.params_indices:
            grad = inputs[idx].grad
            if grad is not None:
                if torch.isnan(grad).any():
                    raise AssertionError(
                        f"Compiled autograd running under anomaly mode with inputs[{idx}] already "
                        f"having NaN gradient. This is not supported. {TURN_OFF_MSG}"
                    )

            self.params_to_check[f"inputs[{idx}]"] = inputs[idx]

    def check(self, out: tuple[torch.Tensor, ...]) -> None:
        if self.accumulate_grad:
            # Using .backward, graph outputs are empty
            if out:
                raise AssertionError(
                    "Expected empty output for accumulate_grad backward"
                )
            nan_params: list[str] = []
            for inputs_str, param in self.params_to_check.items():
                if param.grad is None:  # not true for autograd.grad
                    raise AssertionError(
                        "Expected param.grad to be non-None for backward mode"
                    )
                if torch.isnan(param.grad).any():
                    nan_params.append(inputs_str)

            if nan_params:
                raise RuntimeError(
                    f"Compiled Autograd returned NaN gradients for parameters: {','.join(nan_params)}."
                )
        else:
            # Using .grad, graph outputs are grads
            nan_grads: list[str] = []
            for i, grad in enumerate(out):
                if torch.isnan(grad).any():
                    nan_grads.append(self.output_names[i])

            if nan_grads:
                raise RuntimeError(
                    f"Compiled Autograd returned NaN gradients for output nodes: {','.join(nan_grads)}."
                )
