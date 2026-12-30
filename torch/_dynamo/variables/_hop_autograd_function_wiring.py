"""
Rewires the traced forward and backward graphs of an autograd.Function so that
they fit together in the autograd.Function that Dynamo creates.
"""

import copy
from typing import Any, TYPE_CHECKING, Union

import torch
from torch.fx.proxy import Proxy

from .. import graph_break_hints, variables
from ..exc import unimplemented
from .base import VariableTracker
from .lists import ListVariable
from .tuples import TupleVariable


if TYPE_CHECKING:
    from torch._subclasses.fake_tensor import FakeTensor

    from .misc import AutogradFunctionContextVariable


def _get_fake_value(x: Union[VariableTracker, Proxy, "FakeTensor"]) -> "FakeTensor":
    if isinstance(x, variables.VariableTracker):
        return x.as_proxy().node.meta["example_value"]
    elif isinstance(x, torch.fx.Proxy):
        return x.node.meta["example_value"]
    else:
        return x


def remap_output_grad_dtypes(
    ctx: "AutogradFunctionContextVariable",
    fwd_out: VariableTracker,
    fwd_graph_output_vts: VariableTracker | tuple[VariableTracker, ...],
) -> tuple[torch.dtype | None, ...]:
    """Map ctx.set_output_grad_dtype declarations to the traced fwd outputs.

    The declarations follow the original forward's outputs (``fwd_out``),
    but the emitted autograd.Function returns ``fwd_graph_output_vts``:
    only tensor/symint outputs, flattened, plus any intermediates. Match
    them by VariableTracker identity, as handle_saved_tensors_wiring does
    for the backward inputs. Traced outputs with no original counterpart
    get no gradient and declare None. trace_backward_graph has already
    validated the declarations.
    """
    if ctx.output_grad_dtypes is None:
        raise AssertionError("Expected ctx.output_grad_dtypes to be set")
    fwd_out_vts = (
        fwd_out.items
        if isinstance(fwd_out, (ListVariable, TupleVariable))
        else [fwd_out]
    )
    fwd_vt_to_grad_dtype = {
        fwd_vt: grad_dtype
        for fwd_vt, grad_dtype in zip(fwd_out_vts, ctx.output_grad_dtypes)
        if fwd_vt.is_tensor()
    }
    if not isinstance(fwd_graph_output_vts, (list, tuple)):
        fwd_graph_output_vts = (fwd_graph_output_vts,)
    return tuple(fwd_vt_to_grad_dtype.get(vt) for vt in fwd_graph_output_vts)


def rewire_bwd_graph_outputs(
    fwd_freevars: dict[Proxy, Proxy],
    bwd_out: VariableTracker,
    bwd_graph: torch.fx.Graph,
    bwd_freevars: dict[Proxy, Proxy],
    orig_fwd_args: list[VariableTracker],
) -> list[int]:
    # ---------------------------------------------------------------------
    # Forward–Backward Input/Output Alignment
    #
    # autograd.Function requires that the outputs of backward() correspond
    # exactly to the inputs of forward(). Normally this alignment is the
    # user’s responsibility. However, when Dynamo synthesizes a new
    # autograd.Function for a traced region, Dynamo must perform this
    # alignment automatically.
    #
    # To do this, Dynamo uses the *original* forward call site as the anchor
    # that defines how forward inputs map to backward outputs.
    #
    # ---------------------------------------------------------------------
    # Terminology
    #
    # fwd_freevars / bwd_freevars:
    #     Maps from *outer-graph proxies* to *inner-graph placeholder
    #     proxies*. Keys are always outer-graph proxies (these may be actual
    #     user inputs or intermediate values lifted into the subgraph).
    #
    # orig_fwd_args:
    #     VariableTrackers for the forward() inputs. Since these correspond
    #     to user-exposed arguments, each tracker points to an *outer-graph*
    #     proxy.
    #
    # bwd_outs:
    #     VariableTrackers for the backward() outputs. These usually point to
    #     *inner-graph* proxies, except for cases where a forward input is
    #     passed directly through to a backward output—in which case the
    #     tracker may still refer to an outer-graph proxy.
    #
    # ---------------------------------------------------------------------
    # Goal
    #
    # To ensure forward–backward consistency, we must rewire the backward
    # graph outputs so that they line up with the forward graph inputs.
    #
    # We build a mapping from outer-graph proxy → inner-graph proxy using
    # orig_fwd_args and bwd_outs, then iterate over the fwd_graph inputs to
    # determine which backward outputs must be generated (or padded with
    # None) to satisfy autograd’s calling convention.
    #
    # ---------------------------------------------------------------------
    # Example
    #
    # Suppose the forward receives a user-defined object:
    #
    # @dataclass
    # class Weird:
    #     x: int
    #     b: torch.Tensor
    #     c: torch.Tensor
    #
    # class Foo(torch.autograd.Function):
    #     @staticmethod
    #     def forward(ctx, x: torch.Tensor, weird: Weird, z: torch.Tensor):
    #         ctx.save_for_backward(weird.b, weird.c)
    #         return weird.b * weird.c * x.clone()
    #
    #     @staticmethod
    #     def backward(ctx, grad):
    #         b, c = ctx.saved_tensors
    #         return grad * b * c, None, grad * 2
    #
    # Dynamo lifts the tensor fields of the user-defined object for the trace:
    #
    # fwd_graph():
    #     %l_weird_b : FakeTensor = placeholder[target=l_weird_b]
    #     %l_weird_c : FakeTensor = placeholder[target=l_weird_c]
    #     %l_x_      : FakeTensor = placeholder[target=l_x_]
    #     %l_z_      : FakeTensor = placeholder[target=l_z_]
    #     ...
    #     return (outs,)
    #
    # The initial backward graph:
    #
    # bwd_graph():
    #     %grad       : Tensor    = placeholder[target=grad]
    #     %l_weird_b  : FakeTensor = placeholder[target=l_weird_b]
    #     %l_weird_c  : FakeTensor = placeholder[target=l_weird_c]
    #     ...
    #     return (mul_1, mul_2)
    #
    # The forward graph has 4 inputs, but the backward graph produces only 2
    # outputs, and their ordering does not match the forward argument order.
    #
    # So Dynamo rewires the backward graph outputs to align with the forward
    # inputs:
    #
    # bwd_graph():
    #     ...
    #     return (None, None, mul_1, mul_2)
    #
    # This ensures the synthesized autograd.Function conforms to PyTorch’s
    # forward/backward contract.
    # ---------------------------------------------------------------------

    def get_bwd_node(vt: VariableTracker) -> torch.fx.Node:
        # Backward tensor vt here can be - (1) an intermediate, or (2) input
        # to the backward graph. If it is an input to the backward graph, we have to lookup bwd_freevars to get the inner proxy.
        return bwd_freevars.get(vt.proxy, vt.proxy).node  # type: ignore[attr-defined]

    tensor_args_seen: list[Any] = []
    outer_fwd_proxy_to_bwd_node: dict[Proxy, torch.fx.Node | None] = {}
    for arg in orig_fwd_args:
        if arg.is_tensor():
            fake_tensor = _get_fake_value(arg)
            if any(fake_tensor is seen for seen in tensor_args_seen):
                unimplemented(
                    gb_type="autograd.Function.apply: duplicate tensor input",
                    context="",
                    explanation="Dynamo does not support tracing autograd.Function.apply "
                    "when the same tensor is passed to multiple forward inputs.",
                    hints=[
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )
            tensor_args_seen.append(fake_tensor)
            outer_fwd_proxy_to_bwd_node[arg.as_proxy()] = None

    # Find the mapping between orig_fwd_args and bwd_out
    if isinstance(bwd_out, (ListVariable, TupleVariable)):
        bwd_outs = bwd_out.items
        for idx, fwd_arg in enumerate(orig_fwd_args):
            # We care about tensor args. For non-tensor args, the bwd output returns None.
            if fwd_arg.is_tensor():
                bwd_out_at_idx = bwd_outs[idx]
                if bwd_out_at_idx.is_tensor():
                    # type: ignore[attr-defined]
                    outer_fwd_proxy_to_bwd_node[fwd_arg.proxy] = get_bwd_node(
                        bwd_out_at_idx
                    )
                else:
                    # backward can return None at the output
                    if not isinstance(bwd_out_at_idx, variables.ConstantVariable):
                        raise AssertionError(
                            "Expected backward output to be a ConstantVariable"
                        )
                    if bwd_out_at_idx.value is not None:
                        raise AssertionError(
                            "Expected backward output ConstantVariable to have value None"
                        )

    elif bwd_out.is_tensor():
        # type: ignore[attr-defined]
        outer_fwd_proxy_to_bwd_node[orig_fwd_args[0].proxy] = get_bwd_node(bwd_out)

    # Ideally, we should have walked through the fwd placeholders. But we
    # can instead walk through the fwd_freevars, which is a insertion sorted
    # dictionary and therefore represents the outer_proxies for the
    # placeholder in the same order as that as placeholders.
    # Only direct tensor arguments create autograd edges. A direct argument
    # with a None gradient still differs from padding for a lifted capture.
    rewired_bwd_outputs = []
    captured_input_idx = []
    for i, proxy in enumerate(fwd_freevars):
        if proxy in outer_fwd_proxy_to_bwd_node:
            rewired_bwd_outputs.append(outer_fwd_proxy_to_bwd_node[proxy])
        else:
            rewired_bwd_outputs.append(None)
            if isinstance(_get_fake_value(proxy), torch.Tensor):
                captured_input_idx.append(i)

    for node in bwd_graph.find_nodes(op="output"):
        bwd_graph.erase_node(node)
        break
    bwd_graph.output(tuple(rewired_bwd_outputs))
    bwd_graph.lint()
    return captured_input_idx


def handle_saved_tensors_wiring(
    fwd_out: VariableTracker,
    fwd_graph: torch.fx.Graph,
    fwd_freevars: dict[Proxy, Proxy],
    fwd_graph_body_outputs: list[VariableTracker],
    bwd_graph: torch.fx.Graph,
    bwd_freevars: dict[Proxy, Proxy],
    fwd_only: list[torch.fx.Node],
) -> tuple[torch.fx.Graph, torch.fx.Graph]:
    # ---------------------------------------------------------------------
    # Rewiring Forward Outputs to Backward Inputs (and Handling Saved Tensors)
    #
    # In `rewire_bwd_graph_outputs`, we aligned the *forward inputs* with the
    # *backward outputs*. This method performs the complementary task:
    # aligning the *forward outputs* with the *backward inputs*, while also
    # incorporating all tensors saved via ctx.save_for_backward.
    #
    # There are two main issues we must resolve:
    #
    # (1) Forward outputs may contain non-tensor values.
    #     This means the number of tensors visible in fwd_out may not match
    #     the number of tensors produced by the traced forward graph. As a
    #     result, the backward graph’s placeholders may not line up with the
    #     actual tensor outputs.
    #
    # (2) The backward graph may require intermediate tensors saved during
    #     the forward pass (via save_for_backward), but those intermediates
    #     might not currently be included among the forward graph’s outputs.
    #
    # Together, these issues mean that the bwd_graph input signature may be
    # inconsistent with what fwd_graph outputs, and we need to rewrite both.
    #
    # Lets look at an example to understand the transformation
    #
    # class Add(torch.autograd.Function):
    #     @staticmethod
    #     def forward(ctx, x, y):
    #         a = torch.sin(x)
    #         b = torch.cos(y)
    #         ctx.save_for_backward(a)
    #         return Foo(a, b), x * y

    #     @staticmethod
    #     def backward(ctx, grad_a, grad_b):
    #         (a,) = ctx.saved_tensors
    #         return grad_b * 2, a * grad_b * 3

    # Before
    # fwd_graph():
    #     %l_x_ : torch._subclasses.fake_tensor.FakeTensor [num_users=2] = placeholder[target=l_x_]
    #     %l_y_ : torch._subclasses.fake_tensor.FakeTensor [num_users=2] = placeholder[target=l_y_]
    #     ....
    #     return (a, b, out)
    #
    # bwd_graph():
    #     %grad_b : torch.Tensor [num_users=2] = placeholder[target=grad_b]
    #     %a : torch._subclasses.fake_tensor.FakeTensor [num_users=1] = placeholder[target=a]
    #     ....
    #     return (mul, mul_2)
    #
    # The problems here:
    #   (1) fwd_graph has 3 tensor outputs (a, b, out), but bwd_graph has
    #       only 1 gradient input - grad_b. We need 3.
    #
    #   (2) bwd_graph uses `a` (a saved tensor) as an input, but fwd_graph
    #       does not currently return `a`. To make `a` available to the
    #       backward graph, the forward graph must expose it as part of its
    #       output signature.
    #
    # After this transformation
    # fwd_graph():
    #     %l_x_ : torch._subclasses.fake_tensor.FakeTensor [num_users=2] = placeholder[target=l_x_]
    #     %l_y_ : torch._subclasses.fake_tensor.FakeTensor [num_users=2] = placeholder[target=l_y_]
    #     .....
    #     return ((a, b, out), (a,))
    # bwd_graph():
    #     %grad_a : [num_users=0] = placeholder[target=grad_a]
    #     %grad_b : [num_users=0] = placeholder[target=grad_b]
    #     %grad_out : [num_users=2] = placeholder[target=grad_out]
    #     %intermediate_a : [num_users=1] = placeholder[target=intermediate_a]
    #     .....
    #     return (mul, mul_2)
    #
    # Key changes:
    #
    #   1) The forward graph now returns:
    #           (existing_outputs), (saved_tensors)
    #      This exposes saved intermediates (`a`) as part of the fwd output
    #      structure, making them available to backward.
    #
    #   2) The backward graph input signature is rewritten to:
    #           (*grads_for_existing_outputs, *saved_tensors)
    #      This ensures the counts and ordering match the new fwd_graph
    #      output structure. Each gradient is named grad_<fwd output> and
    #      each saved tensor intermediate_<its bwd placeholder name>, so
    #      `%grad_a` and `%grad_b` are the (unused) gradients for `a` and `b`.
    #
    # This alignment ensures that the synthesized autograd.Function follows
    # PyTorch’s forward/backward calling convention and that all required
    # saved tensors are available to the backward graph.
    # ---------------------------------------------------------------------

    # To address Problem (1), we must determine which backward-graph inputs
    # correspond to the forward-graph outputs.
    #
    # We use two facts:
    #   • `fwd_out` preserves the original forward output order.
    #   • Backward-graph inputs are also ordered according to the backward()
    #     method signature, thanks to automatic_with_forced_inputs.
    #
    # For any forward output that is *not* a tensor, there is no
    # corresponding tensor placeholder in the backward graph. During tracing,
    # we intentionally inserted a `None` VariableTracker for these positions,
    # so the backward graph contains no placeholder for them.
    bwd_input_nodes = list(bwd_graph.find_nodes(op="placeholder"))
    # pyrefly: ignore [implicit-any]
    fwd_vt_to_bwd_node = {}
    bwd_idx = 0
    if isinstance(fwd_out, (ListVariable, TupleVariable)):
        for fwd_vt in fwd_out.items:
            if fwd_vt.is_tensor():
                fwd_vt_to_bwd_node[fwd_vt] = bwd_input_nodes[bwd_idx]
                bwd_idx += 1
    else:
        if fwd_out.is_tensor():
            fwd_vt_to_bwd_node[fwd_out] = bwd_input_nodes[bwd_idx]
            bwd_idx += 1

    rewired_bwd_graph_inputs = []
    for fwd_graph_vt in fwd_graph_body_outputs:
        # for tensor vts that were part of a user-defined object (like in
        # the above example), we just set None for now. Later, we will use
        # these None to insert a unused placeholder.
        # type: ignore[arg-type]
        rewired_bwd_graph_inputs.append(fwd_vt_to_bwd_node.get(fwd_graph_vt))

    # To address Problem (2), we must incorporate any tensors that were saved
    # (or otherwise smuggled) from the forward pass into the backward graph.
    #
    # Values with uses in the backward graph appear in `bwd_freevars`.
    # `bwd_freevars` maps outer-graph lifted proxies to inner-graph placeholder
    # proxies. Because the backward graph is traced using proxies originating
    # from `fwd_out`, any value lifted into the backward graph represents a
    # saved/smuggled tensor.
    #
    # Once we identify these saved tensors, we must also locate their
    # corresponding forward-graph proxies so that the forward graph can return
    # these tensors as part of its output signature.
    saved_bwd_graph_inputs: list[torch.fx.Node] = []
    extra_fwd_output_nodes = []
    for fwd_proxy, bwd_inner_proxy in bwd_freevars.items():
        # For backward, its easy, just get the node from bwd_inner_proxy
        saved_bwd_graph_inputs.append(bwd_inner_proxy.node)

        # For the fwd_proxy, it could be a proxy from the outer graph, or it
        # could be an intermediate.
        # First ensure that's its inner fwd proxy
        inner_fwd_proxy = fwd_freevars.get(fwd_proxy, fwd_proxy)
        extra_fwd_output_nodes.append(inner_fwd_proxy.node)

    # Mechanical steps from here on. We have the extra_fwd_outputs and rewired_bwd_inputs. Lets make the changes.
    # Lets change the fwd graph outputs.
    # pyrefly: ignore [implicit-any]
    fwd_output_nodes = []
    for node in fwd_graph.find_nodes(op="output"):
        fwd_output_nodes = node.args[0]
        fwd_graph.erase_node(node)
        break

    # AutogradFunctionApply retains only the second result for backward.
    # Expose the remaining saves to its forward interpreter for alias tracking.
    fwd_graph.output((fwd_output_nodes, tuple(extra_fwd_output_nodes), *fwd_only))
    fwd_graph.lint()

    # Now lets change the bwd graph. Gradients are named grad_<fwd output>
    # and saved tensors intermediate_<bwd placeholder name>.
    new_graph = torch.fx.Graph()
    env = {}

    for fwd_output_node, node in zip(
        fwd_output_nodes, rewired_bwd_graph_inputs, strict=True
    ):
        new_node = new_graph.placeholder(f"grad_{fwd_output_node.name}")
        if node is not None:
            new_node.meta = copy.copy(node.meta)
            env[node] = new_node

    for node in saved_bwd_graph_inputs:
        new_node = new_graph.placeholder(f"intermediate_{node.name}")
        new_node.meta = copy.copy(node.meta)
        env[node] = new_node

    for node in bwd_graph.nodes:
        if node.op == "placeholder":
            if node not in env:
                raise AssertionError("Placeholder node not found in env")
        else:
            env[node] = new_graph.node_copy(node, lambda x: env[x])
            env[node].meta = copy.copy(node.meta)

    new_graph.lint()
    return fwd_graph, new_graph
