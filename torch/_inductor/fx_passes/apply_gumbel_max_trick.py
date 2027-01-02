import operator

import torch
from torch._dynamo.utils import counters

from ..pattern_matcher import CallFunction, KeywordArg, Match, register_graph_pattern
from .pre_grad import apply_gumbel_max_trick_pass


@register_graph_pattern(
    CallFunction(
        torch.argmax,
        CallFunction(
            operator.truediv,
            # we don't rely on PatternMatcher to match softmax
            # and exponential_ due to the mutation op
            KeywordArg("softmax"),
            KeywordArg("rand_exp"),
        ),
        dim=-1,
        keepdim=True,
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=apply_gumbel_max_trick_pass,
)
def apply_gumbel_max_trick(match: Match, softmax, rand_exp):
    if not torch._inductor.config.apply_gumbel_max_trick:
        return

    if (
        not isinstance(rand_exp, torch.fx.Node)
        or rand_exp.op != "call_method"
        or rand_exp.target != "exponential_"
        or len(rand_exp.users) != 1
    ):
        return

    if set(rand_exp.kwargs) - {"lambd", "generator"}:
        return
    if len(rand_exp.args) == 1:
        empty_node = rand_exp.args[0]
        rate = rand_exp.kwargs.get("lambd", 1.0)
    elif len(rand_exp.args) == 2 and "lambd" not in rand_exp.kwargs:
        empty_node, rate = rand_exp.args
    else:
        return
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate != 1.0:
        return

    if not isinstance(empty_node, torch.fx.Node) or len(empty_node.users) != 1:
        return

    if (
        not isinstance(softmax, torch.fx.Node)
        or softmax.op != "call_function"
        or softmax.target != torch.nn.functional.softmax
        or len(softmax.users) != 1
    ):
        return

    if (
        len(softmax.args) > 4
        or set(softmax.kwargs) - {"input", "dim", "_stacklevel", "dtype"}
        or (len(softmax.args) >= 1 and "input" in softmax.kwargs)
        or (len(softmax.args) >= 2 and "dim" in softmax.kwargs)
        or (len(softmax.args) >= 3 and "_stacklevel" in softmax.kwargs)
        or (len(softmax.args) >= 4 and "dtype" in softmax.kwargs)
    ):
        return

    logits = (
        softmax.args[0] if len(softmax.args) >= 1 else softmax.kwargs.get("input")
    )
    if not isinstance(logits, torch.fx.Node):
        return

    dim = softmax.args[1] if len(softmax.args) >= 2 else softmax.kwargs.get("dim")
    if isinstance(dim, bool) or not isinstance(dim, int):
        return

    dtype = (
        softmax.args[3] if len(softmax.args) >= 4 else softmax.kwargs.get("dtype")
    )
    if dtype is not None:
        return

    logits_val = logits.meta.get("example_value")
    if logits_val is None:
        logits_val = logits.meta.get("val")
    if not isinstance(logits_val, torch.Tensor) or logits_val.ndim == 0:
        return
    if dim != -1 and dim != logits_val.ndim - 1:
        return

    truediv, argmax = match.nodes
    nodes_to_erase = [truediv, softmax]

    graph = match.graph

    with graph.inserting_before(argmax):
        log = graph.call_function(torch.log, (rand_exp,))
        gumbel_noise = graph.call_function(operator.neg, (log,))
        argmax_input = graph.call_function(operator.add, (logits, gumbel_noise))
        # pyrefly: ignore [missing-attribute]
        argmax.args[0].replace_all_uses_with(argmax_input)

    # erase nodes
    for n in nodes_to_erase:
        match.graph.erase_node(n)

    counters["inductor"]["apply_gumbel_max_trick"] += 1
