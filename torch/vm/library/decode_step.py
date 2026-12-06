"""A recipe: the decode step of a decoder-only language model over a static
key-value cache (one new token per sequence of a small batch), as one
region run by one CUDA graph with this package's kernels.

    from torch.vm.library import decode_step
    fn = torch.vm(decode_step.plain(model, cache), passes=decode_step.passes(model))
    logits = fn(input_ids)            # [batch, vocabulary]: the next token's

``plain(model, cache=None)`` is the callable to compile: the model's own
submodules called in order (``torch.vm.library.plain_lm``), so that the
whole step is one region. With ``cache`` it takes ``input_ids``; without,
``(input_ids, past_key_values)``.

``passes(model=None, **knobs)`` is the pass list, in this order:

    *vm.DEFAULT_PASSES
    cache_attention.fuse_cache_attention    one kernel per attention, the cache read where it is
    skinny_linear.fuse_skinny_linear        the products of one input in one tensor-core launch
    attention_step.fuse_attention_step      the attention's launch also normalizes and rotates the query and
                                            the new key and writes the new row into the cache
    layer_products.fuse_layer_products      silu(gate) * up in the products' launch; a normalization between
                                            two products split over them
    pair_products.fuse_pair_products        ONLY WITH pair=True: a product that ends a block and the products
                                            of its normalized rows behind it in one launch
    counters.fuse_counters                  the cache's counters advance in one launch
    vm.passes.static_parameters
    one_cuda_graph.one_cuda_graph           Inductor's code run by ONE CUDA graph bound to the weights and
                                            to the cache

Every keyword of those passes is a keyword here, handed to each pass that
has it (``KNOBS`` names them); an unknown one raises with the list.
``pair`` is the switch of ``fuse_pair_products``: without ``pair=True`` that
pass is not in the list, which is then the list as it was before the pass
existed. Two keywords have the recipe's own default (``DEFAULTS``), the
values its last tuning ended on: ``alone_up_to=262144`` (a product
alone, the head's, goes to the tensor-core kernel for a few rows) and
``config={"realize_opcount_threshold": 6}`` (Inductor computes once a
pointwise expression of more than 6 operators that several nodes read:
the rotary tables). A caller's value takes the place of the recipe's:
``alone_up_to=4096, config=None`` are the passes' own defaults again.

What the recipe needs, and where it says so: of the MODEL, what
``plain_lm.needs(model)`` lists (``plain`` and ``passes(model)`` raise with
the sentences); of the GRAPH, what each pass states in its module: a pass
leaves what it does not cover as it is, with a row in
``torch.vm.explain``, so on another model, dtype or device the recipe
degrades to fewer kernels, never to a wrong one. What it was measured on:
a 28-layer model of hidden size 1024 in bfloat16, 8 sequences, a cache of
128 slots, on one H100.

WHAT THE SPEED COSTS IN ERROR. The kernels round where the operators do
not (float32 accumulation, rounded once), so a step is not the operators'
bit for bit; it is as far from a float64 run as they are in the middle and
further on single entries. ``torch.vm.trial`` of this list on a build
under the default list, 8 entries of that model: the largest error of the
logits is 0.73 to 1.13 times the operators' on 7 entries and 4.68 times on
one; of a new cache row at most 6.08 times, the median 1.00. So the trial
prints RIGHT under ``judge=vm.no_worse(7.0)`` and WRONG under
``vm.no_worse(4.0)``. The check the measurement was made under holds
(greedy decoding beside eager: logits within 10 times eager's own error
against float32, and at most twice as many tokens other than eager's as
bfloat16 eager has other than float32's): 1,581 of 1,600 tokens eager's.
Each pass alone, on the same entries (logits / a new cache row):
``fuse_cache_attention`` 1.4 / 2.9, ``fuse_skinny_linear`` 2.7 / 4.2,
``fuse_attention_step`` 1.2 / 2.9, ``fuse_layer_products`` 1.9 / 2.0,
``fuse_counters`` exact, ``one_cuda_graph`` 1.1 / 1.5. No single pass owns
the outlier, and no parameter here trades it for speed: a caller that
has to stay nearer the operators leaves kernel passes out
(``one_cuda_graph`` alone is the 1.1 / 1.5 above).
"""

import copy
import gc
import inspect
from collections.abc import Callable
from typing import Any

import torch
from torch.vm.library import (
    _shared,
    attention_step,
    cache_attention,
    counters,
    layer_products,
    one_cuda_graph,
    pair_products,
    plain_lm,
    skinny_linear,
)


_MAKERS = (
    cache_attention.fuse_cache_attention,
    skinny_linear.fuse_skinny_linear,
    attention_step.fuse_attention_step,
    layer_products.fuse_layer_products,
    pair_products.fuse_pair_products,
    counters.fuse_counters,
    one_cuda_graph.one_cuda_graph,
)
# Each keyword of the recipe: the passes it is handed to.
KNOBS: dict[str, tuple[str, ...]] = {}
for _maker in _MAKERS:
    for _name in inspect.signature(_maker).parameters:
        KNOBS[_name] = (*KNOBS.get(_name, ()), _maker.__name__)
# The keywords the recipe hands its passes where the caller names no
# other value: what its last tuning ended on.
DEFAULTS: dict[str, Any] = {
    "alone_up_to": 262144,
    "config": {"realize_opcount_threshold": 6},
}


def needs(model: Any) -> list[str]:
    """What the recipe needs of ``model`` that it does not have, one
    sentence each; empty where it applies."""
    return plain_lm.needs(model)


def _refuse(model: Any) -> None:
    said = needs(model)
    if said:
        raise ValueError(
            f"torch.vm.library.decode_step does not apply to this {type(model).__name__}: "
            + "; ".join(said)
        )


def plain(model: Any, cache: Any = None) -> Callable:
    """The decode step to compile: ``step(input_ids)`` over ``cache``, or
    ``step(input_ids, past_key_values)`` without one; the next token's
    logits [batch, vocabulary]."""
    _refuse(model)
    # Garbage with finalizers (a tokenizer's, a loader's) is collected now:
    # a finalizer that runs under the trace of the step makes the engine
    # refuse the step's own block and take a span inside the forward.
    gc.collect()
    if cache is None:

        def step(input_ids: torch.Tensor, past_key_values: Any) -> torch.Tensor:
            return plain_lm.causal_lm_logits(model, input_ids, past_key_values)[:, -1]

        return step

    def step(input_ids: torch.Tensor) -> torch.Tensor:
        return plain_lm.causal_lm_logits(model, input_ids, cache)[:, -1]

    return step


def passes(model: Any = None, **knobs: Any) -> tuple[Any, ...]:
    """The pass list of the recipe (see the module). ``model``: checked
    with ``needs``; ``knobs``: keywords of the passes (``KNOBS``), over
    the recipe's own (``DEFAULTS``)."""
    if model is not None:
        _refuse(model)
    unknown = sorted(set(knobs) - set(KNOBS))
    if unknown:
        raise TypeError(
            f"decode_step.passes has no keyword {', '.join(unknown)}: its keywords are {', '.join(sorted(KNOBS))}"
        )
    knobs = {**copy.deepcopy(DEFAULTS), **knobs}
    made = []
    for maker in _MAKERS:
        taken = inspect.signature(maker).parameters
        if maker is pair_products.fuse_pair_products:
            # Off unless it is asked for: the list is then the one without the pass.
            if not _shared.yes_or_no("pair", knobs.get("pair", False)):
                continue
        made.append(maker(**{k: v for k, v in knobs.items() if k in taken}))
    return (
        *torch.vm.DEFAULT_PASSES,
        *made[:-1],
        torch.vm.passes.static_parameters,
        made[-1],
    )


_KNOB_LINES = {name: f"handed to {', '.join(where)}" for name, where in KNOBS.items()}
for _name, _value in DEFAULTS.items():
    _KNOB_LINES[_name] += f" (the recipe's default {_value!r})"
_KNOB_LINES["pair"] += " (the recipe's default False: the pass is then not in the list)"
CATALOG = [
    {
        "name": "torch.vm.library.decode_step.passes",
        "needs": "what to try first: for the decode step of a decoder-only language model over a static cache, the pass list the last tuning ended on",
        "knobs": _KNOB_LINES,
        "regime": "measured on one H100, a 28-layer model of hidden size 1024 in bfloat16, 8 sequences, a cache of 128 slots: 995 to 998 us a step with a synchronization after every call (8,019 to 8,038 tokens/s; eager 229), 898 to 901 us back to back (8,880 to 8,906 tokens/s); 1,581 of 1,600 greedy tokens eager's; the recipe's two defaults, measured in a tuning run: alone_up_to=262144 (4096 before) 7,896 -> 7,928 tokens/s, config={'realize_opcount_threshold': 6} (None before) +0.85%",
        "guard": "passes(model) and plain(model) raise with what plain_lm.needs(model) lists; every pass leaves what it does not cover as traced, with a row; measured by torch.vm.trial of the whole list on a 28-layer model in bfloat16 (8 entries, against a float64 run): largest error 4.7 x the operators' on the logits of 1 of 8 entries and 6.1 x on a new cache row, median 1.0: RIGHT under judge=vm.no_worse(7.0), WRONG under vm.no_worse(4.0)",
        "example": "library_decode recipe",
    },
    {
        "name": "torch.vm.library.decode_step.plain",
        "needs": "the model's own code as the engine can capture it: the decode step as one function over a cache",
        "knobs": {
            "cache": "the cache the step closes over; None: the step takes it as its second argument (default None)"
        },
        "regime": "the same model: one region run per call, 2,260 operators, under the default list and under the recipe's",
        "guard": "raises with what plain_lm.needs(model) lists; a call at which the wrapped forward would do more runs the model as written",
        "example": "library_decode recipe",
    },
]
