"""torch.vm.library on a decode step: each pass of the library alone, then the recipe that puts them together.

    python -m torch.vm.examples.library_decode MODE

MODE is a module of torch.vm.library (skinny_linear, cache_attention, attention_step, layer_products,
pair_products, counters, one_cuda_graph): its pass, behind the passes it builds on, on a small decoder with a
static cache (_tinylm.py; for pair_products one of hidden size 512, where its kernel's sizes begin); or plain_lm
(the plain forward of a transformers model beside the model as written) or recipe (decode_step's pass list on
that model beside the default list).

Run on the CPU, where no kernel launches: every pass is made with fallback=True, so its operator goes into the
graph and runs the operators it stands for. What is shown is therefore what a pass matches, what it leaves and
why (the rows of torch.vm.explain), and that the results are eager's; what a kernel is worth is measured on a
GPU (the catalogue's "regime").
"""

import copy
import sys

import torch

from ._look import DEEP, region_runs
from ._tinylm import TinyDecoder


__all__: list[str] = []


vm = torch.vm
OPERATORS = (
    "cache_attention",
    "attention_step",
    "multi_linear",
    "fused_linear",
    "linear_residual",
    "pair_products",
    "increment_",
)
# The decoder of a mode, where it is not the default one.
SIZES = {"pair_products": {"hidden": 512, "middle": 1024}}


def _rows(fn, name):
    """The rows a pass wrote about the region, without the pass's repr in front."""
    out = []
    for line in vm.explain(fn, view="fx").splitlines():
        line = line.strip()
        if line.startswith("note: " + name) and line not in out:
            out.append(line)
    return [line.split("(forward): ", 1)[-1] for line in out]


def _graph_counts(fn):
    text = vm.explain(fn, view="fx")
    found = {name: text.count(name + ".default(") for name in OPERATORS}
    return ", ".join(f"{name} {n}" for name, n in found.items() if n) or "none"


def _close(a, b):
    """Whether a is b within vm.tolerance of its dtype, relative to b's largest value."""
    top = b.float().abs().max().item()
    return (a.float() - b.float()).abs().max().item() <= vm.tolerance(b.dtype) * max(
        top, 1e-30
    )


def _library_passes(mode):
    from torch.vm.library import (
        attention_step,
        cache_attention,
        counters,
        layer_products,
        one_cuda_graph,
        pair_products,
        skinny_linear,
    )

    attention = cache_attention.fuse_cache_attention(fallback=True)
    linear = skinny_linear.fuse_skinny_linear(fallback=True)
    return {
        "cache_attention": [attention],
        "skinny_linear": [linear],
        "attention_step": [
            attention,
            attention_step.fuse_attention_step(head_dims=(16,), fallback=True),
        ],
        "layer_products": [linear, layer_products.fuse_layer_products(fallback=True)],
        "pair_products": [
            linear,
            layer_products.fuse_layer_products(fallback=True),
            pair_products.fuse_pair_products(fallback=True),
        ],
        "counters": [counters.fuse_counters(fallback=True)],
        "one_cuda_graph": [
            vm.passes.static_parameters,
            one_cuda_graph.one_cuda_graph(),
        ],
    }[mode]


def _one_pass(mode):
    torch.manual_seed(0)
    net = TinyDecoder(**SIZES.get(mode, {})).eval()
    twin = copy.deepcopy(net)
    added = _library_passes(mode)
    fn = vm(lambda ids: net(ids), passes=(*DEEP, *added))
    print(
        "passes: DEEP, then",
        ", ".join(
            repr(p) if hasattr(p, "knobs") or hasattr(p, "places") else p.__name__
            for p in added
        ),
    )
    off, calls = 0, 40
    with torch.no_grad():
        for call in range(calls):
            if call % 20 == 0:
                net.put_back(3)
                twin.put_back(3)
            ids = torch.randint(0, 96, (2, 1))
            before = region_runs(fn)
            have, want = fn(ids), twin(ids)
            off += not _close(have, want)
            ran = region_runs(fn) - before
    caches = all(
        _close(getattr(a, n), getattr(b, n))
        for a, b in zip(net.layers, twin.layers)
        for n in ("keys", "values")
    )
    counters_equal = [int(a.position) for a in net.layers] == [
        int(b.position) for b in twin.layers
    ]
    print(f"{calls} calls; region runs in the last call: {ran}")
    print(
        f"calls whose result is further from eager than vm.tolerance: {off} of {calls}; the caches within it: {caches}; the counters equal: {counters_equal}"
    )
    for p in added:
        for row in _rows(fn, getattr(p, "name", "?")):
            print("explain:", row)
    if mode != "one_cuda_graph":
        print("the library's operators in the region's graph:", _graph_counts(fn))


def _tiny_qwen():
    from transformers import Qwen3Config, Qwen3ForCausalLM, StaticCache

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=160, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=32, max_position_embeddings=64)  # fmt: skip
    model = Qwen3ForCausalLM(config).eval()

    def cache():
        made = StaticCache(config=model.config, max_cache_len=32)
        with torch.no_grad():
            model(
                input_ids=torch.arange(8).view(2, 4),
                past_key_values=made,
                use_cache=True,
            )
        return made

    return model, cache


def _decode(model, lanes, calls=40):
    """Each lane (a callable of ids, its cache) decodes the same tokens; the largest difference of the lanes
    after the first to the first, per call, as "within vm.tolerance"."""
    off = dict.fromkeys(list(lanes)[1:], 0)
    runs = {}
    with torch.no_grad():
        for call in range(calls):
            if call % 20 == 0:
                for _, cache in lanes.values():
                    for layer in cache.layers:
                        layer.cumulative_length.fill_(4)
            ids = torch.randint(0, 160, (2, 1))
            want = None
            for name, (fn, _) in lanes.items():
                before = region_runs(fn) if hasattr(fn, "__vm_program__") else 0
                have = fn(ids)
                if hasattr(fn, "__vm_program__"):
                    runs[name] = region_runs(fn) - before
                if want is None:
                    want = have
                else:
                    off[name] += not _close(have, want)
    return off, runs


def _plain_lm():
    from torch.vm.library import plain_lm as library

    model, cache = _tiny_qwen()
    print("needs(model):", library.needs(model))
    eager, written, plain = cache(), cache(), cache()

    def as_written(ids):
        return model(input_ids=ids, past_key_values=written, use_cache=True).logits[
            :, -1
        ]

    def step(ids):
        return library.causal_lm_logits(model, ids, plain)[:, -1]

    lanes = {
        "eager": (
            lambda ids: model(
                input_ids=ids, past_key_values=eager, use_cache=True
            ).logits[:, -1],
            eager,
        ),
        "as written": (vm(as_written), written),
        "plain": (vm(step), plain),
    }
    off, runs = _decode(model, lanes)
    for name in ("as written", "plain"):
        print(
            f"{name}: region runs in the last call: {runs[name]}; calls further from eager than vm.tolerance: {off[name]} of 40"
        )
    from transformers import GPT2Config, GPT2LMHeadModel

    other = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=64,
            n_positions=32,
            n_embd=32,
            n_layer=1,
            n_head=2,
            bos_token_id=0,
            eos_token_id=0,
        )
    )
    for sentence in library.needs(other):
        print("needs(a GPT-2):", sentence)


def _recipe():
    from torch.vm.library import decode_step

    model, cache = _tiny_qwen()
    eager, default, ours = cache(), cache(), cache()
    passes = decode_step.passes(model, fallback=True, head_dims=(32,))
    print("passes:", ", ".join(vm._pass_name(p) for p in passes))
    fn = vm(decode_step.plain(model, ours), passes=passes)
    lanes = {
        "eager": (
            lambda ids: model(
                input_ids=ids, past_key_values=eager, use_cache=True
            ).logits[:, -1],
            eager,
        ),
        "the default list": (vm(decode_step.plain(model, default)), default),
        "the recipe": (fn, ours),
    }
    off, runs = _decode(model, lanes)
    for name in ("the default list", "the recipe"):
        print(
            f"{name}: region runs in the last call: {runs[name]}; calls further from eager than vm.tolerance: {off[name]} of 40"
        )
    for p in passes[len(vm.DEFAULT_PASSES) :]:
        for row in _rows(fn, getattr(p, "name", "?")):
            print("explain:", row)
    try:
        decode_step.passes(max_rows=9)
    except ValueError as e:
        print("passes(max_rows=9):", e)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "recipe"
    if mode in ("plain_lm", "recipe"):
        try:
            import transformers  # noqa: F401
        except ImportError:
            print(
                "this mode needs the transformers library (the model family the recipe is for)"
            )
            sys.exit(0)
        {"plain_lm": _plain_lm, "recipe": _recipe}[mode]()
    else:
        _one_pass(mode)
