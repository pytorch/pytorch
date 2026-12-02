"""torch.vm.library.presets: for a KIND of workload, the pass list to try first.

    from torch.vm.library import presets
    print(presets.suggest(model))                    # which one, and why; it guesses, so it only names
    fn = torch.vm(step, passes=presets.convolution_inference())

A preset is one call that returns a pass list for ``torch.vm(fn,
passes=...)``. Every parameter of what it names is a keyword of the call:
the engine's passes (``regions``, ``pure_calls``, ``bypass_cold``, each as
``vm.configure`` takes it), the lowering (``inductor``: Inductor's config,
laid over ``{"triton.cudagraphs": True}``; ``lower=False``: no lowering, the
recorded operators), and each piece of the library it puts in (``False``
leaves the piece out). Its docstring is three lines: when to use it, what
it assumes, and what the profile's ``NEXT:`` line reads afterwards.

A preset is where to START. The profile says what is left (``TORCH_VM_PROF``,
the guide's section 1), and ``python -m torch.vm library NAME`` has each
piece a preset names with its guard.

``suggest(fn_or_module)`` looks at a callable or a module (its classes,
whether its forward takes a cache, whether it is a loop that chooses
tokens) and names the preset to try first. ``named(cuts, kernels)`` is the
profile's lookup: the preset whose entry lists, as a sign, the key of a
cut or a part of a kernel's name that a report shows.
"""

import dis
import functools
import inspect
import re
from collections.abc import Iterable
from typing import Any


__all__ = [
    "Suggestion",
    "as_written",
    "convolution_inference",
    "decode_step",
    "greedy_decode",
    "named",
    "suggest",
]


_ENGINE = {
    "regions": (
        'the engine\'s Regions pass, as vm.configure takes it: {"at": 3, "observe": 1} traces early; a number: variants',
        None,
    ),
    "pure_calls": (
        'the engine\'s PureCalls pass: {"pure": (f,)} for C code that only computes; a number: rounds',
        None,
    ),
    "bypass_cold": (
        'the engine\'s BypassCold pass: {"at": N}; False keeps code without regions on the executor',
        None,
    ),
}
_LOWER = {
    "lower": (
        "False: no lowering, a region runs its recorded operators (eager's bits) and the kernels that are checked in",
        True,
    ),
    "inductor": (
        'Inductor\'s config, laid over {"triton.cudagraphs": True}',
        None,
    ),
}
CATALOG: list[dict[str, Any]] = [
    {
        "name": "torch.vm.library.presets.as_written",
        "needs": "what to try first: nothing is known about the program yet",
        "knobs": {
            "stores": (
                "True: vm.passes.Effects() in front, for layers that store on themselves",
                False,
            ),
            **_LOWER,
            **_ENGINE,
        },
        "regime": "vm.FAST, then the profile's NEXT line names each move",
        "guard": "the engine's own checks; Inductor's numerics, close to eager's and not bit for bit (lower=False keeps eager's bits)",
        "example": "library_catalog as_written",
    },
    {
        "name": "torch.vm.library.presets.convolution_inference",
        "needs": "what to try first: convolutions with batch norms, in inference (kernels named `conv`)",
        "knobs": {
            "stores": (
                "vm.passes.Effects() in front: a head that keeps a grid on itself no longer cuts",
                True,
            ),
            "pools": ("cudnn_fused.cascade_pools", True),
            "convolutions": ("cudnn_fused.fuse_convolutions", True),
            **_LOWER,
            **_ENGINE,
        },
        "regime": "eval() under no_grad on CUDA: 1 cuDNN kernel per layer",
        "guard": "each kernel is checked on the traced run and left out where it differs; off CUDA the graph stays as traced, with a row in vm.explain; the rest is Inductor's, in one CUDA graph. The stores are your promise: compare them too",
        "example": "library_catalog convolution_inference",
    },
    {
        "name": "torch.vm.library.presets.decode_step",
        "needs": "what to try first: a decode step over a static cache (kernels named `attention`)",
        "knobs": {
            "model": (
                "the model, checked with torch.vm.library.decode_step.needs: a model the recipe is not for raises with what it lacks; None: not checked",
                None,
            ),
            **_ENGINE,
            "knobs": "every keyword of torch.vm.library.decode_step.passes, handed through (python -m torch.vm library decode_step.passes lists them)",
        },
        "regime": "decode_step.passes, for decode_step.plain(model, cache)",
        "guard": "the recipe's: its passes leave what they do not cover as traced, with a row, and its kernels round where the operators do not (python -m torch.vm library decode_step.passes has the measured error): judge a step by your task's rule, not by the operators' bits",
        "example": "library_catalog decode_step",
    },
    {
        "name": "torch.vm.library.presets.greedy_decode",
        "needs": "what to try first: a loop that decodes token by token (cuts `changing-size`, `changing-key`)",
        "knobs": {
            "running_rows": (
                '"mask": the kernels take which rows of the batch still run, ONE variant of the step for every count; None: row buckets',
                "mask",
            ),
            "lower": (
                '"inductor": Inductor with CUDA graphs behind the list; None: no lowering',
                "inductor",
            ),
            "min_operators": (
                "a region of fewer operators is not compiled: its variants cost no build",
                40,
            ),
            "kernels": (
                "the keywords of torch.vm.library.rows.Kernels, as a dict",
                None,
            ),
            **_ENGINE,
        },
        "regime": "greedy_decode.passes, the list of greedy_decode.generator(model, ...)",
        "guard": "the recipe's: its generator runs the loop as written, with the reason in report(), where its driver or its decoder does not apply; python -m torch.vm library greedy_decode.generator has what was measured",
        "example": "library_catalog greedy_decode",
    },
    {
        "name": "torch.vm.library.presets.suggest",
        "needs": "what to try first: which preset, for a callable or a module",
        "knobs": {},
        "regime": "reads class names, parameters and loops, runs nothing",
        "guard": "a guess: it only names a preset and says why, or says none: start as written",
        "example": "library_catalog suggest",
    },
]


def _engine(regions: Any, pure_calls: Any, bypass_cold: Any) -> tuple[Any, ...]:
    import torch.vm as vm

    asked = {"regions": regions, "pure_calls": pure_calls, "bypass_cold": bypass_cold}
    changes = {k: v for k, v in asked.items() if v is not None}
    return vm.configure(vm.DEFAULT_PASSES, **changes)


def _lowering(lower: bool, inductor: dict[str, Any] | None) -> tuple[Any, ...]:
    import torch.vm as vm

    if not lower:
        return ()
    config = {"triton.cudagraphs": True, **(inductor or {})}
    return (vm.passes.static_parameters, vm.passes.Inductor(config))


def as_written(
    *,
    stores: bool = False,
    lower: bool = True,
    inductor: dict[str, Any] | None = None,
    regions: Any = None,
    pure_calls: Any = None,
    bypass_cold: Any = None,
) -> tuple[Any, ...]:
    """Use: when nothing is known about the program yet; it is ``vm.FAST`` (the engine's passes, then Inductor with CUDA graphs that read the weights where they are).
    Assumes: nothing of the program; a region's results are Inductor's, close to eager's and not bit for bit (``lower=False``: eager's bits).
    Then: the profile's ``NEXT:`` line names what is missing: a cut with its move while operators run outside regions or a call runs several, else ``the entry of R1 costs the host ...`` or ``the step is the device's ...``."""
    import torch.vm as vm

    front = (vm.passes.Effects(),) if stores else ()
    return (
        *front,
        *_engine(regions, pure_calls, bypass_cold),
        *_lowering(lower, inductor),
    )


def convolution_inference(
    *,
    stores: bool = True,
    pools: bool = True,
    convolutions: bool = True,
    lower: bool = True,
    inductor: dict[str, Any] | None = None,
    regions: Any = None,
    pure_calls: Any = None,
    bypass_cold: Any = None,
) -> tuple[Any, ...]:
    """Use: for a model of convolutions, each with its batch norm and activation, called for inference (a detector, a classifier's backbone).
    Assumes: ``model.eval()`` under ``torch.no_grad()`` on CUDA with cuDNN 9, and that what a layer stores on itself at each call may be stored again after the region's graph (``stores``: compare what the layers hold with eager's).
    Then: the profile's ``NEXT:`` line names no cut: 1 region run per call holds the step's operators, and the line reads ``the step is the device's: it waits for the device ...`` or ``the entry of R1 costs the host ...``."""
    import torch.vm as vm
    from torch.vm import cudnn_fused

    front = (vm.passes.Effects(),) if stores else ()
    kernels = (cudnn_fused.cascade_pools,) if pools else ()
    kernels += (cudnn_fused.fuse_convolutions,) if convolutions else ()
    return (
        *front,
        *_engine(regions, pure_calls, bypass_cold),
        *kernels,
        *_lowering(lower, inductor),
    )


def decode_step(
    model: Any = None,
    *,
    regions: Any = None,
    pure_calls: Any = None,
    bypass_cold: Any = None,
    **knobs: Any,
) -> tuple[Any, ...]:
    """Use: for ONE step of a decoder-only language model's decoding over a static key/value cache; it is the list of ``torch.vm.library.decode_step``, for the function ``decode_step.plain(model, cache)`` makes.
    Assumes: a model the recipe is for (``decode_step.needs(model)`` is empty), bfloat16 on CUDA under ``torch.no_grad()``, and a step judged by your task's rule: the kernels round once where the operators round at each of them.
    Then: the profile's ``NEXT:`` line names no cut: 1 region run per call, and the line reads ``the step is the device's: it waits for the device ...``; with ``TORCH_VM_PROF_KERNELS=3`` it names the largest kernel left."""
    import torch.vm as vm
    from torch.vm.library import decode_step as recipe

    asked = {"regions": regions, "pure_calls": pure_calls, "bypass_cold": bypass_cold}
    changes = {k: v for k, v in asked.items() if v is not None}
    return vm.configure(recipe.passes(model, **knobs), **changes)


def greedy_decode(
    *,
    running_rows: str | None = "mask",
    lower: str | None = "inductor",
    min_operators: int = 40,
    kernels: dict[str, Any] | None = None,
    regions: Any = None,
    pure_calls: Any = None,
    bypass_cold: Any = None,
) -> tuple[Any, ...]:
    """Use: for greedy decoding with early exit, a loop that decodes token by token until every row has ended; it is the list of ``torch.vm.library.greedy_decode``, whose ``generator(model, stop_ids=..., max_new_tokens=..., pad_id=...)`` compiles the loop's driver with it.
    Assumes: the loop as the library's driver has it (the state in tensors, a fixed batch with finished rows masked, K steps per region run, the exit read every K steps), no gradients, and for ``running_rows="mask"`` float32 on CUDA with at most 16 rows.
    Then: the profile's ``NEXT:`` line names no cut of kind ``changing-size`` or ``changing-key``; a call of the generator runs its step region once per K steps, so several region runs per call are the loop's own."""
    import torch.vm as vm
    from torch.vm.library import greedy_decode as recipe

    asked = {"regions": regions, "pure_calls": pure_calls, "bypass_cold": bypass_cold}
    changes = {k: v for k, v in asked.items() if v is not None}
    made = recipe.passes(
        running_rows=running_rows,
        lower=lower,
        min_operators=min_operators,
        kernels=kernels,
    )
    return vm.configure(made, **changes)


class Suggestion:
    """What ``suggest`` says: ``preset`` (a name of this module, or None:
    start as written) and ``reason``; ``str`` of it is one line."""

    __slots__ = ("preset", "reason")

    def __init__(self, preset: str | None, reason: str) -> None:
        self.preset, self.reason = preset, reason

    def __str__(self) -> str:
        if self.preset is None:
            return f"none: start as written ({__name__}.as_written()): {self.reason}"
        return f"try first: {__name__}.{self.preset}(): {self.reason}"

    __repr__ = __str__


_CACHE = re.compile(r"cache|past|\bkv\b|key_values", re.IGNORECASE)
_ATTENTION = re.compile(r"attention|attn", re.IGNORECASE)
_CHOOSES = ("argmax", "multinomial", "topk")


def _code_of(fn: Any) -> Any:
    fn = inspect.unwrap(fn) if callable(fn) else fn
    fn = getattr(fn, "__func__", fn)
    return getattr(fn, "__code__", None)


def _modules(fn: Any) -> list[Any]:
    """The modules a callable works with, without calling it: itself, the
    one it is a method of, what its closure, its defaults and the globals
    its code names hold."""
    import torch

    if isinstance(fn, torch.nn.Module):
        return [fn]
    if isinstance(fn, functools.partial):
        held = [fn.func, *fn.args, *fn.keywords.values()]
        return [m for x in held for m in _modules(x)]
    found = [getattr(fn, "__self__", None)]
    plain = getattr(fn, "__func__", fn)
    code = getattr(plain, "__code__", None)
    if code is not None:
        cells = getattr(plain, "__closure__", None) or ()
        for cell in cells:
            try:
                found.append(cell.cell_contents)
            except ValueError:
                pass
        found += list(getattr(plain, "__defaults__", None) or ())
        scope = getattr(plain, "__globals__", {})
        found += [scope.get(name) for name in code.co_names]
    return [m for m in found if isinstance(m, torch.nn.Module)]


def _recipe_says(modules: list[Any]) -> str:
    """Whether the decode step's recipe is for a model of a model library
    that is loaded already (asking loads that library where it is not)."""
    for top in modules:
        if type(top).__module__.partition(".")[0] == "transformers":
            from torch.vm.library import decode_step as recipe

            lacks = recipe.needs(top)
            if lacks:
                return f"; decode_step.plain is not for this {type(top).__name__}: {lacks[0]}"
            return "; decode_step.plain(model, cache) is the step to compile with it"
    return ""


def _loops(code: Any) -> bool:
    return any(
        i.opname in ("FOR_ITER", "JUMP_BACKWARD", "JUMP_BACKWARD_NO_INTERRUPT")
        for i in dis.get_instructions(code)
    )


def suggest(fn_or_module: Any) -> Suggestion:
    """Names the preset to try first for a callable or a module, with its
    reason, or says none: start as written. It reads class names, the
    parameters of the forward and whether the code is a loop that chooses
    tokens; it calls nothing, so it guesses, and it only names."""
    import torch

    modules = _modules(fn_or_module)
    forward = fn_or_module
    while isinstance(forward, functools.partial):
        forward = forward.func
    if isinstance(forward, torch.nn.Module):
        forward = type(forward).forward
    code = _code_of(forward)
    if code is not None:
        chooses = [name for name in _CHOOSES if name in code.co_names]
        generator = inspect.isgeneratorfunction(inspect.unwrap(forward))
        if chooses and (generator or _loops(code)):
            how = "a generator" if generator else "a loop"
            said = f"{how} that chooses a token at each step (`{chooses[0]}`)"
            return Suggestion(
                "greedy_decode",
                said
                + "; torch.vm.library.greedy_decode.generator(model, ...) is the loop itself, compiled",
            )
    every = [m for top in modules for m in top.modules()]
    names = sorted({type(m).__name__ for m in every})
    try:
        parameters = list(inspect.signature(forward).parameters)
    except (TypeError, ValueError):
        parameters = []
    cache = next((p for p in parameters if _CACHE.search(p)), None)
    attends = next((n for n in names if _ATTENTION.search(n)), None)
    embeds = any(isinstance(m, torch.nn.Embedding) for m in every)
    if cache is not None and (attends is not None or embeds):
        what = f"attention (`{attends}`)" if attends else "an embedding"
        said = f"its forward takes a cache (`{cache}`) and its modules have {what}"
        return Suggestion("decode_step", said + _recipe_says(modules))
    convolutions = [m for m in every if isinstance(m, torch.nn.modules.conv._ConvNd)]
    norms = [m for m in every if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if convolutions:
        said = f"{len(convolutions)} convolution(s) and {len(norms)} batch norm(s)"
        if any(m.training for m in norms):
            said += "; a batch norm that trains is not fused: call .eval() first"
        return Suggestion("convolution_inference", said)
    if attends is not None or embeds:
        return Suggestion(
            None,
            "a transformer whose forward takes no cache: decode_step is for a step over a key/value cache",
        )
    if not modules:
        return Suggestion(None, "no module is in sight of this callable")
    return Suggestion(None, f"no preset for its modules ({', '.join(names[:6])})")


def _signs() -> list[tuple[str, str, str]]:
    """(the kind of sign, the sign, the preset) of every word in backticks
    of a preset's ``needs``: `cuts` are keys of torch.vm.hints, `kernels`
    are parts of a kernel's name."""
    out = []
    for entry in CATALOG:
        for kind, words in re.findall(
            r"\((cuts|kernels)[^()]*?((?:`[^`]+`[, ]*)+)\)", entry["needs"]
        ):
            for word in re.findall(r"`([^`]+)`", words):
                out.append((kind, word, entry["name"].rpartition(".")[2]))
    return out


# The pieces a preset puts into a list, by their names in it: a list that
# names one has the preset's kernels already.
_PIECES = {
    "convolution_inference": ("fuse_convolutions",),
    "decode_step": ("fuse_cache_attention", "FuseCacheAttention", "OneCudaGraph"),
    "greedy_decode": ("row_times_matrix", "split_addmm"),
}


def named(
    cuts: Iterable[str] = (), kernels: Iterable[str] = (), passes: str = ""
) -> str | None:
    """The preset for what a report shows: the first whose entry lists the
    key of one of ``cuts`` (a hint's key: ``changing-size``) or a part of
    the name of one of ``kernels`` (``aten::cudnn_convolution``), and none
    of whose pieces ``passes`` (a pass list, as text) names. None where no
    entry lists any: one lookup in a table, as a hint is."""
    cuts, kernels = set(cuts), [k.lower() for k in kernels]
    for kind, word, preset in _signs():
        if any(piece in passes for piece in _PIECES.get(preset, ())):
            continue
        if kind == "cuts" and word in cuts:
            return preset
        if kind == "kernels" and any(word in k for k in kernels):
            return preset
    return None
