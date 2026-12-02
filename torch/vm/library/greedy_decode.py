"""The recipe for greedy decoding with early exit: the loop driver, the
plain forward, the passes and the kernels of this library put together.

    from torch.vm.library import greedy_decode
    decode = greedy_decode.generator(model, stop_ids=stops, max_new_tokens=48, pad_id=pad)
    tokens, lengths = decode(prompts)   # under torch.no_grad()
    decode.max_new_tokens = 12          # followed, like the weights

``generator(model, **knobs)`` returns the compiled generator: an object with
the attributes of the loop it stands for (``model``, ``stop_ids``,
``max_new_tokens``, ``pad_id``; with ``follow=generator`` they are that
object's, read on every call), called with a batch of prompts. ``passes(**
knobs)`` is its pass list, for a pass list of your own around it.

Two forms, one knob. ``running_rows="mask"`` (the default): one bucket of
16 rows, 8 steps a run, and the kernels of ``torch.vm.library.rows`` compute
the rows that still run: one variant of the step region for every count.
``running_rows=None``: row buckets (16, 8, 1), 4 steps a run, the rows that
still run move into smaller tensors, and the library's kernels compute
every row of a bucket: a variant per bucket. On a model the kernels do not cover (another dtype than
float32) the first form keeps its one bucket and the library's kernels.

What ``generator(model)`` builds where nothing else is named is what the
recipe's last tuning ended on: the driver does not wait for the device
between two runs of the step function (``ahead=True``; it applies where
no rows move, so with the mask), the first token is chosen from the
prompt's last chunk instead of by a step with every row running
(``first_from_prompt=True``, for a decoder that has ``chunk_logits``), a
layer's keys and values are one tensor
(``decoder=plain.Gpt2(joint_cache=True)``), a product that only the tanh
GELU reads takes it into its kernel, the products' kernel has four
columns of the result a thread, and the attention's kernel asks for its
first reads early (the three are ``rows.Kernels``' own defaults). The
recipe as it was before those: ``ahead=False, first_from_prompt=False,
decoder=plain.Gpt2(), kernels={"gelu": False, "fours": False, "early":
False}``.
"""

from typing import Any

import torch
from torch.vm.library import greedy, rows


__all__ = ["Generator", "generator", "passes"]


CATALOG = [
    {
        "name": "torch.vm.library.greedy_decode.generator",
        "needs": "greedy decoding with early exit compiled in one call: the loop driver, the plain forward, the pass list and the kernels for the rows that run",
        "knobs": {
            "running_rows": "'mask': one bucket and the kernels for running rows; None: row buckets and the library's kernels ('mask')",
            "row_buckets": "the driver's row buckets ((16,) with the mask, (16, 8, 1) without)",
            "follow": "an existing generator whose model, stop_ids, max_new_tokens and pad_id are read on every call (None)",
            "decoder": "what the driver asks of the model's family (plain.Gpt2(joint_cache=True): a layer's keys and values in one tensor; plain.Gpt2(): two, as before)",
            "example": "a batch of prompts: the generator is called with it, with its first rows and with a prompt of two chunks before it is handed out (None)",
            "warm_rounds": "how many rounds of those calls, 1 to 64 (12)",
            "lower": "'inductor': regions are compiled with CUDA graphs; None: they run as traced ('inductor')",
            "min_operators": "a region of fewer operators is not compiled, 0 or more (40)",
            "kernels": "the knobs of rows.Kernels, as a dict (None)",
            "configure": "keyword arguments of vm.configure for the pass list (None)",
            "stop_ids": "the stop tokens, a 1-D int64 tensor on the model's device, unless follow= (None)",
            "max_new_tokens": "the most new tokens a sequence gets, unless follow= (None)",
            "pad_id": "what stands behind a sequence's last token, unless follow= (0)",
            "steps_per_run": "of greedy.Greedy (8 with the mask, 4 without)",
            "start_rows": "of greedy.Greedy (8)",
            "prompt_chunk": "of greedy.Greedy (32)",
            "chunk_rows": "of greedy.Greedy (16)",
            "length_bucket": "of greedy.Greedy (64)",
            "stop_bucket": "of greedy.Greedy (16)",
            "ahead": "of greedy.Greedy: the next run is queued before the exit of the run before is read (True here; False: the driver waits, as before)",
            "moves": "of greedy.Greedy (True)",
            "first_from_prompt": "of greedy.Greedy: the first token is chosen from the prompt's last chunk (True here where the decoder has chunk_logits; False: by a step, as before)",
        },
        "regime": "DistilGPT2 on one H100, 16 prompts of 32 tokens, up to 48 new tokens, early exit; as it is built now (the mask, 8 steps a run, ahead, a joint cache, the GELU in the product's kernel) 12,889 new tokens/s against 11,872 as it was before (ahead=False, decoder=plain.Gpt2(), kernels={'gelu': False}), measured in a tuning run: ahead and the GELU 12,530, the joint cache 12,906 at its best; as it was before, 11,788 with the mask against 8,249 with running_rows=None (two processes of one job, rounds in turn); built in 54 to 66 s against 110 to 140 s; the same workload in another timing loop, forms in one process, rounds in turn: 12,977 with the products' four-column kernel (rows.Kernels' fours, the default) against 12,568 with kernels={'fours': False}; with the attention's early reads too (early, the default) 13,112 against 13,005 without them; with the first token from the prompt's last chunk too (first_from_prompt, the default) 14,003 against 13,638 with first_from_prompt=False, each waited for, and 14,161 against 14,056 back to back (medians of five rounds in turn, a later hour of the same machine, other work on the device; one round alone on it: 13,957 against 13,809 and 14,175 against 14,036)",
        "guard": "what greedy.Greedy and rows.Kernels guard; a knob out of its range raises ValueError with the range",
        "example": "library_greedy mask",
    },
    {
        "name": "torch.vm.library.greedy_decode.passes",
        "needs": "the recipe's pass list, to put passes of your own around it",
        "knobs": {
            "running_rows": "'mask' puts rows.Kernels in front of split_addmm ('mask')",
            "lower": "'inductor' or None ('inductor')",
            "min_operators": "of vm.passes.Inductor, 0 or more (40)",
            "kernels": "the knobs of rows.Kernels, as a dict (None)",
        },
        "regime": "the list both rows of generator's regime were measured with: the VM's own passes, rows.Kernels (with the mask), split_addmm, row_times_matrix, static_parameters, Inductor with CUDA graphs",
        "guard": "lower and running_rows outside their values raise ValueError; kernels= without the mask raises",
        "example": "library_greedy mask",
    },
]


def passes(
    *,
    running_rows: str | None = "mask",
    lower: str | None = "inductor",
    min_operators: int = 40,
    kernels: dict[str, Any] | None = None,
) -> tuple[Any, ...]:
    """The pass list of ``generator``."""
    vm = torch.vm
    if lower not in (None, "inductor"):
        raise ValueError(f"lower is 'inductor' or None; got {lower!r}")
    if running_rows not in (None, "mask"):
        raise ValueError(f"running_rows is None or 'mask'; got {running_rows!r}")
    chosen: tuple[Any, ...] = tuple(vm.DEFAULT_PASSES)
    if running_rows == "mask":
        # In front of split_addmm: the product kernel takes the bias too.
        chosen = (*chosen, rows.Kernels(**(kernels or {})))
    elif kernels:
        raise ValueError(
            "kernels= are the knobs of rows.Kernels, which running_rows='mask' puts in the list"
        )
    chosen = (*chosen, vm.passes.split_addmm, rows.row_times_matrix)
    if lower is None:
        return chosen
    lowering = vm.passes.Inductor(
        {"triton.cudagraphs": True}, min_operators=min_operators
    )
    return (*chosen, vm.passes.static_parameters, lowering)


class Generator:
    """What ``generator`` returns: ``driver`` is the loop driver, ``compiled``
    the function of ``torch.vm`` (for ``vm.explain`` and ``vm.regions``)."""

    def __init__(self, driver: greedy.Greedy, pass_list: tuple[Any, ...]) -> None:
        self.driver = driver
        self.passes = pass_list

        def generate(prompts):
            return driver(prompts)

        self.compiled = torch.vm(generate, passes=pass_list)

    model = property(
        lambda self: self.driver.model,
        lambda self, value: setattr(self.driver, "model", value),
    )
    stop_ids = property(
        lambda self: self.driver.stop_ids,
        lambda self, value: setattr(self.driver, "stop_ids", value),
    )
    max_new_tokens = property(
        lambda self: self.driver.max_new_tokens,
        lambda self, value: setattr(self.driver, "max_new_tokens", value),
    )
    pad_id = property(
        lambda self: self.driver.pad_id,
        lambda self, value: setattr(self.driver, "pad_id", value),
    )

    def __call__(self, prompts):
        return self.compiled(prompts)

    def report(self) -> dict[str, Any]:
        return self.driver.report()


def generator(
    model: Any = None,
    *,
    stop_ids: torch.Tensor | None = None,
    max_new_tokens: int | None = None,
    pad_id: int = 0,
    follow: Any = None,
    decoder: Any = None,
    example: torch.Tensor | None = None,
    warm_rounds: int = 12,
    lower: str | None = "inductor",
    min_operators: int = 40,
    running_rows: str | None = "mask",
    row_buckets: tuple[int, ...] | None = None,
    steps_per_run: int | None = None,
    kernels: dict[str, Any] | None = None,
    configure: dict[str, Any] | None = None,
    **knobs: Any,
) -> Generator:
    """The compiled generator for greedy decoding with early exit (the
    knobs: CATALOG). By default the step's kernels are handed which rows
    run (``running_rows="mask"``, one bucket of 16 rows, 8 steps a run: one
    variant of the step region), the driver queues the next run before it
    reads the exit of the run before (``ahead=True``) and the cache keeps
    a layer's keys and values in one tensor (``plain.Gpt2(joint_cache=
    True)``); ``running_rows=None`` is the form with row buckets
    (16, 8, 1), 4 steps a run and the library's kernels, where rows move
    and the driver waits."""
    if type(warm_rounds) is not int or not 1 <= warm_rounds <= 64:
        raise ValueError(
            f"warm_rounds is a whole number from 1 to 64; got {warm_rounds!r}"
        )
    if row_buckets is None:
        row_buckets = (16,) if running_rows == "mask" else (16, 8, 1)
    if steps_per_run is None:
        # With the mask a step behind the last row's end costs little (the
        # kernels return at once), so more steps go into a run.
        steps_per_run = 8 if running_rows == "mask" else 4
    if decoder is None:
        from torch.vm.library import plain

        decoder = plain.Gpt2(joint_cache=True)
    knobs.setdefault("ahead", True)
    knobs.setdefault("first_from_prompt", hasattr(decoder, "chunk_logits"))
    driver = greedy.Greedy(
        model,
        stop_ids,
        max_new_tokens,
        pad_id,
        follow=follow,
        decoder=decoder,
        running_rows=running_rows,
        row_buckets=row_buckets,
        steps_per_run=steps_per_run,
        **knobs,
    )
    pass_list = passes(
        running_rows=running_rows,
        lower=lower,
        min_operators=min_operators,
        kernels=kernels,
    )
    if configure:
        pass_list = torch.vm.configure(pass_list, **configure)
    made = Generator(driver, pass_list)
    if example is not None:
        _warm(made, example, warm_rounds)
    return made


def _warm(made: Generator, example: torch.Tensor, rounds: int) -> None:
    """Calls the generator before it is handed out, so that the regions of
    every row bucket a batch can start in and of a prompt of two chunks
    exist before a caller's first batch of a few prompts or of longer ones
    (the engine makes regions from a function's first dozens of calls)."""
    driver = made.driver
    chunk = driver.prompt_chunk or driver.length_bucket
    longer = torch.cat([example, example], 1)[:, : chunk + 2]
    batches = [example, example, longer]
    least = driver._starts[0]
    if least < example.shape[0]:
        batches.insert(2, example[:least])
    with torch.no_grad():
        for _ in range(rounds):
            for prompts in batches:
                made(prompts)
