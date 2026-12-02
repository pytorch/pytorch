"""The library's loop driver for greedy decoding with early exit (torch.vm.library), on a model of two blocks,
on the CPU. One argument:
    mask      greedy_decode.generator(..., running_rows="mask", ahead=False): the step's kernels are handed which
              rows run; the driver reads the exit of a run of the step function before it queues the next
    buckets   running_rows=None, row_buckets=(16, 8, 1): the rows that still run move into smaller tensors
              (both with the model's attention written out as the operators have it)
    stock     the loop as it is usually written (tiny.stock_greedy) under torch.vm
    kernels   the kernels' pass on a step of its own: put in where no finished row is read, refused where one is
    gpt2      the recipe as it is built with nothing else named, over a GPT-2 of the transformers library (two
              blocks, random weights): the driver queues the next run before it reads the exit of the run before
              (ahead=True) and the cache keeps a layer's keys and values in one tensor (plain.Gpt2(joint_cache=True))
Prints how many of 40 decodes (gpt2: 70, under the engine's own schedule) differ from the stock loop under
eager, the region runs per call, what the driver's report says, and each region with its operators and variants.
"""

import sys

import torch
from torch.vm.library import greedy_decode, rows, tiny

from ._look import region_runs, same


__all__: list[str] = []


vm = torch.vm
EARLY = {"regions": {"at": 3, "observe": 1}, "pure_calls": 1}
# The driver's work is several calls below the function given to torch.vm: the stock five rounds.
DEEP = {"regions": {"at": 8, "observe": 2}, "pure_calls": 5}


def _regions(g):
    """One line per region: the function it is in, its operators and variants (no line numbers of the
    library's source)."""
    seen = {}
    for r in vm.regions(g):
        if r["state"] == "region":
            seen[r["function"]] = (r["ops"], r["variants"])
    for name, (ops, variants) in sorted(seen.items()):
        print(f"region      {name}: {ops} ops, {variants} variant(s)")


def _prompts_of(seed, batch, length, vocab=64):
    return torch.randint(
        0, vocab, (batch, length), generator=torch.Generator().manual_seed(seed)
    )


def _decodes(fn, stock, shapes, vocab=64, calls=40):
    """CALLS calls round SHAPES: how many differ from STOCK, and the region runs per call of the last 20."""
    wrong, before = 0, 0
    with torch.no_grad():
        for n in range(calls):
            if n == calls - 20:
                before = region_runs(getattr(fn, "compiled", fn))
            prompts = _prompts_of(n % 7, *shapes[n % len(shapes)], vocab)
            wrong += not same(tuple(fn(prompts)), tuple(stock(prompts)))
    return wrong, (region_runs(getattr(fn, "compiled", fn)) - before) / 20


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "mask"
    shapes = [(16, 5), (5, 9), (11, 3)]
    if which == "kernels":
        # A step of a loop of its own: 8 rows through two products and a choice, the state in tensors. "masked":
        # a finished row's choice reaches nothing; "read": every row's choice is added up, the finished rows' too.
        how = sys.argv[2] if len(sys.argv) > 2 else "masked"
        torch.manual_seed(0)
        w1, b1 = torch.randn(32, 64), torch.randn(64)
        w2 = torch.randn(64, 32)
        table = torch.randn(48, 32)
        alive = torch.ones(8, dtype=torch.bool)
        token = torch.zeros(8, dtype=torch.long)
        chosen = torch.zeros(8, dtype=torch.long)
        total = torch.zeros((), dtype=torch.long)
        rows.declare(alive, unread=(token,))

        def masked(x):
            h = torch.addmm(b1, x + table[token], w1).tanh()
            best = torch.mm(torch.mm(h, w2), table.t()).argmax(-1)
            chosen.copy_(torch.where(alive, best, 0))
            alive.logical_and_(best != 7)
            token.copy_(best)
            return alive.any()

        def read(x):
            h = torch.addmm(b1, x + table[token], w1).tanh()
            best = torch.mm(torch.mm(h, w2), table.t()).argmax(-1)
            chosen.copy_(torch.where(alive, best, 0))
            total.add_(best.sum())
            alive.logical_and_(best != 7)
            token.copy_(best)
            return alive.any()

        def decode(fn, x):
            alive.fill_(True)
            token.zero_()
            total.zero_()
            outs = []
            for _ in range(6):
                fn(x)
                outs.append(chosen.clone())
            return torch.stack(outs), total.clone()

        step = {"masked": masked, "read": read}[how]
        g = vm(
            step,
            passes=vm.configure(
                (*vm.DEFAULT_PASSES, rows.Kernels(min_columns=8)), **EARLY
            ),
        )
        wrong = 0
        with torch.no_grad():
            for n in range(12):
                x = torch.randn(8, 32, generator=torch.Generator().manual_seed(n))
                wrong += not same(decode(g, x), decode(step, x))
        print(f"kernels {how}: {wrong} of 12 decodes differ from eager")
        for line in str(vm.explain(g)).splitlines():
            if "rows.Kernels: " in line:
                print("note        " + line.split("rows.Kernels: ", 1)[1])
        _regions(g)
        sys.exit(0)
    if which == "gpt2":
        try:
            from transformers import GPT2Config, GPT2LMHeadModel
        except ImportError:
            print("gpt2: the transformers library is not installed")
            sys.exit(0)
        from torch.vm.library import plain

        torch.manual_seed(0)
        config = GPT2Config(
            vocab_size=96, n_positions=256, n_embd=32, n_layer=2, n_head=2
        )
        model = GPT2LMHeadModel(config).eval()
        stops = torch.tensor([3, 7, 11, 19])
        fast = greedy_decode.generator(
            model,
            stop_ids=stops,
            max_new_tokens=12,
            pad_id=0,
            lower=None,
            running_rows="mask",
            row_buckets=(16,),
            kernels={"min_columns": 8},
        )

        def stock(prompts):
            return plain.Gpt2().stock(model, prompts, stops, 12, 0)

        # The engine's own schedule (regions from call 24 on): 70 calls.
        wrong, runs = _decodes(fast, stock, shapes, 96, 70)
        made = fast.report()
        print(
            f"gpt2: {wrong} of 70 decodes differ from the stock loop; region runs per call {runs}"
        )
        print(
            f"driver      calls {made['calls']}, as written {made['stock_calls']}, states {made['states']}"
        )
        for line in str(vm.explain(fast.compiled)).splitlines():
            if "rows.Kernels: " in line:
                print("note        " + line.split("rows.Kernels: ", 1)[1])
        _regions(fast.compiled)
        sys.exit(0)
    torch.manual_seed(0)
    # "mask" and "buckets": the attention written out as the operators have it (both operands scaled, the mask
    # added to the scores), so that the kernel and the pass for it show on the CPU.
    model = tiny.TinyLM(additive=which != "stock").eval()
    stops = torch.tensor([3, 7, 11, 19])

    def stock(prompts):
        return tiny.stock_greedy(model, prompts, stops, 12, 0)

    if which == "stock":
        fast = vm(stock, passes=vm.configure(vm.DEFAULT_PASSES, **DEEP))
        wrong, runs = _decodes(fast, stock, shapes)
        print(
            f"stock: {wrong} of 40 decodes differ from the stock loop; region runs per call {runs}"
        )
        _regions(fast)
        sys.exit(0)
    knobs = {
        "mask": {
            "running_rows": "mask",
            "row_buckets": (16,),
            "kernels": {"min_columns": 8},
            "ahead": False,
        },
        "buckets": {"running_rows": None, "row_buckets": (16, 8, 1)},
    }[which]
    fast = greedy_decode.generator(
        model,
        stop_ids=stops,
        max_new_tokens=12,
        pad_id=0,
        decoder=tiny.TinyDecoder(),
        lower=None,
        configure=DEEP,
        **knobs,
    )
    wrong, runs = _decodes(fast, stock, shapes)
    made = fast.report()
    print(
        f"{which}: {wrong} of 40 decodes differ from the stock loop; region runs per call {runs}"
    )
    print(
        f"driver      calls {made['calls']}, as written {made['stock_calls']}, steps {made['steps']} in {made['step_runs']} runs of the step function, moves {made['moves']}, states {made['states']}"
    )
    notes = []
    for line in str(vm.explain(fast.compiled)).splitlines():
        for said in ("rows.Kernels: ", "row_times_matrix: "):
            if said in line and line.split(said, 1)[1] not in notes:
                notes.append(line.split(said, 1)[1])
    for text in notes:
        print("note        " + text)
    _regions(fast.compiled)
