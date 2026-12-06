"""torch.vm.library: the catalogue of what ships, the presets, and which preset to try first.

Run on the CPU with one argument:
    page                    the catalogue's needs and how many entries each has; the page is one screen and is the
                            text of this build's entries; every entry names a callable and an example that runs
    as_written              the preset for a program nothing is known about: vm.FAST by name; with its knobs, a
                            list without the lowering that traces early, run on a small function
    convolution_inference   the preset for convolutions with their batch norms: its pass list by name; on a small
                            detector without the lowering, results and stores equal to eager's, 1 region run per
                            call (none with stores=False: the head's store ends the block), the pools cascaded,
                            and the row that says why the convolutions stay as traced off CUDA
    decode_step             the preset for a decode step over a static cache: the recipe's pass list by name,
                            with a keyword of a pass and one of the engine handed through; on a small decoder
                            with its kernels' fallbacks (no kernel launches on the CPU), results within tolerance
                            of eager's, 1 region run per call, and what its passes say they put in
    greedy_decode           the preset for greedy decoding with early exit: the recipe's pass list by name, with
                            its keywords handed through
    kernels                 the attention and small-batch linear kernel passes of torch.vm.kernels on a small
                            step without a lowering: logits and cache equal to eager's, 1 region run per call,
                            and the rows that say why the kernels stay out off CUDA
    suggest                 presets.suggest on three small callables: a detector, a decode step, a plain function
    numbers                 torch.vm.library.numbers("cpu"): the keys it measures, one sentence each, what it
                            leaves out without a device (the times are this machine's and are not compared)
    host                    torch.vm.library.host: huge_pages() twice and what its reports hold, after_calls(3)
                            over four calls, and what it says where the kernel's setting is `never` (what it did
                            on this machine is not compared)
"""

import subprocess
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._look import region_runs, same
from ._tinylm import TinyDecoder


__all__: list[str] = []


vm = torch.vm


class _Detector(nn.Module):
    """Two convolutions with their batch norms, a pyramid of pools, and a
    head that keeps the size of its grid on itself at every call."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(0.1),
        )
        self.body = nn.Sequential(
            nn.Conv2d(8, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(0.1),
        )
        self.pools = nn.ModuleList([nn.MaxPool2d(k, 1, k // 2) for k in (5, 9, 13)])
        self.head = nn.Conv2d(32, 4, 1)
        self.grid = None

    def forward(self, image):
        feat = self.body(self.stem(image))
        feat = torch.cat([feat, *[pool(feat) for pool in self.pools]], dim=1)
        out = self.head(feat)
        self.grid = (out.shape[-2], out.shape[-1])
        return out.sigmoid()


class _Step(nn.Module):
    """One layer of a decoder as one step over a key/value cache of fixed
    size: the cache and the position are tensors written in place."""

    def __init__(self, vocab=50, width=32, heads=4, slots=16):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, 64, bias=False)
        self.up = nn.Linear(width, 64, bias=False)
        self.down = nn.Linear(64, width, bias=False)
        self.head = nn.Linear(width, vocab, bias=False)
        self.heads, self.slots = heads, slots

    def new_cache(self, rows):
        size = (rows, self.heads, self.slots, self.q.out_features // self.heads)
        return torch.zeros(size), torch.zeros(size), torch.zeros(1, dtype=torch.long)

    def forward(self, tokens, cache):
        keys, values, position = cache
        x = self.embed(tokens)
        rows = x.shape[0]
        keys.index_copy_(2, position, self.k(x).view(rows, self.heads, 1, -1))
        values.index_copy_(2, position, self.v(x).view(rows, self.heads, 1, -1))
        seen = (torch.arange(self.slots) <= position).view(1, 1, 1, -1)
        query = self.q(x).view(rows, self.heads, 1, -1)
        attended = F.scaled_dot_product_attention(query, keys, values, attn_mask=seen)
        x = x + attended.reshape(rows, -1)
        x = x + self.down(F.silu(self.gate(x)) * self.up(x))
        position.add_(1)
        return self.head(x)


def _names(passes):
    return [
        getattr(p, "name", None) or getattr(p, "__name__", None) or repr(p)
        for p in passes
    ]


def _notes(g, *words):
    text = vm.explain(g, view="fx")
    found = {
        line.strip()
        for line in text.splitlines()
        if "note:" in line and any(w in line for w in words)
    }
    return sorted(found), text


if __name__ == "__main__":
    from torch.vm import library
    from torch.vm.library import presets

    which = sys.argv[1] if len(sys.argv) > 1 else "page"
    torch.manual_seed(0)
    early = {"regions": {"at": 8, "observe": 2}}

    if which == "page":
        entries = library.catalog()
        print(f"the catalogue: {len(entries)} entries under {len(library.NEEDS)} needs")
        for key, heading, _ in library.NEEDS:
            print(f"  {heading}: {sum(e['group'] == key for e in entries)}")
        page = library.page(entries)
        lines = page.splitlines()
        print(
            f"the page: {len(lines)} lines, the longest {max(map(len, lines))} wide (one screen: at most "
            f"{library.PAGE_LINES} by {library.PAGE_WIDTH})"
        )
        ran = subprocess.run(
            [sys.executable, "-m", "torch.vm", "library"],
            capture_output=True,
            text=True,
        )
        print(
            f"python -m torch.vm library prints the page of this build's entries: {ran.stdout == page}"
        )
        modules = [{**e, "group": library._need(e)[0]} for e in library.live()]
        print(
            f"the table that ships is what the library's modules list: {entries == modules}"
        )
        knobs = 0
        for e in entries:
            parameters, hands_on, module = library.knobs_of(library.resolve(e["name"]))
            knobs += sum(
                k in parameters or hands_on or hasattr(module, k) for k in e["knobs"]
            )
        listed = sum(len(e["knobs"]) for e in entries)
        print(
            f"every name is a callable; knobs that are parameters of it, keywords it hands on or settings of its module: {knobs} of {listed}"
        )
        from .__main__ import RUNS

        runs = {" ".join(r) for r in RUNS}
        print(
            f"entries whose example is a run of python -m torch.vm.examples: "
            f"{sum(e['example'] in runs for e in entries)} of {len(entries)}"
        )

    elif which == "as_written":
        print(f"as_written() = {_names(presets.as_written())}")
        print(
            f"the names of vm.FAST: {_names(presets.as_written()) == _names(vm.FAST)}"
        )
        passes = presets.as_written(
            stores=True, lower=False, regions={"at": 3, "observe": 1}, pure_calls=1
        )
        print(
            f"as_written(stores=True, lower=False, regions=..., pure_calls=1) = {_names(passes)}"
        )
        weight = torch.randn(8, 8)

        def f(x):
            return ((x @ weight).tanh() * 2.0 + 1.0).relu().sum(-1)

        g = vm(f, passes=passes)
        with torch.no_grad():
            for _ in range(6):
                g(torch.randn(4, 8))
            before, differ = region_runs(g), 0
            for _ in range(12):
                x = torch.randn(4, 8)
                differ += not same(f(x), g(x))
        print(
            f"12 calls: differ from eager {differ}; region runs per call {(region_runs(g) - before) / 12:.1f}"
        )

    elif which == "convolution_inference":
        print(f"convolution_inference() = {_names(presets.convolution_inference())}")
        for stores in (True, False):
            eager, model = _Detector().eval(), _Detector().eval()
            model.load_state_dict(eager.state_dict())
            passes = presets.convolution_inference(stores=stores, lower=False, **early)
            g = vm(lambda x: model(x), passes=passes)
            with torch.no_grad():
                for _ in range(20):
                    g(torch.randn(2, 3, 16, 16))
                before, differ = region_runs(g), 0
                for _ in range(12):
                    x = torch.randn(2, 3, 16, 16)
                    ok = same(eager(x), g(x)) and eager.grid == model.grid
                    differ += not ok
            runs = (region_runs(g) - before) / 12
            print(
                f"stores={stores}, lower=False, on the CPU: 12 calls, differ from eager (results and the grid the "
                f"head keeps) {differ}; region runs per call {runs:.1f}"
            )
            if stores:
                notes, text = _notes(g, "fuse_convolutions", "cascade_pools")
                for note in notes:
                    print(f"  {note}")
                pools = text.count("max_pool2d_with_indices.default(")
                print(f"  max pools in the region's graph: {pools} (the model has 3)")

    elif which == "decode_step":
        import copy

        from torch.vm.library import decode_step as recipe

        print(f"decode_step() = {_names(presets.decode_step())}")
        print(
            f"the list of torch.vm.library.decode_step.passes(): {_names(presets.decode_step()) == _names(recipe.passes())}"
        )
        passes = presets.decode_step(
            fallback=True, head_dims=(16,), max_rows=4, **early
        )
        mine = [p for p in passes if "max_rows" in repr(p)]
        regions = next(p for p in passes if getattr(p, "name", "") == "regions")
        print(
            f"decode_step(fallback=True, head_dims=(16,), max_rows=4, regions=...): {mine[0]!r}; regions at call {regions.at}"
        )
        try:
            presets.decode_step(no_such_knob=1)
        except TypeError as e:
            print(f"an unknown keyword: TypeError: {str(e).split(':')[0]}")
        net = TinyDecoder().eval()
        twin = copy.deepcopy(net)
        g = vm(lambda ids: net(ids), passes=passes)
        off = 0
        with torch.no_grad():
            for call in range(40):
                if call % 20 == 0:
                    net.put_back(3)
                    twin.put_back(3)
                ids = torch.randint(0, 96, (2, 1))
                before = region_runs(g)
                have, want = g(ids), twin(ids)
                top = want.abs().max().item()
                off += (have - want).abs().max().item() > vm.tolerance(want.dtype) * top
                ran = region_runs(g) - before
        print(
            f"on the CPU, every kernel's fallback: 40 steps, further from eager than vm.tolerance {off}; region runs in "
            f"the last call {ran}"
        )
        for note in _notes(g, "fuse_skinny_linear", "fuse_attention_step")[0]:
            if " launch" in note and "compared" not in note:
                print(f"  {note.split('(forward): ', 1)[-1]}")

    elif which == "greedy_decode":
        from torch.vm.library import greedy_decode as recipe

        print(f"greedy_decode() = {_names(presets.greedy_decode())}")
        print(
            f"the list of torch.vm.library.greedy_decode.passes(): {_names(presets.greedy_decode()) == _names(recipe.passes())}"
        )
        plain = presets.greedy_decode(running_rows=None, lower=None, regions={"at": 3})
        regions = next(p for p in plain if getattr(p, "name", "") == "regions")
        print(
            f"greedy_decode(running_rows=None, lower=None, regions=...) = {_names(plain)[8:]} behind the engine's passes; regions at call {regions.at}"
        )
        try:
            presets.greedy_decode(lower="other")
        except ValueError as e:
            print(f"a value a keyword does not have: ValueError: {e}")

    elif which == "kernels":
        from torch.vm import kernels

        added = (kernels.fuse_attention, kernels.fuse_linears)
        print(f"behind the engine's passes: {_names(added)}")
        eager, model = _Step().eval(), _Step().eval()
        model.load_state_dict(eager.state_dict())
        theirs, mine = eager.new_cache(2), model.new_cache(2)
        passes = (*presets.as_written(lower=False, **early), *added)
        g = vm(lambda tokens: model(tokens, mine), passes=passes)
        differ = 0
        with torch.no_grad():
            for n in range(15):
                tokens = torch.randint(0, 50, (2,))
                ok = same(eager(tokens, theirs), g(tokens))
                differ += not (ok and same(theirs, mine))
                if n == 11:
                    before = region_runs(g)
        print(
            f"on the CPU: 15 steps, differ from eager (logits and the cache) {differ}; region runs "
            f"per call {(region_runs(g) - before) / 3:.1f}"
        )
        for note in _notes(g, "fuse_attention", "fuse_linears")[0]:
            print(f"  {note}")

    elif which == "suggest":
        hidden = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 2))

        def plain(x):
            return hidden(x).relu()

        print(f"a detector: {presets.suggest(_Detector().eval())}")
        print(f"a decode step: {presets.suggest(_Step())}")
        print(f"a function over two Linear layers: {presets.suggest(plain)}")
        for cuts, kernels in (
            (["store"], []),
            ([], ["aten::cudnn_convolution"]),
            ([], ["aten::scaled_dot_product_attention"]),
            (["changing-size"], []),
        ):
            print(
                f"the profile's lookup: cuts {cuts}, kernels {kernels} -> {presets.named(cuts, kernels)}"
            )
        print(
            "with the piece in the pass list: "
            f"{presets.named([], ['aten::cudnn_convolution'], '(*vm.DEFAULT_PASSES, fuse_convolutions)')}"
        )

    elif which == "numbers":
        data = library.numbers("cpu")
        rows = data["rows"]
        print(f"measured on {data['device']}: {', '.join(r['key'] for r in rows)}")
        print(
            f"rows with one sentence each: {sum(r['says'].endswith('.') for r in rows)} of {len(rows)}; "
            f"rules among them: {sum(r['says'].startswith('RULE: ') for r in rows)}"
        )
        print(f"left out without a device: {len(data['left_out'])}")
        from torch.vm.library import _numbers

        for line in _numbers.render(data).splitlines():
            print(f"~ {line}")

    elif which == "host":
        from unittest import mock

        from torch.vm.library import host

        first, second = host.huge_pages(), host.huge_pages()
        whole = all(r.asked % host.PAGE == 0 for r in (first, second))
        within = all(0 <= r.collapsed <= r.asked for r in (first, second))
        print(
            f"huge_pages() twice: two reports of {type(first).__name__}; whole huge pages asked for: {whole}; "
            f"no more in huge pages than asked for: {within}; a sentence each: {bool(first.said and second.said)}"
        )
        behind = host.after_calls(3)
        print(
            f"after_calls(3), a report behind each of four calls: {[behind() is not None for _ in range(4)]}"
        )
        with (
            mock.patch.object(host.sys, "platform", "linux"),
            mock.patch.object(host, "_setting", lambda: "never"),
        ):
            off = host.huge_pages()
        print(
            f"where the kernel's setting is never: asked for {off.asked} bytes; said: {off.said}"
        )
        print(f"~ here: {first.said}")
