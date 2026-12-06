"""Look-around helpers of the examples (copy what you need next to your own look script).

    EARLY, DEEP          pass lists that form regions after a few calls instead of at call 24
    report(g)            torch.vm.regions(g), one line per place, the noise taken out
    region_runs(g)       how many times a region of g has run so far (take it twice: the difference per call)
    same(a, b)           bit-for-bit equality of two results, structure included
    inductor_cache()     a temporary compile cache for an example that compiles on the CPU

Nothing here reaches into the engine: only torch.vm's public names.
"""

import os
import tempfile

import torch


__all__: list[str] = []


vm = torch.vm

# Regions early, for a short script: types are observed on the third call, the fourth call is traced, the
# fifth is the first to run a region. ONE round of widening purity through calls: enough when the tensor
# work is at most one call below the function given to torch.vm.
EARLY = vm.configure(vm.DEFAULT_PASSES, regions={"at": 3, "observe": 1}, pure_calls=1)
# The same with the stock five rounds (a model called through nn.Module.__call__ needs them). Traced on call 9.
DEEP = vm.configure(vm.DEFAULT_PASSES, regions={"at": 8, "observe": 2}, pure_calls=5)


def same(a, b):
    """Whether two results are the same value for value, in the same structure."""
    if isinstance(a, torch.Tensor):
        return (
            isinstance(b, torch.Tensor)
            and a.shape == b.shape
            and a.dtype == b.dtype
            and bool(torch.equal(a, b))
        )
    if isinstance(a, (list, tuple)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(same(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, dict):
        return (
            type(a) is type(b)
            and a.keys() == b.keys()
            and all(same(a[k], b[k]) for k in a)
        )
    return type(a) is type(b) and a == b


def rows(g, only=None):
    """torch.vm.regions(g) without what you cannot act on: calls that never ran, and a row
    said twice (a function has one control-flow graph per call site). `only`: names (substrings of the
    function's qualified name) to keep; None keeps everything."""
    seen, out = set(), []
    for r in vm.regions(g):
        if only is not None and not any(name in r["function"] for name in only):
            continue
        if r["state"] == "not movable" and "never ran" in r["why"]:
            continue
        key = (r["state"], r["where"], r["why"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def report(g, only=None, width=150):
    """Prints the places of `g`: regions first, then what is no region and why (the END of a `why` is the
    instruction that decides; what is in front of it is the chain of callers)."""
    listed = rows(g, only)
    for r in listed:
        if r["state"] == "region":
            misses = f" misses {r['misses']}" if r["misses"] else ""
            values = f" values {r['values']}" if r["values"] else ""
            notes = f" notes {r['notes']}" if r["notes"] else ""
            print(
                f"region      {r['where']}: {r['ops']} ops, {r['inputs']} inputs, {r['constants']} constants, {r['variants']} variant(s), {r['runs']} runs{misses}{values}{notes}"
            )
    for r in listed:
        if r["state"] != "region":
            why = r["why"]
            if len(why) > width:
                why = "... " + why[-width:]
            print(f"{r['state']:11s} {r['where']}: {why}")


def region_runs(g):
    """How many times a region of `g` has run so far. Taken before and after N calls, the difference over N is
    the number of region runs per call: the first thing to know about a configuration."""
    return sum(r["runs"] for r in vm.regions(g) if r["state"] == "region")


def inductor_cache():
    """An example that compiles with Inductor on the CPU keeps Inductor's files in a temporary directory,
    unless TORCHINDUCTOR_CACHE_DIR says where they go. (Changes no result.)"""
    if "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(
            prefix="torch_vm_examples_"
        )
    import torch._inductor.config

    # Inductor keeps precompiled C++ headers in its DEFAULT cache directory whatever the variable says.
    torch._inductor.config.cpp_cache_precompile_headers = False
