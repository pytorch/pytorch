"""Measure warm Dynamo frame-cache lookups and ShapesSpec compile counts.

Run with the baseline and candidate PyTorch builds under the same Python and
hardware. The guardless case deliberately uses an unsafe guard filter and
always calls the compiled function with the same input.
"""

import argparse
import statistics
import timeit

import torch
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch.fx.experimental.dynamic_spec import ShapesSpec, ShapeVar, TensorSpec


def pointwise(x):
    return x + 1


def make_spec():
    return ShapesSpec({"x": TensorSpec([4, ShapeVar("F", min=64, max=69)])})


def warm_latency(iterations, repeats, *, guardless, spec=None):
    torch._dynamo.reset()
    options = (
        {"guard_filter_fn": torch.compiler.skip_all_guards_unsafe}
        if guardless
        else None
    )
    compiled = torch.compile(
        pointwise, backend="eager", fullgraph=True, options=options, dynamic_shapes=spec
    )
    x = torch.ones(4, 68)
    for _ in range(100):
        compiled(x)

    (entry,) = _debug_get_cache_entry_list(pointwise)
    root = entry.guard_manager.root
    # Match RootGuardManager::has_no_guards(), including accessor-only roots.
    guarded = bool(
        root.get_leaf_guards()
        or root.get_accessors()
        or root.get_epilogue_lambda_guards()
    )
    if guarded == guardless:
        raise RuntimeError("The warm entry did not have the requested guard state")
    samples = timeit.repeat(lambda: compiled(x), number=iterations, repeat=repeats)
    return statistics.median(samples) * 1e6 / iterations


def compile_count(wrappers, *, fresh_specs):
    torch._dynamo.reset()

    graphs = 0

    def backend(gm, example_inputs):
        nonlocal graphs
        graphs += 1
        return gm.forward

    shared = make_spec()
    x = torch.ones(4, 68)
    with torch._dynamo.config.patch(accumulated_recompile_limit=wrappers + 1):
        for _ in range(wrappers):
            spec = make_spec() if fresh_specs else shared
            compiled = torch.compile(
                pointwise, backend=backend, fullgraph=True, dynamic_shapes=spec
            )
            compiled(x)
    return graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--wrappers", type=int, default=16)
    args = parser.parse_args()
    if min(args.iterations, args.repeats, args.wrappers) < 1:
        parser.error("iterations, repeats, and wrappers must be positive")

    print(f"PyTorch {torch.__version__} ({torch.version.git_version})")
    for guardless in (False, True):
        label = "guardless" if guardless else "guarded"
        latency = warm_latency(args.iterations, args.repeats, guardless=guardless)
        print(f"warm no-spec {label}: {latency:.3f} us/call")
    latency = warm_latency(
        args.iterations, args.repeats, guardless=False, spec=make_spec()
    )
    print(f"warm shared spec guarded: {latency:.3f} us/call")
    for fresh_specs in (False, True):
        label = "fresh equivalent specs" if fresh_specs else "one shared spec"
        count = compile_count(args.wrappers, fresh_specs=fresh_specs)
        print(f"{label}: {count} compilations across {args.wrappers} wrappers")


if __name__ == "__main__":
    main()
