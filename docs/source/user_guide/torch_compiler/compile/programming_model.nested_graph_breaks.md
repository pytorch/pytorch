# Nested Graph Breaks

Summary:

- Nested graph breaks are enabled by default in open-source PyTorch.
- When possible, Dynamo resumes every inlined frame after a nested graph break instead of moving the break to each caller.
- Use `torch._dynamo.disable_nested_graph_breaks` to opt out for code that depends on the legacy behavior.

When Dynamo inlines a nested function call, it traces the callee as part of the caller's trace.
A **nested graph break** occurs when Dynamo hits a graph break in one of those calls.

```python
def inner(x):
    ...
    torch._dynamo.graph_break()  # nested graph break
    ...

@torch.compile
def outer(x):
    ...
    y = inner(x)
    ...
```

Recall that in `fullgraph=False`, [graph breaks are handled](programming_model.dynamo_core_concepts.graph_breaks) by compiling the FX graph that has been determined so far,
running the unsupported code in regular Python, then resuming tracing after the unsupported code with a new FX graph.

## Default behavior

When a graph break occurs in an eligible nested frame, Dynamo creates resume functions for that frame and its eligible callers.

```python
import torch

def inner1(x):
    x = x + 1
    torch._dynamo.graph_break()
    return x + 2

def inner2(x):
    x = x + 4
    x = inner1(x)
    return x + 8

@torch.compile
def f(x):
    x = x + 16
    x = inner2(x)
    return x + 32

f(torch.randn(3))
```

Dynamo traces from `f` through `inner2` into `inner1` and compiles the three additions before the break.
After the graph-break site runs in Python, the resume function for `f` calls the resume function for `inner2`, which calls the resume function for `inner1`.
Dynamo traces that resume chain as one more graph in this example. The following sketch shows the calls between the resume functions.

```python
def compiled_before_break(x):
    return x + 16 + 4 + 1

def resume_inner1(x):
    return x + 2

def resume_inner2(x):
    y = resume_inner1(x)
    return y + 8

def resume_f(x):
    y = resume_inner2(x)
    return y + 32

def compiled_f_semantics(x):
    x = compiled_before_break(x)
    torch._dynamo.graph_break()  # runs between the compiled regions
    return torch.compile(resume_f)(x)
```

Nested resumption requires every frame in the caller chain to be eligible for partial graph compilation.
It is unavailable for `fullgraph=True`, generators, and functions that Dynamo explicitly suppresses.
Depending on why resumption is unavailable, Dynamo propagates the break outward, skips the frame, or reports an error.

## Legacy behavior

Older versions of PyTorch could only resume the top-level function of a trace.
The same behavior applies when you [disable nested graph breaks](#disabling-nested-graph-breaks).

1. Dynamo traces from `f` until it reaches the break in `inner1`. It moves the break to the `inner2` call in `f`, compiles `x + 16`, and calls `inner2` in Python.
2. Dynamo starts a new trace at `inner2` and reaches the same break. It moves the break to the `inner1` call in `inner2`, compiles `x + 4`, and calls `inner1` in Python.
3. Dynamo traces `inner1` as a top-level function and handles its explicit graph break. As the calls return, Dynamo resumes `inner2` and then `f` after their respective calls.

In this example, the legacy behavior produces six graphs and reports the same break three times.
For a single break at nesting depth `N`, with `K` instructions leading to it, the legacy behavior can do up to `O(NK)` tracing work.
Nested resumption handles that break with `O(K)` tracing work and `O(N)` resume functions.

## Disabling nested graph breaks

Use `torch._dynamo.disable_nested_graph_breaks` as a decorator or context manager to restore the legacy behavior for a region.

```python
@torch._dynamo.disable_nested_graph_breaks
def inner2(x):
    return inner1(x)

with torch._dynamo.disable_nested_graph_breaks():
    compiled_fn(x)
```
