---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  execution_timeout: 30
  execution_show_tb: True
  merge_streams: True
---

```{code-cell}
:tags: [remove-cell]
import torch

import header_code

torch._logging.set_logs(graph_breaks=True)
```

# Common Graph Breaks

Below are some common graph breaks and some workarounds.

## Incorrect Code
Your code might contain errors (meaning it doesn't execute even without `torch.compile`). In the example below, there's a typo in the `torch.sin` call due to an extra argument. **Always disable `torch.compile` to check if the code runs correctly.**


```{code-cell}
@torch.compile
def fn(x):
    y = torch.sin(x, x)
    return y

try:
    fn(torch.ones(3, 3))
except Exception as e:
    pass
```

Dynamo makes a best-effort attempt to hint if a graph break is caused by your code.
But it can still sometimes be difficult to tell from the logs if the graph break is caused by an error in your code,
is a more complicated graph break, or is a `torch.compile` bug. In order to differentiate, we recommend trying to run your code without `torch.compile` to see if you still get the error reported by the graph break.

You can also use `torch.compiler.set_stance("force_eager")` to quickly disable `torch.compile` without needing to modify the `torch.compile` call:

```{code-cell}
@torch.compile
def fn(x):
    y = torch.sin(x, x)
    return y

try:
    with torch.compiler.set_stance("force_eager"):
        fn(torch.ones(3, 3))
except Exception as e:
    print(e)
```

See https://docs.pytorch.org/tutorials/recipes/torch_compiler_set_stance_tutorial.html#crashing-sooner for more examples of `set_stance` usage for debugging.

## Data-dependent operations

`torch.compile` graph breaks on data-dependent operations such as data-dependent control flow (if-statements, loops with tensors) and direct tensor data accesses (`.item`, `.data_ptr`).

```{code-cell}
@torch.compile
def fn(x):
    y = x.sum()
    if y > 0:
        return x + y.item()
    return x - y.item()

print(fn(torch.ones(3, 3)))
```

The general workaround for these graph breaks is to avoid doing data-dependent operations. Some specific workarounds are:

- If your control flow doesn't actually depend on data values, consider modifying your code to perform control flow on constants.


```{code-cell}
# old
x = torch.randn(3, 3)
@torch.compile
def fn(y):
    if x.sum() > 0:
        return y + x
    else:
        return y - x

print(fn(torch.ones(3, 3)))
```

```{code-cell}
# new
x = torch.randn(3, 3)
cond = (x.sum() > 0).item()
@torch.compile
def fn(y):
    if cond:
        return y + x
    else:
        return y - x

print(fn(torch.ones(3, 3)))
```

- Use higher-order ops like {ref}`cond` in place of data-dependent control flow


```{code-cell}
# old
@torch.compile
def fn(x):
    if x.sum() > 0:
        return x + 1
    return x - 1

print(fn(torch.ones(3, 3)))
```

```{code-cell}
# new
@torch.compile
def fn(x):
    return torch.cond(
        x.sum() > 0,
        lambda x: x + 1,
        lambda x: x - 1,
        (x,),
    )

print(fn(torch.ones(3, 3)))
```

- If you have a `.item()` call, try `torch._dynamo.config.capture_scalar_outputs = True`
or `TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1`.
- Wrap problematic parts of the function in a custom operator

## Printing and logging

Printing, logging, and issuing warnings can cause graph breaks. If selected calls can safely
run at the end of the compiled region, register them together with
`torch._dynamo.config.reorderable_logging_functions`. Apply the policy with
`torch._dynamo.config.patch` at the workload entry point and keep the context active when
calling the compiled function, since tracing can happen on the first call or on a later call
that triggers recompilation.

For example, this policy defers calls to `print` and to Transformers' `warning_once` method
across loggers that use that method. The method still controls whether the warning has
already been emitted.

```python
import logging

import torch
from transformers.utils import logging as transformers_logging

logger = transformers_logging.get_logger(__name__)


def workload(x):
    y = x + 1
    logger.warning_once("Running the compiled workload")
    print("Computed", y)
    return y * 2


with torch._dynamo.config.patch(
    reorderable_logging_functions={print, logging.Logger.warning_once},
):
    compiled_workload = torch.compile(workload, backend="eager", fullgraph=True)
    compiled_workload(torch.ones(4))
```

Create the logger outside the compiled function and register the method that the workload
calls directly. Register a bound method such as `logger.warning_once` to scope the policy to
one logger, or register the method on its class to cover all loggers using that implementation.
Reorderable calls must return `None`, take only positional arguments, and use tensors,
constants, or format strings as arguments. Keep calls that depend on their original timing
out of the policy. For example, if a tensor is mutated later in the compiled region, the
deferred call may see its updated value.

If a call can be skipped entirely, use `torch.compiler.is_compiling()` or
`torch._dynamo.config.ignore_logging_functions`. See
[skipping functions](programming_model.fullgraph_true.skipping_functions) for details.
