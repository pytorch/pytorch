(torch.compiler_precompile)=

# Ahead-of-Time Compilation with torch.precompile

:::{warning}
`torch.precompile` is a prototype API. Its signatures, error types and artifact
format may change between releases without a deprecation cycle.
:::

`torch.precompile` compiles a function ahead of time. One process captures the
function while it runs and writes the compiled result to two files. Another
process loads those files and runs the function without compiling anything.

`torch.compile` compiles in the process that runs the model, on the first call
and again whenever a new input shape or code path shows up. `torch.precompile`
moves that work into a capture step. The serving or training job that loads the
result starts without a compile on its first calls. By default it never compiles
at all: a call that the capture did not cover raises an error instead.

`torch.precompile` is a short name for the `torch.compiler.precompile` module;
the two are the same object. The {ref}`API reference <torch.compiler_api>` lists
every function and class.

## Quick start

Put the function to compile in a module that both processes can import. It
takes the model as an argument:

```python
# steps.py
import torch.nn.functional as F


def step(model, x, normalize=False):
    y = model(x)
    if normalize:
        y = y / y.norm()
    return y


def train_step(model, x, target):
    return F.mse_loss(model(x), target)
```

Capture it. Inside the `with` block, call the capture object exactly as you
would call `step`. Each call runs for real, returns its result, and adds what it
compiled to the capture. The two files are written when the block exits:

```python
# capture.py
import torch
from steps import step

model = torch.nn.Linear(4, 4)

with torch.precompile.capture(
    step, artifact_path="step_compiled.py", cache_path="step_compiled.cache"
) as cap:
    y = cap(model, torch.randn(3, 4))
```

Load the files in the process that serves the model:

```python
# serve.py
import torch

model = torch.nn.Linear(4, 4)  # load your own weights here

f = torch.precompile.load("step_compiled.py", "step_compiled.cache")
y = f(model, torch.randn(3, 4))
```

Three things to know about this example:

- **The function must be importable.** `step` is defined at module level in
  `steps.py`, and the loaded artifact imports `steps` by name. A function defined
  in the capturing script itself (`__main__`) can be captured, but `load` refuses
  the result in every process, the capturing one included.
- **The artifact holds no weights.** The model is an argument, so you pass it
  again when you call the loaded function. It can hold different weights, such
  as a newer checkpoint, but it must have the same parameters and buffers.
- **Both files are executable input.** `step_compiled.py` is Python source that
  `load` executes, and `step_compiled.cache` holds pickled data and compiled
  kernels that `load` restores. Load only artifacts that you produced or that
  you trust.

## A capture records what your calls run

A capture does not analyze `step` in the abstract. It records every graph that
is compiled while your calls run: one per input shape, per branch taken, and per
piece of a function that a graph break splits. The loaded function picks among
these captured variants by their guards, as `torch.compile` does.

So make the calls that the serving process will make:

```python
# capture_variants.py
import torch
from steps import step

model = torch.nn.Linear(4, 4)

with torch.precompile.capture(
    step, artifact_path="step_compiled.py", cache_path="step_compiled.cache"
) as cap:
    for batch in (1, 3, 5):
        cap(model, torch.randn(batch, 4))
    cap(model, torch.randn(3, 4), normalize=True)

print(cap.summary())
# 1 frame (0 from graph breaks), 3 guarded codes, 3 backend graphs, 1 value-pinned source
```

**Shapes.** A dimension that the capture saw at one size is compiled for that
size only. Once the capture sees it at a second size, it compiles the dimension
as dynamic, so the calls above also cover batches of 2, 7 and 100. A dynamic
dimension does not cover sizes 0 and 1: the artifact above serves a batch of 1
only because the capture made a call with one.

`tracer=torch.precompile.DynamoTracer(dynamic=True)` makes input dimensions
dynamic from the first call, with two limits. A dimension of size 0 or 1 in that
call stays fixed. Dimensions of equal size in that call are tied together: a
first batch of 4 here would be tied to the 4 input features of the model, which
are fixed, so the artifact would serve only batches of 4.

**Branches.** `normalize=True` takes a different path through `step`, so it is a
variant of its own. A value of `normalize` that no call used is not covered.

**The summary.** `cap.summary()` returns a
{class}`~torch.compiler.precompile.PrecompileSummary` that reports what was
captured and what was not: frames that were skipped, calls that raised, and
guards that could not be saved.

(torch.compiler_precompile_misses)=

## Calls that the artifact does not cover

By default, nothing compiles when the loaded function runs. A call that no
captured variant covers raises {class}`~torch.compiler.PrecompileError`:

```python
# serve_miss.py
import torch

model = torch.nn.Linear(4, 4)
f = torch.precompile.load("step_compiled.py", "step_compiled.cache")

f(model, torch.randn(7, 4))  # served: the batch dimension is dynamic

try:
    f(model, torch.randn(1, 4), normalize=True)  # never captured
except torch.compiler.PrecompileError as e:
    print(e)
    # precompile: no captured variant of 'step' matches this call (3 captured). ...
```

The fix is to capture again with a call that covers the missing case.

Because a miss shows up in the serving process, the capture refuses to write an
artifact that it already knows to be incomplete, for example when one of the
calls in the block raised. The
{ref}`API reference <torch.compiler_api>` describes these checks, how to turn
them off, and `load(..., allow_serve_time_compiles=True)`, which lets some
artifacts compile a missed call instead of raising.

To check that a process compiles no graphs, run it under
{func}`torch.compiler.precompile.no_compilation`. An attempt to trace or compile
a graph, or to compile, benchmark or autotune one of Inductor's Triton kernels,
then raises `PrecompileError`:

```python
# serve_no_compilation.py
import torch

model = torch.nn.Linear(4, 4)
f = torch.precompile.load("step_compiled.py", "step_compiled.cache")

with torch.precompile.no_compilation():
    y = f(model, torch.randn(3, 4))
```

`no_compilation` does not cover two things. Inductor's C++ kernels, which the
default backend generates on CPU, are rebuilt with the C++ compiler when the
host cannot reuse the ones in the cache file. Triton kernels that your own code
launches with `@triton.jit` are compiled as usual.

## Training

A capture compiles the backward graph whenever gradients are enabled, so a
training step is captured the same way. Call `backward()` on the result as
usual:

```python
# capture_train.py
import torch
from steps import train_step

model = torch.nn.Linear(4, 4)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

with torch.precompile.capture(
    train_step, artifact_path="train_compiled.py", cache_path="train_compiled.cache"
) as cap:
    optimizer.zero_grad()
    loss = cap(model, torch.randn(8, 4), torch.randn(8, 4))
    loss.backward()
    optimizer.step()
```

```python
# train.py
import torch

model = torch.nn.Linear(4, 4)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
train_step = torch.precompile.load("train_compiled.py", "train_compiled.cache")

for _ in range(3):
    optimizer.zero_grad()
    loss = train_step(model, torch.randn(8, 4), torch.randn(8, 4))
    loss.backward()
    optimizer.step()
```

The grad mode is part of what a variant is compiled for. Run the loaded function
under the grad mode of the capture: an artifact captured with gradients enabled
does not cover a call under `torch.no_grad()`, and the reverse.

## Backends and compile options

`capture` takes the same `backend`, `mode` and `options` arguments as
{func}`torch.compile`, and applies them to every graph it compiles:

```python
# capture_backend.py
import torch
from steps import step

model = torch.nn.Linear(4, 4)

with torch.precompile.capture(
    step,
    artifact_path="step_aot_eager.py",
    cache_path="step_aot_eager.cache",
    backend="aot_eager",
) as cap:
    cap(model, torch.randn(3, 4))
```

`"inductor"` is the default. `"aot_eager"` skips code generation and is useful
for debugging. A custom backend can be captured if it compiles through
AOTAutograd or returns a serializable callable; see
{func}`torch.compiler.precompile.capture` for the exact requirements.

## Saving during a long capture

The artifact is normally written when the `with` block exits. In a long capture
loop, call `cap.save()` inside the block to write what has been captured so far.
If the job dies later, the last saved artifact still loads:

```python
# capture_save.py
import torch
from steps import step

model = torch.nn.Linear(4, 4)

with torch.precompile.capture(
    step, artifact_path="step_compiled.py", cache_path="step_compiled.cache"
) as cap:
    for batch in (1, 3, 5):
        cap(model, torch.randn(batch, 4))
        cap.save()
```

## How it differs from AOTInductor

{ref}`AOTInductor <torch.compiler_aot_inductor>` compiles a model exported with
{func}`torch.export.export` into a package that can also run without Python.
`torch.precompile` stays in Python. It follows `torch.compile` semantics, so
Python control flow, graph breaks and several input shapes are captured as
variants instead of having to fit one exported graph. Choose AOTInductor to
deploy outside Python, and `torch.precompile` to remove compilation from a
Python job.

(torch.compiler_precompile_migrating)=

## Migrating from `aot_compile`

`torch.precompile` replaces the
{ref}`torch.compile(...).aot_compile() <torch.compiler_aot_compile>` API, which is
deprecated since PyTorch 2.17 and will be removed in 2.19.

| With `aot_compile` | With `torch.precompile` |
|---|---|
| `torch.compile(fn, fullgraph=True).aot_compile((args, kwargs))` | `with torch.precompile.capture(fn, artifact_path=..., cache_path=...) as cap: cap(*args, **kwargs)` |
| `compiled_fn.save_compiled_function(path)` | The two files are written when the block exits, or by `cap.save()`. |
| `torch.compiler.load_compiled_function(file)` | `torch.precompile.load(artifact_path, cache_path)` |
| `torch.compile(model, fullgraph=True).forward.aot_compile(...)`, then `compiled_fn(model, x)` | Capture a module-level `def step(model, x): return model(x)`, then call `f(model, x)`. |
| One compiled graph per `aot_compile` call | One capture holds every variant that its calls compile. |
| `fullgraph=True` is required | Graph breaks are captured too. |
| `backend=`, `mode=`, `options=` on `torch.compile` | The same arguments on `capture`. |
| A custom backend that returns a `SerializableCallable` | Pass the same backend to `capture`. Its class has to be importable where the artifact is loaded. |
| `dynamic=` on `torch.compile` | `tracer=torch.precompile.DynamoTracer(dynamic=...)`, or calls with two sizes. |
| `options={"guard_filter_fn": ...}` | `tracer=torch.precompile.DynamoTracer(guard_filter_fn=...)`. Add `require_no_risky_drops=False` when the filter drops a guard that the default filter keeps, as `torch.compiler.skip_all_guards_unsafe` does. Without it the capture raises when the block exits. |
| `external_data=` when saving and loading, `f_globals=` when loading | Not needed. Globals are read from the function's own module, which the artifact imports. A value that a closure held becomes an argument of the function. |
| `compiled_fn.disable_guard_check()` | There is no switch at call time. Drop the guards at capture with `DynamoTracer(guard_filter_fn=..., require_no_risky_drops=False)`. Two things differ. The filter also applies while the capture runs, so every call in the block runs the first variant: capture one variant per artifact. And a function that mutates an input still checks that its inputs do not share memory, and raises `PrecompileError` when they do. |
| `compile_on_one_rank` set around `aot_compile` | Set `torch.compiler.config.compile_on_one_rank` around the capture block. If the capture uses CUDA graphs, as with `mode="reduce-overhead"`, set it around `load` as well; `load` raises `StopIteration` without it. |
| Load the file if it exists, otherwise `aot_compile` and save in the same process | `load` if both files exist. Otherwise make the first calls in a `capture` block, which returns their results. The same process can then `load` the files it wrote only if the capture had no graph break; `cap.summary()` counts the frames that came from graph breaks. A capture with a graph break, or one that installs compiled code onto live functions, loads only in a fresh process. |

Two differences need a change in how the code is organized. The function has to
live in an importable module, so a closure or a function defined in a notebook
cell has to move into a file. And the artifact is two files, a Python source
file and a cache file, instead of one.

## Limitations

- The captured function must be a module-level function of a module that the
  loading process can import.
- An artifact loads only under the Python version and the PyTorch build that
  produced it. Capture a GPU artifact on the GPU model, and with the CUDA toolkit
  and Triton versions, of the hosts that load it: its kernels are compiled for
  them, and some artifacts check all three when they load.
- An artifact serves only what its capture ran. See
  {ref}`Calls that the artifact does not cover <torch.compiler_precompile_misses>`.
- Some captures, such as one with a graph break inside a submodule's `forward`,
  serve by installing compiled code onto the live functions, which cannot be
  undone in the same process. Such an artifact is refused once the source of
  those functions has changed. See
  {class}`~torch.compiler.precompile.PrecompiledRunnable`.
