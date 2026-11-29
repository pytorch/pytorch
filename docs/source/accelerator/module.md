# Python Device Module

## Background

Besides the C++ side of an accelerator integration, every backend also needs a
Python module. This is what users import as `torch.<device_type>` (for example
`torch.cuda`) and what device-agnostic core code resolves through
`torch.get_device_module(device)`, which looks up the attribute on the `torch`
package by device type name (`torch/__init__.py`).

The lookup is by exact attribute name and most of it happens at call time via
`getattr`, so a new backend must provide the right names, not just similar
ones. `torch.cuda` is the de facto shape of this contract, and the
`torch_openreg` reference backend
(`test/cpp_extensions/open_registration_extension/torch_openreg`) is the
minimal implementation of it for a `PrivateUse1` device. This page lists the
members a device module is expected to provide and who calls them. For the C++
hooks see `hooks`, for stream and device guards see `guard`.

## Design

### Registration

The extension registers its module with
`torch._register_device_module("<device_type>", module)`
(`torch/__init__.py`). After that call succeeds, `torch.<device_type>` and
`torch.get_device_module("<device_type>")` both resolve, and
`torch.device("<device_type>:0")` works everywhere device strings are accepted.
Calling it twice for the same device type raises.

### Core-required members

These are called directly by PyTorch core after resolving the module. A
missing name fails at call time, not at import time, so integration tests
should cover these paths explicitly.

| Member | Kind | Called by | Notes |
| --- | --- | --- | --- |
| `is_available()` | function | `torch.accelerator.is_available()` | Must answer without initializing the runtime (fork safety) |
| `device_count()` | function | `torch.accelerator.device_count()`, `torch.random.fork_rng` | Same fork-safety requirement |
| `init()` | function | public entry, mirrors `torch.cuda.init` | Brings up the runtime |
| `is_initialized()` | function | backend tests and tooling | Whether the runtime is up |
| `_lazy_call(cb, seed=None)` | function | `torch.accelerator` RNG helpers | Queues `cb` until the runtime initializes, so pre-fork seeding does not poison `fork()`; see the note in `accelerator.md` |
| `set_device(device)` | function | device-agnostic helpers (e.g. `torch.distributed`) | Binds the current thread to a device |
| `current_device()` | function | device-agnostic helpers (e.g. `torch.distributed`) | Active device index for this thread |
| `device` | class | context managers in user and framework code | `with torch.<device>.device(idx): ...` |
| `get_rng_state(device=None)` | function | `torch.random.fork_rng`, `torch._inductor.cudagraph_utils` | Byte state of the device default generator |
| `set_rng_state(state, device=None)` | function | same callers | Restores what `get_rng_state` returned |
| `manual_seed(seed)` / `manual_seed_all(seed)` | function | `torch.random.manual_seed` path and ecosystem seed helpers | Seed the device default generators |
| `get_device_properties(device)` | function | capability and memory queries in distributed and checkpoint code | Object with name, capability, memory fields |
| `current_stream(device=None)` | function | graph capture and device-agnostic stream queries | Returns the module's `Stream` subclass instance |

### Ecosystem-parity members

Core does not require these, but most downstream tools (accelerate, DeepSpeed,
torchtitan, torchao, ...) probe them by name when the device is selected.
Mirroring the corresponding `torch.cuda` names is the practical way to stay
compatible; see `torch/cuda/__init__.py`, `torch/cuda/random.py` and
`torch/cuda/memory.py` for the reference surface.

| Group | Representative names |
| --- | --- |
| Streams and events | `Stream`, `StreamContext`, `Event`, `stream`, `set_stream`, `default_stream`, `get_stream_from_external` |
| Memory management | `empty_cache`, `memory_allocated`, `max_memory_allocated`, `memory_reserved`, `max_memory_reserved`, `reset_peak_memory_stats`, `memory_stats`, `memory_snapshot`, `mem_get_info` |
| RNG extras | `get_rng_state_all`, `set_rng_state_all`, `initial_seed`, `default_generators` |
| Device info | `get_device_name`, `get_device_capability`, `can_device_access_peer`, `synchronize`, `ipc_collect` |
| Mixed precision | module `amp` with `get_amp_supported_dtype()` (see `amp`) |
| CUDA-graph equivalents | `graphs`, `make_graphed_callables`, `set_capture_error_stream` where the device supports graph capture |

## Implementation

`torch_openreg` keeps the whole required surface in three small files:

```
test/cpp_extensions/open_registration_extension/torch_openreg/torch_openreg/openreg/
    __init__.py    # device (context class), is_available, device_count,
                   # current_device, set_device, init, is_initialized, _lazy_init
    random.py      # get_rng_state, set_rng_state, manual_seed, manual_seed_all,
                   # initial_seed
    amp/__init__.py  # get_amp_supported_dtype
```

Follow these rules when implementing the module:

1. Import must not initialize the device runtime. All state-touching functions
   go through the lazy-init latch (see `_lazy_init` in `openreg/__init__.py`
   and `torch/cuda/__init__.py`), consistent with the fork-safety note in
   `accelerator.md`.
2. Keep names exact. Core resolves members with `getattr(module, name)`; for
   example `check_rng_state_for_cudagraphs` in
   `torch/_inductor/cudagraph_utils.py` skips CUDA-graph capture when
   `get_rng_state` or `set_rng_state` is not callable. An alias under a
   different name does not help.
3. `get_rng_state` and `set_rng_state` must round-trip exactly, since
   `torch.random.fork_rng` saves and restores state across `fork()`.
4. Return module-owned `Stream` and generator objects so that the C++ guards
   from `guard` and the `torch.accelerator` stream APIs accept them.
5. Reuse the device index parsing helpers (`torch._C._nn._parse_to` style or
   `torch.cuda._utils._get_device_index`) so that `"cuda-like"` arguments
   (`torch.device` objects, indices, `None`) behave the same as on CUDA.
