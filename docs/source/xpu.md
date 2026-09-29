# torch.xpu
```{eval-rst}
.. automodule:: torch.xpu
```
```{eval-rst}
.. currentmodule:: torch.xpu
```

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    StreamContext
    can_device_access_peer
    clock_rate
    current_device
    current_stream
    device
    device_count
    device_of
    device_memory_used
    get_arch_list
    get_device_capability
    get_device_name
    get_device_properties
    get_gencode_flags
    get_stream_from_external
    init
    is_available
    is_bf16_supported
    is_initialized
    is_tf32_supported
    memory_usage
    power_draw
    set_device
    set_stream
    stream
    synchronize
    temperature
    utilization
```

## Random Number Generator
```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    get_rng_state
    get_rng_state_all
    initial_seed
    manual_seed
    manual_seed_all
    seed
    seed_all
    set_rng_state
    set_rng_state_all
```

## Streams and events
```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    Event
    Stream
```

## Graphs

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    is_current_stream_capturing
    graph_pool_handle
    XPUGraph
    graph
    make_graphed_callables
```

```{eval-rst}
.. automodule:: torch.xpu.memory
```
```{eval-rst}
.. currentmodule:: torch.xpu.memory
```

## Memory management
```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

     XPUPluggableAllocator
     caching_allocator_alloc
     caching_allocator_delete
     change_current_allocator
     empty_cache
     get_per_process_memory_fraction
     list_gpu_processes
     max_memory_allocated
     max_memory_reserved
     mem_get_info
     memory_allocated
     memory_reserved
     memory_snapshot
     memory_stats
     memory_stats_as_nested_dict
     reset_accumulated_memory_stats
     reset_peak_memory_stats
     set_per_process_memory_fraction
     MemPool
```

```{eval-rst}
.. automodule:: torch.xpu.profiler
```
```{eval-rst}
.. currentmodule:: torch.xpu.profiler
```

## Hardware metrics
```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

     available_metrics
     XpuMetric
     XpuMetricGroup
```

```{eval-rst}
.. toctree::
    :hidden:

    xpu.aliases.md
```

```{eval-rst}
.. currentmodule:: torch.xpu
```

```{eval-rst}
.. autoclass:: torch.xpu.use_mem_pool
```