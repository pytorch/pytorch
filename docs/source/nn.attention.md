```{eval-rst}
.. role:: hidden
    :class: hidden-section
```

# torch.nn.attention

```{eval-rst}
.. automodule:: torch.nn.attention
```

## Utils

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    sdpa_kernel

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: autosummary/enum.rst

    SDPBackend

.. autosummary::
    :toctree: generated
    :nosignatures:

    register_flash_attention_impl
    activate_flash_attention_impl
    list_flash_attention_impls
    current_flash_attention_impl
    restore_flash_attention_impl

.. autosummary::
    :toctree: generated
    :nosignatures:

    enable_cudnn_sdp_python
    cudnn_sdp_python_enabled
    is_cudnn_sdp_python_available
```

## FlashAttention-3 support

When you select FlashAttention-3 with `activate_flash_attention_impl("FA3")`,
GPUs with compute capability 8.x support FP16 and BF16 with equal query, key,
and value head dimensions. FP8 forward and different value head dimensions
require compute capability 9.0. Direct calls to FA3 with unsupported inputs
raise a `RuntimeError`.

On Windows, use a CUDA 13 build of PyTorch with the matching FA3 wheel.
The older Windows wheels on the CUDA 12 indexes lack the kernels for
compute capability 8.x.

## Submodules

```{eval-rst}
.. autosummary::
    :nosignatures:

    flex_attention
    bias
    experimental
    varlen
```

```{eval-rst}
.. toctree::
    :hidden:

    nn.attention.flex_attention
    nn.attention.bias
    nn.attention.experimental
    nn.attention.varlen
```
