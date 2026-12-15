# torch.func._random

```{eval-rst}
.. currentmodule:: torch.func._random
```
```{eval-rst}
.. py:module:: torch.func._random
```

```{warning}
   These APIs are a prototype and may change or be removed without notice. The module is private and not covered
   by PyTorch's backward compatibility policy. Read more about feature classification at:
   https://pytorch.org/blog/pytorch-feature-classification-changes/#prototype
```

``torch.func._random`` holds stateless PRNG APIs that are not yet public. Keys come from
{mod}`torch.func.random`. The module is not imported by ``import torch``; import it explicitly with
``import torch.func._random`` before use.

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

     shard_uniform_
     shard_normal_
```
