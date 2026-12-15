# torch.func.random

```{eval-rst}
.. currentmodule:: torch.func.random
```
```{eval-rst}
.. py:module:: torch.func.random
```

``torch.func.random`` provides JAX-style stateless PRNG APIs: randomness is a pure function of an explicit key
tensor rather than of global generator state.

These APIs do not yet support {func}`torch.func.vmap`. To generate a batch of independent samples, pass a batch of
keys with shape ``(*batch, K)`` (e.g. from {func}`split`) instead.

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

     key
     split
     fold_in
     uniform
     uniform_
     uniform_like
     normal
     normal_
     normal_like
     randint
     randint_
     randint_like
     bits
     bits_
     bits_like
```
