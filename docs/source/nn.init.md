```{eval-rst}
.. role:: hidden
    :class: hidden-section
```

(nn-init-doc)=

# torch.nn.init

```{warning}
All the functions in this module are intended to be used to initialize neural
network parameters, so they all run in {func}`torch.no_grad` mode and will not
be taken into account by autograd.
```

## Comparing normal and uniform initializations

The following example initializes two weight tensors and plots their values
side by side. Setting a seed makes the sampled values reproducible.

![Histograms of Normal and Uniform weight initialization](_static/img/nn/init_distributions.png)

```{testcode}
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

torch.manual_seed(0)
normal_weights = torch.empty(10_000)
uniform_weights = torch.empty(10_000)

nn.init.normal_(normal_weights, mean=0.0, std=1.0)
nn.init.uniform_(uniform_weights, a=-1.0, b=1.0)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(normal_weights.numpy(), bins=50)
axes[0].set(
    title="Normal (mean=0, std=1)",
    xlabel="Weight value",
    ylabel="Count",
)
axes[1].hist(uniform_weights.numpy(), bins=50)
axes[1].set(
    title="Uniform (-1, 1)",
    xlabel="Weight value",
    ylabel="Count",
)
fig.tight_layout()
plt.show()
```

```{eval-rst}
.. currentmodule:: torch.nn.init

.. autofunction:: calculate_gain
.. autofunction:: uniform_
.. autofunction:: normal_
.. autofunction:: constant_
.. autofunction:: ones_
.. autofunction:: zeros_
.. autofunction:: eye_
.. autofunction:: dirac_
.. autofunction:: xavier_uniform_
.. autofunction:: xavier_normal_
.. autofunction:: kaiming_uniform_
.. autofunction:: kaiming_normal_
.. autofunction:: trunc_normal_
.. autofunction:: orthogonal_
.. autofunction:: sparse_
```
