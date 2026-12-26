# NormSub: calibrating weight-only models with TorchAO

`calibrate_` takes a floating-point student, an independent teacher and a
TorchAO weight-only config. It packs selected linear weights and fits only
normalization scales. The result is an ordinary model with TorchAO tensor
weights. No teacher, calibration wrapper or optimizer is needed for inference.
This is an experimental integration, not a new API exported by PyTorch.

## Run offline

Run from this directory with compatible builds of PyTorch and TorchAO. No
checkpoint or downloads are required for the random two-layer smoke test.

```bash
python benchmark_normsub.py --backend ao-int8 --mode full --steps 4 --bf16 --save int8.pt
python benchmark_normsub.py --backend ao-int4 --mode full --steps 4 --bf16 --save int4.pt
python benchmark_normsub.py --backend ao-int3 --mode full --steps 4 --bf16 --save int3.pt
python benchmark_normsub.py --backend ao-intx --weight-bits 5 --group-size 32 --mode post
```

`--save` requires a new path. The benchmark reloads the quantized state dict
without another quantization and checks exact logits on the first held-out
row. Random inputs check mechanics only, not model quality.

| Environment | Weight-only path |
| --- | --- |
| PyTorch 2.6 CPU + TorchAO 0.9 | INT8 and INT4 with `Int4CPULayout` |
| PyTorch 2.11 CPU + TorchAO 0.17 | INT8 v2 and groupwise Intx (2-8 bits). No packed CPU INT4 layout in this build. |
| CUDA | Add `--device cuda --bf16`. INT4 targets a compatible NVIDIA GPU (SM80+). Not validated here. |

For TorchAO's `IntxWeightOnlyConfig` v2, choose `--backend ao-intx`
and specify `--weight-bits` from 2 through 8. The tested build stores
signed codes in INT8 tensors. For example, `ao-int3` is shorthand for
`ao-intx --weight-bits 3` with values in `[-4, 3]`. This tests quantization
levels, not native sub-byte kernels. `ao-intx --weight-bits 4` is distinct
from `ao-int4`, which requires a compatible packed layout.

No automatic precision or device fallback. By default, INT8 is per row
and Intx/INT3/INT4 use groups of 32. For these TorchAO backends,
`--group-size N` selects a group size that must divide every selected
linear input width. The built-in GPT-fast INT8 path is per row only.

For a local GPT-fast model supply a floating-point state dict before cache
setup and a 2-D `torch.long` tensor of unpadded tokens from its tokenizer:

```bash
python benchmark_normsub.py --backend ao-int8 --device cuda --bf16 \
    --model-name 7B --checkpoint model.pt --tokens tokens.pt \
    --mode post --steps 200 --eval-rows 16 --save student.pt
```

One row per update, 2 to `block_size` tokens per row. Evaluation uses the
last `--eval-rows` rows. Use independent documents for these splits. The
TorchAO timer includes packing and calibration but excludes the separate
baseline run, loading, evaluation and saving. CUDA memory numbers report
peak allocated tensor memory and its increase over the start of that same
interval, not total device usage or inference memory.

## Python interface

Import `normsub` from this directory or copy the package to your project.
The following uses native `nn.RMSNorm` or `nn.LayerNorm`. For GPT-fast use
`norm_types=(RMSNorm,)` with its custom class.

```python
from copy import deepcopy

import torch
from torchao.quantization import Int8WeightOnlyConfig
from normsub import NormSubConfig, calibrate_

# fp_model(tokens) -> logits [batch, sequence, vocab], no cache updates
teacher = fp_model.eval().requires_grad_(False)
student = deepcopy(teacher)
cfg = NormSubConfig(
    mode="full",
    quant_config=Int8WeightOnlyConfig(),
    pre_steps=200,
    post_steps=200,
    lr=5e-4,
)
calibrate_(student, cfg, calibration_data=batches, teacher=teacher)
torch.save(student.state_dict(), "student.pt")
```

For groupwise INT3, replace the `quant_config` value above with `int3`:

```python
from torchao.quantization import IntxWeightOnlyConfig
from torchao.quantization.granularity import PerGroup

int3 = IntxWeightOnlyConfig(
    weight_dtype=torch.int3, granularity=PerGroup(128), version=2
)
```

Use a group size that divides the input width of every selected layer.
For INT4, use the layout appropriate for the installed backend. For example,
with the CPU 0.9 build, use `Int4WeightOnlyConfig(group_size=32,
layout=Int4CPULayout())` from `torchao.quantization` and `torchao.dtypes`,
respectively. The benchmark's `torchao_config` helper shows both layouts.
To reload on a compatible environment, import TorchAO first, construct the
same model without caches, then load with `assign=True` to keep tensor types:

```python
import torchao.quantization

restored = make_model().eval().requires_grad_(False)
state = torch.load("student.pt", weights_only=True, map_location=device)
restored.load_state_dict(state, strict=True, assign=True)
```

## Calibration contract

| Mode | Batches consumed | Operation |
| --- | ---: | --- |
| post | post_steps | Fit scales on the fixed packed student. |
| pre | pre_steps | Fit on a packed proxy, transfer only the scales to the original FP student, then pack again. |
| full | pre_steps + post_steps | Run Pre followed by Post with a new optimizer and the next batches. |

The teacher supplies only targets. Explicit budgets override `steps` (default
200 per phase). The loss is mean next-token cross-entropy plus mean
`KL(teacher || student)` at temperature 1. AdamW uses FP32 master scales, no
weight decay and a global gradient norm bound of 1. Biases are not optimized.
For these weight-only backends, scale transfer does not change the linear
weights used by the packer; new integer codes are not expected.

- For GPT-fast, calibrate and save **before** calling `setup_caches`.
  Both calibration entry points reject initialized KV caches. After loading
  the calibrated model, create fresh caches and prefill the prompt again.
- Supply independent eval-mode models on one device with stable, stateless
  forwards. Wrap other model output formats to return logits only. No
  padded examples or KV cache updates during calibration. Both entry
  points support `torch.no_grad()` around the call: the fit enables gradients
  locally. Run outside `torch.inference_mode()` with writable norm weights.
- Only ordinary, unpacked `nn.Linear` layers are supported. For tied weights
  use e.g. `filter_fn=lambda layer, name: not name.endswith("lm_head")`.
  Filtered layers keep their original weights. Unsupported shapes fail.
- INT4 forward uses the actual packed operator. For input gradients only,
  the reference adapter constructs a floating matrix per layer by applying
  the packed operator to batches of basis vectors, once per fit. This is
  computationally expensive for wide layers and needs additional temporary
  memory. No such matrices are serialized. This is not a native INT4
  backward, inference-throughput or memory-savings claim.

The earlier low-level `apply_normsub` interface is still available for
differentiable proxies with a custom PTQ callback. Run it with
`--backend gpt-fast` (PyTorch only). Its timer excludes initial packing.
Run `python test_normsub.py -v` with PyTorch test dependencies installed.
TorchAO-specific tests skip if the optional package or layout is absent.
