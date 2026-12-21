# NormSub in GPT-fast: normalization-only recovery after quantization

`benchmark_normsub.py` measures how updating normalization scales affects
next-token cross-entropy and KL divergence from a floating-point teacher.
It uses the existing GPT-fast per-channel INT8 weight-only handler. It times
offline calibration, not decoding or integer kernel throughput.

From this directory, with PyTorch installed:

```bash
python benchmark_normsub.py --mode post --steps 4
python benchmark_normsub.py --mode full --steps 2
```

Without files these commands use a small random transformer and random token
IDs. This checks the mechanics only. For a local model, supply a floating-point
GPT-fast state dict (before cache setup), its registered model name, and a
2-D `torch.long` tensor of unpadded token IDs saved with `torch.save`:

```bash
python benchmark_normsub.py --model-name 7B --device cuda \
    --checkpoint model.pt --tokens tokens.pt --mode post --steps 200 --eval-rows 16
```

Use the same tokenizer as the checkpoint. Each row is one sequence of 2 to
`block_size` tokens. Calibration consumes rows from the beginning, one per
update. Evaluation uses the final `--eval-rows` rows before and after adaptation.
Use independent documents for these splits. The timer excludes initial PTQ and
both evaluations. It includes the second PTQ pass in Pre and Full.

On CUDA, the benchmark reports peak allocated tensor memory during that same
interval and the increase over its starting allocation. This is not total
device usage. During calibration GPT-fast casts INT8 weights to the input
dtype for each linear operation and repeats the cast for backward, trading
extra work for avoiding retained floating-point copies of all linear weights.
Inference and the saved INT8 state dict are unchanged.

| Mode | Calibration rows | Returned model |
| --- | ---: | --- |
| post | steps | The input student, updated in place |
| pre | steps | A fresh quantization of a teacher copy with the proxy's fitted scales |
| full | 2 × steps | The Pre result after Post with a new optimizer on the next rows |

The initial student is the proxy for Pre and Full. GPT-fast's weight-only
rounding depends only on the linear weights. Transferring normalization
scales alone therefore does **not** change its integer codes. A data-dependent
backend can use the callback below to run fresh calibration. Pre and Full need
memory for a copy of the floating-point teacher as well as the student.

## Calling from Python

```python
import torch
from benchmark_normsub import quantize
from model import RMSNorm
from normsub import apply_normsub, NormSubConfig

# teacher: GPT-fast Transformer. batches: iterable of [batch, sequence] token IDs.
teacher.eval()
student = quantize(teacher)
student = apply_normsub(
    student, teacher, batches,
    NormSubConfig(mode="post", steps=200, lr=5e-4),
    norm_types=(RMSNorm,),
    quantize=quantize,  # only required for pre and full
)
torch.save(student.state_dict(), "student.pt")
```

Run calibration before generating any KV cache. To reload, instantiate the
same INT8 architecture and load the saved state dict, then set up fresh caches.
No optimizer, teacher or additional modules are needed for inference.

`normsub.py` depends only on PyTorch. By default it selects the weights of
`nn.RMSNorm` and `nn.LayerNorm`, leaving biases alone. Specify `norm_types`
for other implementations. Both models must be independent eval-mode modules
on the same device, returning logits of shape `[batch, sequence, vocab]`
without updating buffers. Wrap model-specific outputs to return only logits.
The student must support gradients with respect to intermediate activations.
An inference-only packed operator without a backward path is not supported.

The objective is mean next-token cross-entropy plus mean
`KL(teacher || student)` at temperature 1. AdamW uses FP32 master scales,
no weight decay and a global gradient norm bound of 1. The forward pass and
saved weights use the model's original parameter dtypes.

Run `python test_normsub.py -v` with PyTorch test dependencies installed.
