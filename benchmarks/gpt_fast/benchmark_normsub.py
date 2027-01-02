"""Measure weight-only calibration and held-out next-token CE and KL."""

import argparse
import time
from copy import deepcopy
from pathlib import Path

from model import ModelArgs, RMSNorm, Transformer
from normsub import apply_normsub, calibrate_, NormSubConfig
from normsub.core import _check_no_kv_cache
from quantize import WeightOnlyInt8Linear, WeightOnlyInt8QuantHandler

import torch
from torch.nn import functional as F


def quantize(model: Transformer) -> Transformer:
    _check_no_kv_cache(model)
    state = WeightOnlyInt8QuantHandler(model).create_quantized_state_dict()
    with torch.device("meta"):
        handler = WeightOnlyInt8QuantHandler(Transformer(model.config))
        student = handler.convert_for_runtime()
    weight = model.tok_embeddings.weight
    student.to(dtype=weight.dtype).to_empty(device=weight.device)
    # Copy into independent storage: the handler returns views of the FP norms.
    student.load_state_dict(state)
    for module in student.modules():
        if isinstance(module, WeightOnlyInt8Linear):
            module.recompute_weight = True
    return student.eval()


def torchao_config(bits, device, group_size, *, intx=False):
    from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig

    if intx or bits == 3:
        from torchao import quantization

        if bits not in range(2, 9):
            raise ValueError("Intx requires a weight width between 2 and 8")
        if not hasattr(quantization, "IntxWeightOnlyConfig"):
            raise RuntimeError(
                "This backend requires TorchAO with IntxWeightOnlyConfig"
            )
        from torchao.quantization.granularity import PerGroup

        return quantization.IntxWeightOnlyConfig(
            weight_dtype=getattr(torch, f"int{bits}"),
            granularity=PerGroup(32 if group_size is None else group_size),
            version=2,
        )
    if bits == 8:
        if not hasattr(Int8WeightOnlyConfig, "version"):
            return Int8WeightOnlyConfig(group_size=group_size)
        if group_size is None:
            return Int8WeightOnlyConfig(version=2, set_inductor_config=False)
        from torchao.quantization.granularity import PerGroup

        return Int8WeightOnlyConfig(
            version=2, granularity=PerGroup(group_size), set_inductor_config=False
        )
    if group_size is None:
        group_size = 32
    if bits != 4:
        raise ValueError(f"Unsupported weight precision: {bits}")
    if device == "cpu":
        from torchao import dtypes

        if not hasattr(dtypes, "Int4CPULayout") or not hasattr(
            Int4WeightOnlyConfig, "layout"
        ):
            raise RuntimeError(
                "This TorchAO build has no Int4CPULayout. For CPU INT4 use "
                "torch 2.6 + torchao 0.9; no INT8 fallback."
            )
        return Int4WeightOnlyConfig(
            group_size=group_size, layout=dtypes.Int4CPULayout()
        )
    if hasattr(Int4WeightOnlyConfig, "int4_packing_format"):
        return Int4WeightOnlyConfig(
            group_size=group_size,
            int4_packing_format="tile_packed_to_4d",
            set_inductor_config=False,
        )
    return Int4WeightOnlyConfig(group_size=group_size)


@torch.no_grad()
def evaluate(student, teacher, rows):
    ce = kl = 0.0
    for ids in rows.split(1):
        logits = student(ids)[:, :-1].float().flatten(0, 1)
        reference = teacher(ids)[:, :-1].float().flatten(0, 1)
        ce += F.cross_entropy(logits, ids[:, 1:].flatten()).item()
        kl += F.kl_div(
            logits.log_softmax(-1), reference.softmax(-1), reduction="batchmean"
        ).item()
    return ce / len(rows), kl / len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("ao-int8", "ao-int4", "ao-int3", "ao-intx", "gpt-fast"),
        default="ao-int8",
    )
    parser.add_argument(
        "--weight-bits", type=int, choices=range(2, 9), help="Required for ao-intx only"
    )
    parser.add_argument(
        "--group-size",
        type=int,
        help="TorchAO only (Intx/INT3/INT4 default: 32; INT8 default: per row)",
    )
    parser.add_argument(
        "--save", type=Path, help="New TorchAO state dict; verify reload"
    )
    parser.add_argument(
        "--bf16", action="store_true", help="Use BF16 instead of source dtype"
    )
    parser.add_argument("--mode", choices=("pre", "post", "full"), default="post")
    parser.add_argument("--steps", type=int, default=4, help="Updates per phase")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--eval-rows", type=int, default=1)
    parser.add_argument("--checkpoint", help="Local GPT-fast floating-point state dict")
    parser.add_argument("--model-name", help="GPT-fast model name, e.g. 7B or tiny")
    parser.add_argument("--tokens", help="Local [rows, sequence] torch.long tensor")
    args = parser.parse_args()
    intx = args.backend == "ao-intx"
    if intx != (args.weight_bits is not None):
        parser.error("Specify --weight-bits if and only if --backend is ao-intx")
    inputs = (args.checkpoint, args.model_name, args.tokens)
    if any(inputs) and not all(inputs):
        parser.error("Provide --checkpoint, --model-name and --tokens together")
    if args.steps < 1 or args.eval_rows < 1:
        parser.error("Steps and evaluation rows must be positive")
    if args.group_size is not None:
        if args.group_size < 1 or args.backend == "gpt-fast":
            parser.error("--group-size requires a positive size and a TorchAO backend")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device available; refusing to fall back to CPU")
    if args.device == "cuda" and args.backend == "ao-int4" and not args.bf16:
        parser.error("Use --bf16 for the TorchAO CUDA INT4 benchmark")
    if args.save and (args.save.exists() or args.backend == "gpt-fast"):
        parser.error("--save requires a new file and a TorchAO backend")

    torch.manual_seed(0)
    updates = args.steps * (2 if args.mode == "full" else 1)
    tiny = ModelArgs(
        block_size=64,
        vocab_size=128,
        n_layer=2,
        n_head=4,
        dim=64,
        intermediate_size=128,
    )
    if args.checkpoint:
        name = args.model_name
        cfg = tiny if name == "tiny" else ModelArgs.from_name(name)
        with torch.device("meta"):
            teacher = Transformer(cfg)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        teacher.load_state_dict(state, assign=True)
        del state
        tokens = torch.load(args.tokens, map_location="cpu", weights_only=True)
    else:
        print("Synthetic smoke test: random weights and tokens, not model quality.")
        cfg = tiny
        teacher = Transformer(cfg)
        # Keep evaluation fixed when comparing different calibration budgets.
        evaluation = torch.randint(tiny.vocab_size, (args.eval_rows, 32))
        train = torch.randint(tiny.vocab_size, (updates, 32))
        tokens = torch.cat((train, evaluation))

    if (
        not isinstance(tokens, torch.Tensor)
        or tokens.ndim != 2
        or tokens.dtype != torch.long
    ):
        parser.error("--tokens must contain a 2D torch.long tensor")
    if tokens.size(0) < updates + args.eval_rows or tokens.size(1) < 2:
        parser.error("Need separate calibration and evaluation rows of >=2 tokens")
    tokens = tokens.to(args.device)
    calibration = tokens[:updates].split(1)
    held_out = tokens[-args.eval_rows :]
    teacher = teacher.to(args.device).eval().requires_grad_(False)
    if args.bf16:
        teacher.bfloat16()
    backend = None
    if args.backend == "gpt-fast":
        student = quantize(teacher)
        before = evaluate(student, teacher, held_out)
    else:
        from torchao.quantization import quantize_

        bits = args.weight_bits if intx else int(args.backend.removeprefix("ao-int"))
        backend = torchao_config(bits, args.device, args.group_size, intx=intx)
        if intx or bits == 3:
            print(f"Intx W{bits}: INT8 storage, not a native low-bit benchmark.")
        baseline = deepcopy(teacher)
        quantize_(baseline, backend)
        before = evaluate(baseline, teacher, held_out)
        del baseline
        student = deepcopy(teacher)
    config = NormSubConfig(
        mode=args.mode, steps=args.steps, lr=args.lr, quant_config=backend
    )
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial_bytes = torch.cuda.memory_allocated()
    start = time.perf_counter()
    if backend is None:
        student = apply_normsub(
            student,
            teacher,
            calibration,
            config,
            quantize=quantize,
            norm_types=(RMSNorm,),
        )
    else:
        calibrate_(student, config, calibration, teacher=teacher, norm_types=(RMSNorm,))
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if args.device == "cuda":
        peak = torch.cuda.max_memory_allocated()
        print(
            f"Calibration peak allocated: {peak / 2**20:.2f} MiB "
            f"(+{(peak - initial_bytes) / 2**20:.2f} MiB over start)"
        )
    after = evaluate(student, teacher, held_out)
    print(
        f"{args.backend} {args.mode} on {args.device}: {updates} updates in {elapsed:.3f}s"
    )
    print(f"CE: {before[0]:.6f} -> {after[0]:.6f}")
    print(f"KL(teacher || student): {before[1]:.8f} -> {after[1]:.8f}")
    if args.save:
        with args.save.open("xb") as stream:
            torch.save(student.state_dict(), stream)
        with torch.no_grad():
            reference = student(held_out[:1])
            del student, teacher
            with torch.device("meta"):
                restored = Transformer(cfg).eval().requires_grad_(False)
            state = torch.load(args.save, weights_only=True, map_location=args.device)
            restored.load_state_dict(state, strict=True, assign=True)
            torch.testing.assert_close(
                restored(held_out[:1]), reference, rtol=0, atol=0
            )
        print(f"Reload PASS: {args.save.stat().st_size} bytes, first row exact")


if __name__ == "__main__":
    main()
