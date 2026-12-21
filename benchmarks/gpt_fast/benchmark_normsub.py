"""Measure GPT-fast INT8 calibration time and held-out next-token CE and KL."""

import argparse
import time

from model import ModelArgs, RMSNorm, Transformer
from normsub import apply_normsub, NormSubConfig
from quantize import WeightOnlyInt8Linear, WeightOnlyInt8QuantHandler

import torch
from torch.nn import functional as F


def quantize(model: Transformer) -> Transformer:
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
    parser.add_argument("--mode", choices=("pre", "post", "full"), default="post")
    parser.add_argument("--steps", type=int, default=4, help="Updates per phase")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--eval-rows", type=int, default=1)
    parser.add_argument("--checkpoint", help="Local GPT-fast floating-point state dict")
    parser.add_argument("--model-name", help="GPT-fast model name, e.g. 7B or tiny")
    parser.add_argument("--tokens", help="Local [rows, sequence] torch.long tensor")
    args = parser.parse_args()
    inputs = (args.checkpoint, args.model_name, args.tokens)
    if any(inputs) and not all(inputs):
        parser.error("Provide --checkpoint, --model-name and --tokens together")
    if args.steps < 1 or args.eval_rows < 1:
        parser.error("--steps and --eval-rows must be positive")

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
        teacher = Transformer(tiny)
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
    student = quantize(teacher)
    config = NormSubConfig(mode=args.mode, steps=args.steps, lr=args.lr)
    before = evaluate(student, teacher, held_out)
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial_bytes = torch.cuda.memory_allocated()
    start = time.perf_counter()
    student = apply_normsub(
        student, teacher, calibration, config, quantize=quantize, norm_types=(RMSNorm,)
    )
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
    print(f"{args.mode} on {args.device}: {updates} updates in {elapsed:.3f}s")
    print(f"CE: {before[0]:.6f} -> {after[0]:.6f}")
    print(f"KL(teacher || student): {before[1]:.8f} -> {after[1]:.8f}")


if __name__ == "__main__":
    main()
