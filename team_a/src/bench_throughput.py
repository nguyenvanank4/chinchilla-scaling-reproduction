"""Measure model throughput with the same forward/backward update used by train.py."""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

TEAM_A_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BATCH_SEQ, BATCH_TOKENS, CTX, SIZES
from model import GPT
from schedule import lr_at
from train import get_batch, load_tokens, training_step


def _precision(name, device):
    if device == "cpu":
        return "fp32"
    if name == "auto":
        return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    return name


def _atomic_json(path, value):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output:
        json.dump(value, output, indent=2)
    os.replace(temporary, path)


def benchmark_model(name, train_tokens, micro_bs, precision, warmup_steps,
                    measured_steps, seed):
    d, layers, heads = SIZES[name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = _precision(precision, device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    autocast_ctx = ((lambda: torch.autocast(device_type="cuda", dtype=dtype))
                    if dtype else (lambda: torch.autocast("cpu", enabled=False)))
    scaler = None
    if precision == "fp16":
        scaler = (torch.amp.GradScaler("cuda", enabled=True)
                  if hasattr(torch.amp, "GradScaler")
                  else torch.cuda.amp.GradScaler(enabled=True))

    n_sequences = (len(train_tokens) - 1) // CTX
    total_steps = warmup_steps + measured_steps
    if total_steps * BATCH_SEQ > n_sequences:
        raise ValueError(f"{name}: benchmark would sample more than one dataset epoch")
    permutation = np.random.RandomState(seed).permutation(n_sequences)
    torch.manual_seed(seed)
    model = GPT(d, layers, heads).to(device)
    decay = [parameter for parameter in model.parameters() if parameter.dim() >= 2]
    nodecay = [parameter for parameter in model.parameters() if parameter.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=3e-3, betas=(0.9, 0.95), eps=1e-8, fused=(device == "cuda"))
    model.train()

    def update(step):
        batch = torch.from_numpy(get_batch(train_tokens, permutation, step)).to(device)
        lr = lr_at(step, max(total_steps, 2), 3e-3, max(1, round(0.03 * total_steps)))
        return training_step(model, optimizer, scaler, batch, autocast_ctx, micro_bs, lr)

    for step in range(warmup_steps):
        update(step)
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for step in range(warmup_steps, total_steps):
        loss = update(step)
        if not np.isfinite(loss):
            raise RuntimeError(f"{name}: non-finite loss during throughput benchmark")
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    result = {
        "model": name,
        "d_model": d,
        "n_layers": layers,
        "n_heads": heads,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "precision": precision,
        "micro_bs": micro_bs,
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "measured_tokens": measured_steps * BATCH_TOKENS,
        "elapsed_seconds": round(elapsed, 3),
        "tokens_per_second": round(measured_steps * BATCH_TOKENS / elapsed),
    }
    del optimizer, model
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark training throughput for S1-S8.")
    parser.add_argument("--models", nargs="+", choices=list(SIZES), default=list(SIZES))
    parser.add_argument("--data_dir", default=os.path.join(TEAM_A_ROOT, "data", "tinystories"))
    parser.add_argument("--micro_bs", type=int, default=8)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--warmup_steps", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(
        TEAM_A_ROOT, "results", "a4_throughput_benchmarks.json"))
    args = parser.parse_args(argv)
    if args.micro_bs < 1 or BATCH_SEQ % args.micro_bs:
        parser.error("--micro_bs must be a positive divisor of BATCH_SEQ")
    if args.warmup_steps < 0 or args.steps < 1:
        parser.error("--warmup_steps must be non-negative and --steps positive")

    train_tokens = load_tokens(os.path.join(args.data_dir, "train.bin"))
    results = []
    for name in args.models:
        result = benchmark_model(name, train_tokens, args.micro_bs, args.precision,
                                 args.warmup_steps, args.steps, args.seed)
        results.append(result)
        _atomic_json(args.out, {
            "benchmark": "training_step_wall_clock",
            "batch_tokens": BATCH_TOKENS,
            "context_length": CTX,
            "batch_sequences": BATCH_SEQ,
            "results": results,
        })
        print(f"{name}: {result['tokens_per_second']:,} tokens/s "
              f"({result['precision']}, {result['elapsed_seconds']}s)")
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
