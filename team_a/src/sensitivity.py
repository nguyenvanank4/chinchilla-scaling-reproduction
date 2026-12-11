"""Run one-factor and small-grid sensitivity sweeps for training hyperparameters."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent.parent
TRAIN_SCRIPT = SRC_DIR / "train.py"


def parse_values(text: str) -> list[float]:
    return [float(value) for value in text.split(",") if value.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["C1e14_S2", "C1e15_S4", "C1e16_S6"])
    parser.add_argument("--lr", default="1e-3,3e-3,6e-3")
    parser.add_argument("--warmup-frac", default="0.01,0.03,0.10")
    parser.add_argument("--weight-decay", default="0.0,0.1,0.2")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 17, 42])
    parser.add_argument("--micro-bs", type=int, default=8)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "team_a" / "results" / "sensitivity")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    from config import PLAN, run_id
    run_lookup = {
        run_id(budget, model): (budget, model)
        for budget, models in PLAN.items()
        for model in models
    }
    requested = []
    for run_name in args.runs:
        if run_name not in run_lookup:
            parser.error(f"unknown planned run ID: {run_name}")
        requested.append((run_name, *run_lookup[run_name]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_name, budget, model in requested:
        for lr, warmup, weight_decay, seed in itertools.product(
                parse_values(args.lr), parse_values(args.warmup_frac),
                parse_values(args.weight_decay), args.seeds):
            suffix = f"lr{lr:g}_wup{warmup:g}_wd{weight_decay:g}_s{seed}"
            command = [
                sys.executable, str(TRAIN_SCRIPT),
                "--model", model, "--budget", str(budget),
                "--seed", str(seed), "--lr", str(lr),
                "--warmup_frac", str(warmup), "--weight_decay", str(weight_decay),
                "--micro_bs", str(args.micro_bs), "--precision", args.precision,
                "--run_id_suffix", suffix,
                "--out_dir", str(args.out_dir),
                "--ckpt_dir", str(args.out_dir / "checkpoints"),
                "--model_dir", str(args.out_dir / "models"),
                "--runner", "sensitivity",
            ]
            print(subprocess.list2cmdline(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=REPO_ROOT, check=True)
            rows.append({
                "run_name": run_name, "budget": budget, "model": model,
                "lr": lr, "warmup_frac": warmup, "weight_decay": weight_decay,
                "seed": seed, "run_id_suffix": suffix,
            })

    csv_path = args.out_dir / "sensitivity_plan.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[saved] {csv_path}")


if __name__ == "__main__":
    main()
