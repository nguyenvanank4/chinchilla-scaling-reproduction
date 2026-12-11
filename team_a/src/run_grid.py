"""Run the configured training grid sequentially; completed logs are skipped by train.py."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from config import PLAN, EXPANDED_PLAN, run_id


SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent.parent
TRAIN_SCRIPT = SRC_DIR / "train.py"


def planned_runs(expanded: bool = False) -> list[tuple[str, float, str]]:
    plan = EXPANDED_PLAN if expanded else PLAN
    return [
        (run_id(budget, model), budget, model)
        for budget, models in plan.items()
        for model in models
    ]


def select_runs(requested: list[str] | None = None, expanded: bool = False) -> list[tuple[str, float, str]]:
    runs_by_id = {name: (name, budget, model) for name, budget, model in planned_runs(expanded)}
    if requested is None:
        return list(runs_by_id.values())
    if len(requested) != len(set(requested)):
        raise ValueError("run IDs must not contain duplicates")
    unknown = [name for name in requested if name not in runs_by_id]
    if unknown:
        raise ValueError(f"run IDs are not in the configured grid: {', '.join(unknown)}")
    return [runs_by_id[name] for name in requested]


def build_command(run: tuple[str, float, str], args: argparse.Namespace) -> list[str]:
    _, budget, model = run
    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--model", model,
        "--budget", f"{budget:g}",
        "--data_dir", str(args.data_dir),
        "--out_dir", str(args.out_dir),
        "--ckpt_dir", str(args.ckpt_dir),
        "--model_dir", str(args.model_dir),
        "--micro_bs", str(args.micro_bs),
        "--precision", args.precision,
        "--seed", str(args.seed),
        "--runner", args.runner,
        "--lr", str(args.lr),
        "--warmup_frac", str(args.warmup_frac),
        "--weight_decay", str(args.weight_decay),
        "--run_id_suffix", args.run_id_suffix,
        "--ckpt_minutes", str(args.ckpt_minutes),
    ]
    if args.force:
        command.append("--force")
    return command


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", help="optional planned run IDs; defaults to the full 24-run grid")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "tinystories")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "ckpt")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--micro-bs", type=int, default=8)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", nargs="+", type=int, help="optional seed list; default is --seed")
    parser.add_argument("--runner", default="A")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--warmup-frac", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--ckpt-minutes", type=float, default=5.0)
    parser.add_argument("--tag", default="", help="extra run-ID suffix to isolate an experiment")
    parser.add_argument("--force", action="store_true",
                        help="rerun selected runs even when their result JSON already exists")
    parser.add_argument("--expanded", action="store_true",
                        help="use EXPANDED_PLAN with intermediate budgets and model sizes")
    parser.add_argument("--dry-run", action="store_true", help="print commands without starting training")
    args = parser.parse_args(argv)
    if args.micro_bs < 1 or 128 % args.micro_bs:
        parser.error("--micro-bs must be a positive divisor of 128")
    try:
        runs = select_runs(args.runs, expanded=args.expanded)
    except ValueError as error:
        parser.error(str(error))

    seeds = args.seeds if args.seeds is not None else [args.seed]
    if len(seeds) != len(set(seeds)):
        parser.error("--seeds must not contain duplicates")
    for seed in seeds:
        args.seed = seed
        suffix_parts = []
        if args.tag:
            suffix_parts.append(args.tag)
        if len(seeds) > 1 or args.seed != 0:
            suffix_parts.append(f"seed{seed}")
        args.run_id_suffix = "_".join(suffix_parts)
        for run in runs:
            command = build_command(run, args)
            print(f"[{run[0]} seed={seed}] {subprocess.list2cmdline(command)}", flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
