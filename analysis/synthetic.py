"""Generate deterministic synthetic IsoFLOP runs from the Chinchilla Eq. 10 fit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import ROOT, json_safe

sys_path = ROOT / "team_a" / "src"
import sys

if str(sys_path) not in sys.path:
    sys.path.insert(0, str(sys_path))
from config import PLAN, run_spec  # noqa: E402


PAPER = {"E": 1.69, "A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28}


def theoretical_loss(n_params: float, tokens: float) -> float:
    if n_params <= 0 or tokens <= 0:
        raise ValueError("parameter and token counts must be positive")
    return (
        PAPER["E"]
        + PAPER["A"] / n_params ** PAPER["alpha"]
        + PAPER["B"] / tokens ** PAPER["beta"]
    )


def generate_runs(seed: int = 17, noise_fraction: float = 0.002) -> list[dict]:
    if noise_fraction < 0:
        raise ValueError("noise_fraction must be non-negative")
    rng = np.random.default_rng(seed)
    runs = []
    for budget, models in PLAN.items():
        for model_name in models:
            spec = run_spec(budget, model_name)
            n = spec["N_total"]
            tokens = budget / (6 * n)
            clean_loss = theoretical_loss(n, tokens)
            loss = max(PAPER["E"], clean_loss * (1 + rng.normal(0, noise_fraction)))
            runs.append({
                "schema_version": "1.0",
                "run_id": f"SYN_{spec['run_id']}",
                "status": "completed",
                "synthetic": True,
                "model": {
                    "name": model_name,
                    "N_total": n,
                    "N_nonembed": spec["N_nonembed"],
                },
                "compute": {
                    "C_target": budget,
                    "C_flops_6ND": 6 * n * tokens,
                    "D_tokens": tokens,
                },
                "results": {
                    "final_train_loss_smoothed": loss,
                    "final_eval_loss": loss,
                    "loss_unit": "nat/token",
                    "train_curve": {"step": [1], "tokens_seen": [tokens], "loss": [loss]},
                },
                "synthetic_parameters": PAPER,
            })
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis" / "synthetic_results.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--noise-fraction", type=float, default=0.002)
    args = parser.parse_args()
    runs = generate_runs(args.seed, args.noise_fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(json_safe({"runs": runs, "parameters": PAPER, "seed": args.seed}), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(runs)} synthetic runs to {args.output}")
    print("Synthetic data only; it is not experimental training output.")


if __name__ == "__main__":
    main()
