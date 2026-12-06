"""Fit scaling exponents and estimate 10th–90th percentile subset-bootstrap intervals."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, json_safe

PAPER_REFERENCES = [
    {"method": "Chinchilla paper summary", "a": 0.49, "b": 0.51},
    {"method": "Chinchilla Approach 1", "a": 0.50, "b": 0.50},
    {"method": "Chinchilla Approach 2", "a": 0.49, "b": 0.51},
    {"method": "Chinchilla Approach 3", "a": 0.46, "b": 0.54},
    {"method": "Kaplan", "a": 0.73, "b": 0.27},
]


def regress_exponents(profiles: list[dict]) -> dict:
    usable = [p for p in profiles if p.get("status") == "ok" and p.get("N_opt", 0) > 0]
    if len(usable) < 2:
        raise ValueError("At least two successful IsoFLOP minima from distinct budgets are required.")
    budgets = np.asarray([p["C"] for p in usable], dtype=float)
    n_opt = np.asarray([p["N_opt"] for p in usable], dtype=float)
    d_opt = np.asarray([p["D_opt"] for p in usable], dtype=float)
    a, n_intercept = np.polyfit(np.log(budgets), np.log(n_opt), 1)
    b, d_intercept = np.polyfit(np.log(budgets), np.log(d_opt), 1)
    return {
        "n_budgets": len(usable),
        "budgets": budgets.tolist(),
        "a": float(a),
        "b": float(b),
        "N_prefactor": float(np.exp(n_intercept)),
        "D_prefactor": float(np.exp(d_intercept)),
        "mean_tokens_per_parameter": float(np.mean(d_opt / n_opt)),
        "N_R2": float(1 - np.sum((np.log(n_opt) - (a * np.log(budgets) + n_intercept)) ** 2)
                     / np.sum((np.log(n_opt) - np.mean(np.log(n_opt))) ** 2)),
        "D_R2": float(1 - np.sum((np.log(d_opt) - (b * np.log(budgets) + d_intercept)) ** 2)
                     / np.sum((np.log(d_opt) - np.mean(np.log(d_opt))) ** 2)),
    }


def bootstrap_exponents(profiles: list[dict], repetitions: int = 100, fraction: float = 0.8, seed: int = 17) -> dict:
    usable = [p for p in profiles if p.get("status") == "ok"]
    if len(usable) < 3:
        raise ValueError("At least three successful budget minima are required for 80% subset bootstrap.")
    if repetitions < 1 or not 0 < fraction <= 1:
        raise ValueError("repetitions must be positive and fraction must be in (0, 1].")
    sample_size = max(2, math.floor(len(usable) * fraction))
    if sample_size > len(usable):
        sample_size = len(usable)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repetitions):
        indices = rng.choice(len(usable), size=sample_size, replace=False)
        sample = [usable[index] for index in indices]
        estimates.append(regress_exponents(sample))
    a_values = np.asarray([item["a"] for item in estimates])
    b_values = np.asarray([item["b"] for item in estimates])
    return {
        "method": "80% of successful budget minima sampled without replacement",
        "repetitions": repetitions,
        "sample_size": sample_size,
        "seed": seed,
        "a_interval_10_90": np.percentile(a_values, [10, 90]).tolist(),
        "b_interval_10_90": np.percentile(b_values, [10, 90]).tolist(),
        "a_estimates": a_values.tolist(),
        "b_estimates": b_values.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=ROOT / "analysis" / "outputs" / "isoflop_total_eval.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis" / "outputs")
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--tag", default="", help="Optional output suffix, e.g. synthetic or real")
    args = parser.parse_args()
    profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
    fit = regress_exponents(profiles)
    bootstrap = bootstrap_exponents(profiles, args.repetitions, args.fraction, args.seed)
    table = [{"method": "Group IsoFLOP", **fit, **{
        "a_low": bootstrap["a_interval_10_90"][0], "a_high": bootstrap["a_interval_10_90"][1],
        "b_low": bootstrap["b_interval_10_90"][0], "b_high": bootstrap["b_interval_10_90"][1],
    }}]
    table.extend({**reference, "a_low": None, "a_high": None, "b_low": None, "b_high": None}
                 for reference in PAPER_REFERENCES)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    (args.output_dir / f"scaling_exponents{suffix}.json").write_text(
        json.dumps(json_safe({"fit": fit, "bootstrap": bootstrap, "comparison": table}), indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / f"scaling_exponents{suffix}.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = sorted({key for row in table for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    successful = [item for item in profiles if item.get("status") == "ok"]
    cs = np.asarray([item["C"] for item in successful])
    ns = np.asarray([item["N_opt"] for item in successful])
    ax.scatter(cs, ns, label="Group IsoFLOP minima", color="black", zorder=3)
    grid = np.geomspace(cs.min(), cs.max(), 150)
    ax.plot(grid, fit["N_prefactor"] * grid ** fit["a"], label=f"Group fit: a={fit['a']:.3f}")
    for reference in PAPER_REFERENCES:
        if reference["method"] in ("Chinchilla Approach 3", "Kaplan"):
            anchor = float(np.exp(np.mean(np.log(ns / (cs ** reference["a"])))) )
            ax.plot(grid, anchor * grid ** reference["a"], "--", label=f"{reference['method']}: a={reference['a']:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Compute budget C (FLOPs)")
    ax.set_ylabel("Optimal model parameters N_opt")
    ax.set_title("Power-law scaling of IsoFLOP minima")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / f"scaling_power_law{suffix}.png", dpi=300)
    plt.close(fig)
    print(f"a={fit['a']:.4f}, b={fit['b']:.4f}, mean D/N={fit['mean_tokens_per_parameter']:.3g}")
    print(f"80% subset intervals: a={bootstrap['a_interval_10_90']}, b={bootstrap['b_interval_10_90']}")


if __name__ == "__main__":
    main()
