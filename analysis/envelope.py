"""Build a lower-loss envelope from matched-budget runs and Kaplan-style A7 traces."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, json_safe, result_paths


def collect_points(paths: list[Path]) -> list[dict]:
    points = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "run_id" not in payload or payload.get("synthetic"):
            continue
        model = payload.get("model") or {}
        compute = payload.get("compute") or {}
        n = model.get("N_total")
        if not n or n <= 0:
            continue
        result = payload.get("results") or {}
        curve = result.get("eval_curve") or {}
        steps = curve.get("step") or []
        losses = curve.get("loss") or []
        batch_tokens = compute.get("batch_tokens")
        if steps and len(steps) == len(losses) and batch_tokens:
            for step, loss in zip(steps, losses):
                tokens = step * batch_tokens
                points.append({
                    "run_id": payload["run_id"],
                    "model": model.get("name", ""),
                    "N": n,
                    "D_tokens": tokens,
                    "C": 6 * n * tokens,
                    "loss": float(loss),
                    "source": "eval_curve",
                })
        elif compute.get("D_tokens") and result.get("final_eval_loss") is not None:
            tokens = compute["D_tokens"]
            points.append({
                "run_id": payload["run_id"],
                "model": model.get("name", ""),
                "N": n,
                "D_tokens": tokens,
                "C": 6 * n * tokens,
                "loss": float(result["final_eval_loss"]),
                "source": "final_eval",
            })
    return points


def lower_envelope(points: list[dict], log_bin_width: float = 0.25) -> list[dict]:
    if log_bin_width <= 0:
        raise ValueError("log_bin_width must be positive")
    groups: dict[int, list[dict]] = {}
    for point in points:
        if point["C"] <= 0 or point["N"] <= 0:
            continue
        key = int(np.floor(np.log10(point["C"]) / log_bin_width))
        groups.setdefault(key, []).append(point)
    envelope = []
    for key, candidates in sorted(groups.items()):
        best = min(candidates, key=lambda item: item["loss"])
        envelope.append({
            "C_geometric_center": float(10 ** ((key + 0.5) * log_bin_width)),
            "C_observed": best["C"],
            "N_opt_approx": best["N"],
            "D_tokens": best["D_tokens"],
            "loss": best["loss"],
            "run_id": best["run_id"],
            "source": best["source"],
            "n_candidates": len(candidates),
        })
    return envelope


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results")
    parser.add_argument("--ablation-dir", type=Path, default=ROOT / "team_a" / "results" / "ablation")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis" / "outputs")
    parser.add_argument("--log-bin-width", type=float, default=0.25)
    args = parser.parse_args()
    paths = result_paths(args.input)
    if args.ablation_dir.exists():
        paths.extend(sorted(args.ablation_dir.glob("*.json")))
    points = collect_points(paths)
    envelope = lower_envelope(points, args.log_bin_width)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "loss_envelope.json").write_text(
        json.dumps(json_safe({"points": points, "envelope": envelope}), indent=2) + "\n",
        encoding="utf-8",
    )
    if envelope:
        with (args.output_dir / "loss_envelope.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(envelope[0]))
            writer.writeheader()
            writer.writerows(envelope)
        fig, ax = plt.subplots(figsize=(7.5, 5))
        ax.scatter([p["C"] for p in points], [p["loss"] for p in points], s=18, alpha=0.35, label="Observed checkpoints")
        ax.plot([p["C_observed"] for p in envelope], [p["loss"] for p in envelope], "o-", label="Binned lower envelope")
        ax.set_xscale("log")
        ax.set_xlabel("Compute C = 6ND (FLOPs)")
        ax.set_ylabel("Evaluation loss (nat/token)")
        ax.set_title("Observed loss envelope (exploratory)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output_dir / "loss_envelope.png", dpi=300)
        plt.close(fig)
    print(f"Collected {len(points)} loss observations; envelope has {len(envelope)} bins.")
    print(f"Wrote envelope outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
