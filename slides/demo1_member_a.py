"""Print a one-minute walkthrough of the completed C1e14_S1 training log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=ROOT / "results" / "C1e14_S1.json")
    args = parser.parse_args()
    run = json.loads(args.log.read_text(encoding="utf-8"))
    model = run["model"]
    compute = run["compute"]
    results = run["results"]
    train_curve = results["train_curve"]
    eval_curve = results["eval_curve"]
    parameter_count = int(model["N_total"])
    target_compute = float(compute["C_target"])
    expected_tokens = target_compute / (6 * parameter_count)
    actual_tokens = int(compute["D_tokens"])

    print(f"Run: {run['run_id']} | status: {run['status']}")
    print(f"Model: {model['name']} | N_total={parameter_count:,} parameters")
    print(
        f"Target C={target_compute:.6g} FLOPs -> D=C/(6N)={expected_tokens:,.0f} tokens"
    )
    print(
        f"Actual: steps={compute['steps']:,} x {compute['batch_tokens']:,} "
        f"tokens/step = D={actual_tokens:,}; 6ND={compute['C_flops_6ND']:.6g} FLOPs"
    )
    print(
        f"Smoothed train loss: {train_curve['loss'][0]:.4f} -> "
        f"{train_curve['loss'][-1]:.4f}"
    )
    print(
        f"Validation loss: {eval_curve['loss'][0]:.4f} -> "
        f"{eval_curve['loss'][-1]:.4f}"
    )
    print(
        "Note: target tokens are rounded to whole optimizer steps; use actual D "
        "when checking 6ND."
    )


if __name__ == "__main__":
    main()
