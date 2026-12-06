"""Print IsoFLOP predictions for a requested compute budget from fitted profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bootstrap import regress_exponents
from common import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, required=True, help="Compute budget in FLOPs")
    parser.add_argument(
        "--profiles",
        type=Path,
        default=ROOT / "analysis" / "outputs" / "isoflop_total_eval.json",
    )
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget must be positive")
    profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
    fit = regress_exponents(profiles)
    n_opt = fit["N_prefactor"] * args.budget ** fit["a"]
    d_opt = args.budget / (6 * n_opt)
    print(f"C={args.budget:.6g} FLOPs")
    print(f"N_opt~{n_opt:.6g} parameters")
    print(f"D_opt~{d_opt:.6g} tokens")
    print(f"D_opt/N_opt~{d_opt / n_opt:.6g} tokens/parameter")
    print(f"Power-law exponents: a={fit['a']:.4f}, b={fit['b']:.4f}")
    print("Prediction is an extrapolation if the requested C is outside the fitted budgets.")
    c_values = np.asarray(fit["budgets"])
    if args.budget < c_values.min() or args.budget > c_values.max():
        print("WARNING: requested budget is outside the fitted range.")


if __name__ == "__main__":
    main()
