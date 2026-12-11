"""Compare separate low- and high-compute power-law fits to IsoFLOP minima."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from analysis.bootstrap import regress_exponents
    from analysis.common import ROOT, json_safe
except ModuleNotFoundError:  # Support direct execution as `python analysis/fit_budget_halves.py`
    from bootstrap import regress_exponents  # type: ignore[no-redef]
    from common import ROOT, json_safe  # type: ignore[no-redef]


def fit_budget_halves(profiles: list[dict], split_budget: float = 1e15) -> dict:
    usable = [profile for profile in profiles if profile.get("status") == "ok"]
    low = [profile for profile in usable if profile["C"] < split_budget]
    high = [profile for profile in usable if profile["C"] >= split_budget]
    low_fit = regress_exponents(low)
    high_fit = regress_exponents(high)
    return {
        "split_budget": split_budget,
        "low": {"C_min": min(item["C"] for item in low),
                "C_max": max(item["C"] for item in low), **low_fit},
        "high": {"C_min": min(item["C"] for item in high),
                 "C_max": max(item["C"] for item in high), **high_fit},
        "delta_high_minus_low": {
            "a": high_fit["a"] - low_fit["a"],
            "b": high_fit["b"] - low_fit["b"],
        },
        "interpretation": (
            "Descriptive split-sample sensitivity only; the low side has two budgets "
            "and these fits do not establish statistical curvature."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss", choices=("eval", "train"), default="train")
    parser.add_argument("--split-budget", type=float, default=1e15)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "analysis" / "outputs")
    args = parser.parse_args()
    profiles_path = args.input_dir / f"isoflop_total_{args.loss}_real.json"
    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    result = fit_budget_halves(profiles, args.split_budget)
    output = args.input_dir / f"budget_half_sensitivity_{args.loss}_real.json"
    output.write_text(json.dumps(json_safe(result), indent=2) + "\n", encoding="utf-8")
    for label in ("low", "high"):
        fit = result[label]
        print(
            f"{label}: C={fit['C_min']:.3g}–{fit['C_max']:.3g}, "
            f"n={fit['n_budgets']}, a={fit['a']:.4f}, b={fit['b']:.4f}"
        )
    print(
        f"high-low: delta_a={result['delta_high_minus_low']['a']:+.4f}, "
        f"delta_b={result['delta_high_minus_low']['b']:+.4f}"
    )
    print(f"[saved] {output}")


if __name__ == "__main__":
    main()
