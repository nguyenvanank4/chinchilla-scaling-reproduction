"""Fit per-budget quadratic IsoFLOP profiles and plot loss against model size."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from analysis.common import ROOT, json_safe, load_runs, result_paths
except ImportError:  # Running the file directly from the analysis directory.
    from common import ROOT, json_safe, load_runs, result_paths


def _group_by_budget(points: list[dict], rel_tol: float = 0.0) -> list[tuple[float, list[dict]]]:
    """Group points by exact C_target (rel_tol=0) or within relative tolerance."""
    if rel_tol <= 0.0:
        grouped: dict[float, list[dict]] = {}
        for point in points:
            grouped.setdefault(float(point["C_target"]), []).append(point)
        return sorted(grouped.items())

    ordered = sorted(points, key=lambda point: float(point["C_target"]))
    clusters: list[list[dict]] = []
    for point in ordered:
        budget = float(point["C_target"])
        if not clusters:
            clusters.append([point])
            continue
        anchor = float(clusters[-1][0]["C_target"])
        if anchor > 0 and abs(budget - anchor) / anchor <= rel_tol:
            clusters[-1].append(point)
        else:
            clusters.append([point])
    return [
        (float(np.mean([float(item["C_target"]) for item in cluster])), cluster)
        for cluster in clusters
    ]


def fit_profiles(
    rows: list[dict],
    loss_field: str = "eval_loss",
    parameter_field: str = "N_total",
    budget_rel_tol: float = 0.0,
) -> tuple[list[dict], dict[float, list[dict]]]:
    valid_points: list[dict] = []
    for row in rows:
        loss = row.get(loss_field)
        n = row.get(parameter_field)
        if row.get("valid") and loss is not None and n and n > 0:
            valid_points.append({**row, "fit_N": n, "fit_loss": loss})

    budget_groups = _group_by_budget(valid_points, rel_tol=budget_rel_tol)
    grouped: dict[float, list[dict]] = {budget: points for budget, points in budget_groups}
    profiles = []
    for budget, points in budget_groups:
        x = np.log([point["fit_N"] for point in points])
        y = np.asarray([point["fit_loss"] for point in points])
        profile = {
            "C": budget,
            "n_points": len(points),
            "N_min": min(point["fit_N"] for point in points),
            "N_max": max(point["fit_N"] for point in points),
            "status": "insufficient_points",
            "warning": "",
        }
        if len(points) < 3:
            profile["warning"] = "At least three distinct model sizes are required for a quadratic fit."
        elif len(set(x)) < 3:
            profile["warning"] = "Model sizes must be distinct."
        else:
            coefficients = np.polyfit(x, y, 2)
            curvature, slope, intercept = coefficients
            profile["coefficients_logN"] = coefficients.tolist()
            profile["status"] = "non_convex"
            profile["warning"] = "Fitted quadratic has no finite minimum (curvature <= 0)."
            if curvature > 0:
                log_n_opt = -slope / (2 * curvature)
                n_opt = float(np.exp(log_n_opt))
                ordered = sorted(points, key=lambda point: point["fit_N"])
                x_count = np.log([point["fit_N"] for point in ordered])
                x_total = np.log([point["N_total"] for point in ordered])
                if len(ordered) >= 2 and np.all(np.diff(x_count) > 0):
                    if log_n_opt < x_count[0]:
                        total_slope = (x_total[1] - x_total[0]) / (x_count[1] - x_count[0])
                        log_total_opt = x_total[0] + total_slope * (log_n_opt - x_count[0])
                    elif log_n_opt > x_count[-1]:
                        total_slope = (x_total[-1] - x_total[-2]) / (x_count[-1] - x_count[-2])
                        log_total_opt = x_total[-1] + total_slope * (log_n_opt - x_count[-1])
                    else:
                        log_total_opt = float(np.interp(log_n_opt, x_count, x_total))
                    n_total_at_opt = float(np.exp(log_total_opt))
                else:
                    n_total_at_opt = n_opt
                d_opt = budget / (6 * n_total_at_opt)
                predicted = float(np.polyval(coefficients, log_n_opt))
                profile.update({
                    "status": "ok",
                    "N_opt": n_opt,
                    "N_total_at_opt": n_total_at_opt,
                    "D_opt": d_opt,
                    "predicted_loss": predicted,
                    "outside_sampled_range": n_opt < profile["N_min"] or n_opt > profile["N_max"],
                    "warning": (
                        "Minimum is outside the sampled parameter range; this is extrapolation."
                        if n_opt < profile["N_min"] or n_opt > profile["N_max"]
                        else ""
                    ),
                })
        profiles.append(profile)
    return profiles, grouped


def _write_plot(profiles: list[dict], grouped: dict[float, list[dict]], output: Path, loss_label: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for budget, points in sorted(grouped.items()):
        x = np.array([point["fit_N"] for point in points])
        y = np.array([point["fit_loss"] for point in points])
        ax.scatter(x, y, label=f"C={budget:.1e}")
        profile = next(item for item in profiles if item["C"] == budget)
        if profile["status"] == "ok":
            grid = np.geomspace(x.min(), x.max(), 200)
            coeff = np.asarray(profile["coefficients_logN"])
            ax.plot(grid, np.polyval(coeff, np.log(grid)))
            ax.scatter([profile["N_opt"]], [profile["predicted_loss"]], marker="*", s=120, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Model parameters N")
    ax.set_ylabel(loss_label)
    ax.set_title("IsoFLOP loss profiles and fitted minima")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis" / "outputs")
    parser.add_argument("--loss", choices=("eval", "train"), default="eval")
    parser.add_argument("--parameter-count", choices=("total", "nonembed"), default="total")
    parser.add_argument("--include-synthetic", action="store_true")
    parser.add_argument("--tag", default="", help="Optional output suffix, e.g. synthetic or real")
    parser.add_argument("--compute-accounting", choices=("6nd", "appendix-f"), default="6nd",
                        help="budget field used to group profiles")
    args = parser.parse_args()

    rows = load_runs(result_paths(args.input), include_synthetic=args.include_synthetic)
    budget_rel_tol = 0.0
    if args.compute_accounting == "appendix-f":
        missing_app_f = [
            row["run_id"] for row in rows
            if row.get("valid") and not (row.get("C_flops_appendix_f") and row["C_flops_appendix_f"] > 0)
        ]
        if missing_app_f:
            raise ValueError(
                "Cannot use --compute-accounting appendix-f: missing C_flops_appendix_f in runs: "
                + ", ".join(missing_app_f)
            )
        rows = [
            {**row, "C_target": row["C_flops_appendix_f"]}
            if row.get("C_flops_appendix_f") else row
            for row in rows
        ]
        budget_rel_tol = 0.05
    loss_field = "eval_loss" if args.loss == "eval" else "train_loss"
    parameter_field = "N_total" if args.parameter_count == "total" else "N_nonembed"
    profiles, grouped = fit_profiles(rows, loss_field, parameter_field, budget_rel_tol=budget_rel_tol)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"isoflop_{args.parameter_count}_{args.loss}"
    if args.tag:
        stem += f"_{args.tag}"
    (args.output_dir / f"{stem}.json").write_text(
        json.dumps(json_safe(profiles), indent=2) + "\n", encoding="utf-8"
    )
    if profiles:
        with (args.output_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = sorted({key for profile in profiles for key in profile})
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(profiles)
        _write_plot(profiles, grouped, args.output_dir / f"{stem}.png", f"{args.loss.title()} loss (nat/token)")
    for profile in profiles:
        if profile["status"] == "ok":
            suffix = f" WARNING: {profile['warning']}" if profile["warning"] else ""
            print(f"C={profile['C']:.3g}: N_opt={profile['N_opt']:.4g}, D_opt={profile['D_opt']:.4g}{suffix}")
        else:
            print(f"C={profile['C']:.3g}: {profile['status']}: {profile['warning']}")
    if args.compute_accounting == "appendix-f" and profiles and all(p["status"] == "insufficient_points" for p in profiles):
        print(
            "Note: the 6ND experimental grid does not contain >= 3 distinct models within +/-5% "
            "of the same Appendix-F FLOPs budget."
        )
    print(f"Wrote IsoFLOP outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
