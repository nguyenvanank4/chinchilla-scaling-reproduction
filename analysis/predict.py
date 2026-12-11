"""Approach 3 downstream analysis: Contour (C5), Extrapolation (C6), and 3-Source Comparison (C7).

Provides:
- `predict_optimal_allocation(C_flops, params=None)`: Compute-optimal (N_opt, D_opt, L_opt) calculator.
- `plot_approach3_contour(...)`: 300 DPI contour plot of L_hat(N, D) on log10(N) - log10(D) plane (C5).
- `run_extrapolation_check(...)`: Leave-highest-budget-out (< 1e16 -> 1e16) validation (C6).
- `build_3_source_comparison(...)`: Unified comparison across Paper, Member B (IsoFLOP), and Approach 3 (C7).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Support both `python analysis/predict.py` and `from analysis.predict import ...`
try:
    from analysis.fit_parametric import (
        DEFAULT_HUBER_DELTA,
        VALID_LOSS_TYPES,
        VALID_PARAM_TYPES,
        fit_parametric_loss,
        generate_synthetic_grid,
        load_real_records,
    )
    from analysis.paper_replication import (
        CHINCHILLA_APPROX_EXPONENTS,
        EQ10_PARAMS,
        KAPLAN_EXPONENTS,
        compute_closed_form_params,
        compute_flops_6nd,
        optimal_from_c,
        predict_loss,
        scaling_multipliers,
    )
except ImportError:  # pragma: no cover
    from fit_parametric import (  # type: ignore[no-redef]
        DEFAULT_HUBER_DELTA,
        VALID_LOSS_TYPES,
        VALID_PARAM_TYPES,
        fit_parametric_loss,
        generate_synthetic_grid,
        load_real_records,
    )
    from paper_replication import (  # type: ignore[no-redef]
        CHINCHILLA_APPROX_EXPONENTS,
        EQ10_PARAMS,
        KAPLAN_EXPONENTS,
        compute_closed_form_params,
        compute_flops_6nd,
        optimal_from_c,
        predict_loss,
        scaling_multipliers,
    )


DEFAULT_PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _read_json_if_exists(path: Path) -> Any | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _format_budget_label(budget: float) -> str:
    exponent = int(round(math.log10(budget)))
    mantissa = budget / (10.0**exponent)
    if abs(mantissa - 1.0) < 1e-6:
        return f"1e{exponent}"
    if abs(mantissa - round(mantissa)) < 1e-6:
        return f"{int(round(mantissa))}e{exponent}"
    return f"{budget:.2e}"


def _extract_param_dict(payload: dict[str, Any]) -> dict[str, float]:
    return {
        "E": float(payload["E"]),
        "A": float(payload["A"]),
        "B": float(payload["B"]),
        "alpha": float(payload["alpha"]),
        "beta": float(payload["beta"]),
    }


def _fit_matches_records(
    fit_json: Any,
    records: list[dict[str, Any]],
    loss_type: str,
    param_type: str,
) -> bool:
    """Return True only when cached approach3_fit_params matches exact mode and all record values."""
    if not isinstance(fit_json, dict):
        return False
    meta = fit_json.get("metadata")
    if not isinstance(meta, dict):
        return False
    if (
        meta.get("loss_type") != loss_type
        or meta.get("param_type") != param_type
        or int(fit_json.get("num_points", -1)) != len(records)
    ):
        return False
    cached_points = fit_json.get("data_points")
    if not isinstance(cached_points, list) or len(cached_points) != len(records):
        return False
    cached_sorted = sorted(cached_points, key=lambda item: str(item.get("run_id", "")))
    records_sorted = sorted(records, key=lambda item: str(item.get("run_id", "")))
    for cached, current in zip(cached_sorted, records_sorted):
        if str(cached.get("run_id", "")) != str(current.get("run_id", "")):
            return False
        try:
            if not (
                math.isclose(float(cached["N"]), float(current["N"]), rel_tol=1e-9, abs_tol=1e-9)
                and math.isclose(float(cached["D_tokens"]), float(current["D_tokens"]), rel_tol=1e-9, abs_tol=1e-9)
                and math.isclose(float(cached["observed_loss"]), float(current["L"]), rel_tol=1e-9, abs_tol=1e-9)
            ):
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


def _load_default_params(results_dir: Path | None = None) -> dict[str, float]:
    root_results = results_dir if results_dir is not None else (DEFAULT_PROJECT_ROOT / "results")
    fit_json = _read_json_if_exists(root_results / "approach3_fit_params.json")
    if isinstance(fit_json, dict) and all(k in fit_json for k in ("E", "A", "B", "alpha", "beta")):
        return _extract_param_dict(fit_json)
    return dict(EQ10_PARAMS)


def predict_optimal_allocation(
    C_flops: float,
    params: dict[str, float] | None = None,
) -> dict[str, float]:
    """Calculate compute-optimal (N_opt, D_opt, L_opt) for any compute budget C (FLOPs)."""
    if not math.isfinite(C_flops) or C_flops <= 0.0:
        raise ValueError(f"C_flops must be finite and strictly positive; got {C_flops!r}.")

    p = _extract_param_dict(params) if params is not None else _load_default_params()
    cf = compute_closed_form_params(A=p["A"], B=p["B"], alpha=p["alpha"], beta=p["beta"])
    alloc = optimal_from_c(float(C_flops), params=p)

    return {
        "C_flops": float(alloc["C_flops"]),
        "N_opt": float(alloc["N_opt"]),
        "D_opt": float(alloc["D_opt"]),
        "tokens_per_param": float(alloc["tokens_per_param"]),
        "predicted_loss": float(alloc["predicted_loss"]),
        "C_check_6ND": compute_flops_6nd(float(alloc["N_opt"]), float(alloc["D_opt"])),
        "a": float(cf["a"]),
        "b": float(cf["b"]),
        "G": float(cf["G"]),
    }


def _synthetic_records() -> list[dict[str, Any]]:
    raw = generate_synthetic_grid(noise_std=0.002, seed=42, params=EQ10_PARAMS)
    records: list[dict[str, Any]] = []
    for item in raw:
        records.append(
            {
                "run_id": f"C{_format_budget_label(item['C_flops'])}_{item['model_id']}",
                "model": item["model_id"],
                "source_file": "synthetic_grid",
                "synthetic": True,
                "N_total": float(item["N"]),
                "N_nonembed": float(item["N"]),
                "N": float(item["N"]),
                "D_tokens": float(item["D"]),
                "C_target": float(item["C_flops"]),
                "C_flops_6ND": float(item["C_flops"]),
                "eval_loss": float(item["observed_loss"]),
                "train_loss": float(item["observed_loss"]),
                "L": float(item["observed_loss"]),
            }
        )
    return records


def plot_approach3_contour(
    params: dict[str, float],
    records: list[dict[str, Any]],
    output_path: Path,
    loss_type: str = "eval",
    param_type: str = "total",
    title: str | None = None,
) -> Path:
    """C5: Plot L_hat(N, D) contours on log10(N)-log10(D) plane with IsoFLOP lines and frontier."""
    if not records:
        raise ValueError("records must be non-empty to plot contour.")

    p = _extract_param_dict(params)
    cf = compute_closed_form_params(A=p["A"], B=p["B"], alpha=p["alpha"], beta=p["beta"])

    n_vals = np.asarray([float(r["N"]) for r in records], dtype=np.float64)
    d_vals = np.asarray([float(r["D_tokens"]) for r in records], dtype=np.float64)
    c_vals = np.asarray([float(r["C_target"]) for r in records], dtype=np.float64)
    l_vals = np.asarray([float(r["L"]) for r in records], dtype=np.float64)

    log_n = np.log10(n_vals)
    log_d = np.log10(d_vals)

    unique_budgets = sorted({float(c) for c in c_vals})
    opt_allocs = [optimal_from_c(c, params=p) for c in unique_budgets]
    opt_log_n = np.log10([a["N_opt"] for a in opt_allocs])
    opt_log_d = np.log10([a["D_opt"] for a in opt_allocs])

    x_min = min(float(np.min(log_n)), float(np.min(opt_log_n))) - 0.35
    x_max = max(float(np.max(log_n)), float(np.max(opt_log_n))) + 0.35
    y_min = min(float(np.min(log_d)), float(np.min(opt_log_d))) - 0.35
    y_max = max(float(np.max(log_d)), float(np.max(opt_log_d))) + 0.35

    grid_x = np.linspace(x_min, x_max, 250)
    grid_y = np.linspace(y_min, y_max, 250)
    xx, yy = np.meshgrid(grid_x, grid_y)

    nn = np.power(10.0, xx)
    dd = np.power(10.0, yy)
    zz = p["E"] + p["A"] / np.power(nn, p["alpha"]) + p["B"] / np.power(dd, p["beta"])

    # Clip extreme upper corners for crisp contour level resolution near empirical losses
    z_min = float(np.nanmin(zz))
    z_cap = max(float(np.max(l_vals)) * 1.15, float(np.percentile(zz, 88)))
    levels = np.linspace(z_min, z_cap, 24)

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    cf_plot = ax.contourf(xx, yy, np.clip(zz, z_min, z_cap), levels=levels, cmap="viridis_r", extend="max")
    cbar = fig.colorbar(cf_plot, ax=ax, pad=0.02)
    cbar.set_label(r"Predicted Loss $\hat{L}(N, D)$ [nat/token]", fontsize=10)

    line_levels = np.linspace(z_min, z_cap, 10)[1:-1]
    cs = ax.contour(xx, yy, zz, levels=line_levels, colors="white", linewidths=0.7, alpha=0.6)
    ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.2f")

    # IsoFLOP lines: log10(D) = log10(C / 6) - log10(N)
    iso_label = (
        "IsoFLOP curves ($C = 6ND$)"
        if param_type == "total"
        else r"IsoFLOP approx ($C = 6 N_{\mathrm{nonembed}} D$)"
    )
    x_line = np.linspace(x_min, x_max, 200)
    for idx, c_budget in enumerate(unique_budgets):
        y_iso = math.log10(c_budget / 6.0) - x_line
        mask = (y_iso >= y_min) & (y_iso <= y_max)
        if not np.any(mask):
            continue
        ax.plot(
            x_line[mask],
            y_iso[mask],
            linestyle="--",
            linewidth=1.1,
            color="#e2e8f0",
            alpha=0.85,
            label=iso_label if idx == 0 else None,
        )
        # Annotate budget near the left-most visible point along the IsoFLOP line
        visible_idx = np.where(mask)[0]
        anchor = visible_idx[min(12, len(visible_idx) - 1)]
        ax.text(
            x_line[anchor],
            y_iso[anchor] + 0.04,
            f"C={_format_budget_label(c_budget)}",
            fontsize=8,
            color="#f8fafc",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#0f172a", alpha=0.55, edgecolor="none"),
        )

    # Efficient frontier curve across compute range
    c_span = np.geomspace(min(unique_budgets) * 0.45, max(unique_budgets) * 2.2, 160)
    frontier_allocs = [optimal_from_c(float(c), params=p) for c in c_span]
    ax.plot(
        np.log10([a["N_opt"] for a in frontier_allocs]),
        np.log10([a["D_opt"] for a in frontier_allocs]),
        color="#dc2626",
        linewidth=2.4,
        label=f"Efficient frontier ($a={cf['a']:.3f},\\ b={cf['b']:.3f}$)",
        zorder=5,
    )

    # Optimal points on each IsoFLOP budget
    ax.scatter(
        opt_log_n,
        opt_log_d,
        marker="*",
        s=150,
        color="#facc15",
        edgecolor="#7f1d1d",
        linewidth=0.9,
        zorder=6,
        label=r"Optimal $(N_{\mathrm{opt}}, D_{\mathrm{opt}})$ per budget",
    )

    # Observed experimental points
    ax.scatter(
        log_n,
        log_d,
        s=58,
        color="#ffffff",
        edgecolor="#0f172a",
        linewidth=1.2,
        zorder=7,
        label=f"Observed runs ($n={len(records)}$)",
    )

    for rec, lx, ly in zip(records, log_n, log_d):
        tag = str(rec.get("model") or rec.get("run_id") or "")
        if tag:
            ax.annotate(
                tag,
                (lx, ly),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.5,
                color="#0f172a",
                fontweight="semibold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.72, edgecolor="none"),
                zorder=8,
            )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(rf"$\log_{{10}}(N)$ [Model Parameters — {param_type}]", fontsize=11)
    ax.set_ylabel(r"$\log_{10}(D)$ [Training Tokens]", fontsize=11)
    default_title = (
        f"Approach 3 Parametric Loss Contours & Efficient Frontier "
        f"({loss_type} loss, {param_type} params)\n"
        rf"$\alpha={p['alpha']:.3f},\ \beta={p['beta']:.3f},\ a={cf['a']:.3f},\ b={cf['b']:.3f}$"
    )
    ax.set_title(title if title is not None else default_title, fontsize=11.5, pad=10)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.3, color="#cbd5e1")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _signed_and_abs_pct_error(predicted: float, reference: float) -> dict[str, float]:
    signed = ((predicted - reference) / reference) * 100.0 if reference != 0.0 else math.nan
    return {
        "extrapolated": float(predicted),
        "full_fit": float(reference),
        "signed_pct_error": float(signed),
        "abs_pct_error": float(abs(signed)),
    }


def run_extrapolation_check(
    records: list[dict[str, Any]],
    holdout_budget: float = 1e16,
    full_params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """C6: Fit on budgets < holdout_budget and evaluate allocation & loss error at holdout_budget."""
    if holdout_budget <= 0:
        raise ValueError("holdout_budget must be strictly positive.")

    train_records = [r for r in records if float(r["C_target"]) < holdout_budget * 0.95]
    holdout_records = [
        r for r in records if abs(float(r["C_target"]) - holdout_budget) / holdout_budget <= 0.05
    ]

    if len(train_records) < 5:
        raise ValueError(
            f"Need at least 5 runs with C < {holdout_budget:.1e} for extrapolation fit; got {len(train_records)}."
        )
    if not holdout_records:
        raise ValueError(f"No holdout runs found near C = {holdout_budget:.1e}.")

    n_train = np.asarray([float(r["N"]) for r in train_records], dtype=np.float64)
    d_train = np.asarray([float(r["D_tokens"]) for r in train_records], dtype=np.float64)
    l_train = np.asarray([float(r["L"]) for r in train_records], dtype=np.float64)
    extrap_fitted = fit_parametric_loss(n_train, d_train, l_train, delta=DEFAULT_HUBER_DELTA)

    if full_params is None:
        n_all = np.asarray([float(r["N"]) for r in records], dtype=np.float64)
        d_all = np.asarray([float(r["D_tokens"]) for r in records], dtype=np.float64)
        l_all = np.asarray([float(r["L"]) for r in records], dtype=np.float64)
        full_fitted = fit_parametric_loss(n_all, d_all, l_all, delta=DEFAULT_HUBER_DELTA)
    else:
        p = _extract_param_dict(full_params)
        cf = compute_closed_form_params(A=p["A"], B=p["B"], alpha=p["alpha"], beta=p["beta"])
        full_fitted = {
            **p,
            "a": cf["a"],
            "b": cf["b"],
            "G": cf["G"],
            "huber_loss": float(full_params.get("huber_loss", 0.0)),
            "num_points": len(records),
        }

    extrap_alloc = predict_optimal_allocation(holdout_budget, extrap_fitted)
    full_alloc = predict_optimal_allocation(holdout_budget, full_fitted)

    allocation_comparison = {
        "N_opt": _signed_and_abs_pct_error(extrap_alloc["N_opt"], full_alloc["N_opt"]),
        "D_opt": _signed_and_abs_pct_error(extrap_alloc["D_opt"], full_alloc["D_opt"]),
        "tokens_per_param": _signed_and_abs_pct_error(
            extrap_alloc["tokens_per_param"], full_alloc["tokens_per_param"]
        ),
        "predicted_loss": _signed_and_abs_pct_error(
            extrap_alloc["predicted_loss"], full_alloc["predicted_loss"]
        ),
    }

    holdout_points: list[dict[str, Any]] = []
    extrap_sq_errs: list[float] = []
    extrap_abs_errs: list[float] = []
    extrap_pct_errs: list[float] = []
    full_sq_errs: list[float] = []

    for rec in holdout_records:
        n_i = float(rec["N"])
        d_i = float(rec["D_tokens"])
        obs_l = float(rec["L"])
        pred_extrap = predict_loss(
            n_i,
            d_i,
            E=float(extrap_fitted["E"]),
            A=float(extrap_fitted["A"]),
            B=float(extrap_fitted["B"]),
            alpha=float(extrap_fitted["alpha"]),
            beta=float(extrap_fitted["beta"]),
        )
        pred_full = predict_loss(
            n_i,
            d_i,
            E=float(full_fitted["E"]),
            A=float(full_fitted["A"]),
            B=float(full_fitted["B"]),
            alpha=float(full_fitted["alpha"]),
            beta=float(full_fitted["beta"]),
        )
        err_extrap = pred_extrap - obs_l
        pct_extrap = (err_extrap / obs_l) * 100.0
        err_full = pred_full - obs_l

        extrap_sq_errs.append(err_extrap**2)
        extrap_abs_errs.append(abs(err_extrap))
        extrap_pct_errs.append(abs(pct_extrap))
        full_sq_errs.append(err_full**2)

        holdout_points.append(
            {
                "run_id": rec["run_id"],
                "model": rec["model"],
                "N": n_i,
                "D_tokens": d_i,
                "observed_loss": obs_l,
                "extrap_predicted_loss": float(pred_extrap),
                "full_predicted_loss": float(pred_full),
                "extrap_pct_error": float(pct_extrap),
                "full_pct_error": float((err_full / obs_l) * 100.0),
            }
        )

    return {
        "holdout_budget": float(holdout_budget),
        "train_budgets": sorted({float(r["C_target"]) for r in train_records}),
        "num_train_points": len(train_records),
        "num_holdout_points": len(holdout_records),
        "extrap_fitted_params": extrap_fitted,
        "full_fitted_params": full_fitted,
        "allocation_comparison": allocation_comparison,
        "holdout_loss_evaluation": {
            "holdout_rmse_extrap": float(math.sqrt(sum(extrap_sq_errs) / len(extrap_sq_errs))),
            "holdout_mae_extrap": float(sum(extrap_abs_errs) / len(extrap_abs_errs)),
            "holdout_mape_extrap_pct": float(sum(extrap_pct_errs) / len(extrap_pct_errs)),
            "holdout_rmse_full": float(math.sqrt(sum(full_sq_errs) / len(full_sq_errs))),
            "points": holdout_points,
        },
    }


def _isoflop_summary_entry(
    label: str,
    exponents_json: dict[str, Any] | None,
    profiles_json: list[dict[str, Any]] | None,
    budget_ref: float = 1e16,
) -> dict[str, Any] | None:
    if not isinstance(exponents_json, dict) or not isinstance(exponents_json.get("fit"), dict):
        return None
    fit = exponents_json["fit"]
    boot = exponents_json.get("bootstrap") if isinstance(exponents_json.get("bootstrap"), dict) else {}

    a_val = float(fit["a"])
    b_val = float(fit["b"])
    mult = scaling_multipliers(a_val, b_val, compute_factor=10.0)

    n_opt_ref = None
    d_opt_ref = None
    loss_ref = None
    if isinstance(profiles_json, list):
        for prof in profiles_json:
            if (
                isinstance(prof, dict)
                and prof.get("status") == "ok"
                and abs(float(prof.get("C", 0.0)) - budget_ref) / budget_ref <= 0.05
            ):
                n_opt_ref = float(prof["N_opt"])
                d_opt_ref = float(prof["D_opt"])
                loss_ref = float(prof["predicted_loss"])
                break
    if n_opt_ref is None and fit.get("N_prefactor") and fit.get("D_prefactor"):
        n_opt_ref = float(fit["N_prefactor"]) * (budget_ref**a_val)
        d_opt_ref = float(fit["D_prefactor"]) * (budget_ref**b_val)

    return {
        "source": label,
        "a": a_val,
        "b": b_val,
        "a_ci_10_90": boot.get("a_interval_10_90"),
        "b_ci_10_90": boot.get("b_interval_10_90"),
        "mean_tokens_per_parameter": float(fit.get("mean_tokens_per_parameter", 0.0)) or None,
        "N_R2": float(fit.get("N_R2", 0.0)) or None,
        "D_R2": float(fit.get("D_R2", 0.0)) or None,
        "N_opt_at_1e16": n_opt_ref,
        "D_opt_at_1e16": d_opt_ref,
        "tokens_per_param_at_1e16": (d_opt_ref / n_opt_ref) if (n_opt_ref and d_opt_ref) else None,
        "predicted_loss_at_1e16": loss_ref,
        "10x_compute_multipliers": {
            "N_opt_multiplier": mult["N_opt_multiplier"],
            "D_opt_multiplier": mult["D_opt_multiplier"],
        },
    }


def _parametric_summary_entry(
    label: str,
    params: dict[str, float],
    budget_ref: float = 1e16,
) -> dict[str, Any]:
    alloc = predict_optimal_allocation(budget_ref, params)
    mult = scaling_multipliers(alloc["a"], alloc["b"], compute_factor=10.0)
    return {
        "source": label,
        "E": float(params["E"]),
        "A": float(params["A"]),
        "B": float(params["B"]),
        "alpha": float(params["alpha"]),
        "beta": float(params["beta"]),
        "a": alloc["a"],
        "b": alloc["b"],
        "G": alloc["G"],
        "N_opt_at_1e16": alloc["N_opt"],
        "D_opt_at_1e16": alloc["D_opt"],
        "tokens_per_param_at_1e16": alloc["tokens_per_param"],
        "predicted_loss_at_1e16": alloc["predicted_loss"],
        "10x_compute_multipliers": {
            "N_opt_multiplier": mult["N_opt_multiplier"],
            "D_opt_multiplier": mult["D_opt_multiplier"],
        },
    }


def build_3_source_comparison(
    approach3_params: dict[str, Any],
    records: list[dict[str, Any]],
    results_dir: Path,
    outputs_dir: Path,
    loss_type: str = "eval",
    param_type: str = "total",
    synthetic_mode: bool = False,
    holdout_budget: float = 1e16,
) -> dict[str, Any]:
    """C7: Compare Paper (Source 1) vs. Member B IsoFLOP (Source 2) vs. Approach 3 (Source 3)."""
    paper_rep = _read_json_if_exists(results_dir / "L0_paper_replication.json")
    paper_eq10 = (
        paper_rep.get("eq10_params")
        if isinstance(paper_rep, dict) and isinstance(paper_rep.get("eq10_params"), dict)
        else dict(EQ10_PARAMS)
    )
    paper_cf = compute_closed_form_params(
        A=float(paper_eq10["A"]),
        B=float(paper_eq10["B"]),
        alpha=float(paper_eq10["alpha"]),
        beta=float(paper_eq10["beta"]),
    )

    source_1_paper = {
        "source_name": "Hoffmann et al. (2022) - Chinchilla Paper",
        "eq10_params": paper_eq10,
        "closed_form_eq4": paper_cf,
        "published_approach2_isoflop": {"a": 0.49, "b": 0.51, "note": "Paper Table 2 / Section 3.2"},
        "published_approach1_approx": dict(CHINCHILLA_APPROX_EXPONENTS),
        "published_approach3_tableA3": {"a": 0.46, "b": 0.54},
        "kaplan_2020_baseline": dict(KAPLAN_EXPONENTS),
        "at_1e16_eq10": predict_optimal_allocation(1e16, paper_eq10),
    }

    # Source 2: Member B IsoFLOP outputs
    if synthetic_mode:
        iso_eval_exp = _read_json_if_exists(outputs_dir / "scaling_exponents_synthetic.json")
        iso_eval_prof = _read_json_if_exists(outputs_dir / "isoflop_total_eval_synthetic.json")
        iso_train_exp = None
        iso_train_prof = None
    else:
        iso_eval_exp = _read_json_if_exists(outputs_dir / "scaling_exponents_real.json")
        iso_eval_prof = _read_json_if_exists(outputs_dir / "isoflop_total_eval_real.json")
        iso_train_exp = _read_json_if_exists(outputs_dir / "scaling_exponents_real_train.json")
        iso_train_prof = _read_json_if_exists(outputs_dir / "isoflop_total_train_real.json")

    iso_eval_summary = _isoflop_summary_entry("Approach 2 - IsoFLOP (eval)", iso_eval_exp, iso_eval_prof)
    iso_train_summary = _isoflop_summary_entry("Approach 2 - IsoFLOP (train)", iso_train_exp, iso_train_prof)

    source_2_isoflop = {
        "source_name": "Member B - Approach 2 (IsoFLOP)",
        "mode": "synthetic" if synthetic_mode else "real",
        "eval_loss": iso_eval_summary,
        "train_loss": iso_train_summary,
    }

    # Source 3: Approach 3 (primary + alternate loss_type in real mode for complete comparison)
    primary_summary = _parametric_summary_entry(
        f"Approach 3 - Parametric ({loss_type}, {param_type})",
        approach3_params,
    )
    alt_summary = None
    if not synthetic_mode:
        alt_loss = "train" if loss_type == "eval" else "eval"
        alt_records = load_real_records(results_dir, loss_type=alt_loss, param_type=param_type)
        if len(alt_records) >= 5:
            alt_fitted = fit_parametric_loss(
                [float(r["N"]) for r in alt_records],
                [float(r["D_tokens"]) for r in alt_records],
                [float(r["L"]) for r in alt_records],
                delta=DEFAULT_HUBER_DELTA,
            )
            alt_summary = _parametric_summary_entry(
                f"Approach 3 - Parametric ({alt_loss}, {param_type})",
                alt_fitted,
            )

    source_3_parametric = {
        "source_name": "Member C - Approach 3 (Parametric)",
        "primary": primary_summary,
        "alternate_loss_type": alt_summary,
    }

    # Unified summary table for quick inspection & reporting
    summary_table: list[dict[str, Any]] = [
        _parametric_summary_entry("Paper Eq. 10 (Hoffmann et al., 2022)", paper_eq10),
        {
            "source": "Paper Approach 3 (Table A3)",
            "a": 0.46,
            "b": 0.54,
            "10x_compute_multipliers": {
                "N_opt_multiplier": 10.0**0.46,
                "D_opt_multiplier": 10.0**0.54,
            },
        },
        {
            "source": "Kaplan et al. (2020)",
            "a": KAPLAN_EXPONENTS["a"],
            "b": KAPLAN_EXPONENTS["b"],
            "10x_compute_multipliers": {
                "N_opt_multiplier": 10.0 ** KAPLAN_EXPONENTS["a"],
                "D_opt_multiplier": 10.0 ** KAPLAN_EXPONENTS["b"],
            },
        },
    ]
    if iso_eval_summary is not None:
        summary_table.append(iso_eval_summary)
    if iso_train_summary is not None:
        summary_table.append(iso_train_summary)
    summary_table.append(primary_summary)
    if alt_summary is not None:
        summary_table.append(alt_summary)

    extrapolation = run_extrapolation_check(
        records,
        holdout_budget=holdout_budget,
        full_params=approach3_params,
    )

    calculator_budgets = [1e14, 3e14, 1e15, 3e15, 1e16, 1e17, 1e18]
    calculator_examples = [
        predict_optimal_allocation(c_val, approach3_params) for c_val in calculator_budgets
    ]

    return {
        "metadata": {
            "task": "C5/C6/C7 Approach 3 Prediction, Extrapolation & 3-Source Comparison",
            "mode": "synthetic_check" if synthetic_mode else "real_data",
            "loss_type": loss_type,
            "param_type": param_type,
            "num_points": len(records),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "source_1_paper": source_1_paper,
        "source_2_isoflop": source_2_isoflop,
        "source_3_parametric": source_3_parametric,
        "summary_table": summary_table,
        "extrapolation_c1e16": extrapolation,
        "calculator_examples": calculator_examples,
    }


def _print_report(
    comparison: dict[str, Any],
    figure_path: Path,
    comparison_path: Path,
    custom_budget: float | None = None,
) -> None:
    sep = "=" * 92
    sub = "-" * 92
    print(sep)
    print("APPROACH 3 - PREDICTION, CONTOUR (C5), EXTRAPOLATION (C6) & 3-SOURCE COMPARISON (C7)")
    print(sep)
    print(f"  [C5] Contour plot (300 DPI) : {figure_path}")
    print(f"  [C7] Comparison JSON        : {comparison_path}")

    extrap = comparison["extrapolation_c1e16"]
    alloc_cmp = extrap["allocation_comparison"]
    h_eval = extrap["holdout_loss_evaluation"]
    print(sub)
    print(
        f"[C6] KIEM DINH NGOAI SUY (Fit tren {extrap['num_train_points']} runs voi C < {extrap['holdout_budget']:.0e}"
        f" -> du doan C = {extrap['holdout_budget']:.0e}, holdout={extrap['num_holdout_points']} runs)"
    )
    print(f"{'Dai luong':<20} | {'Ngoai suy (<1e16)':>18} | {'Fit toan bo':>18} | {'Sai so (%)':>14}")
    print(sub)
    for key, label in (
        ("N_opt", "N_opt"),
        ("D_opt", "D_opt"),
        ("tokens_per_param", "D_opt / N_opt"),
        ("predicted_loss", "Loss du doan"),
    ):
        row = alloc_cmp[key]
        print(
            f"{label:<20} | {row['extrapolated']:>18.4f} | {row['full_fit']:>18.4f} | "
            f"{row['signed_pct_error']:>+13.2f}%"
        )
    print(
        f"  Holdout C=1e16 loss accuracy: RMSE={h_eval['holdout_rmse_extrap']:.4f}, "
        f"MAE={h_eval['holdout_mae_extrap']:.4f}, MAPE={h_eval['holdout_mape_extrap_pct']:.2f}%"
    )

    print(sub)
    print("[C7] SO SANH 3 NGUON (Bai bao goc vs. Approach 2 IsoFLOP vs. Approach 3 Parametric)")
    print(f"{'Nguon':<42} | {'a':>7} | {'b':>7} | {'10^a':>7} | {'10^b':>7} | {'N_opt@1e16':>12} | {'D/N@1e16':>9}")
    print(sub)
    for item in comparison["summary_table"]:
        a_v = item.get("a")
        b_v = item.get("b")
        m_n = item.get("10x_compute_multipliers", {}).get("N_opt_multiplier")
        m_d = item.get("10x_compute_multipliers", {}).get("D_opt_multiplier")
        n_16 = item.get("N_opt_at_1e16")
        ratio_16 = item.get("tokens_per_param_at_1e16")
        print(
            f"{item['source']:<42} | "
            f"{f'{a_v:.4f}' if a_v is not None else 'n/a':>7} | "
            f"{f'{b_v:.4f}' if b_v is not None else 'n/a':>7} | "
            f"{f'{m_n:.3f}' if m_n is not None else 'n/a':>7} | "
            f"{f'{m_d:.3f}' if m_d is not None else 'n/a':>7} | "
            f"{f'{n_16:,.0f}' if n_16 is not None else 'n/a':>12} | "
            f"{f'{ratio_16:.2f}' if ratio_16 is not None else 'n/a':>9}"
        )

    print(sub)
    print("[C7] CALCULATOR (Approach 3 primary)")
    calc_rows = comparison["calculator_examples"]
    if custom_budget is not None:
        primary = comparison["source_3_parametric"]["primary"]
        calc_rows = [predict_optimal_allocation(custom_budget, primary)] + calc_rows
    for row in calc_rows:
        print(
            f"  C={row['C_flops']:.2e} -> N_opt={row['N_opt']:>13,.0f}, "
            f"D_opt={row['D_opt']:>14,.0f}, D/N={row['tokens_per_param']:>6.2f}, "
            f"L_hat={row['predicted_loss']:.4f}"
        )
    print(sep)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Approach 3: Contour (C5), Extrapolation (C6), 3-Source Comparison & Calculator (C7)."
    )
    parser.add_argument(
        "--test-synthetic",
        action="store_true",
        help="Chay pipeline du doan va ngoai suy tren bo du lieu synthetic 24 diem tu Eq. 10.",
    )
    parser.add_argument(
        "--loss-type",
        choices=VALID_LOSS_TYPES,
        default="eval",
        help="Loai loss su dung tu Schema 1.0: eval (mac dinh) hoac train.",
    )
    parser.add_argument(
        "--param-type",
        choices=VALID_PARAM_TYPES,
        default="total",
        help="Loai tham so mo hinh: total (N_total, mac dinh) hoac nonembed (N_nonembed).",
    )
    parser.add_argument(
        "--holdout-budget",
        type=float,
        default=1e16,
        help="Ngan sach FLOPs giu lai de kiem dinh ngoai suy C6 (mac dinh: 1e16).",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="Ngan sach FLOPs tuy chon de in nhanh du doan (N_opt, D_opt, L_hat).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Thu muc chua log ket qua (mac dinh: <project_root>/results).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Thu muc chua ket qua Mang B (mac dinh: <project_root>/analysis/outputs).",
    )
    parser.add_argument(
        "--figure-out",
        type=Path,
        default=None,
        help="Duong dan luu bieu do contour 300 DPI.",
    )
    parser.add_argument(
        "--comparison-out",
        type=Path,
        default=None,
        help="Duong dan luu file JSON so sanh 3 nguon.",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Bo qua cache approach3_fit_params.json va khop lai truc tiep tu results/.",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    project_root = DEFAULT_PROJECT_ROOT
    results_dir = args.results_dir if args.results_dir is not None else project_root / "results"
    outputs_dir = args.outputs_dir if args.outputs_dir is not None else project_root / "analysis" / "outputs"

    if args.test_synthetic:
        records = _synthetic_records()
        fitted = fit_parametric_loss(
            [float(r["N"]) for r in records],
            [float(r["D_tokens"]) for r in records],
            [float(r["L"]) for r in records],
            delta=DEFAULT_HUBER_DELTA,
        )
        figure_path = (
            args.figure_out
            if args.figure_out is not None
            else project_root / "figures" / "fig_approach3_contour_synthetic.png"
        )
        comparison_path = (
            args.comparison_out
            if args.comparison_out is not None
            else results_dir / "L0_predict_synthetic_check.json"
        )
        plot_approach3_contour(
            fitted,
            records,
            figure_path,
            loss_type="synthetic",
            param_type="total",
        )
        comparison = build_3_source_comparison(
            fitted,
            records,
            results_dir=results_dir,
            outputs_dir=outputs_dir,
            loss_type="eval",
            param_type="total",
            synthetic_mode=True,
            holdout_budget=args.holdout_budget,
        )
    else:
        records = load_real_records(
            results_dir,
            loss_type=args.loss_type,
            param_type=args.param_type,
        )
        if len(records) < 5:
            raise SystemExit(
                f"Khong du du lieu thuc nghiem trong '{results_dir}' (can >= 5 diem, tim thay {len(records)})."
            )

        # Reuse approach3_fit_params.json only if mode and all run records match exactly
        fit_json = _read_json_if_exists(results_dir / "approach3_fit_params.json")
        if not args.refit and _fit_matches_records(fit_json, records, args.loss_type, args.param_type):
            fitted = {
                **_extract_param_dict(fit_json),
                "a": float(fit_json["a"]),
                "b": float(fit_json["b"]),
                "G": float(fit_json["G"]),
                "huber_loss": float(fit_json["huber_loss"]),
                "num_points": int(fit_json["num_points"]),
            }
        else:
            fitted = fit_parametric_loss(
                [float(r["N"]) for r in records],
                [float(r["D_tokens"]) for r in records],
                [float(r["L"]) for r in records],
                delta=DEFAULT_HUBER_DELTA,
            )
        if args.param_type == "nonembed":
            print(
                "Note: --param-type nonembed uses the 6 * N_nonembed * D approximation "
                "for IsoFLOP curves and optimal allocation."
            )

        figure_path = (
            args.figure_out
            if args.figure_out is not None
            else project_root / "figures" / "fig_approach3_contour.png"
        )
        comparison_path = (
            args.comparison_out
            if args.comparison_out is not None
            else results_dir / "comparison_3_sources.json"
        )
        plot_approach3_contour(
            fitted,
            records,
            figure_path,
            loss_type=args.loss_type,
            param_type=args.param_type,
        )
        comparison = build_3_source_comparison(
            fitted,
            records,
            results_dir=results_dir,
            outputs_dir=outputs_dir,
            loss_type=args.loss_type,
            param_type=args.param_type,
            synthetic_mode=False,
            holdout_budget=args.holdout_budget,
        )

    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    with comparison_path.open("w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2, ensure_ascii=False)

    _print_report(
        comparison,
        figure_path=figure_path,
        comparison_path=comparison_path,
        custom_budget=args.budget,
    )


if __name__ == "__main__":
    main()

