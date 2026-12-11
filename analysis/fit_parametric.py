"""Approach 3: Parametric Loss Function Fitting (Hoffmann et al., 2022).

Fits the Chinchilla parametric loss model (Section 3.3 & Appendix D.2):
    L_hat(N, D) = E + A / N^alpha + B / D^beta

using log-space parameterization (E = exp(e), A = exp(a_log), B = exp(b_log)),
logsumexp for numerical stability, Huber loss (delta = 1e-3) on log-residuals,
and multi-start L-BFGS-B optimization.

Exposes `fit_parametric_loss(N_arr, D_arr, L_arr)` for downstream scripts
(`analysis/predict.py`, `notebooks/demo.ipynb`).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import huber, logsumexp

# Support both `python analysis/fit_parametric.py` and `from analysis.fit_parametric import ...`
try:
    from analysis.paper_replication import (
        EQ10_PARAMS,
        compute_closed_form_params,
        compute_flops_6nd,
        predict_loss,
    )
except ImportError:  # pragma: no cover
    from paper_replication import (  # type: ignore[no-redef]
        EQ10_PARAMS,
        compute_closed_form_params,
        compute_flops_6nd,
        predict_loss,
    )

# ---------------------------------------------------------------------------
# Default optimization & synthetic-grid settings
# ---------------------------------------------------------------------------

DEFAULT_HUBER_DELTA: float = 1e-3

# Multi-start initialization grid (Section 3.3 / Appendix D.2 style)
DEFAULT_INIT_GRID: dict[str, tuple[float, ...]] = {
    "e": (0.0, 0.75, 1.5),
    "a_log": (2.0, 5.0, 8.0),
    "b_log": (2.0, 5.0, 8.0),
    "alpha": (0.1, 0.35, 0.6),
    "beta": (0.1, 0.35, 0.6),
}

# Bounds: alpha > 0, beta > 0; wide safe bounds on log-scales to prevent overflow
PARAM_BOUNDS: list[tuple[float, float]] = [
    (-10.0, 10.0),   # e = log(E)
    (-10.0, 30.0),   # a_log = log(A)
    (-10.0, 30.0),   # b_log = log(B)
    (1e-4, 5.0),     # alpha > 0
    (1e-4, 5.0),     # beta > 0
]

# 24-configuration synthetic grid: 8 model sizes (S1-S8) x 3 compute budgets (1e14..1e16)
SYNTHETIC_MODEL_SIZES: list[tuple[str, float]] = [
    ("S1", 3.0e5),
    ("S2", 6.0e5),
    ("S3", 1.2e6),
    ("S4", 2.5e6),
    ("S5", 5.0e6),
    ("S6", 1.0e7),
    ("S7", 2.0e7),
    ("S8", 4.0e7),
]

SYNTHETIC_COMPUTE_BUDGETS: list[float] = [1e14, 1e15, 1e16]


# ---------------------------------------------------------------------------
# Objective & fitting core (Approach 3)
# ---------------------------------------------------------------------------


def _huber_objective_and_grad(
    theta: np.ndarray,
    log_N: np.ndarray,
    log_D: np.ndarray,
    log_L: np.ndarray,
    delta: float = DEFAULT_HUBER_DELTA,
) -> tuple[float, np.ndarray]:
    """Compute total Huber loss on log-residuals and its exact gradient.

    theta = [e, a_log, b_log, alpha, beta]
    log L_hat(N, D) = logsumexp([e, a_log - alpha*log(N), b_log - beta*log(D)])
    r_i = log L_hat(N_i, D_i) - log L_i
    """
    e, a_log, b_log, alpha, beta = theta

    u0 = np.full_like(log_N, e, dtype=np.float64)
    u1 = a_log - alpha * log_N
    u2 = b_log - beta * log_D

    terms = np.vstack((u0, u1, u2))  # shape (3, M)
    log_L_hat = logsumexp(terms, axis=0)
    residuals = log_L_hat - log_L

    loss = float(np.sum(huber(delta, residuals)))

    # Derivative of scipy.special.huber(delta, r) w.r.t. r is clip(r, -delta, delta)
    d_huber_dr = np.clip(residuals, -delta, delta)

    # Softmax weights w_k = exp(u_k - log_L_hat) = d(log_L_hat)/d(u_k)
    weights = np.exp(terms - log_L_hat)

    grad_e = float(np.sum(d_huber_dr * weights[0]))
    grad_a_log = float(np.sum(d_huber_dr * weights[1]))
    grad_b_log = float(np.sum(d_huber_dr * weights[2]))
    grad_alpha = float(np.sum(d_huber_dr * weights[1] * (-log_N)))
    grad_beta = float(np.sum(d_huber_dr * weights[2] * (-log_D)))

    grad = np.array(
        [grad_e, grad_a_log, grad_b_log, grad_alpha, grad_beta],
        dtype=np.float64,
    )
    return loss, grad


def fit_parametric_loss(
    N_arr: np.ndarray | list[float],
    D_arr: np.ndarray | list[float],
    L_arr: np.ndarray | list[float],
    delta: float = DEFAULT_HUBER_DELTA,
    init_grid: dict[str, tuple[float, ...]] | None = None,
) -> dict[str, float | int]:
    """Fit L_hat(N, D) = E + A / N^alpha + B / D^beta via multi-start L-BFGS-B.

    Parameters
    ----------
    N_arr : array-like
        Model parameter counts N_i (> 0).
    D_arr : array-like
        Training token counts D_i (> 0).
    L_arr : array-like
        Observed losses L_i (> 0).
    delta : float, default 1e-3
        Huber loss transition threshold on log-loss residuals.
    init_grid : dict, optional
        Custom initialization grid for keys ('e', 'a_log', 'b_log', 'alpha', 'beta').

    Returns
    -------
    dict
        Fitted parameters and derived Eq. 4 constants:
        `E`, `A`, `B`, `alpha`, `beta`, `a`, `b`, `G`, `huber_loss`, `num_points`.
    """
    N = np.asarray(N_arr, dtype=np.float64)
    D = np.asarray(D_arr, dtype=np.float64)
    L = np.asarray(L_arr, dtype=np.float64)

    if not (N.ndim == D.ndim == L.ndim == 1):
        raise ValueError("N_arr, D_arr, and L_arr must be 1D arrays.")
    if not (len(N) == len(D) == len(L)):
        raise ValueError("N_arr, D_arr, and L_arr must have the same length.")
    if len(N) < 5:
        raise ValueError(f"At least 5 data points are required to fit 5 parameters; got {len(N)}.")
    if np.any(N <= 0) or np.any(D <= 0) or np.any(L <= 0):
        raise ValueError("All N, D, and L values must be strictly positive.")

    log_N = np.log(N)
    log_D = np.log(D)
    log_L = np.log(L)

    grid = init_grid if init_grid is not None else DEFAULT_INIT_GRID
    initial_points = itertools.product(
        grid["e"],
        grid["a_log"],
        grid["b_log"],
        grid["alpha"],
        grid["beta"],
    )

    best_loss = math.inf
    best_theta: np.ndarray | None = None

    for x0 in initial_points:
        res = minimize(
            _huber_objective_and_grad,
            x0=np.array(x0, dtype=np.float64),
            args=(log_N, log_D, log_L, delta),
            method="L-BFGS-B",
            jac=True,
            bounds=PARAM_BOUNDS,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 1000},
        )
        if np.isfinite(res.fun) and res.fun < best_loss:
            best_loss = float(res.fun)
            best_theta = res.x.copy()

    if best_theta is None:
        raise RuntimeError("L-BFGS-B failed to find a finite solution across the initialization grid.")

    e_opt, a_log_opt, b_log_opt, alpha_opt, beta_opt = (float(v) for v in best_theta)
    E_opt = math.exp(e_opt)
    A_opt = math.exp(a_log_opt)
    B_opt = math.exp(b_log_opt)

    closed_form = compute_closed_form_params(A=A_opt, B=B_opt, alpha=alpha_opt, beta=beta_opt)

    return {
        "E": E_opt,
        "A": A_opt,
        "B": B_opt,
        "alpha": alpha_opt,
        "beta": beta_opt,
        "a": closed_form["a"],
        "b": closed_form["b"],
        "G": closed_form["G"],
        "huber_loss": best_loss,
        "num_points": int(len(N)),
    }


# ---------------------------------------------------------------------------
# Synthetic data generator (--test-synthetic mode)
# ---------------------------------------------------------------------------


def generate_synthetic_grid(
    noise_std: float = 0.002,
    seed: int = 42,
    params: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Generate 24 synthetic runs (S1-S8 x C in [1e14, 1e15, 1e16]) from Eq. 10."""
    p = params if params is not None else EQ10_PARAMS
    rng = np.random.default_rng(seed)

    records: list[dict[str, Any]] = []
    for C in SYNTHETIC_COMPUTE_BUDGETS:
        for size_label, N in SYNTHETIC_MODEL_SIZES:
            D = C / (6.0 * N)
            true_loss = predict_loss(
                N,
                D,
                E=p["E"],
                A=p["A"],
                B=p["B"],
                alpha=p["alpha"],
                beta=p["beta"],
            )
            noisy_loss = max(1e-6, true_loss + float(rng.normal(0.0, noise_std)))
            records.append(
                {
                    "model_id": size_label,
                    "C_flops": compute_flops_6nd(N, D),
                    "N": N,
                    "D": D,
                    "true_loss": true_loss,
                    "observed_loss": noisy_loss,
                }
            )
    return records


# ---------------------------------------------------------------------------
# Real experiment results loader (default CLI mode)
# ---------------------------------------------------------------------------

IGNORED_RESULT_FILENAMES: set[str] = {
    "approach3_fit_params.json",
    "comparison_3_sources.json",
    "isoflop_fit_results.json",
    "bootstrap_results.json",
}

VALID_LOSS_TYPES: tuple[str, ...] = ("eval", "train")
VALID_PARAM_TYPES: tuple[str, ...] = ("total", "nonembed")


def _validate_load_options(loss_type: str, param_type: str) -> None:
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f"Unsupported loss_type {loss_type!r}; expected one of {VALID_LOSS_TYPES}.")
    if param_type not in VALID_PARAM_TYPES:
        raise ValueError(f"Unsupported param_type {param_type!r}; expected one of {VALID_PARAM_TYPES}.")


def _to_positive_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def _extract_schema1_record(
    item: dict[str, Any],
    source_name: str,
    loss_type: str = "eval",
    param_type: str = "total",
) -> dict[str, Any] | None:
    """Extract normalized Schema 1.0 fields from a single run dict."""
    _validate_load_options(loss_type, param_type)

    model_block = item.get("model")
    compute_block = item.get("compute")
    results_block = item.get("results")
    if not (isinstance(model_block, dict) and isinstance(compute_block, dict) and isinstance(results_block, dict)):
        return None

    status = item.get("status", "completed")
    if status != "completed":
        return None

    n_total = _to_positive_float(model_block.get("N_total"))
    n_nonembed = _to_positive_float(model_block.get("N_nonembed"))
    d_tokens = _to_positive_float(compute_block.get("D_tokens"))
    c_flops_6nd = _to_positive_float(compute_block.get("C_flops_6ND"))
    c_target = _to_positive_float(compute_block.get("C_target")) or c_flops_6nd
    eval_loss = _to_positive_float(results_block.get("final_eval_loss"))
    train_loss = _to_positive_float(results_block.get("final_train_loss_smoothed"))

    n_selected = n_total if param_type == "total" else n_nonembed
    l_selected = eval_loss if loss_type == "eval" else train_loss

    if n_selected is None or d_tokens is None or l_selected is None:
        return None

    if c_flops_6nd is None and n_total is not None:
        c_flops_6nd = compute_flops_6nd(n_total, d_tokens)
    if c_target is None:
        c_target = c_flops_6nd if c_flops_6nd is not None else compute_flops_6nd(n_selected, d_tokens)
    if n_total is not None:
        expected_6nd = compute_flops_6nd(n_total, d_tokens)
        if c_flops_6nd is not None and abs(expected_6nd - c_flops_6nd) / expected_6nd > 1e-3:
            return None
        if abs(expected_6nd - c_target) / c_target > 0.05:
            return None

    return {
        "run_id": str(item.get("run_id") or Path(source_name).stem),
        "model": str(model_block.get("name") or ""),
        "source_file": source_name,
        "synthetic": bool(item.get("synthetic", False)),
        "N_total": n_total,
        "N_nonembed": n_nonembed,
        "N": n_selected,
        "D_tokens": d_tokens,
        "C_target": c_target,
        "C_flops_6ND": c_flops_6nd if c_flops_6nd is not None else c_target,
        "eval_loss": eval_loss,
        "train_loss": train_loss,
        "L": l_selected,
    }


def _extract_point_from_dict(
    item: dict[str, Any],
    loss_type: str = "eval",
    param_type: str = "total",
) -> tuple[float, float, float] | None:
    """Extract (N, D, L) from Schema 1.0 nested dicts or legacy flat dicts."""
    _validate_load_options(loss_type, param_type)

    schema1 = _extract_schema1_record(item, source_name="", loss_type=loss_type, param_type=param_type)
    if schema1 is not None:
        return (float(schema1["N"]), float(schema1["D_tokens"]), float(schema1["L"]))

    # Do not fall back to legacy flat keys if this was an incomplete/invalid Schema 1.0 object
    if isinstance(item.get("model"), dict) and isinstance(item.get("compute"), dict) and isinstance(item.get("results"), dict):
        return None

    n_keys = ("N_total", "N", "num_params", "n_params", "params") if param_type == "total" else ("N_nonembed", "N", "num_params", "n_params", "params")
    d_keys = ("D_tokens", "D", "tokens", "num_tokens", "n_tokens", "training_tokens")
    if loss_type == "eval":
        l_keys = ("final_eval_loss", "eval_loss", "val_loss", "L", "final_loss", "loss")
    else:
        l_keys = ("final_train_loss_smoothed", "train_loss", "smoothed_loss", "L", "final_loss", "loss")

    n_val = next((item[k] for k in n_keys if k in item and item[k] is not None), None)
    d_val = next((item[k] for k in d_keys if k in item and item[k] is not None), None)
    l_val = next((item[k] for k in l_keys if k in item and item[k] is not None), None)

    n_f = _to_positive_float(n_val)
    d_f = _to_positive_float(d_val)
    l_f = _to_positive_float(l_val)
    if n_f is not None and d_f is not None and l_f is not None:
        return (n_f, d_f, l_f)
    return None


def load_real_records(
    results_dir: Path,
    loss_type: str = "eval",
    param_type: str = "total",
    include_synthetic: bool = False,
) -> list[dict[str, Any]]:
    """Read Schema 1.0 run files `results/C*.json` (excluding L0_* and summary JSONs)."""
    _validate_load_options(loss_type, param_type)
    if not results_dir.exists():
        return []

    records: list[dict[str, Any]] = []
    seen_run_ids: dict[str, str] = {}
    for json_path in sorted(results_dir.glob("C*.json")):
        if (
            not json_path.name.startswith("C")
            or json_path.name.startswith("L0_")
            or json_path.name in IGNORED_RESULT_FILENAMES
            or "_seed" in json_path.stem
        ):
            continue

        with json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        candidates: list[dict[str, Any]] = []
        if isinstance(payload, dict):
            if isinstance(payload.get("runs"), list):
                candidates.extend(x for x in payload["runs"] if isinstance(x, dict))
            else:
                candidates.append(payload)
        elif isinstance(payload, list):
            candidates.extend(x for x in payload if isinstance(x, dict))

        for item in candidates:
            rec = _extract_schema1_record(
                item,
                source_name=json_path.name,
                loss_type=loss_type,
                param_type=param_type,
            )
            if rec is None:
                # Support legacy flat-dict run files named C*.json if encountered
                pts = _extract_point_from_dict(item, loss_type=loss_type, param_type=param_type)
                if pts is None:
                    continue
                n_val, d_val, l_val = pts
                c_val = _to_positive_float(item.get("C_target")) or _to_positive_float(item.get("C_flops_6ND")) or compute_flops_6nd(n_val, d_val)
                is_syn = bool(item.get("synthetic", False))
                rec = {
                    "run_id": str(item.get("run_id") or json_path.stem),
                    "model": str(item.get("model") or ""),
                    "source_file": json_path.name,
                    "synthetic": is_syn,
                    "N_total": n_val if param_type == "total" else None,
                    "N_nonembed": n_val if param_type == "nonembed" else None,
                    "N": n_val,
                    "D_tokens": d_val,
                    "C_target": c_val,
                    "C_flops_6ND": compute_flops_6nd(n_val, d_val),
                    "eval_loss": l_val if loss_type == "eval" else None,
                    "train_loss": l_val if loss_type == "train" else None,
                    "L": l_val,
                }
            if rec["synthetic"] and not include_synthetic:
                continue
            run_id = str(rec["run_id"])
            previous = seen_run_ids.get(run_id)
            if previous is not None:
                raise ValueError(f"Duplicate run_id {run_id!r} in {previous!r} and {json_path.name!r}.")
            seen_run_ids[run_id] = json_path.name
            records.append(rec)

    records.sort(key=lambda r: (float(r["C_target"]), float(r["N"])))
    return records


def load_real_results(
    results_dir: Path,
    loss_type: str = "eval",
    param_type: str = "total",
    include_synthetic: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Read real `results/C*.json` runs and return (N_arr, D_arr, L_arr, loaded_files)."""
    records = load_real_records(
        results_dir,
        loss_type=loss_type,
        param_type=param_type,
        include_synthetic=include_synthetic,
    )
    N_list = [float(r["N"]) for r in records]
    D_list = [float(r["D_tokens"]) for r in records]
    L_list = [float(r["L"]) for r in records]
    loaded_files = list(dict.fromkeys(str(r["source_file"]) for r in records))

    return (
        np.asarray(N_list, dtype=np.float64),
        np.asarray(D_list, dtype=np.float64),
        np.asarray(L_list, dtype=np.float64),
        loaded_files,
    )


# ---------------------------------------------------------------------------
# Reporting & CLI entrypoints
# ---------------------------------------------------------------------------


def run_synthetic_check(
    output_path: Path,
    noise_std: float = 0.002,
    seed: int = 42,
) -> dict[str, Any]:
    """Run synthetic recovery test on 24 configs (S1-S8, C=1e14..1e16)."""
    records = generate_synthetic_grid(noise_std=noise_std, seed=seed, params=EQ10_PARAMS)

    N_arr = np.array([r["N"] for r in records], dtype=np.float64)
    D_arr = np.array([r["D"] for r in records], dtype=np.float64)
    L_arr = np.array([r["observed_loss"] for r in records], dtype=np.float64)

    fitted = fit_parametric_loss(N_arr, D_arr, L_arr, delta=DEFAULT_HUBER_DELTA)

    true_cf = compute_closed_form_params(
        A=EQ10_PARAMS["A"],
        B=EQ10_PARAMS["B"],
        alpha=EQ10_PARAMS["alpha"],
        beta=EQ10_PARAMS["beta"],
    )
    true_all: dict[str, float] = {
        "E": EQ10_PARAMS["E"],
        "A": EQ10_PARAMS["A"],
        "B": EQ10_PARAMS["B"],
        "alpha": EQ10_PARAMS["alpha"],
        "beta": EQ10_PARAMS["beta"],
        "a": true_cf["a"],
        "b": true_cf["b"],
        "G": true_cf["G"],
    }

    comparison: dict[str, dict[str, float]] = {}
    for key, true_val in true_all.items():
        rec_val = float(fitted[key])
        abs_err = abs(rec_val - true_val)
        rel_err_pct = (abs_err / abs(true_val)) * 100.0
        comparison[key] = {
            "true": true_val,
            "recovered": rec_val,
            "abs_error": abs_err,
            "rel_error_pct": rel_err_pct,
        }

    # Evaluate prediction RMSE against observed and noiseless losses
    L_pred = np.array(
        [
            predict_loss(
                r["N"],
                r["D"],
                E=float(fitted["E"]),
                A=float(fitted["A"]),
                B=float(fitted["B"]),
                alpha=float(fitted["alpha"]),
                beta=float(fitted["beta"]),
            )
            for r in records
        ],
        dtype=np.float64,
    )
    L_true = np.array([r["true_loss"] for r in records], dtype=np.float64)
    rmse_vs_observed = float(np.sqrt(np.mean((L_pred - L_arr) ** 2)))
    rmse_vs_true = float(np.sqrt(np.mean((L_pred - L_true) ** 2)))

    payload: dict[str, Any] = {
        "metadata": {
            "mode": "synthetic_check",
            "method": "L-BFGS-B + Huber Loss (delta=1e-3) + logsumexp",
            "noise_std": noise_std,
            "seed": seed,
            "num_points": len(records),
            "compute_budgets": SYNTHETIC_COMPUTE_BUDGETS,
            "model_sizes": dict(SYNTHETIC_MODEL_SIZES),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "true_params": true_all,
        "fitted_params": fitted,
        "parameter_comparison": comparison,
        "fit_quality": {
            "huber_loss": float(fitted["huber_loss"]),
            "rmse_vs_observed_loss": rmse_vs_observed,
            "rmse_vs_noiseless_loss": rmse_vs_true,
        },
        "synthetic_data": records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    sep = "=" * 86
    sub = "-" * 86
    print(sep)
    print("APPROACH 3 - PARAMETRIC LOSS FITTING (SYNTHETIC RECOVERY CHECK)")
    print(sep)
    print(
        f"  Grid: 24 cau hinh (S1-S8 x C in [1e14, 1e15, 1e16]), "
        f"Gaussian noise std = {noise_std}, seed = {seed}"
    )
    print(f"  Huber loss (delta={DEFAULT_HUBER_DELTA}): {fitted['huber_loss']:.6e}")
    print(f"  RMSE vs observed loss : {rmse_vs_observed:.6f}")
    print(f"  RMSE vs noiseless loss: {rmse_vs_true:.6f}")
    print(sub)
    print(f"{'Tham so':<10} | {'Gia tri goc':>14} | {'Khoi phuc':>14} | {'Sai so tuyet doi':>16} | {'Sai so (%)':>10}")
    print(sub)
    for key in ("E", "A", "B", "alpha", "beta", "a", "b", "G"):
        c = comparison[key]
        print(
            f"{key:<10} | {c['true']:>14.6f} | {c['recovered']:>14.6f} | "
            f"{c['abs_error']:>16.6f} | {c['rel_error_pct']:>9.3f}%"
        )
    print(sub)
    print(f"Da luu ket qua kiem thu tai: {output_path}")
    print(sep)
    return payload


def run_real_fit(
    results_dir: Path,
    output_path: Path,
    loss_type: str = "eval",
    param_type: str = "total",
) -> dict[str, Any]:
    """Fit Approach 3 parametric model on real experiment logs in results/C*.json."""
    _validate_load_options(loss_type, param_type)
    records = load_real_records(results_dir, loss_type=loss_type, param_type=param_type)
    loaded_files = list(dict.fromkeys(str(r["source_file"]) for r in records))
    if len(records) < 5:
        raise SystemExit(
            f"Khong du du lieu thuc nghiem trong '{results_dir}' "
            f"(tim thay {len(records)} diem tu {len(loaded_files)} file, can toi thieu 5 diem). "
            "Hay chay voi `--test-synthetic` de kiem thu pipeline truoc."
        )

    N_arr = np.asarray([float(r["N"]) for r in records], dtype=np.float64)
    D_arr = np.asarray([float(r["D_tokens"]) for r in records], dtype=np.float64)
    L_arr = np.asarray([float(r["L"]) for r in records], dtype=np.float64)

    fitted = fit_parametric_loss(N_arr, D_arr, L_arr, delta=DEFAULT_HUBER_DELTA)

    L_pred = np.asarray(
        [
            predict_loss(
                float(n_i),
                float(d_i),
                E=float(fitted["E"]),
                A=float(fitted["A"]),
                B=float(fitted["B"]),
                alpha=float(fitted["alpha"]),
                beta=float(fitted["beta"]),
            )
            for n_i, d_i in zip(N_arr, D_arr)
        ],
        dtype=np.float64,
    )
    residuals = L_pred - L_arr
    rmse = float(np.sqrt(np.mean(residuals**2)))
    mae = float(np.mean(np.abs(residuals)))
    max_abs_err = float(np.max(np.abs(residuals)))
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((L_arr - np.mean(L_arr)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    data_points = []
    for rec, pred_val, res_val in zip(records, L_pred, residuals):
        data_points.append(
            {
                "run_id": rec["run_id"],
                "model": rec["model"],
                "source_file": rec["source_file"],
                "C_target": rec["C_target"],
                "C_flops_6ND": rec["C_flops_6ND"],
                "N_total": rec["N_total"],
                "N_nonembed": rec["N_nonembed"],
                "N": rec["N"],
                "D_tokens": rec["D_tokens"],
                "eval_loss": rec["eval_loss"],
                "train_loss": rec["train_loss"],
                "observed_loss": rec["L"],
                "predicted_loss": float(pred_val),
                "residual": float(res_val),
            }
        )

    payload: dict[str, Any] = {
        "metadata": {
            "mode": "real_data_fit",
            "method": "L-BFGS-B + Huber Loss (delta=1e-3) + logsumexp",
            "huber_delta": DEFAULT_HUBER_DELTA,
            "loss_type": loss_type,
            "param_type": param_type,
            "num_files": len(loaded_files),
            "source_files": loaded_files,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        **fitted,
        "fit_quality": {
            "huber_loss": float(fitted["huber_loss"]),
            "rmse": rmse,
            "mae": mae,
            "max_abs_error": max_abs_err,
            "r2": r2,
        },
        "data_points": data_points,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    sep = "=" * 86
    print(sep)
    print("APPROACH 3 - PARAMETRIC LOSS FITTING (REAL EXPERIMENT DATA)")
    print(sep)
    print(f"  Che do          : loss_type={loss_type}, param_type={param_type}")
    print(f"  So file doc vao : {len(loaded_files)} ({', '.join(loaded_files)})")
    print(f"  So diem du lieu : {fitted['num_points']}")
    print(f"  Huber loss      : {fitted['huber_loss']:.6e} | RMSE={rmse:.6f} | MAE={mae:.6f} | R2={r2:.6f}")
    print(
        f"  Tham so khop    : E={fitted['E']:.6f}, A={fitted['A']:.4f}, B={fitted['B']:.4f}, "
        f"alpha={fitted['alpha']:.6f}, beta={fitted['beta']:.6f}"
    )
    print(
        f"  Eq. 4 suy ra    : a={fitted['a']:.6f}, b={fitted['b']:.6f}, G={fitted['G']:.6f}"
    )
    print(f"  Da luu ket qua  : {output_path}")
    print(sep)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Approach 3: Fit Chinchilla parametric loss L(N, D) = E + A/N^alpha + B/D^beta."
    )
    parser.add_argument(
        "--test-synthetic",
        action="store_true",
        help="Sinh 24 diem du lieu tong hop (S1-S8, C=1e14..1e16) tu Eq. 10 va kiem tra khoi phuc tham so.",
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
        "--results-dir",
        type=Path,
        default=None,
        help="Thu muc chua log ket qua (mac dinh: <project_root>/results).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Duong dan file JSON dau ra (mac dinh: results/approach3_fit_params.json).",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.002,
        help="Do lech chuan nhieu Gaussian cho che do --test-synthetic (mac dinh: 0.002).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed cho che do --test-synthetic (mac dinh: 42).",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    results_dir = args.results_dir if args.results_dir is not None else project_root / "results"

    if args.test_synthetic:
        out_path = args.output if args.output is not None else results_dir / "L0_fit_synthetic_check.json"
        run_synthetic_check(
            output_path=out_path,
            noise_std=args.noise_std,
            seed=args.seed,
        )
    else:
        out_path = args.output if args.output is not None else results_dir / "approach3_fit_params.json"
        run_real_fit(
            results_dir=results_dir,
            output_path=out_path,
            loss_type=args.loss_type,
            param_type=args.param_type,
        )


if __name__ == "__main__":
    main()

