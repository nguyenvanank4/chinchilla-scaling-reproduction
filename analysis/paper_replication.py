"""L0 Paper Replication: Hoffmann et al. (2022) - Chinchilla Scaling Laws.

Replicates closed-form scaling relationships (Eq. 4), parametric loss model
(Eq. 10), optimal model/token allocations analogous to Table 3 (and Table A3),
Gopher vs. Chinchilla comparisons, and 10x compute scaling multipliers vs.
Kaplan et al. (2020).

This module uses only the Python standard library and exposes reusable
constants and helper functions for downstream scripts (`analysis/synthetic.py`,
`analysis/fit_parametric.py`, `analysis/predict.py`, `notebooks/demo.ipynb`).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants from Hoffmann et al. (2022), arXiv:2203.15556
# ---------------------------------------------------------------------------

EQ10_PARAMS: dict[str, float] = {
    "E": 1.69,
    "A": 406.4,
    "B": 410.7,
    "alpha": 0.34,
    "beta": 0.28,
}

CHINCHILLA_APPROX_EXPONENTS: dict[str, float] = {
    "a": 0.50,
    "b": 0.50,
}

KAPLAN_EXPONENTS: dict[str, float] = {
    "a": 0.73,
    "b": 0.27,
}

TABLE3_TARGET_MODELS: list[tuple[str, float]] = [
    ("400M", 400e6),
    ("1B", 1e9),
    ("10B", 10e9),
    ("67B", 67e9),
    ("175B", 175e9),
    ("280B", 280e9),
    ("1T", 1e12),
]

# Published reference values from docs/2203.15556.pdf:
# - Table 3 (p. 8): Approach 1 (Minimum over training curves, a=0.50, b=0.50)
# - Table A3 (p. 26): Approach 3 (Parametric modelling of loss, a=0.46, b=0.54)
#   Note: Table A3 prints 1.26e+24 for 175B FLOPs (known typo in paper; 6*175B*12T = 1.26e+25).
PAPER_TABLE3_REFERENCE: dict[str, dict[str, float]] = {
    "400M": {"C_flops": 1.92e19, "D_tokens": 8.0e9},
    "1B": {"C_flops": 1.21e20, "D_tokens": 20.2e9},
    "10B": {"C_flops": 1.23e22, "D_tokens": 205.1e9},
    "67B": {"C_flops": 5.76e23, "D_tokens": 1.5e12},
    "175B": {"C_flops": 3.85e24, "D_tokens": 3.7e12},
    "280B": {"C_flops": 9.90e24, "D_tokens": 5.9e12},
    "1T": {"C_flops": 1.27e26, "D_tokens": 21.2e12},
}

PAPER_TABLE_A3_APPROACH3_REFERENCE: dict[str, dict[str, Any]] = {
    "400M": {"C_flops": 2.21e19, "D_tokens": 9.2e9},
    "1B": {"C_flops": 1.62e20, "D_tokens": 27.1e9},
    "10B": {"C_flops": 2.46e22, "D_tokens": 410.1e9},
    "67B": {"C_flops": 1.71e24, "D_tokens": 4.1e12},
    "175B": {
        "C_flops": 1.26e24,
        "D_tokens": 12.0e12,
        "note": "Paper Table A3 prints 1.26e+24 (typo; 6*N*D = 1.26e+25)",
    },
    "280B": {"C_flops": 3.52e25, "D_tokens": 20.1e12},
    "1T": {"C_flops": 5.65e26, "D_tokens": 94.1e12},
}

GOPHER_CONFIG: dict[str, float] = {
    "N": 280e9,
    "D": 300e9,
    "paper_exact_C_flops": 5.76e23,
}

CHINCHILLA_CONFIG: dict[str, float] = {
    "N": 70e9,
    "D": 1.4e12,
    "paper_exact_C_flops": 5.76e23,
}


# ---------------------------------------------------------------------------
# Core mathematical helpers (reusable by other analysis scripts)
# ---------------------------------------------------------------------------


def compute_flops_6nd(N: float, D: float) -> float:
    """Approximate training compute budget C = 6 * N * D (FLOPs)."""
    if N <= 0 or D <= 0:
        raise ValueError("N and D must be strictly positive.")
    return 6.0 * N * D


def predict_loss(
    N: float,
    D: float,
    E: float = EQ10_PARAMS["E"],
    A: float = EQ10_PARAMS["A"],
    B: float = EQ10_PARAMS["B"],
    alpha: float = EQ10_PARAMS["alpha"],
    beta: float = EQ10_PARAMS["beta"],
) -> float:
    """Compute parametric loss L(N, D) = E + A / N^alpha + B / D^beta (Eq. 2 / Eq. 10)."""
    if N <= 0 or D <= 0:
        raise ValueError("N and D must be strictly positive.")
    return E + A / (N**alpha) + B / (D**beta)


def compute_closed_form_params(
    A: float = EQ10_PARAMS["A"],
    B: float = EQ10_PARAMS["B"],
    alpha: float = EQ10_PARAMS["alpha"],
    beta: float = EQ10_PARAMS["beta"],
) -> dict[str, float]:
    """Compute closed-form efficient frontier parameters a, b, G from Eq. 4."""
    if A <= 0 or B <= 0 or alpha <= 0 or beta <= 0:
        raise ValueError("A, B, alpha, and beta must be strictly positive.")
    denom = alpha + beta
    a = beta / denom
    b = alpha / denom
    G = ((alpha * A) / (beta * B)) ** (1.0 / denom)
    return {
        "a": a,
        "b": b,
        "G": G,
        "G_inv": 1.0 / G,
        "a_plus_b": a + b,
    }


def optimal_from_c(
    C: float,
    params: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute optimal (N_opt, D_opt, L_opt) for a given compute budget C = 6ND."""
    if C <= 0:
        raise ValueError("Compute budget C must be strictly positive.")
    p = params if params is not None else EQ10_PARAMS
    cf = compute_closed_form_params(p["A"], p["B"], p["alpha"], p["beta"])
    c_over_6 = C / 6.0
    n_opt = cf["G"] * (c_over_6 ** cf["a"])
    d_opt = cf["G_inv"] * (c_over_6 ** cf["b"])
    loss = predict_loss(
        n_opt,
        d_opt,
        E=p["E"],
        A=p["A"],
        B=p["B"],
        alpha=p["alpha"],
        beta=p["beta"],
    )
    return {
        "C_flops": C,
        "N_opt": n_opt,
        "D_opt": d_opt,
        "tokens_per_param": d_opt / n_opt,
        "predicted_loss": loss,
    }


def optimal_from_n(
    N_opt: float,
    params: dict[str, float] | None = None,
) -> dict[str, float]:
    """Invert Eq. 4 to obtain (C, D_opt, D_opt/N_opt, L) from a target N_opt."""
    if N_opt <= 0:
        raise ValueError("N_opt must be strictly positive.")
    p = params if params is not None else EQ10_PARAMS
    cf = compute_closed_form_params(p["A"], p["B"], p["alpha"], p["beta"])
    # N_opt = G * (C / 6)^a  =>  C = 6 * (N_opt / G)^(1 / a)
    C = 6.0 * ((N_opt / cf["G"]) ** (1.0 / cf["a"]))
    D_opt = C / (6.0 * N_opt)
    loss = predict_loss(
        N_opt,
        D_opt,
        E=p["E"],
        A=p["A"],
        B=p["B"],
        alpha=p["alpha"],
        beta=p["beta"],
    )
    return {
        "N_opt": N_opt,
        "C_flops": C,
        "D_opt": D_opt,
        "tokens_per_param": D_opt / N_opt,
        "predicted_loss": loss,
    }


def scaling_multipliers(
    a: float,
    b: float,
    compute_factor: float = 10.0,
) -> dict[str, float]:
    """Compute multiplicative factors for N_opt, D_opt, and D_opt/N_opt under k*C."""
    if compute_factor <= 0:
        raise ValueError("compute_factor must be strictly positive.")
    n_mult = compute_factor**a
    d_mult = compute_factor**b
    return {
        "a": a,
        "b": b,
        "compute_factor": compute_factor,
        "N_opt_multiplier": n_mult,
        "D_opt_multiplier": d_mult,
        "tokens_per_param_multiplier": d_mult / n_mult,
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def format_count(value: float) -> str:
    """Format large parameter/token counts cleanly (M, B, T)."""
    if value >= 1e12:
        return f"{value / 1e12:.2f}T"
    if value >= 1e9:
        return f"{value / 1e9:.2f}B"
    if value >= 1e6:
        return f"{value / 1e6:.2f}M"
    return f"{value:.2f}"


def format_flops(value: float) -> str:
    """Format FLOPs in compact scientific notation."""
    return f"{value:.2e}"


# ---------------------------------------------------------------------------
# Replication builders
# ---------------------------------------------------------------------------


def build_table3_replication(
    params: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Replicate optimal allocations for Table 3 model sizes with paper references."""
    p = params if params is not None else EQ10_PARAMS
    rows: list[dict[str, Any]] = []

    for label, n_opt in TABLE3_TARGET_MODELS:
        eq10 = optimal_from_n(n_opt, params=p)
        t3_ref = PAPER_TABLE3_REFERENCE[label]
        a3_ref = PAPER_TABLE_A3_APPROACH3_REFERENCE[label]

        t3_ratio = t3_ref["D_tokens"] / n_opt
        a3_ratio = a3_ref["D_tokens"] / n_opt

        row: dict[str, Any] = {
            "model_label": label,
            "N_opt": n_opt,
            "eq10_closed_form": {
                "C_flops": eq10["C_flops"],
                "D_opt": eq10["D_opt"],
                "tokens_per_param": eq10["tokens_per_param"],
                "predicted_loss": eq10["predicted_loss"],
            },
            "paper_table3_approach1": {
                "C_flops": t3_ref["C_flops"],
                "D_tokens": t3_ref["D_tokens"],
                "tokens_per_param": t3_ratio,
                "C_ratio_eq10_over_table3": eq10["C_flops"] / t3_ref["C_flops"],
                "D_ratio_eq10_over_table3": eq10["D_opt"] / t3_ref["D_tokens"],
            },
            "paper_tableA3_approach3": {
                "C_flops": a3_ref["C_flops"],
                "D_tokens": a3_ref["D_tokens"],
                "tokens_per_param": a3_ratio,
                "D_ratio_eq10_over_tableA3": eq10["D_opt"] / a3_ref["D_tokens"],
            },
        }
        if "note" in a3_ref:
            row["paper_tableA3_approach3"]["note"] = a3_ref["note"]
        rows.append(row)

    return rows


def build_comparisons(
    params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build Gopher vs. Chinchilla and 10x compute scaling comparisons."""
    p = params if params is not None else EQ10_PARAMS
    cf = compute_closed_form_params(p["A"], p["B"], p["alpha"], p["beta"])

    # Direct Gopher vs Chinchilla evaluation under Eq. 10
    gopher_n = GOPHER_CONFIG["N"]
    gopher_d = GOPHER_CONFIG["D"]
    gopher_c_6nd = compute_flops_6nd(gopher_n, gopher_d)
    gopher_loss = predict_loss(gopher_n, gopher_d, **p)

    chinchilla_n = CHINCHILLA_CONFIG["N"]
    chinchilla_d = CHINCHILLA_CONFIG["D"]
    chinchilla_c_6nd = compute_flops_6nd(chinchilla_n, chinchilla_d)
    chinchilla_loss = predict_loss(chinchilla_n, chinchilla_d, **p)

    # Theoretical Eq. 10 optimal configs at matching C = 6ND budgets
    opt_at_gopher_c = optimal_from_c(gopher_c_6nd, params=p)
    opt_at_chinchilla_c = optimal_from_c(chinchilla_c_6nd, params=p)
    opt_at_paper_gopher_c = optimal_from_c(
        GOPHER_CONFIG["paper_exact_C_flops"], params=p
    )

    gopher_vs_chinchilla: dict[str, Any] = {
        "gopher": {
            "N": gopher_n,
            "D": gopher_d,
            "C_flops_6nd": gopher_c_6nd,
            "tokens_per_param": gopher_d / gopher_n,
            "predicted_loss": gopher_loss,
        },
        "chinchilla": {
            "N": chinchilla_n,
            "D": chinchilla_d,
            "C_flops_6nd": chinchilla_c_6nd,
            "tokens_per_param": chinchilla_d / chinchilla_n,
            "predicted_loss": chinchilla_loss,
        },
        "direct_difference": {
            "delta_loss_chinchilla_minus_gopher": chinchilla_loss - gopher_loss,
            "loss_reduction_gopher_to_chinchilla": gopher_loss - chinchilla_loss,
            "N_ratio_gopher_over_chinchilla": gopher_n / chinchilla_n,
            "D_ratio_chinchilla_over_gopher": chinchilla_d / gopher_d,
            "tokens_per_param_ratio_chinchilla_over_gopher": (
                (chinchilla_d / chinchilla_n) / (gopher_d / gopher_n)
            ),
            "C_6nd_ratio_chinchilla_over_gopher": chinchilla_c_6nd / gopher_c_6nd,
        },
        "eq10_optimal_at_same_compute": {
            "at_gopher_6nd_budget": opt_at_gopher_c,
            "at_chinchilla_6nd_budget": opt_at_chinchilla_c,
            "at_paper_gopher_exact_budget_5_76e23": opt_at_paper_gopher_c,
        },
    }

    # 10x compute scaling multipliers
    scaling_10x: dict[str, Any] = {
        "compute_factor": 10.0,
        "chinchilla_eq10": scaling_multipliers(cf["a"], cf["b"], 10.0),
        "chinchilla_approx_half": scaling_multipliers(
            CHINCHILLA_APPROX_EXPONENTS["a"],
            CHINCHILLA_APPROX_EXPONENTS["b"],
            10.0,
        ),
        "kaplan_2020": scaling_multipliers(
            KAPLAN_EXPONENTS["a"],
            KAPLAN_EXPONENTS["b"],
            10.0,
        ),
    }

    return {
        "gopher_vs_chinchilla": gopher_vs_chinchilla,
        "scaling_10x_compute": scaling_10x,
    }


def run_replication(output_path: Path | None = None) -> dict[str, Any]:
    """Execute full L0 replication, print formatted tables, and save JSON."""
    closed_form = compute_closed_form_params(
        A=EQ10_PARAMS["A"],
        B=EQ10_PARAMS["B"],
        alpha=EQ10_PARAMS["alpha"],
        beta=EQ10_PARAMS["beta"],
    )
    table3_rows = build_table3_replication(EQ10_PARAMS)
    comparisons = build_comparisons(EQ10_PARAMS)

    results: dict[str, Any] = {
        "metadata": {
            "task": "L0 Paper Replication - Hoffmann et al. (2022) Chinchilla",
            "paper_reference": "Hoffmann et al. (2022), arXiv:2203.15556",
            "compute_approximation": "C = 6 * N * D",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "eq10_params": dict(EQ10_PARAMS),
        "closed_form_eq4": closed_form,
        "table3_replication": table3_rows,
        "comparisons": comparisons,
    }

    if output_path is None:
        project_root = Path(__file__).resolve().parent.parent
        output_path = project_root / "results" / "L0_paper_replication.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print_report(results, output_path)
    return results


# ---------------------------------------------------------------------------
# Terminal reporting
# ---------------------------------------------------------------------------


def print_report(results: dict[str, Any], output_path: Path) -> None:
    """Print well-formatted replication tables to the terminal."""
    eq10 = results["eq10_params"]
    cf = results["closed_form_eq4"]
    rows = results["table3_replication"]
    gvc = results["comparisons"]["gopher_vs_chinchilla"]
    s10 = results["comparisons"]["scaling_10x_compute"]

    sep = "=" * 108
    sub = "-" * 108

    print(sep)
    print("L0 PAPER REPLICATION: HOFFMANN ET AL. (2022) - CHINCHILLA SCALING LAWS")
    print(sep)

    # Section 1 & 2: Eq. 10 & Eq. 4
    print("\n[1] Bo tham so Eq. 10 & Cong thuc dong Eq. 4 (C = 6ND)")
    print(sub)
    print(
        f"  Eq. 10: E = {eq10['E']:.2f}, A = {eq10['A']:.1f}, B = {eq10['B']:.1f}, "
        f"alpha = {eq10['alpha']:.2f}, beta = {eq10['beta']:.2f}"
    )
    print(
        f"  Eq. 4 : a = beta/(alpha+beta)  = {cf['a']:.6f}  (N_opt proportional to C^a)"
    )
    print(
        f"          b = alpha/(alpha+beta) = {cf['b']:.6f}  (D_opt proportional to C^b)"
    )
    print(f"          a + b                  = {cf['a_plus_b']:.6f}")
    print(f"          G = ((alpha*A)/(beta*B))^(1/(alpha+beta)) = {cf['G']:.6f}")
    print(f"          G^(-1)                             = {cf['G_inv']:.6f}")

    # Section 3: Table 3 replication + Paper comparison
    print("\n[2] Tai lap Table 3 tu Eq. 10 + Doi chieu bai bao goc (Table 3 - App.1 & Table A3 - App.3)")
    print(sub)
    header = (
        f"{'N_opt':>6} | "
        f"{'C_eq10 (FLOPs)':>14} | {'D_opt (Eq10)':>12} | {'D/N (Eq10)':>10} | {'L(N,D)':>8} | "
        f"{'T3 FLOPs':>10} | {'T3 Tokens':>10} | {'A3 Tokens':>10}"
    )
    print(header)
    print(sub)
    for r in rows:
        e = r["eq10_closed_form"]
        t3 = r["paper_table3_approach1"]
        a3 = r["paper_tableA3_approach3"]
        print(
            f"{r['model_label']:>6} | "
            f"{format_flops(e['C_flops']):>14} | "
            f"{format_count(e['D_opt']):>12} | "
            f"{e['tokens_per_param']:>10.2f} | "
            f"{e['predicted_loss']:>8.4f} | "
            f"{format_flops(t3['C_flops']):>10} | "
            f"{format_count(t3['D_tokens']):>10} | "
            f"{format_count(a3['D_tokens']):>10}"
        )
    print(sub)
    print(
        "  Ghi chu: Eq. 10 (a=0.4516, b=0.5484) la ket qua khop Approach 3 da lam tron he so,\n"
        "           nen D/N tang nhe theo quy mo N (khac voi Table 3 - Approach 1 co a=0.50, b=0.50, D/N ~ 20)."
    )

    # Section 4a: Gopher vs Chinchilla
    print("\n[3] So sanh Gopher vs. Chinchilla & Cau hinh toi uu Eq. 10 cung ngan sach C = 6ND")
    print(sub)
    g = gvc["gopher"]
    c = gvc["chinchilla"]
    diff = gvc["direct_difference"]
    opt_g = gvc["eq10_optimal_at_same_compute"]["at_gopher_6nd_budget"]
    opt_c = gvc["eq10_optimal_at_same_compute"]["at_chinchilla_6nd_budget"]
    opt_p = gvc["eq10_optimal_at_same_compute"]["at_paper_gopher_exact_budget_5_76e23"]

    print(
        f"{'Cau hinh':<32} | {'N':>9} | {'D':>9} | {'C (FLOPs)':>11} | {'D/N':>8} | {'Loss L(N,D)':>11}"
    )
    print(sub)
    summary_rows = [
        ("Gopher (280B, 300B)", g["N"], g["D"], g["C_flops_6nd"], g["tokens_per_param"], g["predicted_loss"]),
        ("Chinchilla (70B, 1.4T)", c["N"], c["D"], c["C_flops_6nd"], c["tokens_per_param"], c["predicted_loss"]),
        ("Eq.10 Opt @ C_Gopher (5.04e23)", opt_g["N_opt"], opt_g["D_opt"], opt_g["C_flops"], opt_g["tokens_per_param"], opt_g["predicted_loss"]),
        ("Eq.10 Opt @ C_Paper  (5.76e23)", opt_p["N_opt"], opt_p["D_opt"], opt_p["C_flops"], opt_p["tokens_per_param"], opt_p["predicted_loss"]),
        ("Eq.10 Opt @ C_Chinch (5.88e23)", opt_c["N_opt"], opt_c["D_opt"], opt_c["C_flops"], opt_c["tokens_per_param"], opt_c["predicted_loss"]),
    ]
    for name, n_val, d_val, c_val, ratio, loss_val in summary_rows:
        print(
            f"{name:<32} | {format_count(n_val):>9} | {format_count(d_val):>9} | "
            f"{format_flops(c_val):>11} | {ratio:>8.2f} | {loss_val:>11.4f}"
        )
    print(sub)
    print(
        f"  Chenh lech truc tiep: L(Chinchilla) - L(Gopher) = {diff['delta_loss_chinchilla_minus_gopher']:+.4f} "
        f"(Chinchilla giam loss {diff['loss_reduction_gopher_to_chinchilla']:.4f})"
    )
    print(
        f"  Ti le D/N: Chinchilla ({c['tokens_per_param']:.2f}) cao gap "
        f"{diff['tokens_per_param_ratio_chinchilla_over_gopher']:.2f}x so voi Gopher ({g['tokens_per_param']:.2f})"
    )

    # Section 4b: 10x compute scaling multipliers
    print("\n[4] He so nhan cua N_opt va D_opt khi tang ngan sach tinh toan C len 10x")
    print(sub)
    print(
        f"{'Mo hinh / Quy tac':<30} | {'a':>8} | {'b':>8} | {'N_opt (x)':>10} | {'D_opt (x)':>10} | {'D/N (x)':>10}"
    )
    print(sub)
    for label, key in [
        ("Chinchilla Eq. 10 (Approach 3)", "chinchilla_eq10"),
        ("Chinchilla xap xi (a=b=0.50)", "chinchilla_approx_half"),
        ("Kaplan et al. (2020)", "kaplan_2020"),
    ]:
        m = s10[key]
        print(
            f"{label:<30} | {m['a']:>8.4f} | {m['b']:>8.4f} | "
            f"{m['N_opt_multiplier']:>9.2f}x | {m['D_opt_multiplier']:>9.2f}x | "
            f"{m['tokens_per_param_multiplier']:>9.2f}x"
        )
    print(sub)
    print(f"\nDa xuat ket qua JSON tai: {output_path}")
    print(sep)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_replication()
