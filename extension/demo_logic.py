"""Pure helpers for the main Chinchilla demonstration."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def fmt_vi(value: float | int, nd: int = 4) -> str:
    if nd < 0:
        raise ValueError("nd must not be negative.")
    numeric = float(value)
    if not math.isfinite(numeric):
        return "—"
    formatted = f"{numeric:,.{nd}f}"
    return formatted.replace(",", "\0").replace(".", ",").replace("\0", ".")


def build_conclusion(
    paper: dict[str, Any] | None,
    others: dict[str, dict[str, Any] | None],
    d2_comparisons: dict[str, dict[str, Any] | None],
    lower_loss_runs: list[dict[str, Any]],
) -> dict[str, str]:
    if paper is None:
        message = "Chưa có run vai gần N_opt để kết luận theo loss."
        branch = "D"
    else:
        unsupported = []
        available = []
        for role in ("small", "large"):
            record = others.get(role)
            if record is None:
                continue
            available.append(role)
            if float(record["eval_loss"]) <= float(paper["eval_loss"]):
                unsupported.append(role)

        if unsupported:
            details = []
            for role in unsupported:
                record = others[role]
                difference = float(paper["eval_loss"]) - float(record["eval_loss"])
                details.append(
                    f"{record['model']} có loss thấp hơn {fmt_vi(difference, nd=4)}"
                )
            loss_message = (
                "Loss validation không ủng hộ vai gần N_opt so với "
                + " và ".join(details)
                + "."
            )
        elif len(available) == 2:
            loss_message = (
                "Loss validation ủng hộ vai gần N_opt so với cả mô hình nhỏ hơn "
                "và lớn hơn."
            )
        else:
            loss_message = "Chưa đủ vai có log để đối chiếu loss."

        complete_d2 = all(
            d2_comparisons.get(role) is not None
            for role in ("small", "large")
        )
        if not complete_d2:
            branch = "D"
            message = f"{loss_message} Chưa tính D2."
        elif unsupported:
            branch = "C"
            message = loss_message
        else:
            uncertain_roles = [
                role for role in ("small", "large")
                if float(d2_comparisons[role]["wilson_95"][0]) <= 0.5
            ]
            if uncertain_roles:
                branch = "B"
                role_names = [
                    str(others[role]["model"])
                    for role in uncertain_roles
                    if others.get(role) is not None
                ]
                message = (
                    f"{loss_message} Tuy nhiên, tỷ lệ thắng trên 200 truyện "
                    f"chưa đủ chắc cho so sánh với {', '.join(role_names)}."
                )
            else:
                branch = "A"
                message = (
                    "Loss validation và tỷ lệ thắng theo từng truyện đều ủng hộ "
                    "vai gần N_opt: tốt hơn cả mô hình nhỏ hơn và to hơn."
                )

    if paper is not None and lower_loss_runs:
        details = []
        for record in sorted(lower_loss_runs, key=lambda row: row["eval_loss"]):
            difference = float(paper["eval_loss"]) - float(record["eval_loss"])
            details.append(
                f"{record['run_id']} (N={fmt_vi(record['N'], nd=0)}; "
                f"thấp hơn {fmt_vi(difference, nd=4)})"
            )
        ending = "Run có loss thấp hơn vai gần N_opt: " + "; ".join(details) + "."
    else:
        ending = "Ở ngân sách này không có run nào thấp hơn vai gần N_opt."

    return {"branch": branch, "text": f"{message} {ending}"}


def paired_bootstrap_ci(
    diffs: list[float],
    n: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    values = np.asarray(diffs, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("diffs must be a non-empty vector of finite values.")
    if n <= 0:
        raise ValueError("n must be greater than zero.")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(n, values.size))
    sample_means = values[indices].mean(axis=1)
    low, high = np.quantile(sample_means, [0.025, 0.975])

    positive = int(np.count_nonzero(values > 0))
    negative = int(np.count_nonzero(values < 0))
    ties = int(values.size - positive - negative)
    non_ties = positive + negative
    tail = min(positive, negative)
    sign_p = (
        min(
            1.0,
            2.0 * sum(math.comb(non_ties, k) for k in range(tail + 1))
            / (2**non_ties),
        )
        if non_ties
        else 1.0
    )
    return {
        "mean": float(values.mean()),
        "ci_95": [float(low), float(high)],
        "positive": positive,
        "negative": negative,
        "ties": ties,
        "sign_test_p": float(sign_p),
        "bootstrap_samples": n,
        "seed": seed,
    }


def blind_role_labels(prompt: str, roles: list[str]) -> dict[str, str]:
    if len(roles) != 3 or len(set(roles)) != 3:
        raise ValueError("Exactly three distinct roles are required.")
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    shuffled = [roles[index] for index in rng.permutation(len(roles))]
    return dict(zip(("A", "B", "C"), shuffled))


def save_generation_snapshot(path: str | Path, snapshot: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_generation_snapshot(path: str | Path) -> dict[str, Any] | None:
    source = Path(path)
    if not source.is_file():
        return None
    with source.open(encoding="utf-8") as handle:
        snapshot = json.load(handle)
    if (
        not isinstance(snapshot, dict)
        or not isinstance(snapshot.get("prompt"), str)
        or not isinstance(snapshot.get("stories"), dict)
    ):
        raise ValueError(f"Invalid generation snapshot: {source}")
    return snapshot


def collect_fit_estimates(
    budget: float,
    isoflop_profiles: dict[str, list[dict[str, Any]]],
    approach3_fits: dict[str, dict[str, Any]],
    comparison_data: dict[str, Any],
) -> list[dict[str, Any]]:
    if budget <= 0:
        raise ValueError("budget must be greater than zero.")
    rows: list[dict[str, Any]] = []

    def profile_row(key: str, label: str, nonembed: bool = False) -> None:
        profile = next(
            (
                item for item in isoflop_profiles.get(key, [])
                if item.get("status") == "ok"
                and abs(float(item.get("C", 0)) - budget) / budget <= 1e-8
            ),
            None,
        )
        if profile is None:
            return
        rows.append({
            "method": label,
            "N_opt": float(
                profile.get("N_total_at_opt", profile["N_opt"])
                if nonembed else profile["N_opt"]
            ),
            "D_opt": float(profile["D_opt"]),
            "a": None,
            "b": None,
        })

    profile_row("total_eval", "IsoFLOP eval — total")
    profile_row("total_train", "IsoFLOP train — total")
    profile_row("nonembed_eval", "IsoFLOP eval — nonembed", nonembed=True)
    profile_row("nonembed_train", "IsoFLOP train — nonembed", nonembed=True)

    source2 = comparison_data.get("source_2_isoflop", {})
    for row in rows:
        if row["method"] == "IsoFLOP eval — total":
            fit = source2.get("eval_loss", {})
            row.update(a=fit.get("a"), b=fit.get("b"))
        elif row["method"] == "IsoFLOP train — total":
            fit = source2.get("train_loss", {})
            row.update(a=fit.get("a"), b=fit.get("b"))

    calculator = comparison_data.get("calculator_examples", [])
    direct_eval = next(
        (
            item for item in calculator
            if abs(float(item.get("C_flops", 0)) - budget) / budget <= 1e-8
        ),
        None,
    )
    eval_fit = approach3_fits.get("total_eval", {})
    if direct_eval is not None:
        rows.append({
            "method": "Approach 3 eval — total",
            "N_opt": float(direct_eval["N_opt"]),
            "D_opt": float(direct_eval["D_opt"]),
            "a": eval_fit.get("a", direct_eval.get("a")),
            "b": eval_fit.get("b", direct_eval.get("b")),
        })

    train_fit = approach3_fits.get("total_train", {})
    alternate = comparison_data.get("source_3_parametric", {}).get(
        "alternate_loss_type", {}
    )
    if alternate.get("N_opt_at_1e16") and train_fit.get("a") is not None:
        scale = budget / 1e16
        rows.append({
            "method": "Approach 3 train — total",
            "N_opt": float(alternate["N_opt_at_1e16"]) * scale ** float(train_fit["a"]),
            "D_opt": (
                float(alternate["D_opt_at_1e16"]) * scale ** float(train_fit["b"])
                if alternate.get("D_opt_at_1e16") is not None else None
            ),
            "a": float(train_fit["a"]),
            "b": float(train_fit["b"]),
        })

    for key, label in (
        ("nonembed_eval", "Approach 3 eval — nonembed"),
        ("nonembed_train", "Approach 3 train — nonembed"),
    ):
        fit = approach3_fits.get(key)
        if fit is not None:
            rows.append({
                "method": label,
                "N_opt": None,
                "D_opt": None,
                "a": fit.get("a"),
                "b": fit.get("b"),
            })

    paper = comparison_data.get("source_1_paper", {}).get("at_1e16_eq10", {})
    if paper.get("N_opt") and paper.get("a") is not None:
        scale = budget / 1e16
        rows.append({
            "method": "Bài báo — Eq. 10",
            "N_opt": float(paper["N_opt"]) * scale ** float(paper["a"]),
            "D_opt": float(paper["D_opt"]) * scale ** float(paper["b"]),
            "a": float(paper["a"]),
            "b": float(paper["b"]),
        })
    return rows
