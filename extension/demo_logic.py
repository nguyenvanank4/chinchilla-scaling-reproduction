"""Pure helpers for the main Chinchilla demonstration."""
from __future__ import annotations

import math
from typing import Any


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
