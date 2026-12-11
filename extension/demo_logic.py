"""Pure helpers for the main Chinchilla demonstration."""
from __future__ import annotations

import math


def fmt_vi(value: float | int, nd: int = 4) -> str:
    if nd < 0:
        raise ValueError("nd must not be negative.")
    numeric = float(value)
    if not math.isfinite(numeric):
        return "—"
    formatted = f"{numeric:,.{nd}f}"
    return formatted.replace(",", "\0").replace(".", ",").replace("\0", ".")
