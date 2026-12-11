"""Shared loading and validation helpers for the IsoFLOP analysis pipeline."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEAM_A_SRC = ROOT / "team_a" / "src"
if str(TEAM_A_SRC) not in sys.path:
    sys.path.insert(0, str(TEAM_A_SRC))

from config import PLAN  # noqa: E402
from schedule import smooth  # noqa: E402


EXPECTED_RUNS = {
    f"C{budget:.0e}_{model}".replace("+", "")
    for budget, models in PLAN.items()
    for model in models
}
NON_RUN_PREFIXES = ("L0_", "approach3_", "comparison_")


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _as_run_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("runs"), list):
        return payload["runs"]
    if isinstance(payload, dict) and "run_id" in payload:
        return [payload]
    raise ValueError("JSON must contain a run, a list of runs, or an object with a 'runs' list")


def _losses(run: dict[str, Any]) -> tuple[float | None, float | None]:
    result = run.get("results") or {}
    train_loss = result.get("final_train_loss_smoothed")
    curve = result.get("train_curve") or {}
    values = curve.get("loss")
    if train_loss is None and isinstance(values, list) and values:
        train_loss = float(smooth(values, 10)[-1])
    eval_loss = result.get("final_eval_loss")
    return (
        float(train_loss) if train_loss is not None else None,
        float(eval_loss) if eval_loss is not None else None,
    )


def normalize_run(run: dict[str, Any], source: str) -> dict[str, Any]:
    model = run.get("model") or {}
    compute = run.get("compute") or {}
    train_loss, eval_loss = _losses(run)
    n_total = model.get("N_total")
    n_nonembed = model.get("N_nonembed")
    n = n_total
    if n is None and n_nonembed is None:
        n = run.get("N")
    return {
        "run_id": run.get("run_id", Path(source).stem),
        "source": source,
        "status": run.get("status", "unknown"),
        "synthetic": bool(run.get("synthetic", False)),
        "model": model.get("name", run.get("model_name", "")),
        "N_total": float(n_total) if n_total is not None else (float(n) if n is not None else None),
        "N_nonembed": float(n_nonembed) if n_nonembed is not None else None,
        "N": float(n) if n is not None else None,
        "C_target": float(compute.get("C_target", run.get("C_target", 0))),
        "C_flops_6ND": float(compute.get("C_flops_6ND", 0)),
        "C_flops_appendix_f": float(compute.get("C_flops_appendix_f", 0)),
        "appendix_f_over_6ND": float(compute.get("appendix_f_over_6ND", 0)),
        "D_tokens": float(compute.get("D_tokens", run.get("D_tokens", 0))),
        "train_loss": train_loss,
        "eval_loss": eval_loss,
    }


def load_runs(paths: list[Path], include_synthetic: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for path in sorted(paths):
        payload = _read_json(path)
        for run in _as_run_list(payload):
            row = normalize_run(run, str(path))
            if row["synthetic"] and not include_synthetic:
                continue
            previous = seen.get(row["run_id"])
            if previous:
                raise ValueError(
                    f"duplicate run_id {row['run_id']!r} in {previous!r} and {str(path)!r}"
                )
            seen[row["run_id"]] = str(path)
            actual_c = 6 * row["N_total"] * row["D_tokens"] if row["N_total"] and row["D_tokens"] else 0
            errors = []
            if row["status"] != "completed":
                errors.append(f"status is {row['status']}")
            if not row["N_total"] or row["N_total"] <= 0:
                errors.append("missing or non-positive N_total")
            if not row["D_tokens"] or row["D_tokens"] <= 0:
                errors.append("missing or non-positive D_tokens")
            if not row["C_target"] or row["C_target"] <= 0:
                errors.append("missing or non-positive C_target")
            if actual_c and row["C_flops_6ND"] and abs(actual_c - row["C_flops_6ND"]) / actual_c > 1e-3:
                errors.append("C_flops_6ND does not match 6*N_total*D_tokens")
            if actual_c and row["C_target"] and abs(actual_c - row["C_target"]) / row["C_target"] > 0.05:
                errors.append("actual compute differs from C_target by more than 5%")
            if row["C_flops_appendix_f"] != 0 or row["appendix_f_over_6ND"] != 0:
                if row["C_flops_appendix_f"] <= 0:
                    errors.append("missing or non-positive C_flops_appendix_f")
                elif row["appendix_f_over_6ND"] < 0:
                    errors.append("non-positive appendix_f_over_6ND")
                elif actual_c and row["appendix_f_over_6ND"] > 0:
                    observed_ratio = row["C_flops_appendix_f"] / actual_c
                    if abs(observed_ratio - row["appendix_f_over_6ND"]) / row["appendix_f_over_6ND"] > 1e-3:
                        errors.append("appendix_f_over_6ND does not match C_flops_appendix_f / (6*N_total*D_tokens)")
            if row["train_loss"] is None and row["eval_loss"] is None:
                errors.append("missing train and evaluation losses")
            row["validation_errors"] = errors
            row["valid"] = not errors
            rows.append(row)
    return rows


def result_paths(input_path: Path, pattern: str = "*.json") -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"input path does not exist: {input_path}")
    return sorted(
        path
        for path in input_path.glob(pattern)
        if path.is_file()
        and path.name.startswith("C")
        and "_seed" not in path.stem
        and not path.name.startswith(NON_RUN_PREFIXES)
    )


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
