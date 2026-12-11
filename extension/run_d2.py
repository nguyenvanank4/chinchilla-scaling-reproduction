"""Compute and validate paired D2 metrics for the selected 1e15 roles."""
from __future__ import annotations

import json
import sys
from statistics import mean
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from extension import dashboard_logic as logic

BUDGET = 1e15
N_EXAMPLES = 200


def main() -> int:
    roles = logic.pick_roles(BUDGET, seed=0)
    required = ("paper", "small", "large")
    missing = [role for role in required if roles.get(role) is None]
    if missing:
        raise RuntimeError(f"Missing selected roles: {', '.join(missing)}")

    records = {role: roles[role] for role in required}
    cache_payload = logic._read_json(logic.EVAL_CACHE_PATH)
    if len(cache_payload.get("examples", [])) != N_EXAMPLES:
        raise ValueError(f"D2 requires {N_EXAMPLES} holdout stories.")

    record_list = list(records.values())
    first = logic.cached_eval_metrics(record_list, cache_payload, device="cpu")
    if any(len(first[record["run_id"]]) != N_EXAMPLES for record in record_list):
        raise ValueError("A selected role does not have 200 per-story D2 losses.")

    with patch.object(logic, "load_model", side_effect=AssertionError("cache miss on second call")):
        second = logic.cached_eval_metrics(record_list, cache_payload, device="cpu")
    if first != second:
        raise AssertionError("Second cached D2 evaluation did not match the first.")

    loaded = logic.load_cached_eval_metrics(record_list, cache_payload)
    if first != loaded:
        raise AssertionError("Persisted D2 metrics differ from computed metrics.")

    means = {
        role: mean(first[records[role]["run_id"]])
        for role in required
    }
    comparisons = {
        "paper_vs_small": logic.summarize_eval_comparison(
            first[records["paper"]["run_id"]],
            first[records["small"]["run_id"]],
        ),
        "paper_vs_large": logic.summarize_eval_comparison(
            first[records["paper"]["run_id"]],
            first[records["large"]["run_id"]],
        ),
    }
    for comparison in comparisons.values():
        comparison.pop("per_example_delta")
    validation_order = sorted(required, key=lambda role: records[role]["eval_loss"])
    d2_order = sorted(required, key=lambda role: means[role])
    order_matches = validation_order == d2_order

    report = {
        "roles": {
            role: {
                "run_id": records[role]["run_id"],
                "N": records[role]["N"],
                "validation_loss": records[role]["eval_loss"],
                "d2_mean_loss": means[role],
                "stories": len(first[records[role]["run_id"]]),
            }
            for role in required
        },
        "comparisons": comparisons,
        "validation_loss_order": validation_order,
        "d2_mean_loss_order": d2_order,
        "orders_match": order_matches,
        "second_call_identical_and_cache_only": True,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if not order_matches:
        print("CẢNH BÁO: thứ tự D2 trung bình khác thứ tự validation loss trong results/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
