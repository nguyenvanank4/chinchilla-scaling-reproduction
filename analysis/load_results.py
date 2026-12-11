"""Validate run JSON files and produce a compact run table and coverage report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from common import EXPECTED_RUNS, ROOT, json_safe, load_runs, result_paths


FIELDS = [
    "run_id", "source", "status", "synthetic", "model", "N_total", "N_nonembed",
    "C_target", "C_flops_6ND", "C_flops_appendix_f", "appendix_f_over_6ND",
    "D_tokens", "train_loss", "eval_loss", "valid",
    "validation_errors",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis" / "outputs")
    parser.add_argument("--include-synthetic", action="store_true")
    args = parser.parse_args()

    paths = result_paths(args.input)
    rows = load_runs(paths, include_synthetic=args.include_synthetic)
    real_ids = {row["run_id"] for row in rows if not row["synthetic"]}
    missing = sorted(EXPECTED_RUNS - real_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            output_row = {key: row.get(key) for key in FIELDS}
            output_row["validation_errors"] = "; ".join(row["validation_errors"])
            writer.writerow(output_row)
    report = {
        "input_files": len(paths),
        "runs_found": len(rows),
        "valid_runs": sum(row["valid"] for row in rows),
        "invalid_runs": [row for row in rows if not row["valid"]],
        "missing_planned_runs": missing,
        "missing_count": len(missing),
        "synthetic_included": args.include_synthetic,
    }
    (args.output_dir / "run_coverage.json").write_text(
        json.dumps(json_safe(report), indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Found {len(rows)} runs: {report['valid_runs']} valid, "
        f"{len(report['invalid_runs'])} invalid; {len(missing)} planned runs missing."
    )
    print(f"Wrote run_summary.csv and run_coverage.json to {args.output_dir}")


if __name__ == "__main__":
    main()
