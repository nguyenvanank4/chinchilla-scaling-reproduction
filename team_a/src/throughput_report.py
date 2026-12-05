"""Turn S1-S8 benchmark measurements into throughput and run-time tables."""
import argparse
import csv
import json
import os
import sys

TEAM_A_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(TEAM_A_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PLAN, SIZES, run_spec


def _read_json(path):
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"no rows to write to {path}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_reports(benchmark_path, results_dir, throughput_path, runtime_path,
                  estimate_tokens):
    benchmark = _read_json(benchmark_path)
    measurements = {row["model"]: row for row in benchmark["results"]}
    missing = sorted(set(SIZES) - set(measurements))
    if missing:
        raise ValueError(f"benchmark is missing models: {', '.join(missing)}")
    throughput_rows = []
    for model in SIZES:
        measurement = measurements[model]
        rate = measurement["tokens_per_second"]
        throughput_rows.append({
            "model": model,
            "device": measurement["device"],
            "precision": measurement["precision"],
            "micro_bs": measurement["micro_bs"],
            "measured_steps": measurement["measured_steps"],
            "measured_tokens": measurement["measured_tokens"],
            "elapsed_seconds": measurement["elapsed_seconds"],
            "tokens_per_second": rate,
            "estimated_minutes_for_requested_tokens": round(estimate_tokens / rate / 60, 2),
            "requested_tokens": estimate_tokens,
        })
    runtime_rows = []
    for budget, models in PLAN.items():
        for model in models:
            spec = run_spec(budget, model)
            rate = measurements[model]["tokens_per_second"]
            result_path = os.path.join(results_dir, spec["run_id"] + ".json")
            actual_seconds = ""
            if os.path.exists(result_path):
                actual_seconds = _read_json(result_path)["runtime"]["seconds"]
            runtime_rows.append({
                "run_id": spec["run_id"],
                "budget_flops": budget,
                "model": model,
                "steps": spec["steps"],
                "tokens": spec["D_tokens"],
                "benchmark_tokens_per_second": rate,
                "estimated_minutes": round(spec["D_tokens"] / rate / 60, 2),
                "observed_seconds_if_available": actual_seconds,
            })
    _write_csv(throughput_path, throughput_rows)
    _write_csv(runtime_path, runtime_rows)
    return throughput_rows, runtime_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default=os.path.join(
        TEAM_A_ROOT, "results", "a4_throughput_benchmarks.json"))
    parser.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results"))
    parser.add_argument("--estimate-tokens", type=int, default=150_000_000)
    parser.add_argument("--throughput-out", default=os.path.join(
        TEAM_A_ROOT, "reports", "a4_throughput_table.csv"))
    parser.add_argument("--runtime-out", default=os.path.join(
        TEAM_A_ROOT, "reports", "a4_runtime_estimates.csv"))
    args = parser.parse_args(argv)
    throughput_rows, runtime_rows = build_reports(
        args.benchmark, args.results_dir, args.throughput_out,
        args.runtime_out, args.estimate_tokens)
    print(f"Throughput measurements: {len(throughput_rows)} models")
    print(f"Planned run estimates: {len(runtime_rows)} runs")
    print(f"[saved] {args.throughput_out}")
    print(f"[saved] {args.runtime_out}")


if __name__ == "__main__":
    main()
