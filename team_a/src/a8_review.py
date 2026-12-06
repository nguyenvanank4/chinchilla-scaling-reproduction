"""Summarize MMLU comparison rows without bundling the paper's full source table."""
import argparse
import csv
import json
import math


def summarize_mmlu(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("at least one task row is required")
    tasks = set()
    chinchilla, gopher, improved, worse, tied = [], [], [], [], []
    for row in rows:
        task = row["task"].strip()
        if not task or task in tasks:
            raise ValueError(f"missing or duplicate task name: {task!r}")
        tasks.add(task)
        try:
            current, comparison = float(row["chinchilla"]), float(row["gopher"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid scores for task {task}") from error
        if (not math.isfinite(current) or not math.isfinite(comparison)
                or not 0 <= current <= 100 or not 0 <= comparison <= 100):
            raise ValueError(f"scores must be finite percentages for task {task}")
        chinchilla.append(current)
        gopher.append(comparison)
        if current > comparison:
            improved.append(task)
        elif current < comparison:
            worse.append(task)
        else:
            tied.append(task)
    mean_chinchilla = sum(chinchilla) / len(chinchilla)
    mean_gopher = sum(gopher) / len(gopher)
    return {
        "tasks": len(tasks),
        "mean_chinchilla": mean_chinchilla,
        "mean_gopher": mean_gopher,
        "mean_difference_percentage_points": mean_chinchilla - mean_gopher,
        "improved_count": len(improved),
        "worse_count": len(worse),
        "tied_count": len(tied),
        "improved_tasks": improved,
        "worse_tasks": worse,
        "tied_tasks": tied,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", required=True,
                        help="CSV columns: task,chinchilla,gopher")
    parser.add_argument("--out", default=None, help="optional JSON output path")
    args = parser.parse_args(argv)
    with open(args.input_csv, newline="", encoding="utf-8-sig") as source:
        summary = summarize_mmlu(csv.DictReader(source))
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as output:
            output.write(rendered + "\n")


if __name__ == "__main__":
    main()
