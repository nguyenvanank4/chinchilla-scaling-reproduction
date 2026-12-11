"""Run and compare fixed-150M-token cosine ablations against matched horizons."""
import argparse
import csv
import json
import os
import subprocess
import sys

TEAM_A_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(TEAM_A_ROOT)
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from config import BATCH_TOKENS, fixed_token_spec

FIXED_TOKENS = 150_000_000
MATCHED_S5_TOKENS = 20_000_000
FIXED_TAG = "A7_fixed150M"
S5_MATCHED_TAG = "A7_matched20M"
MODELS = ("S2", "S3", "S4", "S5")
EXISTING_BASELINES = {
    "S2": "C1e14_S2.json",
    "S3": "C1e14_S3.json",
    "S4": "C1e14_S4.json",
}
RUNS_DIR = os.path.join(TEAM_A_ROOT, "results", "ablation")
CKPT_DIR = os.path.join(RUNS_DIR, "checkpoints")
MODEL_DIR = os.path.join(RUNS_DIR, "models")
PLOT_PATH = os.path.join(TEAM_A_ROOT, "figures", "a7_kaplan_fixed_150m.png")
SUMMARY_PATH = os.path.join(RUNS_DIR, "comparison.csv")


def _read_json(path):
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def _matched_path(model):
    if model == "S5":
        return os.path.join(RUNS_DIR, f"{S5_MATCHED_TAG}_{model}.json")
    return os.path.join(REPO_ROOT, "results", EXISTING_BASELINES[model])


def _validate_baseline(path, model):
    baseline = _read_json(path)
    if baseline.get("status") != "completed":
        raise ValueError(f"baseline is not completed: {path}")
    if baseline["model"]["name"] != model:
        raise ValueError(f"baseline model mismatch: {path}")
    if baseline["runtime"]["seed"] != 0:
        raise ValueError(f"baseline seed is not 0: {path}")
    if baseline["optim"]["lr_schedule"] != "cosine":
        raise ValueError(f"baseline is not cosine scheduled: {path}")
    if baseline["optim"]["decay_steps"] != baseline["compute"]["steps"]:
        raise ValueError(f"baseline schedule does not match its training horizon: {path}")
    if baseline["compute"]["D_tokens"] != baseline["compute"]["steps"] * BATCH_TOKENS:
        raise ValueError(f"baseline token count does not match its steps: {path}")
    if not baseline["results"]["eval_curve"]["step"]:
        raise ValueError(f"baseline has no validation curve: {path}")
    return baseline


def _run_train(model, fixed_tokens, run_tag, args, eval_steps=None, seed=0,
               warmup_frac=0.03):
    command = [
        sys.executable, os.path.join(SRC_DIR, "train.py"),
        "--model", model, "--fixed_tokens", str(fixed_tokens),
        "--run_tag", run_tag,
        "--data_dir", args.data_dir,
        "--out_dir", RUNS_DIR, "--ckpt_dir", CKPT_DIR, "--model_dir", MODEL_DIR,
        "--micro_bs", str(args.micro_bs), "--precision", args.precision,
        "--seed", str(seed), "--lr", "3e-3", "--warmup_frac", str(warmup_frac),
    ]
    if eval_steps:
        command.extend(["--eval_steps", ",".join(str(step) for step in sorted(set(eval_steps)))])
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def run_experiments(args):
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    if args.experiment in ("warmup", "full"):
        for warmup_frac in (0.01, 0.03, 0.10):
            _run_train("S2", FIXED_TOKENS,
                       f"A7_warmup{int(warmup_frac * 100):02d}pct",
                       args, warmup_frac=warmup_frac)
    if args.experiment in ("seed", "full"):
        for seed in (0, 17, 42):
            _run_train("S2", FIXED_TOKENS, f"A7_seed{seed}", args, seed=seed)
    if args.experiment not in ("horizon", "full"):
        return
    _run_train("S5", MATCHED_S5_TOKENS, S5_MATCHED_TAG, args)

    for model in MODELS:
        if model == "S5":
            matched = _validate_baseline(_matched_path(model), model)
        else:
            baseline_path = os.path.join(REPO_ROOT, "results", EXISTING_BASELINES[model])
            matched = _validate_baseline(baseline_path, model)
        matched_step = matched["compute"]["steps"]
        fixed_steps = fixed_token_spec(FIXED_TOKENS, model, FIXED_TAG)["steps"]
        eval_steps = [round(fixed_steps * fraction)
                      for fraction in (0.10, 0.25, 0.50, 0.75)]
        eval_steps.append(matched_step)
        _run_train(model, FIXED_TOKENS, FIXED_TAG, args, eval_steps)


def _curve_by_step(result):
    curve = result["results"]["eval_curve"]
    return {int(step): float(loss) for step, loss in zip(curve["step"], curve["loss"])}


def _plot_and_summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fixed_runs = {}
    matched_runs = {}
    comparisons = []
    for model in MODELS:
        fixed_path = os.path.join(
            RUNS_DIR, f"{fixed_token_spec(FIXED_TOKENS, model, FIXED_TAG)['run_id']}.json")
        fixed = _read_json(fixed_path)
        matched = _validate_baseline(_matched_path(model), model)
        if fixed.get("status") != "completed":
            raise ValueError(f"fixed-horizon run is not completed: {fixed_path}")
        if fixed["optim"]["decay_steps"] != fixed_token_spec(
                FIXED_TOKENS, model, FIXED_TAG)["steps"]:
            raise ValueError(f"fixed-horizon schedule mismatch: {fixed_path}")
        matched_step = matched["compute"]["steps"]
        fixed_curve = _curve_by_step(fixed)
        matched_curve = _curve_by_step(matched)
        if matched_step not in fixed_curve:
            raise ValueError(f"{model}: fixed run lacks evaluation at matched step {matched_step}")
        if matched_step not in matched_curve:
            raise ValueError(f"{model}: matched run lacks final evaluation at step {matched_step}")

        fixed_runs[model] = fixed
        matched_runs[model] = matched
        fixed_loss = fixed_curve[matched_step]
        matched_loss = matched_curve[matched_step]
        comparisons.append({
            "model": model,
            "matched_run": matched["run_id"],
            "matched_steps": matched_step,
            "matched_tokens": matched_step * BATCH_TOKENS,
            "fixed_horizon_eval_loss_at_matched_tokens": fixed_loss,
            "matched_horizon_eval_loss": matched_loss,
            "fixed_minus_matched_nats": fixed_loss - matched_loss,
        })

    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    with open(SUMMARY_PATH, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=False)
    for axis, model in zip(axes.flat, MODELS):
        fixed = fixed_runs[model]
        matched = matched_runs[model]
        for result, label, style in (
                (fixed, f"Fixed {FIXED_TOKENS / 1e6:g}M-token schedule", "-"),
                (matched, f"Matched schedule ({matched['run_id']})", "--")):
            curve = result["results"]["eval_curve"]
            tokens = [step * BATCH_TOKENS / 1e6 for step in curve["step"]]
            axis.plot(tokens, curve["loss"], style, marker="o", markersize=3, label=label)
        axis.set_title(model)
        axis.set_xlabel("Training tokens (millions)")
        axis.set_ylabel("Validation loss (nat/token)")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("Fixed-horizon vs matched-horizon cosine schedules")
    figure.tight_layout()
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)
    figure.savefig(PLOT_PATH, dpi=180)
    plt.close(figure)

    for row in comparisons:
        print(f"{row['model']}: matched={row['matched_horizon_eval_loss']:.4f}, "
              f"fixed-at-same-D={row['fixed_horizon_eval_loss_at_matched_tokens']:.4f}, "
              f"delta={row['fixed_minus_matched_nats']:+.4f} nat/token")
    print(f"[saved] {SUMMARY_PATH}")
    print(f"[saved] {PLOT_PATH}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true",
                      help="run the S5 matched baseline and four 150M-token ablations")
    mode.add_argument("--plot-only", action="store_true",
                      help="plot and compare previously completed A7 runs")
    parser.add_argument("--experiment", choices=("horizon", "warmup", "seed", "full"),
                        default="horizon",
                        help="run isolated horizon, warmup, seed or complete A7 experiments")
    parser.add_argument("--data_dir", default=os.path.join(REPO_ROOT, "data", "tinystories"))
    parser.add_argument("--micro_bs", type=int, default=8)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="bf16")
    args = parser.parse_args(argv)
    if args.micro_bs < 1 or 128 % args.micro_bs:
        parser.error("--micro_bs must be a positive divisor of 128")
    if args.run:
        run_experiments(args)
    _plot_and_summarize()


if __name__ == "__main__":
    main()
