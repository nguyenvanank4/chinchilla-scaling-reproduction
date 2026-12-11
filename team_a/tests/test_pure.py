"""Test không cần torch: python team_a/tests/test_pure.py"""
import sys, os, json, glob, math
from argparse import Namespace
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import *
from schedule import lr_at, smooth
from results import validate_result, build_result
from flops import appendix_f_forward_flops_per_sequence
from a8_review import summarize_mmlu
from run_grid import build_command, planned_runs, select_runs
from config import EXPANDED_PLAN
import numpy as np

# 1) số tham số khớp bảng lưới
exp = {
    "S1": 0.46, "S2": 0.84, "S3": 1.70, "S4": 3.44,
    "S4b": 5.13, "S5": 7.34, "S5b": 11.14,
    "S6": 15.73, "S7": 27.26, "S8": 51.77,
}
for k, (d, L, H) in SIZES.items():
    N, _ = n_params(d, L); assert d % H == 0
    assert abs(N / 1e6 - exp[k]) < 0.01, (k, N)
print("1) đếm tham số khớp bảng lưới: OK")

# 2) D = C/6N, steps, token/epoch
sp = run_spec(1e15, "S4")
assert sp["steps"] == 1478 and abs(sp["C_flops_6ND"] / 1e15 - 1) < 0.01 and sp["run_id"] == "C1e15_S4"
assert run_id(3e14, "S1") == "C3e14_S1" and run_id(1e16, "S8") == "C1e16_S8"
print("2) run_spec / run_id: OK  (S4@1e15: steps=1478, D=%.1fM)" % (sp["D_tokens"] / 1e6))

# 2b) fixed-token schedule spec used by A7
fixed = fixed_token_spec(150_000_000, "S2", "A7_fixed150M")
assert fixed["steps"] == round(150_000_000 / BATCH_TOKENS)
assert fixed["D_tokens"] == fixed["steps"] * BATCH_TOKENS
assert fixed["run_id"] == "A7_fixed150M_S2"
assert fixed["C_target"] == fixed["C_flops_6ND"] == 6 * fixed["N_total"] * fixed["D_tokens"]
print("2b) fixed-token schedule spec: OK")

# 2c) full configured grid and safe explicit selection
grid = planned_runs()
assert len(grid) == 24 and len({run[0] for run in grid}) == 24
assert select_runs(["C1e14_S1", "C1e16_S8"]) == [grid[0], grid[-1]]
try:
    select_runs(["C9e99_S1"])
except ValueError:
    pass
else:
    raise AssertionError("unknown run IDs must be rejected")
print("2c) run_grid selection: 24 planned runs, explicit selection and invalid IDs: OK")
command_args = Namespace(
    data_dir="data/tinystories", out_dir="results", ckpt_dir="ckpt",
    model_dir="models", micro_bs=8, precision="bf16", seed=0, runner="A",
    lr=3e-3, warmup_frac=0.03, weight_decay=0.1, run_id_suffix="",
    ckpt_minutes=5.0, force=True,
)
forced_command = build_command(grid[0], command_args)
assert forced_command[-1] == "--force"
command_args.force = False
assert "--force" not in build_command(grid[0], command_args)
print("2c) run_grid force flag forwarding: OK")
assert len(EXPANDED_PLAN) == 7
assert "S4b" in EXPANDED_PLAN[1e14] and "S5b" in EXPANDED_PLAN[1e15]
assert len(planned_runs(expanded=True)) > 24
print("2d) expanded grid: 7 budgets and intermediate model sizes: OK")

# 3) cosine
steps, w = 1000, 30
lrs = [lr_at(s, steps, 3e-3, w) for s in range(steps)]
assert abs(lrs[w - 1] - 3e-3) < 1e-9 and abs(lrs[-1] - 3e-4) < 1e-9, (lrs[w - 1], lrs[-1])
assert all(lrs[i] >= lrs[i + 1] - 1e-12 for i in range(w, steps - 1))
print("3) cosine: đỉnh %.1e ở bước %d, cuối %.1e (giảm đúng 10x tại bước cuối): OK" % (max(lrs), w, lrs[-1]))

# 4) làm mượt
x = np.concatenate([np.linspace(5, 2, 200)]) + np.random.RandomState(0).randn(200) * 0.1
s = smooth(x, 10); assert len(s) == len(x) and np.std(np.diff(s)) < np.std(np.diff(x))
assert abs(smooth(np.full(50, 2.0))[-1] - 2.0) < 1e-12
print("4) smooth: OK")

# 4b) Appendix F FLOPs terms for a small hand-checkable model
tiny_flops = appendix_f_forward_flops_per_sequence(
    d_model=4, n_layers=1, n_heads=2, seq_len=2, vocab_size=3, ffw_size=8)
assert tiny_flops == {
    "embeddings": 48, "attention": 344, "dense": 256, "logits": 48, "forward": 696
}
print("4b) Appendix F FLOPs: OK")

# 4c) MMLU summary counts and averages from generic task rows
summary = summarize_mmlu([
    {"task": "wins", "chinchilla": "70.0", "gopher": "60.0"},
    {"task": "loss", "chinchilla": "40.0", "gopher": "50.0"},
    {"task": "tie", "chinchilla": "75.0", "gopher": "75.0"},
])
assert summary["tasks"] == 3
assert summary["mean_chinchilla"] == 185 / 3
assert summary["mean_gopher"] == 185 / 3
assert (summary["improved_count"], summary["worse_count"], summary["tied_count"]) == (1, 1, 1)
print("4c) MMLU summary helper: OK")

# 5) validator chạy trên 24 file giả của nhóm (nếu có)
files = glob.glob(os.path.join(os.path.dirname(__file__), "..", "..", "pack", "results_synthetic", "*.json"))
bad = 0
for f in files:
    o = json.load(open(f)); e = validate_result(o)
    if e: bad += 1; print("  ", os.path.basename(f), e)
print(f"5) validate_result trên {len(files)} file giả: {'OK' if bad == 0 else str(bad) + ' file lỗi'}")

# 6) build_result -> validate (giả lập 1 run)
spec = run_spec(1e14, "S1"); rng = np.random.RandomState(0)
sl = list(3 + 5 * np.exp(-np.arange(spec["steps"]) / 200) + rng.randn(spec["steps"]) * 0.02)
evl = [(spec["steps"] // 2, 3.5), (spec["steps"], 3.1)]
optim = {"decay_steps": spec["steps"], "lr_max": 3e-3, "precision": "fp16"}
res = build_result(spec, optim, {"runner": "A"}, sl, evl, spec["N_total"] + 9 * 64, 4.5e8)
assert validate_result(res) == [], validate_result(res)
print("6) build_result -> validate_result: OK; train_curve có %d điểm" % len(res["results"]["train_curve"]["step"]))
print("\nTẤT CẢ TEST KHÔNG-TORCH ĐẠT")
