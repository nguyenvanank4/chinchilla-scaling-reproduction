"""Print and validate the measured inputs used by the 1e15 demo."""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extension import dashboard_logic as logic

BUDGET = 1e15
EXPECTED = {
    "C1e15_S2": (835_584, 2.0786),
    "C1e15_S3": (1_703_936, 1.9687),
    "C1e15_S4": (3_440_640, 1.9616),
    "C1e15_S5": (7_340_032, 2.2141),
}
BANDS = {
    "paper": (0.5, 2.0),
    "large": (2.0, 8.0),
    "small": (0.125, 0.5),
}


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _role_for_ratio(ratio: float) -> str:
    for role, (low, high) in BANDS.items():
        if low <= ratio <= high:
            return role
    return "ngoài vùng vai"


def main() -> int:
    all_budget_logs = []
    for path in sorted(log_path for log_path in logic.RESULTS_DIR.glob("C*.json")):
        record = _read_json(path)
        compute = record.get("compute") or {}
        if abs(float(compute.get("C_target", 0)) - BUDGET) / BUDGET <= 1e-8:
            all_budget_logs.append((path, record))

    if not all_budget_logs:
        print("LỖI CỨNG: không có log ngân sách 1e15 trong results/.")
        return 2

    completed = logic.find_completed_runs(BUDGET)
    completed_by_id = {row["run_id"]: row for row in completed}
    print(f"Log 1e15: {len(all_budget_logs)}; hoàn tất: {len(completed)}")
    print("run_id | status | N | D | eval_loss | seed | N/N_opt | vai | checkpoint | thấp hơn paper")

    profile = logic.iso_profile(BUDGET)
    n_opt = float(profile["N_opt"]) if profile else None
    if n_opt is None:
        print("CẢNH BÁO: không đọc được N_opt từ profile IsoFLOP 1e15.")
    else:
        delta = abs(n_opt - 2.13e6) / 2.13e6
        print(
            f"N_opt={n_opt:.6f}; đối chiếu 2,13M: "
            f"{'PASS' if delta <= 0.05 else 'SAI LỆCH'} ({delta:.2%})"
        )

    for path, record in all_budget_logs:
        compute = record.get("compute") or {}
        model = record.get("model") or {}
        results = record.get("results") or {}
        runtime = record.get("runtime") or {}
        run_id = record.get("run_id", path.stem)
        n_value = float(model.get("N_total", 0))
        d_value = float(compute.get("D_tokens", 0))
        loss = results.get("final_eval_loss")
        seed = runtime.get("seed", "không ghi")
        ratio = n_value / n_opt if n_opt else None
        selected = completed_by_id.get(run_id)
        role = _role_for_ratio(ratio) if ratio is not None else "không xác định"
        paper = logic.pick_roles(BUDGET, 0).get("paper")
        lower = (
            "có" if selected and paper and selected["eval_loss"] < paper["eval_loss"]
            else "không"
        )
        checkpoint = (logic.MODELS_DIR / f"{path.stem}.pt").is_file()
        ratio_display = f"{ratio:.4f}" if ratio is not None else "n/a"
        print(
            f"{run_id} | {record.get('status')} | {n_value:g} | {d_value:g} | "
            f"{loss} | {seed} | {ratio_display} | {role} | {checkpoint} | {lower}"
        )

        target = float(compute.get("C_target", 0))
        expected_d = target / (6 * n_value) if n_value else 0
        d_delta = abs(d_value - expected_d) / expected_d if expected_d else 0
        if d_delta > 0.01:
            print(f"  CẢNH BÁO D lệch {d_delta:.2%} so với C/(6N)")

        if run_id in EXPECTED:
            expected_n, expected_loss = EXPECTED[run_id]
            if n_value != expected_n or loss is None or abs(float(loss) - expected_loss) > 0.0005:
                print(
                    f"  SAI LỆCH tài liệu: N kỳ vọng {expected_n}, loss kỳ vọng "
                    f"{expected_loss}; dữ liệu thật N={n_value}, loss={loss}"
                )
            else:
                print("  Đối chiếu số liệu mốc: PASS")
        if record.get("status") != "completed" or abs(target - BUDGET) / BUDGET > 1e-8:
            print("  FAIL: log không completed hoặc compute.C_target không khớp 1e15")

    required = ("C1e15_S2", "C1e15_S3", "C1e15_S5")
    absent = [run_id for run_id in required if run_id not in completed_by_id]
    if absent:
        print(f"FAIL: thiếu log completed cần thiết: {', '.join(absent)}")
        return 1

    selected_roles = logic.pick_roles(BUDGET, 0)
    print(
        "pick_roles(1e15, 0): "
        + ", ".join(
            f"{role}={selected_roles[role]['run_id'] if selected_roles[role] else 'thiếu'}"
            for role in logic.ROLE_KEYS
        )
    )
    seed_counts: dict[str, set[int]] = {}
    for row in completed:
        seed_counts.setdefault(row["model"], set()).add(row["seed"])
    print(
        "Seed theo model: "
        + ", ".join(f"{name}={len(seeds)}" for name, seeds in sorted(seed_counts.items()))
    )
    print(f"train.bin: {(logic.DATA_DIR / 'train.bin').is_file()}")
    print(f"val.bin: {(logic.DATA_DIR / 'val.bin').is_file()}")
    print(f"eval_200.json: {logic.EVAL_CACHE_PATH.is_file()}")
    checkpoints = sorted(logic.MODELS_DIR.glob("*.pt"))
    print(f"models/*.pt: {len(checkpoints)}")

    import torch

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
