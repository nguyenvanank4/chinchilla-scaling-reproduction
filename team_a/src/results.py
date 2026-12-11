"""Dựng và kiểm tra file JSON kết quả theo schema v1.0 (xem FIELD_GUIDE.md). Không cần torch."""
import numpy as np
from config import VOCAB, CTX, BATCH_TOKENS
from schedule import smooth
from flops import appendix_f_forward_flops_per_sequence


def curves(step_losses, steps):
    every = max(1, steps // 60)
    ends = list(range(every, steps + 1, every))
    if ends[-1] != steps:
        ends.append(steps)
    prev, loss = 0, []
    for e in ends:
        loss.append(round(float(np.mean(step_losses[prev:e])), 4))
        prev = e
    return {"step": ends, "tokens_seen": [e * BATCH_TOKENS for e in ends], "loss": loss}


def build_result(spec, optim, runtime, step_losses, eval_log, n_actual, n_train_tokens, status="completed"):
    sm = smooth(step_losses, 10)
    steps = spec["steps"]
    terms = appendix_f_forward_flops_per_sequence(
        d_model=spec["d"], n_layers=spec["L"], n_heads=spec["H"],
        seq_len=CTX, vocab_size=VOCAB, ffw_size=4 * spec["d"])
    detailed_training_flops = 3 * terms["forward"] / CTX * spec["D_tokens"]
    c_6nd = spec["C_flops_6ND"]
    return {
        "schema_version": "1.0", "run_id": spec["run_id"], "status": status, "synthetic": False,
        "model": {"name": spec["name"], "d_model": spec["d"], "n_layers": spec["L"], "n_heads": spec["H"],
                  "d_ff": 4 * spec["d"], "vocab_size": VOCAB, "ctx_len": CTX, "tied_embeddings": True,
                  "N_total": spec["N_total"], "N_nonembed": spec["N_nonembed"],
                  "N_actual_counted": n_actual},           # trường thêm: đếm thật từ mô hình (gồm cả tham số norm)
        "data": {"dataset": "TinyStories", "tokenizer": "BPE-4096",
                 "epochs": round(spec["D_tokens"] / n_train_tokens, 4)},
        "compute": {"C_target": spec["C_target"], "C_flops_6ND": spec["C_flops_6ND"],
                    "C_flops_appendix_f": detailed_training_flops,
                    "appendix_f_over_6ND": detailed_training_flops / c_6nd,
                    "D_tokens": spec["D_tokens"], "steps": steps, "batch_tokens": BATCH_TOKENS,
                    "flops_formula": "6*N_total*D_tokens"},
        "optim": optim,
        "runtime": runtime,
        "results": {"final_train_loss_smoothed": round(float(sm[-1]), 4),
                    "final_eval_loss": round(float(eval_log[-1][1]), 4), "loss_unit": "nat/token",
                    "train_curve": curves(step_losses, steps),
                    "eval_curve": {"step": [s for s, _ in eval_log], "loss": [round(l, 4) for _, l in eval_log]}},
    }


def validate_result(o):
    """6 điều kiện kiểm tra trong FIELD_GUIDE. Trả về danh sách lỗi (rỗng = hợp lệ)."""
    err = []
    c, m, tc = o["compute"], o["model"], o["results"]["train_curve"]
    if o["status"] != "completed": err.append("status != completed")
    if abs(c["C_flops_6ND"] - 6 * m["N_total"] * c["D_tokens"]) / c["C_flops_6ND"] > 1e-3: err.append("C != 6ND")
    if abs(c["C_flops_6ND"] - c["C_target"]) / c["C_target"] > 0.05: err.append("C lệch C_target > 5%")
    if o["optim"]["decay_steps"] != c["steps"]: err.append("decay_steps != steps")
    if o["data"]["epochs"] >= 1: err.append("epochs >= 1")
    if not (len(tc["step"]) == len(tc["tokens_seen"]) == len(tc["loss"])): err.append("độ dài train_curve")
    if tc["tokens_seen"][-1] != c["D_tokens"]: err.append("tokens_seen[-1] != D_tokens")
    return err
