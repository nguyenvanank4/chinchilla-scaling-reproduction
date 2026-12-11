"""Huấn luyện MỘT run: python team_a/src/train.py --model S4 --budget 1e15
Cosine schedule dài đúng bằng số bước; ghi results/<run_id>.json theo schema v1.0; có checkpoint/resume;
lưu trọng số cuối vào models/<run_id>.pt (để làm demo)."""
import argparse, json, os, sys, time, subprocess
import numpy as np
import torch
import torch.nn.functional as F

TEAM_A_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TEAM_A_ROOT, "src"))
from config import *                      # noqa
from schedule import lr_at
from results import build_result, validate_result
from model import GPT


def training_step(model, opt, scaler, xb, autocast_ctx, micro_bs, lr):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss_acc = torch.zeros((), device=xb.device)
    n_micro = xb.shape[0] // micro_bs
    for micro in range(n_micro):
        section = slice(micro * micro_bs, (micro + 1) * micro_bs)
        with autocast_ctx():
            logits = model(xb[section, :-1])
        loss = F.cross_entropy(
            logits.float().reshape(-1, VOCAB), xb[section, 1:].reshape(-1))
        (scaler.scale(loss / n_micro) if scaler else loss / n_micro).backward()
        loss_acc += loss.detach() / n_micro
    if scaler:
        scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if scaler:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    return loss_acc.item()


def load_tokens(path):
    return np.memmap(path, dtype=np.uint16, mode="r")


def fake_tokens(n, seed=0):
    """Dữ liệu giả có cấu trúc (chu kỳ 64 + nhiễu) để test pipeline khi chưa có TinyStories."""
    rng = np.random.RandomState(seed)
    base = (np.arange(n) * 7 % 64) + 1
    noise = rng.rand(n) < 0.1
    return np.where(noise, rng.randint(1, VOCAB, size=n), base).astype(np.uint16)


def get_batch(data, perm, step):
    idx = perm[step * BATCH_SEQ:(step + 1) * BATCH_SEQ]
    return np.stack([data[i * CTX: i * CTX + CTX + 1] for i in idx]).astype(np.int64)    # (B, CTX+1)


@torch.no_grad()
def evaluate(model, val, device, autocast_ctx, mb):
    model.eval()
    n_seq = min(EVAL_SEQS, (len(val) - 1) // CTX)
    tot, cnt = 0.0, 0
    for i in range(0, n_seq, mb):
        ids = range(i, min(i + mb, n_seq))
        xb = torch.from_numpy(np.stack([val[j * CTX: j * CTX + CTX + 1] for j in ids]).astype(np.int64)).to(device)
        with autocast_ctx():
            logits = model(xb[:, :-1])
        tot += F.cross_entropy(logits.float().reshape(-1, VOCAB), xb[:, 1:].reshape(-1), reduction="sum").item()
        cnt += xb[:, 1:].numel()
    model.train()
    return tot / cnt


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(SIZES))
    ap.add_argument("--budget", type=float)
    ap.add_argument("--fixed_tokens", type=float,
                     help="set the cosine horizon by token count instead of FLOP budget")
    ap.add_argument("--run_tag", default=None, help="prefix used with --fixed_tokens")
    ap.add_argument("--data_dir", default=os.path.join(
        os.path.dirname(TEAM_A_ROOT), "data", "tinystories"))
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--ckpt_dir", default="ckpt")
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--run_id_suffix", default="", help="optional suffix for replicated runs")
    ap.add_argument("--force", action="store_true",
                    help="run even when the result JSON exists, replacing it with the new result")
    ap.add_argument("--micro_bs", type=int, default=128, help="giảm nếu hết VRAM; BATCH_SEQ phải chia hết")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runner", default="A")
    ap.add_argument("--ckpt_minutes", type=float, default=5.0)
    ap.add_argument("--fake_data", action="store_true", help="dùng dữ liệu giả để test")
    ap.add_argument("--eval_every", type=int, default=None, help="mặc định steps//12")
    ap.add_argument("--eval_steps", default="",
                    help="comma-separated exact steps for extra validation checkpoints")
    ap.add_argument("--max_steps", type=int, default=None, help="DEBUG: chỉ chạy bấy nhiêu bước (không phải run thật)")
    ap.add_argument("--stop_after", type=int, default=None, help="DEBUG: dừng sau bước này để thử resume")
    a = ap.parse_args(argv)
    assert BATCH_SEQ % a.micro_bs == 0, "micro_bs phải chia hết cho BATCH_SEQ"

    if a.fixed_tokens is not None:
        if a.budget is not None or a.max_steps is not None:
            ap.error("--fixed_tokens cannot be combined with --budget or --max_steps")
        spec = fixed_token_spec(a.fixed_tokens, a.model, a.run_tag)
    else:
        if a.budget is None:
            ap.error("provide --budget or --fixed_tokens")
        if a.run_tag is not None:
            ap.error("--run_tag requires --fixed_tokens")
        spec = run_spec(a.budget, a.model)
    debug = a.max_steps is not None
    if debug:
        spec["steps"] = a.max_steps
        spec["D_tokens"] = spec["steps"] * BATCH_TOKENS
        spec["C_flops_6ND"] = 6 * spec["N_total"] * spec["D_tokens"]
        spec["run_id"] += "_debug"
    steps, rid = spec["steps"], spec["run_id"]
    if a.run_id_suffix:
        rid = f"{rid}_{a.run_id_suffix}"
        spec["run_id"] = rid
    try:
        requested_eval_steps = {int(value.strip()) for value in a.eval_steps.split(",")
                                if value.strip()}
    except ValueError:
        ap.error("--eval_steps must contain comma-separated integers")
    if any(value < 1 or value > steps for value in requested_eval_steps):
        ap.error("each --eval_steps value must be between 1 and the training step count")
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.ckpt_dir, exist_ok=True); os.makedirs(a.model_dir, exist_ok=True)
    out_json = os.path.join(a.out_dir, rid + ".json")
    if os.path.exists(out_json) and not debug and not a.force:
        print(f"[skip] {out_json} đã tồn tại"); return

    # ---- dữ liệu ----
    if a.fake_data:
        tr, va = fake_tokens(steps * BATCH_SEQ * CTX + CTX + 1, 1), fake_tokens(EVAL_SEQS * CTX + CTX + 1, 2)
    else:
        tr, va = load_tokens(os.path.join(a.data_dir, "train.bin")), load_tokens(os.path.join(a.data_dir, "val.bin"))
    n_seq = (len(tr) - 1) // CTX
    if steps * BATCH_SEQ > n_seq:
        raise SystemExit(f"Dataset quá nhỏ: cần {steps * BATCH_SEQ} chuỗi (D={spec['D_tokens']:,} token) nhưng chỉ có {n_seq}. "
                         f"Run này sẽ vượt 1 epoch -> bỏ hoặc đổi mô hình/ngân sách.")
    perm = np.random.RandomState(a.seed).permutation(n_seq)      # mỗi chuỗi được thấy tối đa 1 lần

    # ---- thiết bị, độ chính xác ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prec = a.precision
    if prec == "auto":
        prec = ("bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16") if device == "cuda" else "fp32"   # T4/P100 -> fp16
    if device == "cpu":
        prec = "fp32"
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(prec)
    autocast_ctx = (lambda: torch.autocast(device_type="cuda", dtype=dt)) if dt else (lambda: torch.autocast("cpu", enabled=False))
    scaler = (torch.amp.GradScaler("cuda", enabled=True) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=True)) if prec == "fp16" else None

    # ---- mô hình, optimizer ----
    torch.manual_seed(a.seed)
    model = GPT(spec["d"], spec["L"], spec["H"]).to(device)
    n_actual = model.count_params()
    rel = abs(n_actual - spec["N_total"]) / spec["N_total"]
    assert rel < 0.02, f"Đếm tham số lệch {rel:.1%}: thật {n_actual} vs công thức {spec['N_total']}"
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=(device == "cuda"))
    warmup = max(1, round(a.warmup_frac * steps))
    print(f"{rid}: N_total={spec['N_total']:,} (đếm thật {n_actual:,}) | D={spec['D_tokens']:,} | steps={steps} | "
          f"{prec} | {device} | lr_max={a.lr} | epochs={spec['D_tokens'] / (len(tr)):.3f}")

    # ---- resume ----
    ckpt_path = os.path.join(a.ckpt_dir, rid + ".pt")
    start, step_losses, eval_log, elapsed = 0, [], [], 0.0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if scaler and ck.get("scaler"): scaler.load_state_dict(ck["scaler"])
        start, step_losses, eval_log, elapsed = ck["step"], ck["step_losses"], ck["eval_log"], ck["elapsed"]
        print(f"[resume] tiếp tục từ bước {start}")

    def save_ckpt(step):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict() if scaler else None,
                    "step": step, "step_losses": step_losses, "eval_log": eval_log, "elapsed": elapsed}, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    eval_every = a.eval_every or max(1, steps // 12)
    t_session, t_ckpt = time.time(), time.time()
    model.train()
    for step in range(start, steps):
        lr = lr_at(step, steps, a.lr, warmup)
        xb = torch.from_numpy(get_batch(tr, perm, step)).to(device)
        l = training_step(model, opt, scaler, xb, autocast_ctx, a.micro_bs, lr)
        if not np.isfinite(l):
            raise SystemExit(f"Loss = {l} ở bước {step}: giảm --lr (thử 1.5e-3 hoặc 1e-3) hoặc dùng --precision fp32")
        step_losses.append(l)
        if ((step + 1) % eval_every == 0 or (step + 1) in requested_eval_steps) and (step + 1) != steps:
            eval_log.append((step + 1, evaluate(model, va, device, autocast_ctx, a.micro_bs)))
        if (step + 1) % 20 == 0 or step + 1 == steps:
            print(f"  bước {step + 1}/{steps} | loss {l:.4f} | lr {lr:.2e} | {(time.time() - t_session):.0f}s", flush=True)
        now = time.time()
        if now - t_ckpt > a.ckpt_minutes * 60 or (a.stop_after and step + 1 == a.stop_after):
            elapsed += now - t_session; t_session = now
            save_ckpt(step + 1); t_ckpt = now
            if a.stop_after and step + 1 == a.stop_after:
                print(f"[stop_after] đã lưu checkpoint ở bước {step + 1}"); return
    elapsed += time.time() - t_session

    # ---- kết thúc: đánh giá cuối, ghi JSON, lưu trọng số ----
    eval_log.append((steps, evaluate(model, va, device, autocast_ctx, a.micro_bs)))
    optim = {"optimizer": "AdamW", "betas": [0.9, 0.95], "weight_decay": a.weight_decay, "grad_clip": 1.0, "lr_max": a.lr,
             "lr_schedule": "cosine", "warmup_steps": warmup, "decay_steps": steps, "lr_final_ratio": 0.1,
             "schedule_horizon_tokens": spec["D_tokens"], "precision": prec}
    runtime = {"runner": a.runner, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "seed": a.seed,
               "seconds": round(elapsed), "tokens_per_sec": round(spec["D_tokens"] / max(elapsed, 1e-9)),
               "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit()}
    res = build_result(spec, optim, runtime, step_losses, eval_log, n_actual, len(tr),
                       status="completed" if not debug else "debug")
    with open(out_json, "w") as f: json.dump(res, f, indent=2)
    torch.save({"config": {"d": spec["d"], "L": spec["L"], "H": spec["H"], "vocab": VOCAB, "ctx": CTX, "run_id": rid},
                "state_dict": {k: v.half() for k, v in model.state_dict().items()}}, os.path.join(a.model_dir, rid + ".pt"))
    if os.path.exists(ckpt_path): os.remove(ckpt_path)
    errs = validate_result(res) if not debug else []
    print(f"[xong] {out_json} | eval loss {res['results']['final_eval_loss']} | kiểm tra schema: {'OK' if not errs else errs}")


if __name__ == "__main__":
    main()
