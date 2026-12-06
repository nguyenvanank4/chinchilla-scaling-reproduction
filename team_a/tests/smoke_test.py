"""Smoke test CÓ torch. Chạy từ thư mục gốc (CPU cũng được, ~2-4 phút):  python team_a/tests/smoke_test.py
Kiểm tra: đếm tham số, tính nhân quả, sinh văn bản, huấn luyện ngắn bằng dữ liệu giả, JSON đúng schema, resume."""
import sys, os, json, tempfile, shutil
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
from config import *
from model import GPT
from results import validate_result
import train

torch.manual_seed(0)
print("== 1) đếm tham số từng cỡ mô hình ==")
for k, (d, L, H) in SIZES.items():
    m = GPT(d, L, H); n = m.count_params(); N, _ = n_params(d, L)
    extra = (2 * L + 1) * d                                   # tham số của RMSNorm
    assert n == N + extra, (k, n, N + extra)
    print(f"  {k}: thật {n:>11,} | công thức {N:>11,} (+{extra} norm) -> lệch {extra / N:.2%}")
    del m

print("== 2) hình dạng và tính nhân quả ==")
m = GPT(*SIZES["S1"]).eval()
x = torch.randint(1, VOCAB, (2, 32)); y = x.clone(); y[:, -1] = (y[:, -1] + 1) % VOCAB
with torch.no_grad():
    a, b = m(x), m(y)
assert a.shape == (2, 32, VOCAB)
assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5), "mô hình nhìn thấy tương lai!"
print("  OK: đổi token cuối không ảnh hưởng logits các vị trí trước")
out = m.generate(x[:, :8], max_new=5); assert out.shape == (2, 13); print("  generate OK")

print("== 3) huấn luyện ngắn bằng dữ liệu giả (S1, 30 bước) ==")
tmp = tempfile.mkdtemp()
base = ["--model", "S1", "--budget", "1e14", "--fake_data", "--max_steps", "30", "--micro_bs", "32", "--eval_every", "15",
        "--out_dir", f"{tmp}/results", "--ckpt_dir", f"{tmp}/ckpt", "--model_dir", f"{tmp}/models", "--lr", "3e-3"]
train.main(base)
o = json.load(open(f"{tmp}/results/C1e14_S1_debug.json"))
tc = o["results"]["train_curve"]
print("  loss đầu -> cuối:", tc["loss"][0], "->", tc["loss"][-1], "| eval:", o["results"]["final_eval_loss"])
assert tc["loss"][-1] < tc["loss"][0], "loss không giảm"
assert tc["tokens_seen"][-1] == 30 * BATCH_TOKENS
errs = validate_result({**o, "status": "completed", "data": {**o["data"], "epochs": 0.5},
                        "compute": {**o["compute"], "C_target": o["compute"]["C_flops_6ND"]}})
assert errs == [], errs
assert os.path.exists(f"{tmp}/models/C1e14_S1_debug.pt")
print("  JSON + trọng số đã lưu: OK")

print("== 4) resume: dừng ở bước 15 rồi chạy lại ==")
os.remove(f"{tmp}/results/C1e14_S1_debug.json")
train.main(base + ["--stop_after", "15"])
assert os.path.exists(f"{tmp}/ckpt/C1e14_S1_debug.pt"), "không có checkpoint"
train.main(base)                                              # phải in [resume] và chạy nốt
o2 = json.load(open(f"{tmp}/results/C1e14_S1_debug.json"))
assert o2["results"]["train_curve"]["tokens_seen"][-1] == 30 * BATCH_TOKENS
assert not os.path.exists(f"{tmp}/ckpt/C1e14_S1_debug.pt"), "checkpoint chưa được dọn"
print("  resume OK: loss cuối", o2["results"]["final_eval_loss"], "(nên gần", o["results"]["final_eval_loss"], ")")
shutil.rmtree(tmp)
print("\nSMOKE TEST ĐẠT. Bước tiếp theo: python team_a/data/prepare.py rồi chạy run thật nhỏ nhất (S1, 1e14).")
