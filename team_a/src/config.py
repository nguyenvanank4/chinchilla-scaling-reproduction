"""Cấu hình dùng chung của cả nhóm (khớp bảng lưới mục 2.2 trong file kế hoạch).
KHÔNG import torch ở đây để B và C có thể dùng lại mà không cần cài torch."""

VOCAB = 4096
CTX = 256
BATCH_SEQ = 128                      # số chuỗi mỗi bước
BATCH_TOKENS = CTX * BATCH_SEQ       # 32768 token / bước
EOS_ID = 0                           # <|endoftext|>
EVAL_SEQS = 1024                     # số chuỗi cố định của tập đánh giá (dùng chung mọi run)

# tên: (d_model, n_layers, n_heads); d_ff = 4 * d_model
SIZES = {
    "S1": (64, 4, 2), "S2": (96, 4, 3), "S3": (128, 6, 4), "S4": (192, 6, 6),
    "S4b": (224, 7, 7), "S5": (256, 8, 8), "S5b": (320, 8, 8),
    "S6": (384, 8, 6), "S7": (512, 8, 8), "S8": (640, 10, 10),
}
# ngân sách -> các mô hình sẽ chạy
PLAN = {
    1e14: ["S1", "S2", "S3", "S4"],
    3e14: ["S1", "S2", "S3", "S4", "S5"],
    1e15: ["S2", "S3", "S4", "S5", "S6"],
    3e15: ["S3", "S4", "S5", "S6", "S7"],
    1e16: ["S4", "S5", "S6", "S7", "S8"],
}

# Lưới mở rộng dùng cho nghiên cứu thêm. Không thay PLAN để giữ nguyên 24 run gốc.
EXPANDED_BUDGETS = (1e14, 3e14, 6e14, 1e15, 3e15, 6e15, 1e16)
EXPANDED_PLAN = {
    1e14: ["S1", "S2", "S3", "S4", "S4b"],
    3e14: ["S1", "S2", "S3", "S4", "S4b", "S5"],
    6e14: ["S2", "S3", "S4", "S4b", "S5", "S5b"],
    1e15: ["S2", "S3", "S4", "S4b", "S5", "S5b", "S6"],
    3e15: ["S3", "S4", "S4b", "S5", "S5b", "S6", "S7"],
    6e15: ["S4", "S4b", "S5", "S5b", "S6", "S7", "S8"],
    1e16: ["S4", "S4b", "S5", "S5b", "S6", "S7", "S8"],
}
# Các run của A theo bảng chia run mục 2.4
RUNS_A = [(1e14, "S1"), (1e14, "S2"), (1e14, "S3"), (1e14, "S4"),
          (3e15, "S3"), (1e16, "S4"), (1e16, "S5")]


def n_params(d, L, vocab=VOCAB):
    """Trả về (N_total, N_nonembed) theo quy ước của nhóm:
    N_nonembed = 12*L*d^2 (attention 4d^2 + MLP 8d^2 mỗi lớp), N_total = N_nonembed + V*d (embedding dùng chung)."""
    nonemb = 12 * L * d * d
    return nonemb + vocab * d, nonemb


def run_id(C_target, name):
    return f"C{C_target:.0e}_{name}".replace("+", "")        # vd C1e15_S4


def run_spec(C_target, name):
    d, L, H = SIZES[name]
    N, Nne = n_params(d, L)
    steps = round(C_target / (6 * N) / BATCH_TOKENS)
    D = steps * BATCH_TOKENS
    return dict(name=name, d=d, L=L, H=H, N_total=N, N_nonembed=Nne,
                C_target=C_target, steps=steps, D_tokens=D, C_flops_6ND=6 * N * D,
                run_id=run_id(C_target, name))


def fixed_token_spec(total_tokens, name, run_tag=None):
    """Build a training spec whose cosine horizon is set by tokens, not compute."""
    if total_tokens <= 0:
        raise ValueError("total_tokens must be positive")
    d, L, H = SIZES[name]
    N, Nne = n_params(d, L)
    steps = round(total_tokens / BATCH_TOKENS)
    if steps < 1:
        raise ValueError("total_tokens must cover at least one training step")
    D = steps * BATCH_TOKENS
    tag = run_tag or f"fixed{D / 1e6:g}M"
    return dict(name=name, d=d, L=L, H=H, N_total=N, N_nonembed=Nne,
                C_target=6 * N * D, steps=steps, D_tokens=D,
                C_flops_6ND=6 * N * D, run_id=f"{tag}_{name}")
