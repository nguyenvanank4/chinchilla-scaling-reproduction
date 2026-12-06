"""Lịch learning rate cosine khớp số bước và hàm làm mượt loss (không cần torch)."""
import math
import numpy as np


def lr_at(step, steps, lr_max, warmup_steps, lr_final_ratio=0.1):
    """Warmup tuyến tính rồi cosine giảm từ lr_max xuống lr_max*lr_final_ratio.
    Chu kỳ cosine kéo dài đúng `steps` (điều kiện cốt lõi của bài báo, App. B)."""
    if step < warmup_steps:
        return lr_max * (step + 1) / warmup_steps
    lr_min = lr_max * lr_final_ratio
    prog = (step - warmup_steps) / max(1, steps - 1 - warmup_steps)
    prog = min(max(prog, 0.0), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * prog))


def smooth(x, window=10):
    """Làm mượt Gaussian cửa sổ `window` bước (App. D.1). Biên được đệm bằng giá trị mép."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < window:
        return x.copy()
    k = np.arange(window) - (window - 1) / 2
    w = np.exp(-0.5 * (k / (window / 4)) ** 2)
    w /= w.sum()
    pad_l, pad_r = window // 2, window - 1 - window // 2
    xp = np.pad(x, (pad_l, pad_r), mode="edge")
    return np.convolve(xp, w, mode="valid")
