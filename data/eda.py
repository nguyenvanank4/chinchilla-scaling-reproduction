"""EDA cho TinyStories đã tokenize. Chạy sau prepare.py từ thư mục gốc:
    python team_a/data/eda.py --data_dir team_a/data/tinystories --out_dir figures
Xuất: figures/eda_*.png, figures/eda_stats.json và in bảng tóm tắt (dán vào Methods 2.1 / Appendix).
Không cần dữ liệu có nhãn nên không có phần 'mất cân bằng lớp'; thay bằng phân phối độ dài và tần suất token."""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VOCAB, CTX, PREFIX, CH = 4096, 256, 32, 50_000_000


def scan(path):
    """Đọc theo khối: đếm tần suất token và vị trí token EOS (id 0, kết thúc mỗi truyện)."""
    data = np.memmap(path, dtype=np.uint16, mode="r")
    counts, eos = np.zeros(VOCAB, dtype=np.int64), []
    for s in range(0, len(data), CH):
        blk = np.asarray(data[s:s + CH])
        counts += np.bincount(blk, minlength=VOCAB)
        eos.append(np.flatnonzero(blk == 0) + s)
    return data, counts, np.concatenate(eos)


def prefix_hashes(data, starts, lens):
    """Băm PREFIX token đầu của mỗi truyện (đa thức mod 2^64) để phát hiện truyện trùng giữa train và val."""
    ok = lens >= PREFIX
    starts = starts[ok]
    mult = np.uint64(1000003)
    pw = np.array([mult ** np.uint64(i) for i in range(PREFIX)], dtype=np.uint64)
    out = []
    for i in range(0, len(starts), 200_000):
        st = starts[i:i + 200_000]
        idx = st[:, None] + np.arange(PREFIX)[None, :]
        toks = np.asarray(data[idx.ravel()]).reshape(idx.shape).astype(np.uint64)
        out.append((toks * pw).sum(axis=1, dtype=np.uint64))
    return np.concatenate(out) if out else np.array([], dtype=np.uint64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tinystories"))
    ap.add_argument("--out_dir", default="figures")
    ap.add_argument("--decode_tokens", type=int, default=2_000_000, help="số token đầu dùng để tính tỉ lệ nén")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    stats = {}

    res = {}
    for split in ("train", "val"):
        data, counts, eos = scan(os.path.join(a.data_dir, f"{split}.bin"))
        starts = np.concatenate([[0], eos[:-1] + 1])
        lens = eos - starts + 1                                  # độ dài truyện, gồm cả token EOS
        res[split] = (data, counts, starts, lens)
        stats[split] = {
            "n_tokens": int(len(data)), "n_stories": int(len(eos)),
            "tokens_per_story": {"mean": float(lens.mean()), "median": float(np.median(lens)),
                                 **{f"p{q}": float(np.percentile(lens, q)) for q in (5, 25, 75, 95, 99)},
                                 "min": int(lens.min()), "max": int(lens.max())},
            "pct_stories_longer_than_ctx": float((lens > CTX).mean() * 100),   # bị cắt hoặc nằm vắt qua nhiều chuỗi
        }

    # ---- 1) phân phối độ dài truyện ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for split, c in (("train", "C0"), ("val", "C1")):
        L = res[split][3]
        ax[0].hist(np.clip(L, 0, np.percentile(L, 99.5)), bins=60, alpha=0.6, density=True, label=split, color=c)
    ax[0].axvline(CTX, color="k", ls="--", lw=1, label=f"ctx = {CTX}")
    ax[0].set(xlabel="số token mỗi truyện", ylabel="mật độ", title="Phân phối độ dài truyện"); ax[0].legend()

    # ---- 2) tần suất token (Zipf) ----
    cnt = res["train"][1]
    srt = np.sort(cnt[cnt > 0])[::-1]
    ax[1].loglog(np.arange(1, len(srt) + 1), srt)
    ax[1].set(xlabel="hạng token", ylabel="số lần xuất hiện", title="Tần suất token (log-log)")
    plt.tight_layout(); plt.savefig(os.path.join(a.out_dir, "eda_length_zipf.png"), dpi=150); plt.close()

    total = cnt.sum()
    stats["token_usage"] = {
        "vocab_used": int((cnt > 0).sum()), "vocab_size": VOCAB,
        "tokens_rarer_than_100": int(((cnt > 0) & (cnt < 100)).sum()),
        "top10_share_pct": float(srt[:10].sum() / total * 100), "top100_share_pct": float(srt[:100].sum() / total * 100),
        "top_token_ids": [int(i) for i in np.argsort(cnt)[::-1][:20]],
    }

    # ---- 3) tỉ lệ nén và token phổ biến (cần tokenizer) ----
    tok_path = os.path.join(a.data_dir, "tokenizer.json")
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)
        ids = [int(x) for x in np.asarray(res["train"][0][:a.decode_tokens])]
        text = tok.decode(ids, skip_special_tokens=True)
        stats["compression"] = {"chars_per_token": len(text) / max(1, len(ids)), "sample_tokens": len(ids)}
        stats["token_usage"]["top20_tokens"] = [tok.decode([i]) for i in stats["token_usage"]["top_token_ids"]]
    except Exception as e:
        stats["compression"] = f"bỏ qua (cần thư viện tokenizers và {tok_path}): {type(e).__name__}"

    # ---- 4) rò rỉ train/val: truyện trùng tiền tố ----
    htr = prefix_hashes(res["train"][0], res["train"][2], res["train"][3])
    hva = prefix_hashes(res["val"][0], res["val"][2], res["val"][3])
    in_train = np.isin(hva, htr)
    stats["leakage"] = {"prefix_tokens": PREFIX, "val_stories_checked": int(len(hva)),
                        "val_stories_prefix_in_train": int(in_train.sum()),
                        "pct": float(in_train.mean() * 100) if len(hva) else None,
                        "duplicate_prefixes_inside_train_pct": float((1 - len(np.unique(htr)) / max(1, len(htr))) * 100)}

    json.dump(stats, open(os.path.join(a.out_dir, "eda_stats.json"), "w"), indent=2, ensure_ascii=False)

    # ---- in bảng tóm tắt ----
    t, v = stats["train"], stats["val"]
    print(f"\n{'':28s}{'train':>14s}{'val':>14s}")
    print(f"{'số token':28s}{t['n_tokens']:>14,}{v['n_tokens']:>14,}")
    print(f"{'số truyện':28s}{t['n_stories']:>14,}{v['n_stories']:>14,}")
    print(f"{'token/truyện (trung bình)':28s}{t['tokens_per_story']['mean']:>14.1f}{v['tokens_per_story']['mean']:>14.1f}")
    print(f"{'token/truyện (p95)':28s}{t['tokens_per_story']['p95']:>14.0f}{v['tokens_per_story']['p95']:>14.0f}")
    print(f"{'% truyện dài hơn ctx':28s}{t['pct_stories_longer_than_ctx']:>13.1f}%{v['pct_stories_longer_than_ctx']:>13.1f}%")
    u = stats["token_usage"]
    print(f"\nvocab dùng: {u['vocab_used']}/{VOCAB} | token hiếm (<100 lần): {u['tokens_rarer_than_100']} | "
          f"top10 chiếm {u['top10_share_pct']:.1f}% | top100 chiếm {u['top100_share_pct']:.1f}%")
    print(f"nén: {stats['compression']}")
    print(f"rò rỉ (tiền tố {PREFIX} token): {stats['leakage']}")
    print(f"\nĐã lưu hình và eda_stats.json trong {a.out_dir}/")


if __name__ == "__main__":
    main()
