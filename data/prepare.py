"""A1: tải TinyStories, huấn luyện tokenizer BPE 4096, tokenize, lưu train.bin / val.bin (uint16) + meta.json.
Chạy từ thư mục gốc:  python data/prepare.py
Cần internet (Kaggle: bật Internet trong Settings của notebook).
Offline/thử nhanh:  python data/prepare.py --text_file my.txt --out_dir data/tiny_test   (mỗi dòng một truyện)"""
import argparse, hashlib, json, os
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

VOCAB, EOS = 4096, "<|endoftext|>"


def story_iter(args, split):
    if args.text_file:
        lines = [l.strip() for l in open(args.text_file, encoding="utf-8") if l.strip()]
        cut = max(1, int(0.99 * len(lines)))
        yield from (lines[:cut] if split == "train" else lines[cut:])
        return
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train" if split == "train" else "validation")
    for r in ds:
        yield r["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tinystories"))
    ap.add_argument("--text_file", default=None)
    ap.add_argument("--tok_stories", type=int, default=300_000, help="số truyện dùng để học tokenizer")
    ap.add_argument("--chunk", type=int, default=20_000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) tokenizer BPE cấp byte, vocab 4096
    tok_path = os.path.join(args.out_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=[EOS],
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
        def it():
            for i, s in enumerate(story_iter(args, "train")):
                if i >= args.tok_stories: break
                yield s
        tok.train_from_iterator(it(), trainer=trainer)
        tok.save(tok_path)
    tok = Tokenizer.from_file(tok_path)
    assert tok.token_to_id(EOS) == 0, "EOS phải có id 0"
    actual_vocab = tok.get_vocab_size()
    if actual_vocab != VOCAB:
        print(f"  INFO: tiny text corpus vocab={actual_vocab:,}; main tokenizer target={VOCAB:,}")

    # 2) tokenize, ghi thẳng ra file nhị phân uint16 (mỗi truyện kết thúc bằng EOS)
    counts = {}
    train_story_hashes = set()
    train_prefixes = set()
    val_full_duplicates = 0
    val_prefix_duplicates = 0
    val_story_count = 0
    for split in ("train", "val"):
        path, n, buf = os.path.join(args.out_dir, f"{split}.bin"), 0, []
        with open(path, "wb") as f:
            def flush():
                enc = tok.encode_batch(buf)
                arr = np.fromiter((t for e in enc for t in (e.ids + [0])), dtype=np.uint16)
                f.write(arr.tobytes())
                nonlocal val_full_duplicates, val_prefix_duplicates, val_story_count
                for story, encoding in zip(buf, enc):
                    story_hash = hashlib.sha256(story.encode("utf-8")).hexdigest()
                    prefix = tuple(encoding.ids[:32])
                    if split == "train":
                        train_story_hashes.add(story_hash)
                        train_prefixes.add(prefix)
                    else:
                        val_story_count += 1
                        val_full_duplicates += story_hash in train_story_hashes
                        val_prefix_duplicates += bool(prefix) and prefix in train_prefixes
                return len(arr)
            for s in story_iter(args, split):
                buf.append(s)
                if len(buf) >= args.chunk:
                    n += flush(); buf.clear(); print(f"  {split}: {n:,} token", flush=True)
            if buf: n += flush(); buf.clear()
        counts[split] = n
        print(f"{split}: {n:,} token -> {path}")
    json.dump({
        "vocab": VOCAB,
        "n_train_tokens": counts["train"],
        "n_val_tokens": counts["val"],
        "holdout": {
            "split": "official validation" if not args.text_file else "offline text-file 1% tail",
            "stories_checked": val_story_count,
            "full_story_duplicates_in_train": val_full_duplicates,
            "prefix32_duplicates_in_train": val_prefix_duplicates,
            "full_story_duplicate_rate": val_full_duplicates / max(val_story_count, 1),
            "prefix32_duplicate_rate": val_prefix_duplicates / max(val_story_count, 1),
        },
    }, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=2)

    # 3) kiểm tra từng run trong lưới có dưới 1 epoch không
    import sys
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(project_root, "team_a", "src"))
    from config import PLAN, run_spec
    print("\nKiểm tra dưới 1 epoch (D / số token train):")
    for C, names in PLAN.items():
        for nm in names:
            sp = run_spec(C, nm); ep = sp["D_tokens"] / counts["train"]
            print(f"  {sp['run_id']:12s} D={sp['D_tokens'] / 1e6:7.1f}M  epochs={ep:.2f} {'OK' if ep < 1 else '<-- VƯỢT 1 EPOCH, BỎ/ĐỔI RUN NÀY'}")


if __name__ == "__main__":
    main()
