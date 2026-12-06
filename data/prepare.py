"""A1: tải TinyStories, huấn luyện tokenizer BPE 4096, tokenize, lưu train.bin / val.bin (uint16) + meta.json.
Chạy từ thư mục gốc:  python team_a/data/prepare.py
Cần internet (Kaggle: bật Internet trong Settings của notebook).
Offline/thử nhanh:  python team_a/data/prepare.py --text_file my.txt --out_dir team_a/data/tiny_test   (mỗi dòng một truyện)"""
import argparse, json, os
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
    assert tok.token_to_id(EOS) == 0 and tok.get_vocab_size() == VOCAB, "EOS phải có id 0, vocab phải là 4096"

    # 2) tokenize, ghi thẳng ra file nhị phân uint16 (mỗi truyện kết thúc bằng EOS)
    counts = {}
    for split in ("train", "val"):
        path, n, buf = os.path.join(args.out_dir, f"{split}.bin"), 0, []
        with open(path, "wb") as f:
            def flush():
                enc = tok.encode_batch(buf)
                arr = np.fromiter((t for e in enc for t in (e.ids + [0])), dtype=np.uint16)
                f.write(arr.tobytes()); return len(arr)
            for s in story_iter(args, split):
                buf.append(s)
                if len(buf) >= args.chunk:
                    n += flush(); buf.clear(); print(f"  {split}: {n:,} token", flush=True)
            if buf: n += flush(); buf.clear()
        counts[split] = n
        print(f"{split}: {n:,} token -> {path}")
    json.dump({"vocab": VOCAB, "n_train_tokens": counts["train"], "n_val_tokens": counts["val"]},
              open(os.path.join(args.out_dir, "meta.json"), "w"), indent=2)

    # 3) kiểm tra từng run trong lưới có dưới 1 epoch không
    import sys
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(project_root, "src"))
    from config import PLAN, run_spec
    print("\nKiểm tra dưới 1 epoch (D / số token train):")
    for C, names in PLAN.items():
        for nm in names:
            sp = run_spec(C, nm); ep = sp["D_tokens"] / counts["train"]
            print(f"  {sp['run_id']:12s} D={sp['D_tokens'] / 1e6:7.1f}M  epochs={ep:.2f} {'OK' if ep < 1 else '<-- VƯỢT 1 EPOCH, BỎ/ĐỔI RUN NÀY'}")


if __name__ == "__main__":
    main()
