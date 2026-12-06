"""Appendix F FLOPs accounting for the GPT configurations in config.py."""
import argparse
import csv
import os
import sys

TEAM_A_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import SIZES, VOCAB, CTX, n_params


def appendix_f_forward_flops_per_sequence(d_model, n_layers, n_heads, seq_len,
                                          vocab_size, ffw_size):
    """Count forward FLOPs using the terms listed in Chinchilla Appendix F."""
    values = (d_model, n_layers, n_heads, seq_len, vocab_size, ffw_size)
    if any(value <= 0 for value in values):
        raise ValueError("all model and sequence dimensions must be positive")
    if d_model % n_heads:
        raise ValueError("d_model must be divisible by n_heads")

    projected_size = (d_model // n_heads) * n_heads
    embeddings = 2 * seq_len * vocab_size * d_model
    qkv = 2 * 3 * seq_len * d_model * projected_size
    key_query = 2 * seq_len * seq_len * projected_size
    softmax = 3 * n_heads * seq_len * seq_len
    attention_values = 2 * seq_len * seq_len * projected_size
    attention_output = 2 * seq_len * projected_size * d_model
    attention = qkv + key_query + softmax + attention_values + attention_output
    dense = 2 * seq_len * (d_model * ffw_size + d_model * ffw_size)
    logits = 2 * seq_len * d_model * vocab_size
    forward = embeddings + n_layers * (attention + dense) + logits
    return {
        "embeddings": embeddings,
        "attention": attention,
        "dense": dense,
        "logits": logits,
        "forward": forward,
    }


def flops_row(name, tokens=150_000_000):
    d, layers, heads = SIZES[name]
    n_total, _ = n_params(d, layers, VOCAB)
    terms = appendix_f_forward_flops_per_sequence(
        d_model=d, n_layers=layers, n_heads=heads, seq_len=CTX,
        vocab_size=VOCAB, ffw_size=4 * d)
    detailed_per_token = 3 * terms["forward"] / CTX
    approximate_per_token = 6 * n_total
    return {
        "model": name,
        "d_model": d,
        "layers": layers,
        "heads": heads,
        "key_size": d // heads,
        "ffw_size": 4 * d,
        "vocab_size": VOCAB,
        "N_total": n_total,
        "tokens": tokens,
        "forward_flops_per_sequence": terms["forward"],
        "training_flops_per_token_appendix_f": detailed_per_token,
        "training_flops_per_token_6ND": approximate_per_token,
        "appendix_f_over_6ND": detailed_per_token / approximate_per_token,
        "training_flops_appendix_f": detailed_per_token * tokens,
        "training_flops_6ND": approximate_per_token * tokens,
    }


def write_table(path, tokens):
    rows = [flops_row(name, tokens) for name in SIZES]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare detailed Appendix F FLOPs with 6ND.")
    parser.add_argument("--tokens", type=int, default=150_000_000,
                        help="token count used for total-FLOPs columns")
    parser.add_argument("--out", default=os.path.join(
        TEAM_A_ROOT, "reports", "a4_flops_table.csv"))
    args = parser.parse_args(argv)
    rows = write_table(args.out, args.tokens)
    print("model  N_total    Appendix-F/6ND  detailed FLOPs/token")
    for row in rows:
        print(f"{row['model']:>4}  {row['N_total']:>9,}  "
              f"{row['appendix_f_over_6ND']:.4f}          "
              f"{row['training_flops_per_token_appendix_f']:,.0f}")
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
