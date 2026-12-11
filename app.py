"""Compare TinyStories GPT checkpoints under the same compute budget."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "tinystories"
TEAM_A_SRC = ROOT / "team_a" / "src"
if str(TEAM_A_SRC) not in sys.path:
    sys.path.insert(0, str(TEAM_A_SRC))

from model import GPT


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def available_runs() -> list[dict]:
    records = []
    for checkpoint in sorted(MODELS_DIR.glob("C*.pt")):
        result_path = RESULTS_DIR / f"{checkpoint.stem}.json"
        if not result_path.exists():
            continue
        result = _read_json(result_path)
        if result.get("status") != "completed":
            continue
        records.append({
            "checkpoint": str(checkpoint),
            "run_id": result["run_id"],
            "model": result["model"]["name"],
            "N_total": int(result["model"]["N_total"]),
            "D_tokens": int(result["compute"]["D_tokens"]),
            "C_target": float(result["compute"]["C_target"]),
            "eval_loss": float(result["results"]["final_eval_loss"]),
            "seed": int(result["runtime"]["seed"]),
        })
    return records


@st.cache_resource
def load_gpt(checkpoint_path: str, device_name: str):
    device = torch.device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = GPT(config["d"], config["L"], config["H"],
                vocab=config["vocab"], ctx=config["ctx"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


@st.cache_resource
def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def generate_text(record: dict, tokenizer: Tokenizer, prompt: str,
                  max_new_tokens: int, temperature: float, top_k: int,
                  device_name: str) -> str:
    encoded = tokenizer.encode(prompt).ids
    if not encoded:
        raise ValueError("Prompt must produce at least one token.")
    model = load_gpt(record["checkpoint"], device_name)
    if len(encoded) > model.ctx:
        encoded = encoded[-model.ctx:]
    torch.manual_seed(0)
    if device_name == "cuda":
        torch.cuda.manual_seed_all(0)
    tokens = torch.tensor([encoded], dtype=torch.long, device=device_name)
    with torch.inference_mode():
        generated = model.generate(
            tokens,
            max_new=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )[0].tolist()
    return tokenizer.decode(generated)


def load_iso_profile(budget: float) -> dict | None:
    profile_path = ROOT / "analysis" / "outputs" / "isoflop_total_eval_real.json"
    if not profile_path.exists():
        return None
    profiles = _read_json(profile_path)
    return next(
        (profile for profile in profiles
         if profile.get("status") == "ok"
         and abs(float(profile["C"]) - budget) / budget < 1e-8),
        None,
    )


st.set_page_config(page_title="Chinchilla model lab", layout="wide")
st.title("Thử nghiệm sinh văn bản: phân bổ compute kiểu Chinchilla")
st.caption(
    "So sánh các checkpoint đã train ở cùng ngân sách FLOPs. Mô hình được train "
    "trên TinyStories để viết tiếp truyện; đây không phải chatbot hỏi–đáp."
)

prompt = st.text_area(
    "Nhập câu mở đầu để các mô hình viết tiếp",
    value="Once upon a time, a little fox found a mysterious key.",
    height=100,
)

records = available_runs()
if not records:
    st.warning(
        "Chưa tìm thấy cặp checkpoint và run JSON hoàn chỉnh. "
        "Hãy train mô hình và chạy analysis/load_results.py."
    )
    st.stop()

budgets = sorted({record["C_target"] for record in records})
budget = st.selectbox(
    "Ngân sách compute chung",
    budgets,
    format_func=lambda value: f"{value:.0e} FLOPs (6ND)",
)
budget_records = [record for record in records if record["C_target"] == budget]
common_seeds = sorted({
    seed for seed in {record["seed"] for record in budget_records}
    if {record["model"] for record in budget_records if record["seed"] == seed}
})
seed = st.selectbox("Seed", common_seeds)
seed_records = sorted(
    [record for record in budget_records if record["seed"] == seed],
    key=lambda record: record["N_total"],
)
labels = {
    f"{record['model']} — {record['N_total']:,} tham số — "
    f"eval loss {record['eval_loss']:.3f}": record
    for record in seed_records
}
selected_labels = st.multiselect(
    "Chọn mô hình cùng ngân sách để so sánh",
    list(labels),
    default=list(labels)[:min(4, len(labels))],
)

profile = load_iso_profile(budget)
if profile:
    st.info(
        f"IsoFLOP tham chiếu (fit trên loss validation): "
        f"N_opt ≈ {profile['N_opt']:,.0f}, D_opt ≈ {profile['D_opt']:,.0f} token. "
        "Fit tham chiếu dùng lưới 24 run gốc (seed 0); đây là ước lượng thực nghiệm, "
        "không phải chân lý tuyệt đối."
    )
else:
    st.info("Chưa có IsoFLOP fit cho ngân sách này; so sánh hiện chỉ mang tính mô tả.")

max_new = st.slider("Số token sinh thêm", 16, 160, 64, step=16)
temperature = st.slider("Temperature", 0.1, 1.2, 0.8, step=0.1)
top_k = st.slider("Top-k", 0, 100, 40, step=5)

if st.button("Sinh và so sánh", type="primary"):
    if not prompt.strip():
        st.error("Hãy nhập câu mở đầu trước.")
    elif not selected_labels:
        st.error("Hãy chọn ít nhất một mô hình.")
    elif not (DATA_DIR / "tokenizer.json").exists():
        st.error(f"Không tìm thấy tokenizer: {DATA_DIR / 'tokenizer.json'}")
    else:
        tokenizer = load_tokenizer(str(DATA_DIR / "tokenizer.json"))
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        columns = st.columns(len(selected_labels))
        for column, label in zip(columns, selected_labels):
            record = labels[label]
            with column:
                st.subheader(label)
                st.write(f"Tokens train: {record['D_tokens']:,}")
                if profile:
                    st.write(
                        f"Khoảng cách N tới N_opt: "
                        f"{abs(record['N_total'] - profile['N_opt']) / profile['N_opt']:.1%}"
                    )
                st.write(generate_text(
                    record, tokenizer, prompt, max_new,
                    temperature, top_k, device_name,
                ))

st.subheader("Kết quả định lượng ở ngân sách đã chọn")
st.dataframe(pd.DataFrame(seed_records)[[
    "run_id", "model", "N_total", "D_tokens", "eval_loss", "seed",
]], width="stretch", hide_index=True)
st.caption(
    "Đánh giá tuân thủ compute-optimal nên dựa trên loss validation và vị trí "
    "so với IsoFLOP allocation. Một mẫu văn bản ngắn không đủ để kết luận mô "
    "hình nào tốt hơn; các checkpoint cũng chưa được instruction-tune."
)
