"""Streamlit demo for comparing TinyStories text continuations."""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

EXTENSION_DIR = Path(__file__).resolve().parent
if str(EXTENSION_DIR) not in sys.path:
    sys.path.insert(0, str(EXTENSION_DIR))
GENERATION_CACHE_PATH = EXTENSION_DIR / "cache" / "last_generation.json"
BUDGET = 1e15
DISPLAY_ROLES = ("small", "paper", "large")
ROLE_LABELS = {
    "small": "Mô hình nhỏ",
    "paper": "Mô hình trung bình",
    "large": "Mô hình lớn",
}
MAX_NEW_CANDIDATES = (120, 80, 60, 40, 20)
GENERATION_SEED = 0
TEMPERATURE = 0.8
TOP_K = 40

import dashboard_logic as logic
import demo_logic
from demo_logic import fmt_vi


@st.cache_resource
def cached_model(checkpoint_path: str):
    return logic.load_model(checkpoint_path, device="cpu")


@st.cache_resource
def cached_tokenizer():
    return logic.load_tokenizer()


def load_saved_generation() -> dict[str, Any] | None:
    try:
        return demo_logic.load_generation_snapshot(GENERATION_CACHE_PATH)
    except (OSError, ValueError) as error:
        st.error(f"Không đọc được kết quả đã lưu: {error}")
        return None


st.set_page_config(
    page_title="Chinchilla · Demo viết tiếp",
    page_icon="📚",
    layout="wide",
)
st.markdown(
    """
    <style>
    .stApp { background: #fff; }
    h1, h2, h3 { color: #17365d; }
    [data-testid="stMetricValue"] { color: #17365d; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Demo mô hình viết tiếp câu chuyện")
st.caption(
    "Nhập câu mở đầu bằng tiếng Anh để xem phần tiếp theo do từng mô hình sinh ra."
)

roles = logic.pick_roles(BUDGET, seed=0)
cards = st.columns(3)
available_roles: list[str] = []
for column, role in zip(cards, DISPLAY_ROLES):
    record = roles[role]
    with column, st.container(border=True):
        if record is None:
            st.subheader(ROLE_LABELS[role])
            st.caption("Checkpoint chưa có.")
            continue
        available_roles.append(role)
        st.subheader(str(record["model"]))
        st.caption(ROLE_LABELS[role])
        st.metric("Loss validation", fmt_vi(record["eval_loss"], nd=4))
        st.caption(
            f"N = {fmt_vi(record['N'], nd=0)} tham số"
            f" · D = {fmt_vi(record['D'], nd=0)} token"
        )

saved_generation = load_saved_generation()


def use_saved_generation(snapshot: dict[str, Any] | None) -> None:
    if snapshot is None:
        return
    st.session_state["demo_prompt"] = snapshot["prompt"]
    st.session_state["demo_generation"] = snapshot
    st.session_state["demo_generation_from_cache"] = True


if "demo_prompt" not in st.session_state:
    st.session_state["demo_prompt"] = "Once upon a time, a little girl found"
prompt = st.text_input("Câu mở đầu", key="demo_prompt")

generate = st.button(
    "Viết tiếp câu chuyện",
    type="primary",
    disabled=not prompt.strip() or not available_roles,
)
if generate:
    try:
        tokenizer = cached_tokenizer()
        models: dict[str, Any] = {}
        with st.spinner("Đang chuẩn bị mô hình..."):
            for role in available_roles:
                record = roles[role]
                models[role] = cached_model(str(record["checkpoint"]))

        generation: dict[str, Any] | None = None
        total_seconds = 0.0
        for max_new in MAX_NEW_CANDIDATES:
            started = time.perf_counter()
            stories: dict[str, str] = {}
            for role in available_roles:
                trace = logic.generate_trace(
                    models[role],
                    tokenizer,
                    prompt,
                    GENERATION_SEED,
                    TEMPERATURE,
                    TOP_K,
                    max_new,
                    False,
                )
                stories[role] = trace[-1]["generated_text"] if trace else ""
            elapsed = time.perf_counter() - started
            total_seconds += elapsed
            generation = {
                "prompt": prompt,
                "stories": stories,
                "max_new": max_new,
                "elapsed_seconds": elapsed,
                "total_seconds": total_seconds,
                "temperature": TEMPERATURE,
                "top_k": TOP_K,
                "seed": GENERATION_SEED,
                "created_at": datetime.now().astimezone().isoformat(
                    timespec="seconds"
                ),
            }
            if elapsed < 20 or max_new == MAX_NEW_CANDIDATES[-1]:
                break

        if generation is not None:
            st.session_state["demo_generation"] = generation
            st.session_state["demo_generation_from_cache"] = False
            try:
                demo_logic.save_generation_snapshot(
                    GENERATION_CACHE_PATH, generation
                )
            except OSError as error:
                st.warning(f"Kết quả vẫn hiển thị nhưng chưa lưu được: {error}")
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
        st.error(f"Không thể sinh văn bản: {error}")

st.button(
    "Dùng kết quả đã lưu",
    disabled=saved_generation is None,
    key="use_saved_generation",
    on_click=use_saved_generation,
    args=(saved_generation,),
)

generation = st.session_state.get("demo_generation")
if generation and generation.get("prompt") == prompt:
    st.caption(
        f"{fmt_vi(generation['max_new'], nd=0)} token tối đa"
        f" · {fmt_vi(generation['elapsed_seconds'], nd=2)} giây"
    )
    if st.session_state.get("demo_generation_from_cache"):
        st.caption(
            f"Kết quả đã lưu lúc "
            f"{generation.get('created_at', 'không rõ thời điểm')}."
        )
    outputs = st.columns(len(DISPLAY_ROLES))
    for column, role in zip(outputs, DISPLAY_ROLES):
        with column, st.container(border=True):
            record = roles[role]
            st.subheader(str(record["model"]) if record else ROLE_LABELS[role])
            story = generation["stories"].get(role, "")
            if story:
                st.write(story)
            else:
                st.caption("Không có phần tiếp theo cho mô hình này.")
