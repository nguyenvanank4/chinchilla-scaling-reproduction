"""Beginner-friendly Streamlit demo of compute allocation and next-token GPTs."""
from __future__ import annotations

import json
import html
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = Path(__file__).resolve().parent
if str(EXTENSION_DIR) not in sys.path:
    sys.path.insert(0, str(EXTENSION_DIR))

import dashboard_logic as logic
import demo_logic
from demo_logic import build_conclusion, fmt_vi


@st.cache_resource
def cached_model(checkpoint_path: str, device_name: str):
    return logic.load_model(checkpoint_path, device_name)


@st.cache_resource
def cached_tokenizer():
    return logic.load_tokenizer()


@st.cache_data
def cached_eval_payload(path: str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data
def cached_token_frequencies(path: str) -> np.ndarray:
    return logic._load_tokenizer_frequencies(Path(path))


@st.cache_data
def cached_repo_json(path: str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data
def cached_repo_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


st.set_page_config(
    page_title="Chinchilla — cùng compute, chia thế nào?",
    page_icon="📚",
    layout="wide",
)
st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-size: 19px !important; color: #101820 !important; }
    h1 { font-size: 2.25rem !important; color: #071d49 !important; }
    h2 { font-size: 1.75rem !important; color: #071d49 !important; }
    h3 { font-size: 1.3rem !important; color: #071d49 !important; }
    .stApp { background-color: #ffffff; }
    [data-testid="stMetricValue"] { font-size: 1.6rem !important; color: #071d49 !important; }
    .callout { background: #eef4ff; border-left: 6px solid #174ea6; padding: 14px; border-radius: 5px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Tái hiện Chinchilla: huấn luyện mô hình thế nào cho hợp lý?")
st.markdown(
    """
    <div class="callout">
    Mỗi mô hình dưới đây chỉ làm một việc: đoán token tiếp theo. Chúng được
    huấn luyện trên truyện thiếu nhi TinyStories, nên hãy nhập vài từ tiếng Anh
    để mở đầu một câu chuyện — đây không phải chatbot hỏi đáp.
    </div>
    """,
    unsafe_allow_html=True,
)

ANALYSIS_OUTPUTS = ROOT / "analysis" / "outputs"
RESULTS_DIR = ROOT / "results"
TEAM_RESULTS = ROOT / "team_a" / "results"
CORE_RUNS_PATH = ANALYSIS_OUTPUTS / "run_summary.csv"
COVERAGE_PATH = ANALYSIS_OUTPUTS / "run_coverage.json"
ISO_EVAL_PATH = ANALYSIS_OUTPUTS / "isoflop_total_eval_real.json"
SCALING_EVAL_PATH = ANALYSIS_OUTPUTS / "scaling_exponents_real.json"
PAPER_REPLICATION_PATH = RESULTS_DIR / "L0_paper_replication.json"
THREE_SOURCE_PATH = RESULTS_DIR / "comparison_3_sources.json"
HALF_EVAL_PATH = ANALYSIS_OUTPUTS / "budget_half_sensitivity_eval_real.json"
HALF_TRAIN_PATH = ANALYSIS_OUTPUTS / "budget_half_sensitivity_train_real.json"
SENSITIVITY_PLAN_PATH = TEAM_RESULTS / "sensitivity" / "sensitivity_plan.csv"
A7_COMPARISON_PATH = TEAM_RESULTS / "ablation" / "comparison.csv"
DATA_META_PATH = ROOT / "data" / "tinystories" / "meta.json"

core_runs = cached_repo_csv(str(CORE_RUNS_PATH)) if CORE_RUNS_PATH.is_file() else pd.DataFrame()
coverage_data = cached_repo_json(str(COVERAGE_PATH)) if COVERAGE_PATH.is_file() else {}
iso_profiles = logic._load_iso_profiles()
scaling_data = cached_repo_json(str(SCALING_EVAL_PATH)) if SCALING_EVAL_PATH.is_file() else {}
paper_replication = (
    cached_repo_json(str(PAPER_REPLICATION_PATH))
    if PAPER_REPLICATION_PATH.is_file() else {}
)
three_source_data = (
    cached_repo_json(str(THREE_SOURCE_PATH))
    if THREE_SOURCE_PATH.is_file() else {}
)
half_eval_data = (
    cached_repo_json(str(HALF_EVAL_PATH)) if HALF_EVAL_PATH.is_file() else {}
)
half_train_data = (
    cached_repo_json(str(HALF_TRAIN_PATH)) if HALF_TRAIN_PATH.is_file() else {}
)
data_meta = cached_repo_json(str(DATA_META_PATH)) if DATA_META_PATH.is_file() else {}
repo_runs = logic.find_completed_runs()
a7_paths = sorted((TEAM_RESULTS / "ablation").glob("A7*.json"))
a7_runs = [cached_repo_json(str(path)) for path in a7_paths]
a7_comparison = (
    cached_repo_csv(str(A7_COMPARISON_PATH))
    if A7_COMPARISON_PATH.is_file() else pd.DataFrame()
)
sensitivity_plan = (
    cached_repo_csv(str(SENSITIVITY_PLAN_PATH))
    if SENSITIVITY_PLAN_PATH.is_file() else pd.DataFrame()
)


BUDGET = 1e15
GENERATION_CACHE_PATH = EXTENSION_DIR / "cache" / "last_generation.json"


def render_main_story_tab() -> None:
    records = logic.find_completed_runs(BUDGET)
    roles = logic.pick_roles(BUDGET, seed=0)
    profile = logic.iso_profile(BUDGET)

    st.header("Cùng compute, nên tăng mô hình hay tăng dữ liệu?")
    st.caption(
        f"Lát cắt cố định tại C = {fmt_vi(BUDGET, nd=0)} FLOPs; "
        "vai được chọn từ log và checkpoint thật ở seed 0."
    )
    cards = st.columns(3)
    for column, role in zip(cards, logic.ROLE_KEYS):
        record = roles[role]
        with column, st.container(border=True):
            st.subheader(logic.ROLE_NAMES[role])
            if record is None:
                st.warning(logic.missing_role_reason(BUDGET, role, seed=0))
                continue
            st.caption(
                f"{record['run_id']} · seed {fmt_vi(record['seed'], nd=0)}"
            )
            metrics = st.columns(2)
            metrics[0].metric("N (tham số)", fmt_vi(record["N"], nd=0))
            metrics[1].metric("D (token)", fmt_vi(record["D"], nd=0))
            metrics[0].metric("D/N", fmt_vi(record["D"] / record["N"], nd=2))
            metrics[1].metric(
                "Eval loss",
                fmt_vi(record["eval_loss"], nd=4),
            )
            actual_compute = record.get("C_flops_6ND")
            metrics[0].metric(
                "C thực tế (6ND)",
                fmt_vi(actual_compute, nd=0)
                if actual_compute and actual_compute > 0
                else "Không ghi trong log",
            )

    if profile:
        st.caption(f"N_opt theo IsoFLOP: {fmt_vi(profile['N_opt'], nd=0)} tham số.")
    if not records:
        st.warning("Không có log hoàn tất cho ngân sách này.")
        return

    selected = {
        roles[role]["run_id"]: role
        for role in logic.ROLE_KEYS
        if roles[role] is not None
    }
    rows = [
        {
            "N": row["N"],
            "loss": row["eval_loss"],
            "N hiển thị": fmt_vi(row["N"], nd=0),
            "Loss hiển thị": fmt_vi(row["eval_loss"], nd=4),
            "run_id": row["run_id"],
            "model": row["model"],
            "seed": fmt_vi(row["seed"], nd=0),
            "vai": selected.get(row["run_id"], row["model"]),
        }
        for row in records
        if row["N"] > 0
    ]
    points = pd.DataFrame(rows)
    mean_rows = (
        points.groupby("model", as_index=False)
        .agg(N=("N", "mean"), loss=("loss", "mean"), seed_count=("run_id", "count"))
    )
    mean_rows = mean_rows[mean_rows["seed_count"] > 1].copy()
    mean_rows["N hiển thị"] = mean_rows["N"].map(lambda value: fmt_vi(value, nd=0))
    mean_rows["Loss trung bình"] = mean_rows["loss"].map(
        lambda value: fmt_vi(value, nd=4)
    )

    x_axis = alt.Axis(
        title="Số tham số N (thang log)",
        labelExpr="replace(format(datum.value, ',.0f'), ',', '.')",
    )
    y_axis = alt.Axis(
        title="Eval loss",
        labelExpr="replace(format(datum.value, '.4f'), '.', ',')",
    )
    base = alt.Chart(points).encode(
        x=alt.X("N:Q", scale=alt.Scale(type="log"), axis=x_axis),
        y=alt.Y("loss:Q", axis=y_axis),
        color=alt.Color("vai:N", title="Vai / mô hình"),
        tooltip=[
            alt.Tooltip("run_id:N", title="Run"),
            alt.Tooltip("seed:N", title="Seed"),
            alt.Tooltip("N hiển thị:N", title="N"),
            alt.Tooltip("Loss hiển thị:N", title="Eval loss"),
        ],
    )
    layers = [base.mark_circle(size=100, opacity=0.78)]
    if not mean_rows.empty:
        layers.append(
            alt.Chart(mean_rows).mark_point(
                shape="diamond", size=220, filled=True, color="#111111"
            ).encode(
                x=alt.X("N:Q", scale=alt.Scale(type="log")),
                y=alt.Y("loss:Q"),
                tooltip=[
                    alt.Tooltip("model:N", title="Mô hình"),
                    alt.Tooltip("seed_count:Q", title="Số seed"),
                    alt.Tooltip("N hiển thị:N", title="N trung bình"),
                    alt.Tooltip("Loss trung bình:N", title="Eval loss trung bình"),
                ],
            )
        )
    role_rows = points[points["run_id"].isin(selected)]
    if not role_rows.empty:
        layers.append(
            alt.Chart(role_rows).mark_text(
                align="left", dx=8, dy=-8, fontSize=12
            ).encode(
                x=alt.X("N:Q", scale=alt.Scale(type="log")),
                y=alt.Y("loss:Q"),
                text=alt.Text("vai:N"),
            )
        )
    if profile:
        layers.append(
            alt.Chart(pd.DataFrame([{"N": float(profile["N_opt"])}]))
            .mark_rule(color="#d62728", strokeDash=[4, 3], strokeWidth=2)
            .encode(x=alt.X("N:Q", scale=alt.Scale(type="log")))
        )
    st.subheader("Eval loss theo số tham số — mọi run ở cùng ngân sách")
    st.altair_chart(
        alt.layer(*layers).properties(
            height=390,
            title=f"Log kết quả tại C = {fmt_vi(BUDGET, nd=0)} FLOPs",
        ).interactive(),
        width="stretch",
    )
    st.caption(
        "Mỗi chấm là một run thật; hình thoi là trung bình khi một mô hình có "
        "nhiều seed; vạch đỏ là N_opt fit từ validation."
    )

    st.subheader("Viết tiếp cùng một câu")

    def use_saved_generation() -> None:
        try:
            snapshot = demo_logic.load_generation_snapshot(GENERATION_CACHE_PATH)
        except (OSError, ValueError) as error:
            st.session_state["saved_generation_error"] = str(error)
            return
        if snapshot is not None:
            st.session_state["main_prompt"] = snapshot["prompt"]
            st.session_state["main_generation"] = snapshot
            st.session_state["main_generation_from_cache"] = True
            st.session_state.pop("main_guess", None)
            st.session_state.pop("main_reveal_names", None)

    prompt = st.text_input(
        "Câu mở đầu",
        key="main_prompt",
        placeholder="Ví dụ: Once upon a time, a little girl found",
    )
    generation_seed = 0
    temperature = 0.8
    top_k = 40
    st.caption(
        f"Cùng seed {fmt_vi(generation_seed, nd=0)}, temperature "
        f"{fmt_vi(temperature, nd=1)}, top-k {fmt_vi(top_k, nd=0)} cho cả ba vai."
    )

    tokenizer = None
    try:
        tokenizer = cached_tokenizer()
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Không nạp được tokenizer: {error}")

    models: dict[str, Any] = {}
    with st.spinner("Nạp checkpoint trên CPU..."):
        for role in logic.ROLE_KEYS:
            record = roles[role]
            if record is None:
                continue
            try:
                models[role] = cached_model(str(record["checkpoint"]), "cpu")
            except (FileNotFoundError, ValueError, RuntimeError) as error:
                st.error(f"Không nạp được {record['run_id']} trên CPU: {error}")

    if st.session_state.get("main_guess_prompt") != prompt:
        st.session_state.pop("main_guess", None)
        st.session_state.pop("main_reveal_names", None)
        st.session_state["main_guess_prompt"] = prompt
    quiz_roles = [role for role in logic.ROLE_KEYS if roles[role] is not None]
    blind_labels = (
        demo_logic.blind_role_labels(prompt, quiz_roles)
        if len(quiz_roles) == 3 else {}
    )
    with st.expander("6F · Đoán trước", expanded=False):
        st.subheader("Đoán trước")
        st.caption(
            "Trong ba vai đang so sánh, bạn đoán mô hình nào có eval loss thấp nhất? "
            "Chọn A, B hoặc C; lựa chọn được xáo trộn theo câu nhập."
        )
        if len(blind_labels) == 3:
            guess_columns = st.columns(3)
            for column, label in zip(guess_columns, ("A", "B", "C")):
                if column.button(
                    f"Chọn {label}",
                    key=f"main_guess_{label}",
                    disabled=not prompt.strip(),
                ):
                    st.session_state["main_guess"] = {
                        "prompt": prompt,
                        "label": label,
                    }
        else:
            st.info("Cần đủ ba checkpoint ở đúng ngân sách để bật phần đoán trước.")

    if st.button("Viết tiếp ba truyện", type="primary", key="main_generate"):
        if tokenizer is None:
            st.error("Thiếu tokenizer; không thể sinh truyện.")
        elif not prompt.strip():
            st.warning("Nhập câu mở đầu trước khi sinh.")
        elif not models:
            st.warning("Không có checkpoint nào tải được để sinh truyện.")
        else:
            generation = None
            elapsed_total = 0.0
            for candidate_max_new in (120, 80, 60, 40, 20):
                started = time.perf_counter()
                generated: dict[str, str] = {}
                try:
                    for role in logic.ROLE_KEYS:
                        if role not in models:
                            continue
                        trace = logic.generate_trace(
                            models[role],
                            tokenizer,
                            prompt,
                            generation_seed,
                            temperature,
                            top_k,
                            candidate_max_new,
                            False,
                        )
                        generated[role] = (
                            trace[-1]["generated_text"] if trace else ""
                        )
                except (ValueError, RuntimeError) as error:
                    st.error(f"Không thể sinh truyện: {error}")
                    break
                elapsed = time.perf_counter() - started
                elapsed_total += elapsed
                generation = {
                    "prompt": prompt,
                    "stories": generated,
                    "max_new": candidate_max_new,
                    "elapsed_seconds": elapsed,
                    "total_seconds": elapsed_total,
                    "temperature": temperature,
                    "top_k": top_k,
                    "seed": generation_seed,
                }
                if elapsed < 20 or candidate_max_new == 20:
                    break

            if generation is not None:
                generation["created_at"] = datetime.now().astimezone().isoformat(
                    timespec="seconds"
                )
                try:
                    demo_logic.save_generation_snapshot(
                        GENERATION_CACHE_PATH, generation
                    )
                except OSError as error:
                    st.error(f"Không lưu được kết quả sinh truyện: {error}")
                else:
                    st.session_state["main_generation"] = generation
                    st.session_state["main_generation_from_cache"] = False
                    st.session_state.pop("main_reveal_names", None)

    generation = st.session_state.get("main_generation")
    if generation and generation["prompt"] == prompt:
        if generation["elapsed_seconds"] >= 20:
            st.warning(
                f"CPU vẫn mất {fmt_vi(generation['elapsed_seconds'], nd=2)} giây "
                f"ở mức {fmt_vi(generation['max_new'], nd=0)} token; hiển thị "
                "kết quả nhưng lần demo sau nên dùng CPU nhanh hơn."
            )
        st.info(
            f"Số token tối đa: {fmt_vi(generation['max_new'], nd=0)}; "
            f"thời gian lần sinh cuối: "
            f"{fmt_vi(generation['elapsed_seconds'], nd=2)} giây; "
            f"tổng thời gian gồm các lần tự giảm: "
            f"{fmt_vi(generation['total_seconds'], nd=2)} giây."
        )
        if st.session_state.get("main_generation_from_cache"):
            st.caption(
                f"Kết quả lưu sẵn lúc {generation.get('created_at', 'không ghi thời điểm')}."
            )

    with st.expander("6F · Truyện ẩn danh và bản dự phòng", expanded=False):
        try:
            saved_generation = demo_logic.load_generation_snapshot(
                GENERATION_CACHE_PATH
            )
        except (OSError, ValueError) as error:
            saved_generation = None
            st.error(f"Không đọc được kết quả lưu sẵn: {error}")
        if "saved_generation_error" in st.session_state:
            st.error(
                f"Không đọc được kết quả lưu sẵn: "
                f"{st.session_state.pop('saved_generation_error')}"
            )
        st.button(
            "Dùng kết quả lưu sẵn",
            key="use_saved_generation",
            disabled=saved_generation is None,
            on_click=use_saved_generation,
        )
        if st.session_state.get("main_generation_from_cache") and generation:
            st.caption(
                f"Kết quả lưu sẵn lúc "
                f"{generation.get('created_at', 'không ghi thời điểm')}."
            )
        guess = st.session_state.get("main_guess")
        if len(blind_labels) == 3 and guess and guess.get("prompt") == prompt:
            best_role = min(
                quiz_roles,
                key=lambda role: roles[role]["eval_loss"],
            )
            answer_label = next(
                label for label, role in blind_labels.items()
                if role == best_role
            )
            if guess["label"] == answer_label:
                st.success(
                    f"Đúng: {answer_label} là vai có eval loss thấp nhất trong ba "
                    f"vai ({roles[best_role]['model']}, "
                    f"{fmt_vi(roles[best_role]['eval_loss'], nd=4)})."
                )
            else:
                st.info(
                    f"Đáp án là {answer_label}: {roles[best_role]['model']} có "
                    f"eval loss {fmt_vi(roles[best_role]['eval_loss'], nd=4)}."
                )
            if generation and generation["prompt"] == prompt:
                story_columns = st.columns(3)
                for column, label in zip(story_columns, ("A", "B", "C")):
                    role = blind_labels[label]
                    with column, st.container(border=True):
                        st.subheader(f"Mô hình {label}")
                        if not generation["stories"].get(role):
                            st.info("Không sinh được token tiếp theo.")
                        else:
                            st.text(generation["stories"][role])
                        if st.session_state.get("main_reveal_names"):
                            record = roles[role]
                            st.caption(
                                f"{record['run_id']} · N "
                                f"{fmt_vi(record['N'], nd=0)} · loss "
                                f"{fmt_vi(record['eval_loss'], nd=4)}"
                            )
                if st.button("Lộ tên mô hình", key="reveal_main_model_names"):
                    st.session_state["main_reveal_names"] = True
                    st.rerun()
                st.caption("Truyện chỉ minh họa; kết luận dựa trên loss.")
            else:
                st.info("Đáp án đã mở; sinh truyện để xem ba phần viết tiếp A/B/C.")

    st.subheader("Tỷ lệ thắng trên 200 truyện holdout")
    st.caption(
        "Một truyện là thắng khi loss của vai gần N_opt thấp hơn nghiêm ngặt "
        "loss vai so sánh. D2 chấm 48 token sau prompt 16 token."
    )
    eval_payload = (
        cached_eval_payload(str(logic.EVAL_CACHE_PATH))
        if logic.EVAL_CACHE_PATH.is_file()
        else None
    )
    d2_vectors: dict[str, list[float]] = {}
    if eval_payload is not None:
        d2_vectors.update(
            logic.load_cached_eval_metrics(
                [roles[role] for role in logic.ROLE_KEYS if roles[role] is not None],
                eval_payload,
            )
        )
    d2_vectors.update(st.session_state.get("main_d2_vectors", {}))
    expected_ids = [
        roles[role]["run_id"]
        for role in logic.ROLE_KEYS
        if roles[role] is not None
    ]
    d2_ready = len(expected_ids) == 3 and all(
        len(d2_vectors.get(run_id, [])) == 200 for run_id in expected_ids
    )
    if eval_payload is None:
        st.info("Thiếu cache eval_200.json; chưa có D2 để hiển thị.")
    elif not d2_ready:
        if st.button("Tính D2", key="main_calculate_d2"):
            evaluation_records = [
                roles[role] for role in logic.ROLE_KEYS if roles[role] is not None
            ]
            with st.spinner("Đang tính D2 trên CPU; không dùng GPU..."):
                new_vectors = logic.cached_eval_metrics(
                    evaluation_records, eval_payload, device="cpu"
                )
            st.session_state["main_d2_vectors"] = new_vectors
            st.rerun()
        st.info("D2 chưa có đủ cache cho cả ba vai.")
    else:
        paper_record = roles["paper"]
        comparison_rows = []
        d2_comparisons: dict[str, dict[str, Any] | None] = {}
        for role in ("small", "large"):
            other_record = roles[role]
            if paper_record is None or other_record is None:
                d2_comparisons[role] = None
                continue
            comparison = logic.summarize_eval_comparison(
                d2_vectors[paper_record["run_id"]],
                d2_vectors[other_record["run_id"]],
            )
            d2_comparisons[role] = comparison
            low, high = comparison["wilson_95"]
            delta = comparison["mean_paired_delta"]
            comparison_rows.append({
                "So sánh": f"S3 / {other_record['model']}",
                "Thắng / tổng": (
                    f"{fmt_vi(comparison['wins'], nd=0)} / "
                    f"{fmt_vi(comparison['total'], nd=0)}"
                ),
                "Tỷ lệ thắng": f"{fmt_vi(comparison['win_rate'] * 100, nd=1)}%",
                "Wilson 95%": (
                    f"{fmt_vi(low * 100, nd=1)}–{fmt_vi(high * 100, nd=1)}%"
                ),
                "Chênh loss (đối chiếu − S3)": (
                    f"{'+' if delta >= 0 else '−'}{fmt_vi(abs(delta), nd=4)}"
                ),
            })
        if comparison_rows:
            st.dataframe(
                pd.DataFrame(comparison_rows), hide_index=True, width="stretch"
            )

    paper_record = roles["paper"]
    other_records = {role: roles[role] for role in ("small", "large")}
    if paper_record is not None:
        lower_loss_runs = [
            row for row in records
            if row["eval_loss"] < paper_record["eval_loss"]
        ]
    else:
        lower_loss_runs = []
    d2_for_conclusion: dict[str, dict[str, Any] | None] = {}
    if d2_ready and paper_record is not None:
        for role in ("small", "large"):
            other_record = roles[role]
            if other_record is not None:
                d2_for_conclusion[role] = logic.summarize_eval_comparison(
                    d2_vectors[paper_record["run_id"]],
                    d2_vectors[other_record["run_id"]],
                )
            else:
                d2_for_conclusion[role] = None
    conclusion = build_conclusion(
        paper_record,
        other_records,
        d2_for_conclusion,
        lower_loss_runs,
    )
    st.subheader("Kết luận từ số liệu")
    st.info(conclusion["text"])

    st.subheader("Giới hạn và cách đọc")
    if paper_record is not None and records:
        best_record = min(records, key=lambda row: row["eval_loss"])
        loss_gap = float(paper_record["eval_loss"]) - float(best_record["eval_loss"])
        st.write(
            f"Ở lát cắt này, đáy quan sát nằm quanh vùng N từ "
            f"{fmt_vi(paper_record['N'], nd=0)} (vai gần N_opt) đến "
            f"{fmt_vi(best_record['N'], nd=0)} ({best_record['run_id']}); "
            f"run có loss thấp nhất thấp hơn vai gần N_opt "
            f"{fmt_vi(abs(loss_gap), nd=4)}."
        )
    seed_rows = []
    model_seed_sets: dict[str, set[int]] = {}
    for row in records:
        model_seed_sets.setdefault(row["model"], set()).add(row["seed"])
    for model_name, seeds_for_model in sorted(model_seed_sets.items()):
        seed_rows.append({
            "Mô hình": model_name,
            "Seed có log": ", ".join(
                fmt_vi(seed_value, nd=0) for seed_value in sorted(seeds_for_model)
            ),
            "Số seed": fmt_vi(len(seeds_for_model), nd=0),
        })
    if seed_rows:
        st.dataframe(pd.DataFrame(seed_rows), hide_index=True, width="stretch")
    st.caption("Phần lớn run chỉ có một seed.")

    paper_for_seeds = roles["paper"]
    if paper_for_seeds is not None:
        paper_seed_stats = logic.run_loss_stats(BUDGET, paper_for_seeds["model"])
        for model_name, seeds_for_model in model_seed_sets.items():
            if len(seeds_for_model) <= 1 or model_name == paper_for_seeds["model"]:
                continue
            comparison_stats = logic.run_loss_stats(BUDGET, model_name)
            assessment = logic.seed_comparison_assessment(
                {**paper_seed_stats, "model": paper_for_seeds["model"]},
                {**comparison_stats, "model": model_name},
                None,
            )
            if assessment["warning"]:
                st.warning(
                    f"Đối chiếu seed với {model_name}: chênh loss "
                    f"{fmt_vi(assessment['gap'], nd=6)} nhỏ hơn độ lệch chuẩn "
                    f"{fmt_vi(assessment['spread'], nd=6)}; kết quả còn chưa chắc."
                )
            elif assessment["single_seed_note"]:
                st.caption(
                    f"Đối chiếu seed với {model_name}: vai {paper_for_seeds['model']} "
                    f"mới có một seed; chênh trung bình "
                    f"{fmt_vi(assessment['gap'], nd=6)}; độ lệch chuẩn seed của "
                    f"{model_name} là {fmt_vi(assessment['spread'], nd=6)}."
                )

    st.write(
        "N_opt được fit từ loss validation; D2 lấy từ validation đã loại truyện "
        "trùng train nên không độc lập hoàn toàn với bước chọn N_opt."
    )
    st.write(
        "Đây là mô hình nhỏ trên TinyStories; không suy ra kết quả trực tiếp cho LLM lớn."
    )
    st.write("Truyện sinh ra chỉ để minh họa; kết luận dựa trên loss.")

    with st.expander("6A–6C · IsoFLOP, D2 ghép cặp và sổ cái FLOPs", expanded=False):
        profile_files = {
            "total_eval": ANALYSIS_OUTPUTS / "isoflop_total_eval_real.json",
            "total_train": ANALYSIS_OUTPUTS / "isoflop_total_train_real.json",
            "nonembed_eval": ANALYSIS_OUTPUTS / "isoflop_nonembed_eval_real.json",
            "nonembed_train": ANALYSIS_OUTPUTS / "isoflop_nonembed_train_real.json",
        }
        profiles_by_method = {
            key: cached_repo_json(str(path))
            for key, path in profile_files.items()
            if path.is_file()
        }
        valid_profiles = [
            profile
            for profile in profiles_by_method.get("total_eval", [])
            if profile.get("status") == "ok"
        ]
        valid_budgets = sorted(float(profile["C"]) for profile in valid_profiles)
        multi_budget_runs = [
            row for row in repo_runs
            if row["N"] > 0
            and any(logic._same_budget(row["C"], budget) for budget in valid_budgets)
        ]
        if valid_profiles and multi_budget_runs:
            multi_rows = [
                {
                    "C": row["C"],
                    "C nhãn": f"C={fmt_vi(row['C'], nd=0)}",
                    "N": row["N"],
                    "N hiển thị": fmt_vi(row["N"], nd=0),
                    "loss": row["eval_loss"],
                    "loss hiển thị": fmt_vi(row["eval_loss"], nd=4),
                    "run": row["run_id"],
                }
                for row in multi_budget_runs
            ]
            multi_frame = pd.DataFrame(multi_rows)
            multi_chart = alt.Chart(multi_frame).mark_line(
                point=True, clip=True
            ).encode(
                x=alt.X(
                    "N:Q",
                    scale=alt.Scale(type="log"),
                    axis=alt.Axis(
                        title="Số tham số N (thang log)",
                        labelExpr="replace(format(datum.value, ',.0f'), ',', '.')",
                    ),
                ),
                y=alt.Y(
                    "loss:Q",
                    axis=alt.Axis(
                        title="Eval loss",
                        labelExpr="replace(format(datum.value, '.4f'), '.', ',')",
                    ),
                ),
                color=alt.Color("C nhãn:N", title="Ngân sách C"),
                detail=alt.Detail("C nhãn:N"),
                order=alt.Order("N:Q", sort="ascending"),
                tooltip=[
                    alt.Tooltip("C nhãn:N", title="C"),
                    alt.Tooltip("run:N", title="Run"),
                    alt.Tooltip("N hiển thị:N", title="N"),
                    alt.Tooltip("loss hiển thị:N", title="Eval loss"),
                ],
            )
            nopt_rows = [
                {
                    "N": float(profile["N_opt"]),
                    "loss": float(profile["predicted_loss"]),
                    "C nhãn": f"C={fmt_vi(profile['C'], nd=0)}",
                    "N_opt": fmt_vi(profile["N_opt"], nd=0),
                }
                for profile in valid_profiles
            ]
            nopt_chart = alt.Chart(pd.DataFrame(nopt_rows)).mark_point(
                shape="diamond", size=160, filled=True, color="#111111"
            ).encode(
                x=alt.X("N:Q", scale=alt.Scale(type="log")),
                y=alt.Y("loss:Q"),
                tooltip=[
                    alt.Tooltip("C nhãn:N", title="Ngân sách"),
                    alt.Tooltip("N_opt:N", title="N_opt fit"),
                ],
            )
            st.subheader("6A. Thung lũng dịch phải")
            st.altair_chart(
                alt.layer(multi_chart, nopt_chart).properties(
                    height=350,
                    title="Run thực nghiệm và N_opt ở từng ngân sách",
                ),
                width="stretch",
            )
            profile_table = pd.DataFrame([
                {
                    "C": fmt_vi(profile["C"], nd=0),
                    "N_opt": fmt_vi(profile["N_opt"], nd=0),
                    "D_opt": fmt_vi(profile["D_opt"], nd=0),
                    "D/N": fmt_vi(
                        float(profile["D_opt"]) / float(profile["N_opt"]),
                        nd=2,
                    ),
                }
                for profile in valid_profiles
            ])
            st.dataframe(profile_table, hide_index=True, width="stretch")
            increasing_nopt = all(
                float(left["N_opt"]) < float(right["N_opt"])
                for left, right in zip(
                    sorted(valid_profiles, key=lambda row: row["C"]),
                    sorted(valid_profiles, key=lambda row: row["C"])[1:],
                )
            )
            if increasing_nopt:
                st.caption(
                    "Trong các profile status=ok, N_opt tăng theo compute; "
                    f"ngân sách C={fmt_vi(BUDGET, nd=0)} chỉ là một lát cắt."
                )
            else:
                st.caption(
                    "Các profile được vẽ đúng như dữ liệu; N_opt không tăng đơn "
                    "điệu ở mọi ngân sách, nên không khẳng định xu hướng đơn điệu."
                )

        if d2_ready and paper_record is not None:
            paired_rows = []
            paired_histogram_rows = []
            for role, comparison_name in (
                ("small", "S2 − S3"),
                ("large", "S5 − S3"),
            ):
                if roles[role] is None:
                    continue
                comparison = logic.summarize_eval_comparison(
                    d2_vectors[paper_record["run_id"]],
                    d2_vectors[roles[role]["run_id"]],
                )
                diffs = comparison["per_example_delta"]
                bootstrap = demo_logic.paired_bootstrap_ci(diffs)
                ci_low, ci_high = bootstrap["ci_95"]
                paired_rows.append({
                    "Cặp loss": comparison_name,
                    "Số truyện ghép cặp": fmt_vi(len(diffs), nd=0),
                    "Chênh trung bình": fmt_vi(bootstrap["mean"], nd=4),
                    "Khoảng bootstrap 95%": (
                        f"{fmt_vi(ci_low, nd=4)}–{fmt_vi(ci_high, nd=4)}"
                    ),
                    "Dấu dương / âm / hòa": (
                        f"{fmt_vi(bootstrap['positive'], nd=0)} / "
                        f"{fmt_vi(bootstrap['negative'], nd=0)} / "
                        f"{fmt_vi(bootstrap['ties'], nd=0)}"
                    ),
                    "Kiểm định dấu p": fmt_vi(bootstrap["sign_test_p"], nd=4),
                })
                paired_histogram_rows.extend(
                    {"Cặp": comparison_name, "Chênh loss": float(value)}
                    for value in diffs
                )
            if paired_histogram_rows:
                st.subheader("6B. Phân bố chênh lệch loss từng truyện")
                st.caption(
                    "So sánh ghép cặp trên cùng 200 truyện; chênh dương nghĩa "
                    "là S3 có loss thấp hơn. Bootstrap và kiểm định dấu bổ sung "
                    "cho Wilson, không thay thế Wilson."
                )
                histogram_data = pd.DataFrame(paired_histogram_rows)
                histogram = alt.Chart(histogram_data).mark_bar(
                    opacity=0.65
                ).encode(
                    x=alt.X(
                        "Chênh loss:Q",
                        bin=alt.Bin(maxbins=30),
                        axis=alt.Axis(
                            title="Loss đối chiếu − loss S3",
                            labelExpr="replace(format(datum.value, '.2f'), '.', ',')",
                        ),
                    ),
                    y=alt.Y("count():Q", axis=alt.Axis(title="Số truyện")),
                    color=alt.Color("Cặp:N", title="Cặp"),
                    tooltip=["Cặp:N", "count():Q"],
                )
                zero_rule = alt.Chart(pd.DataFrame([{"x": 0.0}])).mark_rule(
                    color="#222222", strokeDash=[4, 3]
                ).encode(x="x:Q")
                st.altair_chart(
                    alt.layer(histogram, zero_rule).properties(height=280),
                    width="stretch",
                )
                st.dataframe(
                    pd.DataFrame(paired_rows), hide_index=True, width="stretch"
                )

        raw_budget_records = []
        for row in logic.find_completed_runs(BUDGET):
            raw = cached_repo_json(str(row["result_path"]))
            compute = raw.get("compute") or {}
            target = float(compute.get("C_target", BUDGET))
            c6nd = compute.get("C_flops_6ND")
            appendix = compute.get("C_flops_appendix_f")
            c6_delta = (
                (float(c6nd) - target) / target * 100
                if c6nd is not None and target else None
            )
            appendix_delta = (
                (float(appendix) - target) / target * 100
                if appendix is not None and target else None
            )
            raw_budget_records.append({
                "run": row["run_id"],
                "model": row["model"],
                "N": row["N"],
                "D": float(compute.get("D_tokens", row["D"])),
                "target": target,
                "C6ND": float(c6nd) if c6nd is not None else None,
                "appendix": float(appendix) if appendix is not None else None,
                "delta6": c6_delta,
                "delta_appendix": appendix_delta,
            })
        if raw_budget_records:
            st.subheader("6C. Cùng compute thật không? — sổ cái FLOPs")

            def signed_vi(value: float | None, nd: int = 3) -> str:
                if value is None:
                    return "Không có trong log"
                sign = "+" if value >= 0 else "−"
                return f"{sign}{fmt_vi(abs(value), nd=nd)}%"

            ledger_rows = [
                {
                    "Run": row["run"],
                    "C mục tiêu": fmt_vi(row["target"], nd=0),
                    "C_flops_6ND": (
                        fmt_vi(row["C6ND"], nd=0)
                        if row["C6ND"] is not None else "Không có"
                    ),
                    "Lệch 6ND": signed_vi(row["delta6"]),
                    "C_flops_appendix_f": (
                        fmt_vi(row["appendix"], nd=0)
                        if row["appendix"] is not None else "Không có"
                    ),
                    "Lệch Appendix F": signed_vi(row["delta_appendix"]),
                    "D token": fmt_vi(row["D"], nd=0),
                }
                for row in raw_budget_records
            ]
            st.dataframe(
                pd.DataFrame(ledger_rows), hide_index=True, width="stretch"
            )
            targets_equal = all(
                logic._same_budget(row["target"], BUDGET)
                for row in raw_budget_records
            )
            six_nd_close = all(
                row["delta6"] is not None and abs(row["delta6"]) <= 1
                for row in raw_budget_records
            )
            appendix_values = [
                row["appendix"] for row in raw_budget_records
                if row["appendix"] is not None
            ]
            ordered_compute = sorted(raw_budget_records, key=lambda row: row["N"])
            inverse_nd = all(
                left["D"] >= right["D"]
                for left, right in zip(ordered_compute, ordered_compute[1:])
            )
            if targets_equal and six_nd_close and inverse_nd:
                st.write(
                    "Theo C_target và quy ước C_flops_6ND, các run dùng xấp xỉ "
                    "cùng compute; trong lưới, N nhỏ đi cùng D token lớn hơn."
                )
            elif targets_equal and six_nd_close:
                st.write(
                    "Theo C_target và quy ước C_flops_6ND, compute xấp xỉ bằng "
                    "nhau; quan hệ N/D được trình bày theo từng run trong bảng."
                )
            else:
                st.write(
                    "C_target/C_flops_6ND không đồng nhất trong toàn bộ lưới; "
                    "hãy đối chiếu từng run ở bảng."
                )
            if appendix_values:
                appendix_min = min(appendix_values)
                appendix_max = max(appendix_values)
                appendix_range = appendix_max / appendix_min
                if appendix_range > 1.05:
                    st.warning(
                        "SAI LỆCH nếu hiểu là cùng compute theo Appendix F: "
                        f"các log trải từ {fmt_vi(appendix_min, nd=0)} đến "
                        f"{fmt_vi(appendix_max, nd=0)} FLOPs."
                    )

    with st.expander("6D–6E · Độ vững của fit và đường loss lúc train", expanded=False):
        fit_inputs = {
            "total_eval": ANALYSIS_OUTPUTS / "isoflop_total_eval_real.json",
            "total_train": ANALYSIS_OUTPUTS / "isoflop_total_train_real.json",
            "nonembed_eval": ANALYSIS_OUTPUTS / "isoflop_nonembed_eval_real.json",
            "nonembed_train": ANALYSIS_OUTPUTS / "isoflop_nonembed_train_real.json",
        }
        fit_profiles = {
            key: cached_repo_json(str(path))
            for key, path in fit_inputs.items()
            if path.is_file()
        }
        approach3_paths = {
            "total_eval": RESULTS_DIR / "approach3_fit_params.json",
            "total_train": RESULTS_DIR / "approach3_fit_params_train.json",
            "nonembed_eval": RESULTS_DIR / "approach3_fit_params_nonembed_eval.json",
            "nonembed_train": RESULTS_DIR / "approach3_fit_params_nonembed_train.json",
        }
        approach3_fits = {
            key: cached_repo_json(str(path))
            for key, path in approach3_paths.items()
            if path.is_file()
        }
        fit_estimates = demo_logic.collect_fit_estimates(
            BUDGET,
            fit_profiles,
            approach3_fits,
            three_source_data,
        )
        if fit_estimates:
            st.subheader("6D. Ba cách đo, một vùng: độ vững của N_opt")
            fit_table = pd.DataFrame([
                {
                    "Nguồn": row["method"],
                    "N_opt (total)": (
                        fmt_vi(row["N_opt"], nd=0)
                        if row["N_opt"] is not None else "Không có trong file"
                    ),
                    "D_opt": (
                        fmt_vi(row["D_opt"], nd=0)
                        if row["D_opt"] is not None else "—"
                    ),
                    "a": fmt_vi(row["a"], nd=4) if row["a"] is not None else "—",
                    "b": fmt_vi(row["b"], nd=4) if row["b"] is not None else "—",
                }
                for row in fit_estimates
            ])
            st.dataframe(fit_table, hide_index=True, width="stretch")
            plot_estimates = [
                row for row in fit_estimates if row["N_opt"] is not None
            ]
            if plot_estimates:
                fit_plot_data = pd.DataFrame([
                    {
                        "method": row["method"],
                        "N_opt_millions": float(row["N_opt"]) / 1e6,
                        "N_opt_label": fmt_vi(row["N_opt"], nd=0),
                    }
                    for row in plot_estimates
                ])
                fit_chart = alt.Chart(fit_plot_data).mark_point(
                    filled=True, size=150
                ).encode(
                    x=alt.X(
                        "N_opt_millions:Q",
                        scale=alt.Scale(type="log"),
                        axis=alt.Axis(
                            title="N_opt (triệu tham số, thang log)",
                            labelExpr="replace(format(datum.value, '.2f'), '.', ',')",
                        ),
                    ),
                    y=alt.Y("method:N", sort=None, axis=alt.Axis(title=None)),
                    color=alt.Color("method:N", legend=None),
                    tooltip=[
                        alt.Tooltip("method:N", title="Phương pháp"),
                        alt.Tooltip("N_opt_label:N", title="N_opt"),
                    ],
                ).properties(height=max(180, 34 * len(plot_estimates)))
                st.altair_chart(fit_chart, width="stretch")
                values = [float(row["N_opt"]) for row in plot_estimates]
                factor = max(values) / min(values)
                if factor > 1.1:
                    st.caption(
                        f"Các ước lượng N_opt trải trên hệ số "
                        f"{fmt_vi(factor, nd=2)}; ước lượng nhạy với cách đo."
                    )
                else:
                    st.caption(
                        f"Các ước lượng N_opt nằm gần nhau (hệ số "
                        f"{fmt_vi(factor, nd=2)})."
                    )
            st.caption(
                "N_opt của profile nonembed được đổi về N_total_at_opt khi file "
                "cung cấp; các fit chỉ có a/b được giữ trong bảng nhưng không vẽ "
                "thành N_opt."
            )

        curve_rows = []
        for role in logic.ROLE_KEYS:
            record = roles[role]
            if record is None:
                continue
            raw = cached_repo_json(str(record["result_path"]))
            results = raw.get("results") or {}
            curve = results.get("train_curve") or results.get("loss_curve")
            if not isinstance(curve, dict):
                continue
            tokens = curve.get("tokens_seen") or curve.get("tokens") or []
            losses = curve.get("loss") or curve.get("losses") or []
            if len(tokens) != len(losses):
                continue
            curve_rows.extend(
                {
                    "tokens": float(token_count),
                    "loss": float(loss),
                    "tokens_label": fmt_vi(token_count, nd=0),
                    "loss_label": fmt_vi(loss, nd=4),
                    "role": role,
                    "run": record["run_id"],
                }
                for token_count, loss in zip(tokens, losses)
            )
        if curve_rows:
            st.subheader("6E. Đường loss lúc train")
            curve_run_count = len({row["run"] for row in curve_rows})
            st.caption(
                f"Đọc được chuỗi loss theo token cho "
                f"{fmt_vi(curve_run_count, nd=0)} run có checkpoint."
            )
            curve_frame = pd.DataFrame(curve_rows)
            train_chart = alt.Chart(curve_frame).mark_line(
                point=False, clip=True
            ).encode(
                x=alt.X(
                    "tokens:Q",
                    axis=alt.Axis(
                        title="Token đã thấy",
                        labelExpr="replace(format(datum.value, ',.0f'), ',', '.')",
                    ),
                ),
                y=alt.Y(
                    "loss:Q",
                    axis=alt.Axis(
                        title="Train loss",
                        labelExpr="replace(format(datum.value, '.4f'), '.', ',')",
                    ),
                ),
                color=alt.Color("role:N", title="Vai"),
                detail=alt.Detail("run:N"),
                tooltip=[
                    alt.Tooltip("run:N", title="Run"),
                    alt.Tooltip("tokens_label:N", title="Token đã thấy"),
                    alt.Tooltip("loss_label:N", title="Train loss"),
                ],
            ).properties(height=300)
            st.altair_chart(train_chart, width="stretch")

main_tab, details_tab = st.tabs(["Câu chuyện chính", "Chi tiết"])
with main_tab:
    render_main_story_tab()

    overview_tab, paper_tab, runs_tab, experiments_tab, data_tab = st.tabs([
        "Tổng quan",
        "Đối chiếu bài báo",
        "Các mô hình đã train",
        "Thí nghiệm phụ",
        "Dữ liệu & giới hạn",
    ])

    with overview_tab:
        st.subheader("Bạn đang xem gì?")
        st.write(
            "Nhóm huấn luyện nhiều GPT nhỏ với cùng cách đo compute, thay đổi kích "
            "thước mô hình và số token. Sau đó nhóm đo loss trên validation để xem "
            "cách chia compute nào dự đoán token tốt hơn."
        )
        run_columns = st.columns(4)
        if coverage_data:
            run_columns[0].metric(
                "Lưới thí nghiệm chính",
                f"{coverage_data.get('valid_runs', 0)}/{coverage_data.get('runs_found', 0)}",
                "run hợp lệ",
            )
        else:
            run_columns[0].metric("Lưới thí nghiệm chính", "Không có dữ liệu")
        if not core_runs.empty:
            budgets_in_grid = sorted(core_runs["C_target"].astype(float).unique())
            models_in_grid = sorted(core_runs["model"].astype(str).unique())
            run_columns[1].metric("Mức compute", str(len(budgets_in_grid)))
            run_columns[2].metric("Kích thước mô hình", str(len(models_in_grid)))
            run_columns[3].metric(
                "Tham số",
                f"{core_runs['N_total'].astype(float).min() / 1e6:.2f}–"
                f"{core_runs['N_total'].astype(float).max() / 1e6:.1f}M",
            )
        st.info(
            f"Hiện có {len(core_runs)} run trong lưới chính và "
            f"{len(repo_runs)} log hoàn tất tính cả các lần chạy seed bổ sung. "
            "Dashboard chỉ đọc kết quả đã lưu; không bắt đầu train."
        )
        st.markdown(
            """
            **Ý tưởng Chinchilla, nói đơn giản:** với một ngân sách tính toán cố
            định, không nên chỉ làm mô hình lớn hơn. Cần cân bằng số tham số `N`
            với số token học `D`. Repo dùng quy ước gần đúng `C = 6 × N × D`.
            """
        )
        profile_rows = [
            {
                "C": float(row["C"]),
                "N_opt": float(row["N_opt"]),
                "D_opt": float(row["D_opt"]),
                "loss_fit": float(row["predicted_loss"]),
                "số điểm": int(row["n_points"]),
            }
            for row in iso_profiles
            if row.get("status") == "ok"
        ]
        if profile_rows:
            profile_frame = pd.DataFrame(profile_rows)
            n_col, d_col = st.columns(2)
            for container, value_column, title in (
                (n_col, "N_opt", "N tối ưu theo IsoFLOP"),
                (d_col, "D_opt", "D tối ưu theo IsoFLOP"),
            ):
                chart = alt.Chart(profile_frame).mark_line(
                    point=True, strokeWidth=3
                ).encode(
                    x=alt.X(
                        "C:Q",
                        scale=alt.Scale(type="log"),
                        axis=alt.Axis(title="Ngân sách C (FLOPs, thang log)"),
                    ),
                    y=alt.Y(
                        f"{value_column}:Q",
                        scale=alt.Scale(type="log"),
                        axis=alt.Axis(title=f"{value_column} (thang log)"),
                    ),
                    tooltip=[
                        alt.Tooltip("C:Q", title="Compute", format=".1e"),
                        alt.Tooltip(f"{value_column}:Q", title=value_column, format=",.0f"),
                        alt.Tooltip("loss_fit:Q", title="Loss fit", format=".4f"),
                    ],
                ).properties(height=260, title=title)
                container.altair_chart(chart, width="stretch")
            st.caption(
                "Mỗi điểm là đáy đường cong loss theo N tại một ngân sách; "
                "đây là nghiệm fit từ các run, không phải một lần train mới."
            )

    with paper_tab:
        st.subheader("Các con số của nhóm so với bài báo")
        if three_source_data:
            paper_source = three_source_data["source_1_paper"]
            isoflop_source = three_source_data["source_2_isoflop"]["eval_loss"]
            parametric_source = three_source_data["source_3_parametric"]["primary"]
            published_a = paper_source["published_approach2_isoflop"]["a"]
            published_b = paper_source["published_approach2_isoflop"]["b"]
            rows = [
                {
                    "Nguồn": "Bài báo — Approach 2, Table 2",
                    "a (chia cho N)": published_a,
                    "b (chia cho D)": published_b,
                    "Ghi chú": "Con số công bố",
                },
                {
                    "Nguồn": "Nhóm — IsoFLOP, validation",
                    "a (chia cho N)": isoflop_source["a"],
                    "b (chia cho D)": isoflop_source["b"],
                    "Ghi chú": (
                        "10–90%: "
                        f"a={isoflop_source['a_ci_10_90'][0]:.3f}–"
                        f"{isoflop_source['a_ci_10_90'][1]:.3f}"
                    ),
                },
                {
                    "Nguồn": "Nhóm — hàm mất mát tham số, validation",
                    "a (chia cho N)": parametric_source["a"],
                    "b (chia cho D)": parametric_source["b"],
                    "Ghi chú": "Fit trên 24 log train",
                },
                {
                    "Nguồn": "Kaplan et al. — mốc đối chiếu",
                    "a (chia cho N)": paper_source["kaplan_2020_baseline"]["a"],
                    "b (chia cho D)": paper_source["kaplan_2020_baseline"]["b"],
                    "Ghi chú": "Mốc từ nghiên cứu khác",
                },
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "Các a/b đến từ cách fit và nguồn dữ liệu khác nhau; hãy xem đây là "
                "đối chiếu xu hướng, không phải các phép đo hoàn toàn đồng nhất."
            )

            allocation_rows = []
            for name, result in (
                ("Bài báo — phương trình 10", paper_source["at_1e16_eq10"]),
                ("Nhóm — IsoFLOP validation", isoflop_source),
                ("Nhóm — hàm tham số validation", parametric_source),
            ):
                allocation_rows.append({
                    "Nguồn": name,
                    "N_opt tại 1e16": result.get("N_opt_at_1e16", result.get("N_opt")),
                    "D_opt tại 1e16": result.get("D_opt_at_1e16", result.get("D_opt")),
                    "Token/tham số": result.get(
                        "tokens_per_param_at_1e16", result.get("tokens_per_param")
                    ),
                    "Loss dự đoán của fit": result.get(
                        "predicted_loss_at_1e16", result.get("predicted_loss")
                    ),
                })
            st.markdown("**Phân bổ tối ưu ước tính ở ngân sách `1e16` FLOPs**")
            st.dataframe(
                pd.DataFrame(allocation_rows).style.format({
                    "N_opt tại 1e16": "{:,.0f}",
                    "D_opt tại 1e16": "{:,.0f}",
                    "Token/tham số": "{:.2f}",
                    "Loss dự đoán của fit": "{:.4f}",
                }),
                hide_index=True,
                width="stretch",
            )
            st.warning(
                "Loss fit của bài báo và loss fit trên TinyStories không cùng miền dữ liệu; "
                "không so sánh trực tiếp các giá trị loss tuyệt đối giữa hai nguồn."
            )

        if paper_replication:
            eq10 = paper_replication["eq10_params"]
            st.markdown("**Tham số Eq. 10 được nhập để tái lập phép tính trong bài báo**")
            st.dataframe(
                pd.DataFrame([eq10]),
                hide_index=True,
                width="stretch",
            )
            table3_rows = []
            for row in paper_replication.get("table3_replication", []):
                paper_values = row["paper_table3_approach1"]
                table3_rows.append({
                    "Kích thước bài báo": row["model_label"],
                    "Tham số N": row["N_opt"],
                    "Token D": paper_values["D_tokens"],
                    "Token/tham số": paper_values["tokens_per_param"],
                    "Compute 6ND": paper_values["C_flops"],
                })
            st.markdown("**Đối chiếu số token trong Table 3**")
            st.dataframe(
                pd.DataFrame(table3_rows).style.format({
                    "Tham số N": "{:,.0f}",
                    "Token D": "{:,.0f}",
                    "Token/tham số": "{:.2f}",
                    "Compute 6ND": "{:.2e}",
                }),
                hide_index=True,
                width="stretch",
            )

    with runs_tab:
        st.subheader("Lưới các mô hình đã train")
        st.write(
            "Mỗi dòng là một log hoàn tất có thật. Cột checkpoint cho biết repo còn "
            "tệp trọng số để tải hay chỉ còn log đo loss."
        )
        if repo_runs:
            budget_options = sorted({row["C"] for row in repo_runs})
            model_options = sorted({row["model"] for row in repo_runs})
            filter_columns = st.columns(2)
            selected_budgets = filter_columns[0].multiselect(
                "Lọc theo compute",
                budget_options,
                default=budget_options,
                format_func=lambda value: f"{value:.0e}",
                key="research_budget_filter",
            )
            selected_models = filter_columns[1].multiselect(
                "Lọc theo cấu hình",
                model_options,
                default=model_options,
                key="research_model_filter",
            )
            filtered_runs = [
                row for row in repo_runs
                if row["C"] in selected_budgets and row["model"] in selected_models
            ]
            run_table = pd.DataFrame([
                {
                    "Run": row["run_id"],
                    "Compute C": row["C"],
                    "Mô hình": row["model"],
                    "N tham số": row["N"],
                    "D token": row["D"],
                    "D/N": row["D"] / row["N"] if row["N"] else np.nan,
                    "FLOPs 6ND": row["C_flops_6ND"],
                    "Bước": row["steps"],
                    "Seed": row["seed"],
                    "Loss train": row["train_loss"],
                    "Loss validation": row["eval_loss"],
                    "Checkpoint": "Có" if row["checkpoint"] is not None else "Chỉ có log",
                }
                for row in filtered_runs
            ])
            st.dataframe(
                run_table.style.format({
                    "Compute C": "{:.0e}",
                    "N tham số": "{:,.0f}",
                    "D token": "{:,.0f}",
                    "D/N": "{:.2f}",
                    "FLOPs 6ND": "{:.3e}",
                    "Loss train": "{:.4f}",
                    "Loss validation": "{:.4f}",
                }, na_rep="—"),
                hide_index=True,
                width="stretch",
                height=440,
            )
            if filtered_runs:
                run_by_id = {row["run_id"]: row for row in filtered_runs}
                selected_run_id = st.selectbox(
                    "Xem cấu hình train của một run",
                    list(run_by_id),
                    format_func=lambda run_id: (
                        f"{run_id} — C={run_by_id[run_id]['C']:.0e}, "
                        f"loss={run_by_id[run_id]['eval_loss']:.4f}"
                    ),
                    key="research_run_detail",
                )
                selected_run = run_by_id[selected_run_id]
                detail_columns = st.columns(4)
                detail_columns[0].metric("Optimizer", selected_run["optimizer"])
                detail_columns[1].metric("Learning rate", f"{selected_run['learning_rate']:.4g}")
                detail_columns[2].metric("Warm-up", f"{selected_run['warmup_steps']:,} bước")
                detail_columns[3].metric("Weight decay", f"{selected_run['weight_decay']:.3g}")
                st.caption(
                    f"Seed {selected_run['seed']}; {selected_run['runtime_seconds']:.0f} giây; "
                    f"{selected_run['tokens_per_second']:,.0f} token/giây; "
                    f"{selected_run['gpu']}. Cấu hình chiều rộng/sâu: "
                    f"{selected_run['model_config']}."
                )
            if filtered_runs:
                chart_data = pd.DataFrame([
                    {
                        "N": row["N"],
                        "loss": row["eval_loss"],
                        "C": f"{row['C']:.0e}",
                        "run": row["run_id"],
                        "model": row["model"],
                        "D/N": row["D"] / row["N"] if row["N"] else 0,
                    }
                    for row in filtered_runs if row["N"] > 0
                ])
                st.altair_chart(
                    alt.Chart(chart_data).mark_circle(size=85, opacity=0.8).encode(
                        x=alt.X(
                            "N:Q",
                            scale=alt.Scale(type="log"),
                            axis=alt.Axis(title="Số tham số N (thang log)"),
                        ),
                        y=alt.Y("loss:Q", axis=alt.Axis(title="Loss validation")),
                        color=alt.Color("C:N", title="Ngân sách"),
                        tooltip=["run:N", "model:N", "C:N", "D/N:Q", "loss:Q"],
                    ).properties(
                        height=350,
                        title="Loss validation của các run đã chọn",
                    ).interactive(),
                    width="stretch",
                )
            st.caption(
                f"Tổng log hoàn tất: {len(repo_runs)}; có checkpoint tải được: "
                f"{sum(row['checkpoint'] is not None for row in repo_runs)}. "
                "Một log không có checkpoint vẫn được hiển thị như kết quả đo, "
                "nhưng không thể dùng để sinh văn bản."
            )
        else:
            st.info("Không tìm thấy log train hoàn tất trong results/.")

    with experiments_tab:
        st.subheader("A7 — cùng số token, đổi lịch học")
        if not a7_comparison.empty:
            a7_display = a7_comparison.rename(columns={
                "model": "Mô hình",
                "matched_run": "Run đối chứng",
                "matched_tokens": "Token so sánh",
                "matched_horizon_eval_loss": "Loss lịch gốc",
                "fixed_horizon_eval_loss_at_matched_tokens": "Loss lịch 150M token",
                "fixed_minus_matched_nats": "Chênh lệch (lịch mới − gốc)",
            })
            st.dataframe(
                a7_display[[
                    "Mô hình",
                    "Run đối chứng",
                    "Token so sánh",
                    "Loss lịch gốc",
                    "Loss lịch 150M token",
                    "Chênh lệch (lịch mới − gốc)",
                ]].style.format({
                    "Token so sánh": "{:,.0f}",
                    "Loss lịch gốc": "{:.4f}",
                    "Loss lịch 150M token": "{:.4f}",
                    "Chênh lệch (lịch mới − gốc)": "{:+.4f}",
                }),
                hide_index=True,
                width="stretch",
            )
            st.write(
                f"Các run A7 hoàn tất: **{len(a7_runs)}**. Chênh lệch âm ở cả "
                f"{len(a7_comparison)} so sánh nghĩa là lịch 150M token có loss thấp "
                "hơn tại cùng số token trong các run này."
            )
            st.warning(
                "Đây chưa cô lập riêng tác động của horizon: warm-up cũng đổi "
                "(137 bước ở lịch cố định so với 4–18 bước ở lịch gốc), và các run "
                "này dùng seed 0."
            )
        else:
            st.info("Chưa có bảng so sánh A7 trong repo.")

        st.subheader("Độ nhạy khi chia ngân sách thành hai nửa")
        sensitivity_rows = []
        for label, payload in (
            ("Validation loss", half_eval_data),
            ("Train loss", half_train_data),
        ):
            for half in ("low", "high"):
                group = payload.get(half)
                if group:
                    sensitivity_rows.append({
                        "Loại loss": label,
                        "Nhóm ngân sách": (
                            f"Thấp ({group['C_min']:.0e}–{group['C_max']:.0e})"
                            if half == "low"
                            else f"Cao ({group['C_min']:.0e}–{group['C_max']:.0e})"
                        ),
                        "Số mức C": group["n_budgets"],
                        "a": group["a"],
                        "b": group["b"],
                        "R² cho N": group["N_R2"],
                        "R² cho D": group["D_R2"],
                    })
        if sensitivity_rows:
            st.dataframe(
                pd.DataFrame(sensitivity_rows).style.format({
                    "a": "{:.4f}",
                    "b": "{:.4f}",
                    "R² cho N": "{:.3f}",
                    "R² cho D": "{:.3f}",
                }),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Đây là độ nhạy mô tả khi tách lưới ở 1e15 FLOPs. Nhóm compute thấp "
                "chỉ có hai mức ngân sách, nên không phải kiểm định thống kê về độ cong."
            )

        st.subheader("Sweep learning rate / warm-up / weight decay")
        if not sensitivity_plan.empty:
            st.info(
                f"File hiện có {len(sensitivity_plan)} dòng kế hoạch cho "
                f"{sensitivity_plan['run_name'].nunique()} cấu hình nền. Đây là "
                "danh sách dự kiến, chưa phải kết quả train; hiện chưa có log sweep "
                "hoàn tất để vẽ sensitivity đo thật."
            )
            with st.expander("Xem các cấu hình được lên kế hoạch"):
                st.dataframe(sensitivity_plan, hide_index=True, width="stretch")
        else:
            st.info("Repo chưa có file kế hoạch sweep.")

        bootstrap = scaling_data.get("bootstrap", {})
        if bootstrap:
            st.markdown("**Khoảng bootstrap 10–90% của IsoFLOP validation**")
            st.write(
                f"a: {bootstrap['a_interval_10_90'][0]:.4f}–"
                f"{bootstrap['a_interval_10_90'][1]:.4f}; "
                f"b: {bootstrap['b_interval_10_90'][0]:.4f}–"
                f"{bootstrap['b_interval_10_90'][1]:.4f} "
                f"({bootstrap['repetitions']} lần lấy mẫu, seed {bootstrap['seed']})."
            )

    with data_tab:
        st.subheader("Dữ liệu và cách đọc kết quả")
        data_columns = st.columns(3)
        if data_meta:
            data_columns[0].metric("Tokenizer", f"BPE-{data_meta.get('vocab', 0)}")
            data_columns[1].metric(
                "Token train", f"{data_meta.get('n_train_tokens', 0):,}"
            )
            data_columns[2].metric(
                "Token validation", f"{data_meta.get('n_val_tokens', 0):,}"
            )
        st.markdown(
            """
            - Dữ liệu là **TinyStories**; mô hình GPT học dự đoán token kế tiếp,
              không được huấn luyện để trả lời câu hỏi như chatbot.
            - Ngân sách run được xấp xỉ bằng `C = 6 × N × D`; dashboard phân biệt
              `C_target` với FLOPs thực tế ghi trong từng log.
            - Loss validation càng thấp nghĩa là mô hình dự đoán token trên tập đó
              tốt hơn; không đồng nghĩa mọi câu chuyện sinh ra đều hay hơn.
            - Lưới chính có 24 run qua nhiều kích thước và ngân sách; kích thước
              nhỏ hơn nhiều so với các LLM trong bài báo.
            - Một vài cấu hình có nhiều seed, nhưng nhiều điểm chỉ có một seed;
              độ bất định giữa các lần train vì vậy còn hạn chế.
            """
        )
        if logic.EVAL_CACHE_PATH.is_file():
            eval_info = cached_eval_payload(str(logic.EVAL_CACHE_PATH))
            counts = eval_info.get("counts", {})
            st.write(
                f"Holdout phụ: {counts.get('validation_stories', 0):,} truyện "
                f"validation được quét; loại {counts.get('filtered_duplicates', 0):,} "
                "truyện trùng/overlap với train; còn "
                f"{counts.get('eligible_after_filtering', 0):,} truyện đủ điều kiện; "
                f"lấy cố định {len(eval_info.get('examples', []))} truyện để chấm D2."
            )
        else:
            st.info("Chưa có cache holdout D2; có thể tạo cache ở phần demo bên dưới.")
        if coverage_data:
            st.caption(
                f"Kiểm tra log ghi nhận {coverage_data.get('valid_runs', 0)} run hợp lệ, "
                f"{coverage_data.get('invalid_runs', []) and len(coverage_data['invalid_runs']) or 0} "
                "run không hợp lệ và "
                f"{coverage_data.get('missing_count', 0)} run chính bị thiếu. "
                "Run seed bổ sung nằm ngoài lưới 24 run ban đầu."
            )

    st.header("Trình diễn: mô hình viết tiếp câu chuyện")
    st.caption(
        "Chọn cùng ngân sách, xem những checkpoint thật nào có sẵn, rồi nhập câu "
        "tiếng Anh để quan sát GPT dự đoán token và viết tiếp."
    )

    eligible_budgets = logic.eligible_budgets()
    default_budget = logic.choose_default_budget(eligible_budgets)
    if default_budget is None:
        st.error(
            "Chưa có ngân sách nào đủ checkpoint thật cho ít nhất hai vai so sánh. "
            "Không thể trình diễn so sánh cùng compute một cách trung thực."
        )
        st.stop()

    with st.sidebar:
        st.header("Thiết lập thí nghiệm")
        budget = st.selectbox(
            "Ngân sách compute chung",
            eligible_budgets,
            index=eligible_budgets.index(default_budget),
            format_func=lambda value: f"{value:.0e} FLOPs (xấp xỉ 6ND)",
        )
        seeds = logic.available_seeds(budget)
        seed = st.selectbox("Seed (hạt giống)", seeds, index=seeds.index(0) if 0 in seeds else 0)
        greedy = st.toggle(
            "Chế độ xác định (chọn token xác suất cao nhất)",
            value=False,
        )
        with st.expander("Cài đặt nâng cao", expanded=False):
            temperature = st.slider("Temperature — độ ngẫu nhiên", 0.1, 1.5, 0.8, 0.1)
            top_k = st.slider("Top-k — giới hạn lựa chọn", 1, 100, 40, 1)
            max_new = st.slider("Số token tối đa viết thêm", 1, 100, 100, 1)
            n_stories = st.slider("Số bản viết cho mỗi mô hình", 1, 5, 3, 1)
        st.caption("CPU tự dùng nếu không tìm thấy GPU.")

    roles = logic.pick_roles(budget, seed)
    profile = logic.iso_profile(budget)
    available_roles = [role for role in logic.ROLE_KEYS if roles[role] is not None]
    selected_checkpoint_hashes = {
        roles[role]["run_id"]: logic.checkpoint_sha256(roles[role]["checkpoint"])
        for role in available_roles
    }
    eval_payload = (
        cached_eval_payload(str(logic.EVAL_CACHE_PATH))
        if logic.EVAL_CACHE_PATH.is_file()
        else None
    )
    d2_vectors: dict[str, list[float]] = {}
    if eval_payload is not None:
        d2_vectors.update(
            logic.load_cached_eval_metrics(
                [roles[role] for role in available_roles], eval_payload
            )
        )
        if (
            st.session_state.get("d2_budget") == budget
            and st.session_state.get("d2_seed") == seed
            and st.session_state.get("d2_source_signature")
            == eval_payload.get("source_signature")
            and st.session_state.get("d2_checkpoint_hashes")
            == selected_checkpoint_hashes
            and st.session_state.get("d2_vectors")
        ):
            d2_vectors.update(st.session_state.d2_vectors)


    def _d2_comparison(role: str) -> dict[str, Any] | None:
        paper = roles["paper"]
        other = roles[role]
        if paper is None or other is None:
            return None
        paper_values = d2_vectors.get(paper["run_id"])
        other_values = d2_vectors.get(other["run_id"])
        if not paper_values or not other_values:
            return None
        return logic.summarize_eval_comparison(paper_values, other_values)


    paper_record = roles["paper"]
    if paper_record is not None:
        paper_stats = logic.run_loss_stats(budget, paper_record["model"])
        paper_loss_text = (
            f"{paper_stats['mean']:.4f} ± {paper_stats['std']:.4f}"
            if paper_stats["std"] is not None
            else f"{paper_stats['mean']:.4f}"
        )
        conclusion = [
            f"Cùng ngân sách **{budget:.0e}**: mô hình "
            f"{logic.ROLE_NAMES['paper']} "
            f"đạt loss đo thật **{paper_loss_text}** "
            f"(n={paper_stats['count']} seed)."
        ]
        seed_notes = []
        uncertainty_warnings = []
        for role in ("large", "small"):
            comparison_record = roles[role]
            if comparison_record is None:
                conclusion.append(
                    f"Vai **{logic.ROLE_NAMES[role]}** chưa có checkpoint phù hợp: "
                    f"{logic.missing_role_reason(budget, role, seed)}"
                )
                continue
            comparison_stats = logic.run_loss_stats(budget, comparison_record["model"])
            delta = comparison_stats["mean"] - paper_stats["mean"]
            percent = abs(delta) / paper_stats["mean"] * 100
            result_word = "kém" if delta > 0 else "tốt hơn"
            comparison_loss_text = (
                f"{comparison_stats['mean']:.4f} ± {comparison_stats['std']:.4f}"
                if comparison_stats["std"] is not None
                else f"{comparison_stats['mean']:.4f}"
            )
            conclusion.append(
                f"{logic.ROLE_NAMES[role]} đạt **{comparison_loss_text}** "
                f"(n={comparison_stats['count']} seed) "
                f"({result_word} {percent:.1f}%)."
            )
            assessment = logic.seed_comparison_assessment(
                {**paper_stats, "model": paper_record["model"]},
                {**comparison_stats, "model": comparison_record["model"]},
                _d2_comparison(role),
            )
            if paper_stats["count"] == 1 and comparison_stats["count"] == 1:
                seed_notes.append(
                    f"Cả hai mô hình trong so sánh với {logic.ROLE_NAMES[role]} "
                    "mới có 1 seed; chưa thể ước lượng độ lệch chuẩn giữa các seed."
                )
            if assessment["single_seed_note"]:
                seed_notes.append(assessment["single_seed_note"])
            if assessment["warning"]:
                uncertainty_warnings.append(assessment["warning"])
        st.success(" ".join(conclusion))
        for note in seed_notes:
            st.caption(note)
        if uncertainty_warnings:
            st.warning(" ".join(uncertainty_warnings))

    tokenizer_path = logic.DATA_DIR / "tokenizer.json"
    try:
        tokenizer = cached_tokenizer()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    sample_prompts = [
        "Once upon a time, a little girl found",
        "The little rabbit opened the",
        "One sunny morning, Lily and Ben",
        "A tiny dragon was afraid of",
        "When the puppy heard a strange sound",
    ]
    if "prompt_value" not in st.session_state:
        st.session_state.prompt_value = sample_prompts[0]


    def _set_sample_prompt(sample: str) -> None:
        st.session_state.prompt_value = sample


    st.subheader("Bắt đầu bằng vài từ tiếng Anh")
    st.text_input(
        "Câu mở đầu",
        key="prompt_value",
        max_chars=500,
        label_visibility="collapsed",
        placeholder="Ví dụ: Once upon a time, a little girl found",
    )
    sample_columns = st.columns(5)
    for index, (column, sample) in enumerate(zip(sample_columns, sample_prompts), start=1):
        column.button(
            sample,
            key=f"sample_{index}",
            width="stretch",
            help=f"Điền câu mẫu {index}: {sample}",
            on_click=_set_sample_prompt,
            args=(sample,),
        )
    st.caption(
        "Gợi ý: mô hình chỉ học truyện thiếu nhi đơn giản (TinyStories), nên câu "
        "mở đầu theo phong cách truyện trẻ em thường phù hợp nhất."
    )

    try:
        input_ids = tokenizer.encode(st.session_state.prompt_value).ids
    except Exception as error:
        st.error(f"Không thể mã hóa câu nhập: {error}")
        st.stop()
    if len(input_ids) > 60:
        st.warning(
            f"Câu nhập có {len(input_ids)} token; giới hạn demo là 60 token. "
            "Phần sau token thứ 60 sẽ không được gửi vào mô hình."
        )
        input_ids = input_ids[:60]
        prompt = tokenizer.decode(input_ids)
    else:
        prompt = st.session_state.prompt_value

    if input_ids:
        try:
            frequencies = cached_token_frequencies(str(logic.DATA_DIR / "train.bin"))
            rare_count = sum(
                frequencies[token_id] < 50 for token_id in input_ids
            )
            if rare_count / len(input_ids) > 0.5:
                st.warning(
                    "Văn bản này khác xa dữ liệu mô hình đã học: đa số token xuất "
                    "hiện dưới 50 lần trong tập train."
                )
        except FileNotFoundError:
            st.warning("Không có train.bin để kiểm tra độ quen thuộc của token.")

    role_columns = st.columns(3)

    for column, role in zip(role_columns, logic.ROLE_KEYS):
        record = roles[role]
        with column, st.container(border=True):
            st.subheader(logic.ROLE_NAMES[role])
            if record is None:
                st.warning(logic.missing_role_reason(budget, role, seed))
            else:
                ratio = record["N"] / roles["N_opt"]
                n_stats = logic.run_loss_stats(budget, record["model"])
                if n_stats["count"] > 1:
                    loss_summary = f"{n_stats['mean']:.4f} ± {n_stats['std']:.4f} (n={n_stats['count']} seed)"
                else:
                    loss_summary = f"{record['eval_loss']:.4f} (n=1 seed)"
                st.markdown(f"**Mô hình:** {record['model']}")
                st.markdown(f"**Tham số N:** {record['N']:,.0f}")
                st.markdown(f"**Token D:** {record['D']:,.0f}")
                st.markdown(f"**Token/tham số:** {record['D'] / record['N']:.2f}")
                st.markdown(f"**Số bước train:** {record['steps']:,}")
                st.markdown(f"**Loss validation đo thật:** {loss_summary}")
                st.markdown(f"**So với N_opt:** {ratio:.2f}×")
                analogies = {
                    "paper": "Như mời thầy vừa sức và dành đủ buổi học trong cùng học phí.",
                    "large": "Như mời thầy quá cao siêu nhưng chỉ đủ học vài buổi.",
                    "small": "Như học với thầy đơn giản hơn nhưng dành rất nhiều buổi.",
                }
                st.caption(analogies[role])
                if record["steps"] < logic.LOW_STEP_THRESHOLD:
                    st.warning(
                        "Mô hình này mới học rất ít bước nên cách biệt có thể do chưa kịp học."
                    )

    st.caption(
        "Mốc tham khảo từ bài báo Chinchilla, Bảng 3: khoảng 20 token mỗi tham số "
        "(1B tham số với 20.2B token). Đây là mốc của bài báo, không phải kết quả nhóm."
    )
    if profile is None:
        st.warning("Không có đường cong IsoFLOP đo thật cho ngân sách này.")

    st.header("Đường cong loss theo số tham số")
    budget_runs = logic.find_completed_runs(budget)
    if budget_runs:
        selected_role_by_run = {
            roles[role]["run_id"]: logic.ROLE_NAMES[role]
            for role in logic.ROLE_KEYS if roles[role] is not None
        }
        chart_rows = [
            {
                "N": row["N"],
                "loss": row["eval_loss"],
                "run": row["run_id"],
                "vai": selected_role_by_run.get(row["run_id"], "Run khác"),
                "checkpoint": "Có" if row["checkpoint"] is not None else "Chưa có",
                "D": row["D"],
            }
            for row in budget_runs if row["N"] > 0
        ]
        points = pd.DataFrame(chart_rows)
        n_min = float(points["N"].min())
        n_max = float(points["N"].max())
        log_span = math.log(n_max / n_min) if n_max > n_min else 0.0
        x_padding = math.exp(max(log_span * 0.06, math.log(1.08)))
        x_domain = [n_min / x_padding, n_max * x_padding]
        loss_min = float(points["loss"].min())
        loss_max = float(points["loss"].max())
        loss_span = loss_max - loss_min
        y_padding = max(loss_span * 0.08, abs((loss_min + loss_max) / 2) * 0.02, 0.02)
        y_domain = [loss_min - y_padding, loss_max + y_padding]
        x_scale = alt.Scale(type="log", domain=x_domain, nice=False)
        y_scale = alt.Scale(domain=y_domain, zero=False, nice=False)
        base = alt.Chart(points).encode(
            x=alt.X("N:Q", scale=x_scale, axis=alt.Axis(title="Số tham số N (thang log)")),
            y=alt.Y(
                "loss:Q",
                scale=y_scale,
                axis=alt.Axis(title="Loss validation đo thật"),
            ),
            tooltip=[
                alt.Tooltip("run:N", title="Run"),
                alt.Tooltip("vai:N", title="Vai"),
                alt.Tooltip("N:Q", title="Tham số", format=",.0f"),
                alt.Tooltip("D:Q", title="Token", format=",.0f"),
                alt.Tooltip("loss:Q", title="Loss", format=".4f"),
                alt.Tooltip("checkpoint:N", title="Checkpoint"),
            ],
        )
        layers = [
            base.mark_circle(size=90, clip=True).encode(
                color=alt.Color("vai:N", title="Vai/run")
            ),
        ]
        if profile and profile.get("coefficients_logN"):
            coefficients = profile["coefficients_logN"]
            curve_min = max(float(profile["N_min"]), n_min)
            curve_max = min(float(profile["N_max"]), n_max)
            if curve_min < curve_max:
                curve_ns = np.geomspace(curve_min, curve_max, 120)
                curve = pd.DataFrame({
                    "N": curve_ns,
                    "loss": [
                        float(np.polyval(coefficients, math.log(float(n))))
                        for n in curve_ns
                    ],
                })
                layers.append(
                    alt.Chart(curve).mark_line(
                        color="#6f42c1",
                        strokeDash=[7, 4],
                        strokeWidth=3,
                        clip=True,
                    ).encode(
                        x=alt.X("N:Q", scale=x_scale),
                        y=alt.Y("loss:Q", scale=y_scale),
                        tooltip=[
                            alt.Tooltip("N:Q", title="Tham số", format=",.0f"),
                            alt.Tooltip("loss:Q", title="Loss fit", format=".4f"),
                        ],
                    )
                )
        role_rows = [row for row in chart_rows if row["vai"] != "Run khác"]
        if role_rows:
            layers.append(
                alt.Chart(pd.DataFrame(role_rows)).mark_text(
                    align="left", dx=8, dy=-8, fontSize=12, clip=True
                ).encode(
                    x=alt.X("N:Q", scale=x_scale),
                    y=alt.Y("loss:Q", scale=y_scale),
                    text=alt.Text("vai:N"),
                    color=alt.Color("vai:N", legend=None),
                )
            )
        if profile:
            n_opt_frame = pd.DataFrame([{"N": float(profile["N_opt"])}])
            layers.append(
                alt.Chart(n_opt_frame).mark_rule(
                    color="#d62728", strokeDash=[4, 3], strokeWidth=2, clip=True
                ).encode(x=alt.X("N:Q", scale=x_scale))
            )
        st.altair_chart(
            alt.layer(*layers).properties(
                height=330,
                title=f"Các run đã hoàn thành tại ngân sách {budget:.0e}",
            ).resolve_scale(x="shared", y="shared").interactive(),
            width="stretch",
        )
        st.caption(
            "Điểm là loss đo thật trong results/ (kể cả run thiếu checkpoint); "
            "đường nét đứt là parabola fit của nhóm, vạch đỏ là N_opt."
            if profile and profile.get("coefficients_logN")
            else "Các điểm là loss đo thật trong results/; không có parabola fit cho ngân sách này."
        )
    else:
        st.info("Không có run hoàn tất trong results/ tại ngân sách này.")

    run_key = (
        prompt, budget, seed, temperature, top_k, max_new, n_stories, greedy,
        tuple(roles[role]["run_id"] if roles[role] else None for role in logic.ROLE_KEYS),
    )
    if st.session_state.get("generation_key") != run_key:
        st.session_state.pop("generation_result", None)
        st.session_state["trace_step"] = 0
        st.session_state["trace_playing"] = False

    if st.button("Phân tích câu và viết tiếp", type="primary", width="stretch"):
        if not prompt.strip() or len(input_ids) < 1:
            st.info("Hãy nhập ít nhất một từ tiếng Anh để mô hình có ngữ cảnh.")
        elif not available_roles:
            st.warning("Không có checkpoint phù hợp để sinh văn bản.")
        else:
            result: dict[str, Any] = {"roles": {}}
            device_name = "cpu"
            try:
                with st.spinner("Các mô hình đang lần lượt đoán token tiếp theo và viết truyện..."):
                    for role in available_roles:
                        record = roles[role]
                        model = cached_model(str(record["checkpoint"]), device_name)
                        result["roles"][role] = {
                            "next": logic.next_token_topk(model, tokenizer, prompt, k=5),
                            "trace": logic.generate_trace(
                                model, tokenizer, prompt, seed, temperature,
                                top_k, max_new, greedy,
                            ),
                            "nll": logic.text_nll(model, tokenizer, prompt),
                            "stories": [
                                {
                                    "seed": seed + index,
                                    "trace": logic.generate_trace(
                                        model, tokenizer, prompt, seed + index,
                                        temperature, top_k, max_new, greedy,
                                    ),
                                }
                                for index in range(n_stories)
                            ],
                        }
            except (ValueError, RuntimeError, FileNotFoundError) as error:
                st.error(f"Không thể chạy mô hình: {error}")
            else:
                st.session_state.generation_result = result
                st.session_state.generation_key = run_key

    result = st.session_state.get("generation_result")
    if result and st.session_state.get("generation_key") == run_key:
        st.header("A. Mỗi mô hình đoán từ tiếp theo là gì?")
        st.caption(
            "Mỗi thanh là xác suất (%) của một trong 5 token có khả năng cao nhất."
        )
        columns = st.columns(3)
        for column, role in zip(columns, logic.ROLE_KEYS):
            with column:
                st.subheader(logic.ROLE_NAMES[role])
                if role not in result["roles"]:
                    st.info("Chưa có checkpoint.")
                    continue
                next_result = result["roles"][role]["next"]
                top = next_result["top"]
                st.bar_chart(
                    pd.DataFrame({
                        "Token": [row["token"] for row in top],
                        "Xác suất (%)": [100 * row["probability"] for row in top],
                    }).set_index("Token"),
                    horizontal=True,
                )
                equivalent_choices = math.exp(next_result["entropy_nats"])
                st.write(
                    f"**Độ phân vân ≈ đang chọn giữa khoảng "
                    f"{equivalent_choices:,.0f} token/từ.**"
                )
                st.caption("Mô hình chỉ làm một việc: đoán token kế tiếp.")
        st.caption(
            "Độ phân vân được tính bằng exp(entropy); đây là số lựa chọn tương đương, "
            "không phải số từ trong câu."
        )

        st.header("B. Viết tiếp từng bước")
        trace_lengths = [
            len(result["roles"][role]["trace"])
            for role in available_roles if role in result["roles"]
        ]
        max_trace_step = max(trace_lengths, default=0)
        st.caption("Nền xanh: câu bạn nhập. Nền vàng: phần mô hình viết thêm.")

        @st.fragment(
            run_every=0.5 if st.session_state.get("trace_playing", False) else None
        )
        def render_trace_step():
            if st.session_state.get("trace_playing", False):
                next_step = st.session_state.get("trace_step", 0) + 1
                if next_step >= max_trace_step:
                    st.session_state["trace_step"] = max_trace_step
                    st.session_state["trace_playing"] = False
                    st.rerun(scope="app")
                st.session_state["trace_step"] = next_step

            st.session_state["trace_step"] = min(
                st.session_state.get("trace_step", 0), max_trace_step
            )
            selected_step = st.slider(
                "Xem bước sinh t",
                0,
                max_trace_step,
                value=st.session_state.get("trace_step", 0),
            )
            st.session_state["trace_step"] = selected_step
            play_column, stop_column, _ = st.columns([1, 1, 6])
            if play_column.button("Phát", disabled=max_trace_step == 0, key="trace_play"):
                st.session_state["trace_step"] = 0
                st.session_state["trace_playing"] = True
                st.rerun(scope="app")
            if stop_column.button("Dừng", key="trace_stop"):
                st.session_state["trace_playing"] = False
                st.rerun(scope="app")

            columns = st.columns(3)
            for column, role in zip(columns, logic.ROLE_KEYS):
                with column:
                    st.subheader(logic.ROLE_NAMES[role])
                    if role not in result["roles"]:
                        st.info("Chưa có checkpoint.")
                        continue
                    trace = result["roles"][role]["trace"]
                    st.markdown("**Bạn nhập**")
                    st.markdown(
                        f'<span style="background:#dceeff;padding:3px 5px">'
                        f'{html.escape(prompt)}</span>',
                        unsafe_allow_html=True,
                    )
                    if selected_step == 0 or not trace:
                        st.write("Chưa sinh token nào.")
                        continue
                    item = trace[min(selected_step, len(trace)) - 1]
                    st.markdown("**Top-5 dự đoán:**")
                    st.dataframe(pd.DataFrame([
                        {"Token": row["token"], "Xác suất": f"{row['probability']:.1%}"}
                        for row in item["top"]
                    ]), width="stretch", hide_index=True)
                    st.code(item["chosen"])
                    st.markdown("**Mô hình viết thêm đến bước này**")
                    st.markdown(
                        f'<span style="background:#fff0c2;padding:3px 5px">'
                        f'{html.escape(item["generated_text"])}</span>',
                        unsafe_allow_html=True,
                    )

        render_trace_step()

        st.header("C. Truyện hoàn chỉnh — giữ nguyên mọi lần sinh")
        columns = st.columns(3)
        for column, role in zip(columns, logic.ROLE_KEYS):
            with column:
                st.subheader(logic.ROLE_NAMES[role])
                if role not in result["roles"]:
                    st.info("Chưa có checkpoint.")
                    continue
                for story in result["roles"][role]["stories"]:
                    generated_text = (
                        story["trace"][-1]["generated_text"] if story["trace"] else ""
                    )
                    with st.container(border=True):
                        st.caption(f"Seed sinh: {story['seed']}")
                        st.caption("Bạn nhập")
                        st.markdown(
                            f'<span style="background:#dceeff;padding:3px 5px">'
                            f'{html.escape(prompt)}</span>',
                            unsafe_allow_html=True,
                        )
                        st.caption("Mô hình viết thêm")
                        st.markdown(
                            f'<span style="background:#fff0c2;padding:3px 5px">'
                            f'{html.escape(generated_text)}</span>',
                            unsafe_allow_html=True,
                        )


    st.header("D. Thang điểm khách quan")
    if result and st.session_state.get("generation_key") == run_key:
        st.subheader("D1. Độ dễ đoán của câu nhập")
        columns = st.columns(3)
        for column, role in zip(columns, logic.ROLE_KEYS):
            with column:
                st.markdown(f"**{logic.ROLE_NAMES[role]}**")
                if role in result["roles"]:
                    nll = result["roles"][role]["nll"]
                    st.metric("NLL / token", f"{nll['loss']:.4f}")
                    st.caption(
                        f"NLL của câu nhập, đo trên {nll['tokens']} token, "
                        "không chấm phần mô hình viết tiếp."
                    )
                else:
                    st.caption("Chưa có checkpoint.")
        st.warning("Câu ngắn thì NLL dao động mạnh; NLL thấp hơn chỉ nói câu này tự nhiên hơn với mô hình.")
        st.caption(
            "Nats/token là mức bất ngờ trung bình của mô hình cho mỗi token; "
            "số càng thấp thì token đó càng dễ được dự đoán."
        )

    st.subheader("D2. Kiểm tra cố định trên 200 câu mở đầu")
    st.write(
        "Tập được lấy từ validation TinyStories; loại toàn bộ truyện trùng token và "
        "trùng 32 token đầu với train. Điểm là NLL trung bình token phần tiếp nối."
    )
    if not logic.EVAL_CACHE_PATH.is_file():
        if st.button("Tạo cache 200 câu đã lọc trùng"):
            try:
                with st.spinner("Đang quét train và lọc trùng toàn bộ truyện validation..."):
                    cache_path = logic.build_eval_cache()
                st.success(f"Cache đã tạo: {cache_path.relative_to(ROOT)}")
                st.rerun()
            except (FileNotFoundError, ValueError, OSError) as error:
                st.error(f"Không tạo được cache: {error}")
    else:
        counts = eval_payload.get("counts", {})
        st.caption(
            f"Đã lọc {counts.get('filtered_duplicates', 0):,} truyện trùng/overlap; "
            f"còn {counts.get('eligible_after_filtering', 0):,} truyện đủ điều kiện. "
            f"Cache dùng {len(eval_payload['examples'])} câu."
        )
        if st.button("Tính D2 cho các checkpoint đang chọn", key="evaluate_d2"):
            evaluation_records = [roles[role] for role in available_roles]
            try:
                with st.spinner("Đang chấm NLL trên 200 câu — có thể mất một lúc..."):
                    metric_vectors = logic.cached_eval_metrics(
                        evaluation_records, eval_payload,
                        device="cpu",
                    )
                st.session_state.d2_budget = budget
                st.session_state.d2_seed = seed
                st.session_state.d2_run_ids = [record["run_id"] for record in evaluation_records]
                st.session_state.d2_vectors = metric_vectors
                st.session_state.d2_source_signature = eval_payload.get("source_signature")
                st.session_state.d2_checkpoint_hashes = selected_checkpoint_hashes
                d2_vectors.update(metric_vectors)
                st.rerun()
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
                st.error(f"Không tính được D2: {error}")

    session_d2_vectors = st.session_state.get("d2_vectors")
    if (
        session_d2_vectors
        and st.session_state.get("d2_budget") == budget
        and st.session_state.get("d2_seed") == seed
        and eval_payload is not None
        and st.session_state.get("d2_source_signature")
        == eval_payload.get("source_signature")
        and st.session_state.get("d2_checkpoint_hashes")
        == selected_checkpoint_hashes
    ):
        d2_vectors.update(session_d2_vectors)
    if d2_vectors:
        metric_rows = []
        for role in available_roles:
            record = roles[role]
            values = d2_vectors.get(record["run_id"])
            if values:
                metric_rows.append({
                    "role": role,
                    "record": record,
                    "mean": float(np.mean(values)),
                    "values": values,
                })
        if metric_rows:
            st.dataframe(pd.DataFrame([
                {
                    "Vai": logic.ROLE_NAMES[row["role"]],
                    "Mô hình": row["record"]["model"],
                    "NLL trung bình": f"{row['mean']:.4f}",
                    "Seed": row["record"]["seed"],
                    "Số seed": 1,
                    "Số câu": len(row["values"]),
                }
                for row in metric_rows
            ]), width="stretch", hide_index=True)
            reference = next((row for row in metric_rows if row["role"] == "paper"), None)
            if reference:
                for row in metric_rows:
                    if row["role"] == "paper":
                        continue
                    comparison = logic.summarize_eval_comparison(
                        reference["values"], row["values"]
                    )
                    low, high = comparison["wilson_95"]
                    st.write(
                        f"**Gần N_opt so với {logic.ROLE_NAMES[row['role']]}:** "
                        f"thắng {comparison['wins']}/{comparison['total']} câu "
                        f"({comparison['win_rate']:.1%}; Wilson 95% "
                        f"{low:.1%}–{high:.1%}). Các trường hợp hòa được tính là không thắng."
                    )
                    st.caption(
                        f"Chênh lệch loss trung bình theo cặp (mô hình còn lại − gần N_opt): "
                        f"{comparison['mean_paired_delta']:+.4f} nats/token."
                    )
                    st.session_state[f"d2_cmp_{row['role']}"] = comparison
        else:
            st.info("Chưa có checkpoint vai nào để tính D2.")

    st.subheader("D3. Loss validation đo thật theo compute và vai")
    st.caption(
        f"Mỗi ngân sách dùng checkpoint đúng vai ở seed {seed}; nếu thiếu checkpoint "
        "thì để trống, không thay bằng run khác."
    )
    d3_history = logic.role_budget_history(seed)
    if d3_history:
        d3_table = pd.DataFrame([
            {
                "Compute C": row["budget"],
                "Vai": logic.ROLE_NAMES[row["role"]],
                "Mô hình": row["model"],
                "N tham số": row["N"],
                "D token": row["D"],
                "Loss validation": row["loss"],
                "Seed": row["seed"],
                "Số seed": row["seed_count"],
            }
            for row in d3_history
        ])
        d3_formatters = {
            "Compute C": "{:.0e}",
            "N tham số": "{:,.0f}",
            "D token": "{:,.0f}",
            "Loss validation": "{:.4f}",
            "Seed": "{:.0f}",
            "Số seed": "{:.0f}",
        }
        for column, format_string in d3_formatters.items():
            d3_table[column] = d3_table[column].map(
                lambda value, fmt=format_string: (
                    "" if pd.isna(value) else fmt.format(value)
                )
            )
        d3_table["Mô hình"] = d3_table["Mô hình"].fillna("")
        st.dataframe(d3_table, hide_index=True, width="stretch")

        plotted_rows = [row for row in d3_history if row["loss"] is not None]
        if plotted_rows:
            budgets = sorted({row["budget"] for row in d3_history})
            c_min, c_max = budgets[0], budgets[-1]
            c_padding = math.exp(
                max(math.log(c_max / c_min) * 0.06, math.log(1.08))
            )
            c_domain = [c_min / c_padding, c_max * c_padding]
            losses = [float(row["loss"]) for row in plotted_rows]
            loss_min, loss_max = min(losses), max(losses)
            loss_padding = max(
                (loss_max - loss_min) * 0.08,
                abs((loss_min + loss_max) / 2) * 0.02,
                0.02,
            )
            loss_domain = [loss_min - loss_padding, loss_max + loss_padding]

            line_rows = []
            for role in logic.ROLE_KEYS:
                role_rows = [
                    row for row in d3_history if row["role"] == role
                ]
                segment_number = 0
                previous_index = None
                for index, row in enumerate(role_rows):
                    if row["loss"] is None:
                        previous_index = None
                        continue
                    if previous_index is None or index != previous_index + 1:
                        segment_number += 1
                    line_rows.append({
                        "C": row["budget"],
                        "loss": row["loss"],
                        "vai": logic.ROLE_NAMES[role],
                        "model": row["model"],
                        "N": row["N"],
                        "D": row["D"],
                        "seed": row["seed"],
                        "segment": f"{role}-{segment_number}",
                    })
                    previous_index = index

            d3_chart = alt.Chart(pd.DataFrame(line_rows)).mark_line(
                point=True, clip=True
            ).encode(
                x=alt.X(
                    "C:Q",
                    scale=alt.Scale(type="log", domain=c_domain, nice=False),
                    axis=alt.Axis(title="Compute C (FLOPs, thang log)"),
                ),
                y=alt.Y(
                    "loss:Q",
                    scale=alt.Scale(domain=loss_domain, zero=False, nice=False),
                    axis=alt.Axis(title="Loss validation đo thật"),
                ),
                color=alt.Color(
                    "vai:N",
                    title="Vai",
                    sort=[logic.ROLE_NAMES[role] for role in logic.ROLE_KEYS],
                ),
                detail=alt.Detail("segment:N"),
                order=alt.Order("C:Q", sort="ascending"),
                tooltip=[
                    alt.Tooltip("C:Q", title="Compute", format=".1e"),
                    alt.Tooltip("vai:N", title="Vai"),
                    alt.Tooltip("model:N", title="Mô hình"),
                    alt.Tooltip("N:Q", title="Tham số", format=",.0f"),
                    alt.Tooltip("D:Q", title="Token", format=",.0f"),
                    alt.Tooltip("loss:Q", title="Loss", format=".4f"),
                    alt.Tooltip("seed:Q", title="Seed", format=".0f"),
                ],
            ).properties(
                height=350,
                title=f"Loss theo compute ở seed {seed}",
            ).interactive()
            st.altair_chart(d3_chart, width="stretch")
        else:
            st.info("Chưa có checkpoint vai nào để vẽ D3.")
    else:
        st.info("Chưa có ngân sách IsoFLOP hợp lệ để lập bảng D3.")

    with st.expander("Giả định và giới hạn", expanded=True):
        st.markdown(
            """
            - Đây là GPT nhỏ, khoảng 0,46–51,8 triệu tham số, train trên TinyStories;
              không đại diện trực tiếp cho LLM lớn.
            - Một ví dụ viết tiếp không chứng minh quy luật scaling; hãy xem loss
              trên 200 câu ở D2.
            - IsoFLOP `N_opt` và hệ số scaling thực đo của nhóm có thể khác con số
              trong bài báo gốc. Vai “gần tối ưu” là checkpoint khả dụng gần fit
              IsoFLOP nhất, không nhất thiết đúng chính xác N_opt.
            - Seed thực tế được đọc từ JSON/checkpoint. Seed 0 là một lần chạy;
              nếu thiếu nhiều seed, không thể ước lượng độ bất định đáng tin.
            - Ngoài miền truyện thiếu nhi, cả ba mô hình có thể viết kém.
            - Không đổi checkpoint để lấp vai hoặc mượn checkpoint từ ngân sách
              khác. Vai thiếu checkpoint được hiển thị rõ.
            - Loss thấp hơn là thước đo khả năng dự đoán token trên tập/văn bản này,
              không phải đánh giá toàn diện độ hay hoặc độ đúng của câu chuyện.
            - Mốc tham khảo từ Chinchilla, Bảng 3, là khoảng 20.2 token/tham số;
              đây không phải kết quả đo của nhóm.
            """
        )
        if eval_payload is not None:
            filtered_count = eval_payload.get("counts", {}).get("filtered_duplicates", 0)
            st.write(
                f"Tập validation đã loại **{filtered_count:,}** truyện bị trùng/overlap "
                "với train trước khi lấy 200 câu."
            )
            compared_roles = []
            for role in available_roles:
                record = roles[role]
                filtered_values = d2_vectors.get(record["run_id"])
                if not filtered_values:
                    continue
                filtered_loss = float(np.mean(filtered_values))
                full_loss = float(record["eval_loss"])
                difference = filtered_loss - full_loss
                compared_roles.append(role)
                st.write(
                    f"**{logic.ROLE_NAMES[role]}:** NLL trên 200 câu đã lọc "
                    f"{filtered_loss:.4f}; NLL validation toàn bộ theo results/ "
                    f"{full_loss:.4f}; chênh {difference:+.4f} nats/token."
                )
            if compared_roles:
                st.caption(
                    "Đây là đối chiếu đo thật, nhưng D2 chấm tiếp nối 16+48 token "
                    "trên 200 câu, còn results/ ghi loss trên toàn validation; "
                    "vì vậy chênh lệch không thể quy riêng cho bước lọc trùng."
                )
            else:
                st.info(
                    "So sánh NLL trên 200 câu đã lọc với toàn validation sẽ hiện sau "
                    "khi tính D2 cho các checkpoint đang chọn."
                )
