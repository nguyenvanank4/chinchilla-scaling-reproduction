from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extension"))

import dashboard_logic as logic


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx = 64
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, token_ids):
        batch, seq = token_ids.shape
        logits = torch.zeros(batch, seq, 4096, device=token_ids.device)
        logits[..., 15] = 2.0 + self.anchor
        logits[..., 23] = 1.0
        logits[..., 0] = -1.0
        return logits


@pytest.fixture(scope="module")
def tokenizer():
    return logic.load_tokenizer()


def test_next_token_topk_probabilities_and_entropy(tokenizer):
    result = logic.next_token_topk(ToyModel(), tokenizer, "Once upon a time", k=5)

    assert 0.0 <= result["full_probability_sum"] <= 1.000001
    assert result["full_probability_sum"] == pytest.approx(1.0, abs=1e-6)
    assert result["entropy_nats"] > 0
    assert len(result["top"]) == 5
    assert all(0.0 <= row["probability"] <= 1.0 for row in result["top"])
    assert sum(row["probability"] for row in result["top"]) <= 1.0


def test_generation_is_seeded_and_greedy_ignores_seed(tokenizer):
    model = ToyModel()
    first = logic.generate_trace(
        model, tokenizer, "Once upon a time", 73, 0.8, 40, 12, False,
    )
    second = logic.generate_trace(
        model, tokenizer, "Once upon a time", 73, 0.8, 40, 12, False,
    )
    assert [row["chosen_id"] for row in first] == [row["chosen_id"] for row in second]

    greedy_a = logic.generate_trace(
        model, tokenizer, "Once upon a time", 1, 0.8, 40, 12, True,
    )
    greedy_b = logic.generate_trace(
        model, tokenizer, "Once upon a time", 987, 0.8, 40, 12, True,
    )
    assert [row["chosen_id"] for row in greedy_a] == [row["chosen_id"] for row in greedy_b]
    assert first[0]["generated_text"]


def test_repository_tokenizer_roundtrip(tokenizer):
    assert logic.tokenizer_roundtrip(tokenizer)


def test_roles_use_same_budget_and_respect_target_ranges():
    profile = {"C": 1e14, "N_opt": 1_000.0, "status": "ok"}
    records = [
        {"C": 1e14, "seed": 0, "N": 1_000.0, "model": "near"},
        {"C": 1e14, "seed": 0, "N": 4_000.0, "model": "large"},
        {"C": 1e14, "seed": 0, "N": 250.0, "model": "small"},
        # A much closer checkpoint from another budget must be ignored.
        {"C": 1e15, "seed": 0, "N": 1_010.0, "model": "other-budget"},
    ]
    with patch.object(logic, "_load_iso_profiles", return_value=[profile]), \
            patch.object(logic, "find_checkpoints", return_value=records):
        selected = logic.pick_roles(1e14, seed=0)

    assert selected["paper"]["model"] == "near"
    assert selected["large"]["model"] == "large"
    assert selected["small"]["model"] == "small"
    assert selected["large"]["N"] > selected["small"]["N"]
    assert all(selected[role]["C"] == 1e14 for role in logic.ROLE_KEYS)


def test_default_budget_prefers_three_roles_then_largest_budget():
    def role_map(budget, seed):
        counts = {1e14: 3, 1e15: 2, 1e16: 2}
        return {
            role: ({"budget": budget} if index < counts[budget] else None)
            for index, role in enumerate(logic.ROLE_KEYS)
        }

    with patch.object(logic, "pick_roles", side_effect=role_map):
        assert logic.choose_default_budget([1e14, 1e15, 1e16]) == 1e14

    with patch.object(
        logic,
        "pick_roles",
        side_effect=lambda budget, seed: {
            "paper": {"budget": budget},
            "large": {"budget": budget},
            "small": None,
        },
    ):
        assert logic.choose_default_budget([1e14, 1e16]) == 1e16


def test_missing_small_role_explains_grid_distance_from_quarter_optimum():
    profile = {"C": 1e14, "N_opt": 1_000.0, "status": "ok"}
    checkpoint = {
        "C": 1e14,
        "seed": 0,
        "N": 700.0,
        "model": "smallest",
        "run_id": "C1e14_small",
    }
    with patch.object(logic, "_load_iso_profiles", return_value=[profile]), \
            patch.object(logic, "find_completed_runs", return_value=[checkpoint]), \
            patch.object(logic, "find_checkpoints", return_value=[checkpoint]):
        reason = logic.missing_role_reason(1e14, "small", seed=0)

    assert "N/N_opt=0.700" in reason
    assert "mục tiêu là 0.250" in reason
    assert "2.80 lần mục tiêu" in reason


def test_missing_role_distinguishes_run_log_without_checkpoint():
    profile = {"C": 1e16, "N_opt": 1_000.0, "status": "ok"}
    run = {"N": 4_000.0, "C": 1e16, "seed": 0}
    with patch.object(logic, "_load_iso_profiles", return_value=[profile]), \
            patch.object(logic, "find_completed_runs", return_value=[run]), \
            patch.object(logic, "find_checkpoints", return_value=[]):
        reason = logic.missing_role_reason(1e16, "large", seed=0)

    assert "Có run log trong vùng mục tiêu" in reason
    assert "thiếu tệp checkpoint" in reason


def test_seed_warning_uses_available_variability_and_respects_d2():
    paper = {"model": "S2", "count": 2, "mean": 2.0, "std": 0.1}
    large = {"model": "S4", "count": 1, "mean": 2.4, "std": None}
    d2_clear = {"wilson_95": [0.8, 0.95]}
    assessment = logic.seed_comparison_assessment(paper, large, d2_clear)

    assert "S4 mới có 1 seed" in assessment["single_seed_note"]
    assert "lớn hơn 4.00 lần" in assessment["single_seed_note"]
    assert assessment["warning"] is None

    close = {**large, "mean": 2.05}
    inconclusive = logic.seed_comparison_assessment(
        paper, close, {"wilson_95": [0.4, 0.6]}
    )
    assert inconclusive["uncertain"]
    assert "nhỏ hơn độ lệch chuẩn" in inconclusive["warning"]


def test_eval_cache_removes_full_and_prefix_duplicates(tokenizer, tmp_path):
    base = tokenizer.encode(
        "Once upon a time a little mouse found a shiny key in the old garden. "
        "She carried it home and showed it to her kind friend. They walked "
        "through the village, told everyone the story, and enjoyed a big feast."
    ).ids
    assert len(base) >= 32
    prefix_duplicate = base[:32] + tokenizer.encode(
        " A different ending happened beside the river."
    ).ids
    unique_stories = [
        tokenizer.encode(
            f"On a bright morning, child number {number} visited a friendly "
            "dragon and shared a basket of apples with the village."
        ).ids
        for number in range(5)
    ]

    def write_stories(path, stories):
        tokens = [token for story in stories for token in (*story, logic.EOS_ID)]
        import numpy as np
        np.asarray(tokens, dtype=np.uint16).tofile(path)

    train_path = tmp_path / "train.bin"
    val_path = tmp_path / "val.bin"
    tokenizer_path = logic.DATA_DIR / "tokenizer.json"
    cache_path = tmp_path / "cache" / "eval.json"
    write_stories(train_path, [base])
    write_stories(val_path, [base, prefix_duplicate, *unique_stories])

    result_path = logic.build_eval_cache(
        train_path=train_path,
        val_path=val_path,
        tokenizer_path=tokenizer_path,
        cache_path=cache_path,
        n_examples=3,
        prompt_tokens=8,
        target_tokens=16,
    )
    payload = logic._read_json(result_path)

    assert payload["counts"]["full_story_duplicates"] == 1
    assert payload["counts"]["prefix32_duplicates"] == 2
    assert payload["counts"]["filtered_duplicates"] == 2
    assert payload["counts"]["eligible_after_filtering"] == len(unique_stories)
    assert len(payload["examples"]) == 3


def test_d2_cache_key_changes_when_checkpoint_content_changes(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint-before-retrain")
    record = {"run_id": "same-run-id", "checkpoint": checkpoint}
    payload = {"source_signature": {"dataset": "fixed"}}

    before = logic._model_eval_cache_key(record, payload)
    checkpoint.write_bytes(b"checkpoint-after-retraining-with-new-weights")
    after = logic._model_eval_cache_key(record, payload)

    assert before != after


def test_role_budget_history_keeps_missing_roles_blank_and_budget_local():
    profiles = [
        {"C": 1e14, "status": "ok"},
        {"C": 1e16, "status": "ok"},
    ]

    def selected_roles(budget, seed):
        assert seed == 42
        paper = {
            "run_id": f"paper-{budget:g}",
            "model": "S2",
            "N": 1_000.0,
            "D": 10_000.0,
            "eval_loss": 2.0,
            "seed": seed,
        }
        return {
            "paper": paper,
            "large": None if budget == 1e14 else {
                **paper,
                "run_id": "large-1e16",
                "model": "S7",
            },
            "small": None,
        }

    with patch.object(logic, "_load_iso_profiles", return_value=profiles), \
            patch.object(logic, "pick_roles", side_effect=selected_roles):
        history = logic.role_budget_history(seed=42)

    assert len(history) == 6
    assert [row["budget"] for row in history[::3]] == [1e14, 1e16]
    assert history[1]["model"] is None
    assert history[1]["loss"] is None
    assert history[4]["model"] == "S7"
    assert history[2]["seed_count"] is None


def _dashboard_app() -> AppTest:
    return AppTest.from_file(str(ROOT / "extension" / "dashboard.py"), default_timeout=90)


def test_dashboard_starts_with_default_prompt():
    app = _dashboard_app().run()
    assert not app.exception
    budget_select = next(
        selectbox for selectbox in app.selectbox
        if selectbox.label == "Ngân sách compute chung"
    )
    assert budget_select.value == 1e16
    assert app.text_input[-1].value == "Once upon a time, a little girl found"
    assert any("D3. Loss validation đo thật theo compute và vai" in item.value
               for item in app.subheader)
    d3_table = next(
        element.value for element in app.dataframe
        if "Compute C" in element.value.columns and "Vai" in element.value.columns
    )
    missing_small_role = d3_table.loc[
        d3_table["Vai"] == logic.ROLE_NAMES["small"]
    ].iloc[0]
    assert missing_small_role["Compute C"] == "1e+14"
    assert missing_small_role["Mô hình"] == ""
    assert missing_small_role["N tham số"] == ""
    assert missing_small_role["Loss validation"] == ""
    sample_button = next(
        button for button in app.button
        if button.label == "The little rabbit opened the"
    )
    sample_button.click().run()
    assert not app.exception
    assert app.text_input[-1].value == "The little rabbit opened the"


def test_dashboard_handles_empty_prompt():
    app = _dashboard_app().run()
    app.text_input[-1].set_value("").run()
    assert not app.exception


def test_dashboard_handles_overlong_prompt():
    app = _dashboard_app().run()
    app.text_input[-1].set_value("Once upon a time " * 80).run()
    assert not app.exception
    assert any("giới hạn demo là 60 token" in warning.value for warning in app.warning)


def test_dashboard_generates_trace_and_shows_play_control():
    app = _dashboard_app().run()
    app.slider[2].set_value(2)
    app.slider[3].set_value(1).run()
    analyze_button = next(
        button for button in app.button
        if button.label == "Phân tích câu và viết tiếp"
    )
    analyze_button.click().run()

    assert not app.exception
    assert any(
        "D1. Độ dễ đoán của câu nhập" in item.value
        for item in app.subheader
    )
    section_order = [item.value for item in app.subheader]
    assert section_order.index("D1. Độ dễ đoán của câu nhập") < section_order.index(
        "D2. Kiểm tra cố định trên 200 câu mở đầu"
    )
    assert any(
        "NLL của câu nhập, đo trên" in item.value
        and "không chấm phần mô hình viết tiếp" in item.value
        for item in app.caption
    )
    assert any(slider.label == "Xem bước sinh t" and slider.value == 0 for slider in app.slider)
    play_button = next(button for button in app.button if button.label == "Phát")
    play_button.click().run()
    assert not app.exception
    assert any(
        slider.label == "Xem bước sinh t" and slider.value > 0
        for slider in app.slider
    )


def test_dashboard_shows_missing_role_without_cross_budget_fallback():
    app = _dashboard_app().run()
    budget_select = next(
        selectbox for selectbox in app.selectbox
        if selectbox.label == "Ngân sách compute chung"
    )
    budget_options = list(budget_select.options)
    budget_label = next(option for option in budget_options if option.startswith("1e+14"))
    budget_select.set_value(budget_label).run()
    assert not app.exception
    assert budget_select.value == budget_label
    assert logic.pick_roles(1e14, seed=0)["small"] is None
    assert any("Lưới checkpoint không có mô hình đủ gần N_opt/4" in warning.value for warning in app.warning)


def test_pick_roles_uses_only_local_budget_logs_and_checkpoints(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"
    results_dir.mkdir()
    models_dir.mkdir()
    profile_path = tmp_path / "profile.json"
    monkeypatch.setattr(logic, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(logic, "MODELS_DIR", models_dir)
    monkeypatch.setattr(logic, "ISO_PROFILE_PATH", profile_path)

    def write_profile(n_opt):
        profile_path.write_text(
            json.dumps([
                {"status": "ok", "C": 1e15, "N_opt": n_opt}
            ]),
            encoding="utf-8",
        )

    def write_run(name, budget, n_params, *, checkpoint=False, seed=0):
        result = {
            "status": "completed",
            "compute": {"C_target": budget, "D_tokens": 10_000},
            "model": {"name": name, "N_total": n_params},
            "results": {"final_eval_loss": 2.0},
            "runtime": {"seed": seed},
        }
        (results_dir / f"{name}.json").write_text(
            json.dumps(result),
            encoding="utf-8",
        )
        if checkpoint:
            (models_dir / f"{name}.pt").write_bytes(b"")

    for name, n_params, has_checkpoint in (
        ("C1e15_S1", 500_000, False),
        ("C1e15_S2", 835_584, True),
        ("C1e15_S3", 1_703_936, True),
        ("C1e15_S4", 3_440_640, False),
        ("C1e15_S5", 7_340_032, True),
    ):
        write_run(name, 1e15, n_params, checkpoint=has_checkpoint)
    write_profile(2.13e6)

    roles = logic.pick_roles(1e15, seed=0)
    assert roles["small"]["run_id"] == "C1e15_S2"
    assert roles["paper"]["run_id"] == "C1e15_S3"
    assert roles["large"]["run_id"] == "C1e15_S5"

    (models_dir / "C1e15_S4.pt").write_bytes(b"")
    assert logic.pick_roles(1e15, seed=0)["paper"]["run_id"] == "C1e15_S3"

    write_profile(2.5e6)
    assert logic.pick_roles(1e15, seed=0)["paper"]["run_id"] == "C1e15_S4"

    write_profile(2.13e6)
    (models_dir / "C1e15_S5.pt").unlink()
    write_run("C1e16_S5", 1e16, 7_340_032, checkpoint=True)
    roles = logic.pick_roles(1e15, seed=0)
    assert roles["large"] is None
    reason = logic.missing_role_reason(1e15, "large", seed=0)
    assert "thiếu tệp checkpoint" in reason
    assert [row["run_id"] for row in logic.find_checkpoints(1e16)] == [
        "C1e16_S5"
    ]

    absent_seed = logic.pick_roles(1e15, seed=17)
    assert all(absent_seed[role] is None for role in logic.ROLE_KEYS)
    seed_reason = logic.missing_role_reason(1e15, "paper", seed=17)
    assert "seed 0" in seed_reason
    assert "không có checkpoint cho seed 17" in seed_reason
