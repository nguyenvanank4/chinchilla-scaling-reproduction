from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from extension import dashboard_logic as logic
from extension.demo_logic import fmt_vi, load_generation_snapshot

ROOT = Path(__file__).resolve().parents[1]


def _dashboard_app() -> AppTest:
    return AppTest.from_file(
        ROOT / "extension" / "dashboard.py", default_timeout=120
    )


def test_dashboard_is_a_compact_generation_demo_without_charts_or_tabs():
    app = _dashboard_app().run()

    assert not app.exception
    assert [item.value for item in app.title] == [
        "Demo mô hình viết tiếp câu chuyện"
    ]
    assert not app.tabs
    assert not app.expander
    assert not app.get("altair_chart")
    assert any(item.label == "Câu mở đầu" for item in app.text_input)
    assert any(item.label == "Viết tiếp câu chuyện" for item in app.button)

    roles = logic.pick_roles(1e15, seed=0)
    losses = [item.value for item in app.metric if item.label == "Loss validation"]
    assert len(losses) == 3
    for role in ("small", "paper", "large"):
        record = roles[role]
        assert record is not None
        assert fmt_vi(record["eval_loss"], nd=4) in losses
    rendered_text = " ".join(
        item.value for item in (*app.caption, *app.markdown)
    )
    assert "IsoFLOP" not in rendered_text
    assert "Appendix F" not in rendered_text
    assert "không suy ra kết quả" not in rendered_text


def test_dashboard_generates_and_restores_three_cpu_completions():
    app = _dashboard_app().run()
    prompt = "Once upon a time, a little girl found"
    app.text_input[0].set_value(prompt).run()
    next(
        button for button in app.button
        if button.label == "Viết tiếp câu chuyện"
    ).click().run(timeout=120)

    assert not app.exception
    result = app.session_state["demo_generation"]
    assert result["prompt"] == prompt
    assert result["seed"] == 0
    assert result["temperature"] == 0.8
    assert result["top_k"] == 40
    assert result["max_new"] in {120, 80, 60, 40, 20}
    assert result["elapsed_seconds"] < 20
    assert set(result["stories"]) == {"small", "paper", "large"}
    assert all(result["stories"].values())

    snapshot = load_generation_snapshot(
        ROOT / "extension" / "cache" / "last_generation.json"
    )
    assert snapshot is not None
    assert snapshot["prompt"] == prompt

    next(
        button for button in app.button
        if button.label == "Dùng kết quả đã lưu"
    ).click().run()
    assert not app.exception
    assert app.session_state["demo_generation_from_cache"] is True
    assert any(
        "Kết quả đã lưu lúc" in item.value for item in app.caption
    )
