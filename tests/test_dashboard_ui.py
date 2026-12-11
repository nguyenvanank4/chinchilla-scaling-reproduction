from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from extension import dashboard_logic as logic
from extension.demo_logic import fmt_vi

ROOT = Path(__file__).resolve().parents[1]


def test_main_story_tab_renders_live_1e15_roles_in_vietnamese_format():
    app = AppTest.from_file(
        ROOT / "extension" / "dashboard.py", default_timeout=90
    ).run()

    assert not app.exception
    labels = [tab.label for tab in app.tabs]
    assert labels[0] == "Câu chuyện chính"
    assert labels[-1] == "Chi tiết"
    assert "Cùng compute, nên tăng mô hình hay tăng dữ liệu?" in [
        header.value for header in app.header
    ]
    assert any(item.label == "Câu mở đầu" for item in app.text_input)
    assert any(button.label == "Viết tiếp ba truyện" for button in app.button)
    assert "Tỷ lệ thắng trên 200 truyện holdout" in [
        item.value for item in app.subheader
    ]
    assert "Kết luận từ số liệu" in [item.value for item in app.subheader]

    roles = logic.pick_roles(1e15, seed=0)
    n_values = [
        metric.value for metric in app.metric if metric.label == "N (tham số)"
    ]
    loss_values = [
        metric.value for metric in app.metric if metric.label == "Eval loss"
    ]
    for role in logic.ROLE_KEYS:
        record = roles[role]
        assert record is not None
        assert fmt_vi(record["N"], nd=0) in n_values
        assert fmt_vi(record["eval_loss"], nd=4) in loss_values
        assert f"{record['eval_loss']:.4f}" not in loss_values


def test_main_story_generation_uses_cpu_and_shows_measured_runtime():
    app = AppTest.from_file(
        ROOT / "extension" / "dashboard.py", default_timeout=120
    ).run()
    app.text_input[0].set_value("Once upon a time, a little girl found").run()
    generate = next(
        button for button in app.button if button.label == "Viết tiếp ba truyện"
    )
    generate.click().run(timeout=120)

    assert not app.exception
    result = app.session_state["main_generation"]
    assert set(result["stories"]) == set(logic.ROLE_KEYS)
    assert all(result["stories"][role] for role in logic.ROLE_KEYS)
    assert result["seed"] == 0
    assert result["temperature"] == 0.8
    assert result["top_k"] == 40
    assert result["max_new"] in {120, 80, 60, 40, 20}
    assert result["elapsed_seconds"] < 20
    assert any("Số token tối đa" in item.value for item in app.info)
