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
