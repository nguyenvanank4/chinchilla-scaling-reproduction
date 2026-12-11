from extension.demo_logic import build_conclusion, fmt_vi


def test_fmt_vi_uses_vietnamese_grouping_and_decimal_separator():
    assert fmt_vi(1234567.89123) == "1.234.567,8912"
    assert fmt_vi(1234.567, nd=2) == "1.234,57"
    assert fmt_vi(1234, nd=0) == "1.234"
    assert fmt_vi(-0.25, nd=2) == "-0,25"


def test_fmt_vi_rejects_negative_precision_and_marks_non_finite_values():
    assert fmt_vi(float("nan")) == "—"
    assert fmt_vi(float("inf")) == "—"

    try:
        fmt_vi(1.0, nd=-1)
    except ValueError as error:
        assert "nd must not be negative" in str(error)
    else:
        raise AssertionError("negative precision should be rejected")


def _conclusion_inputs():
    paper = {"run_id": "paper", "model": "S3", "N": 1_700_000, "eval_loss": 1.9}
    others = {
        "small": {"run_id": "small", "model": "S2", "N": 800_000, "eval_loss": 2.0},
        "large": {"run_id": "large", "model": "S5", "N": 7_000_000, "eval_loss": 2.1},
    }
    return paper, others


def test_build_conclusion_branch_a_requires_confident_wins_for_both_roles():
    paper, others = _conclusion_inputs()
    result = build_conclusion(
        paper,
        others,
        {
            "small": {"wilson_95": [0.7, 0.9]},
            "large": {"wilson_95": [0.8, 0.95]},
        },
        [],
    )

    assert result["branch"] == "A"
    assert "tốt hơn cả mô hình nhỏ hơn và to hơn" in result["text"]
    assert "không có run nào thấp hơn" in result["text"]


def test_build_conclusion_branch_b_qualifies_uncertain_story_win_rate():
    paper, others = _conclusion_inputs()
    result = build_conclusion(
        paper,
        others,
        {
            "small": {"wilson_95": [0.49, 0.7]},
            "large": {"wilson_95": [0.8, 0.95]},
        },
        [],
    )

    assert result["branch"] == "B"
    assert "Loss validation ủng hộ" in result["text"]
    assert "chưa đủ chắc" in result["text"]


def test_build_conclusion_branch_c_names_the_loss_counterexample():
    paper, others = _conclusion_inputs()
    others["large"]["eval_loss"] = 1.85
    result = build_conclusion(
        paper,
        others,
        {
            "small": {"wilson_95": [0.7, 0.9]},
            "large": {"wilson_95": [0.8, 0.95]},
        },
        [
            {"run_id": "C1e15_S4", "N": 3_400_000, "eval_loss": 1.8},
        ],
    )

    assert result["branch"] == "C"
    assert "không ủng hộ" in result["text"]
    assert "S5" in result["text"]
    assert "C1e15_S4" in result["text"]
    assert "3.400.000" in result["text"]


def test_build_conclusion_branch_d_reports_loss_without_unavailable_d2():
    paper, others = _conclusion_inputs()
    result = build_conclusion(paper, others, {}, [])

    assert result["branch"] == "D"
    assert "Loss validation ủng hộ" in result["text"]
    assert "Chưa tính D2" in result["text"]
