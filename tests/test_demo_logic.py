from extension.demo_logic import fmt_vi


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
