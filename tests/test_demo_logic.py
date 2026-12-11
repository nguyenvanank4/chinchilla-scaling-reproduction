from extension.demo_logic import (
    blind_role_labels,
    build_conclusion,
    collect_fit_estimates,
    fmt_vi,
    load_generation_snapshot,
    paired_bootstrap_ci,
    save_generation_snapshot,
)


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


def test_paired_bootstrap_ci_is_reproducible_and_reports_sign_test():
    first = paired_bootstrap_ci([1.0, 1.0, 1.0, -1.0, 0.0], n=1000, seed=7)
    second = paired_bootstrap_ci([1.0, 1.0, 1.0, -1.0, 0.0], n=1000, seed=7)

    assert first == second
    assert first["mean"] == 0.4
    assert first["positive"] == 3
    assert first["negative"] == 1
    assert first["ties"] == 1
    assert first["sign_test_p"] == 0.625
    assert first["ci_95"][0] <= first["mean"] <= first["ci_95"][1]


def test_blind_role_labels_are_stable_for_the_same_prompt():
    roles = ["paper", "large", "small"]

    first = blind_role_labels("A little story", roles)
    second = blind_role_labels("A little story", roles)

    assert first == second
    assert set(first) == {"A", "B", "C"}
    assert set(first.values()) == set(roles)


def test_generation_snapshot_round_trips(tmp_path):
    path = tmp_path / "cache" / "last_generation.json"
    expected = {
        "prompt": "Once upon a time",
        "stories": {"paper": "A story."},
        "created_at": "2026-12-12T00:00:00+07:00",
    }

    assert load_generation_snapshot(path) is None
    save_generation_snapshot(path, expected)

    assert load_generation_snapshot(path) == expected


def test_collect_fit_estimates_uses_only_ok_profiles_and_saved_values():
    profiles = {
        "total_eval": [
            {"C": 1e15, "status": "ok", "N_opt": 100.0, "D_opt": 200.0},
            {"C": 1e16, "status": "failed", "N_opt": 900.0, "D_opt": 900.0},
        ],
        "nonembed_eval": [
            {
                "C": 1e15,
                "status": "ok",
                "N_opt": 80.0,
                "N_total_at_opt": 110.0,
                "D_opt": 220.0,
            },
        ],
    }
    comparison = {
        "source_2_isoflop": {
            "eval_loss": {"a": 0.55, "b": 0.45},
        },
        "calculator_examples": [
            {"C_flops": 1e15, "N_opt": 120.0, "D_opt": 230.0, "a": 0.6, "b": 0.4},
        ],
        "source_3_parametric": {
            "alternate_loss_type": {
                "N_opt_at_1e16": 1000.0,
                "D_opt_at_1e16": 2000.0,
            },
        },
        "source_1_paper": {
            "at_1e16_eq10": {
                "N_opt": 2000.0,
                "D_opt": 3000.0,
                "a": 0.5,
                "b": 0.5,
            },
        },
    }
    fits = {
        "total_eval": {"a": 0.6, "b": 0.4},
        "total_train": {"a": 0.55, "b": 0.45},
        "nonembed_eval": {"a": 0.7, "b": 0.3},
    }

    rows = collect_fit_estimates(1e15, profiles, fits, comparison)
    by_method = {row["method"]: row for row in rows}

    assert by_method["IsoFLOP eval — total"]["N_opt"] == 100
    assert by_method["IsoFLOP eval — total"]["a"] == 0.55
    assert by_method["IsoFLOP eval — nonembed"]["N_opt"] == 110
    assert by_method["Approach 3 eval — total"]["N_opt"] == 120
    assert by_method["Approach 3 eval — nonembed"]["N_opt"] is None
    assert by_method["Bài báo — Eq. 10"]["N_opt"] == 2000.0 * 0.1**0.5
