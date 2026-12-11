"""Unit tests for Member C (Parametric / Approach 3) modules.

Covers `analysis/paper_replication.py`, `analysis/fit_parametric.py`, and
`analysis/predict.py`. Run with:
    python -m unittest analysis.test_parametric -v
"""

from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.fit_parametric import (
    DEFAULT_HUBER_DELTA,
    fit_parametric_loss,
    generate_synthetic_grid,
    load_real_records,
    load_real_results,
)
from analysis.paper_replication import (
    EQ10_PARAMS,
    build_comparisons,
    build_table3_replication,
    compute_closed_form_params,
    optimal_from_c,
    optimal_from_n,
    predict_loss,
)
from analysis.predict import (
    _fit_matches_records,
    _synthetic_records,
    build_3_source_comparison,
    plot_approach3_contour,
    predict_optimal_allocation,
    run_extrapolation_check,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_schema1_run(
    run_id: str,
    model_name: str,
    n_total: float,
    n_nonembed: float,
    d_tokens: float,
    c_target: float,
    eval_loss: float,
    train_loss: float,
    synthetic: bool = False,
    status: str = "completed",
) -> dict:
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "status": status,
        "synthetic": synthetic,
        "model": {
            "name": model_name,
            "N_total": n_total,
            "N_nonembed": n_nonembed,
        },
        "compute": {
            "C_target": c_target,
            "C_flops_6ND": 6.0 * n_total * d_tokens,
            "D_tokens": d_tokens,
        },
        "results": {
            "final_eval_loss": eval_loss,
            "final_train_loss_smoothed": train_loss,
        },
    }


class PaperReplicationTests(unittest.TestCase):
    def test_closed_form_eq4_constants(self) -> None:
        cf = compute_closed_form_params(
            A=EQ10_PARAMS["A"],
            B=EQ10_PARAMS["B"],
            alpha=EQ10_PARAMS["alpha"],
            beta=EQ10_PARAMS["beta"],
        )
        self.assertAlmostEqual(cf["a"] + cf["b"], 1.0, places=12)
        self.assertAlmostEqual(cf["a"], 0.28 / (0.34 + 0.28), places=12)
        self.assertAlmostEqual(cf["b"], 0.34 / (0.34 + 0.28), places=12)
        self.assertAlmostEqual(cf["G"] * cf["G_inv"], 1.0, places=12)
        self.assertAlmostEqual(cf["G"], 1.34471064277253, places=9)

    def test_optimal_from_c_and_n_roundtrip(self) -> None:
        c_budget = 1.0e16
        from_c = optimal_from_c(c_budget, params=EQ10_PARAMS)
        self.assertAlmostEqual(6.0 * from_c["N_opt"] * from_c["D_opt"], c_budget, delta=c_budget * 1e-9)

        from_n = optimal_from_n(from_c["N_opt"], params=EQ10_PARAMS)
        self.assertAlmostEqual(from_n["C_flops"], c_budget, delta=c_budget * 1e-9)
        self.assertAlmostEqual(from_n["D_opt"], from_c["D_opt"], delta=from_c["D_opt"] * 1e-9)
        self.assertAlmostEqual(from_n["predicted_loss"], from_c["predicted_loss"], places=12)

    def test_predict_loss_monotonic_and_validation(self) -> None:
        l_base = predict_loss(1e7, 2e8)
        self.assertLess(predict_loss(2e7, 2e8), l_base)
        self.assertLess(predict_loss(1e7, 4e8), l_base)
        with self.assertRaises(ValueError):
            predict_loss(0.0, 1e8)
        with self.assertRaises(ValueError):
            predict_loss(1e7, -5.0)

    def test_table3_and_comparisons(self) -> None:
        rows = build_table3_replication(EQ10_PARAMS)
        self.assertEqual(len(rows), 7)
        self.assertEqual([r["model_label"] for r in rows], ["400M", "1B", "10B", "67B", "175B", "280B", "1T"])

        comparisons = build_comparisons(EQ10_PARAMS)
        gopher = comparisons["gopher_vs_chinchilla"]["gopher"]
        chinchilla = comparisons["gopher_vs_chinchilla"]["chinchilla"]
        self.assertLess(chinchilla["predicted_loss"], gopher["predicted_loss"])


class FitParametricTests(unittest.TestCase):
    def test_synthetic_recovery(self) -> None:
        records = generate_synthetic_grid(noise_std=0.002, seed=42, params=EQ10_PARAMS)
        self.assertEqual(len(records), 24)
        fitted = fit_parametric_loss(
            [r["N"] for r in records],
            [r["D"] for r in records],
            [r["observed_loss"] for r in records],
            delta=DEFAULT_HUBER_DELTA,
        )
        true_cf = compute_closed_form_params(
            A=EQ10_PARAMS["A"],
            B=EQ10_PARAMS["B"],
            alpha=EQ10_PARAMS["alpha"],
            beta=EQ10_PARAMS["beta"],
        )
        expected = {**EQ10_PARAMS, "a": true_cf["a"], "b": true_cf["b"], "G": true_cf["G"]}
        for key, true_val in expected.items():
            rel_err_pct = abs(float(fitted[key]) - true_val) / abs(true_val) * 100.0
            self.assertLess(rel_err_pct, 1.0, msg=f"{key} rel error {rel_err_pct:.3f}% >= 1%")

    def test_schema1_loader_flags_and_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            run1 = _make_schema1_run("C1e14_S1", "S1", 458752, 196608, 36339712, 1e14, 2.6893, 2.6765)
            run2 = _make_schema1_run("C1e14_S2", "S2", 835584, 442368, 19955712, 1e14, 2.7717, 2.7548)
            run_seed = _make_schema1_run("C1e14_S1_seed17", "S1", 458752, 196608, 36339712, 1e14, 2.6800, 2.6700)
            syn_run = _make_schema1_run("C1e14_S9", "S9", 1000000, 500000, 16666667, 1e14, 2.9, 2.85, synthetic=True)

            (tmp_path / "C1e14_S1.json").write_text(json.dumps(run1), encoding="utf-8")
            (tmp_path / "C1e14_S2.json").write_text(json.dumps(run2), encoding="utf-8")
            (tmp_path / "C1e14_S1_seed17.json").write_text(json.dumps(run_seed), encoding="utf-8")
            (tmp_path / "C1e14_S9.json").write_text(json.dumps(syn_run), encoding="utf-8")
            (tmp_path / "L0_paper_replication.json").write_text(json.dumps({"eq10_params": EQ10_PARAMS}), encoding="utf-8")
            (tmp_path / "approach3_fit_params.json").write_text(json.dumps(EQ10_PARAMS), encoding="utf-8")

            n_eval, d_eval, l_eval, files_eval = load_real_results(tmp_path, loss_type="eval", param_type="total")
            self.assertEqual(files_eval, ["C1e14_S1.json", "C1e14_S2.json"])
            self.assertEqual(list(n_eval), [458752.0, 835584.0])
            self.assertEqual(list(l_eval), [2.6893, 2.7717])
            self.assertEqual(list(d_eval), [36339712.0, 19955712.0])

            records_train_nonembed = load_real_records(tmp_path, loss_type="train", param_type="nonembed")
            self.assertEqual(len(records_train_nonembed), 2)
            self.assertEqual([r["N"] for r in records_train_nonembed], [196608.0, 442368.0])
            self.assertEqual([r["L"] for r in records_train_nonembed], [2.6765, 2.7548])

            records_with_syn = load_real_records(tmp_path, include_synthetic=True)
            self.assertEqual(len(records_with_syn), 3)
            self.assertNotIn("C1e14_S1_seed17.json", [record["source_file"] for record in records_with_syn])

    def test_real_results_dir_loads_all_run_records(self) -> None:
        results_dir = PROJECT_ROOT / "results"
        n_arr, d_arr, l_arr, files = load_real_results(results_dir)
        expected_files = sorted(
            path.name
            for path in results_dir.glob("C*e*_S*.json")
            if "_seed" not in path.stem
        )
        self.assertEqual(len(files), 24)
        self.assertEqual(set(files), set(expected_files))
        self.assertEqual(len(files), len(expected_files))
        self.assertEqual(len(n_arr), len(files))
        self.assertEqual(len(d_arr), len(files))
        self.assertEqual(len(l_arr), len(files))
        self.assertTrue(all(x > 0 for x in n_arr))
        self.assertTrue(all(x > 0 for x in d_arr))
        self.assertTrue(all(x > 0 for x in l_arr))

    def test_fit_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            fit_parametric_loss([1e6, 2e6], [1e7, 2e7], [2.5, 2.3])
        with self.assertRaises(ValueError):
            fit_parametric_loss([1e6, 2e6, 3e6, 4e6, -5.0], [1e7, 1e7, 1e7, 1e7, 1e7], [2.5, 2.4, 2.3, 2.2, 2.1])

    def test_loader_rejects_duplicate_run_id_and_bad_compute(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            run_ok = _make_schema1_run("C1e14_S1", "S1", 458752, 196608, 36339712, 1e14, 2.6893, 2.6765)
            run_bad = _make_schema1_run("C1e14_S2", "S2", 835584, 442368, 19955712, 1e14, 2.7717, 2.7548)
            run_bad["compute"]["C_flops_6ND"] *= 1.1
            (tmp_path / "C1e14_S1.json").write_text(json.dumps(run_ok), encoding="utf-8")
            (tmp_path / "C1e14_S2.json").write_text(json.dumps(run_bad), encoding="utf-8")
            records = load_real_records(tmp_path)
            self.assertEqual([r["run_id"] for r in records], ["C1e14_S1"])

            (tmp_path / "C1e14_S1_copy.json").write_text(json.dumps(run_ok), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_real_records(tmp_path)


class PredictTests(unittest.TestCase):
    def test_predict_optimal_allocation_calculator(self) -> None:
        c_budget = 5.0e15
        alloc = predict_optimal_allocation(c_budget, params=EQ10_PARAMS)
        self.assertAlmostEqual(6.0 * alloc["N_opt"] * alloc["D_opt"], c_budget, delta=c_budget * 1e-9)
        self.assertAlmostEqual(alloc["tokens_per_param"], alloc["D_opt"] / alloc["N_opt"], places=12)
        expected_loss = predict_loss(alloc["N_opt"], alloc["D_opt"], **EQ10_PARAMS)
        self.assertAlmostEqual(alloc["predicted_loss"], expected_loss, places=12)

        alloc_10x = predict_optimal_allocation(10.0 * c_budget, params=EQ10_PARAMS)
        self.assertAlmostEqual(alloc_10x["N_opt"] / alloc["N_opt"], 10.0 ** alloc["a"], places=9)
        self.assertAlmostEqual(alloc_10x["D_opt"] / alloc["D_opt"], 10.0 ** alloc["b"], places=9)

        with self.assertRaises(ValueError):
            predict_optimal_allocation(0.0, params=EQ10_PARAMS)

    def test_extrapolation_synthetic_accuracy(self) -> None:
        records = _synthetic_records()
        extrap = run_extrapolation_check(records, holdout_budget=1e16)
        self.assertEqual(extrap["num_train_points"], 16)
        self.assertEqual(extrap["num_holdout_points"], 8)
        cmp_block = extrap["allocation_comparison"]
        for metric in ("N_opt", "D_opt", "predicted_loss"):
            self.assertLess(
                cmp_block[metric]["abs_pct_error"],
                5.0,
                msg=f"{metric} extrapolation error {cmp_block[metric]['abs_pct_error']:.2f}% >= 5%",
            )

    def test_contour_plot_generation(self) -> None:
        records = _synthetic_records()
        with tempfile.TemporaryDirectory() as tmpdir:
            fig_path = Path(tmpdir) / "contour.png"
            written = plot_approach3_contour(EQ10_PARAMS, records, fig_path, loss_type="synthetic")
            self.assertTrue(written.is_file())
            self.assertGreater(written.stat().st_size, 10_000)

    def test_3_source_comparison_structure(self) -> None:
        records = _synthetic_records()
        fitted = fit_parametric_loss(
            [r["N"] for r in records],
            [r["D_tokens"] for r in records],
            [r["L"] for r in records],
        )
        comp = build_3_source_comparison(
            fitted,
            records,
            results_dir=PROJECT_ROOT / "results",
            outputs_dir=PROJECT_ROOT / "analysis" / "outputs",
            synthetic_mode=True,
            holdout_budget=1e16,
        )
        for key in (
            "source_1_paper",
            "source_2_isoflop",
            "source_3_parametric",
            "summary_table",
            "extrapolation_c1e16",
            "calculator_examples",
        ):
            self.assertIn(key, comp)
        self.assertTrue(len(comp["calculator_examples"]) >= 5)
        self.assertTrue(math.isfinite(comp["source_3_parametric"]["primary"]["a"]))

    def test_stale_fit_cache_detection(self) -> None:
        records = load_real_records(PROJECT_ROOT / "results", loss_type="eval", param_type="total")
        fit_json = json.loads((PROJECT_ROOT / "results" / "approach3_fit_params.json").read_text(encoding="utf-8"))
        self.assertTrue(_fit_matches_records(fit_json, records, "eval", "total"))

        mutated = [dict(r) for r in records]
        mutated[0]["L"] = float(mutated[0]["L"]) + 0.01
        self.assertFalse(_fit_matches_records(fit_json, mutated, "eval", "total"))

    def test_real_repo_data_consistency(self) -> None:
        records = load_real_records(PROJECT_ROOT / "results", loss_type="eval", param_type="total")
        self.assertEqual(len(records), 24)
        by_id = {r["run_id"]: r for r in records}

        with (PROJECT_ROOT / "analysis" / "outputs" / "run_summary.csv").open(encoding="utf-8") as handle:
            csv_rows = list(csv.DictReader(handle))
        self.assertEqual(len(csv_rows), 24)
        for row in csv_rows:
            rec = by_id[row["run_id"]]
            self.assertAlmostEqual(float(row["eval_loss"]), float(rec["eval_loss"]), places=6)
            self.assertAlmostEqual(float(row["train_loss"]), float(rec["train_loss"]), places=6)
            self.assertGreater(float(row["C_flops_appendix_f"]), 0.0)
            self.assertGreater(float(row["appendix_f_over_6ND"]), 1.0)

        fit_json = json.loads((PROJECT_ROOT / "results" / "approach3_fit_params.json").read_text(encoding="utf-8"))
        self.assertTrue(_fit_matches_records(fit_json, records, "eval", "total"))

        comparison = json.loads((PROJECT_ROOT / "results" / "comparison_3_sources.json").read_text(encoding="utf-8"))
        s3 = comparison["source_3_parametric"]["primary"]
        self.assertAlmostEqual(float(s3["a"]), float(fit_json["a"]), places=9)
        self.assertAlmostEqual(float(s3["b"]), float(fit_json["b"]), places=9)

        iso_eval = json.loads((PROJECT_ROOT / "analysis" / "outputs" / "scaling_exponents_real.json").read_text(encoding="utf-8"))
        s2_eval = comparison["source_2_isoflop"]["eval_loss"]
        self.assertAlmostEqual(float(s2_eval["a"]), float(iso_eval["fit"]["a"]), places=9)
        self.assertAlmostEqual(float(s2_eval["b"]), float(iso_eval["fit"]["b"]), places=9)


if __name__ == "__main__":
    unittest.main()

