"""Focused tests for the IsoFLOP analysis pipeline; run with `py -3 -m unittest analysis.test_analysis`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis.bootstrap import bootstrap_exponents, regress_exponents
from analysis.common import load_runs, result_paths
from analysis.fit_budget_halves import fit_budget_halves
from analysis.isoflop_fit import _group_by_budget, fit_profiles, main as isoflop_main
from analysis.synthetic import generate_runs


class AnalysisTests(unittest.TestCase):
    def test_synthetic_pipeline_recovers_paper_exponent(self):
        # Exercise the JSON normalization path as the CLI does.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.json"
            path.write_text(json.dumps({"runs": generate_runs(seed=17, noise_fraction=0)}), encoding="utf-8")
            rows = load_runs([path], include_synthetic=True)
        profiles, _ = fit_profiles(rows)
        fit = regress_exponents(profiles)
        self.assertAlmostEqual(fit["a"], 0.28 / (0.34 + 0.28), delta=0.08)
        self.assertAlmostEqual(fit["a"] + fit["b"], 1.0, delta=0.03)

    def test_profile_requires_three_models_and_flags_extrapolation(self):
        rows = [
            {"C_target": 1e14, "N_total": n, "eval_loss": loss, "valid": True}
            for n, loss in ((1.0, 3.0), (2.0, 2.0))
        ]
        profiles, _ = fit_profiles(rows)
        self.assertEqual(profiles[0]["status"], "insufficient_points")

        rows.append({"C_target": 1e14, "N_total": 3.0, "eval_loss": 3.0, "valid": True})
        profiles, _ = fit_profiles(rows)
        self.assertEqual(profiles[0]["status"], "ok")
        self.assertFalse(profiles[0]["outside_sampled_range"])

    def test_bad_compute_is_reported_as_invalid(self):
        run = generate_runs(seed=1, noise_fraction=0)[0]
        run["compute"]["C_flops_6ND"] *= 1.1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps(run), encoding="utf-8")
            row = load_runs([path], include_synthetic=True)[0]
        self.assertFalse(row["valid"])
        self.assertTrue(any("does not match" in error for error in row["validation_errors"]))

    def test_result_directory_ignores_non_run_json_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "C1e14_S1.json").write_text("{}", encoding="utf-8")
            (root / "C1e14_S1_seed17.json").write_text("{}", encoding="utf-8")
            (root / "comparison_3_sources.json").write_text("{}", encoding="utf-8")
            (root / "L0_paper_replication.json").write_text("{}", encoding="utf-8")
            (root / "approach3_fit_params.json").write_text("{}", encoding="utf-8")
            self.assertEqual(
                [path.name for path in result_paths(root)],
                ["C1e14_S1.json"],
            )
            self.assertEqual(
                [path.name for path in result_paths(root, "C1*.json")],
                ["C1e14_S1.json"],
            )

    def test_bootstrap_is_deterministic(self):
        profiles = [
            {"C": 10.0 ** exponent, "N_opt": 10.0 ** (0.45 * exponent), "D_opt": 10.0 ** (0.55 * exponent), "status": "ok"}
            for exponent in range(4, 9)
        ]
        first = bootstrap_exponents(profiles, repetitions=30, seed=3)
        second = bootstrap_exponents(profiles, repetitions=30, seed=3)
        self.assertEqual(first["a_estimates"], second["a_estimates"])
        self.assertEqual(first["sample_size"], 4)
        self.assertTrue(np.allclose(first["a_interval_10_90"], [0.45, 0.45]))
        self.assertEqual(bootstrap_exponents(profiles[:3], repetitions=30, seed=3)["sample_size"], 2)

    def test_budget_halves_report_different_piecewise_slopes(self):
        profiles = []
        for budget in (1e14, 3e14):
            ratio = budget / 1e14
            profiles.append({
                "C": budget, "N_opt": 1e6 * ratio ** 0.5,
                "D_opt": 1e6 * ratio ** 0.5, "status": "ok",
            })
        for budget in (1e15, 3e15, 1e16):
            ratio = budget / 1e15
            profiles.append({
                "C": budget, "N_opt": 1e7 * ratio ** 0.7,
                "D_opt": 1e7 * ratio ** 0.3, "status": "ok",
            })
        result = fit_budget_halves(profiles)
        self.assertAlmostEqual(result["low"]["a"], 0.5)
        self.assertAlmostEqual(result["high"]["a"], 0.7)
        self.assertAlmostEqual(result["delta_high_minus_low"]["a"], 0.2)

    def test_appendix_f_validation_and_budget_grouping(self):
        run = generate_runs(seed=1, noise_fraction=0)[0]
        run["compute"]["C_flops_appendix_f"] = run["compute"]["C_flops_6ND"] * 1.5
        run["compute"]["appendix_f_over_6ND"] = 1.8  # mismatch > 1e-3
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "C1e14_S1.json"
            path.write_text(json.dumps(run), encoding="utf-8")
            row = load_runs([path], include_synthetic=True)[0]
        self.assertFalse(row["valid"])
        self.assertTrue(any("appendix_f_over_6ND" in error for error in row["validation_errors"]))

        grouped = _group_by_budget(
            [
                {"C_target": 1.00e14, "N_total": 100, "eval_loss": 2.5},
                {"C_target": 1.04e14, "N_total": 200, "eval_loss": 2.4},
                {"C_target": 1.80e14, "N_total": 300, "eval_loss": 2.3},
            ],
            rel_tol=0.05,
        )
        self.assertEqual(len(grouped), 2)
        self.assertEqual(len(grouped[0][1]), 2)
        self.assertEqual(len(grouped[1][1]), 1)

    def test_appendix_f_cli_rejects_missing_field(self):
        run = generate_runs(seed=1, noise_fraction=0)[0]
        run["synthetic"] = False
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "C1e14_S1.json").write_text(json.dumps(run), encoding="utf-8")
            old_argv = sys.argv
            try:
                sys.argv = ["isoflop_fit.py", "--input", str(root), "--output-dir", str(root / "out"), "--compute-accounting", "appendix-f"]
                with self.assertRaises(ValueError):
                    isoflop_main()
            finally:
                sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
