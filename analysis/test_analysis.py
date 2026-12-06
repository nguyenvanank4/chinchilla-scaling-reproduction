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
from analysis.common import load_runs
from analysis.isoflop_fit import fit_profiles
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


if __name__ == "__main__":
    unittest.main()
