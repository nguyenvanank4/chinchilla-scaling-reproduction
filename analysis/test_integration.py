"""Integration smoke test: synthetic JSON -> loader -> IsoFLOP -> plot/report."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_runs
from isoflop_fit import fit_profiles, _write_plot
from synthetic import generate_runs


class IntegrationSmokeTests(unittest.TestCase):
    def test_synthetic_data_to_json_plot_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_path = root / "synthetic.json"
            run_path.write_text(
                json.dumps({"runs": generate_runs(seed=17, noise_fraction=0)},
                           ensure_ascii=False),
                encoding="utf-8",
            )
            rows = load_runs([run_path], include_synthetic=True)
            profiles, grouped = fit_profiles(rows)

            plot_path = root / "isoflop.png"
            _write_plot(profiles, grouped, plot_path, "Synthetic evaluation loss")
            self.assertTrue(plot_path.exists() and plot_path.stat().st_size > 0)

            report_path = root / "integration_report.md"
            report_path.write_text(
                "# Integration smoke report\n\n"
                + "\n".join(
                    f"- C={profile['C']:.3g}: {profile['status']}"
                    for profile in profiles
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertTrue(report_path.exists())
            self.assertGreater(report_path.stat().st_size, 0)
            self.assertTrue(all(row["valid"] for row in rows))


if __name__ == "__main__":
    unittest.main()
