"""Tổng hợp ablation qua nhiều seed chia fold: dải Δ và dấu có ổn định hay không."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "research" / "prognosis"))
from ablation_robustness import summarize_fold_seeds  # noqa: E402


def _report(fold_seed, deltas):
    rows = [{"modality": m, "label": m, "n": 100, "c_full": 0.7, "c_drop": 0.7 + d, "delta": d, "delta_ci95": [d - 0.02, d + 0.02]}
            for m, d in deltas.items()]
    return {"fold_seed": fold_seed, "rows": rows}


class RobustnessTest(unittest.TestCase):
    def test_range_and_sign_stability(self):
        reports = [_report(0, {"mri": -0.06, "wsi": -0.004}), _report(1, {"mri": -0.05, "wsi": 0.003}), _report(2, {"mri": -0.07, "wsi": -0.001})]
        out = {r["modality"]: r for r in summarize_fold_seeds(reports)["rows"]}
        self.assertEqual(out["mri"]["delta_by_fold_seed"], {"0": -0.06, "1": -0.05, "2": -0.07})
        self.assertEqual((out["mri"]["delta_min"], out["mri"]["delta_max"]), (-0.07, -0.05))
        self.assertTrue(out["mri"]["same_sign_all"])
        self.assertFalse(out["wsi"]["same_sign_all"])  # WSI đổi dấu giữa các cách chia fold

    def test_ci_excludes_zero_all_counts_only_when_every_seed_excludes_zero(self):
        reports = [_report(0, {"rna": -0.1}), _report(1, {"rna": -0.01})]  # seed 1: CI [-0.03, 0.01] chứa 0
        row = summarize_fold_seeds(reports)["rows"][0]
        self.assertFalse(row["ci_excludes_zero_all"])


if __name__ == "__main__":
    unittest.main()
