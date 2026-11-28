"""Kiểm thử ablation out-of-fold: hình dạng đầu ra, chỉ tính trên ca có mô thức, và chặn tập test."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "research" / "prognosis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablation_oof import DROPS, HAS, ablation_rows, check_no_test, oof_predictions  # noqa: E402
from cv import make_folds  # noqa: E402
from test_train_smoke import NUM_GENES, _fake_patients  # noqa: E402
from train import TrainConfig  # noqa: E402

KEYS = {"full", "mri", "wsi", "rna", "clinical"}


def _folds(patients, k=3):
    rows = pd.DataFrame({"study_type": [int(p.study) for p in patients], "event": [int(p.event) for p in patients]})
    return make_folds(rows, n_folds=k)


class OofTest(unittest.TestCase):
    def test_oof_predictions_shapes(self):
        patients = _fake_patients(30, 0)
        cfg = TrainConfig(batch_size=8)
        preds = oof_predictions(patients, _folds(patients), lambda fit: (patients, NUM_GENES), (0,), 2, cfg)
        self.assertEqual(set(preds), KEYS)
        for arr in preds.values():
            self.assertEqual(arr.shape, (30,))
            self.assertFalse(np.isnan(arr).any())

    def test_ablation_rows_uses_only_patients_with_modality(self):
        patients = _fake_patients(30, 0)
        patients = [p if i < 10 else replace(p, wsi=None) for i, p in enumerate(patients)]
        rng = np.random.default_rng(1)
        preds = {k: rng.normal(size=30) for k in KEYS}
        rows = {r["modality"]: r for r in ablation_rows(patients, preds, n_boot=50)}
        self.assertEqual(set(rows), {"mri", "wsi", "rna", "clinical"})
        self.assertEqual(rows["wsi"]["n"], sum(HAS["wsi"](p) for p in patients))
        for r in rows.values():
            self.assertAlmostEqual(r["delta"], r["c_drop"] - r["c_full"], places=4)
            self.assertEqual(len(r["delta_ci95"]), 2)

    def test_ablation_rows_uses_explicit_availability_when_rna_not_encoded(self):
        # Lỗi thật khi chạy: danh sách bệnh nhân gốc có rna=None (RNA chỉ mã hóa theo fold) nên HAS["rna"] rỗng.
        patients = [replace(p, rna=None) for p in _fake_patients(30, 0)]
        rng = np.random.default_rng(2)
        preds = {k: rng.normal(size=30) for k in KEYS}
        available = {"rna": np.arange(30) % 2 == 0}
        rows = {r["modality"]: r for r in ablation_rows(patients, preds, n_boot=20, available=available)}
        self.assertEqual(rows["rna"]["n"], 15)
        self.assertEqual(rows["mri"]["n"], sum(HAS["mri"](p) for p in patients))

    def test_drops_mark_modality_missing(self):
        p = _fake_patients(5, 0)[1]
        self.assertIsNone(DROPS["mri"](p).mri)
        self.assertIsNone(DROPS["wsi"](p).wsi)
        self.assertIsNone(DROPS["rna"](p).rna)
        dropped = DROPS["clinical"](p)
        self.assertEqual(dropped.has_clinical, 0.0)
        self.assertEqual(sum(dropped.clinical), 0.0)

    def test_check_no_test_blocks_test_split(self):
        check_no_test(pd.DataFrame({"split": ["train", "val"]}))
        with self.assertRaises(SystemExit):
            check_no_test(pd.DataFrame({"split": ["train", "test"]}))


if __name__ == "__main__":
    unittest.main()
