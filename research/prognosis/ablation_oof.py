"""Ablation mô thức tiên lượng out-of-fold, ghép cặp trên đúng các ca có mô thức đó (không đọc tập test).

Chạy: python research/prognosis/ablation_oof.py --data <thư mục dữ liệu> --manifest research/prognosis/split_manifest.csv

Giao thức khóa trước khi chạy: docs/hackathon/spec.md mục 6. Cấu hình lấy từ bản v2 đã triển khai
(1000 gen phương sai lớn nhất, 23 epoch, 5 seed), 5 fold của make_folds trên train+val (764 ca).
Mỗi fold train mỗi seed một lần với đủ mô thức, rồi dự đoán phần giữ lại ở 5 trạng thái
(đủ, bỏ MRI, bỏ WSI, bỏ RNA, bỏ lâm sàng). Mô hình không được train lại khi bỏ mô thức.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv import FOLD_SEED, GENE_CONFIGS, SEEDS, TRAIN_SPLITS, make_folds, select_top_variance_genes, with_rna  # noqa: E402
from ai_core.architectures.survival_net import c_index_score  # noqa: E402
from survival_metrics import bootstrap_ci  # noqa: E402
from train import ROOT, Patient, TrainConfig, _Run, load_patients, predict, select_split  # noqa: E402

EPOCHS = 23
GENE_CONFIG = "1000"
MODALITIES = ("mri", "wsi", "rna", "clinical")
LABELS = {"mri": "Bỏ MRI", "wsi": "Bỏ WSI", "rna": "Bỏ RNA", "clinical": "Bỏ lâm sàng"}
DEFAULT_OUT = ROOT / "backend" / "evaluation" / "results" / "prognosis_ablation.json"

# Cách "bỏ" một mô thức lúc suy luận: đúng như evaluate.py (đặt None), riêng lâm sàng đặt 0 và cờ has_clinical = 0.
DROPS: dict[str, Callable[[Patient], Patient]] = {
    "mri": lambda p: replace(p, mri=None),
    "wsi": lambda p: replace(p, wsi=None),
    "rna": lambda p: replace(p, rna=None),
    "clinical": lambda p: replace(p, clinical=[0.0] * len(p.clinical), has_clinical=0.0),
}
# Ca có mô thức đó hay không (căn cứ để chỉ tính trên đúng nhóm này).
HAS: dict[str, Callable[[Patient], bool]] = {
    "mri": lambda p: p.mri is not None,
    "wsi": lambda p: p.wsi is not None,
    "rna": lambda p: p.rna is not None,
    "clinical": lambda p: p.has_clinical == 1.0,
}


def check_no_test(rows: pd.DataFrame) -> None:
    """Dừng ngay nếu dữ liệu đầu vào có ca thuộc tập test (tập test đã khóa sau 2 lần dùng)."""
    if (rows["split"] == "test").any():
        raise SystemExit("Dữ liệu có ca thuộc tập test: ablation OOF không được đọc tập test.")


def oof_predictions(
    patients: list[Patient],
    folds: list[np.ndarray],
    prepare_fold: Callable[[np.ndarray], tuple[list[Patient], int]],
    seeds: tuple[int, ...],
    epochs: int,
    cfg: TrainConfig,
) -> dict[str, np.ndarray]:
    """Dự đoán risk out-of-fold cho 5 trạng thái mô thức.

    Args:
        patients: toàn bộ bệnh nhân (train+val).
        folds: chỉ số vị trí phần giữ lại của từng fold.
        prepare_fold: nhận chỉ số phần fit, trả (bệnh nhân đã mã hóa RNA theo thống kê của fold, số cột RNA).
        seeds: các seed của ensemble; risk là trung bình các seed.
        epochs: số epoch train mỗi mô hình.

    Returns:
        dict khóa full, mri, wsi, rna, clinical; mỗi giá trị là mảng risk dài len(patients).
    """
    keys = ("full",) + MODALITIES
    out = {k: np.full(len(patients), np.nan) for k in keys}
    for f, held in enumerate(folds):
        fit = np.setdiff1d(np.arange(len(patients)), held)
        encoded, num_genes = prepare_fold(fit)
        train_p = [encoded[i] for i in fit]
        held_p = [encoded[i] for i in held]
        variants = held_p + [DROPS[m](p) for m in MODALITIES for p in held_p]
        per_seed = []
        for seed in seeds:
            run = _Run(train_p, num_genes, seed, cfg)
            for _ in range(epochs):
                run.epoch()
            per_seed.append(predict(run.model, variants, num_genes, run.device))
            print(f"[ablation] fold {f} seed {seed} xong", flush=True)
        mean = np.mean(per_seed, axis=0)
        for j, key in enumerate(keys):
            out[key][held] = mean[j * len(held):(j + 1) * len(held)]
    return out


def ablation_rows(
    patients: list[Patient],
    preds: dict[str, np.ndarray],
    n_boot: int = 1000,
    available: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    """Bảng ablation đúng schema `rows` của prognosis_ablation.json.

    Mỗi dòng tính trên đúng các ca có mô thức đó: c_full, c_drop là C-index của risk đủ và risk bỏ mô thức,
    delta = c_drop - c_full, delta_ci95 là bootstrap ghép cặp (cùng chỉ số lấy mẫu cho cả hai).

    Args:
        available: mảng bool "ca có mô thức" theo khóa mô thức, ghi đè HAS. Bắt buộc với rna khi `patients`
            chưa mã hóa RNA (RNA chỉ được mã hóa theo từng fold).
    """
    times = np.array([p.time for p in patients])
    events = np.array([p.event for p in patients])
    rows = []
    for modality in MODALITIES:
        if available is not None and modality in available:
            idx = np.flatnonzero(available[modality])
        else:
            idx = np.array([i for i, p in enumerate(patients) if HAS[modality](p)], dtype=int)
        full, dropped = preds["full"][idx], preds[modality][idx]
        t, e = times[idx], events[idx]
        c_full = round(_c_index_arrays(full, t, e), 4)
        c_drop = round(_c_index_arrays(dropped, t, e), 4)
        lo, hi = bootstrap_ci(
            lambda s: _c_index_arrays(dropped[s], t[s], e[s]) - _c_index_arrays(full[s], t[s], e[s]), size=len(idx), n=n_boot)
        rows.append({
            "modality": modality, "label": LABELS[modality], "n": int(len(idx)),
            "c_full": c_full, "c_drop": c_drop,
            "delta": round(c_drop - c_full, 4), "delta_ci95": [round(lo, 4), round(hi, 4)],
        })
    return rows


def _c_index_arrays(risk: np.ndarray, times: np.ndarray, events: np.ndarray) -> float:
    """C-index (lifelines) từ ba mảng risk, thời gian, event."""
    return float(c_index_score(np.asarray(risk), np.asarray(times), np.asarray(events)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="vd 0,1,2,3,4 hoặc 0")
    parser.add_argument("--fold-seed", type=int, default=FOLD_SEED, help="seed chia fold; đổi để kiểm độ vững")
    args = parser.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))

    manifest = pd.read_csv(args.manifest)
    rows = select_split(manifest, TRAIN_SPLITS)
    check_no_test(rows)
    rna_matrix = pd.read_csv(args.data / "PROCESSED_RNA" / "rna_matrix.csv", index_col=0)
    patients = load_patients(args.data, rows, rna_matrix, rna_ref=None)
    rna_ids = set(rows.patient_id[rows.has_rna == 1])

    def prepare_fold(fit: np.ndarray) -> tuple[list[Patient], int]:
        fit_rna = [patients[i].pid for i in fit if patients[i].pid in rna_ids]
        columns = select_top_variance_genes(rna_matrix.loc[fit_rna], GENE_CONFIGS[GENE_CONFIG])
        encoded, _ = with_rna(patients, rna_matrix, rna_ids, columns, fit_rna)
        return encoded, len(columns)

    preds = oof_predictions(patients, make_folds(rows, seed=args.fold_seed), prepare_fold, seeds, EPOCHS, TrainConfig())
    # Lưu dự đoán trước khi tổng hợp để lỗi ở bước sau không làm mất công huấn luyện.
    np.savez(args.out.with_suffix(".preds.npz"), **preds)
    available = {"rna": np.array([p.pid in rna_ids for p in patients])}
    times = np.array([p.time for p in patients])
    events = np.array([p.event for p in patients])
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
        "protocol": (f"Out-of-fold 5 fold (make_folds), {GENE_CONFIG} gen, {EPOCHS} epoch, seed {list(seeds)}, "
                     f"train+val {len(patients)} ca, seed chia fold {args.fold_seed}, không đọc tập test; C-index gộp dự đoán các fold"),
        "n_patients": len(patients),
        "seeds": list(seeds),
        "fold_seed": args.fold_seed,
        "c_index_full_all": round(_c_index_arrays(preds["full"], times, events), 4),
        "rows": ablation_rows(patients, preds, available=available),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
