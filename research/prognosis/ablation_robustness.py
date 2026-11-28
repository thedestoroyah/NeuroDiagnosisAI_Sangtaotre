"""Tổng hợp ablation tiên lượng qua nhiều seed chia fold, ghi prognosis_ablation_robustness.json.

Chạy: python research/prognosis/ablation_robustness.py [--results backend/evaluation/results]
Đọc prognosis_ablation.json (fold seed 0) và prognosis_ablation_foldseed*.json; không train lại gì.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_RESULTS = Path(__file__).resolve().parents[2] / "backend" / "evaluation" / "results"


def summarize_fold_seeds(reports: list[dict]) -> dict:
    """Gộp các báo cáo ablation (mỗi báo cáo một seed chia fold) thành dải Δ theo mô thức.

    Args:
        reports: danh sách dict có `fold_seed` và `rows` (đúng schema prognosis_ablation.json).

    Returns:
        {"fold_seeds": [...], "rows": [{modality, label, delta_by_fold_seed, delta_min, delta_max,
        same_sign_all, ci_excludes_zero_all}]}. `same_sign_all` đúng khi Δ cùng dấu ở mọi seed;
        `ci_excludes_zero_all` đúng khi khoảng tin cậy 95% của Δ không chứa 0 ở mọi seed.
    """
    modalities = [row["modality"] for row in reports[0]["rows"]]
    out_rows = []
    for modality in modalities:
        per_seed = {}
        for report in reports:
            row = next(r for r in report["rows"] if r["modality"] == modality)
            per_seed[str(report["fold_seed"])] = row
        deltas = {seed: row["delta"] for seed, row in per_seed.items()}
        values = list(deltas.values())
        first = next(iter(per_seed.values()))
        out_rows.append({
            "modality": modality, "label": first["label"], "n": first["n"],
            "delta_by_fold_seed": deltas,
            "delta_min": min(values), "delta_max": max(values),
            "same_sign_all": all(v < 0 for v in values) or all(v > 0 for v in values),
            "ci_excludes_zero_all": all(r["delta_ci95"][1] < 0 or r["delta_ci95"][0] > 0 for r in per_seed.values()),
        })
    return {"fold_seeds": [report["fold_seed"] for report in reports], "rows": out_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    reports = []
    base = json.loads((args.results / "prognosis_ablation.json").read_text(encoding="utf-8"))
    base.setdefault("fold_seed", 0)  # bản chạy đầu tiên chưa ghi fold_seed, dùng mặc định 0
    reports.append(base)
    for path in sorted(args.results.glob("prognosis_ablation_foldseed*.json")):
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    summary = summarize_fold_seeds(reports)
    out = args.results / "prognosis_ablation_robustness.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
