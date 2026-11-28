"""Mức độ gần trùng giữa BRISC424 và ảnh huấn luyện: cờ dHash ≤ 6 là ngưỡng rộng, đây là phân nhóm theo khoảng cách nhỏ nhất.

Chạy: python scripts/analyze_duplicate_strength.py --audit <training_overlap_audit.json> --rows <mri_rows.json> [--out evaluation/results/duplicate_strength.json]
Hai file đầu vào nằm trong gói kết quả gốc (xem backend/evaluation/results/README.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

STRICT_MAX = 2
FLAG_MAX = 6
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "evaluation" / "results" / "duplicate_strength.json"


def min_distance_by_case(matches: list[dict]) -> dict[str, int]:
    """Khoảng cách Hamming nhỏ nhất của từng ca với bất kỳ ảnh huấn luyện nào (chỉ các ca có khớp)."""
    best: dict[str, int] = {}
    for match in matches:
        best[match["case_id"]] = min(best.get(match["case_id"], match["hamming"]), match["hamming"])
    return best


def analyze(matches: list[dict], rows: list[dict]) -> dict:
    """Phân nhóm ca theo mức khớp và so tỷ lệ end-to-end đúng giữa các nhóm.

    Args:
        matches: `training_matches` của file audit (mỗi cặp ca-ảnh train có case_id và hamming).
        rows: các dòng `mri_rows.json`.

    Returns:
        n_flagged_cases, cases_with_min_distance_at_most (ngưỡng 0..6 -> số ca) và
        accuracy_by_group (strict_le_2, loose_3_to_6, no_match -> n_tumor, n_correct), chỉ tính ảnh có u.
    """
    best = min_distance_by_case(matches)
    tumors = [r for r in rows if r["is_tumor"]]

    def tally(group: list[dict]) -> dict:
        return {"n_tumor": len(group), "n_correct": sum(bool(r["e2e_tumor_correct"]) for r in group)}

    return {
        "n_flagged_cases": len(best),
        "cases_with_min_distance_at_most": {str(t): sum(v <= t for v in best.values()) for t in range(FLAG_MAX + 1)},
        "accuracy_by_group": {
            "strict_le_2": tally([r for r in tumors if best.get(r["case_id"], 99) <= STRICT_MAX]),
            "loose_3_to_6": tally([r for r in tumors if STRICT_MAX < best.get(r["case_id"], 99) <= FLAG_MAX]),
            "no_match": tally([r for r in tumors if r["case_id"] not in best]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    rows = json.loads(args.rows.read_text(encoding="utf-8"))
    result = analyze(audit["training_matches"], rows)
    result["schema_version"] = 1
    result["note"] = ("Cờ gần trùng dùng dHash 64 bit với Hamming ≤ 6 (ngưỡng rộng); khớp chặt là Hamming ≤ 2. "
                      "Không có cặp nào trùng từng byte (exact_bytes). Đơn vị là ảnh, không phải bệnh nhân.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
