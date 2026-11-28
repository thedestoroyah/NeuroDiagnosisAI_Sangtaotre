"""Phân tích các ca "ROI lệch" (IoU < 0,5) của lần đo BRISC424: hộp YOLO lệch theo kiểu nào, và độ nhạy của số end-to-end theo tiêu chí IoU.

Chạy: python scripts/analyze_roi_boxes.py --rows <mri_rows.json> --duplicates <duplicates.json> [--out evaluation/results/roi_box_analysis.json]
`mri_rows.json` nằm trong gói kết quả gốc của lần chạy (xem backend/evaluation/results/README.md).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROI_IOU_OK = 0.5
CONTAIN_RATIO = 0.9
BOX_KINDS = ("no_overlap", "pred_contains_label", "pred_inside_label", "partial_overlap")
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "evaluation" / "results" / "roi_box_analysis.json"


def _area(box) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _intersection(a, b) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def classify_box_pair(label_box, pred_box) -> str:
    """Phân loại quan hệ giữa hộp nhãn và hộp YOLO (xyxy, pixel).

    Returns:
        "no_overlap" (không chồng lấn), "pred_contains_label" (YOLO bao ≥ 90% hộp nhãn, tức to hơn),
        "pred_inside_label" (≥ 90% hộp YOLO nằm trong hộp nhãn, tức nhỏ hơn), hoặc "partial_overlap".
    """
    inter = _intersection(label_box, pred_box)
    if inter == 0:
        return "no_overlap"
    if inter / _area(label_box) >= CONTAIN_RATIO:
        return "pred_contains_label"
    if inter / _area(pred_box) >= CONTAIN_RATIO:
        return "pred_inside_label"
    return "partial_overlap"


def analyze(rows: list[dict], flagged: set[str]) -> dict:
    """Tổng hợp kiểu lệch hộp theo lớp và độ nhạy của end-to-end theo tiêu chí IoU.

    Args:
        rows: các dòng `mri_rows.json` (mỗi ảnh một dòng).
        flagged: mã ca bị cờ gần trùng ảnh huấn luyện (loại khỏi tập chính).

    Returns:
        dict gồm n_mislocated, by_class (lớp -> kiểu -> số ca), by_kind (tổng), e2e_sensitivity
        (all/primary: n_tumor, iou_ge_0_5 là số theo tiêu chí hiện tại, any_iou là số khi bỏ điều kiện IoU).
    """
    tumors = [r for r in rows if r["is_tumor"]]
    mislocated = [r for r in tumors if r["detected"] and r["bbox_iou"] is not None and r["bbox_iou"] < ROI_IOU_OK]
    by_class: dict[str, Counter] = {}
    for r in mislocated:
        by_class.setdefault(r["gt_label"], Counter())[classify_box_pair(r["gt_bbox"], r["pred_bbox"])] += 1

    def sensitivity(group: list[dict]) -> dict:
        return {
            "n_tumor": len(group),
            "iou_ge_0_5": sum(bool(r["e2e_tumor_correct"]) for r in group),
            "any_iou": sum(bool(r["detected"]) and r["cls_raw"] == r["gt_label"] for r in group),
        }

    by_kind = Counter(kind for counter in by_class.values() for kind, n in counter.items() for _ in range(n))
    return {
        "n_mislocated": len(mislocated),
        "by_class": {label: dict(counter) for label, counter in sorted(by_class.items())},
        "by_kind": dict(by_kind),
        "e2e_sensitivity": {
            "all": sensitivity(tumors),
            "primary": sensitivity([r for r in tumors if r["case_id"] not in flagged]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--duplicates", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rows = json.loads(args.rows.read_text(encoding="utf-8"))
    flagged = set(json.loads(args.duplicates.read_text(encoding="utf-8"))["flagged"]["det_test"])
    result = analyze(rows, flagged)
    result["schema_version"] = 1
    result["note"] = ("Hộp nhãn BRISC là hộp bao toàn bộ mặt nạ nhị phân hóa, không phải hộp do người vẽ; "
                      "kiểu lệch cho biết IoU thấp là do hộp YOLO to hơn/nhỏ hơn hay do rơi vào vùng khác.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
