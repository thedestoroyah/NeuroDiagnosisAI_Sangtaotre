"""Phân loại kiểu lệch giữa hộp YOLO và hộp nhãn khi IoU < 0,5."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_roi_boxes import BOX_KINDS, analyze, classify_box_pair  # noqa: E402


def test_classify_box_pair_four_kinds():
    label = [10, 10, 30, 30]
    assert classify_box_pair(label, [100, 100, 120, 120]) == "no_overlap"
    assert classify_box_pair(label, [5, 5, 40, 40]) == "pred_contains_label"
    assert classify_box_pair(label, [12, 12, 28, 28]) == "pred_inside_label"
    assert classify_box_pair(label, [20, 20, 50, 50]) == "partial_overlap"
    assert set(BOX_KINDS) == {"no_overlap", "pred_contains_label", "pred_inside_label", "partial_overlap"}


def _row(cid, label, iou, gt, pred, correct_cls=True, e2e=False, detected=True):
    return {"case_id": cid, "gt_label": label, "is_tumor": True, "detected": detected, "bbox_iou": iou,
            "gt_bbox": gt, "pred_bbox": pred, "cls_raw": label if correct_cls else "other", "e2e_tumor_correct": e2e}


def test_analyze_counts_only_mislocated_and_reports_iou_sensitivity():
    rows = [
        _row("a", "pituitary", 0.3, [10, 10, 30, 30], [5, 5, 40, 40]),      # lệch, YOLO bao trọn
        _row("b", "glioma", 0.0, [10, 10, 30, 30], [100, 100, 120, 120]),   # lệch, không chồng lấn
        _row("c", "glioma", 0.8, [10, 10, 30, 30], [10, 10, 30, 30], e2e=True),  # ROI đúng
        _row("d", "glioma", None, [10, 10, 30, 30], None, detected=False),  # bỏ sót, không tính
    ]
    out = analyze(rows, flagged={"a"})
    assert out["n_mislocated"] == 2
    assert out["by_class"]["pituitary"] == {"pred_contains_label": 1}
    assert out["by_class"]["glioma"] == {"no_overlap": 1}
    assert out["e2e_sensitivity"]["all"] == {"n_tumor": 4, "iou_ge_0_5": 1, "any_iou": 3}
    assert out["e2e_sensitivity"]["primary"] == {"n_tumor": 3, "iou_ge_0_5": 1, "any_iou": 2}
