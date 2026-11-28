"""Mức độ gần trùng với ảnh huấn luyện: phân nhóm theo khoảng cách Hamming nhỏ nhất của từng ca."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_duplicate_strength import analyze, min_distance_by_case  # noqa: E402


def _row(cid, correct, tumor=True):
    return {"case_id": cid, "is_tumor": tumor, "e2e_tumor_correct": correct}


def test_min_distance_takes_smallest_match_per_case():
    matches = [{"case_id": "a", "hamming": 5}, {"case_id": "a", "hamming": 2}, {"case_id": "b", "hamming": 6}]
    assert min_distance_by_case(matches) == {"a": 2, "b": 6}


def test_analyze_buckets_cases_and_accuracy():
    matches = [{"case_id": "a", "hamming": 0}, {"case_id": "b", "hamming": 2}, {"case_id": "c", "hamming": 4}]
    rows = [_row("a", True), _row("b", False), _row("c", True), _row("d", True), _row("n", False, tumor=False)]
    out = analyze(matches, rows)
    assert out["n_flagged_cases"] == 3
    assert out["cases_with_min_distance_at_most"] == {"0": 1, "1": 1, "2": 2, "3": 2, "4": 3, "5": 3, "6": 3}
    assert out["accuracy_by_group"]["strict_le_2"] == {"n_tumor": 2, "n_correct": 1}
    assert out["accuracy_by_group"]["loose_3_to_6"] == {"n_tumor": 1, "n_correct": 1}
    assert out["accuracy_by_group"]["no_match"] == {"n_tumor": 1, "n_correct": 1}  # ca không u không tính
