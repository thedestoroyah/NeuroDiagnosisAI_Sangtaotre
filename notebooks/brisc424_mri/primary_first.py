"""Chọn các ca không bị cờ gần trùng (số chính thức) để chạy trước, và đọc checkpoint của lần chạy."""
import json
from pathlib import Path

from mri_plan_reporting import duplicates_contract


def primary_ids(audit: dict, all_ids) -> set:
    """Tập mã ca không bị cờ gần trùng ảnh train (cùng quy tắc với bước xuất kết quả).

    Args:
        audit: nội dung file audit trùng (`duplicate_audit.json`).
        all_ids: mọi mã ca trong manifest.

    Returns:
        Các mã ca không nằm trong `duplicates_contract(...)["flagged"]["det_test"]`.
    """
    all_ids = list(all_ids)
    flagged = set(duplicates_contract(audit, len(all_ids))["flagged"]["det_test"])
    return {cid for cid in all_ids if cid not in flagged}


def read_checkpoint_rows(output: Path) -> list:
    """Đọc các dòng đã chạy xong từ mri_rows.jsonl; bỏ qua dòng cuối nếu bị ghi dở."""
    path = Path(output) / "mri_rows.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            break  # dòng cuối ghi dở khi tiến trình đang chạy; các dòng trước vẫn đủ
    return rows
