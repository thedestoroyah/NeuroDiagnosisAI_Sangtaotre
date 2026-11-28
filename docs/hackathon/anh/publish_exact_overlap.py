"""Bổ sung số đối chiếu SHA-256 vào duplicates.json từ ZIP minh chứng cùng lần chạy."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile


def publish(archive: Path, results: Path) -> None:
    """Kiểm nguồn và đếm số ảnh test riêng biệt có ít nhất một tệp train giống từng byte."""
    target = results / "duplicates.json"
    report = json.loads(target.read_bytes())
    provenance = json.loads((results / "input_provenance.json").read_bytes())
    with ZipFile(archive) as bundle:
        audit = json.loads(bundle.read("training_overlap_audit.json"))
        source = json.loads(bundle.read("duplicates.json"))
        rows = json.loads(bundle.read("mri_rows.json"))
    previous = {key: value for key, value in report.items() if key != "exact_overlap"}
    if previous != source or audit["dataset_manifest_sha256"] != provenance["dataset_manifest_sha256"]:
        raise ValueError("Gói audit và file kết quả thuộc hai lần đo khác nhau.")
    if audit["status"] != "DONE_FOR_SUPPLIED_DIRS" or audit["missing_dirs"]:
        raise ValueError("Audit chưa quét đủ các thư mục train đã cung cấp.")
    matches = audit["training_matches"]
    cases = {row["case_id"] for row in rows}
    if len(cases) != source["pairs"][0]["n_query"] or any(
        type(row.get("exact_bytes")) is not bool or row["case_id"] not in cases for row in matches
    ):
        raise ValueError("Thiếu ca kiểm hoặc thiếu kết quả so SHA-256.")
    report["exact_overlap"] = {
        "n_query": len(cases),
        "n_exact": len({row["case_id"] for row in matches if row["exact_bytes"]}),
        "train_source_sizes": [item["n_images"] for item in audit["training_dirs_scanned"]],
    }
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--results", type=Path, default=Path("backend/evaluation/results"))
    args = parser.parse_args()
    publish(args.archive, args.results)
