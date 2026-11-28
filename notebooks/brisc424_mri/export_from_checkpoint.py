"""Xuất số liệu MRI từ mri_rows.jsonl của một lần chạy (kể cả khi chưa chạy hết 424 ca).

Chạy: python export_from_checkpoint.py --dataset <data> --audit <duplicate_audit.json> --repo <repo> --output <thư mục lần chạy>
Khi chưa đủ 424 ca, in rõ số ca đã chạy; số chính thức chỉ đáng tin khi đủ 152 ca không cờ.
"""
import argparse
import json
from pathlib import Path

from build_dataset import write_json
from evaluation_core import expert_summary, provenance, summarize_mri
from mri_plan_reporting import export_mri_plan
from primary_first import primary_ids, read_checkpoint_rows

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--audit", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

rows = read_checkpoint_rows(args.output)
manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
audit = json.loads(args.audit.read_text(encoding="utf-8"))
primary = primary_ids(audit, [c["case_id"] for c in manifest])
done_primary = sum(r["case_id"] in primary for r in rows)
print(f"Đã chạy {len(rows)}/{len(manifest)} ca; ca chính thức (không cờ) {done_primary}/{len(primary)}", flush=True)
if done_primary < len(primary):
    print("CẢNH BÁO: chưa đủ ca chính thức, số liệu xuất ra chỉ là tạm thời", flush=True)

settings = {"yolo_conf": .25, "roi_iou_ok": .5, "train_crop_margin": .15, "run_xai": True, "device": "from_checkpoint"}
weights = args.repo / "backend/ai_core/weights"
meta = provenance(args.repo, weights, args.dataset)
legacy = json.loads((Path(__file__).parent / "references/legacy_report/legacy_metrics_reference.json").read_text(encoding="utf-8"))
result = export_mri_plan(args.output, rows, audit, summarize_mri(rows), expert_summary(None, rows), meta, legacy, settings,
                         n_images_total=len(manifest))
write_json(args.output / "export_status.json", {"n_rows": len(rows), "n_manifest": len(manifest), "n_primary_done": done_primary,
                                                "n_primary": len(primary), "partial": len(rows) < len(manifest)})
print("XONG", json.dumps(result.get("completion", {}), ensure_ascii=False), flush=True)
