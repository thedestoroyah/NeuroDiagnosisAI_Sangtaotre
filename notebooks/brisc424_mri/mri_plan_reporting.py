"""Xuất đúng các bảng MRI của plan Đăng, không nạp hoặc chạy mô hình tiên lượng."""
from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from build_dataset import write_json
from evaluation_core import LIMITATIONS, wilson

CLASSES = ("glioma", "meningioma", "pituitary")


def _now():
    return datetime.now(timezone(timedelta(hours=7))).isoformat()


def _ratio(k, n):
    return round(k/n, 4) if n else 0.0


def _ci(k, n):
    return [round(x, 4) for x in wilson(k, n)] if n else [0., 0.]


def _stage(name, label, k, n):
    return {"stage": name, "label": label, "n_in": int(n), "n_error": int(k), "rate": _ratio(k, n), "ci95": _ci(k, n)}


def _mean(values):
    values = [float(x) for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(values)) if values else None


def duplicates_contract(audit, n_images):
    """Đổi audit dHash thành bốn cặp cố định của plan; hai tập test dùng chung 424 mã BRISC."""
    scanned = audit.get("training_dirs_scanned", [])
    role_dirs = {"det_train": scanned[0]["directory"] if len(scanned) > 0 else None,
                 "seg_train": scanned[1]["directory"] if len(scanned) > 1 else None}
    role_flags = {}
    for role, directory in role_dirs.items():
        if role in audit.get("matched_case_ids_by_source", {}):
            role_flags[role] = sorted(audit["matched_case_ids_by_source"][role])
            continue
        if directory is None:
            role_flags[role] = None
            continue
        prefix = str(directory).replace("\\", "/").rstrip("/").casefold() + "/"
        role_flags[role] = sorted({m["case_id"] for m in audit.get("training_matches", []) if str(m["training_path"]).replace("\\", "/").casefold().startswith(prefix)})
    pairs = []
    for query, against in (("det_test", "det_train"), ("det_test", "seg_train"), ("seg_test", "seg_train"), ("seg_test", "det_train")):
        flags = role_flags[against]
        pairs.append({"query": query, "against": against, "n_query": n_images, "n_with_near_dup": len(flags) if flags is not None else None, "status": "measured" if flags is not None else "not_measured"})
    all_flags = sorted(set(role_flags["det_train"] or []) | set(role_flags["seg_train"] or []))
    return {"schema_version": 1, "generated_at": _now(), "method": "dHash 64 bit, Hamming ≤ 6", "status": audit.get("status", "NOT_RUN"), "pairs": pairs, "flagged": {"det_test": all_flags, "seg_test": role_flags["seg_train"] or []}, "dataset_adaptation": "det_test và seg_test là cùng 424 ca ảnh BRISC theo yêu cầu; train là nguồn huấn luyện MRI cũ.", "caution": "Cờ gần trùng cần xác nhận bằng mắt; không phải xác minh danh tính bệnh nhân."}


def mri_contract(rows, duplicates, settings):
    """Tổng hợp đúng mẫu số và tên khóa plan chung mục 2.2 cho dataset BRISC mới."""
    tumor = [r for r in rows if r["is_tumor"]]
    normal = [r for r in rows if not r["is_tumor"]]
    detected = [r for r in tumor if r["detected"]]
    roi_ok = [r for r in tumor if r["roi_ok"]]
    success = lambda r: r["roi_ok"] and r["cls_raw"] == r["gt_label"]
    stages = [
        _stage("detection_miss", "Bỏ sót u: ảnh có u nhưng YOLO không ra hộp", sum(not r["detected"] for r in tumor), len(tumor)),
        _stage("detection_false_positive", "Báo u trên ảnh không u", sum(r["detected"] for r in normal), len(normal)),
        _stage("roi_mislocated", "ROI lệch: IoU < 0,5 với hộp nhãn", sum(not r["roi_ok"] for r in detected), len(detected)),
        _stage("classification_error", "Phân loại sai hoặc lỗi xử lý trên ROI đúng", sum(r["cls_raw"] != r["gt_label"] for r in roi_ok), len(roi_ok)),
    ]
    crops = []
    for name, key, title, population in [
        ("gt_box_margin15", "cls_gt_margin_app", "Hộp nhãn + nới 15%, cùng tiền xử lý classifier app", tumor),
        ("yolo_box_raw", "cls_raw", "Hộp YOLO, không nới (app hiện tại)", detected),
        ("yolo_box_margin15", "cls_margin15", "Hộp YOLO + nới 15%", detected),
    ]:
        good = sum(r.get(key) == r["gt_label"] for r in population)
        crops.append({"crop": name, "label": title, "n": len(population), "n_correct": good, "accuracy": _ratio(good, len(population)), "ci95": _ci(good, len(population)), "n_runtime_missing": sum(r.get(key) is None for r in population)})
    xai = []
    for method, title, ref, population in [
        ("odam", "ODAM (phát hiện)", "hộp nhãn suy từ mask trên ảnh gốc", rows),
        ("finer_cam", "Finer-CAM (phân loại)", "hộp nhãn cắt theo ROI đúng", roi_ok),
    ]:
        valid = [r for r in population if r.get(f"{method}_hit") is not None]
        xai.append({"method": method, "label": title, "reference": ref, "n": len(valid), "pointing_game": _mean([r[f"{method}_hit"] for r in valid]), "energy_in_region": _mean([r[f"{method}_energy"] for r in valid]), "n_runtime_error": sum(r.get(f"{method}_status") == "error" for r in population)})
    correct = sum(success(r) for r in tumor)
    clean = None
    if duplicates.get("status") != "NOT_RUN":
        excluded = set(duplicates["flagged"]["det_test"])
        retained = [r for r in tumor if r["case_id"] not in excluded]
        clean_correct = sum(success(r) for r in retained)
        clean = {"n_excluded": sum(r["case_id"] in excluded for r in rows), "reason": "Cờ dHash gần trùng nguồn train MRI; cần xác nhận bằng mắt", "n_tumor": len(retained), "n_correct": clean_correct, "accuracy": _ratio(clean_correct, len(retained)), "ci95": _ci(clean_correct, len(retained))}
    return {"schema_version": 1, "generated_at": _now(), "dataset": {"name": "BRISC 2025 — 424 ca ảnh chọn trước suy luận", "split": "test_subset_seed42", "n_images": len(rows), "n_tumor": len(tumor), "n_normal": len(normal), "unit": "image_case_not_verified_patient"}, "settings": settings, "stages": stages,
            "end_to_end": {"n_tumor": len(tumor), "n_correct": correct, "accuracy": _ratio(correct, len(tumor)), "ci95": _ci(correct, len(tumor)), "n_correct_any_roi": sum(r["cls_raw"] == r["gt_label"] for r in detected), "n_normal": len(normal), "n_normal_to_review": sum(r["normal_referred_for_confirmation"] for r in normal)},
            "classification_by_crop": crops,
            "per_class": [{"label": label, "n": len(group), "n_detected": sum(r["detected"] for r in group), "n_roi_ok": sum(r["roi_ok"] for r in group), "n_e2e_correct": sum(success(r) for r in group)} for label in CLASSES if (group := [r for r in tumor if r["gt_label"] == label])],
            "xai_vs_annotation": xai, "clean_subset": clean,
            "runtime_errors": {name: sum(r.get(name+"_status") == "error" for r in rows) for name in ("detection", "segmentation", "classification")},
            "protocol_adaptations": ["User thay test Roboflow142 bằng BRISC424: không áp tiêu chí n=142 hoặc accuracy GT-ROI0.9746 vào tập mới.", "Mỗi ảnh có u có một hộp bao toàn mask BRISC; ba kiểu ROI cùng dùng tiền xử lý app.", "Không chạy/huấn luyện mô hình tiên lượng; R6 thuộc Đạt.", "Không dùng test BRISC để chọn cấu hình hoặc tự đổi crop của app."], "limitations": LIMITATIONS}


def segmentation_contract(rows, duplicates):
    """Báo Dice/IoU crop theo D5, kèm toàn ảnh gồm cả bỏ sót để không làm đẹp điểm."""
    tumor = [r for r in rows if r["is_tumor"]]
    available = [r for r in tumor if r.get("seg_dice_conditional_roi") is not None]
    leaked = set(duplicates["flagged"]["seg_test"])
    clean = [r for r in available if r["case_id"] not in leaked]
    cams = [r for r in tumor if r.get("seg_eigen_cam_hit") is not None]
    return {"schema_version": 1, "generated_at": _now(), "dataset": {"name": "BRISC2025 — cùng 424 ca ảnh MRI", "split": "test_subset_seed42", "n_images": len(rows), "n_tumor": len(tumor), "n_normal": len(rows)-len(tumor)}, "input": "crop YOLO như app; mask GT cắt theo cùng hộp", "n_detected": len(available), "dice_mean": _mean([r["seg_dice_conditional_roi"] for r in available]), "iou_mean": _mean([r["seg_iou_conditional_roi"] for r in available]), "n_leaked": sum(r["case_id"] in leaked for r in available), "dice_mean_clean": _mean([r["seg_dice_conditional_roi"] for r in clean]), "iou_mean_clean": _mean([r["seg_iou_conditional_roi"] for r in clean]), "seg_eigen_cam": {"n": len(cams), "pointing_game": _mean([r["seg_eigen_cam_hit"] for r in cams]), "energy_in_region": _mean([r["seg_eigen_cam_energy"] for r in cams])}, "full_image_all_tumor": {"n": len(tumor), "dice_mean_including_misses_as_zero": _mean([r["seg_dice_full"] for r in tumor]), "iou_mean_including_misses_as_zero": _mean([r["seg_iou_full"] for r in tumor])}, "normal_masks": "98 mask rỗng tạo từ nhãn lớp, không đưa vào trung bình Dice của u"}


def roi_impact(rows, n_boot=1000):
    """So ghép cặp trên cùng ca để lượng hóa ảnh hưởng ROI; không diễn giải nhân quả."""
    tumor = [r for r in rows if r["is_tumor"]]
    records = []
    for name, population in [("good_roi", [r for r in tumor if r["roi_ok"]]), ("bad_roi", [r for r in tumor if r["detected"] and not r["roi_ok"]])]:
        valid = [r for r in population if r["cls_raw"] is not None]
        records.append({"comparison": name, "n": len(valid), "accuracy_raw": _mean([r["cls_raw"] == r["gt_label"] for r in valid]), "accuracy_alternative": None, "delta_alternative_minus_raw": None, "ci95_delta": None})
    for key, name in [("cls_gt_margin_app", "GT_margin15_vs_YOLO_raw_same_cases"), ("cls_margin15", "YOLO_margin15_vs_YOLO_raw_same_cases")]:
        valid = [r for r in tumor if r["cls_raw"] is not None and r.get(key) is not None]
        raw = np.array([r["cls_raw"] == r["gt_label"] for r in valid], dtype=float)
        alternative = np.array([r[key] == r["gt_label"] for r in valid], dtype=float)
        rng = np.random.default_rng(0)
        delta = alternative-raw
        boot = [float(delta[rng.integers(0, len(delta), len(delta))].mean()) for _ in range(n_boot)] if len(delta) else []
        records.append({"comparison": name, "n": len(valid), "accuracy_raw": float(raw.mean()) if len(raw) else None, "accuracy_alternative": float(alternative.mean()) if len(raw) else None, "delta_alternative_minus_raw": float(delta.mean()) if len(delta) else None, "ci95_delta": np.percentile(boot, [2.5, 97.5]).tolist() if boot else None})
    return records


def reconciliation(summary, legacy):
    """Tách số cũ đã truy được nguồn và số BRISC mới; không rút số do thiếu nguồn khi đã tìm được CSV."""
    legacy_accuracy = legacy.get("classification", {}).get("accuracy")
    legacy_dice = legacy.get("segmentation", {}).get("dice")
    return {"schema_version": 1, "generated_at": _now(), "rows": [
        {"metric": "DenseNet169 accuracy cũ", "value": "97,46%", "population": "118 ROI GT+15%, Roboflow test cũ", "source": "references/densenet169.ipynb, ô 9", "status": "Giữ làm nguồn cũ; khác tập BRISC mới", "status_kind": "keep"},
        {"metric": "DenseNet169 accuracy báo cáo cũ", "value": f"{legacy_accuracy*100:.2f}%" if legacy_accuracy is not None else "97,55% (chưa có CSV)", "population": "326 ROI, tập cũ 424 ảnh gộp valid+test", "source": "references/legacy_report/legacy_metrics_reference.json và classification_3class_predictions.csv", "status": "Đã tìm CSV cũ; chỉ đối soát nguồn, không dùng làm điểm BRISC", "status_kind": "warn"},
        {"metric": "Accuracy end-to-end cũ", "value": "93,86%", "population": "Chưa xác minh là end-to-end", "source": "Plan chung mục 2.6; notebook DynUNet có số Dice train0.9386", "status": "Không dùng làm số end-to-end mới", "status_kind": "retract"},
        {"metric": "DynUNet Dice test cũ", "value": "93,91%", "population": "Roboflow SegmentationTumor v4 test cũ", "source": "references/unetsegmentation.ipynb", "status": "Nguồn cũ; xem cảnh báo trùng dữ liệu", "status_kind": "warn"},
        {"metric": "DynUNet Dice báo cáo cũ", "value": f"{legacy_dice*100:.2f}%" if legacy_dice is not None else "92,77% (chưa có CSV)", "population": "326 ROI theo GT của báo cáo cũ", "source": "references/legacy_report/segmentation_summary.csv", "status": "Đã truy được CSV; không đồng nhất với crop YOLO BRISC", "status_kind": "warn"},
        {"metric": "Accuracy end-to-end BRISC mới", "value": f"{summary['end_to_end']['accuracy']*100:.2f}%", "population": f"{summary['dataset']['n_tumor']} ảnh u trong {summary['dataset']['n_images']} ca BRISC", "source": "mri_e2e_summary.json", "status": "Số mới đo ở lần chạy này", "status_kind": "new"},
    ], "legacy_provenance": legacy}


def export_mri_plan(output, rows, audit, detailed, experts, provenance, legacy, settings, n_images_total=None):
    """Xuất toàn bộ số liệu MRI cần báo cáo; R6 chỉ ghi giao Đạt, không chạy tiên lượng."""
    from evaluation_core import export_report, summarize_mri
    output = Path(output)
    all_rows = rows
    # n_images_total: số ảnh audit đã quét (424) khi xuất từ lần chạy dở dang, để n_query không bị hiểu là số ảnh đã xử lý.
    duplicates = duplicates_contract(audit, n_images_total or len(rows))
    all_summary = mri_contract(rows, duplicates, settings)
    all_segmentation = segmentation_contract(rows, duplicates)
    excluded = set(duplicates["flagged"]["det_test"])
    rows = [r for r in all_rows if r["case_id"] not in excluded]
    if len(all_rows) == 424 and len(rows) != 152:
        raise ValueError(f"Cần 152 ảnh không cờ theo audit đã chốt, thực tế {len(rows)}")
    summary = mri_contract(rows, duplicates, settings)
    summary["reporting_population"] = {"role": "primary", "n_processed": len(all_rows), "n_flagged_excluded": len(all_rows)-len(rows), "n_primary": len(rows), "selection": "Loại cờ dHash train trước khi xem kết quả; chưa xác minh độc lập bệnh nhân", "secondary_summary": "mri_e2e_summary_all424.json"}
    summary["clean_subset"]["n_excluded"] = len(all_rows)-len(rows)
    segmentation = segmentation_contract(rows, duplicates)
    recon = reconciliation(summary, legacy)
    impact = roi_impact(rows)
    for name, data in [("duplicates.json", duplicates), ("mri_e2e_summary.json", summary), ("segmentation_eval.json", segmentation), ("metric_reconciliation.json", recon), ("roi_impact.json", {"rows": impact})]:
        write_json(output/name, data)
    write_json(output/"mri_e2e_summary_all424.json", all_summary)
    write_json(output/"segmentation_eval_all424.json", all_segmentation)
    pd.DataFrame(all_rows).to_csv(output/"mri_e2e_rows_all424.csv", index=False, encoding="utf-8-sig")
    plan_rows = [{"image": r["case_id"], "case_id": r["case_id"], "source_filename": r["source_filename"], "gt_label": r["gt_label"], "n_gt_boxes": int(r["is_tumor"]), "detected": r["detected"], "pred_conf": r.get("det_conf"), "iou": r["bbox_iou"], "roi_ok": r["roi_ok"], "cls_raw": r["cls_raw"], "cls_margin": r["cls_margin15"], "odam_hit": r.get("odam_hit"), "odam_energy": r.get("odam_energy"), "finer_hit": r.get("finer_cam_hit") if r["roi_ok"] else None, "finer_energy": r.get("finer_cam_energy") if r["roi_ok"] else None, "errors": json.dumps(r.get("errors", {}), ensure_ascii=False)} for r in rows]
    pd.DataFrame(plan_rows).to_csv(output/"mri_e2e_rows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"image": r["case_id"], "gt_label": r["gt_label"], "cls_gt_margin": r.get("cls_gt_margin_app"), "cls_gt_notebook_preprocessing": r.get("cls_gt_roi15")} for r in rows if r["is_tumor"]]).to_csv(output/"mri_gt_box_rows.csv", index=False, encoding="utf-8-sig")
    for name, data in [("stage_errors.csv", summary["stages"]), ("classification_by_crop.csv", summary["classification_by_crop"]), ("per_class_end_to_end.csv", summary["per_class"]), ("xai_vs_annotation.csv", summary["xai_vs_annotation"]), ("metric_reconciliation.csv", recon["rows"]), ("roi_impact.csv", impact)]:
        pd.DataFrame(data).to_csv(output/name, index=False, encoding="utf-8-sig")
    # Hàm báo cáo chung chỉ nhận dict mô tả phân công; không có code/nạp trọng số tiên lượng ở luồng này.
    handoff = {"status": "OUTSIDE_DANG_MRI_SCOPE", "owner": "Đạt", "requirement": "R6 — ảnh hưởng bỏ mô thức trên cùng bệnh nhân thật", "model_executed": False}
    export_report(output, summarize_mri(rows), audit, handoff, experts, provenance)
    # export_report viết các CSV mở rộng; khôi phục tên bảng chính đúng hợp đồng plan.
    for name, data in [("stage_errors.csv", summary["stages"]), ("classification_by_crop.csv", summary["classification_by_crop"]), ("per_class_end_to_end.csv", summary["per_class"])]:
        pd.DataFrame(data).to_csv(output/name, index=False, encoding="utf-8-sig")
    charts(output, rows, summary, segmentation)
    numeric_errors = sum(v for v in all_summary["runtime_errors"].values())
    xai_errors = sum(r.get(m+"_status") == "error" for r in all_rows for m in ("odam", "seg_eigen_cam", "finer_cam"))
    gt_missing = sum(r.get("cls_gt_margin_app") is None for r in all_rows if r["is_tumor"])
    complete = {"scope": "Đăng MRI only", "n_images": len(rows), "n_processed": len(all_rows), "expected_n_images": 424, "full_424": len(all_rows) == 424, "core_runtime_errors": numeric_errors, "xai_runtime_errors": xai_errors, "gt_roi_missing": gt_missing, "duplicates_status": duplicates["status"], "mri_numeric_report_ready": len(all_rows) == 424 and numeric_errors == 0 and xai_errors == 0 and gt_missing == 0 and settings.get("run_xai") is True and duplicates["status"] != "NOT_RUN", "expert_review_status": experts["status"], "R6_owner": "Đạt", "survival_model_loaded": False}
    write_json(output/"completion_status.json", complete)
    payload = {"mri_e2e": summary, "segmentation": segmentation, "duplicates": duplicates, "reconciliation": recon, "prognosis_ablation": None, "expert_xai": experts, "limitations": LIMITATIONS, "completion": complete}
    write_json(output/"evaluation_summary.json", payload)
    pd.DataFrame([{"requirement": key, "evidence": evidence, "scope": scope} for key, evidence, scope in [
        ("R1", "metric_reconciliation.json/csv", "Đăng: đối soát nguồn cũ và số BRISC mới"),
        ("R2", "duplicates.json, training_overlap_audit.json", "Đăng: bốn cặp test/train"),
        ("R3", "mri_e2e_summary.json, mri_e2e_rows.csv", "Đăng: cùng 424 ca ảnh"),
        ("R4", "stage_errors.csv", "Đăng: bỏ sót/báo nhầm"),
        ("R5", "roi_impact.csv, classification_by_crop.csv, segmentation_eval.json", "Đăng: ROI, crop, Dice/IoU"),
        ("R6", "Đạt cung cấp riêng", "Ngoài notebook MRI; không chạy tiên lượng"),
        ("R7", "xai_vs_annotation.csv, xai_vs_reference.csv, expert_review_template.csv", "Đăng: số đo tham chiếu; bác sĩ chấm thật nếu có"),
        ("R8", "report.html, report_mri.html, figures/, evidence/, bao_cao_MRI.txt", "Đăng: minh chứng số liệu; tích hợp web thực hiện riêng")]]).to_csv(output/"requirements_evidence.csv", index=False, encoding="utf-8-sig")
    report_text(output, payload, impact)
    return payload


def charts(output, rows, summary, segmentation):
    """Xuất hình báo cáo chuẩn, cùng số liệu với JSON; không dùng số minh họa."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, classification_report
    figures = output/"figures"
    figures.mkdir(exist_ok=True)
    def save(fig, name):
        fig.tight_layout(); fig.savefig(figures/name, dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh([r["stage"] for r in summary["stages"]], [100*r["rate"] for r in summary["stages"]])
    ax.set_xlabel("Tỷ lệ lỗi (%) — xem mẫu số trong stage_errors.csv")
    save(fig,"01_stage_errors.png")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([r["crop"] for r in summary["classification_by_crop"]], [100*r["accuracy"] for r in summary["classification_by_crop"]])
    ax.set_ylabel("Accuracy có điều kiện (%)"); ax.set_ylim(0,100)
    save(fig,"02_crop_comparison.png")
    tumor = [r for r in rows if r["is_tumor"]]
    true = [r["gt_label"] for r in tumor]
    predicted = [r["cls_raw"] or "unresolved" for r in tumor]
    labels = [*CLASSES,"unresolved"]
    cm = confusion_matrix(true,predicted,labels=labels)
    pd.DataFrame(cm,index=labels,columns=labels).to_csv(output/"tumor_end_to_end_confusion.csv",encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7,6)); ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(4),labels,rotation=25); ax.set_yticks(range(4),labels)
    ax.set(xlabel="Nhãn ra classifier hoặc chưa ra kết quả",ylabel="Nhãn tham chiếu")
    for i in range(4):
        for j in range(4): ax.text(j,i,str(cm[i,j]),ha="center",va="center")
    save(fig,"03_tumor_confusion_including_unresolved.png")
    valid = [r for r in tumor if r["cls_raw"] is not None]
    if valid:
        report=classification_report([r["gt_label"] for r in valid],[r["cls_raw"] for r in valid],labels=list(CLASSES),output_dict=True,zero_division=0)
        pd.DataFrame(report).transpose().to_csv(output/"classification_precision_recall_f1.csv",encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8,4)); ax.hist([r["seg_dice_full"] for r in tumor],bins=20,range=(0,1))
    ax.set(xlabel="Dice toàn ảnh; ca bỏ sót/lỗi = 0",ylabel="Số ca ảnh")
    save(fig,"04_segmentation_dice_all_tumor.png")
    xai=[*summary["xai_vs_annotation"],dict(segmentation["seg_eigen_cam"],method="seg_eigen_cam")]
    fig, axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key in zip(axes,["pointing_game","energy_in_region"]):
        values=[0 if x.get(key) is None else x[key] for x in xai]
        ax.bar([x["method"] for x in xai],values); ax.set_title(key); ax.set_ylim(0,1)
        for i,x in enumerate(xai):
            if x.get(key) is None: ax.text(i,.03,"N/A",ha="center")
    save(fig,"05_xai_agreement.png")
    fig, ax=plt.subplots(figsize=(8,4)); ax.bar([r["label"] for r in summary["per_class"]],[_ratio(r["n_e2e_correct"],r["n"])*100 for r in summary["per_class"]]); ax.set(ylabel="Thành công end-to-end (%)",ylim=(0,100))
    save(fig,"06_per_class_end_to_end.png")


def report_text(output, payload, impact):
    """Sinh bản nháp báo cáo và HTML theo đúng số đã đo, tách giới hạn/xác nhận khỏi điểm số."""
    import html
    mri=payload["mri_e2e"]; seg=payload["segmentation"]
    def pct(value): return "Chưa có số liệu" if value is None else f"{100*value:.2f}%"
    lines=["BÁO CÁO ĐÁNH GIÁ MRI — PHẦN ĐĂNG",LIMITATIONS,
           f"Số chính: {mri['dataset']['n_images']} ca ảnh BRISC không cờ; {mri['dataset']['n_tumor']} ảnh u và {mri['dataset']['n_normal']} ảnh không u. Đã chạy {payload['completion']['n_processed']} ảnh; kết quả toàn bộ trong mri_e2e_summary_all424.json.",
           "Mã ca ảnh dùng chung detection–segmentation–classification; chưa xác minh mã bệnh nhân thật."]
    for stage in mri["stages"]: lines.append(f"{stage['label']}: {stage['n_error']}/{stage['n_in']} = {pct(stage['rate'])}; Wilson95% {stage['ci95']}.")
    e2e=mri["end_to_end"]
    lines.extend([f"End-to-end đúng: {e2e['n_correct']}/{e2e['n_tumor']} = {pct(e2e['accuracy'])}; CI95% {e2e['ci95']}.",f"Ảnh không u chuyển bác sĩ xác nhận: {e2e['n_normal_to_review']}/{e2e['n_normal']}; không gọi đây là chẩn đoán âm tính đúng.",f"Dice/IoU có điều kiện trong ROI: {seg['dice_mean']} / {seg['iou_mean']}; n={seg['n_detected']}.",f"Dice toàn ảnh gồm bỏ sót: {seg['full_image_all_tumor']['dice_mean_including_misses_as_zero']}.",f"Xác nhận chuyên môn: {payload['expert_xai']['status']}; không tự suy ra có bác sĩ xác nhận từ điểm khớp mask.","R6 bỏ mô thức trên cùng bệnh nhân: thuộc phần Đạt, không chạy trong notebook MRI này.","Chỉ số BRISC là số mới. Không dùng để tái tạo hoặc thay tên tập cho số 97,46%/97,55% cũ.",f"Trạng thái sẵn sàng báo cáo số MRI: {payload['completion']['mri_numeric_report_ready']}."])
    (output/"bao_cao_MRI.txt").write_text("\n\n".join(lines),encoding="utf-8")
    sections=["<!doctype html><meta charset='utf-8'><title>Báo cáo MRI Đăng</title>","<style>body{font:16px Arial;margin:30px auto;max-width:1150px;padding:20px}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:6px}img{max-width:100%}pre{white-space:pre-wrap}</style>","<h1>Báo cáo đánh giá MRI — Đăng</h1>","<pre>"+html.escape("\n\n".join(lines))+"</pre>"]
    for title, table in [("Lỗi từng chặng",mri["stages"]),("Ba kiểu crop",mri["classification_by_crop"]),("Ảnh hưởng ROI trên cùng ca",impact),("Theo lớp",mri["per_class"]),("XAI theo plan",mri["xai_vs_annotation"]),("Đối soát nguồn",payload["reconciliation"]["rows"])]:
        sections.extend([f"<h2>{title}</h2>",pd.DataFrame(table).to_html(index=False)])
    sections.extend(["<h2>Minh chứng hình</h2>"]+[f"<img src='figures/{p.name}'>" for p in sorted((output/"figures").glob("*.png"))])
    sections.append("<h2>Phần không có cờ gần trùng</h2><pre>"+html.escape(json.dumps(mri["clean_subset"],ensure_ascii=False,indent=2))+"</pre>")
    (output/"report_mri.html").write_text("\n".join(sections),encoding="utf-8")
