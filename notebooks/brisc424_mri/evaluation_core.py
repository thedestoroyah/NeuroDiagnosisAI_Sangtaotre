"""Đánh giá MRI theo cùng mã ca; tách số đo mô hình, lỗi vận hành và xác nhận chuyên môn."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from build_dataset import COUNTS, expand_box, sha256, verify, write_json

LIMITATIONS = ("NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. "
               "Đánh giá BRISC có đơn vị là ảnh/ca kỹ thuật, không phải bệnh nhân đã xác minh. "
               "Nhãn tham chiếu là mask của bộ BRISC; so khớp mask không thay thế xác nhận chuyên môn. "
               "Ảnh không phát hiện u vẫn cần bác sĩ xác nhận. Chưa có thẩm định lâm sàng tiền cứu.")
METHODS = ("odam", "seg_eigen_cam", "finer_cam")


def box_iou(a, b):
    """Tính IoU hộp xyxy; hộp thiếu hoặc rỗng trả 0."""
    if a is None or b is None:
        return 0.0
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = max(0, a[2]-a[0])*max(0, a[3]-a[1]) + max(0, b[2]-b[0])*max(0, b[3]-b[1]) - intersection
    return float(intersection / union) if union else 0.0


def dice_iou(pred, gt):
    """Tính Dice/IoU mask nhị phân, cả hai rỗng bằng 1."""
    pred, gt = np.asarray(pred) > 0, np.asarray(gt) > 0
    if pred.shape != gt.shape:
        raise ValueError(f"Mask lệch kích thước: {pred.shape} != {gt.shape}")
    inter, size, union = (pred & gt).sum(), pred.sum()+gt.sum(), (pred | gt).sum()
    return (float(2*inter/size) if size else 1.0, float(inter/union) if union else 1.0)


def wilson(k, n):
    """Khoảng tin cậy Wilson 95%; mẫu rỗng là chưa có số liệu, trả None."""
    if not n:
        return None
    p, z = k/n, 1.96
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0., center-half), min(1., center+half)]


def rate(name, k, n):
    """Trả tử số, mẫu số, tỷ lệ và khoảng tin cậy để tránh bảng thiếu ngữ cảnh."""
    return {"stage": name, "n_error": int(k), "n_in": int(n), "rate": float(k/n) if n else None, "ci95": wilson(k, n)}


def xai_scores(heatmap, reference):
    """So heatmap với nhãn trong đúng hệ tọa độ; map rỗng không tạo pointing hit giả."""
    ref = np.asarray(reference) > 0
    h = np.asarray(heatmap, dtype=np.float32)
    if h.ndim != 2 or not np.isfinite(h).all():
        raise ValueError("Heatmap phải là mảng 2D hữu hạn")
    if h.shape != ref.shape:
        h = cv2.resize(h, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LINEAR)
    h = np.maximum(h, 0)
    energy = float(h.sum())
    if energy <= 1e-12:
        return {"hit": False, "energy": 0., "empty_heatmap": True}
    y, x = np.unravel_index(int(np.argmax(h)), h.shape)
    return {"hit": bool(ref[y, x]), "energy": float(h[ref].sum()/energy), "empty_heatmap": False}


def dhash(path):
    """dHash 64 bit để phát hiện gần trùng dù khác tên hoặc kích thước ảnh."""
    with Image.open(path) as im:
        data = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    result = 0
    for bit in (data[:, 1:] > data[:, :-1]).ravel():
        result = (result << 1) | int(bit)
    return result


def audit_duplicates(dataset, training_dirs, out):
    """Ghi các cặp gần trùng trong 424 ca và giữa 424 ca với các thư mục train cung cấp."""
    rows = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    query = [(r["case_id"], dhash(dataset / r["image_path"]), r["image_sha256"]) for r in rows]
    within = []
    for i, (cid, value, checksum) in enumerate(query):
        for other, h, other_checksum in query[i+1:]:
            distance = (value ^ h).bit_count()
            if distance <= 6:
                within.append({"case_id": cid, "other_case_id": other, "distance": distance, "exact_bytes": checksum == other_checksum})
    matches, scanned, missing = [], [], []
    for directory in map(Path, training_dirs):
        if not directory.is_dir():
            missing.append(str(directory))
            continue
        files = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for path in files:
            h = dhash(path)
            matching = [(cid, (q ^ h).bit_count(), checksum) for cid, q, checksum in query if (q ^ h).bit_count() <= 6]
            if matching:
                checksum = sha256(path)
                matches.extend({"case_id": cid, "training_path": str(path), "hamming": distance, "exact_bytes": image_hash == checksum} for cid, distance, image_hash in matching)
        scanned.append({"directory": str(directory), "n_images": len(files)})
    flagged = sorted({m["case_id"] for m in matches})
    result = {"status": "DONE_FOR_SUPPLIED_DIRS" if scanned and not missing else "PARTIAL" if scanned else "NOT_RUN", "threshold": 6, "within_subset_near_duplicates": within, "training_dirs_scanned": scanned, "missing_dirs": missing, "training_matches": matches, "flagged_case_ids": flagged, "interpretation": "Cờ dHash cần xem bằng mắt. Không đổi mẫu sau khi biết kết quả. Không khẳng định độc lập bệnh nhân hoặc đã phủ mọi nguồn train."}
    write_json(Path(out), result)
    return result


def load_models(repo, weights, device):
    """Nạp đúng wrapper đang phục vụ app; không cần nạp mô hình tiên lượng cho MRI."""
    sys.path.insert(0, str(Path(repo) / "backend"))
    from ai_core.architectures.yolo_net import YOLODetector
    from ai_core.architectures.unet import UNetSegmenter
    from ai_core.architectures.densenet_classifier import DenseNetClassifier
    from ai_core.architectures.xai_factory import XAIFactory
    detector, segmentor, classifier = YOLODetector(device=device), UNetSegmenter(device=device), DenseNetClassifier(device=device)
    detector.load_weights(str(weights / "yolo_weights.pt"))
    unet = next((weights / f for f in ["unet_weight.pt", "unet_weights.pt"] if (weights / f).is_file()), None)
    if unet is None:
        raise FileNotFoundError("Thiếu trọng số DynUNet")
    segmentor.load_weights(str(unet))
    classifier.load_weights(str(weights / "densenet169_weights.pth"))
    return {"detector": detector, "segmentor": segmentor, "classifier": classifier, "odam": XAIFactory.detection(detector), "seg_eigen_cam": XAIFactory.segmentation(segmentor), "finer_cam": XAIFactory.classification(classifier)}


def normalize_label(label):
    """Chuẩn hóa nhãn ứng dụng về glioma/meningioma/pituitary."""
    return str(label).lower().split()[0]


def _save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Không ghi được ảnh minh chứng: {path}")


def read_reference_mask(path):
    """Đọc nhãn H×W ổn định, không chịu tác động của bản vá cv2.imread từ Ultralytics."""
    with Image.open(path) as mask_image:
        return np.asarray(mask_image.convert("L")).copy()


def order_cases(cases, first_ids=None):
    """Đưa các ca trong first_ids lên đầu, giữ nguyên thứ tự manifest trong mỗi nhóm (sắp xếp ổn định).

    Dùng để chạy 152 ca không cờ (số chính thức) trước, có kết quả sớm mà không bỏ ca nào.
    """
    if not first_ids:
        return list(cases)
    return sorted(cases, key=lambda case: case["case_id"] not in first_ids)


def run_mri(dataset, models, output, limit=None, run_xai=True, confidence=0.25, roi_iou=0.5, first_ids=None):
    """Chạy cùng ảnh qua các chặng, lưu từng dòng và ảnh; lỗi ở chặng trước không bị loại khỏi mẫu số E2E."""
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "mri_rows.jsonl").exists():
        raise FileExistsError("Thư mục đã có lần chạy MRI; chọn thư mục kết quả mới để không trộn số liệu")
    verify(dataset)
    cases = order_cases(json.loads((dataset / "manifest.json").read_text(encoding="utf-8")), first_ids)
    if limit is not None:
        cases = cases[:limit]
    if hasattr(models["detector"], "confidence_threshold"):
        models["detector"].confidence_threshold = confidence
    rows, review = [], []
    for index, case in enumerate(cases):
        start = time.perf_counter()
        cid, label = case["case_id"], case["class_name"]
        evidence = output / "evidence" / cid
        row = {"case_id": cid, "source_filename": case["source_filename"], "gt_label": label, "is_tumor": label != "normal", "gt_bbox": json.loads(case["bbox_xyxy"]), "detected": False, "detection_status": "not_run", "segmentation_status": "not_run", "classification_status": "not_run", "gt_roi_status": "not_run", "roi_ok": False, "bbox_iou": None, "cls_raw": None, "cls_margin15": None, "cls_gt_margin_app": None, "cls_gt_roi15": None, "seg_dice_full": 0. if label != "normal" else None, "seg_iou_full": 0. if label != "normal" else None, "seg_dice_conditional_roi": None, "seg_iou_conditional_roi": None, "errors": {}}
        for method in METHODS:
            row.update({f"{method}_status": "not_run", f"{method}_hit": None, f"{method}_energy": None})
        image = cv2.imread(str(dataset / case["image_path"]))
        # Ultralytics vá cv2.imread và có thể trả mask H×W×1 dù yêu cầu grayscale.
        # PIL bảo đảm nhãn luôn H×W, tránh lỗi broadcast hoặc indexing ở segmentation/XAI.
        gt = read_reference_mask(dataset / case["mask_path"])
        if image is None or gt is None:
            raise ValueError(f"Dataset đã kiểm nhưng không đọc được {cid}")
        _save_image(evidence / "00_original.jpg", image)
        _save_image(evidence / "00_reference_mask.png", gt)
        gt_box_mask = np.zeros(gt.shape, dtype=np.uint8)
        if row["gt_bbox"]:
            gx1, gy1, gx2, gy2 = row["gt_bbox"]
            gt_box_mask[gy1:gy2, gx1:gx2] = 255
        if row["is_tumor"]:
            try:
                # Ba kiểu crop chính dùng cùng tiền xử lý của app để cô lập khác biệt vùng cắt.
                gx1, gy1, gx2, gy2 = expand_box(row["gt_bbox"], image.shape[1], image.shape[0])
                row["cls_gt_margin_app"] = normalize_label(models["classifier"].predict(image[gy1:gy2, gx1:gx2])[0])
                row["gt_roi_status"] = "ok"
            except Exception as exc:
                row["gt_roi_status"] = "error"
                row["errors"]["gt_roi_app"] = str(exc)
            try:
                # Baseline notebook gốc: ROI theo GT, grayscale, PIL resize; tách khỏi đường phục vụ app.
                roi_gt = cv2.imread(str(dataset / case["classification_roi_gt15_path"]))
                row["cls_gt_roi15"] = normalize_label(models["classifier"].predict(roi_gt)[0])
            except Exception as exc:
                row["errors"]["gt_roi_notebook"] = str(exc)
        try:
            bbox, drawn, conf = models["detector"].predict(image)
            row["detection_status"] = "ok"
            row["detected"] = bbox is not None
            row["pred_bbox"], row["det_conf"] = bbox, float(conf) if conf is not None else None
            _save_image(evidence / "01_detection.jpg", drawn)
        except Exception as exc:
            bbox = None
            row["detection_status"] = "error"
            row["errors"]["detection"] = str(exc)
        if bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
                raise ValueError(f"Detector trả hộp ngoài ảnh: {cid} {bbox}")
            crop, local_gt = image[y1:y2, x1:x2], gt[y1:y2, x1:x2]
            row["bbox_iou"] = box_iou(bbox, row["gt_bbox"])
            row["roi_ok"] = row["is_tumor"] and row["bbox_iou"] >= roi_iou
            _save_image(evidence / "02_roi.jpg", crop)
            try:
                pred_mask, _ = models["segmentor"].predict(crop)
                full_mask = np.zeros(gt.shape, np.uint8)
                full_mask[y1:y2, x1:x2] = pred_mask
                row["segmentation_status"] = "ok"
                if row["is_tumor"]:
                    row["seg_dice_full"], row["seg_iou_full"] = dice_iou(full_mask, gt)
                    row["seg_dice_conditional_roi"], row["seg_iou_conditional_roi"] = dice_iou(pred_mask, local_gt)
                _save_image(evidence / "03_pred_mask.png", full_mask)
            except Exception as exc:
                pred_mask = None
                row["segmentation_status"] = "error"
                row["errors"]["segmentation"] = str(exc)
            # Đường app chỉ phân loại sau khi phân đoạn thành công; không chấm thành công cho ca bị lỗi trước đó.
            if row["segmentation_status"] == "ok":
                try:
                    raw_label, cls_conf, probs = models["classifier"].predict(crop)
                    row.update(cls_raw=normalize_label(raw_label), cls_conf=float(cls_conf), class_probabilities=probs, classification_status="ok")
                except Exception as exc:
                    row["classification_status"] = "error"
                    row["errors"]["classification"] = str(exc)
            try:
                mx1, my1, mx2, my2 = expand_box(bbox, image.shape[1], image.shape[0])
                row["cls_margin15"] = normalize_label(models["classifier"].predict(image[my1:my2, mx1:mx2])[0])
            except Exception as exc:
                row["errors"]["crop_margin15"] = str(exc)
            if run_xai:
                calls = {
                    "odam": (lambda: models["odam"].generate(image_bgr=image, bbox=bbox, confidence=conf), gt),
                    "seg_eigen_cam": (lambda: models["seg_eigen_cam"].generate(roi_bgr=crop, roi_mask=pred_mask), local_gt),
                    "finer_cam": (lambda: models["finer_cam"].generate(roi_bgr=crop), local_gt),
                }
                for method, (call, reference) in calls.items():
                    if method == "seg_eigen_cam" and pred_mask is None:
                        continue
                    if method == "finer_cam" and row["classification_status"] != "ok":
                        continue
                    try:
                        cam = call()
                        scores = xai_scores(cam.heatmap, reference)
                        row.update({f"{method}_status": "ok", f"{method}_hit": scores["hit"], f"{method}_energy": scores["energy"], f"{method}_empty_heatmap": scores["empty_heatmap"]})
                        row.update({f"{method}_mask_hit": scores["hit"], f"{method}_mask_energy": scores["energy"]})
                        if method in ("odam", "finer_cam"):
                            bbox_reference = gt_box_mask if method == "odam" else gt_box_mask[y1:y2, x1:x2]
                            bbox_scores = xai_scores(cam.heatmap, bbox_reference)
                            row.update({f"{method}_hit": bbox_scores["hit"], f"{method}_energy": bbox_scores["energy"]})
                        np.save(evidence / f"{method}_heatmap.npy", cam.heatmap)
                        _save_image(evidence / f"{method}_overlay.jpg", cam.overlay_bgr)
                        write_json(evidence / f"{method}_metadata.json", {"warning": getattr(cam, "warning", None), "plan_reference": "GT_bbox" if method in ("odam", "finer_cam") else "GT_mask", "additional_reference": "BRISC_mask" if row["is_tumor"] else "generated_empty_normal_mask"})
                        review.append({"case_id": cid, "method": method, "gt_label": label, "image_path": f"evidence/{cid}/00_original.jpg", "reference_mask_path": f"evidence/{cid}/00_reference_mask.png", "overlay_path": f"evidence/{cid}/{method}_overlay.jpg", "reviewer_id": "", "reviewer_role": "", "credentials_verified": "", "rating": "", "clinical_plausible": "", "comment": "", "reviewed_at": ""})
                    except Exception as exc:
                        row[f"{method}_status"] = "error"
                        row["errors"][method] = str(exc)
        row["e2e_tumor_correct"] = bool(row["is_tumor"] and row["roi_ok"] and row["classification_status"] == "ok" and row["cls_raw"] == label)
        row["normal_referred_for_confirmation"] = bool(not row["is_tumor"] and row["detection_status"] == "ok" and not row["detected"])
        row["elapsed_seconds"] = time.perf_counter()-start
        rows.append(row)
        # Checkpoint từng ảnh để chạy lâu vẫn giữ kết quả; lần chạy mới có thư mục riêng.
        with (output / "mri_rows.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if (index+1) % 20 == 0 or index+1 == len(cases):
            print(f"MRI {index+1}/{len(cases)}", flush=True)
    write_json(output / "mri_rows.json", rows)
    flat = [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows]
    pd.DataFrame(flat).to_csv(output / "mri_rows.csv", index=False, encoding="utf-8-sig")
    columns = ["case_id", "method", "gt_label", "image_path", "reference_mask_path", "overlay_path", "reviewer_id", "reviewer_role", "credentials_verified", "rating", "clinical_plausible", "comment", "reviewed_at"]
    pd.DataFrame(review, columns=columns).to_csv(output / "expert_review_template.csv", index=False, encoding="utf-8-sig")
    return rows


def summarize_mri(rows, excluded=None):
    """Tổng hợp lỗi theo đúng mẫu số; không coi chuyển bác sĩ là chẩn đoán âm tính đúng."""
    tumor = [r for r in rows if r["is_tumor"]]
    normal = [r for r in rows if not r["is_tumor"]]
    tumor_detected = [r for r in tumor if r["detected"]]
    roi_good = [r for r in tumor if r["roi_ok"]]
    cls_ready = [r for r in roi_good if r["classification_status"] == "ok"]
    stages = [
        rate("detection_runtime_error", sum(r["detection_status"] == "error" for r in rows), len(rows)),
        rate("detection_miss_successful_reads", sum(r["detection_status"] == "ok" and not r["detected"] for r in tumor), sum(r["detection_status"] == "ok" for r in tumor)),
        rate("detection_no_success_including_runtime_error", sum(not r["detected"] for r in tumor), len(tumor)),
        rate("false_positive_on_normal", sum(r["detected"] for r in normal), sum(r["detection_status"] == "ok" for r in normal)),
        rate("roi_iou_below_0_5", sum(not r["roi_ok"] for r in tumor_detected), len(tumor_detected)),
        rate("segmentation_runtime_error", sum(r["segmentation_status"] == "error" for r in tumor_detected), len(tumor_detected)),
        rate("classification_runtime_error", sum(r["classification_status"] == "error" for r in tumor_detected), sum(r["segmentation_status"] == "ok" for r in tumor_detected)),
        rate("classification_error_given_good_roi_and_success", sum(r["cls_raw"] != r["gt_label"] for r in cls_ready), len(cls_ready)),
        rate("end_to_end_tumor_failure", sum(not r["e2e_tumor_correct"] for r in tumor), len(tumor)),
    ]
    crops = []
    for key in ["cls_gt_margin_app", "cls_raw", "cls_margin15", "cls_gt_roi15"]:
        values = [r for r in tumor if r.get(key) is not None]
        k = sum(r[key] == r["gt_label"] for r in values)
        crops.append({"crop": key, "n_available": len(values), "n_tumor_total": len(tumor), "n_correct": k, "accuracy_conditional": k/len(values) if values else None, "correct_fraction_all_tumor": k/len(tumor) if tumor else None, "ci95_conditional": wilson(k, len(values))})
    xai = []
    for method in METHODS:
        # Nhóm chính: mọi ảnh có u sinh được heatmap, không chỉ chọn các ROI đúng.
        eligible = [r for r in tumor if r[f"{method}_status"] == "ok"]
        good = [r for r in eligible if r["roi_ok"]]
        hit = lambda r: r.get(f"{method}_mask_hit", r[f"{method}_hit"])
        energy = lambda r: r.get(f"{method}_mask_energy", r[f"{method}_energy"])
        xai.append({"method": method, "reference": "BRISC_provided_mask", "n_tumor_total": len(tumor), "n_generated": len(eligible), "n_runtime_error": sum(r[f"{method}_status"] == "error" for r in tumor), "pointing_hit_rate_generated": np.mean([hit(r) for r in eligible]).item() if eligible else None, "pointing_ci95": wilson(sum(hit(r) for r in eligible), len(eligible)), "energy_mean_generated": np.mean([energy(r) for r in eligible]).item() if eligible else None, "n_good_roi_generated": len(good), "pointing_hit_rate_good_roi": np.mean([hit(r) for r in good]).item() if good else None})
    correct = sum(r["e2e_tumor_correct"] for r in tumor)
    result = {"dataset": {"n_images": len(rows), "n_tumor": len(tumor), "n_normal": len(normal), "unit": "image_case", "verified_patient_ids": False}, "stages": stages, "end_to_end": {"definition": "tumor: detection + IoU>=0.5 + successful segmentation execution + correct class; no Dice threshold imposed", "n_correct_tumor": correct, "n_tumor": len(tumor), "tumor_success_rate": correct/len(tumor) if tumor else None, "ci95": wilson(correct, len(tumor)), "n_normal_to_physician_confirmation": sum(r["normal_referred_for_confirmation"] for r in normal), "normal_is_not_autonomous_negative_diagnosis": True}, "classification_by_crop": crops, "segmentation": {"dice_mean_all_tumor_including_misses_as_zero": np.mean([r["seg_dice_full"] for r in tumor]).item() if tumor else None, "iou_mean_all_tumor_including_misses_as_zero": np.mean([r["seg_iou_full"] for r in tumor]).item() if tumor else None, "n_tumor": len(tumor), "n_successfully_segmented": sum(r["segmentation_status"] == "ok" for r in tumor), "dice_mean_detected_roi_only": np.mean([r["seg_dice_conditional_roi"] for r in tumor if r["seg_dice_conditional_roi"] is not None]).item() if any(r["seg_dice_conditional_roi"] is not None for r in tumor) else None}, "xai_vs_reference_masks": xai, "per_class": [{"class_name": label, "n": len(group), "n_correct_e2e": sum(r["e2e_tumor_correct"] for r in group)} for label in ["glioma", "meningioma", "pituitary"] if (group := [r for r in tumor if r["gt_label"] == label])], "limitations": LIMITATIONS}
    if excluded is not None:
        retained = [r for r in rows if r["case_id"] not in set(excluded)]
        result["duplicate_flag_excluded_analysis"] = {"n_flagged_excluded": len(rows)-len(retained), "summary": summarize_mri(retained)}
    joint = sum(r["e2e_tumor_correct"] and r["seg_dice_full"] >= .5 for r in tumor)
    result["end_to_end"]["joint_success_class_and_full_mask_dice_ge_0_5"] = {"n_correct": joint, "n_tumor": len(tumor), "rate": joint/len(tumor) if tumor else None, "ci95": wilson(joint, len(tumor)), "note": "Ngưỡng Dice 0.5 là chỉ số mô tả bổ sung đã định trước, không phải ngưỡng đạt lâm sàng."}
    return result


def expert_summary(filled_csv, rows):
    """Kiểm phiếu thật, chỉ tổng hợp bác sĩ có khai báo xác minh; phiếu nhóm tách riêng."""
    if filled_csv is None or not Path(filled_csv).is_file():
        return {"status": "NOT_REVIEWED", "n_verified_expert_ratings": 0, "message": "Chưa có phiếu chuyên gia hoàn tất. Không suy ra xác nhận chuyên môn từ điểm khớp mask."}
    df = pd.read_csv(filled_csv, keep_default_na=False)
    required = {"case_id", "method", "rating", "reviewer_id", "reviewer_role", "credentials_verified", "reviewed_at"}
    if not required <= set(df):
        raise ValueError(f"Thiếu cột phiếu: {required-set(df)}")
    df = df[df.rating.astype(str).str.strip() != ""].copy()
    if df.empty:
        return {"status": "NOT_REVIEWED", "n_verified_expert_ratings": 0}
    df["rating"] = pd.to_numeric(df.rating, errors="raise")
    if not df.rating.between(1, 5).all() or not (df.rating % 1 == 0).all():
        raise ValueError("Rating chuyên gia phải là số nguyên 1–5")
    valid_pairs = {(r["case_id"], method) for r in rows for method in METHODS if r[f"{method}_status"] == "ok"}
    if any((r.case_id, r.method) not in valid_pairs for r in df.itertuples()):
        raise ValueError("Phiếu tham chiếu ca/phương pháp không có heatmap ở lần chạy này")
    if df.duplicated(["case_id", "method", "reviewer_id"]).any() or (df.reviewer_id.str.strip() == "").any() or (df.reviewed_at.str.strip() == "").any():
        raise ValueError("Phiếu trùng hoặc thiếu người chấm/ngày chấm")
    verified = df.credentials_verified.astype(str).str.lower().isin(["true", "1", "yes"])
    professional = df.reviewer_role.astype(str).str.lower().isin(["radiologist", "physician", "bác sĩ", "bác sĩ chẩn đoán hình ảnh"])
    experts = df[verified & professional]
    by_method = [{"method": method, "n": len(g), "n_cases": g.case_id.nunique(), "mean_rating": float(g.rating.mean()), "share_rating_ge4": float((g.rating >= 4).mean())} for method in METHODS if not (g := experts[experts.method == method]).empty]
    return {"status": "EXPERT_RATINGS_AVAILABLE" if len(experts) else "TEAM_OR_UNVERIFIED_ONLY", "n_verified_expert_ratings": len(experts), "n_other_ratings": len(df)-len(experts), "by_method": by_method, "verification_note": "credentials_verified do người tổ chức xác minh và khai báo; notebook không tự xác thực hành nghề. Điểm chấm không phải phê duyệt dùng chẩn đoán độc lập."}


def export_report(output, mri, duplicate_audit, prognosis, experts, provenance):
    """Xuất JSON, bảng CSV, HTML và hình minh chứng; trạng thái thiếu luôn hiển thị rõ."""
    import html
    import matplotlib.pyplot as plt
    output = Path(output)
    report = {"generated_at": datetime.now(timezone(timedelta(hours=7))).isoformat(), "mri": mri, "duplicates": duplicate_audit, "prognosis_ablation": prognosis, "expert_review": experts, "provenance": provenance, "limitations": LIMITATIONS}
    write_json(output / "evaluation_summary.json", report)
    pd.DataFrame(mri["stages"]).to_csv(output / "stage_errors.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mri["classification_by_crop"]).to_csv(output / "classification_by_crop.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mri["xai_vs_reference_masks"]).to_csv(output / "xai_vs_reference.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mri["per_class"]).to_csv(output / "per_class_end_to_end.csv", index=False, encoding="utf-8-sig")
    if (output / "mri_rows.json").is_file():
        raw = json.loads((output / "mri_rows.json").read_text(encoding="utf-8"))
        actual = [r["gt_label"] for r in raw]
        predicted = [r["cls_raw"] if r["classification_status"] == "ok" else "physician_confirmation" if r["normal_referred_for_confirmation"] else "miss_or_runtime_error" for r in raw]
        confusion = pd.crosstab(pd.Series(actual, name="reference"), pd.Series(predicted, name="system_output"), dropna=False)
        confusion.to_csv(output / "end_to_end_confusion.csv", encoding="utf-8-sig")
        from sklearn.metrics import classification_report
        classified = [r for r in raw if r["is_tumor"] and r["classification_status"] == "ok"]
        if classified:
            cls_report = classification_report([r["gt_label"] for r in classified], [r["cls_raw"] for r in classified], labels=["glioma", "meningioma", "pituitary"], output_dict=True, zero_division=0)
            write_json(output / "classification_report_conditional.json", {"scope": "tumor cases with successful classifier execution; not E2E accuracy", "n": len(classified), "report": cls_report})
    stages = pd.DataFrame(mri["stages"])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(stages.stage, stages.rate.fillna(0)*100)
    ax.set_xlabel("Tỷ lệ lỗi (%) — xem mẫu số trong stage_errors.csv")
    fig.tight_layout()
    fig.savefig(output / "stage_errors.png", dpi=160)
    plt.close(fig)
    sections = ["<!doctype html><meta charset='utf-8'><title>Đánh giá BRISC 424</title>", "<style>body{font:16px Arial;max-width:1200px;margin:30px auto;padding:20px}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:8px}pre{white-space:pre-wrap}</style>", "<h1>Minh chứng đánh giá NeuroDiagnosis AI</h1>", f"<p><strong>{html.escape(LIMITATIONS)}</strong></p>", f"<p>Số ca ảnh thực chạy: {mri['dataset']['n_images']}; không gọi là 424 bệnh nhân.</p>", "<h2>Lỗi từng chặng</h2>", stages.to_html(index=False), "<img src='stage_errors.png' width='950'>"]
    audit_display = {"status": duplicate_audit.get("status"), "n_flagged": len(duplicate_audit.get("flagged_case_ids", [])), "n_near_duplicate_pairs_within_subset": len(duplicate_audit.get("within_subset_near_duplicates", [])), "training_dirs_scanned": duplicate_audit.get("training_dirs_scanned", []), "note": "Cờ dHash là nghi ngờ, cần xác nhận bằng mắt; không phải bằng chứng tự động về cùng bệnh nhân."}
    for title, value in [("Kết quả end-to-end", mri["end_to_end"]), ("Theo từng lớp u", mri["per_class"]), ("So sánh cách cắt ROI", mri["classification_by_crop"]), ("Phân đoạn", mri["segmentation"]), ("Kiểm trùng", audit_display), ("Phân tích riêng phần không có cờ gần trùng", mri.get("duplicate_flag_excluded_analysis", "Chưa có kiểm trùng")), ("XAI so với mask tham chiếu", mri["xai_vs_reference_masks"]), ("Ảnh hưởng bỏ mô thức trên cùng bệnh nhân", prognosis), ("Xác nhận chuyên môn", experts), ("Nguồn và cấu hình", provenance)]:
        sections.extend([f"<h2>{title}</h2>", "<pre>"+html.escape(json.dumps(value, ensure_ascii=False, indent=2))+"</pre>"])
    (output / "report.html").write_text("\n".join(sections), encoding="utf-8")
    return report


def provenance(repo, weights, dataset):
    """Lưu phiên bản repo, checksum trọng số và dataset để truy vết kết quả."""
    try:
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    from importlib.metadata import version, PackageNotFoundError
    versions = {}
    for name in ("torch", "torchvision", "monai", "ultralytics", "numpy", "opencv-python-headless", "pandas"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not_installed"
    wrappers = ["yolo_net.py", "unet.py", "densenet_classifier.py", "xai_odam.py", "xai_seg_eigen_cam.py", "xai_finer_cam.py", "xai_cam_utils.py"]
    return {"repo_commit": commit, "python": platform.python_version(), "platform": platform.platform(), "package_versions": versions, "source_sha256": {name: sha256(Path(repo)/"backend/ai_core/architectures"/name) for name in wrappers}, "dataset_manifest_sha256": sha256(Path(dataset) / "manifest.csv"), "weights_sha256": {p.name: sha256(p) for p in Path(weights).iterdir() if p.name in {"yolo_weights.pt", "unet_weight.pt", "unet_weights.pt", "densenet169_weights.pth"}}, "models_loaded": ["YOLOv11", "DynUNet", "DenseNet169"], "preprocessing": "MRI wrapper của repo đang triển khai; ba crop chính cùng tiền xử lý, baseline notebook gốc báo riêng", "note": "Số mới không thay thế hoặc tái tạo mặc nhiên 97.55% của báo cáo cũ"}
