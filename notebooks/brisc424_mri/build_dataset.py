"""Tạo 424 ca ảnh BRISC dùng chung cho detection, segmentation và classification."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

COUNTS = {"glioma": 116, "meningioma": 102, "pituitary": 108, "normal": 98}
CLASS_IDS = {"glioma": 0, "meningioma": 1, "pituitary": 2}


def sha256(path: Path) -> str:
    """Trả SHA256 của nội dung file để kiểm tra dữ liệu và truy vết nguồn."""
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def mask_box(mask: np.ndarray) -> list[int] | None:
    """Đổi mask thành một hộp bao toàn bộ tổn thương, xyxy có cạnh phải/dưới loại trừ."""
    ys, xs = np.where(mask > 0)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def expand_box(box, width, height, margin=0.15):
    """Nới hộp theo đúng công thức ROI_MARGIN của notebook DenseNet gốc."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return [round(max(0, x1-dx)), round(max(0, y1-dy)), round(min(width, x2+dx)), round(min(height, y2+dy))]


def write_json(path, value):
    """Ghi JSON UTF-8, không cho phép NaN để báo cáo đọc được ở công cụ khác."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def build(source: Path, output: Path, seed: int = 42):
    """Chọn mẫu test cố định trước suy luận, sao chép ảnh/nhãn và ghi manifest chung."""
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Không ghi đè dataset đã tạo: {output}")
    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        original = list(csv.DictReader(stream))
    candidates = [r for r in original if r["task"] == "classification" and r["split"] == "test" and r["is_mask"].lower() == "false"]
    rng = random.Random(seed)
    selected = []
    for label, count in COUNTS.items():
        source_label = "no_tumor" if label == "normal" else label
        pool = sorted([r for r in candidates if r["tumor_label"] == source_label], key=lambda r: r["filename"])
        if len(pool) < count:
            raise ValueError(f"Thiếu ảnh lớp {label}: {len(pool)} < {count}")
        selected.extend((label, r) for r in sorted(rng.sample(pool, count), key=lambda r: r["filename"]))
    if len({r["sha256"] for _, r in selected}) != 424:
        raise ValueError("Mẫu được chọn có ảnh trùng byte; cần xem nguồn trước khi tạo.")
    directories = ["images", "masks", "source_masks", "detection/test/images", "detection/test/labels", "segmentation/test/images", "segmentation/test/masks"]
    directories += [f"classification/test/{label}" for label in COUNTS]
    directories += [f"classification_roi_gt15/test/{label}" for label in CLASS_IDS]
    for directory in directories:
        (output / directory).mkdir(parents=True, exist_ok=True)
    rows, coco_images, coco_annotations = [], [], []
    for number, (label, original_row) in enumerate(selected, 1):
        case_id = f"BRISC-EVAL-{number:04d}"
        filename = original_row["filename"]
        image_source = source / Path(original_row["relative_path"].replace("\\", "/"))
        if sha256(image_source) != original_row["sha256"]:
            raise ValueError(f"Ảnh nguồn khác checksum manifest: {filename}")
        with Image.open(image_source) as im:
            image = im.convert("RGB")
            width, height = image.size
        mask_source = source / "segmentation_task/test/masks" / (image_source.stem + ".png")
        mask_source_hash = ""
        if label == "normal":
            mask = np.zeros((height, width), dtype=np.uint8)
            mask_origin = "synthetic_empty_from_no_tumor_label"
        else:
            with Image.open(mask_source) as im:
                # Mask gốc có các mức 1..6 gần nền do nén; ngưỡng 128 tránh biến nhiễu biên thành u.
                mask = (np.asarray(im.convert("L")) >= 128).astype(np.uint8) * 255
            if mask.shape != (height, width) or not mask.any():
                raise ValueError(f"Mask rỗng hoặc lệch kích thước: {filename}")
            segmentation_source = source / "segmentation_task/test/images" / filename
            with Image.open(segmentation_source) as im:
                if not np.array_equal(np.asarray(im.convert("RGB")), np.asarray(image)):
                    raise ValueError(f"Ảnh classification và segmentation khác pixel: {filename}")
            mask_origin = "BRISC_provided_mask"
            mask_source_hash = sha256(mask_source)
            shutil.copy2(mask_source, output / "source_masks" / f"{case_id}.png")
        bbox = mask_box(mask)
        image_rel, mask_rel = f"images/{case_id}.jpg", f"masks/{case_id}.png"
        shutil.copy2(image_source, output / image_rel)
        Image.fromarray(mask).save(output / mask_rel)
        for relative in [f"detection/test/images/{case_id}.jpg", f"segmentation/test/images/{case_id}.jpg", f"classification/test/{label}/{case_id}.jpg"]:
            shutil.copy2(output / image_rel, output / relative)
        shutil.copy2(output / mask_rel, output / f"segmentation/test/masks/{case_id}.png")
        yolo = ""
        roi_rel, roi_box = "", None
        if bbox:
            x1, y1, x2, y2 = bbox
            yolo = f"{CLASS_IDS[label]} {(x1+x2)/2/width:.10f} {(y1+y2)/2/height:.10f} {(x2-x1)/width:.10f} {(y2-y1)/height:.10f}\n"
            roi_box = expand_box(bbox, width, height)
            roi_rel = f"classification_roi_gt15/test/{label}/{case_id}.png"
            # Baseline theo nhãn thật được tách riêng, không được gọi là kết quả end-to-end.
            image.convert("L").crop(roi_box).resize((224, 224), Image.Resampling.BILINEAR).save(output / roi_rel)
            coco_annotations.append({"id": len(coco_annotations)+1, "image_id": number, "category_id": CLASS_IDS[label]+1, "bbox": [x1, y1, x2-x1, y2-y1], "area": int((mask > 0).sum()), "iscrowd": 0})
        (output / f"detection/test/labels/{case_id}.txt").write_text(yolo, encoding="utf-8")
        coco_images.append({"id": number, "file_name": f"{case_id}.jpg", "width": width, "height": height})
        rows.append({"case_id": case_id, "patient_id": "", "patient_id_status": "unavailable_in_BRISC", "source_filename": filename, "source_split": "test", "source_class": original_row["tumor_label"], "class_name": label, "plane": original_row["plane_label"], "width": width, "height": height, "image_path": image_rel, "mask_path": mask_rel, "mask_origin": mask_origin, "bbox_xyxy": json.dumps(bbox), "bbox_origin": "derived_from_mask" if bbox else "none_no_tumor", "image_sha256": sha256(output / image_rel), "mask_sha256": sha256(output / mask_rel), "source_mask_sha256": mask_source_hash, "classification_roi_gt15_path": roi_rel, "roi_gt15_xyxy": json.dumps(roi_box)})
    with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "manifest.json", rows)
    write_json(output / "selection_protocol.json", {"dataset": "BRISC_Evaluation_424", "source_split": "test", "seed": seed, "class_counts": COUNTS, "unit": "image_case_not_verified_patient", "selection_before_inference": True, "mask_binarization_threshold_uint8": 128, "source_masks_preserved": True, "bbox": "single_union_box_from_thresholded_mask", "normal_masks": "generated_empty_from_image_class", "roi_baseline": "GT box + 15% margin, grayscale, 224x224 PIL bilinear", "independence_from_model_training": "not_verified_requires_cross_dataset_duplicate_audit", "manifest_sha256": sha256(output / "manifest.csv")})
    write_json(output / "detection/test/annotations_bbox_only.json", {"images": coco_images, "annotations": coco_annotations, "categories": [{"id": i+1, "name": name} for name, i in CLASS_IDS.items()], "info": {"description": "Chỉ bbox suy từ mask; mask PNG riêng là nhãn phân đoạn chuẩn."}})
    (output / "detection/data.yaml").write_text("# Dataset chỉ đánh giá; không khai báo train hoặc val.\npath: .\ntest: test/images\nnames:\n  0: glioma\n  1: meningioma\n  2: pituitary\n", encoding="utf-8")
    result = verify(output)
    write_json(output / "integrity_report.json", result)
    return result


def verify(root: Path):
    """Kiểm tra đủ 424 mã ca, checksum, mask, bbox và bản sao giữa ba nhiệm vụ."""
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert len(rows) == 424 and len({r["case_id"] for r in rows}) == 424
    assert len({r["source_filename"] for r in rows}) == 424
    assert len({r["image_sha256"] for r in rows}) == 424
    actual = {label: sum(r["class_name"] == label for r in rows) for label in COUNTS}
    assert actual == COUNTS
    expected_ids = {r["case_id"] for r in rows}
    for folder in ("images", "masks", "detection/test/images", "detection/test/labels", "segmentation/test/images", "segmentation/test/masks"):
        assert {p.stem for p in (root / folder).iterdir() if p.is_file()} == expected_ids, folder
    for row in rows:
        cid, label = row["case_id"], row["class_name"]
        assert row["patient_id"] == "" and row["source_split"] == "test"
        assert sha256(root / row["image_path"]) == row["image_sha256"]
        assert sha256(root / row["mask_path"]) == row["mask_sha256"]
        for rel in [f"detection/test/images/{cid}.jpg", f"segmentation/test/images/{cid}.jpg", f"classification/test/{label}/{cid}.jpg"]:
            assert sha256(root / rel) == row["image_sha256"], rel
        assert sha256(root / f"segmentation/test/masks/{cid}.png") == row["mask_sha256"]
        with Image.open(root / row["mask_path"]) as im:
            mask = np.asarray(im)
        assert mask.shape == (row["height"], row["width"])
        assert set(np.unique(mask)) <= {0, 255}
        box = mask_box(mask)
        assert box == json.loads(row["bbox_xyxy"])
        lines = (root / f"detection/test/labels/{cid}.txt").read_text().splitlines()
        if label == "normal":
            assert box is None and not lines and not row["classification_roi_gt15_path"]
        else:
            assert box is not None and len(lines) == 1
            assert sha256(root / "source_masks" / f"{cid}.png") == row["source_mask_sha256"]
            with Image.open(root / "source_masks" / f"{cid}.png") as original:
                assert np.array_equal(mask, (np.asarray(original.convert("L")) >= 128).astype(np.uint8)*255)
            cls, xc, yc, bw, bh = map(float, lines[0].split())
            assert int(cls) == CLASS_IDS[label]
            rebuilt = [(xc-bw/2)*row["width"], (yc-bh/2)*row["height"], (xc+bw/2)*row["width"], (yc+bh/2)*row["height"]]
            assert np.allclose(rebuilt, box, atol=1e-6)
            with Image.open(root / row["classification_roi_gt15_path"]) as im:
                assert im.size == (224, 224)
    protocol = json.loads((root / "selection_protocol.json").read_text(encoding="utf-8"))
    assert protocol["manifest_sha256"] == sha256(root / "manifest.csv")
    return {"status": "PASS", "n_cases": len(rows), "class_counts": actual, "n_provided_tumor_masks": 326, "n_generated_empty_normal_masks": 98, "n_shared_image_ids": 424, "n_verified_original_patient_ids": 0, "cross_dataset_training_overlap": "NOT_CHECKED", "manifest_sha256": protocol["manifest_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify), indent=2))
    else:
        if args.source is None or args.output is None:
            parser.error("Cần --source và --output, hoặc --verify")
        print(json.dumps(build(args.source, args.output, args.seed), indent=2))
