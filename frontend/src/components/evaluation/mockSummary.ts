import type { EvaluationSummary } from "./types";

export const EVALUATION_LIMITATIONS =
  "NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. Số liệu dưới đây đo trên bộ dữ liệu công khai (Roboflow, BRISC 2025, TCGA/CPTAC), đơn vị là ảnh, chưa có thẩm định lâm sàng tiền cứu và chưa có nhãn do bác sĩ xác minh.";

/** Dữ liệu minh họa của plan chung, chỉ dùng khi người xem chọn chế độ mock. */
export const MOCK_EVALUATION_SUMMARY: EvaluationSummary = {
  mri_e2e: {
    schema_version: 1,
    generated_at: "2026-11-28T09:40:00+07:00",
    dataset: {name: "Brain-Tumor-Detection v2 (Roboflow, CC BY 4.0)", split: "test",
                n_images: 142, n_tumor: 116, n_normal: 26},
    settings: {yolo_conf: 0.25, roi_iou_ok: 0.5, train_crop_margin: 0.15, device: "cpu"},
    stages: [
      {stage: "detection_miss", label: "Bỏ sót u: ảnh có u nhưng YOLO không ra hộp",
       n_in: 116, n_error: 5, rate: 0.0431, ci95: [0.0185, 0.0971]},
      {stage: "detection_false_positive", label: "Báo u trên ảnh không u", n_in: 26, n_error: 1, rate: 0.0385, ci95: [0.0068, 0.1894]},
      {stage: "roi_mislocated", label: "ROI lệch: IoU < 0,5 với hộp nhãn", n_in: 111, n_error: 4, rate: 0.036, ci95: [0.0141, 0.0890]},
      {stage: "classification_error", label: "Phân loại sai trên ROI đúng", n_in: 107, n_error: 6, rate: 0.0561, ci95: [0.0259, 0.1170]}
    ],
    end_to_end: {n_tumor: 116, n_correct: 101, accuracy: 0.8707, ci95: [0.7973, 0.9202],
                   n_correct_any_roi: 104, n_normal: 26, n_normal_to_review: 25},
    classification_by_crop: [
      {crop: "gt_box_margin15", label: "Hộp nhãn + nới 15% (cách notebook)", n: 118, n_correct: 115, accuracy: 0.9746, ci95: [0.9279, 0.9913]},
      {crop: "yolo_box_raw", label: "Hộp YOLO, không nới (app hiện tại)", n: 111, n_correct: 104, accuracy: 0.9369, ci95: [0.8756, 0.9691]},
      {crop: "yolo_box_margin15", label: "Hộp YOLO + nới 15%", n: 111, n_correct: 107, accuracy: 0.964, ci95: [0.9110, 0.9859]}
    ],
    per_class: [
      {label: "glioma", n: 40, n_detected: 38, n_roi_ok: 36, n_e2e_correct: 34},
      {label: "meningioma", n: 34, n_detected: 33, n_roi_ok: 33, n_e2e_correct: 30},
      {label: "pituitary", n: 42, n_detected: 40, n_roi_ok: 38, n_e2e_correct: 37}
    ],
    xai_vs_annotation: [
      {method: "odam", label: "ODAM (phát hiện)", reference: "hộp nhãn trên ảnh gốc", n: 111, pointing_game: 0.95, energy_in_region: 0.61},
      {method: "finer_cam", label: "Finer-CAM (phân loại)", reference: "hộp nhãn cắt theo ROI", n: 107, pointing_game: 0.9, energy_in_region: 0.7}
    ],
    clean_subset: {n_excluded: 22, reason: "ảnh gần trùng ảnh train của YOLO/DenseNet hoặc DynUNet (duplicates.json)",
                     n_tumor: 96, n_correct: 84, accuracy: 0.875, ci95: [0.79, 0.93]}
  },
  duplicates: {
    schema_version: 1,
    generated_at: "2026-11-28T08:50:00+07:00",
    method: "dHash 64 bit, Hamming ≤ 6",
    pairs: [
      {query: "det_test", against: "det_train", n_query: 142, n_with_near_dup: 0},
      {query: "det_test", against: "seg_train", n_query: 142, n_with_near_dup: 22},
      {query: "seg_test", against: "seg_train", n_query: 106, n_with_near_dup: 91},
      {query: "seg_test", against: "det_train", n_query: 106, n_with_near_dup: 60}
    ],
    flagged: {det_test: ["glioma-77-_jpg.rf.<hash>"], seg_test: ["M_39_jpg.rf.<hash>"]}
  },
  segmentation: {
    schema_version: 1,
    generated_at: "2026-11-28T11:00:00+07:00",
    dataset: {name: "SegmentationTumor v4 (Roboflow)", split: "test", n_images: 106},
    input: "crop theo hộp YOLO như app; mask nhãn cắt theo cùng hộp",
    n_detected: 100,
    dice_mean: 0.9, iou_mean: 0.83,
    n_leaked: 91, dice_mean_clean: 0.85, iou_mean_clean: 0.76,
    seg_eigen_cam: {n: 100, pointing_game: 0.97, energy_in_region: 0.72}
  },
  prognosis_ablation: {
    schema_version: 1,
    generated_at: "2026-11-28T10:20:00+07:00",
    protocol: "Out-of-fold 5 fold (make_folds), 1000 gen, 23 epoch, seed [0,1,2,3,4], train+val 764 ca, không đọc tập test",
    n_patients: 764,
    seeds: [0, 1, 2, 3, 4],
    c_index_full_all: 0.66,
    rows: [
      {modality: "mri", label: "Bỏ MRI", n: 730, c_full: 0.66, c_drop: 0.65, delta: -0.01, delta_ci95: [-0.02, 0.0]},
      {modality: "wsi", label: "Bỏ WSI", n: 151, c_full: 0.7, c_drop: 0.68, delta: -0.02, delta_ci95: [-0.05, 0.01]},
      {modality: "rna", label: "Bỏ RNA", n: 178, c_full: 0.69, c_drop: 0.67, delta: -0.02, delta_ci95: [-0.05, 0.01]},
      {modality: "clinical", label: "Bỏ lâm sàng", n: 764, c_full: 0.66, c_drop: 0.58, delta: -0.08, delta_ci95: [-0.11, -0.05]}
    ]
  },
  reconciliation: {
    schema_version: 1,
    rows: [
      {metric: "DenseNet169 accuracy", value: "97,46%", population: "118 ROI cắt theo hộp nhãn (+15%), test Brain-Tumor-Detection v2", source: "02_SourceCode/DenseNet169/densenet169.ipynb, ô 9", status: "Giữ, ghi là trần trên của bộ phân loại", status_kind: "keep"},
      {metric: "DenseNet169 accuracy", value: "97,55%", population: "326 ROI (không rõ tập)", source: "Báo cáo mục 8.1.1; README dòng 397; slide 1, 7", status: "Rút: không truy được notebook nguồn", status_kind: "retract"},
      {metric: "Accuracy end-to-end", value: "93,86%", population: "không rõ", source: "Báo cáo mục 8.1.1; README dòng 357", status: "Rút: 0,9386 duy nhất tìm thấy là Dice train của DynUNet ở epoch 17", status_kind: "retract"},
      {metric: "DynUNet Dice test", value: "93,91%", population: "test SegmentationTumor v4", source: "02_SourceCode/UnetSegementation/runs/unetsegmentation.ipynb, ô 11", status: "Cảnh báo: phần lớn ảnh gốc của test trùng train (duplicates.json)", status_kind: "warn"},
      {metric: "DynUNet Dice", value: "92,77%", population: "326 ROI (không rõ tập)", source: "Báo cáo mục 8.1.1; README dòng 356, 383", status: "Rút: không truy được notebook nguồn", status_kind: "retract"},
      {metric: "Accuracy end-to-end (đo lại)", value: "xem mri_e2e_summary.json", population: "142 ảnh test Brain-Tumor-Detection v2", source: "backend/evaluation/results/mri_e2e_summary.json", status: "Số chính thức mới", status_kind: "new"}
    ]
  },
  expert_xai: {
    total: 3,
    by_method: [
      {
        heatmap_method: "finer_cam",
        n: 2,
        mean_rating: 4.5,
        share_ge4: 1.0
      }
    ]
  },
  limitations: EVALUATION_LIMITATIONS,
};
