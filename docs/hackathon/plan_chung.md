# Plan chung: Đánh giá lâm sàng đầu-cuối và thống nhất báo cáo

> Dành cho agent: mỗi người chỉ làm file plan của mình (`plan_dang.md` hoặc `plan_an.md`). File này là hợp đồng; tên trường, tên file, tên component ở đây là bắt buộc. Nếu cần đổi hợp đồng thì dừng và báo Đạt.

**Mục tiêu:** đo sai số dây chuyền MRI trên cùng một tập ảnh, đo ảnh hưởng của việc bỏ từng mô thức tiên lượng trên đúng các bệnh nhân có mô thức đó, đối soát số liệu và hiển thị tất cả trên trang `/evaluation`, kèm câu giới hạn.

**Kiến trúc:** các script đo (chạy ngoài luồng phục vụ bệnh nhân) ghi file JSON vào `backend/evaluation/results/`. Router mới `backend/routers/evaluation.py` đọc các file đó cùng bảng `expert_validations` và trả `GET /evaluation/summary`. Trang Next.js `/evaluation` vẽ các bảng từ JSON này. Không thêm bảng DB.

**Spec:** `docs/hackathon/spec.md`. Đọc mục 6 (giao thức đo, đã khóa) và mục 8 (câu giới hạn) trước khi làm.

## 1. Ràng buộc chung

- Docstring và comment viết tiếng Việt; tên biến, hàm, lớp giữ tiếng Anh (AGENTS.md).
- Commit dạng `type: mô tả`. Mỗi người một nhánh: `dang/eval`, `an/eval-ui`. `git pull --rebase origin main` trước khi push. Không merge vào `main`, Đạt merge.
- Không sửa file của người khác (bảng mục 4). Không sửa file dùng chung (AGENTS.md) trừ Đạt.
- Không chạy `research/prognosis/evaluate.py` trên test. Không đổi `mri_safety_fields`, thẻ đỏ, thẻ vàng, percentile.
- Không commit `backend/eval_data/`, `.env`, `backend/ai_core/utils/gene_symbol_cache.json`, `__pycache__`.
- Số liệu chỉ lấy từ `backend/evaluation/results/*.json`. Không gõ tay số đo vào code frontend, trừ trong `mockSummary.ts`.
- Định dạng phần trăm trên giao diện: dấu phẩy thập phân, 2 chữ số, ví dụ `97,46%`.

## 2. Hợp đồng giao diện

### 2.1 Thư mục

| Đường dẫn | Nội dung | Git |
|---|---|---|
| `backend/eval_data/detection/{train,valid,test}/{images,labels}/` | giải nén `Brain-Tumor-Detection.v2i.yolov5pytorch.zip` | bỏ qua (Đạt thêm vào `.gitignore`) |
| `backend/eval_data/segmentation/{train,valid,test}/` | giải nén `SegmentationTumor.v4i.coco-segmentation.zip` (ảnh và `_annotations.coco.json`) | bỏ qua |
| `backend/evaluation/results/` | các file kết quả dưới đây | **commit** |

Trong container backend, `./backend` được mount vào `/app` (`docker-compose.local.yml` dòng 102), nên `eval_data/...` và `evaluation/results/...` là đường dẫn tương đối từ `/app`.

### 2.2 `backend/evaluation/results/mri_e2e_summary.json` (Đăng, D3)

Khi chạy `--split valid` thì ghi `mri_e2e_summary_valid.json` cùng schema. Kèm theo là file từng ảnh `mri_e2e_rows.csv` (hoặc `mri_e2e_rows_valid.csv`).

```json
{
  "schema_version": 1,
  "generated_at": "2026-11-28T09:40:00+07:00",
  "dataset": {"name": "Brain-Tumor-Detection v2 (Roboflow, CC BY 4.0)", "split": "test",
              "n_images": 142, "n_tumor": 116, "n_normal": 26},
  "settings": {"yolo_conf": 0.25, "roi_iou_ok": 0.5, "train_crop_margin": 0.15, "device": "cpu"},
  "stages": [
    {"stage": "detection_miss", "label": "Bỏ sót u: ảnh có u nhưng YOLO không ra hộp",
     "n_in": 116, "n_error": 5, "rate": 0.0431, "ci95": [0.0185, 0.0971]},
    {"stage": "detection_false_positive", "label": "Báo u trên ảnh không u", "n_in": 26, "n_error": 1, "rate": 0.0385, "ci95": [0.0068, 0.1894]},
    {"stage": "roi_mislocated", "label": "ROI lệch: IoU < 0,5 với hộp nhãn", "n_in": 111, "n_error": 4, "rate": 0.036, "ci95": [0.0141, 0.0890]},
    {"stage": "classification_error", "label": "Phân loại sai trên ROI đúng", "n_in": 107, "n_error": 6, "rate": 0.0561, "ci95": [0.0259, 0.1170]}
  ],
  "end_to_end": {"n_tumor": 116, "n_correct": 101, "accuracy": 0.8707, "ci95": [0.7973, 0.9202],
                 "n_correct_any_roi": 104, "n_normal": 26, "n_normal_to_review": 25},
  "classification_by_crop": [
    {"crop": "gt_box_margin15", "label": "Hộp nhãn + nới 15% (cách notebook)", "n": 118, "n_correct": 115, "accuracy": 0.9746, "ci95": [0.9279, 0.9913]},
    {"crop": "yolo_box_raw", "label": "Hộp YOLO, không nới (app hiện tại)", "n": 111, "n_correct": 104, "accuracy": 0.9369, "ci95": [0.8756, 0.9691]},
    {"crop": "yolo_box_margin15", "label": "Hộp YOLO + nới 15%", "n": 111, "n_correct": 107, "accuracy": 0.964, "ci95": [0.9110, 0.9859]}
  ],
  "per_class": [
    {"label": "glioma", "n": 40, "n_detected": 38, "n_roi_ok": 36, "n_e2e_correct": 34},
    {"label": "meningioma", "n": 34, "n_detected": 33, "n_roi_ok": 33, "n_e2e_correct": 30},
    {"label": "pituitary", "n": 42, "n_detected": 40, "n_roi_ok": 38, "n_e2e_correct": 37}
  ],
  "xai_vs_annotation": [
    {"method": "odam", "label": "ODAM (phát hiện)", "reference": "hộp nhãn trên ảnh gốc", "n": 111, "pointing_game": 0.95, "energy_in_region": 0.61},
    {"method": "finer_cam", "label": "Finer-CAM (phân loại)", "reference": "hộp nhãn cắt theo ROI", "n": 107, "pointing_game": 0.9, "energy_in_region": 0.7}
  ],
  "clean_subset": {"n_excluded": 22, "reason": "ảnh gần trùng ảnh train của YOLO/DenseNet hoặc DynUNet (duplicates.json)",
                   "n_tumor": 96, "n_correct": 84, "accuracy": 0.875, "ci95": [0.79, 0.93]}
}
```

Số trong ví dụ là **giả**, chỉ để đúng kiểu. Với tập chính BRISC424 (spec G8) thì `dataset.n_images = 424`, `n_tumor = 326`, `n_normal = 98`, và số chính thức là `clean_subset` (tập con không bị cờ gần trùng train). Quy tắc tính (Đăng cài, An không cần biết):
- Ảnh có u: có ít nhất một hộp nhãn; nhãn ảnh lấy theo hộp diện tích lớn nhất. Ảnh không u: file nhãn rỗng hoặc không có.
- `detected`: YOLO trả hộp. `roi_ok`: IoU giữa hộp YOLO và một hộp nhãn bất kỳ ≥ 0,5.
- `stages[].n_in`: lần lượt là số ảnh có u; số ảnh không u; số ảnh có u được phát hiện; số ảnh có `roi_ok`.
- `end_to_end.n_correct` = detected **và** roi_ok **và** phân loại `yolo_box_raw` đúng. `n_correct_any_roi` bỏ điều kiện roi_ok.
- `n_normal_to_review`: số ảnh không u mà YOLO không ra hộp, tức app hiện thẻ vàng chờ bác sĩ. Không gọi là "âm tính đúng".
- `classification_by_crop`: dòng `gt_box_margin15` tính trên **từng hộp nhãn** (118). Hai dòng `yolo_*` tính trên các ảnh có u được phát hiện.
- `ci95`: Wilson 95%. `rate` và `accuracy` làm tròn 4 chữ số.
- `clean_subset` = `null` nếu chạy không có `--exclude`.

### 2.3 `backend/evaluation/results/duplicates.json` (Đăng, D2)

```json
{
  "schema_version": 1,
  "generated_at": "2026-11-28T08:50:00+07:00",
  "method": "dHash 64 bit, Hamming ≤ 6",
  "pairs": [
    {"query": "det_test", "against": "det_train", "n_query": 142, "n_with_near_dup": 0},
    {"query": "det_test", "against": "seg_train", "n_query": 142, "n_with_near_dup": 22},
    {"query": "seg_test", "against": "seg_train", "n_query": 106, "n_with_near_dup": 91},
    {"query": "seg_test", "against": "det_train", "n_query": 106, "n_with_near_dup": 60}
  ],
  "flagged": {"det_test": ["glioma-77-_jpg.rf.<hash>"], "seg_test": ["M_39_jpg.rf.<hash>"]}
}
```

`flagged.det_test`: tên file (stem, không đuôi) của ảnh test phát hiện có ảnh gần trùng ở `det_train` **hoặc** `seg_train`. `flagged.seg_test`: ảnh test phân đoạn gần trùng ở `seg_train`. Thứ tự `pairs` cố định như trên.

### 2.4 `backend/evaluation/results/segmentation_eval.json` (Đăng, D5)

```json
{
  "schema_version": 1,
  "generated_at": "2026-11-28T11:00:00+07:00",
  "dataset": {"name": "SegmentationTumor v4 (Roboflow)", "split": "test", "n_images": 106},
  "input": "crop theo hộp YOLO như app; mask nhãn cắt theo cùng hộp",
  "n_detected": 100,
  "dice_mean": 0.9, "iou_mean": 0.83,
  "n_leaked": 91, "dice_mean_clean": 0.85, "iou_mean_clean": 0.76,
  "seg_eigen_cam": {"n": 100, "pointing_game": 0.97, "energy_in_region": 0.72}
}
```

Các trường `*_clean` là `null` nếu sau khi loại không còn ảnh nào.

### 2.5 `backend/evaluation/results/prognosis_ablation.json` (Đạt, Đ4)

```json
{
  "schema_version": 1,
  "generated_at": "2026-11-28T10:20:00+07:00",
  "protocol": "Out-of-fold 5 fold (make_folds), 1000 gen, 23 epoch, seed [0,1,2,3,4], train+val 764 ca, không đọc tập test",
  "n_patients": 764,
  "seeds": [0, 1, 2, 3, 4],
  "c_index_full_all": 0.66,
  "rows": [
    {"modality": "mri", "label": "Bỏ MRI", "n": 730, "c_full": 0.66, "c_drop": 0.65, "delta": -0.01, "delta_ci95": [-0.02, 0.0]},
    {"modality": "wsi", "label": "Bỏ WSI", "n": 151, "c_full": 0.7, "c_drop": 0.68, "delta": -0.02, "delta_ci95": [-0.05, 0.01]},
    {"modality": "rna", "label": "Bỏ RNA", "n": 178, "c_full": 0.69, "c_drop": 0.67, "delta": -0.02, "delta_ci95": [-0.05, 0.01]},
    {"modality": "clinical", "label": "Bỏ lâm sàng", "n": 764, "c_full": 0.66, "c_drop": 0.58, "delta": -0.08, "delta_ci95": [-0.11, -0.05]}
  ]
}
```

`delta = c_drop - c_full` (âm nghĩa là mô thức đó có đóng góp). `n` là số ca **có** mô thức đó; `c_full` và `c_drop` tính trên đúng `n` ca này.

### 2.6 `backend/evaluation/results/metric_reconciliation.json` (Đăng, D4, chép đúng nội dung)

```json
{
  "schema_version": 1,
  "rows": [
    {"metric": "DenseNet169 accuracy", "value": "97,46%", "population": "118 ROI cắt theo hộp nhãn (+15%), chỉ tập test Brain-Tumor-Detection v2 (độc lập hơn 97,55%)", "source": "02_SourceCode/DenseNet169/densenet169.ipynb, ô 9", "status": "Giữ, ghi là trần trên của bộ phân loại", "status_kind": "keep"},
    {"metric": "DenseNet169 accuracy", "value": "97,55%", "population": "326 ảnh có u của Roboflow valid+test (424 ảnh), ROI theo hộp nhãn", "source": "Báo cáo mục 8.1.1; README dòng 397; slide 1, 7; legacy_report/classification_3class_predictions.csv", "status": "Giữ có điều kiện: truy được nguồn (notebooks/brisc424_mri/references/legacy_report): 318/326 ảnh có u trên Roboflow valid+test (424 ảnh), cắt theo hộp nhãn; không độc lập vì valid đã dùng để chọn checkpoint", "status_kind": "warn"},
    {"metric": "Accuracy end-to-end", "value": "93,86%", "population": "không rõ", "source": "Báo cáo mục 8.1.1; README dòng 357", "status": "Rút: 0,9386 duy nhất tìm thấy là Dice train của DynUNet ở epoch 17", "status_kind": "retract"},
    {"metric": "DynUNet Dice test", "value": "93,91%", "population": "test SegmentationTumor v4", "source": "02_SourceCode/UnetSegementation/runs/unetsegmentation.ipynb, ô 11", "status": "Cảnh báo: phần lớn ảnh gốc của test trùng train (duplicates.json)", "status_kind": "warn"},
    {"metric": "DynUNet Dice", "value": "92,77%", "population": "326 ảnh có u của Roboflow valid+test (424 ảnh), DynUNet so với mask nhãn ở không gian 256", "source": "Báo cáo mục 8.1.1; README dòng 356, 383; legacy_report/segmentation_summary.csv", "status": "Giữ có điều kiện: truy được nguồn; không độc lập (gồm valid) và ROI cắt theo mask nhãn, không phải theo hộp YOLO", "status_kind": "warn"},
    {"metric": "Accuracy end-to-end (đo lại)", "value": "67,29% (tập chính, 72/107 ảnh có u); 63,80% (cả 424 ảnh, 208/326)", "population": "BRISC424 (424 ảnh, 326 có u); tập chính loại 272 ảnh gần trùng ảnh train", "source": "backend/evaluation/results/mri_e2e_summary.json", "status": "Số chính thức mới", "status_kind": "new"}
  ]
}
```

`status_kind` ∈ `keep | retract | warn | new`.

### 2.7 Endpoint `GET /evaluation/summary` (Đăng, D4; Đạt đăng ký trong `main.py`)

- Router: `backend/routers/evaluation.py`, `router = APIRouter(prefix="/evaluation", tags=["Evaluation"])`.
- Cần đăng nhập: `Depends(get_current_user)` từ `utils`. Không đăng nhập: 401 (cơ chế sẵn có của `get_current_user`).
- Response 200:

```json
{
  "mri_e2e": {"...": "nội dung mri_e2e_summary.json hoặc null"},
  "segmentation": null,
  "duplicates": null,
  "prognosis_ablation": null,
  "reconciliation": {"schema_version": 1, "rows": []},
  "expert_xai": {
    "total": 3,
    "by_method": [{"heatmap_method": "finer_cam", "n": 2, "mean_rating": 4.5, "share_ge4": 1.0}]
  },
  "limitations": "NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. ..."
}
```

- Mỗi khóa file là `null` nếu file thiếu hoặc JSON hỏng (ghi log, không trả 500).
- `expert_xai` gom bảng `expert_validations` theo `heatmap_method`, chỉ trên ảnh của bệnh nhân do người đang đăng nhập sở hữu (join `Image` → `Patient.owner_user_id`, như `backend/routers/analysis.py:1855`). `share_ge4` = tỷ lệ rating ≥ 4. Sắp xếp theo `heatmap_method`. Làm tròn 4 chữ số.
- `limitations`: nguyên văn câu ở `spec.md` mục 8.

### 2.8 Đánh giá XAI của bác sĩ (endpoint có sẵn)

- `POST /records/analysis/image/{image_id}/validate` (`backend/routers/analysis.py:1718`), body `{"rating": 1-5, "heatmap_method": "...", "comments": null}`.
- Sau Đ2: `rating` ngoài 1–5 trả 422; `heatmap_method` ∈ `odam | seg_eigen_cam | finer_cam | gradcam | gradcam++ | layercam` (3 giá trị cuối giữ để không làm hỏng dữ liệu cũ).
- Frontend mới chỉ gửi `odam`, `seg_eigen_cam`, `finer_cam`.

### 2.9 Frontend (An)

| Tên | File | Export |
|---|---|---|
| Kiểu dữ liệu | `frontend/src/components/evaluation/types.ts` | `EvaluationSummary`, `MriE2eSummary`, `StageRow`, `CropRow`, `ClassRow`, `XaiRow`, `CleanSubset`, `DuplicatesReport`, `DuplicatePair`, `SegmentationEval`, `PrognosisAblation`, `AblationRow`, `ReconciliationRow`, `ExpertXaiStats`, `ExpertXaiMethod` |
| Dữ liệu giả | `frontend/src/components/evaluation/mockSummary.ts` | `MOCK_EVALUATION_SUMMARY: EvaluationSummary` |
| Định dạng | `frontend/src/components/evaluation/format.ts` | `formatPct(x: number \| null \| undefined): string`, `formatCi(ci: [number, number] \| null \| undefined): string`, `formatDelta(x: number): string` |
| Gọi API | `frontend/src/lib/evaluationApi.ts` | `evaluationApi.getSummary(): Promise<EvaluationSummary>` |
| Trang | `frontend/src/app/(dashboard)/evaluation/page.tsx` | `default function EvaluationPage()` |
| Component | `frontend/src/components/evaluation/LimitationsBanner.tsx` | `LimitationsBanner({ text })` |
| | `.../StageErrorTable.tsx` | `StageErrorTable({ data }: { data: MriE2eSummary \| null })` |
| | `.../CropComparisonTable.tsx` | `CropComparisonTable({ data })` |
| | `.../XaiAgreementTable.tsx` | `XaiAgreementTable({ mri, segmentation })` |
| | `.../DuplicatesPanel.tsx` | `DuplicatesPanel({ duplicates, segmentation })` |
| | `.../PrognosisAblationTable.tsx` | `PrognosisAblationTable({ data })` |
| | `.../ReconciliationTable.tsx` | `ReconciliationTable({ data, e2e })` |
| | `.../ExpertXaiPanel.tsx` | `ExpertXaiPanel({ data })` |
| Mục Sidebar | `frontend/src/components/layout/Sidebar.tsx` | `{ name: "Đánh giá lâm sàng", href: "/evaluation", icon: ClipboardCheck }` |

Trang dùng `MOCK_EVALUATION_SUMMARY` khi URL có `?mock=1`, ngược lại gọi API. Một khối có dữ liệu `null` thì hiện "Chưa có số liệu", không làm vỡ trang.

## 3. Việc của Đạt (file dùng chung và phần chỉ máy Đạt làm được), đặt trước

| Mã | Giờ | Việc | File | Phút |
|---|---|---|---|---|
| Đ0 | 07:55 | Nói "chốt", commit `docs/hackathon/`, push, nhắn Đăng và An pull rồi dán `03_prompt_thuc_thi.md` cùng tên file plan của mình | `docs/hackathon/*` | 5 |
| Đ1 | 08:00 | Thêm dòng `backend/eval_data/` vào `.gitignore`, commit `chore: ignore local evaluation datasets`, push. Chép 2 zip ở `BrainTumor_Research_2025/01_Datasets_Zipped/` cho Đăng (USB/Drive), kèm lệnh giải nén ở mục 6 | `.gitignore` | 10 |
| Đ2 | 08:10 | `backend/schemas.py:235` `ExpertValidationCreate`: `rating: int = Field(ge=1, le=5)`, `heatmap_method: Literal["odam", "seg_eigen_cam", "finer_cam", "gradcam", "gradcam++", "layercam"]` (thêm `Literal` vào `from typing import`). Chạy `tests/test_mri_safety_api.py` xem có hỏng không. Commit `fix: validate expert XAI rating range and method` | `backend/schemas.py` | 10 |
| Đ3 | 08:20 | Giải nén dữ liệu trên máy Đạt (mục 6), chạy thử `backend/scripts/check_local_setup.py --load-models` | không sửa file | 10 |
| Đ4 | 08:30 | (Agent phiên điều phối của Đạt viết code, chạy trên máy Đạt) Ablation tiên lượng OOF: viết `research/prognosis/ablation_oof.py` và `research/tests/test_ablation_oof.py` (task Đ4 ở mục 3.1), chạy trên máy Đạt, ghi `backend/evaluation/results/prognosis_ablation.json` | 3 file mới | 40 + chạy 20–40 |
| Đ5 | khi D4 merge (~10:15) | `backend/main.py`: sửa dòng 13 thành `from routers import upload, records, multimodal, inference, analysis, auth, admin, evaluation`, thêm `app.include_router(evaluation.router)` sau dòng 160. Commit `feat: register evaluation router` | `backend/main.py` | 5 |
| Đ6 | 11:00 | README: sửa dòng 356, 357, 383, 397 và các bảng liên quan theo `metric_reconciliation.json` và số đo mới, mỗi số ghi nguồn file (C11). Commit `docs: reconcile reported metrics with measured results` | `README.md` | 30 |
| Đ7 | 11:30 | Viết `docs/hackathon/bao_cao_cai_tien.md`, xuất Word: `pandoc docs/hackathon/bao_cao_cai_tien.md -o docs/hackathon/bao_cao_cai_tien.docx` | 2 file mới | 30 |
| Đ8 | 12:00 | Cùng An kiểm bằng mắt (A5), viết `docs/hackathon/minh_chung.md` (đã đổi gì, vì sao, bằng chứng gì, link ảnh và JSON) | 1 file mới | 50 |
| Đ9 | 13:00 | Khởi động lại demo (`neuro-demo-up`), kiểm Vercel đã build từ `main` mới, nộp 4 link HTTPS | không sửa file | 20 |

### 3.1 Task Đ4: ablation tiên lượng out-of-fold (agent phiên điều phối của Đạt, chạy trên máy Đạt)

**Files:** tạo `research/prognosis/ablation_oof.py`, `research/tests/test_ablation_oof.py`. Chỉ đọc: `research/prognosis/cv.py` (`make_folds` dòng 59, `select_top_variance_genes` dòng 41, `with_rna` dòng 101, `TRAIN_SPLITS`), `research/prognosis/train.py` (`Patient` dòng 57, `TrainConfig` dòng 44, `load_patients` dòng 82, `select_split` dòng 71, `train_fixed_epochs` dòng 189), `research/prognosis/evaluate.py` (`_c_index` dòng 74), `research/prognosis/survival_metrics.py` (`bootstrap_ci` dòng 53), `research/tests/test_train_smoke.py` (`_fake_patients`, `NUM_GENES = 40`).

**Interfaces sinh ra:**
- `DROPS: dict[str, Callable[[Patient], Patient]]` gồm `mri` (`replace(p, mri=None)`), `wsi`, `rna`, `clinical` (`replace(p, clinical=[0.0] * len(p.clinical), has_clinical=0.0)`).
- `HAS: dict[str, Callable[[Patient], bool]]`: `mri`: `p.mri is not None`, `wsi`, `rna` tương tự, `clinical`: `p.has_clinical == 1.0`.
- `oof_predictions(patients: list[Patient], folds: list[np.ndarray], prepare_fold: Callable[[np.ndarray], tuple[list[Patient], int]], seeds: tuple[int, ...], epochs: int, cfg: TrainConfig) -> dict[str, np.ndarray]`: khóa `full`, `mri`, `wsi`, `rna`, `clinical`, mỗi khóa một mảng risk dài `len(patients)`. Mỗi fold train mỗi seed **một lần** bằng `train_fixed_epochs(train_p, num_genes, seed, cfg, epochs, eval_patients=held_variants)`, với `held_variants` là phần giữ lại nối 5 bản (đủ, rồi 4 bản bỏ mô thức). Lấy hàng epoch cuối, trung bình theo seed.
- `ablation_rows(patients, preds, n_boot=1000) -> list[dict]`: đúng schema `rows` ở mục 2.5, ΔCI bằng `bootstrap_ci` trên chỉ số của tập con, ghép cặp.

**Các bước:**
- [ ] Test `test_oof_predictions_shapes`: 30 bệnh nhân giả `_fake_patients(30, 0)`, 3 fold, 1 seed, 2 epoch, `prepare_fold=lambda fit: (patients, NUM_GENES)`. Kỳ vọng 5 khóa, mỗi mảng dài 30, không có NaN.
- [ ] Test `test_ablation_rows_uses_only_patients_with_modality`: đặt `wsi=None` cho 20/30 ca. Kỳ vọng dòng `wsi` có `n == 10`, `delta == c_drop - c_full` (sai số 1e-9).
- [ ] Chạy test (phải FAIL), cài, chạy lại (PASS): `.venv/bin/python -m pytest -q research/tests/test_ablation_oof.py`.
- [ ] `main()`: `--data`, `--manifest`, `--out` (mặc định `backend/evaluation/results/prognosis_ablation.json`), `--seeds` (mặc định `0,1,2,3,4`). Đọc `select_split(manifest, TRAIN_SPLITS)`, **chặn cứng** nếu có dòng `split == "test"` (`raise SystemExit`). `prepare_fold` chọn 1000 gen bằng `select_top_variance_genes` trên RNA của phần fit, rồi `with_rna`. `epochs = 23`.
- [ ] Commit trước khi chạy: `feat: add out-of-fold same-patient modality ablation`.
- [ ] Chạy: `.venv/bin/python research/prognosis/ablation_oof.py --data ../BrainTumor_Research_2025/01_Datasets_Zipped --manifest research/prognosis/split_manifest.csv`. Ghi giờ bắt đầu; quá 40 phút thì dừng, chạy lại với `--seeds 0` (spec mục 6).
- [ ] Commit kết quả: `docs: add same-patient prognosis ablation results`.

## 4. Bảng sở hữu file

| File | Chủ | Ghi chú |
|---|---|---|
| `backend/evaluation/__init__.py`, `metrics.py`, `datasets.py`, `e2e.py` | Đăng | mới |
| `backend/scripts/eval_duplicates.py`, `eval_mri_e2e.py`, `eval_segmentation.py` | Đăng | mới |
| `backend/routers/evaluation.py` | Đăng | mới |
| `backend/tests/test_eval_metrics.py`, `test_eval_datasets.py`, `test_eval_e2e.py`, `test_evaluation_api.py` | Đăng | mới |
| `backend/evaluation/results/mri_e2e_*`, `duplicates.json`, `segmentation_eval.json`, `metric_reconciliation.json` | Đăng | kết quả, commit |
| `backend/ai_core/pipeline.py` | Đăng | **chỉ** trong D6 (tùy chọn), chỉ hàm `crop_image` |
| `frontend/src/app/(dashboard)/evaluation/page.tsx` | An | mới |
| `frontend/src/components/evaluation/*` | An | mới |
| `frontend/src/lib/evaluationApi.ts` | An | mới |
| `frontend/src/components/layout/Sidebar.tsx` | An | thêm 1 mục |
| `frontend/src/components/ai/MriResultCard.tsx` | An | chỉ khối chấm sao (A3) |
| `docs/hackathon/anh/*` | An | ảnh chụp |
| `research/prognosis/ablation_oof.py`, `research/tests/test_ablation_oof.py`, `backend/evaluation/results/prognosis_ablation.json` | Đạt | mới |
| `.gitignore`, `backend/schemas.py`, `backend/main.py`, `README.md` | Đạt | dùng chung |
| `docs/hackathon/*.md`, `*.docx` | Đạt | |
| `backend/routers/analysis.py`, `records.py`, `upload/page.tsx` | không ai | không sửa trong hackathon |

## 5. Thứ tự phụ thuộc và mốc giờ

```
Đ1 (.gitignore, dữ liệu) ──> D2 (kiểm trùng) ──> D3 (e2e, chạy --exclude) ──> D5 (phân đoạn)
D1 (metrics, datasets) ─────┘                          │
Đ2 (schemas) ──> D4 (router + test 422) ──> Đ5 (main.py) ──> A4 (nối API thật)
A1 (khung trang, mock) ──> A2 (các bảng) ──> A3 (chấm sao MriResultCard)
Đ4 (ablation, máy Đạt) ──────────────────────────────> prognosis_ablation.json
Tất cả ──> 12:00 đóng băng ──> A5 + Đ8 kiểm bằng mắt, chụp ảnh ──> Đ7, Đ9 nộp
```

D1 và A1 không chờ ai. D2 cần dữ liệu từ Đ1 (khoảng 08:15); trong lúc chờ, Đăng làm D1.

| Giờ | Mốc |
|---|---|
| 07:55 | Push plan. Đăng làm D1, An làm A1 |
| 08:15 | Đăng có dữ liệu. Đ2 đã push |
| 09:00 | Đồng bộ 2 phút: xong gì, kẹt gì, hạn mức còn bao nhiêu |
| 09:45 | **Tích hợp 1:** merge D1, D2, D3 (đã có `mri_e2e_summary.json` thật), A1, A2 |
| 10:30 | **Tích hợp 2** (hạn mức reset): merge D4, Đ5, A3; An làm A4; có `prognosis_ablation.json` |
| 11:30 | **Tích hợp 3:** merge D5, (D6 nếu có), A4; Đạt sửa README |
| 12:00 | **Đóng băng code.** Chỉ sửa lỗi |
| 12:00–12:50 | A5 + Đ8: chạy lại từ trạng thái sạch, mở giao diện và PDF thật, chụp ảnh, kiểm múi giờ và bố cục |
| 12:50–13:20 | Đ7 xuất báo cáo, Đ9 khởi động demo, nộp 4 link |
| 13:30 | Hết giờ |

## 6. Lệnh dùng chung

```bash
# Giải nén dữ liệu (chạy ở thư mục gốc repo; ZIPDIR là nơi chứa 2 zip)
mkdir -p backend/eval_data/detection backend/eval_data/segmentation
unzip -q "$ZIPDIR/Brain-Tumor-Detection.v2i.yolov5pytorch.zip" -d backend/eval_data/detection
unzip -q "$ZIPDIR/SegmentationTumor.v4i.coco-segmentation.zip" -d backend/eval_data/segmentation
ls backend/eval_data/detection/test/images | wc -l     # 142
ls backend/eval_data/segmentation/test | wc -l         # 107 (106 ảnh + _annotations.coco.json)

# Test backend trong container (bắt buộc DATABASE_URL sang SQLite)
docker compose -f docker-compose.local.yml exec -T backend sh -c 'pip install -q pytest && DATABASE_URL=sqlite+pysqlite:///:memory: python -m pytest -q -p no:cacheprovider tests/<file>.py'

# Kiểm kiểu frontend
docker compose -f docker-compose.local.yml exec -T frontend npx tsc --noEmit

# Kiểm lại các phát hiện trong spec mục 2
python3 -c "import hashlib;print(hashlib.md5(open('backend/ai_core/weights/densenet169_weights.pth','rb').read()).hexdigest())"   # 0b9ea4c1...
grep -n "97.55\|93.86" README.md
```
