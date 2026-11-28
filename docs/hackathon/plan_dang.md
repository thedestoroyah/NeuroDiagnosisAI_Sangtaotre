# Plan của Đăng: script đo và router đánh giá (backend)

> Dành cho agent: làm lần lượt từng task, đánh dấu `- [x]` khi xong. Đọc `AGENTS.md`, `docs/hackathon/spec.md` mục 6 và `docs/hackathon/plan_chung.md` mục 2 trước. Schema JSON ở `plan_chung.md` mục 2 là bắt buộc. Chỉ sửa file trong mục "Files" của task. Nhánh: `dang/eval`.

> **Cập nhật 28/11 (Đạt): thay đổi so với bản đầu.** (1) Tập đo MRI chính là BRISC424 (spec G8), D1–D3 và D5 làm bằng notebook `notebooks/brisc424_mri/`, không bắt buộc đúng tên file trong plan, miễn JSON ra đúng khóa ở `plan_chung.md` mục 2. (2) **D4 (router và `metric_reconciliation.json`) đã do Đạt làm xong trên `main`, đừng viết lại.** (3) Nhánh chỉ chứa `notebooks/brisc424_mri/`, không đưa `Hackathon_chuan_bi/` hay file ngoài phạm vi vào repo.

> **Từ 10:00 (vòng 2): phần việc còn lại của Đăng nằm ở `plan_vong2.md` mục 3 và thay các task D3, D5, D6 còn dở ở dưới.** Đăng chỉ giao dữ liệu, kiểm cờ trùng bằng mắt và trực sửa lỗi notebook.

**Mục tiêu:** đo sai số dây chuyền MRI trên cùng 142 ảnh test, kiểm trùng dữ liệu, đo phân đoạn, và đưa kết quả ra `GET /evaluation/summary`.

**Tech:** Python 3.10, numpy, opencv (`cv2`), PIL, FastAPI, pytest; mô hình nạp qua `TumorAnalysisPipeline` (`backend/ai_core/pipeline.py:104`).

## Ràng buộc chung

- Docstring và comment tiếng Việt, tên giữ tiếng Anh. Hàm công khai có docstring nói đầu vào, đầu ra.
- Script trong `backend/scripts/` tự thêm đường dẫn: `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`.
- Lệnh test (chạy ở gốc repo): `docker compose -f docker-compose.local.yml exec -T backend sh -c 'pip install -q pytest && DATABASE_URL=sqlite+pysqlite:///:memory: python -m pytest -q -p no:cacheprovider tests/<file>.py'`. Nếu có `.venv` thì dùng `cd backend && ../.venv/bin/python -m pytest -q tests/<file>.py`.
- Không sửa `backend/routers/analysis.py`, `records.py`, `main.py`, `schemas.py`, `models.py`, `database.py`. Cần gì ở đó thì báo Đạt.
- Không ghi vào DB, không gọi API phục vụ bệnh nhân. Script đo gọi thẳng mô hình.
- Dữ liệu ở `backend/eval_data/` (Đạt chép cho, khoảng 08:15; lệnh giải nén ở `plan_chung.md` mục 6). Không commit thư mục này.
- Ngưỡng cố định (spec mục 6): YOLO conf 0,25 (giữ mặc định của `YOLODetector`); ROI đúng khi IoU ≥ 0,5; nới hộp 15%; dHash 64 bit, Hamming ≤ 6.

## Review Focus (các trường hợp dễ hỏng, mỗi dòng đã có test ở task chủ)

1. File nhãn YOLO rỗng hoặc không tồn tại (26 ảnh không u) phải là ảnh "normal", không lỗi (D1 `test_read_yolo_labels_empty_file_is_normal`).
2. Heatmap khác kích thước vùng tham chiếu phải được resize, không lỗi broadcast (D1 `test_pointing_hit_resizes_heatmap`).
3. XAI ném lỗi trên một ảnh thì ảnh đó có giá trị `None`, cả lần chạy không dừng; tổng hợp bỏ qua `None` (D3 `test_summarize_rows_skips_missing_xai`).
4. File kết quả thiếu hoặc JSON hỏng thì endpoint trả `null` cho khóa đó, không 500 (D4 `test_summary_handles_missing_and_corrupt_files`).
5. Tên lớp app (`Glioma`, `Pituitary tumor`) phải so được với nhãn bộ dữ liệu (`glioma`, `pituitary`) (D1 `test_normalize_class`).

---

## VÒNG 1

### Task D1: hàm đo và đọc dữ liệu (35 phút, làm ngay, không cần dữ liệu thật)

**Files:**
- Tạo: `backend/evaluation/__init__.py` (rỗng, có docstring module), `backend/evaluation/metrics.py`, `backend/evaluation/datasets.py`
- Test: `backend/tests/test_eval_metrics.py`, `backend/tests/test_eval_datasets.py`
- Chỉ đọc: `backend/tests/test_mri_safety_api.py` (mẫu test)

**Interfaces sinh ra (các task sau dùng đúng tên này):**
- `metrics.py`:
  - `box_iou(a: Sequence[float], b: Sequence[float]) -> float`: hộp `xyxy`, không giao nhau trả 0.0.
  - `expand_box(box: Sequence[float], img_w: int, img_h: int, margin: float = 0.15) -> list[int]`: giống notebook: nới mỗi phía `margin * (rộng hoặc cao)`, kẹp vào ảnh, `int(round(...))`.
  - `box_mask(boxes: Sequence[Sequence[float]], height: int, width: int) -> np.ndarray`: mask uint8 0/1, các hộp hợp lại.
  - `mask_dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]`: coi giá trị > 0 là 1; cả hai rỗng trả `(1.0, 1.0)`.
  - `pointing_hit(heatmap: np.ndarray, region: np.ndarray) -> bool`: resize heatmap về `region.shape` (`cv2.INTER_LINEAR`), đỉnh (argmax) nằm trong region.
  - `energy_in_region(heatmap: np.ndarray, region: np.ndarray) -> float`: sau resize, `sum(h * region) / sum(h)`; tổng bằng 0 trả 0.0. Heatmap âm thì cắt về 0 trước.
  - `wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]`: `n == 0` trả `(0.0, 0.0)`; làm tròn 4 chữ số.
  - `rate_row(stage: str, label: str, n_error: int, n_in: int) -> dict`: khóa `stage, label, n_in, n_error, rate, ci95` (`rate` làm tròn 4 chữ số, `n_in == 0` thì `rate = 0.0`).
  - `dhash(image_gray: np.ndarray, size: int = 8) -> int` và `hamming(a: int, b: int) -> int`.
- `datasets.py`:
  - `CLASS_NAMES = ("glioma", "meningioma", "pituitary")`
  - `@dataclass(frozen=True) class GtBox: label: str; box: tuple[float, float, float, float]` (pixel `xyxy`).
  - `normalize_class(label: str) -> str`: lấy từ đầu, viết thường: `"Pituitary tumor"` → `"pituitary"`.
  - `read_yolo_labels(label_path: Path, img_w: int, img_h: int) -> list[GtBox]`: dòng `cls xc yc w h` (chuẩn hóa 0–1) → pixel; file thiếu hoặc rỗng trả `[]`.
  - `iter_detection_split(root: Path, split: str) -> Iterator[tuple[Path, list[GtBox]]]`: ảnh trong `root/split/images` (đuôi `.jpg .jpeg .png`, sắp theo tên), nhãn ở `root/split/labels/<stem>.txt`; đọc kích thước bằng PIL.
  - `image_label(boxes: list[GtBox]) -> str`: `"normal"` nếu rỗng, ngược lại nhãn của hộp có diện tích lớn nhất.
  - `load_coco_masks(split_dir: Path) -> list[tuple[Path, np.ndarray]]`: đọc `split_dir/_annotations.coco.json`, mỗi ảnh một mask uint8 0/1 kích thước `(height, width)` của ảnh, hợp tất cả polygon (`cv2.fillPoly`; `segmentation` là list các list phẳng `[x1, y1, x2, y2, ...]`). Ảnh không có annotation trả mask toàn 0.
  - `source_stem(path: Path) -> str`: phần tên file trước `".rf."`, không có thì trả `path.stem`.

- [ ] **Bước 1: viết test hỏng** trong `test_eval_metrics.py`:

```python
def test_box_iou_basic():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(box_iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-6

def test_expand_box_matches_notebook_and_clips():
    assert expand_box([10, 10, 30, 50], 100, 100) == [7, 4, 33, 56]
    assert expand_box([0, 0, 100, 100], 100, 100) == [0, 0, 100, 100]

def test_mask_dice_iou():
    a = np.zeros((4, 4)); a[:2] = 1
    b = np.zeros((4, 4)); b[:1] = 1
    dice, iou = mask_dice_iou(a, b)
    assert abs(dice - 2 * 4 / (8 + 4)) < 1e-6 and abs(iou - 4 / 8) < 1e-6
    assert mask_dice_iou(np.zeros((3, 3)), np.zeros((3, 3))) == (1.0, 1.0)

def test_pointing_hit_resizes_heatmap():
    heat = np.zeros((7, 7)); heat[0, 0] = 1.0
    region = np.zeros((70, 70), dtype=np.uint8); region[:10, :10] = 1
    assert pointing_hit(heat, region) is True
    region2 = np.zeros((70, 70), dtype=np.uint8); region2[60:, 60:] = 1
    assert pointing_hit(heat, region2) is False

def test_energy_in_region():
    heat = np.ones((10, 10))
    region = np.zeros((10, 10), dtype=np.uint8); region[:5] = 1
    assert abs(energy_in_region(heat, region) - 0.5) < 1e-6
    assert energy_in_region(np.zeros((10, 10)), region) == 0.0

def test_wilson_ci_known_value():
    assert wilson_ci(115, 118) == (0.9279, 0.9913)
    assert wilson_ci(0, 0) == (0.0, 0.0)

def test_rate_row_keys():
    row = rate_row("detection_miss", "Bỏ sót u", 5, 116)
    assert set(row) == {"stage", "label", "n_in", "n_error", "rate", "ci95"}
    assert row["rate"] == round(5 / 116, 4)

def test_dhash_identical_and_different():
    img = (np.arange(64 * 64).reshape(64, 64) % 255).astype(np.uint8)
    assert hamming(dhash(img), dhash(img.copy())) == 0
    assert hamming(dhash(img), dhash(img[:, ::-1].copy())) > 6
```

Và trong `test_eval_datasets.py` (dùng `tmp_path`):

```python
def test_normalize_class():
    assert normalize_class("Pituitary tumor") == "pituitary"
    assert normalize_class("Glioma") == "glioma"

def test_read_yolo_labels_converts_to_pixels(tmp_path):
    p = tmp_path / "a.txt"; p.write_text("2 0.5 0.5 0.2 0.4\n")
    [box] = read_yolo_labels(p, 100, 200)
    assert box.label == "pituitary" and box.box == (40.0, 60.0, 60.0, 140.0)

def test_read_yolo_labels_empty_file_is_normal(tmp_path):
    p = tmp_path / "b.txt"; p.write_text("")
    assert read_yolo_labels(p, 10, 10) == []
    assert read_yolo_labels(tmp_path / "missing.txt", 10, 10) == []
    assert image_label([]) == "normal"

def test_image_label_uses_largest_box():
    boxes = [GtBox("glioma", (0, 0, 5, 5)), GtBox("meningioma", (0, 0, 20, 20))]
    assert image_label(boxes) == "meningioma"

def test_source_stem():
    assert source_stem(Path("glioma-77-_jpg.rf.001d5243.jpg")) == "glioma-77-_jpg"
    assert source_stem(Path("plain.png")) == "plain"

def test_load_coco_masks_fills_polygon(tmp_path):
    # tạo 1 ảnh 20x20 và json COCO với 1 polygon hình vuông 5..15
    ...  # ghi ảnh bằng cv2.imwrite, json gồm images[{id, file_name, width:20, height:20}], annotations[{image_id, segmentation:[[5,5,15,5,15,15,5,15]]}]
    [(path, mask)] = load_coco_masks(tmp_path)
    assert mask.shape == (20, 20) and mask[10, 10] == 1 and mask[0, 0] == 0
```

- [ ] **Bước 2:** chạy hai file test, phải FAIL (ImportError).
- [ ] **Bước 3:** cài `metrics.py` và `datasets.py` theo Interfaces.
- [ ] **Bước 4:** chạy lại hai file test, phải PASS.
- [ ] **Bước 5:** commit `feat: add evaluation metrics and dataset readers`, push nhánh `dang/eval`.

### Task D2: kiểm trùng ảnh giữa train và test (25 phút, cần dữ liệu)

**Files:**
- Tạo: `backend/scripts/eval_duplicates.py`
- Sửa: `backend/evaluation/metrics.py` (file của mình từ D1, thêm `near_duplicates`)
- Kết quả: `backend/evaluation/results/duplicates.json`
- Chỉ đọc: `backend/evaluation/metrics.py`, `datasets.py` (D1), `plan_chung.md` mục 2.3

**Interfaces:**
- Dùng: `dhash`, `hamming`, `source_stem` (D1).
- Sinh ra: `near_duplicates(query: dict[str, int], against: dict[str, int], max_distance: int = 6) -> set[str]` đặt trong `backend/evaluation/metrics.py` (khóa là stem ảnh, giá trị là hash; trả các khóa của `query` có ít nhất một hash trong `against` cách ≤ `max_distance`); script chỉ gọi lại. File JSON đúng mục 2.3.

- [ ] **Bước 1:** thêm test `test_near_duplicates_threshold` vào `backend/tests/test_eval_metrics.py`: `near_duplicates({"q": 0b0}, {"a": 0b111111}) == {"q"}` (khoảng cách 6) và `near_duplicates({"q": 0b0}, {"a": 0b1111111}) == set()` (khoảng cách 7). Import từ `evaluation.metrics`.
- [ ] **Bước 2:** chạy test, FAIL. Cài. Chạy lại, PASS.
- [ ] **Bước 3:** script: `--data eval_data` (chứa `detection/` và `segmentation/`), `--out evaluation/results/duplicates.json`. Hash ảnh xám (`cv2.imread(..., cv2.IMREAD_GRAYSCALE)`) của 4 tập `det_train`, `det_test`, `seg_train`, `seg_test`. Ghi đúng 4 cặp theo thứ tự mục 2.3, `flagged.det_test` = ảnh det_test có gần trùng ở det_train **hoặc** seg_train; `flagged.seg_test` = ảnh seg_test gần trùng ở seg_train. `generated_at` dùng giờ `+07:00`.
- [ ] **Bước 4:** chạy trong container: `docker compose -f docker-compose.local.yml exec -T backend python scripts/eval_duplicates.py --data eval_data --out evaluation/results/duplicates.json`. Kỳ vọng: chạy xong dưới 3 phút. `seg_test` vs `seg_train` lớn (đối chiếu: theo tên đã thấy 91/99 ảnh gốc trùng). In 4 dòng tóm tắt ra màn hình.
- [ ] **Bước 5:** commit `feat: add pixel-level train/test duplicate check` (script, test, `duplicates.json`).

### Task D3: end-to-end MRI trên 142 ảnh test (45 phút + 10–15 phút chạy)

**Files:**
- Tạo: `backend/evaluation/e2e.py` (tổng hợp, không nạp mô hình), `backend/scripts/eval_mri_e2e.py` (vòng lặp mô hình)
- Test: `backend/tests/test_eval_e2e.py`
- Kết quả: `backend/evaluation/results/mri_e2e_summary.json`, `mri_e2e_rows.csv`
- Chỉ đọc: `backend/ai_core/pipeline.py` (`TumorAnalysisPipeline.__init__` dòng 107, `crop_image` dòng 907, cách gọi XAI ở `_save_detection_xai` dòng 664 và `_save_classification_xai` dòng 711), `backend/ai_core/architectures/yolo_net.py` (`predict` dòng 37 trả `(bbox | None, ảnh vẽ, conf | None)`), `densenet_classifier.py` (`predict` dòng 52 trả `(label, confidence, probs)`), `xai_cam_utils.py` (`CAMResult.heatmap` dòng 13), `plan_chung.md` mục 2.2

**Interfaces:**
- Dùng: mọi hàm D1.
- Một dòng ảnh (dict, cũng là một dòng CSV): `image` (stem), `gt_label` (`glioma|meningioma|pituitary|normal`), `n_gt_boxes`, `detected` (bool), `pred_conf` (float | None), `iou` (float | None), `roi_ok` (bool), `cls_raw` (str | None, đã `normalize_class`), `cls_margin` (str | None), `odam_hit` (bool | None), `odam_energy` (float | None), `finer_hit` (bool | None), `finer_energy` (float | None).
- Một dòng hộp nhãn (cho `gt_box_margin15`): `image`, `gt_label`, `cls_gt_margin`.
- Sinh ra: `summarize_rows(rows: list[dict], box_rows: list[dict], dataset: dict, settings: dict, excluded: set[str] | None) -> dict` trả đúng schema mục 2.2 (`clean_subset = None` khi `excluded` là `None`).

- [ ] **Bước 1: test hỏng** `test_eval_e2e.py` với dữ liệu tự dựng (không nạp mô hình):

```python
def _row(image, gt, detected=True, iou=0.8, cls="glioma", odam=True, finer=True):
    return {"image": image, "gt_label": gt, "n_gt_boxes": 0 if gt == "normal" else 1,
            "detected": detected, "pred_conf": 0.9 if detected else None,
            "iou": iou if detected else None, "roi_ok": detected and iou >= 0.5,
            "cls_raw": cls if detected else None, "cls_margin": cls if detected else None,
            "odam_hit": odam if detected else None, "odam_energy": 0.6 if detected else None,
            "finer_hit": finer if detected and iou >= 0.5 else None, "finer_energy": 0.7 if detected and iou >= 0.5 else None}

ROWS = [_row("a", "glioma"), _row("b", "glioma", detected=False), _row("c", "pituitary", iou=0.3, cls="pituitary"),
        _row("d", "meningioma", cls="glioma"), _row("n1", "normal", detected=False), _row("n2", "normal", cls="glioma")]
BOX_ROWS = [{"image": "a", "gt_label": "glioma", "cls_gt_margin": "glioma"},
            {"image": "d", "gt_label": "meningioma", "cls_gt_margin": "glioma"}]

def test_summarize_rows_stage_counts():
    s = summarize_rows(ROWS, BOX_ROWS, {"n_images": 6}, {}, None)
    stages = {r["stage"]: r for r in s["stages"]}
    assert (stages["detection_miss"]["n_in"], stages["detection_miss"]["n_error"]) == (4, 1)
    assert (stages["detection_false_positive"]["n_in"], stages["detection_false_positive"]["n_error"]) == (2, 1)
    assert (stages["roi_mislocated"]["n_in"], stages["roi_mislocated"]["n_error"]) == (3, 1)
    assert (stages["classification_error"]["n_in"], stages["classification_error"]["n_error"]) == (2, 1)
    assert s["end_to_end"]["n_correct"] == 1 and s["end_to_end"]["n_correct_any_roi"] == 2
    assert s["end_to_end"]["n_normal_to_review"] == 1
    assert s["clean_subset"] is None

def test_summarize_rows_crop_rows():
    s = summarize_rows(ROWS, BOX_ROWS, {}, {}, None)
    crops = {r["crop"]: r for r in s["classification_by_crop"]}
    assert crops["gt_box_margin15"]["n"] == 2 and crops["gt_box_margin15"]["n_correct"] == 1
    assert crops["yolo_box_raw"]["n"] == 3 and crops["yolo_box_raw"]["n_correct"] == 2

def test_summarize_rows_skips_missing_xai():
    rows = ROWS + [dict(_row("e", "glioma"), odam_hit=None, odam_energy=None)]
    s = summarize_rows(rows, BOX_ROWS, {}, {}, None)
    odam = next(r for r in s["xai_vs_annotation"] if r["method"] == "odam")
    assert odam["n"] == 4  # a, c, d, n2 có giá trị; e bị bỏ

def test_summarize_rows_clean_subset_excludes_images():
    s = summarize_rows(ROWS, BOX_ROWS, {}, {}, {"a"})
    assert s["clean_subset"]["n_excluded"] == 1 and s["clean_subset"]["n_tumor"] == 3
```

Ghi chú quy tắc (đúng như `plan_chung.md` mục 2.2): `odam` tính trên mọi ảnh có `odam_hit` khác `None` (kể cả ảnh không u bị báo nhầm thì vùng tham chiếu rỗng nên `hit = False`); `finer_cam` chỉ trên ảnh `roi_ok`. `per_class` chỉ gồm 3 lớp u.

- [ ] **Bước 2:** chạy test, FAIL. Cài `summarize_rows` trong `e2e.py`. Chạy lại, PASS.
- [ ] **Bước 3: script** `eval_mri_e2e.py`, tham số `--data eval_data/detection --split test --out evaluation/results [--exclude evaluation/results/duplicates.json] [--limit N] [--device auto|cpu|cuda]`. Các bước cho mỗi ảnh:
  1. `image_bgr = cv2.imread(path)`; `h, w`.
  2. Mỗi hộp nhãn: `x1, y1, x2, y2 = expand_box(g.box, w, h)`, `classifier.predict(image_bgr[y1:y2, x1:x2])` → một dòng hộp.
  3. `bbox, _, conf = pipeline.detector.predict(image_bgr)`. Có hộp thì: `iou = max(box_iou(bbox, g.box))` (0.0 nếu ảnh không u); `cls_raw` từ `pipeline.crop_image(image_bgr, bbox)`; `cls_margin` từ crop `expand_box(bbox, w, h)`.
  4. ODAM: `pipeline.detection_xai.generate(image_bgr=image_bgr, bbox=bbox, confidence=conf).heatmap` so với `box_mask([g.box ...], h, w)`.
  5. Nếu `roi_ok`: Finer-CAM `pipeline.classification_xai.generate(roi_bgr=crop_raw).heatmap` so với hộp nhãn dịch về tọa độ crop rồi kẹp vào crop.
  6. Bọc bước 4 và 5 trong `try/except Exception`, lỗi thì để `None` và in một dòng cảnh báo.
  Khởi tạo một lần: `TumorAnalysisPipeline(weights_dir=str(Path(__file__).resolve().parents[1] / "ai_core" / "weights"), device=...)`. `--exclude` đọc `flagged.det_test` của `duplicates.json`. In tiến độ mỗi 20 ảnh. Ghi CSV và JSON (`ensure_ascii=False, indent=2`). Tên file theo split như mục 2.2.
- [ ] **Bước 4: chạy thử** `--limit 5`, kiểm JSON đọc được và đúng khóa: `docker compose -f docker-compose.local.yml exec -T backend python scripts/eval_mri_e2e.py --data eval_data/detection --split test --out /tmp/e2e_try --limit 5`.
- [ ] **Bước 5: chạy thật** (bỏ `--limit`, có `--exclude`, `--out evaluation/results`). Ghi giờ bắt đầu và kết thúc vào commit message body.
- [ ] **Bước 6: nghiệm thu:** `python -c "import json;d=json.load(open('backend/evaluation/results/mri_e2e_summary.json'));assert d['dataset']['n_images']==142 and d['dataset']['n_tumor']==116 and d['dataset']['n_normal']==26;c={r['crop']:r for r in d['classification_by_crop']};print(c['gt_box_margin15'])"`. Kỳ vọng `gt_box_margin15.accuracy` trong khoảng 0,9661–0,9831 (C2). Lệch xa hơn thì **dừng, báo Đạt** (có thể sai tiền xử lý), đừng tự chỉnh ngưỡng.
- [ ] **Bước 7:** commit `feat: measure end-to-end MRI pipeline errors per stage` (2 file code, test, 2 file kết quả). Push, báo Đạt để merge ở Tích hợp 1 (09:45).

---

## VÒNG 2

### Task D4: router `/evaluation/summary` và bảng đối soát (30 phút)

**Files:**
- Tạo: `backend/routers/evaluation.py`, `backend/evaluation/results/metric_reconciliation.json` (chép **đúng** nội dung `plan_chung.md` mục 2.6)
- Test: `backend/tests/test_evaluation_api.py`
- Chỉ đọc: `backend/tests/test_mri_safety_api.py` (mẫu `_db`, `_client`, `_image`), `backend/routers/analysis.py:1855-1870` (mẫu join `ExpertValidation` → `Image` → `Patient`), `backend/crud.py:5` (`current_user_id`), `backend/models.py:206` (`ExpertValidation`)

**Interfaces:**
- `router = APIRouter(prefix="/evaluation", tags=["Evaluation"])`
- `RESULTS_DIR: Path = Path(__file__).resolve().parents[1] / "evaluation" / "results"` (test monkeypatch biến này)
- `RESULT_FILES = {"mri_e2e": "mri_e2e_summary.json", "segmentation": "segmentation_eval.json", "duplicates": "duplicates.json", "prognosis_ablation": "prognosis_ablation.json", "reconciliation": "metric_reconciliation.json"}`
- `LIMITATIONS_TEXT`: nguyên văn `spec.md` mục 8.
- `load_result(name: str) -> dict | None`
- `expert_xai_stats(db: Session, user_id: int) -> dict`
- `@router.get("/summary") def get_evaluation_summary(db=Depends(get_db), current_user: dict = Depends(get_current_user)) -> dict` đúng mục 2.7.

- [ ] **Bước 1: test hỏng** (theo mẫu `test_mri_safety_api.py`, include `routers.evaluation.router`; test 422 include thêm `routers.analysis.router`):

```python
def test_summary_returns_files_and_limitations(tmp_path, monkeypatch):
    (tmp_path / "duplicates.json").write_text('{"schema_version": 1, "pairs": []}', encoding="utf-8")
    monkeypatch.setattr(evaluation, "RESULTS_DIR", tmp_path)
    ...  # gọi GET /evaluation/summary với identity của owner
    assert body["duplicates"] == {"schema_version": 1, "pairs": []}
    assert body["mri_e2e"] is None
    assert body["limitations"].startswith("NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập.")

def test_summary_handles_missing_and_corrupt_files(tmp_path, monkeypatch):
    (tmp_path / "mri_e2e_summary.json").write_text("{hỏng", encoding="utf-8")
    ...
    assert response.status_code == 200 and response.json()["mri_e2e"] is None

def test_expert_xai_groups_by_method_for_owner_only():
    # owner có 1 ảnh với rating 5 và 3 cho finer_cam, 4 cho odam; người khác có 1 rating finer_cam = 1
    ...
    assert stats["total"] == 3
    assert stats["by_method"] == [
        {"heatmap_method": "finer_cam", "n": 2, "mean_rating": 4.0, "share_ge4": 0.5},
        {"heatmap_method": "odam", "n": 1, "mean_rating": 4.0, "share_ge4": 1.0},
    ]

def test_validate_rejects_out_of_range_rating():
    # cần Đ2 của Đạt đã merge; POST /records/analysis/image/{id}/validate với rating 6
    assert response.status_code == 422
```

- [ ] **Bước 2:** chạy, FAIL. Cài router. Chạy lại, PASS. Nếu `test_validate_rejects_out_of_range_rating` còn FAIL vì Đ2 chưa vào `main` thì `git pull --rebase origin main` rồi chạy lại; vẫn FAIL thì báo Đạt.
- [ ] **Bước 3:** tạo `metric_reconciliation.json`. Kiểm: `python -c "import json;d=json.load(open('backend/evaluation/results/metric_reconciliation.json'));assert len(d['rows'])==6"`.
- [ ] **Bước 4:** commit `feat: add evaluation summary endpoint` và nhắn Đạt đăng ký router (Đ5). **Không** sửa `main.py`.
- [ ] **Bước 5:** sau khi Đạt merge Đ5: `curl -s -H "Authorization: Bearer $TOKEN" http://localhost:8001/evaluation/summary | python -m json.tool | head -30`, thấy `mri_e2e` khác `null`.

### Task D5: đánh giá phân đoạn và Seg-Eigen-CAM (35 phút + 5–10 phút chạy)

**Files:**
- Tạo: `backend/scripts/eval_segmentation.py`
- Test: thêm `test_summarize_segmentation_clean_subset` vào `backend/tests/test_eval_e2e.py`, hàm tổng hợp `summarize_segmentation(rows: list[dict], leaked: set[str], dataset: dict) -> dict` đặt trong `backend/evaluation/e2e.py`
- Kết quả: `backend/evaluation/results/segmentation_eval.json`
- Chỉ đọc: `backend/ai_core/architectures/unet.py` (`UNetSegmenter.predict` dòng 116 trả `(mask 0/255 cỡ crop, masked_roi)`), `pipeline.py` `_save_segmentation_xai` dòng 691 (`segmentation_xai.generate(roi_bgr=..., roi_mask=...)`)

- [ ] **Bước 1: test** `summarize_segmentation`: 3 dòng `{"image", "detected", "dice", "iou", "seg_hit", "seg_energy"}`, một dòng `detected=False`, `leaked={"x"}`. Kỳ vọng `n_detected == 2`, `dice_mean` là trung bình 2 dòng có phát hiện, `n_leaked` = số dòng có phát hiện thuộc `leaked`, `*_clean` tính trên phần còn lại; không còn dòng nào thì `null`.
- [ ] **Bước 2:** FAIL, cài, PASS.
- [ ] **Bước 3: script** `--data eval_data/segmentation --split test --dups evaluation/results/duplicates.json --out evaluation/results/segmentation_eval.json`. Với mỗi `(path, gt_mask)` từ `load_coco_masks`: YOLO như D3; có hộp thì crop (`pipeline.crop_image`), `seg_mask, _ = pipeline.segmentor.predict(crop)`, so `mask_dice_iou(seg_mask, gt_mask[y1:y2, x1:x2])`; Seg-Eigen-CAM `pipeline.segmentation_xai.generate(roi_bgr=crop, roi_mask=seg_mask).heatmap` so với `gt_mask` đã cắt (bọc `try/except`). `leaked` = `flagged.seg_test`.
- [ ] **Bước 4:** chạy trong container, nghiệm thu `python -c "import json;d=json.load(open('backend/evaluation/results/segmentation_eval.json'));print(d['dice_mean'],d['dice_mean_clean'],d['n_leaked'])"` (C4).
- [ ] **Bước 5:** commit `feat: evaluate segmentation on pipeline crops with leakage flag`.

### Task D6 (tùy chọn, Đạt đã chốt giữ mặc định: chỉ làm nếu D1–D5 đã merge trước 11:15): luật đổi crop

**Files:** `backend/ai_core/pipeline.py` (chỉ `crop_image`, dòng 907–912), test mới `backend/tests/test_crop_margin.py`.

- [ ] **Bước 1:** chạy D3 trên valid: `... eval_mri_e2e.py --data eval_data/detection --split valid --out evaluation/results`.
- [ ] **Bước 2:** áp luật spec mục 6: nếu accuracy end-to-end của crop `yolo_box_margin15` trên valid hơn `yolo_box_raw` ≥ 0,01 **và** không lớp nào giảm quá 0,02 thì tiếp bước 3. Không thì dừng, ghi kết luận "giữ nguyên" vào commit `docs: record crop-margin decision on validation split` (commit file `mri_e2e_summary_valid.json`).
- [ ] **Bước 3:** test `test_crop_image_adds_15_percent_margin`: ảnh 100×100, bbox `[10, 10, 30, 50]` → crop cỡ `(52, 26)` (cao 4–56, rộng 7–33). Sửa `crop_image` dùng `expand_box` của `evaluation.metrics`. Chạy `tests/test_end_to_end_parity.py`, `tests/test_mri_safety.py` và test mới; tất cả PASS. Báo Đạt trước khi push vì đây là thay đổi hành vi mô hình.
- [ ] **Bước 4:** chạy lại D3 trên test để có số "sau", lưu thành `mri_e2e_summary_after_margin.json`. Commit `feat: crop YOLO ROI with the 15% training margin`.

## Báo cáo khi xong mỗi task

Nhắn Đạt: tên task, commit hash, lệnh nghiệm thu và kết quả, thời gian thực tế, hạn mức còn lại.
