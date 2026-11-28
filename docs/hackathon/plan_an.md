# Plan của An: trang "Đánh giá lâm sàng" và chấm XAI theo phương pháp (frontend)

> Dành cho agent: làm lần lượt từng task, đánh dấu `- [x]` khi xong. Đọc `AGENTS.md` và `docs/hackathon/plan_chung.md` mục 2 (nhất là 2.2–2.9) trước. Tên kiểu, tên component, tên trường JSON ở đó là bắt buộc. Chỉ sửa file trong mục "Files" của task. Nhánh: `an/eval-ui`.

> **Từ 10:00 (vòng 2): thêm các task A7–A10 ở `plan_vong2.md` mục 5**, làm trước A5. A5 dùng script của A8 để chụp ảnh cuối.

**Mục tiêu:** trang `/evaluation` hiển thị bảng lỗi theo chặng, end-to-end, so sánh crop, XAI so với nhãn, kiểm trùng, ablation tiên lượng, đối soát số liệu, đánh giá của bác sĩ, kèm câu giới hạn; thẻ MRI cho bác sĩ chấm riêng từng phương pháp XAI.

**Tech:** Next.js (app router, `"use client"`), TypeScript, Tailwind, `lucide-react`, client `api` từ `@/lib/api`.

## Ràng buộc chung

- Comment tiếng Việt, tên giữ tiếng Anh. Không đổi style cả file, không format lại file có sẵn.
- **Không sửa** `frontend/src/lib/api.ts` (file dùng chung của Đạt). Gọi API qua file mới `frontend/src/lib/evaluationApi.ts`, theo mẫu `frontend/src/lib/neuroboardApi.ts`.
- Kiểm kiểu sau mỗi task: `docker compose -f docker-compose.local.yml exec -T frontend npx tsc --noEmit` phải sạch.
- Giao diện tối, theo cách các trang có sẵn đang dùng (`bg-slate-900`, viền `border-slate-800`, chữ `text-slate-200/400`, nhấn `teal`). Bảng rộng đặt trong `overflow-x-auto`.
- Số liệu chỉ lấy từ API hoặc `MOCK_EVALUATION_SUMMARY`. Phần trăm hiển thị bằng `formatPct` (dấu phẩy, 2 chữ số: `0.9746` → `97,46%`).
- Mọi khối nhận `null` phải hiện "Chưa có số liệu", không vỡ trang.
- Không đổi luồng thẻ đỏ, thẻ vàng, percentile trong `MriResultCard.tsx`. Ở A3 chỉ sửa khối chấm sao.
- Chạy web: `docker compose -f docker-compose.local.yml up -d`, mở `http://localhost:3000`, đăng nhập bằng tài khoản demo.

## Review Focus (đã có bước kiểm ở task chủ)

1. API trả một khối `null` (chưa chạy script): trang vẫn hiện đủ các khối khác (A2 bước kiểm "tắt từng khối").
2. Màn hẹp 400 px: bảng cuộn ngang, không tràn trang (A5).
3. API lỗi 401 hoặc mạng: trang báo lỗi rõ, có nút thử lại, không màn trắng (A1).
4. Bấm sao liên tục: không gửi hai lần cho cùng phương pháp khi đang gửi (A3).
5. `delta` âm hoặc dương ở ablation hiển thị đúng dấu (`−0,02` / `+0,01`) (A2).

---

## VÒNG 1

### Task A1: kiểu dữ liệu, dữ liệu giả, khung trang, bảng lỗi theo chặng (40 phút, làm ngay)

**Files:**
- Tạo: `frontend/src/components/evaluation/types.ts`, `mockSummary.ts`, `format.ts`, `LimitationsBanner.tsx`, `StageErrorTable.tsx`; `frontend/src/lib/evaluationApi.ts`; `frontend/src/app/(dashboard)/evaluation/page.tsx`
- Sửa: `frontend/src/components/layout/Sidebar.tsx` (dòng 5–16 thêm `ClipboardCheck` vào import `lucide-react`; dòng 25–26 thêm một mục sau "Báo cáo AI")
- Chỉ đọc: `frontend/src/lib/neuroboardApi.ts` (mẫu), `frontend/src/app/(dashboard)/neuroboard/page.tsx` (mẫu trang client), `plan_chung.md` mục 2

**Interfaces sinh ra:**
- `types.ts` (khớp từng khóa của `plan_chung.md` mục 2.2–2.7):

```ts
export type Ci = [number, number];
export interface StageRow { stage: "detection_miss" | "detection_false_positive" | "roi_mislocated" | "classification_error"; label: string; n_in: number; n_error: number; rate: number; ci95: Ci; }
export interface CropRow { crop: "gt_box_margin15" | "yolo_box_raw" | "yolo_box_margin15"; label: string; n: number; n_correct: number; accuracy: number; ci95: Ci; }
export interface ClassRow { label: string; n: number; n_detected: number; n_roi_ok: number; n_e2e_correct: number; }
export interface XaiRow { method: string; label: string; reference: string; n: number; pointing_game: number; energy_in_region: number; }
export interface CleanSubset { n_excluded: number; reason: string; n_tumor: number; n_correct: number; accuracy: number; ci95: Ci; }
export interface MriE2eSummary {
  schema_version: number; generated_at: string;
  dataset: { name: string; split: string; n_images: number; n_tumor: number; n_normal: number };
  settings: Record<string, string | number>;
  stages: StageRow[];
  end_to_end: { n_tumor: number; n_correct: number; accuracy: number; ci95: Ci; n_correct_any_roi: number; n_normal: number; n_normal_to_review: number };
  classification_by_crop: CropRow[]; per_class: ClassRow[]; xai_vs_annotation: XaiRow[]; clean_subset: CleanSubset | null;
}
export interface DuplicatePair { query: string; against: string; n_query: number; n_with_near_dup: number; }
export interface DuplicatesReport { schema_version: number; generated_at: string; method: string; pairs: DuplicatePair[]; flagged: Record<string, string[]>; }
export interface SegmentationEval {
  schema_version: number; generated_at: string; dataset: { name: string; split: string; n_images: number }; input: string;
  n_detected: number; dice_mean: number; iou_mean: number; n_leaked: number; dice_mean_clean: number | null; iou_mean_clean: number | null;
  seg_eigen_cam: { n: number; pointing_game: number; energy_in_region: number };
}
export interface AblationRow { modality: "mri" | "wsi" | "rna" | "clinical"; label: string; n: number; c_full: number; c_drop: number; delta: number; delta_ci95: Ci; }
export interface PrognosisAblation { schema_version: number; generated_at: string; protocol: string; n_patients: number; seeds: number[]; c_index_full_all: number; rows: AblationRow[]; }
export interface ReconciliationRow { metric: string; value: string; population: string; source: string; status: string; status_kind: "keep" | "retract" | "warn" | "new"; }
export interface ExpertXaiMethod { heatmap_method: string; n: number; mean_rating: number; share_ge4: number; }
export interface ExpertXaiStats { total: number; by_method: ExpertXaiMethod[]; }
export interface EvaluationSummary {
  mri_e2e: MriE2eSummary | null; segmentation: SegmentationEval | null; duplicates: DuplicatesReport | null;
  prognosis_ablation: PrognosisAblation | null; reconciliation: { schema_version: number; rows: ReconciliationRow[] } | null;
  expert_xai: ExpertXaiStats; limitations: string;
}
```

- `mockSummary.ts`: `export const MOCK_EVALUATION_SUMMARY: EvaluationSummary`, chép số giả trong các ví dụ JSON ở `plan_chung.md` mục 2.2–2.7 (đủ cả 6 dòng đối soát ở 2.6). `limitations` là nguyên văn câu ở `docs/hackathon/spec.md` mục 8.
- `format.ts`: `formatPct(x)` (`null`/`undefined` → `"—"`), `formatCi(ci)` → `"95%: 92,79–99,13%"`, `formatDelta(x)` → `"−0,0200"` / `"+0,0100"` (4 chữ số, dấu trừ U+2212).
- `evaluationApi.ts`: `export const evaluationApi = { getSummary: () => api.get<EvaluationSummary>("/evaluation/summary").then((r) => r.data) }`.
- `LimitationsBanner({ text }: { text: string })`: khung viền amber, icon `ShieldAlert`, đặt **đầu trang**.
- `StageErrorTable({ data }: { data: MriE2eSummary | null })`: thẻ lớn "Kết quả end-to-end" (`accuracy`, `ci95`, "n_correct/n_tumor ảnh có u"), dòng nhỏ "n_normal_to_review/n_normal ảnh không u được chuyển bác sĩ xác nhận (thẻ vàng)", rồi bảng 4 hàng `stages` (cột: Chặng, Vào, Lỗi, Tỷ lệ, KTC 95%), rồi bảng `per_class`.

- [ ] **Bước 1:** tạo `types.ts`, `format.ts`, `mockSummary.ts`, `evaluationApi.ts`. Chạy `tsc`, sạch.
- [ ] **Bước 2:** tạo `page.tsx`: `"use client"`, tiêu đề "Đánh giá lâm sàng", state `summary | error | loading`. Trong `useEffect`: `window.location.search` có `mock=1` thì dùng `MOCK_EVALUATION_SUMMARY`, không thì `evaluationApi.getSummary()`. Lỗi thì hiện thông báo tiếng Việt kèm nút "Thử lại". Thứ tự khối: `LimitationsBanner` → `StageErrorTable` → (A2 thêm các khối còn lại).
- [ ] **Bước 3:** tạo `LimitationsBanner.tsx`, `StageErrorTable.tsx`.
- [ ] **Bước 4:** thêm mục Sidebar `{ name: "Đánh giá lâm sàng", href: "/evaluation", icon: ClipboardCheck }` ngay sau "Báo cáo AI".
- [ ] **Bước 5: nghiệm thu:** `tsc` sạch; mở `http://localhost:3000/evaluation?mock=1`: thấy câu giới hạn ở đầu, thẻ end-to-end, bảng 4 chặng; mục Sidebar sáng khi đang ở trang. Mở `/evaluation` (không mock) khi backend chưa có router: thấy thông báo lỗi và nút "Thử lại", không màn trắng.
- [ ] **Bước 6:** commit `feat: add clinical evaluation page with stage error table`, push `an/eval-ui`.

### Task A2: các khối còn lại (40 phút)

**Files:**
- Tạo: `frontend/src/components/evaluation/CropComparisonTable.tsx`, `XaiAgreementTable.tsx`, `DuplicatesPanel.tsx`, `PrognosisAblationTable.tsx`, `ReconciliationTable.tsx`, `ExpertXaiPanel.tsx`
- Sửa: `frontend/src/app/(dashboard)/evaluation/page.tsx` (file của mình từ A1)

**Interfaces (props đúng như `plan_chung.md` mục 2.9):**
- `CropComparisonTable({ data }: { data: MriE2eSummary | null })`: bảng 3 hàng `classification_by_crop` (Cách cắt ROI, n, Đúng, Accuracy, KTC 95%). Dưới bảng một dòng chú thích: "Mô hình được huấn luyện trên ROI cắt theo hộp nhãn nới 15%; app hiện cắt theo hộp YOLO không nới."
- `XaiAgreementTable({ mri, segmentation }: { mri: MriE2eSummary | null; segmentation: SegmentationEval | null })`: hàng từ `mri.xai_vs_annotation` cộng một hàng Seg-Eigen-CAM từ `segmentation.seg_eigen_cam` (reference "mask nhãn"). Cột: Phương pháp, Vùng tham chiếu, n, Pointing game, Năng lượng trong vùng. Chú thích: "Vùng tham chiếu là chú thích của bộ dữ liệu công khai, chưa phải nhãn bác sĩ đã xác minh."
- `DuplicatesPanel({ duplicates, segmentation }: { duplicates: DuplicatesReport | null; segmentation: SegmentationEval | null })`: bảng 4 cặp (Tập kiểm, So với, n, Gần trùng, %), rồi so sánh "Dice tất cả ảnh" với "Dice sau khi loại ảnh trùng" (`dice_mean`, `dice_mean_clean`, `n_leaked`). `method` in nhỏ.
- `PrognosisAblationTable({ data }: { data: PrognosisAblation | null })`: bảng 4 hàng (Mô thức bỏ đi, Số ca có mô thức, C-index đủ, C-index khi bỏ, Δ, KTC 95% của Δ). Δ âm tô `text-teal-300`, Δ dương tô `text-slate-400`. `protocol` in nhỏ dưới bảng. Chú thích: "Chỉ số xếp hạng nguy cơ (C-index), không phải xác suất sống còn."
- `ReconciliationTable({ data, e2e }: { data: {rows: ReconciliationRow[]} | null; e2e: MriE2eSummary | null })`: bảng (Chỉ số, Giá trị, Tập đo, Nguồn, Trạng thái). Nhãn `status_kind`: `keep` xanh "Giữ", `retract` đỏ "Rút", `warn` vàng "Cảnh báo", `new` teal "Mới". Với hàng `new` có `value` bắt đầu bằng "xem" thì thay bằng `formatPct(e2e.clean_subset?.accuracy ?? e2e.end_to_end.accuracy)` nếu có `e2e` (số chính thức là tập con sạch; chỉ rơi về toàn bộ 424 khi `clean_subset` là null).
- `ExpertXaiPanel({ data }: { data: ExpertXaiStats })`: tổng số đánh giá; bảng theo phương pháp (tên hiển thị: `odam` → "ODAM", `seg_eigen_cam` → "Seg-Eigen-CAM", `finer_cam` → "Finer-CAM", khác thì giữ nguyên), cột n, Điểm TB, Tỷ lệ ≥ 4 sao. `total == 0` thì hiện "Chưa có đánh giá của bác sĩ. Bác sĩ chấm trên thẻ kết quả MRI."

- [ ] **Bước 1:** tạo 6 component.
- [ ] **Bước 2:** gắn vào `page.tsx` theo thứ tự: Banner → StageErrorTable → CropComparisonTable → XaiAgreementTable → ExpertXaiPanel → DuplicatesPanel → PrognosisAblationTable → ReconciliationTable. Mỗi khối là một thẻ có tiêu đề (`h2`) và dòng "Nguồn: `backend/evaluation/results/<file>`".
- [ ] **Bước 3: tắt từng khối:** tạm sửa trong trình duyệt bằng cách đặt `MOCK_EVALUATION_SUMMARY` một khóa thành `null` (sửa tạm trong code, **không commit**): lần lượt `mri_e2e`, `segmentation`, `duplicates`, `prognosis_ablation`, `reconciliation`. Mỗi lần trang vẫn hiện các khối khác, khối bị tắt hiện "Chưa có số liệu". Hoàn lại mock.
- [ ] **Bước 4:** `tsc` sạch; `/evaluation?mock=1` hiện đủ 8 khối; Δ hiện `−0,0200`.
- [ ] **Bước 5:** commit `feat: show crop, XAI, duplicate, ablation and reconciliation evidence`, push, báo Đạt cho Tích hợp 1 (09:45).

---

## VÒNG 2

### Task A3: chấm XAI riêng từng phương pháp trên thẻ MRI (35 phút)

**Lý do:** hiện `MriResultCard.tsx` dòng 136 khai `activeHeatmap` cố định là `"gradcam"` và dòng 173 gửi `heatmap_method: activeHeatmap`, nên mọi đánh giá của bác sĩ đều bị ghi là `gradcam`, không gán được cho ODAM, Seg-Eigen-CAM hay Finer-CAM.

**Files:**
- Sửa: `frontend/src/components/ai/MriResultCard.tsx`, **chỉ** các chỗ: thêm `import Link from "next/link";` vào nhóm import đầu file (file chưa import nó), dòng 136–137 (state), 158–159 (`void activeHeatmap`), 167–184 (`handleRating`), 789–807 (khối "Đánh giá tính hợp lý lâm sàng (Sanity Check)"). Không đụng chỗ khác.
- Chỉ đọc: `backend/routers/analysis.py:1718` (endpoint), `plan_chung.md` mục 2.8

**Interfaces:**
- Hằng trong file: `const XAI_RATING_METHODS = [{ key: "odam", label: "ODAM (phát hiện)" }, { key: "seg_eigen_cam", label: "Seg-Eigen-CAM (phân đoạn)" }, { key: "finer_cam", label: "Finer-CAM (phân loại)" }] as const;` và `type XaiRatingKey = (typeof XAI_RATING_METHODS)[number]["key"];`
- State: `ratings: Partial<Record<XaiRatingKey, number>>`, `submittingMethod: XaiRatingKey | null`.
- `handleRating(method: XaiRatingKey, star: number)`: `api.post(\`/records/analysis/image/${result.image_id}/validate\`, { rating: star, heatmap_method: method })`; khi `submittingMethod !== null` thì bỏ qua lần bấm.

- [ ] **Bước 1:** thay state và `handleRating` như trên; xóa `activeHeatmap` và dòng `void activeHeatmap`. Nếu `setActiveHeatmap` còn được dùng ở chỗ khác thì giữ state cũ, chỉ ngừng gửi nó (kiểm bằng `grep -n "activeHeatmap" frontend/src/components/ai/MriResultCard.tsx`).
- [ ] **Bước 2:** khối chấm sao: tiêu đề "Bác sĩ đánh giá XAI: vùng nổi bật có trùng vùng u không? (1 = không, 5 = trùng hoàn toàn)"; 3 hàng, mỗi hàng một phương pháp với 5 nút sao như hiện tại; bên phải mỗi hàng hiện "Đã ghi nhận" hoặc "Chưa đánh giá". Dưới cùng một dòng nhỏ: "Công cụ hỗ trợ, không phải công cụ chẩn đoán độc lập." kèm link `next/link` tới `/evaluation` chữ "Xem đánh giá lâm sàng".
- [ ] **Bước 3:** `tsc` sạch.
- [ ] **Bước 4: nghiệm thu bằng thao tác:** mở một ca có u (ví dụ ca demo có u ở `/patients`), chấm Finer-CAM 4 sao, thấy "Đã ghi nhận". Trong DevTools tab Network thấy body `{"rating":4,"heatmap_method":"finer_cam"}` và HTTP 200. Bấm nhanh hai lần, chỉ thấy một request. Mở ca `DEMO-KHONG-U`: thẻ vàng không đổi.
- [ ] **Bước 5:** commit `fix: record expert XAI ratings per method on MRI card`, push.

### Task A4: nối API thật (20 phút, sau khi Đạt merge D4 và Đ5, khoảng 10:30)

**Files:** chỉ sửa file của mình nếu lệch hợp đồng (`types.ts`, các component).

- [ ] **Bước 1:** `git pull --rebase origin main`. Mở `/evaluation` (không mock), đăng nhập.
- [ ] **Bước 2:** so từng khối với JSON thật: `curl -s -H "Authorization: Bearer <token lấy từ localStorage>" http://localhost:8001/evaluation/summary | python -m json.tool`. Khóa nào lệch tên so với `types.ts` thì **báo Đạt** (lệch hợp đồng), không tự đổi tên ở frontend cho khớp.
- [ ] **Bước 3:** chấm một sao trên thẻ MRI (A3), tải lại `/evaluation`, thấy `ExpertXaiPanel` tăng n.
- [ ] **Bước 4:** `tsc` sạch, commit `fix: align evaluation page with live summary` nếu có sửa.

### Task A5: kiểm bằng mắt và chụp ảnh minh chứng (40 phút, 12:00–12:40, sau đóng băng)

Buổi tập cho thấy test đơn vị bỏ sót lỗi bố cục PDF và lỗi múi giờ, nên task này bắt buộc làm trên giao diện và PDF thật.

**Files:** tạo `docs/hackathon/anh/*.png` và `docs/hackathon/anh/README.md` (một dòng mô tả cho mỗi ảnh).

- [ ] **Bước 1:** `git pull --rebase origin main`, `docker compose -f docker-compose.local.yml up -d --force-recreate backend worker frontend`, đăng nhập lại.
- [ ] **Bước 2:** kiểm và chụp (khung 1440 px, riêng ảnh 2 dùng khung 400 px):
  1. `01_evaluation_top.png`: `/evaluation` phần đầu: câu giới hạn, thẻ end-to-end, bảng chặng.
  2. `02_evaluation_mobile.png`: cùng trang ở 400 px, bảng cuộn ngang, không tràn.
  3. `03_evaluation_crop_xai.png`: khối crop và XAI.
  4. `04_evaluation_dup_ablation.png`: khối kiểm trùng và ablation.
  5. `05_evaluation_reconciliation.png`: bảng đối soát, có nhãn "Cảnh báo" cho 97,55% và "Rút" cho 93,86% (số liệu thật; fixture mock có thể khác).
  6. `06_mri_card_xai_rating.png`: thẻ MRI ca có u với 3 hàng sao và link "Xem đánh giá lâm sàng".
  7. `07_yellow_card_negative.png`: ca `DEMO-KHONG-U`, thẻ vàng chờ bác sĩ.
  8. `08_red_card_unreadable.png`: ca `DEMO-MRI-LOI`, thẻ đỏ.
  9. `09_pdf_tumor_case.png`: trang 1 PDF ca có u: không chữ đè ô, giờ hiển thị là giờ Việt Nam (GMT+7) và khớp giờ trên giao diện.
- [ ] **Bước 3:** mọi lỗi thấy được (chữ tràn, số `NaN`, `undefined`, giờ lệch 7 tiếng, bảng vỡ) thì ghi vào `docs/hackathon/anh/README.md` mục "Lỗi thấy khi kiểm" và báo Đạt ngay. Không tự sửa file ngoài phạm vi.
- [ ] **Bước 4:** commit `docs: add visual acceptance screenshots`, push.

### Task A6: phụ Đạt soạn trang minh chứng (20 phút, 12:40–13:00)

- [ ] Gửi Đạt danh sách ảnh và mô tả để chèn vào `docs/hackathon/minh_chung.md` (Đạt sở hữu file này). Dò lại kịch bản demo ở `spec.md` mục 10 trên máy chiếu: mỗi bước mở đúng trang, không cần đăng nhập lại giữa chừng.

## Báo cáo khi xong mỗi task

Nhắn Đạt: tên task, commit hash, kết quả `tsc`, ảnh chụp màn hình nếu có, thời gian thực tế, hạn mức còn lại.
