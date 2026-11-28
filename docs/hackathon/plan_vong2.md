# Plan vòng 2: chia lại việc từ 10:00 (Đăng giảm, Đạt và An tăng)

> Dành cho Đạt, Đăng, An và agent của từng người. File này **thay** phần việc còn lại của `plan_dang.md` (D3, D5, D6, mọi thứ chưa xong) và **bổ sung** cho `plan_an.md`. Hợp đồng JSON ở `plan_chung.md` mục 2 và quyết định BRISC424 ở `spec.md` G8 vẫn giữ nguyên.

## 1. Vì sao chia lại

- Đến 10:00 vẫn **chưa có file kết quả đo MRI nào**. Nút thắt là một lần chạy 424 ảnh có XAI, trên CPU 4 luồng của máy Đăng.
- Số chính thức chỉ cần **152 ảnh không bị cờ gần trùng** (`spec.md` G8, Đăng đã chốt). 272 ảnh còn lại chỉ là số tham chiếu. Nhưng lần chạy hiện tại duyệt theo thứ tự manifest, nên số chính đến muộn.
- Máy Đạt có GPU (RTX 3050, `torch.cuda.is_available()` = True trong `.venv`) đang rảnh. An có nhiều hạn mức và đang chờ.

Nguyên tắc mới: **chạy mô hình ở máy Đạt, chạy 152 ảnh chính trước rồi mới 272 ảnh còn lại.** Đăng chỉ giao dữ liệu, xác nhận cờ trùng và đứng chờ sửa lỗi.

## 2. Bảng việc mới

| Người | Việc | File được sửa | Phút | Hạn |
|---|---|---|---:|---|
| **Đăng** | Đ1 Giao gói dữ liệu cho Đạt | không sửa file | 10 | 10:20 |
| | Đ2 Báo tiến độ lần chạy hiện có | không sửa file | 5 | 10:10 |
| | Đ3 Kiểm bằng mắt 15 cặp ảnh bị cờ trùng | `docs/hackathon/anh/dup_check.md` | 30 | 11:00 |
| | Đ4 Trực sửa lỗi notebook khi Đạt báo | `notebooks/brisc424_mri/*` | theo nhu cầu | đến 12:00 |
| **Đạt** | Merge hai nhánh, push `main` | không | 5 | 10:10 |
| | Chạy MRI trên GPU, 152 ảnh chính trước | thư mục kết quả mới | 20–40 | 11:00 |
| | Chạy tiếp 272 ảnh còn lại ở nền | | nền | 11:45 |
| | Thử triển khai Vercel sớm | không | 20 | 11:00 |
| | Điền số vào báo cáo và minh chứng | `docs/hackathon/*.md` | 40 | 12:30 |
| | README đối soát (Đ6) | `README.md` | 30 | 11:30 |
| **An** | A7 Hai biểu đồ trên trang `/evaluation` | `frontend/src/components/evaluation/*`, `.../evaluation/page.tsx` | 40 | 11:00 |
| | A8 Script chụp ảnh minh chứng tự động | `docs/hackathon/anh/capture_evidence.py` | 40 | 11:15 |
| | A9 Script vẽ hình cho báo cáo Word | `docs/hackathon/figures/*` | 35 | 11:30 |
| | A10 Kiểm PDF thật (bố cục, múi giờ GMT+7) | `docs/hackathon/anh/pdf_check.md` | 30 | 11:45 |
| | A5 Kiểm bằng mắt toàn bộ và chụp ảnh cuối | `docs/hackathon/anh/*` | 40 | 12:00–12:40 |
| **Claude (phiên điều phối)** | Sửa mã chạy: ưu tiên 152 ảnh chính, xuất từ checkpoint | `notebooks/brisc424_mri/` sau khi Đạt merge | 25 | 10:30 |
| | Ablation tiên lượng đổi seed chia fold (độ vững) | `research/prognosis/*`, `backend/evaluation/results/*` | nền | 10:30 |

Không ai sửa file của người khác. An không sửa `analysis.py` (A10 chỉ kiểm và báo).

## 3. Việc của Đăng (giảm còn tối thiểu)

**Đ1. Giao gói dữ liệu (10 phút, làm ngay).** Gửi Đạt qua Drive hoặc USB:
1. Thư mục `data/` của BRISC424 (ảnh, mặt nạ, `manifest.json`), nén thành một file zip.
2. File audit trùng (`duplicate_audit.json`, file đã dùng làm tham số `--audit` của `run_full_evaluation.py`).
3. Một dòng ghi kích thước file và lệnh `python build_dataset.py --verify <thư mục data>` đã chạy qua trên máy Đăng (dán output).

**Đ2. Báo tiến độ lần chạy hiện có (5 phút).** Nếu đang có lần chạy, dán vào nhóm: số dòng `wc -l <thư mục kết quả>/mri_rows.jsonl` và giờ hiện tại. Quy tắc: nếu lần chạy sẽ xong **trước 11:15** (tính từ tốc độ giây/ảnh trong `mri_rows.jsonl`, trường `elapsed_seconds`) thì để chạy tiếp, không khởi động lại, và Đạt chỉ chạy để đối chiếu. Nếu không, dừng lại để máy Đăng rảnh.

**Đ3. Kiểm bằng mắt cờ gần trùng (30 phút).** Spec nói rõ cờ dHash "cần xác nhận bằng mắt". Lấy ngẫu nhiên 15 ca bị cờ (seed 1, từ 272 ca), mỗi ca ghép ảnh BRISC với ảnh train gần trùng nhất (đường dẫn có trong `training_matches` của audit) cạnh nhau thành một lưới ảnh `docs/hackathon/anh/dup_check.png`. Trong `docs/hackathon/anh/dup_check.md` ghi mỗi cặp: "trùng thật" (cùng ảnh gốc, có thể khác kích thước hoặc mức sáng), "khác ảnh nhưng giống" hoặc "không chắc", cùng tổng số. Số "trùng thật" trên 15 cho biết cờ đáng tin cỡ nào; báo cáo sẽ trích dẫn.

**Đ4. Trực sửa lỗi.** Khi Đạt chạy báo lỗi trong `notebooks/brisc424_mri/`, Đăng sửa trong 15 phút và push. Không thêm tính năng. **Bỏ hẳn:** D5 tách riêng (đã nằm trong notebook), D6 đổi crop, D7, mọi việc tùy chọn.

## 4. Việc của Đạt

**Ngay bây giờ (anh chạy):**
```bash
git fetch origin
git merge --no-ff origin/dang/brisc424-mri-review -m "merge: dang/brisc424-mri-review (BRISC424 MRI evaluation notebook)"
git merge --no-ff origin/an/eval-ui -m "merge: an/eval-ui (A4 sync with live summary)"
git push origin main
```
Nhánh An có commit trùng nội dung với `main` nhưng khác mã băm (An sao chép các commit của tôi); khác biệt thật chỉ 3 file nên merge không xung đột. Sau khi anh push, nhắn tôi để tôi viết mã chạy ưu tiên 152 ảnh (Claude, khoảng 25 phút) và đưa lệnh chạy chính xác.

**Chạy MRI trên GPU:** dùng gói dữ liệu của Đăng, `--device cuda`, chạy từ `.venv` của repo. Lệnh cụ thể tôi gửi sau khi viết xong mã (sẽ ghi vào `notebooks/brisc424_mri/README.md`). Mã sẽ: duyệt 152 ảnh chính trước, ghi checkpoint từng ảnh, và có lệnh xuất kết quả từ checkpoint bất kỳ lúc nào. Nghĩa là khoảng 20–40 phút sau khi nhận dữ liệu đã có `mri_e2e_summary.json` chính thức, không phải đợi cả 424 ảnh. Nếu GPU 4 GB hết bộ nhớ (lỗi `CUDA out of memory`) thì chạy lại với `--device cpu`.

**Thử triển khai Vercel sớm (20 phút, trước 11:00).** Sản phẩm chạy thử là link HTTPS mà giám khảo mở, nên trang `/evaluation` phải lên được bản công khai. Việc này không để đến 13:00: push `main`, chờ Vercel build từ `main`, mở `<link Vercel>/evaluation`, xác nhận trang tải được số liệu qua tunnel (`neuro-demo-up`). Nếu build lỗi TypeScript hay ESLint thì báo An ngay.

**Điền báo cáo:** 29 chỗ `[[ĐIỀN]]` trong `bao_cao_cai_tien.md` và `minh_chung.md`; kiểm bằng lệnh `grep` ở cuối `minh_chung.md`.

## 5. Việc của An (mỗi task tự đủ, làm lần lượt)

Nhánh `an/eval-ui`. Kiểm kiểu: `docker compose -f docker-compose.local.yml exec -T frontend npx tsc --noEmit`. Không đụng `MriResultCard.tsx` và `api.ts`.

### A7. Hai biểu đồ trên trang `/evaluation` (40 phút)

**Mục tiêu:** hội đồng nhìn một hình hiểu ngay, thay vì đọc bảng.

**Files:** tạo `frontend/src/components/evaluation/StageFunnel.tsx` và `AblationForestPlot.tsx`; sửa `frontend/src/app/(dashboard)/evaluation/page.tsx`. Kiểu dữ liệu đã có trong `types.ts` (`MriE2eSummary`, `StageRow`, `PrognosisAblation`, `AblationRow`).

**Interfaces:**
- `StageFunnel({ data }: { data: MriE2eSummary | null })`: SVG ngang thuần (không thêm thư viện), mỗi dòng một chặng trong `data.stages`. Thanh dài theo `rate` (0–1), đoạn râu `ci95`, nhãn số `formatPct(rate)` và `n_error/n_in`. `null` hiện "Chưa có số liệu".
- `AblationForestPlot({ data }: { data: PrognosisAblation | null })`: mỗi dòng của `data.rows` một chấm tại `delta`, đoạn `delta_ci95`, đường thẳng đứng tại 0. Chấm màu teal nếu khoảng tin cậy không chứa 0, màu xám nếu chứa 0 (WSI hiện là ca này). Nhãn `formatDelta(delta)` và `n`. Trục cố định theo dải số liệu thật, không để biểu đồ nhảy khi mock.
- Mỗi SVG có `role="img"` và `aria-label` mô tả bằng tiếng Việt, kèm bảng chữ cũ ngay dưới (giữ nguyên bảng, biểu đồ chỉ thêm).

**Các bước:**
- [ ] Tạo hai component, đặt `StageFunnel` ngay trên `StageErrorTable`'s bảng chặng (trong cùng thẻ) và `AblationForestPlot` ngay trên `PrognosisAblationTable`.
- [ ] Kiểm `?mock=1`, đặt tạm từng khóa `null` (không commit), ở màn 400 px biểu đồ co theo chiều ngang, không tràn.
- [ ] Kiểm với **số liệu thật** của ablation: `prognosis_ablation.json` đã có trên `main`, mở `/evaluation` (không mock), thấy 4 chấm, chỉ chấm WSI màu xám.
- [ ] `tsc` và ESLint sạch. Commit `feat: add stage funnel and ablation forest plot`.

### A8. Script chụp ảnh minh chứng tự động (40 phút)

**Mục tiêu:** chụp lại 9 ảnh của A5 bằng một lệnh, để chụp lại sau khi số liệu cuối cùng về, không phải làm tay.

**File:** tạo `docs/hackathon/anh/capture_evidence.py` (Playwright, cùng loại đã dùng cho smoke test của An).

**Yêu cầu:**
- Đọc tài khoản từ biến môi trường `EVAL_USER`, `EVAL_PASS` và địa chỉ từ `EVAL_BASE_URL` (mặc định `http://localhost:3000`). **Không ghi mật khẩu vào file.** Thiếu biến thì báo lỗi rõ và thoát.
- Lưu 9 ảnh theo đúng tên và nội dung ở `plan_an.md` mục A5 (`01_evaluation_top.png` đến `09_pdf_tumor_case.png`; ảnh PDF bỏ qua nếu không tự động hóa được, ghi chú trong output). Ảnh 02 dùng khung 400 px, các ảnh còn lại 1440 px.
- Mỗi ảnh chờ nội dung tải xong (không chụp màn hình trống), không dùng `?mock=1`. Nếu trang còn chữ "Dữ liệu minh họa" hoặc "Chưa có số liệu" ở một khối đã có file kết quả thì in cảnh báo.
- Chạy lại được nhiều lần, ghi đè ảnh cũ, không ghi gì vào DB (không bấm chấm sao).

**Nghiệm thu:** chạy trong repo, ra đủ ảnh; thử với mật khẩu sai thì thấy thông báo lỗi rõ. Commit `feat: add reproducible evidence screenshot script`.

### A9. Script vẽ hình cho báo cáo Word (35 phút)

**Mục tiêu:** bản Word cần hình tĩnh; vẽ từ chính các file JSON để số trong hình luôn khớp số trong bảng.

**File:** tạo `docs/hackathon/figures/make_figures.py`, chạy bằng `.venv/bin/python` (đã có `matplotlib`, `evaluate.py` đang dùng).

**Yêu cầu:** đọc `backend/evaluation/results/*.json`, ghi PNG 200 dpi vào `docs/hackathon/figures/`:
- `fig_ablation_forest.png` từ `prognosis_ablation.json` (dùng được ngay, file đã có).
- `fig_stage_errors.png` từ `mri_e2e_summary.json` (`stages`).
- `fig_crop_accuracy.png` từ `mri_e2e_summary.json` (`classification_by_crop`).
- File JSON thiếu thì in "bỏ qua <tên hình>: thiếu <file>" và vẫn vẽ các hình còn lại, không dừng.
- Tiêu đề và nhãn trục tiếng Việt, phông có dấu (kiểm nhãn không bị vỡ chữ), phần trăm theo dấu phẩy.

**Nghiệm thu:** `fig_ablation_forest.png` ra đúng 4 dòng, khoảng tin cậy khớp JSON; chạy khi thiếu file không lỗi. Commit `feat: add figure generator for the improvement report`.

### A10. Kiểm PDF thật (30 phút)

**Mục tiêu:** buổi tập cho thấy test bỏ sót lỗi bố cục PDF và múi giờ. Kiểm sớm để còn thời gian sửa, thay vì phát hiện lúc 12:00.

**File:** tạo `docs/hackathon/anh/pdf_check.md` (không sửa mã nguồn; `backend/routers/analysis.py` không thuộc phần của ai).

- [ ] Tải PDF của một ca có u (`GET /records/analysis/image/{image_id}/report`, hoặc nút Tải PDF trên giao diện) và của ca `DEMO-KHONG-U` (PDF phải ghi "CHƯA CÓ KẾT LUẬN") và `DEMO-MRI-LOI` (phải bị từ chối HTTP 409, không có PDF).
- [ ] Mở PDF bằng mắt: tiêu đề không đè ô "Độ tin cậy", không chữ tràn lề, giờ trên PDF là **GMT+7** và khớp giờ trên giao diện.
- [ ] Ghi vào `pdf_check.md`: lỗi nào thấy (kèm ảnh chụp trang), lỗi nào không. Lỗi thấy được báo Đạt ngay, **không tự sửa**.

## 6. Mốc giờ mới

| Giờ | Mốc |
|---|---|
| 10:10 | Đạt merge, push. Đăng báo tiến độ (Đ2). An bắt đầu A7 |
| 10:20 | Đăng giao dữ liệu (Đ1). Claude gửi lệnh chạy GPU |
| 10:30–11:00 | Đạt chạy 152 ảnh chính trên GPU |
| 11:00 | **Có `mri_e2e_summary.json` chính thức.** Đạt copy vào `backend/evaluation/results/`, push. An kiểm trang với số thật. Vercel đã thử |
| 11:00–11:45 | 272 ảnh còn lại chạy xong; Đạt điền báo cáo; An A8, A9, A10 |
| 11:30 | Đạt sửa README |
| 12:00 | **Đóng băng code** |
| 12:00–12:50 | A5 chụp ảnh cuối bằng script A8; Đạt xuất Word; hình từ A9 chèn vào báo cáo |
| 12:50–13:20 | Nộp 4 link HTTPS |
| 13:30 | Hết giờ |

Nếu 11:00 chưa có số chính thức: Đạt báo ngay, chuyển sang phương án dùng kết quả từng phần (xuất từ checkpoint, ghi rõ số ảnh đã chạy) và nói thẳng khi bảo vệ.
