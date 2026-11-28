# Kết quả đo MRI end-to-end (BRISC424)

Các file JSON và CSV trong thư mục này do trang `/evaluation` và `GET /evaluation/summary` đọc. **Không sửa tay.**

## Nguồn gốc

| Mục | Giá trị |
|---|---|
| Lần chạy | notebook `notebooks/brisc424_mri/NeuroDiagnosisAI_BRISC424_MRI_Evaluation_executed_20261128.ipynb` (bản có output), Colab GPU L4, 28/11/2026 khoảng 10:09 GMT+7 |
| Gói kết quả gốc | `mri_20261128_030922_255507.zip` (84919848 byte), sha256 `c8da2e743a391a658fb4f2ec8320e7cec1f38efc57a1c2c8dc347adcf3017d9d` |
| Mã nguồn lúc chạy | commit repo `7a7d8009a2ef5df630abae6363db393a3efc3c8d`; phiên bản Python, PyTorch và trọng số ghi trong `input_provenance.json` |
| Tập đo | BRISC424: 424 ảnh (116 glioma, 102 meningioma, 108 pituitary, 98 không u), đơn vị là ảnh, không phải bệnh nhân đã xác minh |
| Số chính thức | khối `clean_subset` trong `mri_e2e_summary.json`: tập con loại 272 ảnh bị cờ gần trùng ảnh huấn luyện (dHash ≤ 6) |

Ảnh minh chứng từng ca (`evidence/`), mặt nạ và heatmap nằm trong zip gốc, không đưa vào repo (dung lượng; giấy phép dữ liệu BRISC chưa được kiểm).

## File

| File | Nội dung |
|---|---|
| `mri_e2e_summary.json` | bảng lỗi theo chặng, end-to-end, ba cách cắt ROI, theo lớp, XAI, tập con không cờ |
| `mri_e2e_rows.csv` | kết quả từng ảnh (mã ca `BRISC-EVAL-xxxx`) |
| `duplicates.json` | bốn cặp kiểm trùng và danh sách ảnh bị cờ |
| `segmentation_eval.json` | Dice, IoU, Seg-Eigen-CAM, kèm số liệu sau khi loại ảnh bị cờ |
| `roi_impact.json` | ảnh hưởng của cách cắt ROI lên phân loại trên cùng ca |
| `input_provenance.json`, `completion_status.json`, `expert_review_summary.json` | môi trường chạy, trạng thái hoàn tất, trạng thái xác nhận chuyên môn (`NOT_REVIEWED`) |
| `prognosis_ablation*.json` | ablation tiên lượng out-of-fold (xem `research/prognosis/ablation_oof.py`) |
| `metric_reconciliation.json` | bảng đối soát các chỉ số cũ và mới |

## Giới hạn cần nêu khi dùng số liệu

- Đơn vị phân tích là ảnh; bộ dữ liệu không có mã bệnh nhân.
- Hộp nhãn là hộp bao quanh toàn bộ mặt nạ BRISC đã nhị phân hóa, không phải hộp do người vẽ riêng; "ROI lệch" vì vậy chưa quy được cho lỗi của YOLO.
- Môi trường chạy (Colab, PyTorch mới hơn) khác môi trường sản phẩm; xem `input_provenance.json`.
- Chưa có bác sĩ xác nhận bản đồ XAI.
