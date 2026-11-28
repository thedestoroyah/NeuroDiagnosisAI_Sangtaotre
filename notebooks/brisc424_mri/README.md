# BRISC 424 — notebook MRI của Đăng

Bản bàn giao để Đạt review. Notebook chỉ nạp YOLOv11, DynUNet, DenseNet169 và ba phương pháp XAI. Không chạy/huấn luyện tiên lượng đa mô thức. R6 thuộc phần Đạt; không tạo số liệu thay thế bằng BRISC.

## Phạm vi và trạng thái

- D1–D3/D5: tạo bộ 424 ca chung, kiểm trùng, đo bỏ sót/báo nhầm, lỗi ROI, ba kiểu crop, phân đoạn, end-to-end và XAI.
- Phần số liệu D4: xuất JSON đúng tên/khóa của plan để bàn giao tích hợp API/web. Router `/evaluation/summary` chưa được triển khai trong thay đổi này.
- Đổi dataset theo yêu cầu: BRISC424 thay Roboflow142; không áp tiêu chí accuracy0.9746 của bộ cũ vào bộ mới. D6 thay crop app không thực hiện.
- Chưa chạy mô hình thật đủ424 ảnh. Kiểm tra phần mềm không thay thế kết quả suy luận. Phiếu bác sĩ phải được người thật chấm; chưa có thì báo `NOT_REVIEWED`.

## Chạy

1. Dùng Python3.10–3.12 hoặc Colab GPU. Mở `NeuroDiagnosisAI_BRISC424_MRI_Evaluation.ipynb`, sửa `PACKAGE_DIR`, `DATASET_DIR`, `REPO_DIR` và `WEIGHTS_DIR` nếu cần. Colab có ô cài thư viện/nạp repo.
2. Đặt dataset đã tạo trong `PACKAGE_DIR/data`. Ảnh, ZIP dữ liệu và trọng số không nằm trong commit.
3. Tái tạo từ bản BRISC gốc nếu chưa có bộ424:

```bash
python build_dataset.py --source "/path/to/BRISC 2025/brisc2025" --output "/path/to/package/data" --seed 42
python build_dataset.py --verify "/path/to/package/data"
```

4. Giữ `LIMIT=None`, `RUN_XAI=True`; chạy notebook từ trên xuống. Kiểm `completion_status.json`, xem `report_mri.html` và `bao_cao_MRI.txt`. Các file chính gồm `mri_e2e_summary.json`, `mri_e2e_rows.csv`, `segmentation_eval.json`, `duplicates.json`, `metric_reconciliation.json`, các CSV/hình và ảnh từng ca.

## Các điểm cần review

- Cơ cấu:116 glioma,102 meningioma,108 pituitary,98 normal. Mã `BRISC-EVAL-xxxx` là mã ca ảnh; `patient_id` trống vì không có mã bệnh nhân gốc.
- Bbox là một hộp bao mask BRISC đã nhị phân hóa ngưỡng128/255; mask gốc được giữ.98 mask Normal là mask rỗng tạo từ nhãn lớp.
-272/424 ca bị cờ dHash≤6 khi đối chiếu train detection2.956 ảnh và train segmentation2.802 ảnh; chưa xác minh độc lập bệnh nhân. Báo cả toàn bộ424 và tập con không cờ, không đổi mẫu theo điểm.
- Ba kiểu crop chính dùng cùng preprocessing app. Baseline grayscale/PIL của notebook cũ được báo riêng.
- ODAM so hộp GT, Finer-CAM chỉ tổng hợp chính trên ROI đúng, Seg-Eigen-CAM so mask. Có thêm số so mask BRISC.
- Nguồn CSV cũ đã tìm được:318/326 ROI đúng=97,55%; Dice cũ=0,9276618. Bảng đối soát ghi đúng nguồn, không gán các điểm này cho BRISC.
- NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập.Ảnh không phát hiện u vẫn cần bác sĩ xác nhận.

## Kiểm tra

```bash
python -m unittest discover -s notebooks/brisc424_mri -p test_mri_review.py -v
```

Notebook có kiểm tra cú pháp/cấu trúc và chế độ chuẩn bị dữ liệu. Chưa có kết quả benchmark mô hình thật để đưa vào báo cáo cuối.
