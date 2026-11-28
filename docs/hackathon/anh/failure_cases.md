# Ca lỗi MRI trên BRISC 2025

Nhóm chọn các ca từ `mri_rows.json` trong gói `mri_20261128_030922_255507.zip`. Mỗi mã xuất hiện một lần. Trong từng nhóm, chọn lần lượt theo lớp và theo mã tăng dần để lấy ví dụ cho buổi phản biện. Các ca minh họa không dùng để ước lượng tỷ lệ lỗi.

Các đường dẫn bên dưới tính từ thư mục giải nén. Mỗi thư mục chứa ảnh gốc `00_original.jpg`, kết quả phát hiện `01_detection.jpg` và mặt nạ BRISC `00_reference_mask.png`. Dấu “—” ở IoU và dự đoán nghĩa là bộ phát hiện không trả hộp. Hộp tham chiếu bao toàn bộ mặt nạ. Cột kết luận dành cho Đạt sau khi xem ảnh.

| Mã ảnh | Lớp thật | Loại lỗi | IoU của hộp | Nhãn dự đoán | Thư mục ảnh | Mô tả tính từ dữ liệu (không phải kết luận lâm sàng) |
|---|---|---|---:|---|---|---|
| BRISC-EVAL-0002 | glioma | Bỏ sót u | — | — | `evidence/BRISC-EVAL-0002/` |  YOLO không trả hộp ở ngưỡng 0,25 |
| BRISC-EVAL-0162 | meningioma | Bỏ sót u | — | — | `evidence/BRISC-EVAL-0162/` |  YOLO không trả hộp ở ngưỡng 0,25 |
| BRISC-EVAL-0225 | pituitary | Bỏ sót u | — | — | `evidence/BRISC-EVAL-0225/` |  YOLO không trả hộp ở ngưỡng 0,25 |
| BRISC-EVAL-0005 | glioma | Bỏ sót u | — | — | `evidence/BRISC-EVAL-0005/` |  YOLO không trả hộp ở ngưỡng 0,25 |
| BRISC-EVAL-0001 | glioma | ROI lệch, phân loại đúng | 0,0688 | glioma | `evidence/BRISC-EVAL-0001/` |  Hộp YOLO chồng lấn một phần với hộp nhãn |
| BRISC-EVAL-0118 | meningioma | ROI lệch, phân loại đúng | 0,4815 | meningioma | `evidence/BRISC-EVAL-0118/` |  Hộp YOLO chồng lấn một phần với hộp nhãn |
| BRISC-EVAL-0221 | pituitary | ROI lệch, phân loại đúng | 0,3683 | pituitary | `evidence/BRISC-EVAL-0221/` |  Hộp YOLO to hơn, bao trọn hộp nhãn |
| BRISC-EVAL-0004 | glioma | ROI lệch, phân loại đúng | 0,0275 | glioma | `evidence/BRISC-EVAL-0004/` |  Hộp YOLO chồng lấn một phần với hộp nhãn |
| BRISC-EVAL-0043 | glioma | ROI đúng, phân loại sai | 0,7904 | meningioma | `evidence/BRISC-EVAL-0043/` |  ROI đạt IoU ≥ 0,5; dự đoán meningioma so với nhãn glioma |
| BRISC-EVAL-0117 | meningioma | ROI đúng, phân loại sai | 0,9140 | glioma | `evidence/BRISC-EVAL-0117/` |  ROI đạt IoU ≥ 0,5; dự đoán glioma so với nhãn meningioma |
| BRISC-EVAL-0223 | pituitary | ROI đúng, phân loại sai | 0,5065 | glioma | `evidence/BRISC-EVAL-0223/` |  ROI đạt IoU ≥ 0,5; dự đoán glioma so với nhãn pituitary |
| BRISC-EVAL-0048 | glioma | ROI đúng, phân loại sai | 0,7964 | meningioma | `evidence/BRISC-EVAL-0048/` |  ROI đạt IoU ≥ 0,5; dự đoán meningioma so với nhãn glioma |
| BRISC-EVAL-0222 | pituitary | Pituitary có hộp, ROI lệch | 0,2703 | pituitary | `evidence/BRISC-EVAL-0222/` |  Hộp YOLO to hơn, bao trọn hộp nhãn |
| BRISC-EVAL-0224 | pituitary | Pituitary có hộp, ROI lệch | 0,3149 | pituitary | `evidence/BRISC-EVAL-0224/` |  Hộp YOLO to hơn, bao trọn hộp nhãn |
| BRISC-EVAL-0229 | pituitary | Pituitary có hộp, ROI lệch | 0,3799 | pituitary | `evidence/BRISC-EVAL-0229/` |  Hộp YOLO to hơn, bao trọn hộp nhãn |

Cột cuối được tính tự động từ tọa độ hộp và nhãn trong `mri_rows.json`. **Chưa có bác sĩ hay chuyên gia hình ảnh xem các ca này**; không được trích dẫn cột này như một kết luận chuyên môn.
