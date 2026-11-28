# Ca lỗi MRI trên BRISC 2025

Nhóm chọn các ca từ `mri_rows.json` trong gói `mri_20261128_030922_255507.zip`. Mỗi mã xuất hiện một lần. Trong từng nhóm, chọn lần lượt theo lớp và theo mã tăng dần để lấy ví dụ cho buổi phản biện. Các ca minh họa không dùng để ước lượng tỷ lệ lỗi.

Các đường dẫn bên dưới tính từ thư mục giải nén. Mỗi thư mục chứa ảnh gốc `00_original.jpg`, kết quả phát hiện `01_detection.jpg` và mặt nạ BRISC `00_reference_mask.png`. Dấu “—” ở IoU và dự đoán nghĩa là bộ phát hiện không trả hộp. Hộp tham chiếu bao toàn bộ mặt nạ. Cột kết luận dành cho Đạt sau khi xem ảnh.

| Mã ảnh | Lớp thật | Loại lỗi | IoU của hộp | Nhãn dự đoán | Thư mục ảnh | Kết luận |
|---|---|---|---:|---|---|---|
| BRISC-EVAL-0002 | glioma | Bỏ sót u | — | — | `evidence/BRISC-EVAL-0002/` | |
| BRISC-EVAL-0162 | meningioma | Bỏ sót u | — | — | `evidence/BRISC-EVAL-0162/` | |
| BRISC-EVAL-0225 | pituitary | Bỏ sót u | — | — | `evidence/BRISC-EVAL-0225/` | |
| BRISC-EVAL-0005 | glioma | Bỏ sót u | — | — | `evidence/BRISC-EVAL-0005/` | |
| BRISC-EVAL-0001 | glioma | ROI lệch, phân loại đúng | 0,0688 | glioma | `evidence/BRISC-EVAL-0001/` | |
| BRISC-EVAL-0118 | meningioma | ROI lệch, phân loại đúng | 0,4815 | meningioma | `evidence/BRISC-EVAL-0118/` | |
| BRISC-EVAL-0221 | pituitary | ROI lệch, phân loại đúng | 0,3683 | pituitary | `evidence/BRISC-EVAL-0221/` | |
| BRISC-EVAL-0004 | glioma | ROI lệch, phân loại đúng | 0,0275 | glioma | `evidence/BRISC-EVAL-0004/` | |
| BRISC-EVAL-0043 | glioma | ROI đúng, phân loại sai | 0,7904 | meningioma | `evidence/BRISC-EVAL-0043/` | |
| BRISC-EVAL-0117 | meningioma | ROI đúng, phân loại sai | 0,9140 | glioma | `evidence/BRISC-EVAL-0117/` | |
| BRISC-EVAL-0223 | pituitary | ROI đúng, phân loại sai | 0,5065 | glioma | `evidence/BRISC-EVAL-0223/` | |
| BRISC-EVAL-0048 | glioma | ROI đúng, phân loại sai | 0,7964 | meningioma | `evidence/BRISC-EVAL-0048/` | |
| BRISC-EVAL-0222 | pituitary | Pituitary có hộp, ROI lệch | 0,2703 | pituitary | `evidence/BRISC-EVAL-0222/` | |
| BRISC-EVAL-0224 | pituitary | Pituitary có hộp, ROI lệch | 0,3149 | pituitary | `evidence/BRISC-EVAL-0224/` | |
| BRISC-EVAL-0229 | pituitary | Pituitary có hộp, ROI lệch | 0,3799 | pituitary | `evidence/BRISC-EVAL-0229/` | |
