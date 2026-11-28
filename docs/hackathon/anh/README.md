# Kiểm minh chứng trên web thật

Chụp trên nhánh `an/eval-ui` sau sửa PDF ở `0fee2c9`, với dữ liệu đánh giá từ `main` ở `fcd1f74`. Phiên Docker CPU chạy tại localhost. Đã xem từng ảnh trong bộ dưới đây. Phiên chụp dùng API thật và không gửi lượt chấm sao.

| Ảnh | Nội dung đã kiểm |
|---|---|
| [01](01_evaluation_top.png) | Thẻ chính hiện 67,29% (72/107), bên dưới có số tham chiếu 63,80% và nhóm bị cờ 62,10%. |
| [02](02_evaluation_mobile.png) | Khung 400 px. Thẻ chính đọc được; bảng có vùng cuộn ngang. Trong bản dev, nút trợ lý và biểu tượng Next nổi che một phần dòng đầu của biểu đồ khi chụp ở vị trí này. |
| [03](03_evaluation_crop_xai.png) | Bảng ba cách cắt ROI và ba phương pháp XAI có số đo thật. |
| [04](04_evaluation_dup_ablation.png) | Ảnh chụp lại từ API thật sau khi bổ sung đối chiếu SHA-256. Có 0/424 ảnh test trùng từng byte với ảnh thuộc hai nguồn train đã quét. Bên dưới là Dice và bốn điểm ablation. Khoảng tin cậy WSI đi qua 0. |
| [05](05_evaluation_reconciliation.png) | Có các dòng giữ, cảnh báo, rút và kết quả đo mới. Bảng dài có thể cuộn ngang để xem hết phần giải thích. |
| [06](06_mri_card_xai_rating.png) | Mỗi phương pháp có một hàng sao. Cả ba hàng ở trạng thái chưa đánh giá. |
| [07](07_yellow_card_negative.png) | MRI âm tính có thẻ vàng chờ bác sĩ xác nhận. |
| [08](08_red_card_unreadable.png) | MRI lỗi có thẻ đỏ, ghi chưa có kết luận. |
| [09](09_pdf_tumor_case.png) | PDF thật có ngày tạo GMT+7 căn phải, tên loại u và hai chỉ số tin cậy; tiêu đề và giá trị đọc được. |

Ảnh 02 rộng 400 px; các ảnh còn lại rộng 1440 px. Lỗi nhãn tiếng Anh trên ảnh minh họa ca âm tính và kết quả kiểm trang tiếp nối được ghi trong [biên bản PDF](pdf_check.md). Bộ ảnh ghi nhận phiên bản nêu trên.
