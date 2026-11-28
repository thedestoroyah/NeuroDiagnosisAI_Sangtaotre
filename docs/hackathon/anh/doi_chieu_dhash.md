# Đối chiếu bằng mắt hai cặp ảnh MRI được dHash gắn cờ

Trong lần đánh giá BRISC424, hai cặp dưới đây có khoảng cách dHash lần lượt là 2 và 6 bit trên 64. Tính lại SHA-256 trên bốn tệp JPEG cho thấy hai tệp trong mỗi cặp đều khác nhau về byte. Các phiên bản nén lại của cùng ảnh gốc cũng có thể có mã SHA-256 khác nhau.

## Cách chọn và cách đọc

Hai ví dụ được chọn có chủ đích từ các ảnh test có tệp gốc trên máy và tìm được đúng tên tệp train trong nhật ký. Chúng minh họa cả nhóm khớp chặt (Hamming ≤ 2) lẫn nhóm khớp lỏng (3–6). Không thể ngoại suy tỷ lệ cùng ảnh gốc từ mẫu này. Phần mô tả do AI quan sát, chưa có bác sĩ thẩm định hoặc thông tin xác nhận danh tính bệnh nhân.

Mỗi hình đặt ảnh test BRISC bên trái và ảnh train phát hiện Roboflow bên phải. Tên tệp nằm dưới từng ảnh. Nhóm thu phóng giữ nguyên tỷ lệ, thêm nền, nhãn và ghép cặp để hiển thị. Các phép băm dùng JPEG nguồn trước khi ghép.

## BRISC-EVAL-0001 · Khoảng cách 2/64

![BRISC-EVAL-0001, ảnh test bên trái và ảnh train bên phải](doi_chieu_dhash/BRISC-EVAL-0001.png)

Bố cục đầu và hai hốc mắt tương tự. Vùng tròn ở nửa dưới ảnh train có đường viền sáng rõ hơn ở ảnh test.

## BRISC-EVAL-0219 · Khoảng cách 6/64

![BRISC-EVAL-0219, ảnh test bên trái và ảnh train bên phải](doi_chieu_dhash/BRISC-EVAL-0219.png)

Ảnh test thấy rõ hai hốc mắt. Ảnh train thể hiện cấu trúc giữa não ở một mức cắt trông khác. Cặp này minh họa việc ngưỡng dHash rộng có thể gắn cờ ảnh khác nhau về hình thức giải phẫu.

## Cách đối chiếu lại

Tra mã ảnh trong `mri_rows.json` để lấy tên tệp test, sau đó tra cặp `case_id` và `training_path` trong `training_overlap_audit.json` của gói `mri_20261128_030922_255507.zip`. Trên hai JPEG nguồn, chuyển sang ảnh xám, thu về 9 × 8 pixel bằng nội suy bilinear và so độ sáng các cặp pixel ngang liền kề để tạo dHash 64 bit. Đếm số bit khác nhau và so SHA-256 của toàn bộ byte từng tệp. Cả hai kết quả khớp với `hamming` và `exact_bytes` trong audit. [Mã kiểm trùng](../../../notebooks/brisc424_mri/evaluation_core.py)

<details><summary>Tên bốn tệp nguồn và SHA-256 để tái kiểm</summary>


**BRISC-EVAL-0001**

- Test: `brisc2025_test_00002_gl_ax_t1.jpg` · SHA-256 `5b4e4a0f482cb68955c340205d475f25c3a30718bd3b48925cf8ca8858e3d31e`
- Train: `glioma-266-_jpg.rf.45c650fae4791b55f2cb39aef0943f23.jpg` · SHA-256 `3a7135cff8beda7509fbd517983e4e55b24b81d40bd7b8210c4756bc27543c37`

**BRISC-EVAL-0219**

- Test: `brisc2025_test_00701_pi_ax_t1.jpg` · SHA-256 `97a04c2e1d1994e8a0bd27662e357f3fa3ec7fd847e0f0773f7ef013abe7e167`
- Train: `glioma-106-_jpg.rf.428f2ee4570c78a7bd98731e514dad31.jpg` · SHA-256 `749b02f2b487d86f2830e05e4b93f0592c43a87b1749fdd9361de14797c1201f`

</details>

## Nguồn và quyền sử dụng

- Ảnh test: BRISC Dataset, Amirreza Fateh và cộng sự. Bản công bố dữ liệu ghi CC BY 4.0. [BRISC 2025 trên Mendeley Data](https://data.mendeley.com/datasets/c7dj4pwhcv/3) · [Bài báo mô tả bộ dữ liệu](https://doi.org/10.1038/s41597-026-06753-y)
- Ảnh train: Brain-Tumor-Detection-test2 v2, workspace test-4wqc7 trên Roboflow Universe. Tệp `README.dataset.txt` đi kèm bản xuất ghi CC BY 4.0. [Nguồn ảnh train](https://universe.roboflow.com/test-4wqc7/brain-tumor-detection-test2/dataset/2) · [Điều khoản CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
