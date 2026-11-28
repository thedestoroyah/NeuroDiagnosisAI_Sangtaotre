# Quốc An · Bàn giao frontend

## A1 · Trang đánh giá lâm sàng

**Đã nghiệm thu trên Docker CPU, ngày 28/11/2026.** Nhánh `an/eval-ui`, commit tính năng `a3709b0`. An thực hiện và kiểm tra từ khoảng 08:11 đến 08:16 (GMT+7).

Đạt có thể đăng nhập bản local, mở [/evaluation?mock=1](http://localhost:3000/evaluation?mock=1) và kiểm tra nhãn **Dữ liệu minh họa** bên cạnh tiêu đề. Bảng đọc số từ ví dụ trong mục 2 của plan chung. Các kết quả đo thật sẽ được đối chiếu ở A4 khi router tổng hợp và các tệp kết quả đã tích hợp. [Ảnh nghiệm thu A1 trên dữ liệu mẫu](anh/A1-evaluation-mock.png)

| Phép kiểm | Kết quả quan sát |
|---|---|
| Mở trang mock sau khi đăng nhập | Banner khớp nguyên văn mục 8 của spec. Hiện 101/116 ảnh có u đúng đầu-cuối (87,07%), KTC 95% 79,73–92,02%, và 25/26 ảnh không u chuyển bác sĩ xác nhận. Chromium ghi nhận 0 request tới endpoint summary. |
| Bảng và điều hướng | Đủ 4 hàng lỗi với mẫu số 116, 26, 111, 107 và 3 hàng theo loại u. Mục đang chọn nằm sau “Báo cáo AI”. Kiểm ở chiều rộng 400 px thấy bảng cuộn trong khung và trang vừa màn hình. |
| Chọn mục Sidebar để mở chế độ API | Backend ở phiên bản nghiệm thu trả 404 cho `GET /evaluation/summary`. Trang hiện **Xem dữ liệu minh họa** và **Thử lại**. Chromium đã kiểm thao tác bấm mở bảng mẫu, thấy nhãn minh họa và đủ bốn hàng lỗi, sau đó quay lại chế độ API bằng nút Back của trình duyệt. |
| Thử lại qua các phản hồi mô phỏng trong Chromium | Ngắt mạng hiện lỗi tải. HTTP 401 hiện thông báo hết phiên, nút thử lại và đăng nhập lại. Thử lại với HTTP 200 có `mri_e2e: null` hiện **Chưa có số liệu**. Cách xử lý 401 này chỉ áp dụng cho request summary. |
| Kiểm kiểu, lint và định dạng số | `npx tsc --noEmit` đạt trong container frontend. ESLint đạt trên trang, các component và client evaluation mới. Kiểm định dạng tỷ lệ, khoảng tin cậy, Δ âm/dương, số 0 và giá trị thiếu đều đạt. |

**Mốc kế tiếp:** A2 bổ sung các khối minh chứng bằng cùng hợp đồng dữ liệu. Đạt có thể review A1 độc lập trên nhánh này.
