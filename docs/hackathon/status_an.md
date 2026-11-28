# Quốc An · Bàn giao frontend

## A4 · Nghiệm thu với API trên PostgreSQL

Đã kiểm bằng Chromium trên Docker CPU sau khi lấy `main` ở `6365959`. Trang `/evaluation` gọi API có đăng nhập và nhận HTTP 200. Hai khối tiên lượng và đối soát khớp với tệp JSON tương ứng. Bảng tiên lượng hiện bốn mô thức. Bảng đối soát ghi “Cảnh báo” cho 97,55% và “Rút” cho 93,86%. API hiện trả `null` cho MRI đầu-cuối, phân đoạn và kiểm trùng. Khi có các tệp này, cần đối chiếu số MRI thật trước khi chụp bộ ảnh A5.

| Kiểm tra | Kết quả |
|---|---|
| Câu giới hạn trên trang thật và trang mock | Cả hai khớp nguyên văn API và có BRISC 2025. |
| Dòng đối soát đo lại | Với dữ liệu minh họa, hiển thị 87,50% của tập con sạch. Mô phỏng thiếu tập con sạch cho 87,07% của toàn tập; tập con sạch có accuracy bằng 0 cho 0,00%. Khi API thật chưa có MRI, dòng này giữ tham chiếu tệp nguồn. |
| Chấm một sao Finer-CAM trên ảnh demo số 6 rồi mở trang đánh giá | Tổng số lượt tăng 7 → 8 và Finer-CAM tăng 3 → 4. Đã xóa đúng lượt thử ID 8. Sau khi tải lại, API và giao diện trở về tổng 7 và Finer-CAM 3; toàn bộ thống kê API khớp trước khi chấm. |
| Kiểm mã | TypeScript và ESLint hai tệp frontend của A4 đều đạt. |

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

## A2 · Sáu khối minh chứng trên trang đánh giá

**Sẵn sàng cho Tích hợp 1.** Commit tính năng `ddd8577`, thực hiện và kiểm tra khoảng 08:22–08:25 ngày 28/11 trên Docker CPU. Mở [/evaluation?mock=1](http://localhost:3000/evaluation?mock=1) sau khi đăng nhập. Bên dưới kết quả end-to-end là sáu khối về crop ROI, XAI, điểm bác sĩ, kiểm trùng, ablation và đối soát. Mỗi khối có dòng nguồn và chế độ mock có nhãn dữ liệu minh họa.

| Trường hợp nghiệm thu trong Chromium | Kết quả |
|---|---|
| Chế độ mock đầy đủ | Đủ 8 khối. Bảng crop có 3 hàng, XAI 3 phương pháp, kiểm trùng 4 cặp, ablation 4 mô thức, đối soát 6 chỉ số. Hai dòng 97,55% và 93,86% có nhãn “Rút”. Dòng đo lại lấy 87,07% từ chính fixture MRI. |
| Lần lượt đặt `mri_e2e`, `segmentation`, `duplicates`, `prognosis_ablation`, `reconciliation` thành `null` | Đạt cả 5 trường hợp. Playwright thay phản hồi summary bằng JSON theo hợp đồng. Phần thiếu hiện “Chưa có số liệu”, các phần khác vẫn hiển thị. Ví dụ khi thiếu phân đoạn, còn hai hàng XAI theo MRI và đủ 4 cặp kiểm trùng. |
| Trường hợp biên | 0 lượt bác sĩ hiện hướng dẫn chấm; Dice sau lọc bị thiếu và tỷ lệ có mẫu số 0 hiện “—”. Kiểm cả Δ âm, dương và hai cận có dấu trên cùng thang C-index. |
| Màn hình 400 px | Sáu bảng cuộn ngang trong khung riêng, toàn trang vừa chiều rộng. |
| Kiểm mã và hồi quy A1 | TypeScript, ESLint phần evaluation và smoke A1 đạt. Luồng từ menu qua nút **Xem dữ liệu minh họa** vẫn mở đúng bảng. |

[Ảnh bảng XAI](anh/A2-xai-mock.png) · [Ảnh bảng đối soát](anh/A2-doi-soat-mock.png). Phần xác nhận giá trị thực tế từ backend thuộc A4. A3 tiếp tục với thao tác chấm riêng từng phương pháp trên thẻ MRI.

## A3 · Chấm từng phương pháp XAI trên thẻ MRI

Commit tính năng `440b088` trên nhánh `an/eval-ui`. Để kiểm lại trên Docker CPU, đăng nhập, mở [kết quả MRI của UCSF-003, ảnh số 6](http://localhost:3000/results/1?imageId=6), rồi cuộn đến **MRI Core XAI**. Ngay dưới ba bản đồ là các hàng chấm ODAM, Seg-Eigen-CAM và Finer-CAM. Khối chấm cũ phụ thuộc vào bản đồ Grad-CAM và điểm tiên lượng nên từng bị ẩn trên ca demo.

| Thao tác trên Chromium | Kết quả nghiệm thu |
|---|---|
| Bấm liên tiếp hai lần vào sao thứ 4 của Finer-CAM | Đúng một POST đến `/records/analysis/image/6/validate`. Body `{"rating":4,"heatmap_method":"finer_cam"}`, HTTP 200. Chỉ Finer-CAM hiện “Đã ghi nhận”. PostgreSQL local có đúng một bản ghi sau smoke, ID 1. [Ảnh sau khi chấm](anh/A3-xai-demo.png) |
| Mô phỏng HTTP 500 khi chấm ODAM, bấm thử lại, rồi chấm Seg-Eigen-CAM | Trạng thái lỗi và thử lại hiển thị ngay trong hàng ODAM. Hai phương pháp gửi đúng khóa `odam` và `seg_eigen_cam`. Điểm Finer-CAM vẫn là 4. Các phản hồi trong phép kiểm này được mô phỏng để tránh ghi thêm điểm vào DB. |
| Mở ca DEMO-KHONG-U và DEMO-MRI-LOI | Ca đầu hiện thẻ vàng yêu cầu bác sĩ xác nhận, ca sau hiện thẻ đỏ MRI không đọc được. Cả hai đều ẩn phần chấm sao. |
| Kiểm kiểu frontend | `npx tsc --noEmit` đạt trong container frontend. |

Điểm 4/5 do kiểm thử tự động tạo trên dữ liệu demo. Khi nghiệm thu A4 hoặc lập báo cáo lâm sàng, cần tách lượt smoke này khỏi các đánh giá thực sự của bác sĩ. Backend hiện lưu từng lượt gửi, còn các sao trên thẻ phản ánh thao tác trong lần mở ảnh hiện tại.
