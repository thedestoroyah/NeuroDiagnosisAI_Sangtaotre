# Đề giả để tập thử (không phải đề thật)

Mục đích: đo độ trễ thật của vòng spec, plan, push, pull, thực thi, review. Không cần làm xong hết đề giả; làm đến khi đã thấy rõ chỗ nào tắc.

## Cách tập

1. Tạo nhánh tập, **không merge vào `main`**: `git switch -c drill/de-gia` rồi push lên GitHub. Ba người dùng nhánh con của nhánh này. Tập xong xóa nhánh.
2. Đặt đồng hồ 2 giờ. Đạt đóng vai điều phối đúng như ngày thi, dùng `00_prompt_dieu_phoi.md`.
3. Ghi lại giờ cho mỗi mốc:

| Mốc | Giờ |
|---|---|
| Có đề | |
| Spec xong | |
| Plan v1 đã push | |
| Đăng pull được và bắt đầu | |
| An pull được và bắt đầu | |
| Task đầu của Đăng xong, đã push | |
| Task đầu của An xong, đã push | |
| Đạt review xong và merge lần đầu | |
| Có xung đột git lần đầu (nếu có), ở file nào | |
| Hạn mức agent của mỗi người đã dùng bao nhiêu | |

4. Sau tập, ghi 5 dòng: chỗ tắc lớn nhất, chỗ mất thời gian bất ngờ, plan thiếu gì khiến agent làm sai, prompt cần sửa gì, nên đổi gì trong khung giờ.

## Đề giả

> **Bối cảnh:** Ban tổ chức nhận xét hệ thống xử lý chưa tốt ca "không phát hiện u" và còn để lộ đường sống còn của mô hình cũ. Nhóm cần cải tiến sản phẩm theo ba yêu cầu sau.
>
> 1. Ca MRI "không phát hiện u" phải qua bước **bác sĩ xác nhận kết quả âm tính**. Hệ thống ghi lại ai xác nhận, lúc nào, kèm ghi chú (có thể để trống). Trạng thái "đã xác nhận" hiển thị ở giao diện kết quả và phải được phản ánh trong bản PDF (trước khi xác nhận PDF ghi "CHƯA CÓ KẾT LUẬN"; sau khi xác nhận ghi rõ "Âm tính, đã được bác sĩ xác nhận" kèm tên và thời điểm).
> 2. Trang danh sách bệnh nhân (`/patients`) phải có bộ lọc **"Chờ bác sĩ xác nhận"**, chỉ hiện các bệnh nhân có ca "không phát hiện u" chưa được xác nhận, kèm số lượng trên nhãn bộ lọc.
> 3. Endpoint `GET /analytics/survival/{patient_id}` không được trả đường sống còn của mô hình v1 cho ảnh chưa chạy lại. Phải trả phản hồi rõ ràng rằng chưa có đường sống còn hiệu chuẩn, kèm lý do, và có test chứng minh.
>
> Thời gian: 2 giờ cho buổi tập (thay cho 6 giờ).

## Các bẫy cố ý (để kiểm tra plan có tránh được không)

- Cả ba yêu cầu đều chạm `backend/routers/analysis.py` (endpoint xác nhận, PDF, survival). Nếu plan giao hai người cùng sửa file này thì sẽ xung đột. Điều phối giỏi sẽ gom về một người hoặc tách router mới.
- Yêu cầu 1 cần bảng hoặc cột mới. Mọi bảng hoặc cột mới phải thêm vào `models.py` và vào danh sách `migrations` trong `backend/database.py`. `models.py`, `schemas.py`, `database.py` là file dùng chung, chỉ Đạt sửa.
- Yêu cầu 2 phụ thuộc yêu cầu 1 (cần biết một ca đã xác nhận hay chưa) và có thể cần `backend/routers/records.py` (danh sách bệnh nhân, ~1150 dòng) cùng `frontend/src/app/(dashboard)/patients/page.tsx`. Hợp đồng giao diện (tên trường báo "đã xác nhận" trong dữ liệu danh sách) phải chốt trước khi hai người làm song song.
- Yêu cầu 1 cần thêm nút xác nhận ở `frontend/src/components/ai/MriResultCard.tsx` (gần 950 dòng). Plan phải giao file này cho đúng một người.
- Yêu cầu 3 cần test chứng minh. Plan phải ghi lệnh nghiệm thu cụ thể.
- Quy tắc an toàn không được phá: MRI hỏng vẫn phải là thẻ đỏ và PDF trả 409; ca âm tính chưa xác nhận vẫn là thẻ vàng.

## Chấm buổi tập

- Plan có chỗ nào hai người cùng sửa một file không?
- Hợp đồng giao diện có đủ tên trường để hai bên khớp mà không phải hỏi lại?
- Mỗi task có lệnh nghiệm thu chạy được không?
- Task đầu của mỗi người có làm ngay được không?
- Agent của hai bạn có phải đi dò cả repo không (xem lượng token đã dùng)?
- Từ lúc có đề đến lúc hai bạn bắt đầu code mất bao lâu? Mục tiêu: dưới 45 phút.
