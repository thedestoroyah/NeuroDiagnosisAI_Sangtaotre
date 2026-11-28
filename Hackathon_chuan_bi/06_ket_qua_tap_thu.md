# Kết quả buổi tập thử (đề giả, 26/11/2026)

Nhánh `drill/de-gia` (chỉ ở máy Đạt, không push) chứa toàn bộ kết quả. Ảnh nghiệm thu ở `anh_buoi_tap/`.

## Đã làm

| Phần | Kết quả |
|---|---|
| Spec + plan chung + plan Đăng + plan An | xong, đã đối chiếu với code thật và sửa 4 chỗ sai |
| Hợp đồng của Đạt (bảng, schema, `database.py`, `main.py`) | xong |
| Đăng D1 đến D5 (test, endpoint, kết quả ảnh + PDF, danh sách bệnh nhân, survival) | xong |
| An A1, A2 (bộ lọc, nút xác nhận) | xong, `tsc` sạch |
| An A3 (ảnh minh chứng) | xong, qua kịch bản Playwright 13/13 |
| Test backend toàn bộ | 131 passed, 4 failed (4 test NeuroBoard hỏng từ trước), 3 skipped (cần dữ liệu `research/`) |

## Số đo

- Từ lúc bắt đầu đến khi xong toàn bộ: khoảng 25 phút máy chạy (21:46 đến 22:12). **Không đại diện cho ngày thi** vì chạy một người, không có độ trễ push, pull, review và chờ nhau.
- Mỗi lần chạy pytest sau khi import ứng dụng mất 1 đến 2 phút trên máy này. Bộ đầy đủ mất khoảng 4,5 phút. Dự trù thời gian chờ test trong khung giờ.
- Chưa đo được: độ trễ vòng ba người, xung đột git thật, hạn mức agent.

## Lỗi và bài học (đã đưa vào AGENTS.md hoặc mẫu)

1. **Migration nằm ở `backend/database.py`**, không phải `backend/migrations/`. Đã sửa trong mẫu và `AGENTS.md`.
2. **Plan viết lần đầu có 4 chỗ sai** so với code (kiểu schema, hai endpoint dựng kết quả, cách test PDF, cách thẻ kết quả gọi API). Phải đối chiếu từng đường dẫn và tên hàm với repo trước khi push plan.
3. **Test đơn vị không bắt được hai lỗi hiện ra khi nhìn PDF thật:** tiêu đề dài đè lên ô "Độ tin cậy" (xem `anh_buoi_tap/4b_...`), và PDF ghi giờ UTC trong khi giao diện ghi giờ địa phương. Phải dành thời gian cuối giờ mở giao diện và PDF thật để nhìn bằng mắt. Đã thêm vào `04_quy_trinh_ngay_thi.md`.
4. **Một lỗi logic tinh vi:** endpoint survival lọc theo `survival_curve_data` nên bỏ qua kết quả v2 mới (không có đường cong) và trả lại đường cong cũ của v1. Cần test "kết quả mới hơn không có đường cong thì không được trả đường cũ".
5. Bản clone mới không có `.venv`; worktree cũng vậy. Chạy test bằng `.venv` của cây chính hoặc trong container với `DATABASE_URL` ghi đè.
6. Trong container, `rm -rf` bị hệ thống chặn. Dùng tên thư mục tạm mới thay vì xóa.
7. D3 và D5 cùng sửa `analysis.py` (một người, đúng kế hoạch) nên hai thay đổi nằm chung một commit. Nếu muốn commit riêng từng task, dùng `git add -p`.

## Ảnh hưởng lên môi trường demo

- Bảng `negative_confirmations` (rỗng) vẫn còn trong DB demo, vô hại. Muốn bỏ: `DROP TABLE negative_confirmations;` trong PostgreSQL.
- Thư mục tạm `/tmp/fecheck_*` trong container frontend, vô hại, mất khi tạo lại container.
- Bản xác nhận thử cho ảnh 11 đã được xóa; ca `DEMO-KHONG-U` đã về trạng thái chờ xác nhận.

## Còn lại

- Chạy buổi tập thật với Đăng và An để đo độ trễ vòng ba người và xung đột git.
- Dọn: `git worktree remove` thư mục `drill_wt` trong scratchpad, rồi `git branch -D drill/de-gia` khi không cần nữa.
