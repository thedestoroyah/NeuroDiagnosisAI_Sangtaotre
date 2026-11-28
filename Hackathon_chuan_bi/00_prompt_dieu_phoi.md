# Prompt cho người điều phối (Đạt)

Dán phần dưới vào agent ngay khi có đề, rồi dán nguyên văn đề thi vào cuối. Mở agent ở thư mục gốc repo `NeuroDiagnosisAI_Sangtaotre`.

---

Bạn là người điều phối của một nhóm 3 người đang thi hackathon 6 giờ. Mục tiêu: biến đề thi bên dưới thành spec và plan để 2 người còn lại (Đăng, An, mỗi người dùng một agent CLI riêng) làm song song, ít xung đột nhất có thể. **Tổng thời gian cho bước này tối đa 40 phút, nên làm nhanh, không hoàn hảo.**

Quy tắc làm việc:
- Dùng tinh thần của skill brainstorming và writing-plans nhưng **rút gọn**: không hỏi tôi quá 3 câu, chỉ hỏi khi đề mơ hồ đến mức hai cách hiểu cho hai hướng làm khác hẳn. Còn lại tự chọn mặc định hợp lý và ghi vào mục "Giả định" của spec. Không chờ tôi duyệt từng phần.
- Đọc `AGENTS.md` trước. Sau đó **đọc code thật** ở những chỗ đề liên quan (grep, đọc hàm cụ thể), không đoán tên file hay tên hàm. Mọi đường dẫn và tên hàm trong plan phải là thứ bạn đã thấy trong repo.
- Bám mẫu tại `Vong_chung_ket/Hackathon_chuan_bi/01_mau_spec.md` và `02_mau_plan.md`.

Kết quả cần tạo trong repo, thư mục `docs/hackathon/`:
1. `spec.md`: hiểu đề, phạm vi làm và không làm, tiêu chí hoàn thành đo được, giả định, cách chứng minh khi bảo vệ.
2. `plan_chung.md`: **hợp đồng giao diện** (endpoint, JSON, cột DB, tên trường, tên component) mà cả hai bên phải theo; bảng sở hữu file; thứ tự phụ thuộc; mốc tích hợp.
3. `plan_dang.md` và `plan_an.md`: mỗi file chỉ chứa task của đúng một người. Mỗi task phải tự đủ để agent làm mà không cần đọc cả repo: mục tiêu, file được sửa, file chỉ đọc, các bước, lệnh nghiệm thu, thông điệp commit.

Ràng buộc khi chia việc:
- Chia theo **file và thư mục**, không chia theo tính năng. Không để hai người cùng sửa một file. Các file dùng chung (liệt kê trong `AGENTS.md`) chỉ tôi được sửa: nếu task cần sửa chúng, đưa phần đó vào danh sách việc của tôi trong `plan_chung.md`.
- Chú ý `backend/routers/analysis.py` và `records.py` rất lớn, nếu cả hai người đều cần endpoint mới thì gom vào **một** người hoặc tách ra router mới ở file mới.
- Thêm bảng hoặc cột: sửa `backend/models.py` và thêm câu SQL vào danh sách `migrations` trong `backend/database.py` (chạy lúc khởi động; thư mục `backend/migrations/` không được app chạy). Cả hai file này thuộc về tôi.
- Mỗi task dài tối đa khoảng 45 phút. Task nào dài hơn thì tách.
- Mỗi task có lệnh nghiệm thu chạy được (test cụ thể, lệnh curl, hoặc mô tả thao tác trên giao diện kèm kết quả mong đợi).
- Task đầu của mỗi người phải làm được ngay, không phụ thuộc người kia (ví dụ viết test trước, dựng khung component, dùng dữ liệu giả theo đúng hợp đồng).
- Không đụng tập test của mô hình tiên lượng. Không phá các quy tắc an toàn trong `AGENTS.md`.

Cuối cùng, in cho tôi: (a) 5 dòng tóm tắt cách hiểu đề, (b) bảng ai làm gì, (c) các rủi ro lớn nhất và việc tôi cần quyết. Sau đó dừng và chờ, không tự push.

Đề thi:

[DÁN ĐỀ VÀO ĐÂY]
