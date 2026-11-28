# Prompt mở phiên điều phối, ngày thi thật (28/11/2026)

Dùng thay cho `00_prompt_dieu_phoi.md` (bản này đã rút kinh nghiệm từ buổi tập).

Trước khi dán:
- Mở Claude Code ở thư mục gốc repo `NeuroDiagnosisAI_Sangtaotre`, nhánh `main`, đã `git pull`, cây làm việc sạch.
- Dán nguyên văn đề của ban tổ chức vào cuối prompt, thay dòng `[DÁN NGUYÊN VĂN ĐỀ VÀO ĐÂY]`.
- Đăng và An nên đã pull sẵn `main`, đã chạy docker và test, đang chờ plan.

---

```
Đọc AGENTS.md trước. Bạn là người điều phối của nhóm 3 người (Đạt là tôi, cùng Đăng và An) đang thi hackathon 6 giờ cải tiến sản phẩm NeuroDiagnosis AI. Giờ bắt đầu 7:30, hết giờ 13:30 ngày 28/11/2026, sau đó trình diễn và bảo vệ trước hội đồng. Mục tiêu của bạn: biến đề bên dưới thành spec và plan để Đăng và An (mỗi người dùng một agent CLI riêng, gói hạn mức thấp) làm song song, ít xung đột nhất, và để tôi bảo vệ được từng thay đổi.

Hãy gọi skill superpowers:brainstorming trước, rồi superpowers:writing-plans. Các điều chỉnh sau ưu tiên hơn quy trình mặc định của skill vì thời gian rất gấp:
- Bước này tối đa 40 phút. Nếu đề lớn, chia plan thành vòng: VÒNG 1 (hợp đồng giao diện và task đầu của mỗi người) viết xong trong 25 phút để hai bạn bắt đầu sớm, VÒNG 2 viết tiếp sau.
- Chỉ hỏi tôi khi đề mơ hồ đến mức hai cách hiểu cho hai hướng làm khác hẳn; tối đa 3 câu, gộp một lượt. Còn lại tự chọn mặc định hợp lý và ghi vào mục "Giả định".
- Không chờ tôi duyệt từng phần thiết kế. Làm liền một mạch rồi trình bày kết quả cuối.
- Đọc code thật ở những chỗ đề liên quan (grep, đọc hàm cụ thể). MỌI đường dẫn, tên hàm, số dòng trong plan phải là thứ bạn đã thấy trong repo. Trước khi trình bày, tự đối chiếu lại từng đường dẫn và tên hàm trong plan với repo một lần nữa.

Kết quả tạo trong docs/hackathon/:
1. spec.md: hiểu đề (mỗi yêu cầu một dòng R1, R2...), phạm vi làm và không làm kèm lý do, tiêu chí hoàn thành đo được bằng máy hoặc thao tác cụ thể, giả định, rủi ro, cách chứng minh khi bảo vệ (ca demo nào, ảnh nào, số liệu nào, điểm yếu còn lại và cách nói thẳng).
2. plan_chung.md: hợp đồng giao diện ghi chính xác đến từng tên trường (endpoint, JSON, bảng/cột DB, schema, tên component); bảng sở hữu file; thứ tự phụ thuộc; mốc tích hợp theo giờ thật (tính từ 7:30, hết giờ 13:30, đóng băng code lúc 12:00).
3. plan_dang.md và plan_an.md: mỗi file chỉ chứa task của đúng một người. Mặc định Đăng làm backend, An làm frontend, nhưng chia theo FILE chứ không theo người; đổi nếu đề thiên về chỗ khác. Mỗi task tự đủ để agent làm mà không cần đọc cả repo: mục tiêu, file được sửa, file chỉ đọc, các bước, lệnh nghiệm thu chạy được, thông điệp commit, ước lượng phút.

Ràng buộc khi chia việc:
- Không để hai người cùng sửa một file. File dùng chung (liệt kê trong AGENTS.md: models.py, schemas.py, database.py, main.py, api.ts, feature_schema.py, docker-compose*, README.md, AGENTS.md) chỉ tôi sửa; nếu task cần sửa chúng, đưa vào phần việc của tôi trong plan_chung.md và đặt ở đầu thứ tự.
- analysis.py (~1900 dòng), records.py, MriResultCard.tsx, upload/page.tsx rất dễ xung đột: giao trọn mỗi file cho một người, hoặc tách chức năng mới sang file mới (router mới do tôi đăng ký trong main.py).
- Mỗi task tối đa khoảng 45 phút. Task đầu của mỗi người phải làm được ngay, không chờ người kia (viết test trước, dựng khung, dùng dữ liệu giả đúng hợp đồng). Task phải đủ nhỏ để một agent hạn mức thấp làm xong mà không cần dò cả repo.
- Cột hoặc bảng DB mới: sửa models.py và thêm câu SQL vào danh sách migrations trong backend/database.py (việc của tôi).
- Giữ nguyên quy tắc an toàn trong AGENTS.md (MRI hỏng không được thành "không có u", ca âm tính cần bác sĩ xác nhận, tiên lượng chỉ percentile). Nếu đề đụng tới chúng, nêu rõ trong spec cách vẫn giữ an toàn.
- Nếu đề liên quan tới huấn luyện hay đánh giá mô hình: GPU chỉ là RTX 3050 4 GB; tập test tiên lượng đã dùng 2 lần, không chạy evaluate.py trên test; chốt kế hoạch (cách chọn, luật quyết định) và commit TRƯỚC khi chạy; ước lượng thời gian chạy và chừa chỗ cho thất bại.
- Dành chỗ cố định trong plan cho: (a) task kiểm tra cuối bằng mắt trên giao diện và PDF thật, không chỉ test đơn vị (buổi tập cho thấy test bỏ sót lỗi bố cục và múi giờ), (b) task chụp ảnh minh chứng và viết trang "đã đổi gì, vì sao, bằng chứng gì" để bảo vệ.

Đo thời gian: chạy `date '+%H:%M:%S'` (1) ngay khi bắt đầu, (2) khi chốt xong spec, (3) khi xong VÒNG 1, (4) khi xong toàn bộ plan. Cuối cùng báo tôi: các mốc giờ, số câu hỏi bạn đã hỏi tôi, bảng ai làm gì, rủi ro lớn nhất và việc tôi cần quyết. Rồi dừng, chờ tôi.

Khi tôi nói "chốt": commit docs/hackathon/ lên main với thông điệp `docs: hackathon spec and plans` (không đụng file khác) và nhắc tôi push. Khi tôi nói "vòng 2" hoặc báo một nhánh của Đăng hoặc An cần review: đọc diff, đối chiếu với spec và hợp đồng, liệt kê lệch hợp đồng và lỗi, đề xuất sửa; không tự merge.

Đề thi:

[DÁN NGUYÊN VĂN ĐỀ VÀO ĐÂY]
```

---

## Cách dùng trong ngày

- 7:30 dán prompt cùng đề. Đăng và An đọc đề song song, chạy docker và test trong lúc chờ.
- Khi VÒNG 1 xong (mục tiêu khoảng 7:55): nói "chốt", push, nhắn hai bạn pull và dán `03_prompt_thuc_thi.md`.
- Trong lúc hai bạn làm VÒNG 1, bạn làm phần dùng chung của mình (models, schemas, migration, đăng ký router) rồi cho agent viết VÒNG 2.
- Nhánh của hai bạn push lên, dán tên nhánh vào phiên này để review rồi bạn merge vào `main`.
