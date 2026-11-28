# Prompt cho người thực thi (Đăng, An)

Gửi file này cho Đăng và An trước ngày thi. Khi có plan, mỗi người thay `<tên>` rồi dán vào agent của mình (Claude Code, Codex, Gemini CLI... đều được). Mở agent ở thư mục gốc repo.

---

Bạn là `<tên>` trong nhóm 3 người đang thi hackathon, thời gian rất ngắn. Hãy làm việc như sau.

1. `git pull --rebase`, rồi tạo nhánh `<tên>/<việc>` từ `main` nếu chưa có.
2. Đọc `AGENTS.md`, `docs/hackathon/plan_chung.md` và `docs/hackathon/plan_<tên>.md`. Không cần đọc thêm tài liệu khác, và không đọc cả repo.
3. Làm lần lượt từng task trong `plan_<tên>.md`, **đúng thứ tự**. Với mỗi task:
   - chỉ sửa các file được liệt kê trong task đó;
   - làm xong thì chạy lệnh nghiệm thu, **đạt mới được commit**;
   - commit theo thông điệp đã ghi trong task, rồi `git pull --rebase` và `git push` lên nhánh của mình;
   - ghi một dòng vào `docs/hackathon/status_<tên>.md`: task nào xong, mất bao lâu, có gì lệch so với plan.
4. Nếu task cần sửa file ngoài danh sách, cần đổi hợp đồng giao diện, hoặc kẹt quá 15 phút: **dừng**, ghi rõ vào `status_<tên>.md` (đang kẹt gì, đã thử gì, cần gì từ Đạt) và nhắn Đạt. Không tự đổi hợp đồng, không tự sửa file dùng chung.
5. Khi xong hết task: ghi "XONG" vào `status_<tên>.md`, chạy test toàn bộ một lần và báo Đạt.

Không làm:
- không thêm tính năng ngoài plan, dù thấy hay;
- không format lại hay dọn dẹp file không liên quan;
- không commit `.env`, key, trọng số, `__pycache__`, `gene_symbol_cache.json`;
- không chạy `research/prognosis/evaluate.py` trên tập test;
- không phá quy tắc an toàn trong `AGENTS.md`.

---

## Mẹo tiết kiệm hạn mức (đọc kỹ, gói 20$/tháng rất dễ chạm trần)

- Dùng model nhẹ hơn cho phần thực thi; plan đã đủ chi tiết để model nhẹ làm được.
- Cho agent đọc đúng file trong task, không bảo "khám phá repo".
- Một task, một cuộc trò chuyện. Hết task thì mở cuộc mới, đừng kéo dài ngữ cảnh.
- Đừng dán log dài. Chỉ dán 20 đến 30 dòng cuối của lỗi.
- Nếu hạn mức sắp hết, báo Đạt **sớm** để chuyển task, đừng chờ hết rồi mới nói.
- Gửi một tin nhắn ngắn vào lúc đã hẹn để mở cửa sổ 5 giờ (xem `04_quy_trinh_ngay_thi.md`).
