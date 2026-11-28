# Mẫu plan

Plan gồm 3 file trong `docs/hackathon/` của repo. Mỗi người chỉ đọc `plan_chung.md` và file của mình để tiết kiệm token.

---

## A. `plan_chung.md`

### A1. Hợp đồng giao diện

Mọi thứ hai bên phải thống nhất. Ghi **chính xác** đến từng tên trường. Nếu sai một chữ là hai bên không khớp nhau.

**API**

| Phương thức, đường dẫn | Request | Response | Mã lỗi |
|---|---|---|---|
| `POST /...` | `{ "field": "kiểu" }` | `{ "field": "kiểu" }` | 400, 404, 409... |

**Cột hoặc bảng DB mới** (chỉ Đạt thêm; ghi rõ tên bảng, tên cột, kiểu, có null không):

**Tên component, hook, hàm dùng chung giữa hai phía:**

### A2. Bảng sở hữu file

| Người | Được sửa | Chỉ đọc |
|---|---|---|
| Đạt | `main.py`, `models.py`, `schemas.py`, `database.py` (danh sách `migrations`), `api.ts`, `docker-compose*`, `README.md`, tích hợp | |
| Đăng | | |
| An | | |

Quy tắc: một file chỉ thuộc **một** người. File nào không có trong bảng thì không ai sửa.

### A3. Thứ tự và phụ thuộc

- Đạt xong phần hợp đồng (schema, migration, route rỗng trả dữ liệu giả đúng hợp đồng) trước mốc `T+__`.
- Trước mốc đó, Đăng và An làm các task không phụ thuộc (đánh dấu **[độc lập]**).
- Sau mốc, task phụ thuộc mở khóa.

### A4. Mốc tích hợp

| Mốc | Giờ | Ai làm | Điều kiện qua mốc |
|---|---|---|---|
| Hợp đồng sẵn sàng | T+__ | Đạt | route giả chạy được |
| Tích hợp 1 | T+__ | Đạt | các nhánh đã merge, test chạy |
| Đóng băng code | T+__ | | không thêm tính năng |

### A5. Lệnh nghiệm thu toàn cục

```bash
# test, tsc, kiểm tra hồi quy cho các quy tắc an toàn
```

---

## B. `plan_<tên>.md` (mỗi người một file)

Đầu file ghi: **Bạn là <tên>. Đọc `AGENTS.md`, `plan_chung.md` và file này. Chỉ sửa những file được liệt kê trong từng task.**

### Task 1 (độc lập): <tên>

- **Mục tiêu:** một câu.
- **File được sửa:** đường dẫn đầy đủ.
- **File chỉ đọc (để hiểu):** đường dẫn đầy đủ, nói rõ đọc hàm nào.
- **Các bước:**
  1. ...
  2. ...
- **Nghiệm thu:** lệnh chạy được và kết quả mong đợi, hoặc thao tác trên giao diện và điều phải thấy.
- **Commit:** `feat: ...`
- **Ước lượng:** __ phút. Nếu quá 1,5 lần mà chưa xong, dừng và ghi vào `status_<tên>.md`.

### Task 2 (cần hợp đồng của Đạt xong): <tên>

(cùng cấu trúc)

---

## Quy tắc khi viết plan

- Đường dẫn và tên hàm phải là thứ đã thấy trong repo, không đoán.
- Mỗi task đủ để agent làm mà không cần đọc cả repo.
- Mỗi task có lệnh nghiệm thu chạy được. Không có nghiệm thu thì chưa phải task.
- Task dưới 45 phút. Dài hơn thì tách.
- Task đầu của mỗi người không được chờ người khác.
- Việc đụng file dùng chung hoặc migration luôn về Đạt.
