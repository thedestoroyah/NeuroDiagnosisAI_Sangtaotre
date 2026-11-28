# Quy trình ngày thi (28/11/2026, bắt đầu 7h30, 6 giờ)

## Hạn mức: mở cửa sổ 5 giờ đúng giờ

Cả ba người gửi **một tin nhắn ngắn, vô hại** (ví dụ "ok") vào agent của mình lúc **5h30**. Cửa sổ 5 giờ tính từ đó nên reset lúc **10h30**, tức sau 3 giờ thi, và cửa sổ thứ hai (10h30 đến 15h30) phủ hết phần còn lại. Từ lúc gửi tin đến 7h30, **không dùng agent cho việc khác**.

Đêm 27/11, mở trang xem mức dùng và xác nhận giờ reset hiển thị đúng như tính. Credit 10$ của Đạt là phương án cuối, nhớ thử chuyển sang dùng nó trước ngày thi.

## Khung giờ

| Giờ | Việc | Ai |
|---|---|---|
| 7:30 | Nhận đề. Cả ba đọc đề. Đăng, An pull `main`, chạy docker, chạy test để chắc môi trường tốt | Cả ba |
| 7:35 | Đạt dán `00_prompt_dieu_phoi.md` + đề, đọc kết quả, chốt spec | Đạt |
| ~8:10 | **Push plan v1** (`docs/hackathon/`). Đăng, An pull và bắt đầu | Đạt |
| 8:10 – 10:30 | Vòng thực thi 1. Đạt làm phần dùng chung, rồi review nhánh của hai bạn | Cả ba |
| 10:30 | Hạn mức reset. Mốc tích hợp 1 | Đạt merge |
| 10:30 – 12:00 | Vòng thực thi 2, sửa các chỗ lệch | Cả ba |
| 12:00 | **Đóng băng code.** Chỉ sửa lỗi, không thêm tính năng | |
| 12:00 – 13:00 | Chạy toàn bộ từ trạng thái sạch, **mở giao diện và PDF thật để nhìn bằng mắt** (test đơn vị không bắt được lỗi bố cục, múi giờ), chụp ảnh, ghi lại số liệu, soạn trang "đã đổi gì, vì sao, bằng chứng" | Đạt + một người |
| 13:00 – 13:30 | Tập kịch bản demo, soạn câu trả lời cho điểm yếu còn lại, nộp theo yêu cầu của ban tổ chức | Cả ba |

Khung này sẽ đổi khi biết nội dung nộp cuối giờ và thời lượng thuyết trình. Nếu thuyết trình ngay sau khi hết giờ thì dồn việc chuẩn bị lên sớm hơn, mốc đóng băng lùi lại 30 phút.

## Vai trò

- **Đạt:** điều phối, file dùng chung, migration, review, merge, tích hợp, kịch bản trình diễn.
- **Đăng:** backend: router, logic nghiệp vụ, PDF, test. Nếu đề thiên về AI thì nhận luôn phần mô hình và đánh giá.
- **An:** frontend: trang, thẻ kết quả, ảnh chụp minh chứng; cuối giờ phụ Đạt dựng kịch bản demo.
- Hai vai trò đổi được cho nhau theo đề. Đạt chốt lại trong `plan_chung.md`, quyết định theo file chứ không theo người.

## Quy tắc nhịp làm việc

- Kênh nói chuyện trực tiếp (gọi thoại hoặc ngồi cạnh nhau) song song với git. Lỗi nóng thì nói, đừng chờ review qua git.
- Mỗi 45 đến 60 phút đồng bộ 2 phút: xong gì, kẹt gì, hạn mức còn bao nhiêu.
- Ai kẹt quá 15 phút thì báo ngay.
- Đạt merge, hai bạn không merge vào `main`.
- Ai sắp hết hạn mức thì báo sớm; Đạt chuyển task theo bảng sở hữu file.

## Việc phải xong **trước** ngày thi

- [ ] Đã gỡ `.pyc` khỏi git, có `AGENTS.md` (commit ở repo, Đạt push)
- [ ] Đăng và An đã có quyền ghi vào repo, đã thử push một nhánh thật
- [ ] Trọng số có trên cả ba máy ở `backend/ai_core/weights/` và kích thước đúng (không phải file con trỏ LFS vài trăm byte)
- [ ] Docker local chạy được từ máy tắt hẳn trên cả ba máy, đăng nhập được, mở được 4 ca demo
- [ ] Đã chạy được DenseNet121 ImageNet ít nhất một lần (cache sẵn, không phụ thuộc mạng lúc thi)
- [ ] Test pass trên cả ba máy (trừ 4 test NeuroBoard hỏng từ trước)
- [ ] Hotspot di động đã thử, sạc, ổ cắm điện, dây mạng nếu có
- [ ] Đã xem mức dùng agent và giờ reset của cả ba người
- [ ] Đã chạy thử một đề giả (`05_de_gia_tap_thu.md`) và biết mất bao lâu cho mỗi bước
- [ ] Đã hỏi ban tổ chức: nộp gì cuối giờ, thuyết trình bao lâu, có máy chiếu và ổ điện không

## Sáng 28/11, trước 7h30

- [ ] Sạc đầy, cắm sạc, bật hotspot dự phòng
- [ ] `git pull` ở cả ba máy, `docker compose ... up -d`, đăng nhập thử
- [ ] Mở sẵn trang giờ reset hạn mức
- [ ] Gửi tin nhắn mở cửa sổ lúc 5h30 (nhớ đặt báo thức)
