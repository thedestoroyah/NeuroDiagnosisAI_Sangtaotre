# A10 · Bàn giao lỗi PDF cho Đạt

Kiểm ngày 28/11/2026 trên Docker CPU, backend từ `87cae41`. Đã gọi `GET /records/analysis/image/{image_id}/report` bằng phiên đăng nhập và mở các trang PDF đã render. Chromium dùng múi giờ `Asia/Ho_Chi_Minh`. PDF lưu nội dung dưới dạng ảnh nên phần chữ được kiểm bằng mắt.

| Ca demo | Phản hồi | Kết quả |
|---|---|---|
| UCSF-003, ảnh 6 | HTTP 200, PDF 5 trang | Trang 1 ghi Pituitary tumor, độ tin cậy phân loại 95,70% và phát hiện 87,71%. Ba nhãn nằm trong các cột riêng. [Trang 1](09_pdf_tumor_case.png) |
| DEMO-KHONG-U, ảnh 11 | HTTP 200, PDF 2 trang | Trang 1 có nguyên cụm **CHƯA CÓ KẾT LUẬN** và yêu cầu bác sĩ xác nhận. Tiêu đề “Không phát hiện khối u” và cột “Độ tin cậy” đọc được trọn vẹn. [Trang 1](A10_pdf_negative.png) |
| DEMO-MRI-LOI, ảnh 10 | HTTP 409, application/json | Backend từ chối xuất, trả “Không đọc được MRI – chưa có kết luận, không xuất báo cáo. Hãy kiểm tra và tải lại dữ liệu.” Phản hồi không có nội dung PDF. [Thẻ đỏ trên web](08_red_card_unreadable.png) |

## Lỗi cần xử lý

1. **Giờ PDF và UI không khớp.** Ảnh 11 ghi **15:32 ngày 20/11/2026** trên PDF và **22:32 cùng ngày** ở “Kết quả AI mới nhất”. Ảnh 6 ghi **01:31 ngày 28/11/2026** trên PDF và **21:26 ngày 02/10/2026** trên giao diện. Backend lấy `best_task.updated_at` rồi gọi `strftime` trực tiếp, còn UI lấy `latestAnalysis.created_at` và hiển thị giờ địa phương. Đề nghị thống nhất sự kiện cần hiển thị và chuyển UTC sang GMT+7 trước khi in. [Giờ UI ảnh 11](A10_time_negative.png) · [Giờ UI ảnh 6](A10_time_tumor.png)
2. **Trang 4 ca có u bị cắt phần cuối giải thích lâm sàng.** Dòng về biểu hiện gene chạm đáy trang, phần tiếp theo bị cắt. Trang 5 bắt đầu một mục khác. Cần chia đoạn theo chiều cao còn lại hoặc tiếp tục phần giải thích trên trang kế. [Trang 4](A10_pdf_tumor_page4.png)
3. **Ảnh minh họa ca không u bị cắt chữ.** Trong ô “Vùng Khối U Phát Hiện (BBox)”, dòng tiếng Anh màu vàng dừng ở “No tumor det…” tại biên phải của chính ảnh. Cần kiểm kích thước ảnh nguồn và vị trí vẽ nhãn. Các đoạn chữ chính của trang 1 nằm trong lề. [Ảnh chứa nhãn bị cắt](A10_pdf_negative.png)

Hai quy tắc an toàn cho ca âm tính và MRI không đọc được đều đạt trên các ca demo này. Tiêu chí giờ và bố cục toàn báo cáo còn mở để Đạt xử lý trước nghiệm thu A5.

## Kiểm lại sau khi sửa T4

Với ca UCSF-003 (ảnh 6), GET report trả 200. Trang 4 kết thúc trọn mục trọng số Attention. Trang 5 tiếp tục giải thích WSI, RNA, dữ liệu lâm sàng và hiển thị đủ câu cuối giao quyết định điều trị cho bác sĩ. Đã mở cả hai trang sau khi render bằng pdftoppm. [Trang 4](T4_UCSF003_page4.png) · [Trang tiếp theo](T4_UCSF003_page5.png)

DEMO-KHONG-U (ảnh 11) trả PDF 200, trang 1 ghi “CHƯA CÓ KẾT LUẬN”, ngày tạo hiện 22:32 (GMT+7) và căn phải. DEMO-MRI-LOI (ảnh 10) trả 409. Hai bộ test PDF tiên lượng và múi giờ đạt 10/10 với SQLite. Nhãn vàng bị cắt trên ảnh âm tính đã được vẽ trong `ai_core/architectures/yolo_net.py::_draw_no_detection` trước khi ghép vào PDF. Lỗi ảnh nguồn này còn mở.
