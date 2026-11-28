# "ROI lệch" trong lần đo BRISC424 là lỗi của YOLO hay do cách đặt hộp nhãn?

> Quan sát bằng mắt do **Claude (AI) thực hiện**, không phải bác sĩ hay chuyên gia hình ảnh. Kết luận cần Đạt xem lại ảnh trước khi dùng khi bảo vệ.

## Câu hỏi

Lần đo (`backend/evaluation/results/mri_e2e_summary.json`) báo 62/290 ca phát hiện được có ROI lệch (IoU < 0,5 với hộp nhãn), chiếm 21,38%. Hộp nhãn BRISC là hộp bao toàn bộ mặt nạ nhị phân hóa, không phải hộp do người vẽ riêng, nên IoU thấp có thể phản ánh cách đặt hộp chứ chưa chắc là YOLO định vị sai.

## Phương pháp

- Phân loại cả 62 ca theo quan hệ hai hộp bằng `backend/scripts/analyze_roi_boxes.py` (có test `backend/tests/test_roi_box_analysis.py`). Kết quả ở `backend/evaluation/results/roi_box_analysis.json`.
- Xem bằng mắt 16 ca chọn ngẫu nhiên (seed 7): 8 pituitary và 8 glioma, vẽ hộp nhãn (xanh) và hộp YOLO (đỏ) lên ảnh gốc. **Chưa xem nhóm meningioma (5 ca).** Lưới ảnh không đưa vào repo vì giấy phép bộ BRISC chưa được kiểm.

## Kết quả

| Kiểu lệch (62 ca) | Số ca | Ý nghĩa |
|---|---:|---|
| YOLO bao trọn hộp nhãn (to hơn) | 42 | cùng một khối u, chỉ khác độ rộng hộp |
| YOLO nằm gọn trong hộp nhãn (nhỏ hơn) | 4 | hộp YOLO chỉ phủ một phần vùng nhãn |
| Chồng lấn một phần | 7 | |
| **Không chồng lấn (hộp YOLO ở vùng khác)** | **9** | định vị sai thật |

Theo lớp:

| Lớp | Ca lệch | Bao trọn | Trong hộp nhãn | Một phần | Không chồng lấn |
|---|---:|---:|---:|---:|---:|
| Pituitary | 39 | **37** | 0 | 2 | 0 |
| Glioma | 18 | 3 | 4 | 4 | **7** |
| Meningioma | 5 | 2 | 0 | 1 | 2 |

**Pituitary.** 37/39 ca hộp YOLO bao ≥ 90% hộp nhãn; diện tích hộp YOLO lớn gấp trung vị 2,53 lần hộp nhãn. Trong 8 ca xem bằng mắt, cả 8 hộp đỏ đều ôm đúng khối u đã được nhãn xanh đánh dấu, chỉ rộng hơn. Khối u tuyến yên nhỏ nên một hộp rộng hơn vài pixel mỗi phía là đủ kéo IoU xuống dưới 0,5. Đây là lệch quy ước đặt hộp, **không** phải định vị sai.

**Glioma.** Khác hẳn. Trong 8 ca xem, 3 ca (0093, 0109, 0063) hộp YOLO nằm ở vùng khác hẳn, hai trong số đó rơi đúng vào vùng yên; 3 ca (0008, 0051, 0038) hộp YOLO nằm bên trong hộp nhãn rất lớn của khối u lan rộng; 1 ca chồng lấn một phần (0025); 1 ca hộp YOLO to hơn hộp nhãn quanh cùng một khối (0013). Với glioma, một phần ROI lệch là **lỗi định vị thật** của YOLO (7/18 không chồng lấn).

**Phân loại không bị ảnh hưởng nhiều:** 52/62 ca ROI lệch vẫn được phân loại đúng lớp.

## Độ nhạy của số end-to-end theo tiêu chí ROI

| | Số ảnh có u | Theo tiêu chí đã khóa (IoU ≥ 0,5) | Bỏ điều kiện IoU (phát hiện được và phân loại đúng) |
|---|---:|---:|---:|
| Tập chính (không cờ trùng) | 107 | 72 (67,29%) | 88 (82,24%) |
| Cả 424 ảnh | 326 | 208 (63,80%) | 260 (79,75%) |

**Số chính thức vẫn là 67,29%.** Tiêu chí IoU ≥ 0,5 được khóa trước khi chạy; thay tiêu chí sau khi đã thấy kết quả để có số đẹp hơn là chỉnh số theo ý muốn. Cột bên phải chỉ là phân tích độ nhạy, phải ghi rõ là như vậy.

## Kết luận dùng được khi bảo vệ

1. "ROI lệch 21%" **phóng đại** lỗi định vị của YOLO: 42/62 ca là hộp to hơn nhưng bao trọn khối u; chỉ 9/62 ca (khoảng 3% trong 290 ca phát hiện) rơi vào vùng khác hẳn, tập trung ở glioma.
2. Số end-to-end chịu ảnh hưởng mạnh của việc chọn ngưỡng IoU và của cách đặt hộp nhãn. Nói cả hai số, nhấn mạnh số đã khóa là 67,29%.
3. Không đổi cách cắt ROI trong sản phẩm (xem `roi_impact.json`: chênh lệch giữa YOLO nguyên và YOLO+15% có khoảng tin cậy chứa 0).

## Giới hạn

- Quan sát bằng mắt của AI trên 16/62 ca, không phải chuyên gia; chưa xem nhóm meningioma.
- Giả thuyết chưa kiểm: YOLO được huấn luyện trên hộp Roboflow rộng hơn hộp bao mặt nạ chặt của BRISC, nên hộp dự đoán có xu hướng to hơn.
- Hộp nhãn suy ra từ mặt nạ nhị phân hóa ngưỡng 128/255, đơn vị là ảnh chứ không phải bệnh nhân.
