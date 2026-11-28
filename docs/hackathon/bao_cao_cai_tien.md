---
title: "NeuroDiagnosis AI: Đánh giá lâm sàng đầu-cuối và thống nhất báo cáo"
subtitle: "Báo cáo cải tiến, Chặng 2 Sáng tạo trẻ, 28/11/2026"
---

> NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. Số liệu trong báo cáo đo trên bộ dữ liệu công khai (Roboflow, BRISC 2025, TCGA/CPTAC/IvyGAP), MRI đo theo ảnh, tiên lượng đo theo bệnh nhân, chưa có thẩm định lâm sàng tiền cứu và chưa có nhãn do bác sĩ xác minh.

**Kết quả chính.** 72/107 (67,29%, KTC 95% 57,94%–75,45%) ảnh có u đạt cả định vị và phân loại trên tập không bị cờ gần trùng.

## 1. Vấn đề và phạm vi

Báo cáo của chặng trước nêu các chỉ số theo từng mô-đun (phát hiện, phân đoạn, phân loại, tiên lượng). Có ba điểm cần làm rõ trước khi đưa sản phẩm vào đánh giá lâm sàng:

1. Chỉ số của từng mô-đun đo trên các tập khác nhau, chưa cho biết sai số tích lũy khi chạy cả dây chuyền.
2. Chỉ số DenseNet169 xuất hiện ở hai giá trị (97,46% và 97,55%) giữa các nguồn.
3. Chưa kiểm tra dữ liệu huấn luyện và dữ liệu kiểm thử có trùng nhau hay không, và chưa đo mô thức nào đóng góp bao nhiêu cho tiên lượng.

Phạm vi cải tiến: đo lại, đối soát và hiển thị minh bạch. Nhóm giữ trọng số chẩn đoán; phần tiên lượng dùng dự đoán ngoài fold để so sánh mô thức.

## 2. Phương pháp đo (khóa trước khi chạy)

| Nội dung | Quy ước |
|---|---|
| Tập đo MRI | BRISC424: 424 ảnh chọn từ BRISC 2025 (seed 42): 116 glioma, 102 meningioma, 108 pituitary, 98 không u. Số chính thức lấy từ tập con đã loại ảnh bị gắn cờ gần trùng; báo thêm toàn bộ 424 ảnh kèm cảnh báo |
| Tập đo phân đoạn | Cùng tập BRISC; so với mặt nạ tham chiếu trong ROI dự đoán và trên toàn ảnh |
| Ngưỡng | YOLO conf 0,25; ROI đúng khi IoU ≥ 0,5; ảnh gần trùng khi khoảng cách Hamming dHash 64 bit ≤ 6 |
| Khoảng tin cậy | Wilson 95% cho tỷ lệ; bootstrap 1000 mẫu (seed 0) cho chênh lệch C-index |
| Tiên lượng | Out-of-fold 5 fold trên train+val (764 ca), cấu hình triển khai v2 (1000 gen, 23 epoch, 5 seed); **không đọc tập test** vì tập này đã dùng 2 lần |

Notebook chạy trên Colab với Python 3.13.16, PyTorch 2.14.1+cu130, thiết bị CUDA và mã nguồn `7a7d800`. Ứng dụng Docker CPU dùng PyTorch 2.5.1. Phiên bản thư viện và thiết bị khác nhau; chưa đo độ tương đồng số học giữa hai môi trường trên toàn tập. Nguồn: `input_provenance.json` và cấu hình ứng dụng.

Các bảng MRI lấy từ `mri_e2e_summary.json`, `duplicates.json`, `segmentation_eval.json` và `roi_impact.json` trong `backend/evaluation/results/`. Bảng đối soát lịch sử lấy từ `metric_reconciliation.json`.

## 3. Đối soát số liệu

| Chỉ số | Tập đo và cách diễn giải |
|---|---|
| DenseNet169 · 97,46% | 115/118 ROI của test Roboflow. Hộp nhãn được nới 15% trước khi phân loại. |
| DenseNet169 · 97,55% | 318/326 ảnh có u của Roboflow valid + test, cắt theo hộp nhãn. Tập valid từng dùng để chọn checkpoint. |
| Đầu-cuối cũ · 93,86% | Rút chỉ số này vì chưa truy được phép đo tương ứng. Giá trị gần nhất trong notebook là Dice khi huấn luyện DynUNet. |
| Dice cũ · 93,91% | Test SegmentationTumor v4. Việc tên ảnh gốc xuất hiện ở train và test làm giảm độ tin cậy của phép đo cũ. |
| Dice cũ · 92,77% | 326 ảnh có u trên Roboflow valid + test. Mặt nạ được đo trong ROI theo nhãn. |

Các dòng lịch sử và nguồn notebook, CSV tương ứng có trong `metric_reconciliation.json`. Kết quả đầu-cuối mới trên BRISC được trình bày ở mục 5.

Hai điều kiện giải thích vì sao 97,46% không phải hiệu năng của sản phẩm:

- Mô hình phân loại được huấn luyện và đo trên ROI cắt theo **hộp nhãn nới 15%**. Sản phẩm cắt ROI theo **hộp do YOLO dự đoán, không nới**.
- Trọng số DenseNet169 trong ứng dụng trùng (md5 `0b9ea4c1…`) với trọng số của notebook, nên sản phẩm đang chạy đúng mô hình đã đo ở 97,46%.

## 4. Kiểm trùng dữ liệu

Nhóm so ảnh xám bằng dHash 64 bit, Hamming ≤ 6 trên hai nguồn train đã cung cấp. Bộ phân loại dùng chung nguồn train phát hiện.

| Tập kiểm | So với | Số ảnh | Có cờ | Tỷ lệ |
| --- | --- | --- | --- | --- |
| Test phát hiện | Train phát hiện | 424 | 268 | 63,21% |
| Test phát hiện | Train phân đoạn | 424 | 231 | 54,48% |
| Test phân đoạn | Train phân đoạn | 424 | 231 | 54,48% |
| Test phân đoạn | Train phát hiện | 424 | 268 | 63,21% |

Ngưỡng sàng lọc dHash rộng (khoảng cách Hamming ≤ 6) gắn cờ 272/424 ảnh. Trong đó, 49 ảnh khớp chặt (≤ 2), gồm 4 ảnh có dHash giống hệt ảnh train (khoảng cách 0). SHA-256 cho kết quả 0 cặp trùng từng byte trong hai nguồn train đã quét. Mỗi ảnh chỉ được tính một lần theo khoảng cách nhỏ nhất tới ảnh train.

Trong các ảnh có u, tỷ lệ đạt đầu-cuối là 26/40 (65,00%) ở nhóm khớp chặt, 110/179 (61,45%) ở nhóm khớp lỏng (Hamming 3–6) và 72/107 (67,29%) ở nhóm không bị cờ. Giao thức chọn nhóm không bị cờ làm tập chính trước khi chạy. Các nhóm có cơ cấu lớp khác nhau, nên chênh lệch điểm chưa xác định được ảnh hưởng của việc gần trùng. Nguồn: `duplicate_strength.json` và nhật ký `training_overlap_audit.json`.

Trên 290 ảnh có u đã phát hiện, Dice trong ROI là 0,8097 và IoU là 0,7109. Khi loại 163 ảnh bị cờ so với train phân đoạn, 127 ảnh còn lại có Dice 0,8339 và IoU 0,7421. Trên toàn bộ 326 ảnh có u, Dice toàn ảnh tính ca bỏ sót bằng 0 là 0,7089. Nguồn: `segmentation_eval.json`.

## 5. Kết quả đầu-cuối trên ảnh có u

**Số chính thức sau khi loại ảnh bị cờ: 72/107 (67,29%, KTC 95% 57,94%–75,45%).** Để đạt, ảnh phải có hộp dự đoán với IoU ít nhất 0,5 so với hộp bao mặt nạ, đồng thời có nhãn phân loại đúng. Phân đoạn được chấm riêng bằng Dice.

**Tham chiếu trên toàn bộ 424 ảnh:** 208/326 (63,80%, KTC 95% 58,45%–68,83%) ảnh có u đạt yêu cầu. Trong nhóm bị cờ, 136/219 ảnh có u đạt (62,10%). Tỷ lệ này thấp hơn nhóm không cờ. Khác biệt cơ cấu lớp giữa hai nhóm giới hạn suy luận về tác động của rò rỉ.

| Chặng | Ảnh vào | Lỗi | Tỷ lệ | KTC 95% |
| --- | --- | --- | --- | --- |
| Bỏ sót u: ảnh có u nhưng YOLO không ra hộp | 326 | 36 | 11,04% | 8,08%–14,91% |
| Báo u trên ảnh không u | 98 | 1 | 1,02% | 0,18%–5,56% |
| ROI lệch: IoU < 0,5 với hộp nhãn | 290 | 62 | 21,38% | 17,05%–26,46% |
| Phân loại sai hoặc lỗi xử lý trên ROI đúng | 228 | 20 | 8,77% | 5,75%–13,16% |

![Hình 1. Tỷ lệ lỗi theo từng chặng của dây chuyền MRI trên 424 ảnh BRISC (khoảng tin cậy Wilson 95%).](figures/fig_stage_errors.png)

Trên 98 ảnh không u, 97 ảnh không có hộp được chuyển cho bác sĩ xác nhận. Trong 108 ảnh u tuyến yên (pituitary), 104 ảnh có hộp phát hiện và 65 hộp đạt ngưỡng IoU.

Phân tích tọa độ của 62 ảnh có IoU dưới 0,5 cho thấy hộp YOLO phủ ít nhất 90% hộp nhãn ở 42 ảnh. Ở 4 ảnh, ít nhất 90% hộp YOLO nằm trong hộp nhãn. Có 7 ảnh chồng lấn một phần và 9 ảnh hoàn toàn không chồng lấn (7 glioma, 2 meningioma). Riêng u tuyến yên, hộp YOLO phủ ít nhất 90% hộp nhãn ở 37/39 ảnh lệch. Hộp nhãn BRISC được suy từ mặt nạ, nên độ rộng hộp có thể làm giảm IoU dù hai hộp cùng phủ vùng tổn thương.

Claude (AI) đã xem bằng mắt 16/62 ảnh, gồm 8 glioma và 8 u tuyến yên. Trong 8 ảnh u tuyến yên đã xem, AI ghi nhận hộp dự đoán rộng hơn và cùng phủ tổn thương được đánh dấu. Mẫu xem không có meningioma và chưa được bác sĩ xác nhận. Nguồn: `roi_box_analysis.json` và [biên bản xem ảnh](roi_visual_review.md).

### Kết quả khi thay đổi điều kiện định vị

| Tập đánh giá (chỉ ảnh có u) | Đúng loại u và IoU ≥ 0,5 | Phát hiện và đúng loại u, bỏ ngưỡng IoU |
| --- | --- | --- |
| Tập chính, không bị cờ | 72/107 (67,29%) | 88/107 (82,24%) |
| Toàn bộ 424 ảnh BRISC | 208/326 (63,80%) | 260/326 (79,75%) |

Số chính thức dùng ngưỡng IoU ≥ 0,5 đã khóa trước khi chạy. Cột cuối chỉ cho biết kết quả thay đổi thế nào nếu bỏ ngưỡng vị trí; ảnh bỏ sót vẫn nằm trong mẫu số.

### Ảnh hưởng của cách cắt ROI lên phân loại

| Cách cắt | Đúng / tổng | Accuracy | KTC 95% |
| --- | --- | --- | --- |
| Hộp nhãn + nới 15%, cùng tiền xử lý classifier app | 277/326 | 84,97% | 80,68%–88,44% |
| Hộp YOLO, không nới (app hiện tại) | 260/290 | 89,66% | 85,62%–92,66% |
| Hộp YOLO + nới 15% | 267/290 | 92,07% | 88,38%–94,66% |

![Hình 2. Độ chính xác phân loại theo cách cắt ROI (khoảng tin cậy Wilson 95%).](figures/fig_crop_accuracy.png)

Cùng quy ước hộp nhãn nới 15%, phân loại đạt 84,97% trên BRISC so với 97,46% trên test Roboflow. Mức giảm quan sát được khi đổi nguồn ảnh còn phụ thuộc quần thể và tiền xử lý. Trên 290 ảnh có hộp dự đoán, nới hộp 15% cho chênh lệch ghép cặp +2,41 điểm phần trăm (KTC 95% từ −0,69 đến +5,18 điểm). Khoảng này chứa 0. Nhóm giữ cách cắt hiện tại của sản phẩm. Nguồn: `roi_impact.json`.

## 6. Kiểm XAI với vùng chú thích

Pointing game là tỷ lệ ảnh mà đỉnh bản đồ nhiệt nằm trong vùng tham chiếu. Năng lượng trong vùng là tỷ phần tín hiệu bản đồ nhiệt nằm trong vùng đó.

| Phương pháp | Vùng tham chiếu | Ảnh | Pointing game | Năng lượng trong vùng |
| --- | --- | --- | --- | --- |
| ODAM (phát hiện) | hộp nhãn suy từ mask trên ảnh gốc | 291 | 91,07% | 77,29% |
| Finer-CAM (phân loại) | hộp nhãn cắt theo ROI đúng | 228 | 96,49% | 84,27% |
| Seg-Eigen-CAM | Mặt nạ BRISC | 290 | 87,24% | 70,52% |

Nhãn tham chiếu là mặt nạ BRISC hoặc hộp suy từ mặt nạ. Chưa có bác sĩ xác nhận trong đợt đo. Ba hàng dùng những tập ảnh đủ điều kiện khác nhau. Nguồn: `mri_e2e_summary.json` và `segmentation_eval.json`.

## 7. Ảnh hưởng của việc bỏ từng mô thức lên tiên lượng

Đo out-of-fold trên 764 ca train+val, mỗi dòng chỉ tính trên đúng các ca **có** mô thức đó, so cùng một dự đoán đủ mô thức với dự đoán khi bỏ mô thức. Δ là C-index khi bỏ trừ C-index đầy đủ (âm nghĩa là mô thức có đóng góp).

| Bỏ mô thức | Số ca có mô thức | C-index đủ | C-index khi bỏ | Δ | KTC 95% của Δ |
|---|---:|---:|---:|---:|---|
| MRI | 730 | 0,6611 | 0,5975 | −0,0636 | −0,0905 đến −0,0370 |
| WSI | 151 | 0,7529 | 0,7482 | −0,0047 | −0,0230 đến +0,0125 |
| RNA | 178 | 0,7550 | 0,6562 | −0,0988 | −0,1511 đến −0,0482 |
| Lâm sàng | 764 | 0,6597 | 0,6220 | −0,0377 | −0,0517 đến −0,0240 |

![Hình 3. Thay đổi C-index khi bỏ từng mô thức, ghép cặp trên đúng các ca có mô thức đó (khoảng tin cậy bootstrap 95%).](figures/fig_ablation_forest.png)

(Nguồn: `prognosis_ablation.json`, giao thức ghi trong trường `protocol` của file.)

Nhận xét:

- Bỏ RNA, MRI hoặc lâm sàng đều làm giảm C-index và khoảng tin cậy không chứa 0.
- **Bỏ WSI không cho thấy khác biệt có ý nghĩa** (Δ −0,0047, khoảng tin cậy chứa 0). Chỉ 151 ca có WSI nên không kết luận WSI vô ích, chỉ kết luận chưa đo được đóng góp của nó.
- Ablation cũ ở `docs/cai_tien/ket_qua_test.md` tắt mô thức trên toàn bộ 135 ca test, trong khi chỉ 24 ca có WSI và 29 ca có RNA, nên "tắt WSI" gần như không đổi gì ở 111 ca. Lần đo này sửa lỗi đó.
- **Độ vững theo cách chia fold:** nhóm lặp lại phép đo với 3 seed chia fold khác nhau (0, 1, 2). Bỏ MRI (Δ từ −0,0729 đến −0,0636), bỏ RNA (−0,0988 đến −0,0734) và bỏ lâm sàng (−0,0377 đến −0,0180) luôn cùng dấu âm và khoảng tin cậy 95% luôn loại trừ 0. Độ lớn đóng góp của lâm sàng giảm khi đổi cách chia fold. **WSI đổi dấu giữa các seed** (−0,0047, +0,0091, +0,0047), xác nhận không phân biệt được với 0. Nguồn: `prognosis_ablation_robustness.json`.
- C-index ở đây tính gộp dự đoán của 5 fold nên không so trực tiếp với 0,6657 (trung bình theo fold) của bước chọn mô hình.
- Tiên lượng chỉ trình bày xếp hạng nguy cơ tương đối (percentile), không phải xác suất sống còn, vì mô hình chưa đạt hiệu chuẩn.

## 8. Xác nhận chuyên môn và giới hạn

- Sản phẩm là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. Mọi kết luận cuối cùng thuộc về bác sĩ.
- Dữ liệu MRI của module chẩn đoán không có mã bệnh nhân. Đơn vị đo là ảnh. Kiểm trùng theo pixel chỉ sàng lọc ảnh có hình thức tương tự, không loại trừ được hai ảnh khác nhau của cùng một người nằm ở hai tập.
- Hai module chẩn đoán và tiên lượng dùng hai bộ dữ liệu độc lập, không có khóa nối. "Cùng bệnh nhân" ở phần ablation nghĩa là ghép cặp trong module tiên lượng.
- Chưa có bác sĩ chấm bản đồ XAI trong thời gian thi. Kênh chấm theo từng phương pháp đã được sửa (trước đây mọi đánh giá bị ghi là `gradcam`).
- Chưa có thẩm định lâm sàng tiền cứu.
- Trong dữ liệu demo của sản phẩm có 1 bản ghi xác nhận phân loại ("Đã xác nhận" ở ca UCSF-003, trang Lịch sử Chẩn đoán), do tài khoản `admin` tạo ngày 29/09/2026 từ trước đợt đo này. Đó là dữ liệu thử của hệ thống, không phải xác nhận của bác sĩ, và không được dùng làm bằng chứng chuyên môn.

## 9. Thay đổi trên sản phẩm

| Thay đổi | Ý nghĩa | Bằng chứng |
|---|---|---|
| Trang `/evaluation` ("Đánh giá lâm sàng") | Hiển thị câu giới hạn, bảng lỗi theo chặng, end-to-end, so sánh cách cắt ROI, XAI so với chú thích, kiểm trùng, ablation, đối soát số liệu, thống kê đánh giá của bác sĩ (hiện 0 lượt) | Ảnh trong `docs/hackathon/anh/` |
| Endpoint `GET /evaluation/summary` | Cấp số liệu cho trang trên từ các file kết quả; file thiếu thì khối đó trả `null`, không lỗi | `backend/tests/test_evaluation_api.py` |
| Chấm XAI theo từng phương pháp trên thẻ MRI | Sửa lỗi ghi sai phương pháp; cho phép bác sĩ chấm riêng ODAM, Seg-Eigen-CAM, Finer-CAM (hiện chưa có lượt chấm của bác sĩ nào) | Ảnh thẻ MRI, `backend/tests/test_expert_validation_schema.py` |
| Kiểm tra đầu vào `rating` (1–5) và phương pháp XAI | Trước đây `rating` và phương pháp nhận giá trị bất kỳ | `backend/tests/test_expert_validation_schema.py` |
| Đối soát README | Số liệu trong README khớp với số đo lại, mỗi số ghi nguồn | `README.md` |

Không đổi các quy tắc an toàn: MRI không đọc được vẫn trả thẻ đỏ và PDF bị từ chối; ca không u vẫn thẻ vàng chờ bác sĩ; tiên lượng vẫn chỉ hiển thị percentile.

## 10. Hạn chế còn lại

- Ngưỡng dHash rộng có thể gắn cờ ảnh khác nhau nhưng giống về hình thức. Hai tệp có mã SHA-256 khác nhau vẫn có thể bắt nguồn từ cùng ảnh đã nén lại.
- Tỷ lệ ROI lệch đo độ chồng khớp với hộp bao mặt nạ. Phân tích tọa độ bao phủ cả 62 ảnh; phần xem bằng mắt của AI chỉ bao phủ 16 ảnh. Kết quả khi bỏ ngưỡng IoU là phép so phụ.

- Tỷ lệ đầu-cuối gồm cả ảnh bỏ sót và hộp lệch. Chỉ riêng nhóm hộp đạt ngưỡng, phân loại đúng 208/228 ảnh.
- Tập đo MRI nhỏ (424 ảnh, trong đó chỉ phần không bị cờ gần trùng được tính là số chính thức), khoảng tin cậy còn rộng.
- Nhãn tham chiếu XAI chưa phải nhãn bác sĩ.
- Ablation đo trên 3 seed chia fold; độ lớn đóng góp của lâm sàng còn dao động (Δ từ −0,0377 đến −0,0180), nên báo dải thay vì một số.
- Chưa có kiểm chứng ngoài tập dữ liệu công khai.

## 11. Khai báo sử dụng AI, mã nguồn và dữ liệu bên ngoài

- **AI hỗ trợ lập trình:** nhóm dùng Claude Code (Anthropic) và Codex (OpenAI) để lập kế hoạch, viết mã, viết kiểm thử và soạn tài liệu. Nhóm kiểm tra kết quả bằng kiểm thử tự động và bằng cách mở giao diện, tệp PDF thật để xem.
- **Mô hình tiền huấn luyện:** DenseNet121 ImageNet (backbone trích đặc trưng cho nhánh tiên lượng).
- **Dữ liệu ảnh MRI:** BRISC 2025 dùng cho phép đo mới. Nguồn huấn luyện và đối soát lịch sử gồm Brain-Tumor-Detection v2 và SegmentationTumor v4 trên Roboflow Universe (CC BY 4.0).
- **Dữ liệu tiên lượng:** các nguồn công khai TCGA-GBM, TCGA-LGG, CPTAC-GBM, IvyGAP và các nguồn khác ghi trong README (899 bệnh nhân).
- **Mã nguồn:** toàn bộ trong kho mã nguồn đã nộp; thư viện bên thứ ba theo `backend/requirements.txt` và `frontend/package.json`.
