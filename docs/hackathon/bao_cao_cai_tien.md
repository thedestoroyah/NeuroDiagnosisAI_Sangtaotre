---
title: "NeuroDiagnosis AI: Đánh giá lâm sàng đầu-cuối và thống nhất báo cáo"
subtitle: "Báo cáo cải tiến, Chặng 2 Sáng tạo trẻ, 28/11/2026"
---

> NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. Số liệu trong báo cáo đo trên bộ dữ liệu công khai (Roboflow, BRISC 2025, TCGA/CPTAC/IvyGAP), đơn vị là ảnh, chưa có thẩm định lâm sàng tiền cứu và chưa có nhãn do bác sĩ xác minh.

## 1. Vấn đề và phạm vi

Báo cáo của chặng trước nêu các chỉ số theo từng mô-đun (phát hiện, phân đoạn, phân loại, tiên lượng). Có ba điểm cần làm rõ trước khi đưa sản phẩm vào đánh giá lâm sàng:

1. Chỉ số của từng mô-đun đo trên các tập khác nhau, chưa cho biết sai số tích lũy khi chạy cả dây chuyền.
2. Chỉ số DenseNet169 xuất hiện ở hai giá trị (97,46% và 97,55%) giữa các nguồn.
3. Chưa kiểm tra dữ liệu huấn luyện và dữ liệu kiểm thử có trùng nhau hay không, và chưa đo mô thức nào đóng góp bao nhiêu cho tiên lượng.

Phạm vi cải tiến: đo lại, đối soát và hiển thị minh bạch. Nhóm **không huấn luyện lại** mô hình nào trong thời gian này.

## 2. Phương pháp đo (khóa trước khi chạy)

| Nội dung | Quy ước |
|---|---|
| Tập đo MRI | BRISC424: 424 ảnh chọn từ BRISC 2025 (seed 42): 116 glioma, 102 meningioma, 108 pituitary, 98 không u. Số chính thức lấy từ tập con đã loại ảnh gần trùng ảnh huấn luyện; báo thêm toàn bộ 424 ảnh kèm cảnh báo |
| Tập đo phân đoạn | Tập `test` của bộ SegmentationTumor v4 (Roboflow, CC BY 4.0): 106 ảnh có mặt nạ |
| Ngưỡng | YOLO conf 0,25; ROI đúng khi IoU ≥ 0,5; ảnh gần trùng khi khoảng cách Hamming dHash 64 bit ≤ 6 |
| Khoảng tin cậy | Wilson 95% cho tỷ lệ; bootstrap 1000 mẫu (seed 0) cho chênh lệch C-index |
| Tiên lượng | Out-of-fold 5 fold trên train+val (764 ca), cấu hình triển khai v2 (1000 gen, 23 epoch, 5 seed); **không đọc tập test** vì tập này đã dùng 2 lần |

Mọi con số trong báo cáo lấy từ các file `backend/evaluation/results/*.json` của mã nguồn, có ghi tên file.

## 3. Đối soát số liệu

| Chỉ số | Giá trị | Tập đo | Nguồn | Kết luận |
|---|---|---|---|---|
| DenseNet169 accuracy | 97,46% | 118 ROI cắt theo hộp nhãn nới 15%, tập test Roboflow | `densenet169.ipynb`, ô 9 (115/118 đúng) | Giữ, là trần trên của bộ phân loại |
| DenseNet169 accuracy | 97,55% | 326 ảnh có u của Roboflow valid+test gộp (424 ảnh), ROI theo hộp nhãn | Báo cáo chặng trước, README, slide; file dự đoán `legacy_report/classification_3class_predictions.csv` (318/326 đúng) | **Giữ có điều kiện**: truy được nguồn nhưng không độc lập, vì valid đã dùng chọn checkpoint |
| Accuracy end-to-end | 93,86% | Không rõ | Báo cáo chặng trước, README | **Rút**: giá trị 0,9386 duy nhất tìm thấy là Dice huấn luyện của DynUNet ở epoch 17 |
| DynUNet Dice | 93,91% | Tập test SegmentationTumor v4 | `unetsegmentation.ipynb`, ô 11 | **Cảnh báo** rò rỉ dữ liệu (mục 4) |
| DynUNet Dice | 92,77% | 326 ảnh có u của valid+test gộp, DynUNet so với mask nhãn ở không gian 256 | Báo cáo chặng trước, README; `legacy_report/segmentation_summary.csv` | **Giữ có điều kiện**: truy được nguồn, không độc lập, ROI theo mask nhãn |
| Accuracy end-to-end (đo lại) | [[ĐIỀN: accuracy và KTC của tập con sạch (clean_subset) trong mri_e2e_summary.json]] | BRISC424, tập con loại ảnh gần trùng train | `mri_e2e_summary.json` | Số chính thức mới |

Hai điều kiện giải thích vì sao 97,46% không phải hiệu năng của sản phẩm:

- Mô hình phân loại được huấn luyện và đo trên ROI cắt theo **hộp nhãn nới 15%**. Sản phẩm cắt ROI theo **hộp do YOLO dự đoán, không nới**.
- Trọng số DenseNet169 trong ứng dụng trùng (md5 `0b9ea4c1…`) với trọng số của notebook, nên sản phẩm đang chạy đúng mô hình đã đo ở 97,46%.

## 4. Kiểm trùng dữ liệu

Phương pháp: dHash 64 bit trên ảnh xám, so từng cặp tập huấn luyện và kiểm thử của cả ba mô hình.

| Tập kiểm | So với | Số ảnh | Ảnh gần trùng | Tỷ lệ |
|---|---|---:|---:|---:|
| Test phát hiện | Train phát hiện | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| Test phát hiện | Train phân đoạn | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| Test phân đoạn | Train phân đoạn | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| Test phân đoạn | Train phát hiện | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |

Kiểm sơ bộ theo tên file gốc (trước hậu tố `.rf.<hash>` của Roboflow) cho thấy bộ phân đoạn có 91/99 tên gốc của tập test xuất hiện trong tập train, vì Roboflow tăng cường nhiều bản từ cùng một ảnh gốc. Bộ phát hiện không trùng tên giữa train, valid và test. Số liệu theo pixel ở bảng trên thay cho kiểm tra theo tên.

DynUNet: Dice trên tất cả ảnh [[ĐIỀN: dice_mean]], sau khi loại ảnh trùng [[ĐIỀN: dice_mean_clean]] (`segmentation_eval.json`).

## 5. Kết quả end-to-end và bảng lỗi theo từng chặng

Chạy đúng như sản phẩm: ảnh vào, YOLO (ra hộp), cắt ROI, DynUNet, DenseNet169, nhãn ra, trên tập BRISC424 (424 ảnh).

| Chặng | Số ảnh vào | Số lỗi | Tỷ lệ | KTC 95% |
|---|---:|---:|---:|---|
| Bỏ sót u (ảnh có u, YOLO không ra hộp) | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| Báo u trên ảnh không u | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| ROI lệch (IoU < 0,5 với hộp nhãn) | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| Phân loại sai trên ROI đúng | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |

**Accuracy end-to-end:** [[ĐIỀN: n_correct/n_tumor ảnh có u, accuracy, KTC 95%]].

Trong 26 ảnh không u, [[ĐIỀN: n_normal_to_review]] ảnh không có hộp nào và được chuyển bác sĩ xác nhận (thẻ vàng). Báo cáo **không** tính các ảnh này là "chẩn đoán đúng âm tính", vì quy tắc an toàn của sản phẩm yêu cầu bác sĩ xác nhận mọi ca âm tính.

### Ảnh hưởng của cách cắt ROI lên phân loại

| Cách cắt ROI | n | Accuracy | KTC 95% |
|---|---:|---:|---|
| Hộp nhãn nới 15% (cách của notebook) | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| Hộp YOLO, không nới (sản phẩm hiện tại) | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| Hộp YOLO nới 15% | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |

[[ĐIỀN: một câu kết luận, và quyết định về việc có đổi cách cắt ROI trong sản phẩm hay không (luật quyết định ở spec mục 6, chỉ xét trên tập valid)]]

## 6. Kiểm XAI với vùng chú thích

| Phương pháp | Vùng tham chiếu | n | Pointing game | Năng lượng trong vùng |
|---|---|---:|---:|---:|
| ODAM (phát hiện) | Hộp nhãn trên ảnh gốc | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| Finer-CAM (phân loại) | Hộp nhãn cắt theo ROI | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |
| Seg-Eigen-CAM (phân đoạn) | Mặt nạ nhãn | [[ĐIỀN]] | [[ĐIỀN]] | [[ĐIỀN]] |

**Giới hạn quan trọng:** vùng tham chiếu là chú thích của bộ dữ liệu công khai trên Roboflow, chưa phải nhãn do bác sĩ xác minh. Kết quả cho biết bản đồ nhiệt có trùng chú thích hay không, chưa phải xác nhận lâm sàng. Số đánh giá bác sĩ thu được qua giao diện: [[ĐIỀN: total từ expert_xai, hoặc "chưa có"]].

## 7. Ảnh hưởng của việc bỏ từng mô thức lên tiên lượng

Đo out-of-fold trên 764 ca train+val, mỗi dòng chỉ tính trên đúng các ca **có** mô thức đó, so cùng một dự đoán đủ mô thức với dự đoán khi bỏ mô thức. Δ là C-index khi bỏ trừ C-index đầy đủ (âm nghĩa là mô thức có đóng góp).

| Bỏ mô thức | Số ca có mô thức | C-index đủ | C-index khi bỏ | Δ | KTC 95% của Δ |
|---|---:|---:|---:|---:|---|
| MRI | 730 | 0,6611 | 0,5975 | −0,0636 | −0,0905 đến −0,0370 |
| WSI | 151 | 0,7529 | 0,7482 | −0,0047 | −0,0230 đến +0,0125 |
| RNA | 178 | 0,7550 | 0,6562 | −0,0988 | −0,1511 đến −0,0482 |
| Lâm sàng | 764 | 0,6597 | 0,6220 | −0,0377 | −0,0517 đến −0,0240 |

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
- Dữ liệu MRI của module chẩn đoán không có mã bệnh nhân. Đơn vị đo là ảnh. Kiểm trùng theo pixel chỉ bắt được ảnh gần như y hệt, không loại trừ được hai ảnh khác nhau của cùng một người nằm ở hai tập.
- Hai module chẩn đoán và tiên lượng dùng hai bộ dữ liệu độc lập, không có khóa nối. "Cùng bệnh nhân" ở phần ablation nghĩa là ghép cặp trong module tiên lượng.
- Chưa có bác sĩ chấm bản đồ XAI trong thời gian thi. Kênh chấm theo từng phương pháp đã được sửa (trước đây mọi đánh giá bị ghi là `gradcam`).
- Chưa có thẩm định lâm sàng tiền cứu.

## 9. Thay đổi trên sản phẩm

| Thay đổi | Ý nghĩa | Bằng chứng |
|---|---|---|
| Trang `/evaluation` ("Đánh giá lâm sàng") | Hiển thị câu giới hạn, bảng lỗi theo chặng, end-to-end, so sánh cách cắt ROI, XAI so với chú thích, kiểm trùng, ablation, đối soát số liệu, đánh giá của bác sĩ | Ảnh trong `docs/hackathon/anh/` |
| Endpoint `GET /evaluation/summary` | Cấp số liệu cho trang trên từ các file kết quả; file thiếu thì khối đó trả `null`, không lỗi | `backend/tests/test_evaluation_api.py` |
| Chấm XAI theo từng phương pháp trên thẻ MRI | Sửa lỗi ghi sai phương pháp; bác sĩ chấm riêng ODAM, Seg-Eigen-CAM, Finer-CAM | Ảnh thẻ MRI, `backend/tests/test_expert_validation_schema.py` |
| Kiểm tra đầu vào `rating` (1–5) và phương pháp XAI | Trước đây `rating` và phương pháp nhận giá trị bất kỳ | `backend/tests/test_expert_validation_schema.py` |
| Đối soát README | Số liệu trong README khớp với số đo lại, mỗi số ghi nguồn | `README.md` |

Không đổi các quy tắc an toàn: MRI không đọc được vẫn trả thẻ đỏ và PDF bị từ chối; ca không u vẫn thẻ vàng chờ bác sĩ; tiên lượng vẫn chỉ hiển thị percentile.

## 10. Hạn chế còn lại

- Kết quả end-to-end [[ĐIỀN: nhận định ngắn: thấp hơn hay gần chỉ số theo mô-đun, vì sao]].
- Tập đo MRI nhỏ (424 ảnh, trong đó chỉ phần không bị cờ gần trùng được tính là số chính thức), khoảng tin cậy còn rộng.
- Nhãn tham chiếu XAI chưa phải nhãn bác sĩ.
- Ablation đo trên 3 seed chia fold; độ lớn đóng góp của lâm sàng còn dao động (Δ từ −0,0377 đến −0,0180), nên báo dải thay vì một số.
- Chưa có kiểm chứng ngoài tập dữ liệu công khai.

## 11. Khai báo sử dụng AI, mã nguồn và dữ liệu bên ngoài

- **AI hỗ trợ lập trình:** nhóm dùng Claude (Anthropic) qua công cụ Claude Code để lập kế hoạch, viết mã, viết kiểm thử và soạn tài liệu. Nhóm kiểm tra kết quả bằng kiểm thử tự động và bằng cách mở giao diện, tệp PDF thật để xem.
- **Mô hình tiền huấn luyện:** DenseNet121 ImageNet (backbone trích đặc trưng cho nhánh tiên lượng).
- **Dữ liệu ảnh MRI:** Brain-Tumor-Detection v2 và SegmentationTumor v4 trên Roboflow Universe (CC BY 4.0).
- **Dữ liệu tiên lượng:** các nguồn công khai TCGA-GBM, TCGA-LGG, CPTAC-GBM, IvyGAP và các nguồn khác ghi trong README (899 bệnh nhân).
- **Mã nguồn:** toàn bộ trong kho mã nguồn đã nộp; thư viện bên thứ ba theo `backend/requirements.txt` và `frontend/package.json`.
