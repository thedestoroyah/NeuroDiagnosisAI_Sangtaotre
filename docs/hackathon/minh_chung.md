# Minh chứng cải tiến: đã đổi gì, vì sao, bằng chứng gì

Nộp làm "Link minh chứng cải tiến". Mọi số liệu lấy từ `backend/evaluation/results/*.json`; ảnh ở `docs/hackathon/anh/`.

> NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. Số liệu đo trên bộ dữ liệu công khai, MRI đo theo ảnh, tiên lượng đo theo bệnh nhân, chưa có thẩm định lâm sàng tiền cứu và chưa có nhãn do bác sĩ xác minh.

## 1. Bảng tóm tắt

| # | Đã đổi gì | Vì sao | Bằng chứng |
|---|---|---|---|
| 1 | Đo end-to-end trên BRISC424 (424 ảnh), có bảng lỗi theo từng chặng | Chỉ số từng mô-đun không cho biết sai số tích lũy của cả dây chuyền | `mri_e2e_summary.json`; ảnh `01_evaluation_top.png` |
| 2 | Đối soát số liệu: 97,46% (chỉ test) và 97,55% (valid+test) đã giải thích được, rút 93,86% | Hai con số DenseNet đo trên hai tập khác nhau; 93,86% không truy được nguồn | `metric_reconciliation.json`; ảnh `05_evaluation_reconciliation.png`; `README.md` |
| 3 | Đối chiếu tệp ảnh test và train bằng SHA-256 | 0/424 ảnh BRISC trùng từng byte với hai nguồn train đã quét | `duplicates.json` (trường `exact_overlap`); [ảnh kiểm trùng](anh/04_evaluation_dup_ablation.png) |
| 4 | So sánh ba cách cắt ROI | Notebook cắt theo hộp nhãn nới 15%, sản phẩm cắt theo hộp YOLO không nới | `mri_e2e_summary.json` (`classification_by_crop`); ảnh `03_evaluation_crop_xai.png` |
| 5 | Ablation tiên lượng out-of-fold, ghép cặp trên đúng ca có mô thức, lặp 3 seed chia fold | Ablation cũ tắt WSI trên cả 135 ca test trong khi chỉ 24 ca có WSI; tập test đã khóa | `prognosis_ablation.json`, `prognosis_ablation_robustness.json`; commit `019aa33`, `95751ff`, `712bc9c` |
| 6 | Kiểm XAI với vùng chú thích (ODAM, Seg-Eigen-CAM, Finer-CAM) | Chưa ai đo bản đồ nhiệt có trùng vùng u hay không | `mri_e2e_summary.json` (`xai_vs_annotation`), `segmentation_eval.json` |
| 7 | Sửa nút chấm XAI: chấm riêng từng phương pháp, kiểm tra rating 1–5 | Mọi đánh giá của bác sĩ đều bị ghi là `gradcam`; `rating` nhận giá trị bất kỳ | Ảnh `06_mri_card_xai_rating.png`; commit `8a0fccd`; `test_expert_validation_schema.py` |
| 8 | Trang `/evaluation` và `GET /evaluation/summary` | Đưa toàn bộ bằng chứng vào sản phẩm, kèm câu giới hạn ở đầu trang | Ảnh `01`–`05` |

Không đổi: thẻ đỏ MRI không đọc được, thẻ vàng ca không u, tiên lượng chỉ percentile (ảnh `07`, `08`).

## 2. Kịch bản demo (khoảng 5 phút)

1. **Trang đánh giá.** Đúng đầu-cuối trên tập không cờ: 72/107 (67,29%, KTC 95% 57,94%–75,45%). Tham chiếu toàn bộ 424 ảnh: 208/326 (63,80%, KTC 95% 58,45%–68,83%). Trong số ảnh có u, 36 ảnh bị bỏ sót, 62 hộp lệch, 20 nhãn sai trên ROI đạt ngưỡng.
2. **Đối soát.** Hai số DenseNet cũ thuộc các tập Roboflow khác nhau. Cùng quy ước hộp nhãn nới 15%, phân loại đạt 84,97% trên BRISC so với 97,46% trên test Roboflow. Mức giảm quan sát được khi đổi nguồn ảnh còn phụ thuộc quần thể và tiền xử lý.
3. **Cách cắt ROI.** Trên 290 ảnh có hộp dự đoán, nới hộp 15% cho chênh lệch ghép cặp +2,41 điểm phần trăm (KTC 95% từ −0,69 đến +5,18 điểm). Khoảng này chứa 0. Nhóm giữ cách cắt hiện tại của sản phẩm. Nguồn: `roi_impact.json`. Trong 108 ảnh u tuyến yên (pituitary), 104 ảnh có hộp phát hiện và 65 hộp đạt ngưỡng IoU. Trong 39 ảnh u tuyến yên dưới ngưỡng IoU, 37 hộp dự đoán phủ ít nhất 90% hộp nhãn.
4. **Kiểm trùng và phân đoạn.** Trên 424 ảnh BRISC, 272 ảnh bị gắn cờ gần trùng với ít nhất một nguồn train. Hai phép so dùng cùng tập ảnh BRISC nên không cộng các dòng. Trong 152 ảnh còn lại có 107 ảnh có u. Đối chiếu SHA-256 ghi nhận **0 ảnh trùng từng byte** với hai thư mục đã quét. Nén lại hay đổi kích thước có thể làm đổi SHA-256. Nguồn chi tiết: `training_overlap_audit.json` trong gói kết quả của Đăng, đã đối chiếu mã băm manifest với `input_provenance.json`. Trên 290 ảnh có u đã phát hiện, Dice trong ROI là 0,8097 và IoU là 0,7109. Khi loại 163 ảnh bị cờ so với train phân đoạn, 127 ảnh còn lại có Dice 0,8339 và IoU 0,7421. Trên toàn bộ 326 ảnh có u, Dice toàn ảnh tính ca bỏ sót bằng 0 là 0,7089.
5. **Khối "Tiên lượng khi bỏ mô thức".** Bỏ RNA giảm 0,0988 C-index (178 ca), bỏ MRI giảm 0,0636 (730 ca), bỏ lâm sàng giảm 0,0377 (764 ca), bỏ WSI không phân biệt được với 0 (151 ca).
6. **Ca demo.** Mở thẻ vàng chờ xác nhận ở DEMO-KHONG-U và xem ba hàng chấm XAI trên ca có u. Khi trình diễn, nói rõ chưa có bác sĩ nào chấm: khối "Đánh giá của bác sĩ" phải hiện 0 lượt (mọi lượt chấm thử của nhóm đã bị xóa).
7. **Tải PDF ca có u:** câu giới hạn có trên PDF, giờ là GMT+7.

## 3. Câu hỏi dự kiến và cách trả lời

| Hội đồng hỏi | Trả lời |
|---|---|
| "97,55% là sai à?" | "Không sai nhưng đo trên tập khác. 97,55% là 318/326 ảnh có u của tập valid+test gộp; valid đã dùng để chọn checkpoint nên số hơi lạc quan. 97,46% là riêng tập test, 118 ROI. Cả hai cắt ROI theo hộp nhãn nên là trần trên của bộ phân loại, không phải hiệu năng của cả hệ thống." |
| Vậy hệ thống chính xác bao nhiêu? | 72/107 (67,29%, KTC 95% 57,94%–75,45%) ảnh có u trên tập không cờ. 208/326 (63,80%, KTC 95% 58,45%–68,83%) trên toàn bộ ảnh có u. |
| Cờ gần trùng có nghĩa là rò rỉ dữ liệu không? | Ngưỡng sàng lọc dHash rộng (khoảng cách Hamming ≤ 6) gắn cờ 272/424 ảnh. Trong đó, 49 ảnh khớp chặt (≤ 2), gồm 4 ảnh có dHash giống hệt ảnh train (khoảng cách 0). SHA-256 cho kết quả 0 cặp trùng từng byte trong hai nguồn train đã quét. Mỗi ảnh chỉ được tính một lần theo khoảng cách nhỏ nhất tới ảnh train. |
| Ảnh khớp chặt có điểm cao hơn không? | Trong các ảnh có u, tỷ lệ đạt đầu-cuối là 26/40 (65,00%) ở nhóm khớp chặt, 110/179 (61,45%) ở nhóm khớp lỏng (Hamming 3–6) và 72/107 (67,29%) ở nhóm không bị cờ. Giao thức chọn nhóm không bị cờ làm tập chính trước khi chạy. Các nhóm có cơ cấu lớp khác nhau, nên chênh lệch điểm chưa xác định được ảnh hưởng của việc gần trùng. |
| ROI lệch 21% có phải lỗi của YOLO không? | 62/290 ảnh có hộp dưới ngưỡng IoU. Trong 62 ảnh đó, 42 hộp phủ ít nhất 90% hộp nhãn, 4 nằm gần trọn trong hộp nhãn, 7 chồng lấn một phần và 9 không chồng lấn (7 glioma, 2 meningioma). Ở u tuyến yên, 37/39 hộp lệch vẫn phủ ít nhất 90% hộp nhãn. Riêng phần xem bằng mắt do Claude (AI) thực hiện trên 16/62 ảnh; chưa có bác sĩ xác nhận. |
| Nếu bỏ ngưỡng IoU thì kết quả thay đổi thế nào? | Trên tập chính, 72/107 (67,29%) đạt theo tiêu chí đã khóa; 88/107 (82,24%) khi bỏ ngưỡng. Trên toàn bộ BRISC, hai kết quả lần lượt là 208/326 (63,80%) và 260/326 (79,75%). Con số chính thức vẫn là 67,29%. |
| "Đơn vị là bệnh nhân hay ảnh?" | "Là ảnh. Bộ dữ liệu MRI công khai không có mã bệnh nhân nên không loại trừ được hai ảnh của cùng một người ở hai tập. Ablation tiên lượng thì ghép cặp theo bệnh nhân vì bộ đó có mã." |
| "Nhãn chuyên gia đâu?" | "Chưa có bác sĩ chấm trong thời gian thi. Vùng tham chiếu cho XAI là chú thích của bộ dữ liệu công khai. Kênh bác sĩ chấm theo từng phương pháp đã sửa xong; hiện trang `/evaluation` ghi 0 lượt vì chưa có bác sĩ nào chấm." |
| "Sao không đo tiên lượng trên tập test?" | "Tập test đã dùng hai lần, mọi lần đo thêm làm số liệu bị lạc quan, nên khóa. Chúng em đo out-of-fold trên train+val." |
| "Bỏ WSI không đổi gì, vậy WSI vô ích?" | "Không kết luận vậy. Chỉ 151 ca có WSI, khoảng tin cậy của Δ từ −0,023 đến +0,0125 chứa 0, tức chưa đo được đóng góp." |
| "Hai module có cùng bệnh nhân không?" | "Không. Hai bộ dữ liệu độc lập, không có khóa nối. Chúng em nói rõ điều này thay vì ghép giả." |

## 4. Điểm yếu còn lại (nói thẳng)

- Tập đo MRI nhỏ, và 272/424 ảnh bị cờ gần trùng ảnh huấn luyện nên số chính thức chỉ tính trên phần còn lại.
- Nhãn XAI chưa phải nhãn bác sĩ.
- Chưa có kiểm chứng ngoài tập dữ liệu công khai, chưa có thẩm định lâm sàng tiền cứu.
- Ablation đo trên 3 seed chia fold: dấu ổn định với MRI, RNA, lâm sàng; WSI đổi dấu. Độ lớn của lâm sàng dao động (Δ −0,0377 đến −0,0180).
- Trong 108 ảnh u tuyến yên (pituitary), 104 ảnh có hộp phát hiện và 65 hộp đạt ngưỡng IoU. Claude (AI) chỉ xem bằng mắt 16/62 ca lệch, chưa xem meningioma; cần chuyên gia xác nhận.

## 5. Dọn trước khi demo (12:00–12:40)

- [ ] Xóa mọi lượt chấm XAI thử do nhóm tạo (hiện `expert_validations` = 0). Lưu ý: ca UCSF-003 có 1 bản ghi xác nhận phân loại ("Đã xác nhận" trong Lịch sử Chẩn đoán) do tài khoản `admin` (vai trò researcher) tạo ngày 29/09/2026; đây là dữ liệu demo, không phải xác nhận của bác sĩ.
- [ ] `docker compose -f docker-compose.local.yml up -d --force-recreate backend worker frontend`, đăng nhập lại, mở đủ 4 ca demo.
- [ ] Mở `/evaluation` (không `?mock=1`), xác nhận mọi khối có số thật, không còn "Dữ liệu minh họa".
- [ ] Mở PDF thật: không chữ đè ô, giờ đúng GMT+7.
- [ ] Xuất báo cáo: `pandoc docs/hackathon/bao_cao_cai_tien.md -o docs/hackathon/bao_cao_cai_tien.docx`, mở file Word xem bảng không vỡ.
- [ ] Nộp 4 link HTTPS: mã nguồn, sản phẩm chạy thử, báo cáo, minh chứng (trang này).

## 6. Nguồn đối chiếu

Notebook chạy trên Colab với Python 3.13.16, PyTorch 2.14.1+cu130, thiết bị CUDA và mã nguồn `7a7d800`. Ứng dụng Docker CPU dùng PyTorch 2.5.1. Phiên bản thư viện và thiết bị khác nhau; chưa đo độ tương đồng số học giữa hai môi trường trên toàn tập. Nguồn: `input_provenance.json` và cấu hình ứng dụng.

XAI trên BRISC dùng mặt nạ và hộp suy từ mặt nạ. Chưa có bác sĩ xác nhận. Số đo chi tiết nằm trong bảng XAI của báo cáo cải tiến. Ca lỗi để bảo vệ và lưới ảnh riêng được mô tả ở [bảng 15 ca](anh/failure_cases.md).
