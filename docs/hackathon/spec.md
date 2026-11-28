# Spec: Đánh giá lâm sàng đầu-cuối và thống nhất báo cáo (Hackathon Chặng 2, 28/11/2026)

## 1. Hiểu đề

| Mã | Yêu cầu (một dòng) |
|---|---|
| R1 | Đối chiếu số liệu giữa notebook, báo cáo, README, slide; giải thích 97,46% và 97,55% của DenseNet169 rồi chốt một nguồn duy nhất. |
| R2 | Kiểm trùng dữ liệu: ảnh test có trùng (hoặc gần trùng) ảnh train của bất kỳ mô hình nào trong dây chuyền không. |
| R3 | Đo end-to-end trên cùng một tập ảnh: ảnh MRI vào, YOLO → crop → DynUNet → DenseNet → nhãn ra, so với nhãn thật. |
| R4 | Đo tỷ lệ bỏ sót u (ảnh có u mà YOLO không ra hộp) và báo u nhầm trên ảnh không u. |
| R5 | Đo lỗi ROI: hộp YOLO lệch so với hộp nhãn (IoU < 0,5), và ảnh hưởng của ROI lệch lên phân loại. |
| R6 | Đo ảnh hưởng của việc bỏ từng mô thức (MRI, WSI, RNA, lâm sàng) lên tiên lượng **trên cùng bệnh nhân**. |
| R7 | Kiểm XAI với nhãn chuyên gia: heatmap ODAM, Seg-Eigen-CAM, Finer-CAM có rơi vào vùng u đã chú thích không; có kênh để bác sĩ chấm từng phương pháp. |
| R8 | Minh chứng: bảng lỗi theo từng chặng, kết quả end-to-end, phần xác nhận chuyên môn và câu giới hạn "không phải công cụ chẩn đoán độc lập", hiển thị được trên sản phẩm. |

## 2. Những gì đã tìm thấy khi đọc repo và dữ liệu (07:33–07:40)

Đây là nền cho cả plan, có thể kiểm lại bằng lệnh trong `plan_chung.md` mục 6.

1. **97,46% là của notebook, 97,55% là của báo cáo; hai tập khác nhau.**
   - `BrainTumor_Research_2025/02_SourceCode/DenseNet169/densenet169.ipynb` (trong zip Drive `BrainTumor_Research_2025-20261119T141747Z-1-001.zip`), ô 9: `Test Acc: 0.9746` trên **118 ROI** cắt theo **hộp nhãn thật** (nới 15%) của tập test bộ `Brain-Tumor-Detection v2` (Roboflow), 3 lỗi, ma trận nhầm `[[39,1,0],[0,34,1],[0,1,42]]`.
   - Báo cáo `Nhóm5_ENIAC_TDTU5.pdf` mục 8.1.1, `README.md` dòng 357 và 397, slide 1 và 7: 97,55% trên **326 ROI**, 8 lỗi. Nguồn đã được Đăng truy ra (`notebooks/brisc424_mri/references/legacy_report/`, nhánh `dang/brisc424-mri-review`): 318/326 ảnh có u trên **Roboflow valid + test gộp (424 ảnh: 326 có u, 98 không u)**, ROI cắt theo hộp nhãn. Số 97,46% là riêng tập test (118 ROI). Hai số khác nhau vì tập đo khác nhau, và 97,55% **không độc lập** vì valid đã dùng để chọn checkpoint. (Phiên bản đầu của spec này ghi "không truy được nguồn", đã sửa sau khi Đăng tìm ra.)
   - `README.md` dòng 357 ghi end-to-end 93,86%. Con số 0,9386 duy nhất tìm được trong các notebook là **Dice train** của DynUNet ở epoch 17 (`unetsegmentation.ipynb` ô 11). Không notebook nào tính accuracy end-to-end. Vì vậy 93,86% chưa có nguồn.
   - Trọng số app `backend/ai_core/weights/densenet169_weights.pth` có md5 `0b9ea4c1…` **trùng** với `best_densenet169_roi_3class.pth` của notebook, tức app đang chạy đúng mô hình của notebook.
2. **Lệch giữa huấn luyện và triển khai ở bước crop.** Notebook cắt ROI theo hộp nhãn và nới 15% (`ROI_MARGIN = 0.15`). App cắt đúng theo hộp YOLO, không nới (`TumorAnalysisPipeline.crop_image`, `backend/ai_core/pipeline.py:907`). Con số 97,46% vì vậy là trần trên, không phải hiệu năng của app.
3. **Rò rỉ dữ liệu ở bộ phân đoạn.** Bộ `SegmentationTumor v4` (COCO): 91/99 ảnh gốc của test có tên gốc trùng với ảnh train (Roboflow tăng cường từ cùng ảnh gốc, chỉ khác hậu tố `.rf.<hash>`). Dice test 0,9391 trong notebook vì vậy có thể bị thổi phồng. Bộ phát hiện thì **không** trùng tên giữa train, valid và test. Tuy vậy 22/142 ảnh test phát hiện trùng tên với train của bộ phân đoạn, tức DynUNet đã thấy những ảnh đó lúc huấn luyện. Hiện mới kiểm theo tên, cần kiểm lại theo pixel (R2).
4. **Ablation tiên lượng hiện có pha loãng:** `docs/cai_tien/ket_qua_test.md` tắt WSI trên cả 135 ca test, nhưng chỉ 24 ca có WSI và 29 ca có RNA (`research/prognosis/split_manifest.csv`, các cột `has_wsi`, `has_rna`). Với 111 ca không có WSI, "tắt WSI" không đổi gì. Tập test đã dùng 2 lần nên **không đo lại trên test**.
5. **Đánh giá XAI của bác sĩ đang ghi sai phương pháp:** `frontend/src/components/ai/MriResultCard.tsx:173` luôn gửi `heatmap_method: activeHeatmap`, mà `activeHeatmap` cố định là `"gradcam"` (dòng 136, không bao giờ đổi). Bảng `expert_validations` (`backend/models.py:206`) và endpoint `POST /records/analysis/image/{image_id}/validate` (`backend/routers/analysis.py:1718`) đã có sẵn. Schema `ExpertValidationCreate` (`backend/schemas.py:235`) chưa giới hạn `rating` trong 1–5.
6. Dữ liệu đo được có sẵn trên máy Đạt: `BrainTumor_Research_2025/01_Datasets_Zipped/Brain-Tumor-Detection.v2i.yolov5pytorch.zip` (107 MB; test 142 ảnh, gồm 116 ảnh có u với 118 hộp có nhãn lớp, và 26 ảnh không u) và `SegmentationTumor.v4i.coco-segmentation.zip` (44 MB; test 106 ảnh có mask). Đặc trưng tiên lượng: `01_Datasets_Zipped/features`, `PROCESSED_RNA`, `dataset_multimodal_final.csv` (khoảng 850 MB, chỉ ở máy Đạt).

## 3. Phạm vi

### Làm

| Mã | Việc | Đáp ứng |
|---|---|---|
| S1 | Bảng đối soát số liệu (nguồn, tập, n, giá trị, trạng thái giữ hoặc rút) và sửa README theo số đo lại | R1 |
| S2 | Script kiểm trùng theo pixel (dHash) giữa mọi cặp tập train và test của 3 mô hình | R2 |
| S3 | Script/notebook end-to-end MRI trên tập BRISC424 (424 ảnh): bảng lỗi từng chặng, accuracy end-to-end, phân loại theo 3 kiểu crop, XAI so với hộp nhãn, tập con "sạch" | R3, R4, R5, R7 |
| S4 | Script đánh giá phân đoạn trên tập test phân đoạn (106 ảnh): Dice/IoU kèm cờ rò rỉ, Seg-Eigen-CAM so với mask nhãn | R5, R7, R2 |
| S5 | Script ablation tiên lượng out-of-fold trên train+val (764 ca), ghép cặp trên đúng các ca có mô thức đó | R6 |
| S6 | Endpoint `GET /evaluation/summary` đọc các file kết quả và thống kê đánh giá XAI của bác sĩ | R8 |
| S7 | Trang `/evaluation` "Đánh giá lâm sàng" trên web: các bảng trên, câu giới hạn | R8 |
| S8 | Sửa nút chấm XAI: chấm riêng từng phương pháp (ODAM, Seg-Eigen-CAM, Finer-CAM); kiểm tra `rating` trong 1–5 | R7 |
| S9 | Trang minh chứng "đã đổi gì, vì sao, bằng chứng gì", ảnh chụp, báo cáo cải tiến PDF | R8, nộp bài |

### Không làm (và lý do)

| Không làm | Lý do |
|---|---|
| Huấn luyện lại YOLO, DynUNet, DenseNet | Đề yêu cầu đo, không yêu cầu cải tiến mô hình. GPU 4 GB và 6 giờ không đủ để huấn luyện và đánh giá lại một cách nghiêm túc. |
| Đánh giá lại tiên lượng trên tập test | Đã dùng 2 lần, bị khóa (AGENTS.md). R6 đo out-of-fold trên train+val. |
| Tái chạy con số 97,55% trên 326 ROI | Đã truy được nguồn từ file dự đoán cũ của Đăng, không cần chạy lại. Ghi rõ là số trên valid+test, không độc lập; số chính thức mới là số đo lại. |
| Thu nhãn của bác sĩ thật trong giờ thi | Không có bác sĩ tại chỗ (giả định G3). Dùng mask và hộp chú thích của bộ dữ liệu làm nhãn tham chiếu và nói thẳng nó là gì. Kênh chấm điểm của bác sĩ được sửa để dùng được ngay sau cuộc thi. |
| Đổi luồng an toàn (thẻ đỏ, thẻ vàng, percentile) | Đề không đụng tới. Phần đo chạy ngoài luồng phục vụ bệnh nhân. |
| Đổi `crop_image` sang nới 15% trong app | Chỉ làm nếu thỏa luật quyết định ở mục 6 (task tùy chọn D7). Mặc định không đổi. |

## 4. Tiêu chí hoàn thành (đo bằng máy hoặc thao tác)

| Mã | Tiêu chí | Cách kiểm |
|---|---|---|
| C1 | `backend/evaluation/results/mri_e2e_summary.json` tồn tại, đúng schema ở `plan_chung.md` mục 2.2, `dataset.n_images == 424`, `n_tumor == 326`, `n_normal == 98` (tập BRISC424 của Đăng, xem G8), có khối `clean_subset` | `python -c "import json;d=json.load(open('backend/evaluation/results/mri_e2e_summary.json'));assert d['dataset']['n_images']==424 and d['clean_subset']"` |
| C2 | (Tùy chọn, chỉ khi chạy thêm Roboflow test 142 ảnh) dòng `gt_box_margin15` tái tạo notebook: accuracy = 0,9746 ± 0,0085. Không bắt buộc: lời giải thích 97,46% so với 97,55% đã có từ file dự đoán cũ trong `notebooks/brisc424_mri/references/legacy_report/` | đọc JSON |
| C3 | `duplicates.json` có đủ 4 cặp ở mục 2.3 của `plan_chung.md` | đọc JSON |
| C4 | `segmentation_eval.json` có `dice_mean`, `dice_mean_clean` và `n_leaked` | đọc JSON |
| C5 | `prognosis_ablation.json` có 4 dòng `mri`, `wsi`, `rna`, `clinical`, mỗi dòng có `n`, `c_full`, `c_drop`, `delta`, `delta_ci95` | đọc JSON |
| C6 | `GET /evaluation/summary` trả 200 khi đã đăng nhập, 401 khi chưa đăng nhập; file kết quả thiếu thì khóa tương ứng là `null`, không lỗi 500 | `pytest backend/tests/test_evaluation_api.py` |
| C7 | `POST /records/analysis/image/{id}/validate` với `rating: 6` trả 422 | test trong `test_evaluation_api.py` |
| C8 | Trang `/evaluation` mở được từ Sidebar, hiện đủ 8 khối (`plan_an.md` A2 bước 2), câu giới hạn nằm ở đầu trang; `npx tsc --noEmit` sạch | thao tác và lệnh |
| C9 | Thẻ MRI có 3 hàng sao cho ODAM, Seg-Eigen-CAM, Finer-CAM. Chấm 4 sao cho Finer-CAM thì `/evaluation` hiện `finer_cam` n tăng 1 | thao tác |
| C10 | Bộ test backend không thêm test hỏng so với trạng thái chuẩn của AGENTS.md | lệnh test trong container |
| C11 | README và báo cáo không còn 97,55% hay 93,86% mà thiếu chú thích nguồn | `grep -n "97.55\|93.86" README.md` chỉ ra các dòng có chú thích |
| C12 | Ảnh chụp: trang `/evaluation`, thẻ MRI 3 hàng sao, thẻ vàng ca không u, PDF ca có u, đều được nhìn bằng mắt và lưu ở `docs/hackathon/anh/` | thư mục ảnh |

## 5. Giả định (tự chọn, Đạt sửa nếu sai)

- G1. "Cùng bệnh nhân" ở R3 nghĩa là mọi chặng MRI được đo trên **cùng một tập ảnh (BRISC424, G8)**, không phải mỗi mô hình một tập. Với R6, nghĩa là ΔC-index tính ghép cặp trên **đúng các ca có mô thức đó**, cùng một dự đoán out-of-fold.
- G2. Bộ dữ liệu MRI không có mã bệnh nhân; đơn vị đo là ảnh. Nói thẳng điều này khi bảo vệ.
- G3. **Đã xác nhận (Đạt, 07:55):** không có bác sĩ tham gia trong giờ thi. "Nhãn chuyên gia" tạm dùng hộp và mask chú thích của bộ dữ liệu Roboflow. Đây là nhãn chú thích công khai, chưa ai xác minh là của bác sĩ. Khối "Đánh giá của bác sĩ" trên `/evaluation` sẽ hiện n = 0 hoặc chỉ có đánh giá thử của nhóm; khi bảo vệ nói thẳng là chưa có.
- G4. Ảnh test có nhiều hộp thì nhãn của ảnh lấy theo hộp lớn nhất (thực tế rất ít: 118 hộp trên 116 ảnh). YOLO được tính là "phát hiện đúng" nếu hộp tốt nhất của nó có IoU ≥ 0,5 với bất kỳ hộp nhãn nào.
- G5. Ngưỡng YOLO giữ như app: `confidence_threshold = 0.25` (`backend/ai_core/architectures/yolo_net.py:14`).
- G6. Script đo chạy được bằng CPU trong container backend; ước lượng 424 ảnh × 3–5 giây ≈ 20–35 phút (GPU nhanh hơn). Có GPU thì nhanh hơn.
- G7. **Đã xác nhận:** "Báo cáo cải tiến PDF/Word" là một file mới `docs/hackathon/bao_cao_cai_tien.md`, xuất ra **Word (.docx)** bằng pandoc, không sửa file báo cáo Word cũ của chặng trước.
- G8. **Đã xác nhận (Đạt, 28/11 sau 09:25): tập đo MRI chính là BRISC424 do Đăng dựng**, thay cho Roboflow test 142 ảnh của bản spec đầu. Lý do chấp nhận: có mặt nạ trên cùng ảnh (đo được phát hiện, phân đoạn, XAI trên một tập), có 98 ảnh không u (bộ cũ chỉ 26), cơ cấu khớp tập 424 của báo cáo cũ. Hạn chế phải nói thẳng: Đăng tự đo thấy 272/424 ảnh gần trùng ảnh train (dHash ≤ 6) nên tập không độc lập; hộp nhãn là hộp bao quanh mặt nạ, không phải hộp do người vẽ riêng; `patient_id` trống vì không có mã bệnh nhân gốc.
- G9. Router `GET /evaluation/summary` (task D4) do Đạt viết thay Đăng để Đăng dồn vào chạy mô hình; commit trên `main`. Đăng không viết lại.

## 6. Giao thức đo (khóa trước khi chạy; commit cùng spec)

- Tập đo MRI chính: **BRISC424** (424 ảnh Đăng dựng từ BRISC 2025, seed 42; 116 glioma, 102 meningioma, 108 pituitary, 98 không u). Số chính thức báo trên **tập con không bị cờ gần trùng train (dHash ≤ 6)**, đồng thời báo toàn bộ 424 kèm cảnh báo. Roboflow test 142 ảnh là tùy chọn (chỉ khi còn thời gian). Không dùng `valid` của Roboflow để báo cáo.
- Ngưỡng cố định: YOLO conf 0,25; ROI đúng khi IoU ≥ 0,5; dHash 64 bit, gần trùng khi khoảng cách Hamming ≤ 6; pointing game là đỉnh heatmap rơi trong vùng tham chiếu; energy là tỷ lệ tổng heatmap nằm trong vùng tham chiếu.
- Khoảng tin cậy: Wilson 95% cho tỷ lệ; bootstrap 1000 mẫu, seed 0, cho ΔC-index ghép cặp.
- Tiên lượng R6: cấu hình đã triển khai (1000 gen phương sai lớn nhất, 23 epoch, 5 seed, ensemble trung bình), đúng 5 fold của `make_folds` (`research/prognosis/cv.py:59`), RNA mã hóa lại theo từng fold bằng `with_rna`. Mỗi fold train một lần, rồi dự đoán phần giữ lại ở 5 trạng thái: đủ mô thức, bỏ MRI, bỏ WSI, bỏ RNA, bỏ lâm sàng. Báo cáo trên tập con có mô thức đó. **Phương án khi chạy quá 40 phút:** dừng, chạy lại với 1 seed (seed 0) và ghi rõ là 1 seed. Không chọn cấu hình nào dựa trên kết quả này.
- Luật D7 (đổi crop trong app, tùy chọn): chỉ đổi `crop_image` sang nới 15% nếu trên **valid** (282 ảnh) accuracy end-to-end tăng ≥ 1 điểm phần trăm **và** không lớp nào giảm quá 2 điểm. Nếu đổi, báo cáo test cả trước và sau, ghi rõ quyết định dựa trên valid.
- Mọi con số đưa vào README, báo cáo và slide phải lấy từ `backend/evaluation/results/*.json`, ghi kèm tên file.

## 7. An toàn sản phẩm (giữ nguyên)

- Script đo gọi trực tiếp các mô hình (`detector.predict`, `segmentor.predict`, `classifier.predict`) và không đi qua API, nên không tạo bản ghi bệnh nhân, không ghi DB, không đổi `mri_safety_fields`.
- Ảnh không u mà YOLO không ra hộp được đếm là "chuyển bác sĩ xác nhận (thẻ vàng)", **không** tính là "chẩn đoán đúng âm tính". Hàng này trong bảng lỗi ghi rõ điều đó.
- Tiên lượng chỉ báo ΔC-index (khả năng xếp hạng), không đưa ra xác suất sống còn nào.
- Trang `/evaluation` mở đầu bằng câu giới hạn ở mục 8.

## 8. Câu giới hạn dùng thống nhất (UI, PDF, báo cáo)

> NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. Số liệu dưới đây đo trên bộ dữ liệu công khai (Roboflow, BRISC 2025, TCGA/CPTAC), đơn vị là ảnh, chưa có thẩm định lâm sàng tiền cứu và chưa có nhãn do bác sĩ xác minh.

## 9. Rủi ro

| Rủi ro | Khả năng | Ứng phó |
|---|---|---|
| Kết quả end-to-end thấp hơn hẳn 97% (do crop lệch, bỏ sót) | Cao | Đây là mục đích của đề. Trình bày thẳng, kèm phân rã lỗi theo chặng. |
| Lệch API khi gọi XAI ngoài pipeline (chữ ký `generate`) | Trung bình | Plan đã ghi đúng chữ ký đã đọc. Nếu XAI lỗi trên ảnh nào thì ghi `null` cho ảnh đó, không dừng cả lần chạy. |
| Ablation tiên lượng chạy lâu | Trung bình | Phương án 1 seed ở mục 6. Đạt chạy trên máy có GPU và dữ liệu. |
| Đăng không có dữ liệu trên máy | Chắc chắn | Đạt chép 2 zip (151 MB) qua USB hoặc Drive lúc 08:00. Dữ liệu tiên lượng chỉ chạy ở máy Đạt. |
| Hạn mức agent của Đăng hết trước 10:30 | Trung bình | Thứ tự task đã xếp để D1–D3 tạo ra số liệu chính trước. D4–D6 có thể chuyển cho Đạt theo bảng sở hữu file. |
| Hội đồng hỏi "vậy 97,55% là sai à?" | Cao | Xem mục 10, câu trả lời soạn sẵn. |

## 10. Cách chứng minh khi bảo vệ

**Ca demo (theo thứ tự):**
1. Mở `/evaluation`: đọc câu giới hạn, rồi bảng lỗi theo chặng (mấy ảnh mất ở phát hiện, ở ROI, ở phân loại) và con số end-to-end có khoảng tin cậy.
2. Khối "Đối soát số liệu": 97,46% (notebook, 118 ROI theo hộp nhãn) so với 97,55% (báo cáo, 326 ROI, chưa có nguồn) so với số app đo được (hộp YOLO). Chỉ ra lệch crop.
3. Khối kiểm trùng: rò rỉ ở bộ phân đoạn, Dice trước và sau khi loại ảnh trùng.
4. Khối tiên lượng: ΔC-index khi bỏ từng mô thức, trên đúng các ca có mô thức đó.
5. Mở ca `DEMO-KHONG-U`: thẻ vàng vẫn chờ bác sĩ. Mở một ca có u: chấm Finer-CAM 4 sao, quay lại `/evaluation` thấy n tăng.
6. Tải PDF ca có u: câu giới hạn có trên PDF.

**Ảnh:** `docs/hackathon/anh/` (C12). **Số liệu:** chỉ từ `backend/evaluation/results/*.json`.

**Điểm yếu còn lại, cách nói thẳng:**
- "Đơn vị là ảnh, không phải bệnh nhân; bộ dữ liệu không có mã bệnh nhân nên không loại trừ được hai ảnh cùng một người ở hai tập khác nhau. Kiểm trùng pixel chỉ bắt được ảnh gần như y hệt."
- "Nhãn tham chiếu cho XAI là chú thích của bộ dữ liệu công khai, chưa phải nhãn bác sĩ. Kênh để bác sĩ chấm từng phương pháp đã sửa xong. Đến lúc này có n đánh giá." (n đọc trên trang.)
- "97,55% là số trên 326 ảnh có u của valid+test gộp, ROI cắt theo hộp nhãn. Valid đã dùng để chọn checkpoint nên số đó lạc quan. Số độc lập hơn là 97,46% trên riêng tập test (118 ROI). Cả hai là trần trên của bộ phân loại vì cắt theo hộp nhãn, không phải hiệu năng của cả hệ thống."
- "Ablation tiên lượng đo out-of-fold trên train+val vì tập test đã khóa sau 2 lần dùng. Số ca có WSI và RNA ít (khoảng 150–180 ca) nên khoảng tin cậy rộng."
