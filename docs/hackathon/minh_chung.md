# Minh chứng cải tiến: đã đổi gì, vì sao, bằng chứng gì

Nộp làm "Link minh chứng cải tiến". Mọi số liệu lấy từ `backend/evaluation/results/*.json`; ảnh ở `docs/hackathon/anh/`. Chỗ `[[ĐIỀN]]` điền sau khi có số đo (lệnh kiểm còn sót ở cuối file).

> NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. Số liệu đo trên bộ dữ liệu công khai, đơn vị là ảnh, chưa có thẩm định lâm sàng tiền cứu và chưa có nhãn do bác sĩ xác minh.

## 1. Bảng tóm tắt

| # | Đã đổi gì | Vì sao | Bằng chứng |
|---|---|---|---|
| 1 | Đo end-to-end trên BRISC424 (424 ảnh), có bảng lỗi theo từng chặng | Chỉ số từng mô-đun không cho biết sai số tích lũy của cả dây chuyền | `mri_e2e_summary.json`; ảnh `01_evaluation_top.png` |
| 2 | Đối soát số liệu: 97,46% (chỉ test) và 97,55% (valid+test) đã giải thích được, rút 93,86% | Hai con số DenseNet đo trên hai tập khác nhau; 93,86% không truy được nguồn | `metric_reconciliation.json`; ảnh `05_evaluation_reconciliation.png`; `README.md` |
| 3 | Kiểm trùng theo pixel giữa train và test của ba mô hình | Bộ phân đoạn có 91/99 tên ảnh gốc của test nằm trong train (kiểm theo tên) | `duplicates.json`; `segmentation_eval.json`; ảnh `04_evaluation_dup_ablation.png` |
| 4 | So sánh ba cách cắt ROI | Notebook cắt theo hộp nhãn nới 15%, sản phẩm cắt theo hộp YOLO không nới | `mri_e2e_summary.json` (`classification_by_crop`); ảnh `03_evaluation_crop_xai.png` |
| 5 | Ablation tiên lượng out-of-fold, ghép cặp trên đúng ca có mô thức, lặp 3 seed chia fold | Ablation cũ tắt WSI trên cả 135 ca test trong khi chỉ 24 ca có WSI; tập test đã khóa | `prognosis_ablation.json`, `prognosis_ablation_robustness.json`; commit `019aa33`, `95751ff`, `712bc9c` |
| 6 | Kiểm XAI với vùng chú thích (ODAM, Seg-Eigen-CAM, Finer-CAM) | Chưa ai đo bản đồ nhiệt có trùng vùng u hay không | `mri_e2e_summary.json` (`xai_vs_annotation`), `segmentation_eval.json` |
| 7 | Sửa nút chấm XAI: chấm riêng từng phương pháp, kiểm tra rating 1–5 | Mọi đánh giá của bác sĩ đều bị ghi là `gradcam`; `rating` nhận giá trị bất kỳ | Ảnh `06_mri_card_xai_rating.png`; commit `8a0fccd`; `test_expert_validation_schema.py` |
| 8 | Trang `/evaluation` và `GET /evaluation/summary` | Đưa toàn bộ bằng chứng vào sản phẩm, kèm câu giới hạn ở đầu trang | Ảnh `01`–`05` |

Không đổi: thẻ đỏ MRI không đọc được, thẻ vàng ca không u, tiên lượng chỉ percentile (ảnh `07`, `08`).

## 2. Kịch bản demo (khoảng 5 phút)

1. **Mở `/evaluation`.** Đọc câu giới hạn. Chỉ bảng lỗi theo chặng: [[ĐIỀN: mất bao nhiêu ảnh ở phát hiện, ở ROI, ở phân loại]]. Đọc accuracy end-to-end kèm khoảng tin cậy: [[ĐIỀN]].
2. **Khối "Đối soát số liệu".** 97,46% (notebook, 118 ROI cắt theo hộp nhãn) khác 97,55% (báo cáo, 326 ảnh có u của valid+test gộp, không độc lập vì valid dùng chọn checkpoint). Số đo lại trên chính sản phẩm là [[ĐIỀN]].
3. **Khối "So sánh cách cắt ROI".** Cùng mô hình phân loại, đổi cách cắt thì accuracy từ [[ĐIỀN]] xuống [[ĐIỀN]].
4. **Khối "Kiểm trùng dữ liệu".** Bộ phân đoạn có [[ĐIỀN]] ảnh test gần trùng train; Dice từ [[ĐIỀN]] còn [[ĐIỀN]] sau khi loại.
5. **Khối "Tiên lượng khi bỏ mô thức".** Bỏ RNA giảm 0,0988 C-index (178 ca), bỏ MRI giảm 0,0636 (730 ca), bỏ lâm sàng giảm 0,0377 (764 ca), bỏ WSI không phân biệt được với 0 (151 ca).
6. **Mở ca `DEMO-KHONG-U`:** thẻ vàng, vẫn chờ bác sĩ. **Mở ca có u:** chấm Finer-CAM, quay lại `/evaluation` thấy số lượt tăng. (Trước giờ demo xóa các đánh giá thử, xem mục 5.)
7. **Tải PDF ca có u:** câu giới hạn có trên PDF, giờ là GMT+7.

## 3. Câu hỏi dự kiến và cách trả lời

| Hội đồng hỏi | Trả lời |
|---|---|
| "97,55% là sai à?" | "Không sai nhưng đo trên tập khác. 97,55% là 318/326 ảnh có u của tập valid+test gộp; valid đã dùng để chọn checkpoint nên số hơi lạc quan. 97,46% là riêng tập test, 118 ROI. Cả hai cắt ROI theo hộp nhãn nên là trần trên của bộ phân loại, không phải hiệu năng của cả hệ thống." |
| "Vậy hệ thống chính xác bao nhiêu?" | "Trên tập BRISC424 đã loại ảnh gần trùng train, đúng đầu-cuối [[ĐIỀN]], khoảng tin cậy [[ĐIỀN]]. Phần lớn sai số đến từ [[ĐIỀN: chặng nào]]." |
| "Có rò rỉ dữ liệu không?" | "Bộ phát hiện không trùng giữa train và test. Bộ phân đoạn có [[ĐIỀN]] ảnh test gần trùng train nên Dice 93,91% ban đầu bị thổi phồng; chúng em báo cả hai số." |
| "Đơn vị là bệnh nhân hay ảnh?" | "Là ảnh. Bộ dữ liệu MRI công khai không có mã bệnh nhân nên không loại trừ được hai ảnh của cùng một người ở hai tập. Ablation tiên lượng thì ghép cặp theo bệnh nhân vì bộ đó có mã." |
| "Nhãn chuyên gia đâu?" | "Chưa có bác sĩ chấm trong thời gian thi. Vùng tham chiếu cho XAI là chú thích của bộ dữ liệu công khai. Kênh bác sĩ chấm theo từng phương pháp đã sửa xong và hiện số lượt trên trang `/evaluation`." |
| "Sao không đo tiên lượng trên tập test?" | "Tập test đã dùng hai lần, mọi lần đo thêm làm số liệu bị lạc quan, nên khóa. Chúng em đo out-of-fold trên train+val." |
| "Bỏ WSI không đổi gì, vậy WSI vô ích?" | "Không kết luận vậy. Chỉ 151 ca có WSI, khoảng tin cậy của Δ từ −0,023 đến +0,0125 chứa 0, tức chưa đo được đóng góp." |
| "Hai module có cùng bệnh nhân không?" | "Không. Hai bộ dữ liệu độc lập, không có khóa nối. Chúng em nói rõ điều này thay vì ghép giả." |

## 4. Điểm yếu còn lại (nói thẳng)

- Tập đo MRI nhỏ, và 272/424 ảnh bị cờ gần trùng ảnh huấn luyện nên số chính thức chỉ tính trên phần còn lại.
- Nhãn XAI chưa phải nhãn bác sĩ.
- Chưa có kiểm chứng ngoài tập dữ liệu công khai, chưa có thẩm định lâm sàng tiền cứu.
- Ablation đo trên 3 seed chia fold: dấu ổn định với MRI, RNA, lâm sàng; WSI đổi dấu. Độ lớn của lâm sàng dao động (Δ −0,0377 đến −0,0180).
- [[ĐIỀN: điểm yếu phát sinh khi có số đo, ví dụ chặng nào còn kém]]

## 5. Dọn trước khi demo (12:00–12:40)

- [ ] Xóa các đánh giá thử trong bảng `expert_validations` do kiểm thử tạo (An đã tạo 1 dòng cho ảnh số 6, Finer-CAM 4 sao), hoặc nói rõ đó là đánh giá thử của nhóm.
- [ ] `docker compose -f docker-compose.local.yml up -d --force-recreate backend worker frontend`, đăng nhập lại, mở đủ 4 ca demo.
- [ ] Mở `/evaluation` (không `?mock=1`), xác nhận mọi khối có số thật, không còn "Dữ liệu minh họa".
- [ ] Mở PDF thật: không chữ đè ô, giờ đúng GMT+7.
- [ ] Xuất báo cáo: `pandoc docs/hackathon/bao_cao_cai_tien.md -o docs/hackathon/bao_cao_cai_tien.docx`, mở file Word xem bảng không vỡ.
- [ ] Nộp 4 link HTTPS: mã nguồn, sản phẩm chạy thử, báo cáo, minh chứng (trang này).

## 6. Lệnh kiểm còn sót chỗ điền

```bash
grep -n "\[\[ĐIỀN" docs/hackathon/bao_cao_cai_tien.md docs/hackathon/minh_chung.md   # phải rỗng trước khi nộp
grep -n "97.55\|93.86" README.md   # mỗi dòng còn lại phải có chú thích nguồn hoặc nhãn "rút"
```
