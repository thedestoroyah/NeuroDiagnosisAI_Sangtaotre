# AGENTS.md

Hướng dẫn cho AI agent (Claude Code, Codex, Gemini CLI...) làm việc trong repo này. Đọc hết trước khi sửa code.

## Dự án

NeuroDiagnosis AI: hệ thống web hỗ trợ bác sĩ chẩn đoán và tiên lượng u não.
- Chẩn đoán MRI: YOLOv11 (phát hiện) → DynUNet (phân đoạn) → DenseNet169 (phân loại), kèm XAI (ODAM, Seg-Eigen-CAM, Finer-CAM).
- Tiên lượng đa mô thức (MRI, WSI, RNA, lâm sàng): CoxPH, ensemble 5 seed (v2), chỉ hiện percentile nguy cơ, không hiện xác suất sống còn vì chưa đạt hiệu chuẩn.
- Backend FastAPI + Celery + Redis + PostgreSQL + MinIO; frontend Next.js (TypeScript); Chatbox Agent dùng LangGraph + Gemini.

## Lệnh thường dùng

Chạy toàn bộ bằng Docker (CPU, không cần cài Python hay Node trên máy):

```bash
docker compose -f docker-compose.local.yml up -d     # web: localhost:3000, API: localhost:8001
docker compose -f docker-compose.local.yml logs --tail 100 backend worker
docker compose -f docker-compose.local.yml up -d --force-recreate worker   # sau khi sửa code worker hoặc .env
```

Backend trong container mount thẳng mã nguồn và tự nạp lại; frontend chạy chế độ dev, cũng tự nạp lại.

Test:

```bash
# Nếu có .venv (Python 3.10) ở thư mục gốc repo:
cd backend && ../.venv/bin/python -m pytest -q tests
# Nếu không có .venv, chạy trong container (cần Internet lần đầu để cài pytest).
# BẮT BUỘC đặt DATABASE_URL sang SQLite, nếu không test treo vì nối vào PostgreSQL thật của container:
docker compose -f docker-compose.local.yml exec -T backend sh -c 'pip install -q pytest && DATABASE_URL=sqlite+pysqlite:///:memory: python -m pytest -q -p no:cacheprovider tests --ignore=tests/test_feature_schema_rna.py --ignore=tests/test_image_parity.py'
# Kiểm tra kiểu frontend:
docker compose -f docker-compose.local.yml exec -T frontend npx tsc --noEmit
# Kiểm tra môi trường và nạp model:
python backend/scripts/check_local_setup.py --load-models
```

Trạng thái chuẩn:
- Với `.venv`: 118 passed, 4 failed. 4 test hỏng là các test trong `tests/test_neuroboard_api.py`, hỏng từ trước và ngoài phạm vi mọi việc đang làm. Không cần sửa chúng.
- Trong container (đã bỏ 2 file cần dữ liệu `research/` mà container không mount): 104 passed, 5 failed, 1 skipped. 5 test hỏng gồm 4 test NeuroBoard nói trên và `test_clinical_parity.py::RnaReadTest::test_rna_series_keeps_n_star`, cũng cần dữ liệu trong `research/`. Đừng cố sửa chúng.
- Thấy thêm test hỏng nào khác thì đó là do thay đổi của bạn.

## Bản đồ repo

| Đường dẫn | Việc |
|---|---|
| `backend/main.py` | Điểm vào FastAPI, đăng ký router |
| `backend/routers/` | `analysis.py` (kết quả, PDF, xác nhận), `records.py` (bệnh nhân, lịch sử), `upload.py`, `inference.py`, `multimodal.py`, `auth.py`, `admin.py` |
| `backend/task.py`, `celery_app.py` | Tác vụ suy luận bất đồng bộ |
| `backend/prognosis_payload.py` | **Quy tắc duy nhất** gộp kết quả MRI và tiên lượng. Mọi chỗ đọc `risk_score`, `survival_curve_data`, `prognosis_meta` từ task phải đi qua module này |
| `backend/ai_core/feature_schema.py` | Nguồn duy nhất cho cách mã hóa lâm sàng, RNA, ảnh |
| `backend/ai_core/pipeline.py` | Pipeline MRI và tiên lượng |
| `backend/ai_core/architectures/` | Mô hình, ensemble, Grad-CAM |
| `backend/ai_core/weights/` | Trọng số (`.pth` qua Git LFS). **Không sửa, không commit lại** |
| `backend/agent/` | Chatbox Agent (LangGraph) |
| `backend/models.py`, `schemas.py`, `crud.py` | Bảng dữ liệu, schema API, truy vấn |
| `frontend/src/app/(dashboard)/` | Các trang: `upload`, `patients`, `results/[patientId]`, `reports`, `history`, `neuroboard` |
| `frontend/src/components/ai/MriResultCard.tsx` | Thẻ kết quả MRI (thẻ đỏ, thẻ vàng, thẻ tiên lượng) |
| `frontend/src/lib/api.ts` | Client gọi API dùng chung |
| `research/prognosis/` | Huấn luyện, CV, đánh giá tiên lượng |
| `docs/cai_tien/` | Minh chứng, kế hoạch và kết quả thực nghiệm |

## Quy tắc code

- Docstring và comment viết **tiếng Việt**. Tên biến, hàm, lớp giữ tiếng Anh. Comment giải thích "tại sao", không dịch lại từng dòng code.
- Commit theo dạng `type: mô tả`, với type là `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`.
- Hàm công khai và logic không hiển nhiên cần docstring nói rõ làm gì, đầu vào, đầu ra.
- Không hardcode key hay mật khẩu. Cấu hình lấy từ `.env` (đã bị git bỏ qua). Không commit `.env`.
- Dữ liệu từ ngoài (request, file tải lên) phải kiểm tra ở biên hệ thống.
- Tính năng mới cần test đi kèm; sửa lỗi nên có test tái hiện lỗi.

## Quy tắc an toàn của sản phẩm (không được làm hỏng)

- MRI không đọc được tuyệt đối không được trả "không phát hiện u". Trả thẻ đỏ "Không đọc được MRI, chưa có kết luận" và API từ chối xuất PDF (HTTP 409).
- MRI không có u: thẻ vàng, chờ bác sĩ xác nhận, PDF ghi "CHƯA CÓ KẾT LUẬN", không tính điểm nguy cơ.
- Tiên lượng chỉ hiển thị percentile tương đối kèm câu giới hạn, không trình bày thành xác suất sống còn.
- **Không chạy `research/prognosis/evaluate.py` trên tập test.** Tập test đã dùng 2 lần, mọi `runs*/test_report.json` là khóa. Chỉ dùng cờ `--rehearse` (chạy trên tập val).

## Làm việc nhóm (nhiều người cùng đẩy lên một repo)

- Chỉ sửa những file và thư mục được giao trong plan. Cần sửa ngoài phạm vi thì dừng và báo người điều phối.
- Các file dùng chung chỉ người điều phối được sửa: `backend/main.py`, `backend/database.py`, `frontend/src/lib/api.ts`, `backend/ai_core/feature_schema.py`, `backend/models.py`, `backend/schemas.py`, `docker-compose*.yml`, `README.md`, `AGENTS.md`, `.gitignore`. Cần thêm gì vào đó thì ghi rõ cần gì và nhờ người điều phối.
- Mỗi người làm trên nhánh riêng, đặt tên theo `<tên>/<việc>`. `git pull --rebase` trước khi push. Commit nhỏ, push thường xuyên.
- Không format lại hay đổi tên file không liên quan. Không đổi style cả file chỉ vì quen tay.
- Các file lớn dễ xung đột, tránh hai người cùng sửa: `backend/routers/analysis.py` (~1900 dòng), `backend/routers/records.py` (~1150 dòng), `frontend/src/components/ai/MriResultCard.tsx` (~950 dòng), `frontend/src/app/(dashboard)/upload/page.tsx` (~1000 dòng), `frontend/src/components/agent/AgentFloatingWidget.tsx` (~1200 dòng). Nếu buộc phải sửa file thuộc nhóm này mà plan không giao cho mình, hỏi trước.
- File `backend/ai_core/utils/gene_symbol_cache.json` do app tự ghi khi chạy giải thích RNA. Nếu git báo đã sửa thì chạy `git checkout -- backend/ai_core/utils/gene_symbol_cache.json` trước khi pull, và không commit nó.
- Thêm bảng hoặc cột DB: sửa `backend/models.py` và thêm câu `CREATE TABLE IF NOT EXISTS` hoặc `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` vào danh sách `migrations` trong `backend/database.py` (chạy lúc khởi động). Thư mục `backend/migrations/` chỉ là ghi chép cũ, app không chạy nó.
- Endpoint mới nên đặt trong file router mới (`backend/routers/<tên>.py`) rồi nhờ người điều phối đăng ký trong `main.py`, thay vì thêm vào các file router lớn.
- Bản clone mới không có `.venv` (bị git bỏ qua). Chạy test theo cách trong container ở trên, hoặc tự tạo `.venv` Python 3.10 rồi cài `backend/requirements.txt` và `pytest`.
- Không commit file `.pyc` hay thư mục `__pycache__` (đã nằm trong `.gitignore`).
- Chỉ push khi test liên quan pass. Không push code làm hỏng bản đang chạy được.

## Môi trường

- Python 3.10 (torch 2.5.1). Python hệ thống mới hơn có thể thiếu torch và pandas, đừng dùng.
- Lần đầu chạy, backend cần Internet để tải trọng số DenseNet121 ImageNet.
- Gemini và Hugging Face chỉ cần cho Chatbox và phần diễn giải bằng LLM. Chẩn đoán MRI và tiên lượng chạy được không cần key.
- Build image backend chậm do mirror Debian: thêm dòng `DEBIAN_MIRROR=<url mirror gần bạn>` vào `.env`, docker compose truyền biến này vào lúc build.
