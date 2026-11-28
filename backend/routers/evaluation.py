"""Router đánh giá lâm sàng: gom các file kết quả đo và thống kê đánh giá XAI của bác sĩ.

Các file JSON do script đo (backend/scripts, research/prognosis) ghi vào backend/evaluation/results/.
Endpoint chỉ đọc, không tính lại số liệu và không ghi gì vào DB.
"""

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy import case, func
from sqlalchemy.orm import Session

import crud
import models
from database import get_db
from utils import get_current_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])

RESULTS_DIR: Path = Path(__file__).resolve().parents[1] / "evaluation" / "results"

# Khóa trong response -> tên file kết quả. Chỉ những khóa này được phép đọc (chặn đường dẫn tùy ý).
RESULT_FILES = {
    "mri_e2e": "mri_e2e_summary.json",
    "segmentation": "segmentation_eval.json",
    "duplicates": "duplicates.json",
    "prognosis_ablation": "prognosis_ablation.json",
    "reconciliation": "metric_reconciliation.json",
}

LIMITATIONS_TEXT = (
    "NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập. "
    "Số liệu dưới đây đo trên bộ dữ liệu công khai (Roboflow, BRISC 2025, TCGA/CPTAC), đơn vị là ảnh, "
    "chưa có thẩm định lâm sàng tiền cứu và chưa có nhãn do bác sĩ xác minh."
)

HIGH_RATING = 4


def load_result(name: str) -> dict | None:
    """Đọc một file kết quả theo khóa trong RESULT_FILES.

    Args:
        name: khóa như "mri_e2e", "duplicates".

    Returns:
        Nội dung JSON (dict), hoặc None nếu khóa lạ, file thiếu, JSON hỏng hoặc không phải object.
    """
    filename = RESULT_FILES.get(name)
    if filename is None:
        return None
    path = RESULTS_DIR / filename
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("Không đọc được %s: %s", path, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("%s không phải JSON object", path)
        return None
    return data


def expert_xai_stats(db: Session, user_id: int | None) -> dict:
    """Thống kê đánh giá XAI của bác sĩ theo phương pháp, chỉ trên ảnh của bệnh nhân do user_id sở hữu.

    Returns:
        {"total": int, "by_method": [{heatmap_method, n, mean_rating, share_ge4}]} sắp xếp theo heatmap_method.
    """
    if user_id is None:
        return {"total": 0, "by_method": []}
    # SUM(CASE ...) chạy được trên cả PostgreSQL và SQLite; PostgreSQL không có sum(boolean).
    ge4 = func.sum(case((models.ExpertValidation.rating >= HIGH_RATING, 1), else_=0))
    rows = (
        db.query(
            models.ExpertValidation.heatmap_method,
            func.count(models.ExpertValidation.id),
            func.avg(models.ExpertValidation.rating),
            ge4,
        )
        .join(models.Image, models.ExpertValidation.image_id == models.Image.id)
        .join(models.Patient, models.Image.patient_id == models.Patient.id)
        .filter(models.Patient.owner_user_id == user_id)
        .group_by(models.ExpertValidation.heatmap_method)
        .order_by(models.ExpertValidation.heatmap_method)
        .all()
    )
    by_method = [
        {
            "heatmap_method": method,
            "n": int(n),
            "mean_rating": round(float(avg), 4),
            "share_ge4": round(int(high or 0) / int(n), 4),
        }
        for method, n, avg, high in rows
    ]
    return {"total": sum(item["n"] for item in by_method), "by_method": by_method}


@router.get("/summary")
def get_evaluation_summary(
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> dict:
    """Trả toàn bộ số liệu đánh giá: file kết quả (null nếu thiếu), thống kê bác sĩ và câu giới hạn."""
    summary: dict = {key: load_result(key) for key in RESULT_FILES}
    summary["expert_xai"] = expert_xai_stats(db, crud.current_user_id(current_user))
    summary["limitations"] = LIMITATIONS_TEXT
    return summary
