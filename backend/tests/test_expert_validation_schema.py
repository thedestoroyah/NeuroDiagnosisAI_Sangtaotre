"""Đánh giá XAI của bác sĩ: rating phải trong 1-5 và phương pháp phải thuộc danh sách đã biết."""
import os
os.environ.setdefault("DATABASE_URL", "sqlite+pysqlite:///:memory:")
import pytest
from pydantic import ValidationError
import schemas
def test_ok():
    schemas.ExpertValidationCreate(rating=5, heatmap_method="finer_cam")
    schemas.ExpertValidationCreate(rating=1, heatmap_method="gradcam")
@pytest.mark.parametrize("r,m", [(6,"odam"),(0,"odam"),(3,"foo")])
def test_bad(r,m):
    with pytest.raises(ValidationError):
        schemas.ExpertValidationCreate(rating=r, heatmap_method=m)
