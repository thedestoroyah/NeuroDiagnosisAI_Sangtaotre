"""GET /evaluation/summary: đọc file kết quả, chịu được file thiếu/hỏng, thống kê đánh giá XAI của bác sĩ."""

import os

os.environ.setdefault("DATABASE_URL", "sqlite+pysqlite:///:memory:")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import models
from database import Base, get_db
from routers import evaluation
from routers.analysis import router as analysis_router
from utils import get_current_user

LIMITATION_START = "NeuroDiagnosis AI là công cụ hỗ trợ bác sĩ, không phải công cụ chẩn đoán độc lập."


def _db():
    engine = create_engine("sqlite+pysqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def _client(db, identity):
    app = FastAPI()
    app.include_router(evaluation.router)
    app.include_router(analysis_router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_current_user] = lambda: identity
    return TestClient(app)


def _owner_image(db, name):
    owner = models.User(username=name, hashed_password="hash", role="doctor")
    db.add(owner)
    db.flush()
    patient = models.Patient(owner_user_id=owner.id, patient_external_id=f"P-{name}", age=50, gender="F")
    db.add(patient)
    db.flush()
    image = models.Image(patient_id=patient.id, modality="MRI", file_path=f"/medical-data/{name}.png")
    db.add(image)
    db.flush()
    return owner, image


def _rate(db, owner, image, method, rating):
    db.add(models.ExpertValidation(image_id=image.id, user_id=owner.id, rating=rating, heatmap_method=method))


def test_summary_returns_files_and_limitations(tmp_path, monkeypatch):
    (tmp_path / "duplicates.json").write_text('{"schema_version": 1, "pairs": []}', encoding="utf-8")
    monkeypatch.setattr(evaluation, "RESULTS_DIR", tmp_path)
    db = _db()
    owner, _ = _owner_image(db, "a")
    db.commit()

    with _client(db, {"sub": str(owner.id), "role": "doctor"}) as client:
        response = client.get("/evaluation/summary")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["duplicates"] == {"schema_version": 1, "pairs": []}
    assert body["mri_e2e"] is None
    assert body["segmentation"] is None
    assert body["prognosis_ablation"] is None
    assert body["reconciliation"] is None
    assert body["expert_xai"] == {"total": 0, "by_method": []}
    assert body["limitations"].startswith(LIMITATION_START)


def test_summary_handles_missing_and_corrupt_files(tmp_path, monkeypatch):
    (tmp_path / "mri_e2e_summary.json").write_text("{hỏng", encoding="utf-8")
    (tmp_path / "segmentation_eval.json").write_text("[1, 2]", encoding="utf-8")  # hợp lệ nhưng không phải object
    monkeypatch.setattr(evaluation, "RESULTS_DIR", tmp_path)
    db = _db()
    owner, _ = _owner_image(db, "a")
    db.commit()

    with _client(db, {"sub": str(owner.id), "role": "doctor"}) as client:
        response = client.get("/evaluation/summary")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mri_e2e"] is None
    assert body["segmentation"] is None


def test_expert_xai_groups_by_method_for_owner_only():
    db = _db()
    owner, image = _owner_image(db, "a")
    other, other_image = _owner_image(db, "b")
    _rate(db, owner, image, "finer_cam", 5)
    _rate(db, owner, image, "finer_cam", 3)
    _rate(db, owner, image, "odam", 4)
    _rate(db, other, other_image, "finer_cam", 1)  # của người khác, không được tính
    db.commit()

    stats = evaluation.expert_xai_stats(db, owner.id)

    assert stats["total"] == 3
    assert stats["by_method"] == [
        {"heatmap_method": "finer_cam", "n": 2, "mean_rating": 4.0, "share_ge4": 0.5},
        {"heatmap_method": "odam", "n": 1, "mean_rating": 4.0, "share_ge4": 1.0},
    ]


def test_expert_xai_share_ge4_counts_ratings_3_4_5():
    db = _db()
    owner, image = _owner_image(db, "a")
    for rating in (3, 4, 5):
        _rate(db, owner, image, "finer_cam", rating)
    db.commit()

    stats = evaluation.expert_xai_stats(db, owner.id)

    assert stats["by_method"] == [{"heatmap_method": "finer_cam", "n": 3, "mean_rating": 4.0, "share_ge4": 0.6667}]
    assert stats["total"] == 3


def test_load_result_rejects_unknown_name():
    assert evaluation.load_result("../../etc/passwd") is None


def test_validate_rejects_out_of_range_rating_and_unknown_method():
    db = _db()
    owner, image = _owner_image(db, "a")
    db.commit()
    identity = {"sub": str(owner.id), "role": "doctor"}
    with _client(db, identity) as client:
        url = f"/records/analysis/image/{image.id}/validate"
        assert client.post(url, json={"rating": 6, "heatmap_method": "odam"}).status_code == 422
        assert client.post(url, json={"rating": 0, "heatmap_method": "odam"}).status_code == 422
        assert client.post(url, json={"rating": 3, "heatmap_method": "foo"}).status_code == 422
        assert client.post(url, json={"rating": 3, "heatmap_method": "finer_cam"}).status_code == 200
