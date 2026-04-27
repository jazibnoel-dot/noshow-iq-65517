"""tests/test_api.py — Integration tests for FastAPI endpoints."""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from noshow_iq.api import app

VALID_INPUT = {
    "age": 32,
    "gender": "F",
    "scholarship": 0,
    "hipertension": 0,
    "diabetes": 0,
    "alcoholism": 0,
    "handcap": 0,
    "sms_received": 1,
    "days_until_appointment": 5,
}

MOCK_RESULT = {
    "risk_level": "low",
    "no_show_probability": 0.18,
    "recommendation": "Standard reminder 1 day before is sufficient.",
}


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ── Health checks ────────────────────────────────────────────────────────────

def test_root_ok(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health_has_required_fields(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert "model_loaded" in body
    assert "db_connected" in body
    assert "timestamp" in body


# ── /predict ─────────────────────────────────────────────────────────────────

def test_predict_valid_returns_200(client):
    with patch("noshow_iq.api._model", MagicMock()), \
         patch("noshow_iq.api.predict", return_value=MOCK_RESULT), \
         patch("noshow_iq.api.database.save_prediction", return_value=None):
        r = client.post("/predict", json=VALID_INPUT)
    assert r.status_code == 200


def test_predict_risk_level_valid(client):
    with patch("noshow_iq.api._model", MagicMock()), \
         patch("noshow_iq.api.predict", return_value=MOCK_RESULT), \
         patch("noshow_iq.api.database.save_prediction", return_value=None):
        body = client.post("/predict", json=VALID_INPUT).json()
    assert body["risk_level"] in {"low", "medium", "high"}


def test_predict_probability_in_range(client):
    with patch("noshow_iq.api._model", MagicMock()), \
         patch("noshow_iq.api.predict", return_value=MOCK_RESULT), \
         patch("noshow_iq.api.database.save_prediction", return_value=None):
        body = client.post("/predict", json=VALID_INPUT).json()
    assert 0.0 <= body["no_show_probability"] <= 1.0


def test_predict_negative_age_rejected(client):
    bad = {**VALID_INPUT, "age": -1}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_age_over_115_rejected(client):
    bad = {**VALID_INPUT, "age": 200}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_invalid_gender_rejected(client):
    bad = {**VALID_INPUT, "gender": "X"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_no_model_returns_503(client):
    with patch("noshow_iq.api._model", None):
        r = client.post("/predict", json=VALID_INPUT)
    assert r.status_code == 503
