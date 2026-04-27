"""tests/test_model.py — Unit tests for model helpers."""

import pytest

from noshow_iq.model import get_risk_level, get_recommendation, THRESHOLD_LOW, THRESHOLD_HIGH


def test_risk_low():
    assert get_risk_level(0.10) == "low"


def test_risk_medium():
    assert get_risk_level(0.35) == "medium"


def test_risk_high():
    assert get_risk_level(0.75) == "high"


def test_risk_boundary_low_medium():
    # Exactly at THRESHOLD_LOW should be medium
    assert get_risk_level(THRESHOLD_LOW) == "medium"


def test_risk_boundary_medium_high():
    # Exactly at THRESHOLD_HIGH should be high
    assert get_risk_level(THRESHOLD_HIGH) == "high"


def test_recommendation_keys():
    for level in ("low", "medium", "high"):
        rec = get_recommendation(level)
        assert isinstance(rec, str) and len(rec) > 0


def test_recommendation_invalid_key():
    with pytest.raises(KeyError):
        get_recommendation("unknown")
